import asyncio
import hashlib
import os
import unittest
from unittest.mock import patch

from critical_surface_guard import ADMIN_BODY_LIMITS, ADMIN_ROUTES, CriticalSurfaceGuard


class GuardTests(unittest.TestCase):
    def request(self, method, path, *tokens, content_length=None, client='127.0.0.1',
                allowed_cidrs='127.0.0.1/32,::1/128', forwarded_for=None):
        calls = []
        responses = []

        async def app(scope, receive, send):
            calls.append(scope.get('admin_identity'))
            await send({'type': 'http.response.start', 'status': 200, 'headers': []})
            await send({'type': 'http.response.body', 'body': b''})

        async def send(message):
            responses.append(message)

        scope = {
            'type': 'http',
            'method': method,
            'path': path,
            'client': (client, 12345) if client else None,
            'headers': [(b'authorization', f'Bearer {token}'.encode()) for token in tokens],
        }
        if content_length is not None:
            scope['headers'].append((b'content-length', str(content_length).encode()))
        if forwarded_for is not None:
            scope['headers'].append((b'x-forwarded-for', forwarded_for.encode()))
        settings = {
            'ADMIN_ALLOWED_CIDRS': allowed_cidrs,
            'ADMIN_TOKEN_SHA256_1': hashlib.sha256(b'a' * 40).hexdigest(),
            'ADMIN_TOKEN_SHA256_2': hashlib.sha256(b'c' * 40).hexdigest(),
        }
        with patch.dict(os.environ, settings):
            asyncio.run(CriticalSurfaceGuard(app)(scope, None, send))
        return responses[0]['status'], calls

    def test_public_chat(self):
        self.assertEqual(self.request('POST', '/chat'), (200, [None]))

    def test_admin_without_token(self):
        self.assertEqual(self.request('POST', '/preprocess'), (401, []))

    def test_admin_with_token(self):
        self.assertEqual(self.request('POST', '/preprocess', 'a' * 40), (200, ['admin_1']))

    def test_second_admin(self):
        self.assertEqual(self.request('POST', '/preprocess', 'c' * 40), (200, ['admin_2']))

    def test_unknown_route_closed(self):
        self.assertEqual(self.request('GET', '/future-admin'), (404, []))

    def test_unknown_route_with_valid_token(self):
        self.assertEqual(self.request('GET', '/future-admin', 'a' * 40), (404, []))

    def test_swagger_hidden(self):
        self.assertEqual(self.request('GET', '/docs'), (404, []))

    def test_wrong_token(self):
        self.assertEqual(self.request('PUT', '/project_theme', 'b' * 40), (401, []))

    def test_duplicate_authorization_rejected(self):
        self.assertEqual(self.request('POST', '/preprocess', 'a' * 40, 'c' * 40), (401, []))

    def test_every_admin_route_requires_authorization(self):
        for method, path in sorted(ADMIN_ROUTES):
            with self.subTest(method=method, path=path):
                self.assertEqual(self.request(method, path), (401, []))
                self.assertEqual(self.request(method, path, 'b' * 40), (401, []))

    def test_every_admin_mutation_rejects_oversized_bodies_after_authentication(self):
        expected = {route for route in ADMIN_ROUTES if route[0] != 'GET'}
        self.assertEqual(set(ADMIN_BODY_LIMITS), expected)
        for (method, path), limit in ADMIN_BODY_LIMITS.items():
            with self.subTest(method=method, path=path):
                self.assertEqual(self.request(method, path, content_length=limit + 1), (401, []))
                self.assertEqual(
                    self.request(method, path, 'a' * 40, content_length=limit + 1), (413, [])
                )

    def test_admin_routes_require_the_configured_network_and_a_token(self):
        for method, path in sorted(ADMIN_ROUTES):
            self.assertEqual(self.request(method, path, 'a' * 40, client='192.0.2.20'), (403, []))
        for client in ('10.24.0.6', '::ffff:10.24.0.6'):
            options = {'client': client, 'allowed_cidrs': '10.24.0.0/24'}
            self.assertEqual(self.request('GET', '/admin/session', **options), (401, []))
            self.assertEqual(self.request('GET', '/admin/session', 'a' * 40, **options), (200, ['admin_1']))

    def test_forwarding_header_does_not_override_peer(self):
        self.assertEqual(self.request(
            'GET', '/admin/session', 'a' * 40, client='192.0.2.20', forwarded_for='127.0.0.1'
        ), (403, []))

    def test_invalid_or_empty_settings_deny_admin_but_keep_chat_public(self):
        for allowed_cidrs in ('', 'invalid', '0.0.0.0/0', '::/0'):
            with self.subTest(allowed_cidrs=allowed_cidrs):
                self.assertEqual(self.request('GET', '/admin/session', 'a' * 40, allowed_cidrs=allowed_cidrs), (403, []))
                self.assertEqual(self.request('POST', '/chat', allowed_cidrs=allowed_cidrs), (200, [None]))
