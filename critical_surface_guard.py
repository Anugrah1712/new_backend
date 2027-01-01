"""Default-deny HTTP API access control."""
import logging
import re
import os
from ipaddress import IPv6Address, ip_address, ip_network

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from admin_tokens import identify_admin

MAX_PREPROCESS_BODY_BYTES = 100 * 1024 * 1024
LOCAL_ADMIN_CIDRS = "127.0.0.1/32,::1/128"

PUBLIC_ROUTES = {
    ('GET', '/get_config'),
    ('GET', '/suggestions'),
    ('POST', '/suggestions'),
    ('POST', '/chat'),
}

SESSION_ROUTES = {
    ('POST', '/reset'),
}

ADMIN_ROUTES = {
    ('GET', '/admin/session'),
    ('GET', '/admin/knowledge-base'),
    ('POST', '/preprocess'),
    ('POST', '/select_chat_model'),
    ('POST', '/select_vectordb'),
    ('PUT', '/project_theme'),
    ("POST", "/admin/knowledge-base/rollback"),
    ("POST", "/admin/knowledge-base/approve-and-activate"),
}

ADMIN_BODY_LIMITS = {
    ("POST", "/preprocess"): MAX_PREPROCESS_BODY_BYTES,
    ("POST", "/select_chat_model"): 64 * 1024,
    ("POST", "/select_vectordb"): 4096,
    ("PUT", "/project_theme"): 4096,
    ("POST", "/admin/knowledge-base/rollback"): 4096,
    ("POST", "/admin/knowledge-base/approve-and-activate"): 4096,
}


class CriticalSurfaceGuard:
    def __init__(self, app):
        self.app = app
        configured = os.getenv("ADMIN_ALLOWED_CIDRS", LOCAL_ADMIN_CIDRS).strip()
        self.admin_networks = ()
        if configured:
            try:
                networks = tuple(ip_network(entry.strip()) for entry in configured.split(","))
                if any(network.prefixlen == 0 for network in networks):
                    raise ValueError("Unrestricted network")
                self.admin_networks = networks
            except ValueError:
                logging.getLogger(__name__).error("Invalid ADMIN_ALLOWED_CIDRS. Administrator access is disabled.")

    def _admin_peer_allowed(self, scope):
        peer = scope.get("client")
        if not peer:
            return False
        try:
            address = ip_address(peer[0])
        except ValueError:
            return False
        if isinstance(address, IPv6Address) and address.ipv4_mapped is not None:
            address = address.ipv4_mapped
        return any(address in network for network in self.admin_networks)

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)

        method = scope.get("method", "").upper()
        path = scope.get("path", "")
        route = (method, path)

        # Uvicorn logs the transport scope at response start. Legacy clients
        # send typed suggestions in the query string. Pass a private copy to
        # routing and keep query fields out of the transport access log.
        if path in {"/chat", "/reset", "/suggestions"} and scope.get("query_string"):
            downstream = scope.copy()
            scope["query_string"] = b""
            scope = downstream

        if method == "OPTIONS" and path in {
            p for _, p in PUBLIC_ROUTES | SESSION_ROUTES | ADMIN_ROUTES
        }:
            return await self.app(scope, receive, send)

        if route in PUBLIC_ROUTES:
            return await self.app(scope, receive, send)

        if route in SESSION_ROUTES:
            values = [v for k, v in scope.get("headers", []) if k.lower() == b"authorization"]
            match = (re.fullmatch(rb"(?i:Bearer) (reset_[A-Za-z0-9_-]{43})", values[0])
                     if len(values) == 1 else None)
            if not match:
                return await JSONResponse(
                    {"detail": "Conversation authentication required"}, status_code=401,
                    headers={"WWW-Authenticate": "Bearer", "Cache-Control": "no-store"},
                )(scope, receive, send)
            scope["reset_credential"] = match[1]
            return await self.app(scope, receive, send)

        if route not in ADMIN_ROUTES:
            response = JSONResponse(
                {"detail": "Not found"}, status_code=404
            )
            return await response(scope, receive, send)

        if not self._admin_peer_allowed(scope):
            response = JSONResponse(
                {"detail": "Administrator network required."},
                status_code=403,
                headers={"Cache-Control": "no-store"},
            )
            return await response(scope, receive, send)

        authorization = [
            value for name, value in scope.get("headers", [])
            if name.lower() == b"authorization"
        ]
        identity = (
            identify_admin(authorization[0].decode("latin-1"))
            if len(authorization) == 1
            else None
        )

        if identity is None:
            response = JSONResponse(
                {"detail": "Administrator authentication required"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer", "Cache-Control": "no-store"},
            )
            return await response(scope, receive, send)

        scope["admin_identity"] = identity

        async def private_send(message):
            if message["type"] == "http.response.start":
                headers = [(key, value) for key, value in message.get("headers", []) if key.lower() != b"cache-control"]
                message = {**message, "headers": [*headers, (b"cache-control", b"no-store")]}
            await send(message)

        limit = ADMIN_BODY_LIMITS.get(route)
        if limit is not None:
            return await self._receive_bounded(scope, receive, private_send, limit)
        return await self.app(scope, receive, private_send)

    async def _receive_bounded(self, scope, receive, send, limit):
        lengths = [value for name, value in scope.get("headers", []) if name.lower() == b"content-length"]
        if len(lengths) > 1 or (lengths and not lengths[0].isdigit()):
            response = JSONResponse({"detail": "Invalid request content length."}, status_code=400)
            return await response(scope, receive, send)
        if lengths and (len(lengths[0]) > 10 or int(lengths[0]) > limit):
            response = JSONResponse({"detail": "Request exceeds the size limit."}, status_code=413)
            return await response(scope, receive, send)

        received = 0

        async def bounded_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise HTTPException(413, "Request exceeds the size limit.")
            return message

        return await self.app(scope, bounded_receive, send)
