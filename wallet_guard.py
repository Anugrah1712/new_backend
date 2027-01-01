"""Task 04: bounded public chat admission. Single-process protection only."""
import asyncio
import math
import os
import time
from collections import deque
from fastapi import HTTPException
from fastapi.responses import JSONResponse
from daily_quota import DailyQuota

MAX_QUESTION_CHARS = 2000
MAX_BODY_BYTES = 8192
MAX_OUTPUT_TOKENS = 1024
MAX_TOP_K = 10
MAX_CONCURRENT_CHAT = 4
PER_IP_PER_MINUTE = 12
GLOBAL_PER_MINUTE = 90


def bounded_inference_settings(saved):
    """Enforce caps even for previously persisted, unsafe admin settings."""
    def integer(key, default, lo, hi):
        try:
            v = int(saved.get(key, default))
        except (TypeError, ValueError, OverflowError):
            v = default
        return min(hi, max(lo, v))
    try:
        temperature = float(saved.get('temperature', 0.3))
    except (TypeError, ValueError, OverflowError):
        temperature = 0.3
    if not math.isfinite(temperature):
        temperature = 0.3
    return {
        'max_output_tokens': integer('max_output_tokens', 1024, 128, MAX_OUTPUT_TOKENS),
        'top_k': integer('top_k', 8, 1, MAX_TOP_K),
        'temperature': min(1.0, max(0.0, temperature)),
    }


class ChatAdmissionMiddleware:
    """ASGI middleware: reject oversized bodies before JSON parsing or LLM calls."""
    def __init__(self, app):
        self.app = app
        self._lock = asyncio.Lock()
        self._active = 0
        self._per_ip = {}
        self._global = deque()
        self._daily_quota = DailyQuota()

    async def _reject(self, scope, receive, send, status, detail, retry=None):
        headers = {'Retry-After': str(retry)} if retry else {}
        response = JSONResponse({'detail': detail}, status_code=status, headers=headers)
        await response(scope, receive, send)

    async def __call__(self, scope, receive, send):
        path = scope.get('path')
        if scope['type'] != 'http' or path not in {'/chat', '/reset', '/suggestions'} or scope.get('method') != 'POST':
            return await self.app(scope, receive, send)
        headers = dict(scope.get('headers') or [])
        raw_length = headers.get(b'content-length')
        if raw_length is not None:
            try:
                if int(raw_length) > MAX_BODY_BYTES:
                    return await self._reject(scope, receive, send, 413, 'Chat request too large')
            except ValueError:
                return await self._reject(scope, receive, send, 400, 'Invalid Content-Length')
        # Buffer at most MAX_BODY_BYTES+1 bytes; reject chunked oversized requests too.
        chunks = []
        size = 0
        while True:
            message = await receive()
            if message['type'] == 'http.disconnect':
                return
            if message['type'] != 'http.request':
                continue
            chunk = message.get('body', b'')
            size += len(chunk)
            if size > MAX_BODY_BYTES:
                return await self._reject(scope, receive, send, 413, 'Chat request too large')
            chunks.append(chunk)
            if not message.get('more_body', False):
                break
        body = b''.join(chunks)
        sent = False
        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {'type': 'http.request', 'body': body, 'more_body': False}
            return await receive()
        if path in {'/reset', '/suggestions'}:
            return await self.app(scope, replay, send)
        ip = (scope.get('client') or ('unknown', 0))[0]
        now = time.monotonic()
        async with self._lock:
            while self._global and self._global[0] <= now - 60:
                self._global.popleft()
            for key in list(self._per_ip):
                entries = self._per_ip[key]
                while entries and entries[0] <= now - 60:
                    entries.popleft()
                if not entries:
                    del self._per_ip[key]
            entries = self._per_ip.setdefault(ip, deque())
            if len(entries) >= PER_IP_PER_MINUTE or len(self._global) >= GLOBAL_PER_MINUTE:
                status, reason = 429, 'Chat rate limit exceeded'
            elif self._active >= MAX_CONCURRENT_CHAT:
                status, reason = 429, 'Chat service busy; retry shortly'
            else:
                status, reason = 0, ''
                entries.append(now)
                self._global.append(now)
                self._active += 1
        if status:
            return await self._reject(scope, receive, send, status, reason, retry=60 if 'rate' in reason else 5)
        # Admission is charged before model calls, even when a downstream call fails.
        # SQLite transaction makes this shared across local Uvicorn workers.
        try:
            allowed, daily_retry = await asyncio.to_thread(self._daily_quota.admit)
        except Exception:
            async with self._lock:
                self._active -= 1
            return await self._reject(scope, receive, send, 503, 'Chat quota service unavailable', retry=30)
        if not allowed:
            async with self._lock:
                self._active -= 1
            return await self._reject(scope, receive, send, 429, 'Daily chat quota exceeded', retry=daily_retry)
        try:
            await self.app(scope, replay, send)
        finally:
            async with self._lock:
                self._active -= 1
