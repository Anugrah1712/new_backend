import hashlib
import json
import os
import secrets
import tempfile
import time
from collections import OrderedDict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from embedding_policy import APPROVED_EMBEDDING_MODEL, validate_embedding_model

ALLOWED_KEYS = {
    "preprocessing_done",
    "selected_vectordb",
    "selected_chat_model",
    "messages",
    "embedding_model_name",
    "custom_prompt",
    "max_output_tokens",
    "initial_message",
    "chatbot_title",
    "top_k",
    "temperature",
    "quick_questions",
}

DEFAULTS = {
    "preprocessing_done": True,
    "selected_vectordb": "FAISS",
    "embedding_model_name": APPROVED_EMBEDDING_MODEL,
    "messages": [],
    "quick_questions": [],
}


def _validate_state(state):
    if not isinstance(state, dict):
        raise ValueError("Session state must be an object")

    result = dict(DEFAULTS)

    for key in ALLOWED_KEYS:
        if key not in state:
            continue

        value = state[key]

        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid session configuration field: {key}"
            ) from exc

        result[key] = value

    if result["selected_vectordb"] != "FAISS":
        raise ValueError("Only FAISS is supported")

    result["embedding_model_name"] = validate_embedding_model(result["embedding_model_name"])

    return result


def save_session(project_folder, state):
    folder = Path(project_folder)
    folder.mkdir(parents=True, exist_ok=True)

    validated = _validate_state(state)
    target = folder / "session_state.json"

    fd, temporary = tempfile.mkstemp(
        prefix=".session_",
        suffix=".json",
        dir=folder,
    )

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(validated, handle, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())

        os.chmod(temporary, 0o600)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_session(project_folder):
    target = Path(project_folder) / "session_state.json"

    with target.open("r", encoding="utf-8") as handle:
        state = json.load(handle)

    return _validate_state(state)


class ConversationBusy(Exception):
    pass


@dataclass
class _Conversation:
    state: dict
    expires_at: float
    reset_digest: bytes
    busy: bool = False


class ChatSessions:
    """Bounded, process-local conversation state keyed by server-issued tokens."""

    def __init__(self, ttl_seconds=1800, capacity=512):
        self._ttl = ttl_seconds
        self._capacity = capacity
        self._sessions = OrderedDict()
        self._lock = Lock()

    def _prune(self, now):
        for token, session in list(self._sessions.items()):
            if not session.busy and session.expires_at <= now:
                del self._sessions[token]

    @contextmanager
    def turn(self, token):
        with self._lock:
            self._prune(time.monotonic())
            session = self._sessions.get(token)
            if session is not None and session.busy:
                raise ConversationBusy
            if session is None:
                token = secrets.token_urlsafe(32)
                state = {}
            else:
                state = deepcopy(session.state)
                session.busy = True

        completed = False
        try:
            # Never reissue the credential on a lookup by conversation ID.
            credential = "reset_" + secrets.token_urlsafe(32) if session is None else None
            yield token, state, credential
            completed = True
        finally:
            with self._lock:
                if completed:
                    now = time.monotonic()
                    if session is None:
                        self._store_new(token, state, now, hashlib.sha256(credential.encode()).digest())
                    elif self._sessions.get(token) is session:
                        session.state = state
                        session.expires_at = now + self._ttl
                        self._sessions.move_to_end(token)
                if session is not None:
                    session.busy = False

    def _store_new(self, token, state, now, digest):
        self._prune(now)
        if len(self._sessions) >= self._capacity:
            oldest_idle = next(
                (key for key, entry in self._sessions.items() if not entry.busy), None
            )
            if oldest_idle is None:
                return
            del self._sessions[oldest_idle]
        self._sessions[token] = _Conversation(state, now + self._ttl, digest)

    def reset(self, token, credential):
        """Authenticate, check ownership and consume under the same lock."""
        digest = hashlib.sha256(credential).digest()
        with self._lock:
            now = time.monotonic()
            owner = next((key for key, entry in self._sessions.items()
                          if entry.expires_at > now and secrets.compare_digest(entry.reset_digest, digest)), None)
            if owner is None:
                return None
            if owner != token:
                raise PermissionError("Conversation mismatch")
            # An in-flight turn checks object identity before committing, so it
            # cannot restore a conversation deleted while it was processing.
            del self._sessions[owner]
        # An empty reset allocates no server state until the next successful chat.
        return secrets.token_urlsafe(32)


def append_chat_turn(state, question, answer):
    history = state.get("history", [])
    state["history"] = history[-10:] + [
        {"role": "user", "content": question[:2000]},
        {"role": "assistant", "content": answer[:4000]},
    ]
