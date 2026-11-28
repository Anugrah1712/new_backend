"""Persistent audit records and cross-process KB operation locking."""

import contextlib
import datetime
import fcntl
import json
import os
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
# Local development retains the existing state path. Container deployments
# must set KB_STATE_DIR to a persistent, writable volume.
STATE_DIR = Path(os.environ.get("KB_STATE_DIR", str(BASE_DIR / "kb_admin_state"))).expanduser()
if STATE_DIR.is_symlink():
    raise RuntimeError("KB_STATE_DIR must not be a symbolic link")
STATE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
if not STATE_DIR.is_dir():
    raise RuntimeError("KB_STATE_DIR is not a directory")
if not os.access(STATE_DIR, os.W_OK | os.X_OK):
    raise RuntimeError("KB_STATE_DIR is not writable")

LOCK_PATH = STATE_DIR / "knowledge_base.lock"
AUDIT_PATH = STATE_DIR / "knowledge_base_audit.sqlite3"


class KnowledgeBaseBusy(Exception):
    pass


@contextlib.contextmanager
def knowledge_base_lock():
    """Nonblocking, host-local exclusive lock."""
    fd = os.open(
        LOCK_PATH,
        os.O_CREAT | os.O_RDWR,
        0o600,
    )

    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise KnowledgeBaseBusy(
                "Another knowledge-base operation is running"
            ) from exc

        yield

    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def record_kb_audit(
    *,
    identity,
    action,
    outcome,
    previous_release=None,
    target_release=None,
    detail=None,
):
    """Write an administrator audit record without credentials."""

    timestamp = datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat()

    with sqlite3.connect(AUDIT_PATH, timeout=15) as db:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS kb_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                identity TEXT NOT NULL,
                action TEXT NOT NULL,
                outcome TEXT NOT NULL,
                previous_release TEXT,
                target_release TEXT,
                detail TEXT
            )
            """
        )

        db.execute(
            """
            INSERT INTO kb_audit (
                timestamp_utc,
                identity,
                action,
                outcome,
                previous_release,
                target_release,
                detail
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                str(identity),
                str(action),
                str(outcome),
                previous_release,
                target_release,
                detail,
            ),
        )

        db.commit()


def recent_staged_releases(limit=50):
    """List release IDs from successful staging operations."""
    if AUDIT_PATH.is_symlink() or not AUDIT_PATH.is_file():
        return []
    uri = AUDIT_PATH.resolve().as_uri() + "?mode=ro"
    with contextlib.closing(sqlite3.connect(uri, uri=True)) as db:
        rows = db.execute(
            """
            SELECT target_release FROM kb_audit
            WHERE action = 'stage' AND outcome = 'success' AND target_release IS NOT NULL
            GROUP BY target_release
            ORDER BY MAX(id) DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [release for (release,) in rows]


def successful_staging(release):
    """Return the uploader and content binding recorded after staging."""
    if AUDIT_PATH.is_symlink() or not AUDIT_PATH.is_file():
        return None
    uri = AUDIT_PATH.resolve().as_uri() + "?mode=ro"
    with contextlib.closing(sqlite3.connect(uri, uri=True)) as db:
        return db.execute(
            """
            SELECT identity, detail FROM kb_audit
            WHERE action = 'stage' AND outcome = 'success' AND target_release = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (release,),
        ).fetchone()


@contextlib.asynccontextmanager
async def async_knowledge_base_lock():
    """Cancellation-safe, nonblocking KB file lock."""

    fd = os.open(
        LOCK_PATH,
        os.O_CREAT | os.O_RDWR,
        0o600,
    )

    try:
        try:
            fcntl.flock(
                fd,
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
        except BlockingIOError as exc:
            raise KnowledgeBaseBusy(
                "Another knowledge-base operation is running"
            ) from exc

        yield

    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
