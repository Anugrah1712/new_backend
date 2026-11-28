"""Durable journal for knowledge-base release operations."""

import datetime
import os
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path

from kb_operations import STATE_DIR


DB_PATH = STATE_DIR / "knowledge_base_journal.sqlite3"

VALID_ACTIONS = {"publish", "rollback"}
VALID_STATES = {
    "prepared",
    "committed",
    "aborted",
    "needs_reconciliation",
}


def utc_now():
    return datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat()


def connect():
    db = sqlite3.connect(str(DB_PATH), timeout=30)
    db.execute("PRAGMA synchronous=FULL")
    db.execute("PRAGMA busy_timeout=30000")
    return db


def initialize_journal():
    with connect() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS kb_operations (
                operation_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                identity TEXT NOT NULL,
                action TEXT NOT NULL,
                project_dir TEXT NOT NULL,
                previous_release TEXT,
                target_release TEXT NOT NULL,
                state TEXT NOT NULL,
                detail TEXT
            )
        """)
        db.commit()

    os.chmod(DB_PATH, 0o600)


def was_published(project_dir, release):
    """Return whether the journal records a committed publication."""
    with connect() as db:
        row = db.execute(
            """
            SELECT 1 FROM kb_operations
            WHERE project_dir = ? AND target_release = ?
              AND action = 'publish' AND state = 'committed'
            LIMIT 1
            """,
            (str(Path(project_dir).resolve()), release),
        ).fetchone()
    return row is not None


def recent_publications(project_dir, limit=50):
    """List release IDs with committed publication records for this project."""
    if DB_PATH.is_symlink() or not DB_PATH.is_file():
        return []
    uri = DB_PATH.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        rows = db.execute(
            """
            SELECT target_release FROM kb_operations
            WHERE project_dir = ? AND action = 'publish' AND state = 'committed'
            GROUP BY target_release
            ORDER BY MAX(created_at) DESC
            LIMIT ?
            """,
            (str(Path(project_dir).resolve()), limit),
        ).fetchall()
    return [release for (release,) in rows]


def prepare_operation(
    *,
    identity,
    action,
    project_dir,
    previous_release,
    target_release,
):
    if action not in VALID_ACTIONS:
        raise ValueError("Invalid operation action")

    if not target_release:
        raise ValueError("Target release is required")

    initialize_journal()

    operation_id = uuid.uuid4().hex
    timestamp = utc_now()
    resolved_project = str(Path(project_dir).resolve())

    with connect() as db:
        db.execute("BEGIN IMMEDIATE")

        pending = db.execute(
            """
            SELECT operation_id
            FROM kb_operations
            WHERE project_dir = ?
              AND state IN ('prepared', 'needs_reconciliation')
            LIMIT 1
            """,
            (resolved_project,),
        ).fetchone()

        if pending is not None:
            raise RuntimeError(
                "Unresolved knowledge-base operation requires reconciliation"
            )

        db.execute(
            """
            INSERT INTO kb_operations (
                operation_id,
                created_at,
                updated_at,
                identity,
                action,
                project_dir,
                previous_release,
                target_release,
                state,
                detail
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                operation_id,
                timestamp,
                timestamp,
                str(identity),
                action,
                resolved_project,
                previous_release,
                target_release,
                "prepared",
                None,
            ),
        )
        db.commit()

    return operation_id


def set_operation_state(operation_id, state, detail=None):
    if state not in VALID_STATES:
        raise ValueError("Invalid operation state")

    initialize_journal()

    with connect() as db:
        cursor = db.execute(
            """
            UPDATE kb_operations
            SET state = ?, updated_at = ?, detail = ?
            WHERE operation_id = ?
              AND state IN ('prepared', 'needs_reconciliation')
            """,
            (state, utc_now(), detail, operation_id),
        )

        if cursor.rowcount != 1:
            raise RuntimeError(
                "Operation not found or transition not permitted"
            )

        db.commit()


def pending_operations(*, read_only=False):
    if read_only:
        if DB_PATH.is_symlink():
            raise ValueError("Unsafe journal database path")
        if not DB_PATH.exists():
            return []
        connection = sqlite3.connect(DB_PATH.resolve().as_uri() + "?mode=ro", uri=True)
    else:
        initialize_journal()
        connection = connect()

    with closing(connection) as db:
        db.row_factory = sqlite3.Row

        rows = db.execute(
            """
            SELECT *
            FROM kb_operations
            WHERE state IN (
                'prepared',
                'needs_reconciliation'
            )
            ORDER BY created_at
            """
        ).fetchall()

    return [dict(row) for row in rows]


if __name__ == "__main__":
    initialize_journal()
    print("[PASS] KB journal initialized")
    print("[INFO] Pending operations:", len(pending_operations()))


def inspect_pending_operations():
    """
    Inspect incomplete operations without modifying FAISS pointers
    or journal states.

    This is diagnostic only, not automatic crash recovery.
    """
    import json

    results = []

    for operation in pending_operations():
        project_dir = Path(operation["project_dir"])
        pointer = project_dir / "faiss_active.json"

        result = {
            "operation_id": operation["operation_id"],
            "action": operation["action"],
            "previous_release": operation["previous_release"],
            "target_release": operation["target_release"],
            "active_release": None,
            "classification": "unknown",
        }

        try:
            if pointer.is_symlink() or not pointer.is_file():
                result["classification"] = "missing_or_unsafe_pointer"
            else:
                state = json.loads(pointer.read_text(encoding="utf-8"))
                active_release = state.get("release")

                result["active_release"] = active_release

                if active_release == operation["target_release"]:
                    result["classification"] = "target_active_unverified"
                elif active_release == operation["previous_release"]:
                    result["classification"] = "previous_active_unverified"
                else:
                    result["classification"] = "unexpected_active_release"

        except (OSError, ValueError, TypeError):
            result["classification"] = "unreadable_pointer"

        results.append(result)

    return results
