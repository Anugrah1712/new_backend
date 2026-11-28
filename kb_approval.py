"""Persistent content-bound approval records for FAISS releases."""

import hashlib
import os
import re
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path

from admin_tokens import ADMIN_HASH_VARIABLES
from kb_journal import utc_now
from kb_operations import STATE_DIR, successful_staging

DB_PATH = STATE_DIR / "knowledge_base_approvals.sqlite3"
RELEASE_RE = re.compile(r"faiss_release_[0-9a-f]{32}\Z")


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _release_files(project_dir, release):
    if not isinstance(release, str) or not RELEASE_RE.fullmatch(release):
        raise ValueError("Invalid release name")

    root = Path(project_dir).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Invalid project directory")

    directory = root / release
    manifest = root / "faiss_manifests" / (release + ".json")
    metadata = directory / "metadata.json"

    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Invalid release directory")
    if manifest.parent.is_symlink():
        raise ValueError("Unsafe manifest directory")

    for path in (manifest, metadata):
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing or unsafe release file")

    return root, manifest, metadata


def _connect():
    db = sqlite3.connect(str(DB_PATH), timeout=30)
    db.execute("PRAGMA synchronous=FULL")
    db.execute("PRAGMA busy_timeout=30000")
    return db


def staging_content_binding(project_dir, release):
    from faiss_manager import MAX_CONTROL_JSON_BYTES, MAX_JSON_BYTES, sha256_file

    _, manifest, metadata = _release_files(project_dir, release)
    return f"{sha256_file(manifest, MAX_CONTROL_JSON_BYTES)}:{sha256_file(metadata, MAX_JSON_BYTES)}"


def require_independent_review(project_dir, release, reviewer):
    if reviewer not in ADMIN_HASH_VARIABLES:
        raise PermissionError("A verified administrator identity is required.")
    provenance = successful_staging(release)
    if provenance is None or provenance[0] not in ADMIN_HASH_VARIABLES or not provenance[1]:
        raise PermissionError("This release has no verified staging record. Stage it again before approval.")
    uploader, recorded_binding = provenance
    if uploader == reviewer:
        raise PermissionError("A different administrator must approve this release.")
    if recorded_binding != staging_content_binding(project_dir, release):
        raise PermissionError("Staged release contents have changed. Stage the source files again.")


def initialize_approvals():
    STATE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)

    if STATE_DIR.is_symlink() or DB_PATH.is_symlink():
        raise ValueError("Unsafe approval database path")

    with _connect() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS kb_approvals (
                approval_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                project_dir TEXT NOT NULL,
                release TEXT NOT NULL,
                approved_by TEXT NOT NULL,
                manifest_sha256 TEXT NOT NULL,
                metadata_sha256 TEXT NOT NULL
            )
        """)
        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_kb_approval_release
            ON kb_approvals(project_dir, release)
        """)
        db.commit()

    os.chmod(DB_PATH, 0o600)


def approve_release(*, project_dir, release, approved_by):
    """
    Persist an approval for a previously verified release.

    Caller must hold the KB lock, authenticate the administrator,
    independently review the source, and verify the FAISS release.
    This function does not establish source trust by itself.
    """
    require_independent_review(project_dir, release, approved_by)
    root, manifest, metadata = _release_files(project_dir, release)

    initialize_approvals()

    approval_id = uuid.uuid4().hex

    with _connect() as db:
        db.execute(
            """
            INSERT INTO kb_approvals (
                approval_id, created_at, project_dir, release,
                approved_by, manifest_sha256, metadata_sha256
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                approval_id,
                utc_now(),
                str(root),
                release,
                approved_by,
                _sha256(manifest),
                _sha256(metadata),
            ),
        )
        db.commit()

    return approval_id


def verify_approval(*, project_dir, release, read_only=False):
    """
    Verify a matching persisted approval for the current release files.

    Raises PermissionError if no content-matching approval exists.
    """
    root, manifest, metadata = _release_files(project_dir, release)

    manifest_hash = _sha256(manifest)
    metadata_hash = _sha256(metadata)

    if read_only:
        if DB_PATH.is_symlink() or not DB_PATH.is_file():
            raise PermissionError("Approval database is unavailable")
        connection = sqlite3.connect(DB_PATH.resolve().as_uri() + "?mode=ro", uri=True)
    else:
        initialize_approvals()
        connection = _connect()

    with closing(connection) as db:
        row = db.execute(
            """
            SELECT approval_id, approved_by, created_at
            FROM kb_approvals
            WHERE project_dir = ?
              AND release = ?
              AND manifest_sha256 = ?
              AND metadata_sha256 = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (str(root), release, manifest_hash, metadata_hash),
        ).fetchone()

    if row is None:
        raise PermissionError(
            "Release has no matching administrator approval"
        )

    return {
        "approval_id": row[0],
        "approved_by": row[1],
        "approved_at": row[2],
    }
