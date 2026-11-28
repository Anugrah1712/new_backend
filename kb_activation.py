"""Journaled activation of validated FAISS releases."""

import hashlib
import json
import os
import uuid
from pathlib import Path

from faiss_manager import (
    RELEASE_RE,
    active_paths,
    load_secure_faiss,
)

from kb_journal import (
    initialize_journal,
    prepare_operation,
    set_operation_state,
    pending_operations,
    was_published,
)
from kb_approval import require_independent_review, verify_approval


def _sync_directory(directory):
    fd = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _current_release(project_dir):
    try:
        index_dir, _ = active_paths(project_dir)
        return Path(index_dir).name
    except (RuntimeError, ValueError, OSError) as exc:
        pointer = Path(project_dir) / "faiss_active.json"
        if pointer.exists() or pointer.is_symlink():
            raise RuntimeError(
                "Existing active release is invalid; refusing activation"
            ) from exc
        return None


def activate_release(
    *,
    project_dir,
    target_release,
    embeddings,
    identity,
    action,
):
    """
    Activate a verified release with a durable operation journal.

    Caller must hold the cross-process KB lock and enforce authorization.
    """
    if action not in {"publish", "rollback"}:
        raise ValueError("Invalid activation action")

    if not isinstance(target_release, str) or not RELEASE_RE.fullmatch(
        target_release
    ):
        raise ValueError("Invalid target release")

    root = Path(project_dir).resolve(strict=True)
    target = root / target_release
    manifest = root / "faiss_manifests" / (
        target_release + ".json"
    )
    metadata = target / "metadata.json"

    if (
        target.is_symlink()
        or not target.is_dir()
        or manifest.parent.is_symlink()
        or manifest.is_symlink()
        or not manifest.is_file()
        or metadata.is_symlink()
        or not metadata.is_file()
    ):
        raise ValueError("Invalid release structure")

    # Require content-bound approval before deserializing the release.
    approval = verify_approval(project_dir=root, release=target_release)
    if action == "publish":
        require_independent_review(root, target_release, approval["approved_by"])
    if action == "rollback":
        initialize_journal()
        if not was_published(root, target_release):
            raise PermissionError("Rollback requires a previously published release")

    load_secure_faiss(target, embeddings, manifest)

    parsed_metadata = json.loads(metadata.read_text(encoding="utf-8"))
    if not isinstance(parsed_metadata, (list, dict)) or not parsed_metadata:
        raise ValueError("Invalid release metadata")

    metadata_hash = hashlib.sha256(metadata.read_bytes()).hexdigest()

    # Fail closed if a prior activation requires reconciliation.
    unresolved = [
        operation
        for operation in pending_operations()
        if Path(operation["project_dir"]).resolve() == root
    ]

    if unresolved:
        raise RuntimeError(
            "Unresolved knowledge-base operations block activation: "
            + ", ".join(
                operation["operation_id"]
                for operation in unresolved
            )
        )

    previous_release = _current_release(root)

    if previous_release == target_release:
        return {
            "status": "already_active",
            "active_release": target_release,
        }

    operation_id = prepare_operation(
        identity=identity,
        action=action,
        project_dir=root,
        previous_release=previous_release,
        target_release=target_release,
    )

    pointer = root / "faiss_active.json"
    temp = root / (".faiss_active." + uuid.uuid4().hex + ".tmp")

    replaced = False
    committed = False

    try:
        fd = os.open(
            str(temp),
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )

        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "version": 1,
                    "release": target_release,
                    "metadata_sha256": metadata_hash,
                },
                handle,
            )
            handle.flush()
            os.fsync(handle.fileno())

        if pointer.is_symlink():
            raise RuntimeError("Unsafe active pointer")

        os.replace(temp, pointer)
        replaced = True
        _sync_directory(root)

        verified_dir, _ = active_paths(root)

        if Path(verified_dir).name != target_release:
            raise RuntimeError("Activated release mismatch")

        set_operation_state(
            operation_id,
            "committed",
            "Verified target release active",
        )
        committed = True

        return {
            "status": "active",
            "operation_id": operation_id,
            "previous_release": previous_release,
            "active_release": target_release,
        }

    except Exception:
        if committed:
            raise
        if not replaced:
            set_operation_state(
                operation_id,
                "aborted",
                "Activation failed before pointer replacement",
            )
        else:
            try:
                set_operation_state(
                    operation_id,
                    "needs_reconciliation",
                    "Activation outcome requires verification",
                )
            except Exception:
                pass
        raise

    finally:
        if temp.exists():
            temp.unlink()
