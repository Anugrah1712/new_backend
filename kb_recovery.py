"""Inspect and reconcile interrupted knowledge-base activations."""

import json
import os
from pathlib import Path

if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().with_name(".env"), override=False)

from faiss_manager import _fsync_directory, active_paths, load_secure_faiss
from kb_approval import require_independent_review, verify_approval
from kb_journal import pending_operations, set_operation_state, was_published


def inspect_recovery(embeddings, project_dir=None):
    """Inspect unresolved operations while the caller holds the KB lock."""
    selected = Path(project_dir).resolve() if project_dir is not None else None
    results = []
    for operation in pending_operations(read_only=True):
        root = Path(operation["project_dir"])
        if selected is not None and root != selected:
            continue

        previous = operation["previous_release"]
        target = operation["target_release"]
        result = {
            "operation_id": operation["operation_id"],
            "action": operation["action"],
            "state": operation["state"],
            "previous_release": previous,
            "target_release": target,
            "active_release": None,
            "classification": "requires_manual_review",
            "verified": False,
        }
        pointer = root / "faiss_active.json"
        try:
            if previous is None and operation["state"] == "prepared" and not pointer.exists() and not pointer.is_symlink():
                result.update(classification="initial_activation_not_applied", verified=True)
            else:
                index_dir, manifest = active_paths(root)
                active = Path(index_dir).name
                result["active_release"] = active
                if active == target:
                    approval = verify_approval(project_dir=root, release=target, read_only=True)
                    if operation["action"] == "publish":
                        require_independent_review(root, target, approval["approved_by"])
                    elif not was_published(root, target):
                        raise PermissionError("Rollback target was never published")
                    classification = "target_active_verified"
                elif active == previous:
                    classification = "previous_active_verified"
                else:
                    classification = "unexpected_active_verified"
                load_secure_faiss(index_dir, embeddings, manifest)
                result.update(classification=classification, verified=True)
        except Exception as exc:
            result.update(classification="verification_failed", error=type(exc).__name__)
        results.append(result)
    return results


def reconcile_operations(embeddings, project_dir):
    """Resolve provable outcomes without rewriting the active release pointer."""
    root = Path(project_dir).resolve()
    results = inspect_recovery(embeddings, root)
    for result in results:
        operation_id = result["operation_id"]
        classification = result["classification"]
        if classification == "target_active_verified":
            _fsync_directory(root)
            set_operation_state(operation_id, "committed", "Recovery verified the target release.")
            result["reconciliation"] = "committed"
        elif classification in {"previous_active_verified", "initial_activation_not_applied"}:
            set_operation_state(operation_id, "aborted", "Recovery verified that activation was not applied.")
            result["reconciliation"] = "aborted"
        else:
            result["reconciliation"] = "blocked"

    if any(result["reconciliation"] == "blocked" for result in results):
        raise RuntimeError("Knowledge-base recovery requires manual review. Run inspection for details.")
    return results


def main():
    import argparse

    from embedding_policy import get_embeddings
    from kb_operations import knowledge_base_lock

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Record verified outcomes in the journal.")
    args = parser.parse_args()
    base = Path(os.getenv("BASE_OUTPUT_DIR") or (Path(__file__).resolve().parent / "projects"))
    root = base.resolve() / "au-bank"
    if root.is_symlink() or not root.is_dir():
        parser.exit(2, "The AU Bank project directory is missing or unsafe.\n")

    try:
        with knowledge_base_lock():
            pending = any(item["project_dir"] == str(root) for item in pending_operations(read_only=True))
            if not pending:
                results = []
            elif args.apply:
                results = reconcile_operations(get_embeddings(), root)
            else:
                results = inspect_recovery(get_embeddings(), root)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"Recovery stopped: {exc}\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
