# AU Bank backend recovery

The application code was recovered. The AU Bank knowledge base and its historical release records remain missing. Chat returns HTTP 503 when the configured project has no valid active release.

## Backup and source comparison

A complete 1.4 GB pre-change snapshot was created with `ditto`, including Git metadata, ignored files and runtime data. It is in a private temporary directory. The project tree, knowledge-base state directory and environment file were compared with that snapshot after recovery and matched. [Pre-change snapshot](/private/tmp/au_backend_before_recovery.zcKYXi/new_backend)

The comparison covered the six tracked files across the existing Codex backup, recovered tree and reference copies, pre-Batch-1 and post-reset trees, Batch 01 bundle, cleanup archive, security source archive, and older archived backend copies. The inventory records content hashes and sizes for duplicates and divergent copies. [Source comparison](/private/tmp/au_recovery_comparison.txt)

| File | Recovery decision |
| --- | --- |
| `main.py` | Restored the matching Batch 01 and security-source version. Reconnected the API guard, project isolation, JSON session state, request admission, staged ingestion and administrator approval and rollback. Kept runtime environment variables authoritative over local dotenv defaults. Fixed rollback error handling and added a 503 for unavailable releases. |
| `inference.py` | Restored the matching consolidated security-source version with manifest-verified FAISS loading, model allowlisting, provider budgeting and retrieved-text handling. |
| `preprocess.py` | Restored the matching consolidated version with embedding validation and a staging-only FAISS writer. |
| `Dockerfile` | Restored Batch 01's non-root runtime, read-only application tree, restricted proxy trust and writable runtime paths. Directed quota and budget databases to the writable runtime directory. |
| `requirements.txt` | Retained the existing dependency set and LangChain pins. Added the five explicit API and retrieval dependencies from the security-source copy. |
| `.dockerignore` | Restored Batch 01 exclusions for environment files, project data, administrator state, databases and local caches. |

The prior 20 recovered files are present. They remain untracked in the working tree.

- `admin_tokens.py`, `critical_surface_guard.py`, `daily_quota.py`, `embedding_policy.py`, `model_allowlist.py`, `model_budget.py`, `provider_budget.py`, `safe_session.py`, `wallet_guard.py`
- `faiss_manager.py`, `faiss_publication.py`, `safe_faiss.py`, `safe_faiss_writer.py`
- `kb_activation.py`, `kb_approval.py`, `kb_journal.py`, `kb_operations.py`, `kb_recovery.py`
- `test_batch01_state.py`, `test_critical_surface_guard.py`

## Verification

| Check | Result |
| --- | --- |
| Python compilation | 27/27 files passed. |
| Security and recovery imports | 18/18 passed. The full API also imported in an isolated directory with a test-only provider placeholder. |
| State and guard unit tests | 11/11 passed. The tests use generated hashes of dummy credentials. Both administrator identities pass, duplicate and invalid credentials receive 401, and unlisted routes receive 404 even with valid credentials. |
| API and FAISS integration | 3/3 passed with isolated SQLite databases and a synthetic native FAISS index. Exercised public config, suggestions, unique reset sessions, oversized chat rejection, missing-KB 503, protected administrator routes, review confirmation, approval and activation, integrity failure on tampering, and journaled rollback. |
| Git whitespace | Passed using the repository's existing CRLF line endings. |

The FAISS tests verified that finalization creates a unique inactive release and leaves the active pointer untouched, direct publication is blocked, verified loading rejects modified data, and activation requires a content-bound approval. Rollback requires the matching approval and a committed publication in the journal. An approved release that had never been published was rejected. The API also rejected rollback to a staged release. These checks used temporary fixtures. [Integration test harness](/private/tmp/au_backend_checks.C2qbxt/recovery_checks.py)

## Missing data and unresolved risks

- The named backups, accessible archives and local Git history yielded no exact `projects/au-bank` tree or active pointer, approved releases, manifests, source metadata, or session configuration for that project. The historical journal and approval SQLite databases were also absent. No recovered production history was fabricated. The surviving `projects/local-test` data was preserved and excluded from AU Bank recovery.
- Real AU Bank answers, production retrieval accuracy and end-to-end provider calls remain unverified. The container was reviewed statically. Docker was unavailable locally, so image build and runtime behavior remain unverified.
- The native FAISS loader relies on trusted filesystem permissions for indexes and manifests. Release names are unique and the application does not mutate finalized release contents. A process with sufficient filesystem access can still modify the files. The fixture verified detection of modified artifacts with the original manifest in place.
- Crash-time reconciliation and multi-worker fault injection were reviewed in code and remain untested. The integration test covers normal journal commits and rejected rollback.
- Administrator approval records an authenticated review assertion. The test verifies enforcement of that assertion and the content binding. Independent source review and separation between staging and approval identities remain operational controls.
- Legacy scraper caches still use pickle. The restored API FAISS and session paths use native FAISS plus JSON and JSON session state respectively. Scraper caches still require trusted provenance.
