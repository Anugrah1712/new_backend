from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from textwrap import shorten
from urllib.parse import unquote, urlsplit
from dotenv import load_dotenv

BASE_DIR = str(Path(__file__).resolve().parent)
load_dotenv(Path(BASE_DIR) / ".env", override=False)

from safe_session import ChatSessions, ConversationBusy, append_chat_turn, load_session, save_session
from related_page_metadata import fetch_page_head
from customer_journeys import customer_brand, customer_journey, CARDS_PATH, PERSONAL_LOAN_PATH
from conversation_layer import (
    conversational_guardrail, enforce_assistant_identity, finalize_answer, identity_reply,
    is_casual_social, opening_reply, scope_redirect, strip_answer_disclaimer,
)
import builtins as _console
import logging as _logging
import contextvars as _contextvars

# Suppress verbose legacy diagnostic prints; request summaries use _console.print.
def print(*args, **kwargs):
    return None

from metadata_router import distinct_products, is_approved_source_url, validate_metadata_records
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Request, Depends
from typing import List, Optional
from preprocess import DocumentProcessingError, stage_faiss_documents
from inference import (
    inference_from_faiss,
    ProviderConfigurationError,
    SearchServiceError,
    clean_customer_text,
    validate_greeting,
    _aura_stage_timings,
)
import uvicorn
import os, json
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field, StrictBool
from wallet_guard import ChatAdmissionMiddleware, bounded_inference_settings, MAX_QUESTION_CHARS
from model_allowlist import normalize_allowed_model, resolve_chat_model
from provider_budget import configured_model_prices
from model_budget import BudgetConfigurationError, BudgetExceeded
from embedding_policy import get_embeddings, validate_embedding_model
from datetime import datetime
import sqlite3
import threading
import uuid
import re
import hmac
import time
from functools import lru_cache

from metadata_router import (
    load_metadata,
    route_question_llm,
    rank_metadata_urls,
    recommendation_candidates,
    select_urls_with_llm,
    is_generic_savings_question,
    savings_overview_urls,
    normalize_url,
)

from inference import inference_selected_urls, indexed_source_urls

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(ChatAdmissionMiddleware)
from critical_surface_guard import CriticalSurfaceGuard
app.add_middleware(CriticalSurfaceGuard)


def _chat_service_error(detail, status_code):
    return JSONResponse({
        "status": "service_error",
        "detail": detail,
        "error": {
            "title": "Something went wrong",
            "message": "I couldn’t reach the search service just now. This is usually temporary — please try again, or browse the card pages directly.",
            "message_status": "Not sent",
            "retryable": True,
            "retry_label": "Retry",
        },
    }, status_code=status_code, headers={"Cache-Control": "no-store"})


@app.exception_handler(BudgetConfigurationError)
async def handle_budget_configuration_error(_request: Request, exc: BudgetConfigurationError):
    _logging.getLogger(__name__).warning("Model budget configuration rejected a request: %s", exc)
    if _request.url.path == "/chat":
        return _chat_service_error("Chat model is temporarily unavailable.", 503)
    return JSONResponse({"detail": "Chat model is temporarily unavailable."}, status_code=503)


@app.exception_handler(ProviderConfigurationError)
async def handle_provider_configuration_error(_request: Request, exc: ProviderConfigurationError):
    _logging.getLogger(__name__).warning("%s", exc)
    if _request.url.path == "/chat":
        return _chat_service_error("Chat model is temporarily unavailable.", 503)
    return JSONResponse({"detail": "Chat model is temporarily unavailable."}, status_code=503)


@app.exception_handler(BudgetExceeded)
async def handle_budget_exceeded(_request: Request, exc: BudgetExceeded):
    _logging.getLogger(__name__).warning("Model budget rejected a request: %s", exc)
    return JSONResponse({"detail": "Chat model usage limit reached."}, status_code=429)


def validate_chat_model(value):
    try:
        return normalize_allowed_model(value)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def require_admin(request: Request):
    identity = request.scope.get("admin_identity")
    if identity is None:
        raise HTTPException(
            status_code=401,
            detail="Administrator authentication required",
            headers={"WWW-Authenticate": "Bearer", "Cache-Control": "no-store"},
        )
    return identity


# Initialize SQLite DB
DB_PATH = os.getenv("DB_PATH", os.path.join(BASE_DIR, "chatlog.db"))
Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
cursor = conn.cursor()
cursor.execute('''
CREATE TABLE IF NOT EXISTS chatlog (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT,
    answer TEXT,
    ip TEXT,
    project_name TEXT,
    timestamp TEXT
)
''')
conn.commit()


def save_chat_log(question, answer, ip, project_name):
    """Persist each completed chatbot turn without sharing a global cursor."""
    try:
        with sqlite3.connect(DB_PATH, timeout=15) as db:
            db.execute("""
                INSERT INTO chatlog (question, answer, ip, project_name, timestamp)
                VALUES (?, ?, ?, ?, ?)
            """, (str(question), str(answer), str(ip), str(project_name),
                  datetime.utcnow().isoformat()))
        _console.print("[SQLITE] Chat saved successfully", flush=True)
    except Exception as exc:
        _console.print(f"[SQLITE ERROR] Failed to save chat: {exc!r}", flush=True)


# Keep existing deployments compatible with the previous origin settings.
def _cors_origins():
    from urllib.parse import urlsplit

    configured = os.getenv("CORS_ALLOWED_ORIGINS")
    if configured is not None:
        values = configured.split(",")
    else:
        values = [os.getenv(key, "") for key in (
            "AWS_IP", "DOMAIN1", "DOMAIN2", "LOCAL", "DATALYSIS",
            "GENAITECHSOL", "KUNJWEB", "ANUWEB", "BAJAJ", "DOMAIN3",
            "AUBANK1", "AUBANK2", "ADMINISTRATOR", "ADMINISTRATOR1",
        )]

    origins = []
    for value in values:
        origin = value.strip().rstrip("/")
        try:
            parsed = urlsplit(origin)
            if parsed.port == 0:
                continue
        except ValueError:
            continue
        if (
            parsed.scheme in {"http", "https"}
            and parsed.hostname
            and not parsed.path
            and not parsed.username
            and not parsed.password
            and not any(char in origin for char in ("?", "#", "@", "*"))
            and not any(char.isspace() for char in origin)
        ):
            origins.append(origin)
    return list(dict.fromkeys(origins))


app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

AU_BANK_PROJECT = "au-bank"
BASE_OUTPUT_DIR = os.getenv("BASE_OUTPUT_DIR", os.path.join(BASE_DIR, "projects"))
os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)

print("🧱 BASE_OUTPUT_DIR =", BASE_OUTPUT_DIR)
print("🧱 Contents of BASE_OUTPUT_DIR:", os.listdir(BASE_OUTPUT_DIR))


chat_sessions = ChatSessions()

from faiss_manager import load_secure_faiss
from faiss_manager import active_paths, manifest_for_index, finalize_staging

# Task 02: ingestion containment. Only explicitly enabled, authorized, bounded
# document ingestion is allowed. URL scraping is disabled pending Task 11's
# redirect/DNS/SSRF protections. Publication staging arrives in Task 19.

def _au_bank_project_dir(project_name: Optional[str] = None) -> str:
    """Resolve the fixed knowledge-base directory for all API routes."""
    # The existing admin form may still identify its project.
    if project_name is not None and project_name != AU_BANK_PROJECT:
        raise HTTPException(status_code=403, detail="Requested project is not available")

    directory = Path(BASE_OUTPUT_DIR).resolve() / AU_BANK_PROJECT
    if directory.is_symlink():
        raise HTTPException(status_code=403, detail="Invalid project path")
    return str(directory)


_INGESTION_LOCK = threading.Lock()
_MAX_DOC_FILES = 20
_MAX_DOC_BYTES = 20 * 1024 * 1024
_DOCUMENT_SIGNATURES = {".pdf": b"%PDF-", ".docx": b"PK\x03\x04"}


def _ingestion_project_dir(project_name: Optional[str] = None) -> str:
    directory = _au_bank_project_dir(project_name)
    if not os.path.isdir(directory):
        raise HTTPException(status_code=400, detail="Project must exist before ingestion")
    return directory


async def _validate_ingestion_uploads(doc_files, metadata_file):
    if len(doc_files or []) > _MAX_DOC_FILES:
        raise HTTPException(status_code=413, detail="Too many documents")
    for upload in list(doc_files or []) + ([metadata_file] if metadata_file else []):
        name = upload.filename or ""
        if not name or any(ord(char) < 32 for char in name) or os.path.basename(name.replace("\\", "/")) != name:
            raise HTTPException(status_code=400, detail="Invalid upload filename")
        extension = os.path.splitext(name)[1].lower()
        if extension not in ({".json"} if upload is metadata_file else _DOCUMENT_SIGNATURES):
            raise HTTPException(status_code=415, detail="Unsupported upload file type")
        # Read bounded content, then rewind so the existing parser can consume it.
        size = 0
        await upload.seek(0)
        while True:
            chunk = await upload.read(min(1024 * 1024, _MAX_DOC_BYTES + 1 - size))
            if not chunk:
                break
            size += len(chunk)
            if size > _MAX_DOC_BYTES:
                raise HTTPException(status_code=413, detail="Uploaded file exceeds 20 MiB")
        await upload.seek(0)
        if size == 0:
            raise HTTPException(status_code=400, detail="Empty upload")
        if upload is not metadata_file:
            signature = _DOCUMENT_SIGNATURES[extension]
            header = await upload.read(len(signature))
            await upload.seek(0)
            if header != signature:
                raise HTTPException(status_code=415, detail="Document contents do not match its file type.")


@app.get("/admin/session")
async def administrator_session(admin=Depends(require_admin)):
    """Verify a bearer token without exposing hashes or enabling ingestion."""
    return {"authenticated": True, "role": "administrator", "identity": admin,
            "staging_enabled": os.environ.get("ENABLE_ADMIN_STAGING", "").lower() == "true", "publication_approved": False}



@app.get("/admin/knowledge-base")
def admin_knowledge_base(response: Response, _admin=Depends(require_admin)):
    """Read the dashboard inventory without changing releases or settings."""
    from faiss_manager import FILES, RELEASE_RE
    from kb_journal import recent_publications
    from kb_operations import recent_staged_releases

    response.headers["Cache-Control"] = "no-store"
    root = Path(_au_bank_project_dir())
    active_release = None
    active_status = "not_published"
    pointer = root / "faiss_active.json"
    if pointer.exists() or pointer.is_symlink():
        try:
            index_dir, _ = active_paths(root)
            active_release = Path(index_dir).name
            active_status = "active"
        except (OSError, RuntimeError, ValueError):
            active_status = "unavailable"

    def release_exists(release):
        if not isinstance(release, str) or not RELEASE_RE.fullmatch(release):
            return False
        directory = root / release
        manifest = Path(manifest_for_index(directory))
        paths = [directory / name for name in (*FILES, "metadata.json")] + [manifest]
        return (
            not directory.is_symlink()
            and not manifest.parent.is_symlink()
            and all(not path.is_symlink() and path.is_file() for path in paths)
        )

    try:
        published = recent_publications(root)
        published_set = set(published)
        staged = [
            release for release in recent_staged_releases()
            if release != active_release and release not in published_set and release_exists(release)
        ]
        previous = [release for release in published if release != active_release and release_exists(release)]
        configuration = None
        settings_path = root / "session_state.json"
        if settings_path.is_symlink():
            raise ValueError("Unsafe chatbot settings path")
        if settings_path.is_file():
            state = load_session(root)
            configuration = {
                key: state.get(key) for key in (
                    "chatbot_title", "initial_message", "quick_questions", "selected_chat_model", "custom_prompt",
                )
            }
            configuration.update(bounded_inference_settings(state))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise HTTPException(status_code=503, detail="Administrator dashboard data is unavailable.") from exc

    return {
        "staging_enabled": os.environ.get("ENABLE_ADMIN_STAGING", "").lower() == "true",
        "active_status": active_status,
        "active_release": active_release,
        "staged_releases": staged,
        "previous_releases": previous,
        "configuration": configuration,
    }


@app.post("/admin/knowledge-base/rollback")
async def admin_rollback_knowledge_base(
    request: Request,
    admin=Depends(require_admin),
):
    """Restore a previously verified AU Bank FAISS release."""
    import json
    import logging
    import re
    from fastapi.concurrency import run_in_threadpool

    if os.environ.get("ENABLE_ADMIN_STAGING", "").lower() != "true":
        raise HTTPException(
            status_code=403,
            detail="Knowledge-base administration is disabled",
        )

    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise HTTPException(status_code=415, detail="JSON required")

    raw = await request.body()

    try:
        payload = json.loads(raw)
    except (ValueError, UnicodeError):
        raise HTTPException(status_code=400, detail="Invalid JSON")

    if not isinstance(payload, dict) or set(payload) != {"target_release"}:
        raise HTTPException(status_code=422, detail="Invalid request fields")

    target = payload["target_release"]

    if not isinstance(target, str) or not re.fullmatch(
        r"faiss_release_[0-9a-f]{32}", target
    ):
        raise HTTPException(status_code=422, detail="Invalid release name")

    if not _INGESTION_LOCK.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Knowledge-base operation already in progress",
        )

    logger = logging.getLogger("kb_admin_audit")

    from kb_operations import (
        KnowledgeBaseBusy,
        record_kb_audit,
    )

    try:
        return await run_in_threadpool(
            _run_admin_rollback_with_lock,
            target,
            admin,
            logger,
            record_kb_audit,
        )
    except KnowledgeBaseBusy:
        raise HTTPException(
            status_code=409,
            detail="Another knowledge-base operation is running",
        )
    finally:
        _INGESTION_LOCK.release()


def _run_admin_rollback_with_lock(
    target, admin, logger, record_kb_audit
):
    from kb_operations import knowledge_base_lock

    with knowledge_base_lock():
        return _execute_admin_rollback_locked(
            target, admin, logger, record_kb_audit
        )


def _execute_admin_rollback_locked(
    target, admin, logger, record_kb_audit
):
    from faiss_manager import active_paths, rollback_release

    previous_release = None

    try:
        domain_folder = _ingestion_project_dir()
        current_dir, _ = active_paths(domain_folder)
        previous_release = os.path.basename(current_dir)

        if target == previous_release:
            record_kb_audit(
                identity=admin,
                action="rollback",
                outcome="already_active",
                previous_release=previous_release,
                target_release=target,
            )
            return {
                "status": "already_active",
                "active_release": target,
            }

        # Reject unknown releases before invoking the FAISS loader.
        # The FAISS manager performs full integrity verification.
        from pathlib import Path as _Path

        target_directory = _Path(domain_folder) / target

        if not target_directory.is_dir() or target_directory.is_symlink():
            raise HTTPException(
                status_code=404,
                detail="Knowledge-base release not found",
            )

        embeddings = get_embeddings()

        rollback_release(
            domain_folder,
            target,
            embeddings,
            identity=admin,
        )

        _load_metadata_index.cache_clear()

        record_kb_audit(
            identity=admin,
            action="rollback",
            outcome="success",
            previous_release=previous_release,
            target_release=target,
        )

        logger.warning(
            "KB_ROLLBACK_SUCCESS previous=%s target=%s",
            previous_release,
            target,
        )

        return {
            "status": "active",
            "previous_release": previous_release,
            "active_release": target,
        }

    except (HTTPException, PermissionError) as exc:
        status_code = exc.status_code if isinstance(exc, HTTPException) else 403
        record_kb_audit(
            identity=admin,
            action="rollback",
            outcome="rejected",
            previous_release=previous_release,
            target_release=target,
            detail=str(status_code),
        )
        if isinstance(exc, PermissionError):
            raise HTTPException(status_code=403, detail="Rollback target is not authorized") from exc
        raise

    except Exception:
        logger.exception(
            "KB_ROLLBACK_FAILED target=%s",
            target,
        )
        record_kb_audit(
            identity=admin,
            action="rollback",
            outcome="failed",
            previous_release=previous_release,
            target_release=target,
        )
        raise HTTPException(
            status_code=500,
            detail="Knowledge-base rollback failed",
        )



class KBApprovalRequest(BaseModel):
    release: str
    source_reviewed: StrictBool = False
    review_reference: str = Field(min_length=8, max_length=500)


@app.post("/admin/knowledge-base/approve-and-activate")
async def approve_and_activate_kb(
    payload: KBApprovalRequest,
    admin: str = Depends(require_admin),
):
    """Approve and activate an independently reviewed FAISS release."""
    from faiss_manager import RELEASE_RE, load_secure_faiss
    from kb_approval import approve_release, require_independent_review
    from kb_activation import activate_release
    from kb_operations import (
        async_knowledge_base_lock,
        KnowledgeBaseBusy,
        record_kb_audit,
    )

    if os.environ.get("ENABLE_ADMIN_STAGING", "").lower() != "true":
        raise HTTPException(
            status_code=403,
            detail="Administrator publication is disabled",
        )

    if not payload.source_reviewed:
        raise HTTPException(
            status_code=422,
            detail="Independent source review confirmation is required",
        )

    review_reference = payload.review_reference.strip()
    if len(review_reference) < 8 or any(ord(char) < 32 for char in review_reference):
        raise HTTPException(status_code=422, detail="A valid review reference is required.")

    if not RELEASE_RE.fullmatch(payload.release):
        raise HTTPException(
            status_code=422,
            detail="Invalid release identifier",
        )

    project_dir = _ingestion_project_dir()

    try:
        async with async_knowledge_base_lock():
            release_dir = Path(project_dir) / payload.release
            manifest = (
                Path(project_dir)
                / "faiss_manifests"
                / (payload.release + ".json")
            )

            if (
                release_dir.is_symlink()
                or not release_dir.is_dir()
                or manifest.is_symlink()
                or not manifest.is_file()
            ):
                raise HTTPException(
                    status_code=404,
                    detail="Release not found",
                )

            require_independent_review(project_dir, payload.release, admin)
            embeddings = get_embeddings()

            # Verify the actual FAISS files before approving.
            load_secure_faiss(
                release_dir,
                embeddings,
                manifest,
            )

            approval_id = approve_release(
                project_dir=project_dir,
                release=payload.release,
                approved_by=admin,
            )

            result = activate_release(
                project_dir=project_dir,
                target_release=payload.release,
                embeddings=embeddings,
                identity=admin,
                action="publish",
            )

            _load_metadata_index.cache_clear()

            record_kb_audit(
                identity=admin,
                action="publish",
                outcome=result["status"],
                previous_release=result.get("previous_release"),
                target_release=payload.release,
                detail=(
                    "approval_id=" + approval_id
                    + "; review_reference=" + review_reference
                ),
            )

            return {
                **result,
                "approval_id": approval_id,
                "approved_by": admin,
                "review_reference": review_reference,
            }

    except KnowledgeBaseBusy:
        raise HTTPException(
            status_code=409,
            detail="Another knowledge-base operation is running",
        )
    except HTTPException:
        raise
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
    except Exception:
        _logging.getLogger(__name__).exception(
            "KB_APPROVAL_ACTIVATION_FAILED release=%s",
            payload.release,
        )
        raise HTTPException(
            status_code=500,
            detail="Knowledge-base approval or activation failed",
        )


@app.post("/preprocess")
async def preprocess(
    project_name: Optional[str] = Form(None),
    doc_files: Optional[List[UploadFile]] = File(None),
    metadata_file: Optional[UploadFile] = File(None),
    links: Optional[str] = Form(None),
    embedding_model: Optional[str] = Form(None),
    chunk_size: int = Form(...),
    chunk_overlap: int = Form(...),
    admin: bool = Depends(require_admin),
):
    # Admin-only ingestion; preprocessing creates an inactive release awaiting approval.
    if os.environ.get("ENABLE_ADMIN_STAGING", "").lower() != "true":
        raise HTTPException(status_code=403, detail="Administrator staging is disabled")
    if links is not None and links.strip():
        raise HTTPException(status_code=403, detail="URL ingestion disabled until SSRF controls are deployed")
    if embedding_model is not None:
        try:
            validate_embedding_model(embedding_model)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not 100 <= chunk_size <= 10000 or not 0 <= chunk_overlap <= chunk_size // 2:
        raise HTTPException(status_code=422, detail="Chunk size must be 100 to 10000 and overlap at most half the chunk size.")
    domain_folder = _ingestion_project_dir(project_name)
    await _validate_ingestion_uploads(doc_files, metadata_file)
    if not doc_files:
        raise HTTPException(status_code=400, detail="At least one approved document is required")
    if metadata_file is None:
        raise HTTPException(status_code=400, detail="Metadata JSON is required.")
    if not _INGESTION_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Another ingestion is in progress")
    from kb_operations import (
        async_knowledge_base_lock,
        KnowledgeBaseBusy,
        record_kb_audit,
    )

    from kb_approval import staging_content_binding
    from faiss_manager import active_paths

    previous_release = None

    try:
        try:
            async with async_knowledge_base_lock():
                try:
                    previous_dir, _ = active_paths(domain_folder)
                    previous_release = os.path.basename(previous_dir)
                except (RuntimeError, ValueError, OSError):
                    pass

                try:
                    result = await _preprocess_authorized(
                        doc_files, metadata_file, chunk_size, chunk_overlap, domain_folder
                    )

                    record_kb_audit(
                        identity=admin,
                        action="stage",
                        outcome="success",
                        previous_release=previous_release,
                        target_release=result["release"],
                        detail=staging_content_binding(domain_folder, result["release"]),
                    )

                    return result

                except Exception:
                    record_kb_audit(
                        identity=admin,
                        action="stage",
                        outcome="failed",
                        previous_release=previous_release,
                    )
                    raise

        except KnowledgeBaseBusy:
            raise HTTPException(
                status_code=409,
                detail="Another knowledge-base operation is running",
            )
    finally:
        _INGESTION_LOCK.release()


async def _preprocess_authorized(doc_files, metadata_file, chunk_size, chunk_overlap, domain_folder):
    try:
        raw_metadata = await metadata_file.read()
        metadata_records = validate_metadata_records(json.loads(raw_metadata.decode("utf-8")))
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise HTTPException(status_code=400, detail="Invalid metadata JSON or source URLs.") from exc

    try:
        staging_directory = os.path.join(domain_folder, "faiss_staging_" + uuid.uuid4().hex)
        await stage_faiss_documents(doc_files, chunk_size, chunk_overlap, staging_directory)
        with open(os.path.join(staging_directory, "metadata.json"), "xb") as handle:
            handle.write(raw_metadata)

        finalized = finalize_staging(domain_folder, staging_directory, get_embeddings())
        return {
            "preprocessing_completed": True,
            "publication_status": "awaiting_approval",
            "message": "Verified FAISS release staged; administrator approval required",
            "release": finalized["release"],
            "release_directory": finalized["release_directory"],
            "project_name": AU_BANK_PROJECT,
            "metadata_enabled": True,
            "metadata": {
                "total_urls": len(metadata_records),
                "distinct_products": len(distinct_products(metadata_records)),
            },
        }
    except DocumentProcessingError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as e:
        _logging.getLogger(__name__).warning("Preprocessing failed (%s)", type(e).__name__)
        raise HTTPException(status_code=500, detail="Preprocessing failed.") from e

@app.post("/select_vectordb")
async def select_vectordb(vectordb: str = Form(...),
    admin: bool = Depends(require_admin),
):
    if vectordb != "FAISS":
        raise HTTPException(status_code=422, detail="Only FAISS is permitted")
    return {"message": f"Vector DB set to: {vectordb}"}

@app.post("/select_chat_model")
async def select_chat_model(
    chat_model: str = Form(...),
    project_name: Optional[str] = Form(None),
    custom_prompt: str = Form(None),
    max_output_tokens: int = Form(1024),  
    initial_message: str = Form("Hello! 👋 How can I help you today?"),
    chatbot_title: str = Form("AI Chat Assistant"),
    top_k: int = Form(8),  
    temperature: float = Form(0.3),
    quick_questions: str = Form(None)  # NEW: JSON-encoded array from the frontend
,
    admin: bool = Depends(require_admin),
):
    if not (128 <= max_output_tokens <= 1024 and 1 <= top_k <= 10 and 0 <= temperature <= 1):
        raise HTTPException(status_code=422, detail="Inference settings outside permitted limits")
    chat_model = validate_chat_model(chat_model)
    _, provider_model = resolve_chat_model(chat_model)
    try:
        configured_model_prices(provider_model)
    except BudgetConfigurationError as exc:
        raise HTTPException(
            status_code=422,
            detail="The selected chat model is unavailable until its pricing is configured.",
        ) from exc
    domain_folder = _au_bank_project_dir(project_name)
    # NEW: parse the quick_questions JSON string into an actual list.
    # Falls back to [] on missing/invalid input rather than raising, since
    # this field is optional and we don't want a bad value to 500 the whole save.
    try:
        parsed_quick_questions = json.loads(quick_questions) if quick_questions else []
        if not isinstance(parsed_quick_questions, list):
            parsed_quick_questions = []
    except (json.JSONDecodeError, TypeError):
        parsed_quick_questions = []

    print(f"✅ Value of k: {top_k} & Temperature: {temperature}")
    print(f"✅ Chat model set: {chat_model}, Prompt: {custom_prompt}, Max Tokens: {max_output_tokens}")
    print(f"📝 Title: {chatbot_title}, Initial Message: {initial_message}")
    print(f"❓ Quick Questions: {parsed_quick_questions}")

    session_file = os.path.join(domain_folder, "session_state.json")
    if os.path.exists(session_file):
        loaded_session = load_session(domain_folder)
    else:
        loaded_session = {}

    # Update loaded session
    loaded_session["selected_chat_model"] = chat_model
    loaded_session["custom_prompt"] = custom_prompt
    loaded_session["max_output_tokens"] = max_output_tokens  # NEW
    loaded_session["initial_message"] = initial_message
    loaded_session["chatbot_title"] = chatbot_title
    loaded_session["top_k"] = top_k
    loaded_session["temperature"] = temperature
    loaded_session["quick_questions"] = parsed_quick_questions  # NEW


    # Save back to file
    os.makedirs(domain_folder, exist_ok=True)
    save_session(domain_folder, loaded_session)

    print(f"💾 [STATE] ➤ Chat model saved in session state at: {session_file}")

    return {"message": "Chat model and max_output_tokens set."}


# ---------------------------- 💬 CHAT Endpoint ---------------------------- #
class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    conversation_id: Optional[str] = Field(default=None, max_length=128)

from fastapi import FastAPI, Request, HTTPException
from langdetect import detect
from datetime import datetime


from functools import lru_cache


@lru_cache(maxsize=4)
def _load_metadata_index(
    index_dir, faiss_mtime,
    docstore_mtime, mapping_mtime, manifest_mtime
):
    manifest = manifest_for_index(index_dir)

    embeddings = get_embeddings()
    store = load_secure_faiss(index_dir, embeddings, manifest)
    return embeddings, store



# Dedicated authoritative sources. The uploaded PDF is bundled alongside the backend.
AU_LEA_PDF_URL = "https://www.au.bank.in/pdf/contact-us/point-of-contacts-for-law-enforcement-and-intelligence-agencie.pdf"
AU_ABOUT_URL = "https://www.au.bank.in/about-us"
AU_FIXED_DEPOSIT_PATH = "/personal-banking/term-deposits/fixed-deposits"

def _is_lea_query(question):
    q = str(question).lower()
    return bool(re.search(r"\b(lea|leas|law enforcement|intelligence agenc(?:y|ies)|ncrp|cyber police|police notice|police requisition)\b", q))

def _is_branch_count_query(question):
    q = str(question).lower()
    return bool(re.search(r"\b(branch|branches)\b", q) and
                re.search(r"\b(how many|number|total|count|network)\b", q))

@lru_cache(maxsize=1)
def _lea_pdf_text():
    path = os.path.join(BASE_DIR, "lea_source.txt")
    if not os.path.isfile(path):
        raise FileNotFoundError("Bundled LEA PDF extraction missing: " + path)
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()

def _source_grounded_special_answer(question, loaded_session, response_language, faiss_index_dir):
    from inference import run_chat_model, append_web_sources
    if _is_lea_query(question):
        evidence = _lea_pdf_text()
        if not evidence.strip():
            raise SearchServiceError("The law-enforcement contact document is empty.")
        instructions = ("Answer ONLY from the official AU Bank law-enforcement contact PDF. "
                        "Give only the requested names, email addresses, phone numbers or escalation contacts. "
                        "Do not invent any details or discuss unrelated services. "
                        + answer_language_instruction(response_language, question))
        result = run_chat_model(loaded_session.get("selected_chat_model"), evidence[:12500],
                                question, [], custom_instructions=instructions,
                                max_output_tokens=1100, temperature=0)
        return append_web_sources(clean_customer_text(result), [AU_LEA_PDF_URL], question=question)
    if _is_branch_count_query(question):
        # About Us was checked in the supplied DOCX. Its dynamic counters
        # appear as literal zero, NOT an actual branch count.
        return ("The scraped AU Bank About Us page does not provide a verifiable "
                "numeric branch count: its dynamic counters were captured as 0. "
                "Please check the official About Us page for the latest figure.\n\n"
                "Related search results:\n" + AU_ABOUT_URL)
    return None

def strip_social_links(reply):
    """Defense in depth: social replies must never expose citations or URLs."""
    if not isinstance(reply, str):
        return reply
    # Remove an entire related-results/sources section, if generated.
    reply = re.split(r"(?im)^\s*(?:Related search results|Sources)\s*:\s*$", reply, maxsplit=1)[0]
    reply = re.sub(r"\[[^\]\n]*\]\(https?://[^)]+\)", "", reply)
    reply = re.sub(r"https?://[^\s<>]+", "", reply)
    return clean_customer_text(reply).strip()


def conversational_social_reply(question, chat_model, response_language):
    """LLM-based conversational gate: no fixed greeting phrase list.

    Returns None for substantive banking requests and unrelated questions.
    """
    from inference import run_chat_model, get_current_datetime
    now_ist = get_current_datetime()
    rules = (
        "You are a narrow conversational intent classifier for AU Bank's chatbot. "
        "Classify the current message into SOCIAL, BANKING, or OTHER. "
        "SOCIAL includes greetings, checking how the assistant is, thanks, farewells, "
        "and short courteous small talk that does not request unrelated factual content. "
        "BANKING includes any question or request about banking, AU Bank, products, "
        "accounts, loans, deposits, cards, and their follow-ups, EVEN IF it begins with a greeting. "
        "OTHER includes requests about unrelated subjects, such as movies, sports, recipes, or coding. "
        "Return ONLY one of these exact words: SOCIAL, BANKING, OTHER. "
        "Do not answer the message."
    )
    classification = run_chat_model(
        chat_model, "", question, [], custom_instructions=rules,
        max_output_tokens=160, temperature=0)
    label = str(classification).strip().upper()
    if label != "SOCIAL":
        return None
    language_rule = answer_language_instruction(response_language, question)
    reply_rules = (
        "You are Auro, AU SFB's friendly, professional banking assistant. "
        "Respond naturally, with a little personality, to the user's SOCIAL message, in 1-3 short sentences. "
        "React to what the user actually said; a casual how-are-you deserves a friendly answer "
        "and a conversational follow-up, not a generic product menu. "
        "Acknowledge celebrations and difficult moments. For insults, remain calm, set polite boundaries, and offer help. "
        "Do not answer unrelated factual questions or pretend to have human experiences. "
        "Gently invite a banking question, but do not repeat a robotic scope disclaimer. "
        "Use the current Indian time to validate time-of-day greetings. "
        f"The current time in Asia/Kolkata is {now_ist}. "
        "Morning is 05:00-11:59, afternoon 12:00-16:59, evening 17:00-20:59, "
        "and late night 21:00-04:59. If the user's time-of-day greeting is wrong, "
        "politely use the correct greeting without lecturing them. "
        "If the greeting is correct, reciprocate it. "
        "For late-night conversational openings, a simple Hello is appropriate; "
        "respond naturally to Good night as a farewell if that is the user's intent. "
        "Do not include URLs, sources, markdown, or financial claims. " + language_rule
    )
    # Reasoning-capable models may spend the entire output budget on reasoning.
    # Never return an empty assistant message to the frontend.
    try:
        reply = run_chat_model(
            chat_model, "", question, [], custom_instructions=reply_rules,
            max_output_tokens=450, temperature=0.25)
        reply = strip_social_links(reply or "")
        if reply:
            return reply
    except (SearchServiceError, BudgetConfigurationError, BudgetExceeded, ProviderConfigurationError):
        raise
    except Exception as exc:
        print("[SOCIAL] Generation failed:", repr(exc))

    # Safe, non-factual fallback; no source retrieval is needed for small talk.
    if response_language in ("hi", "hi-Latn"):
        return ("नमस्कार! AU Bank से जुड़ी किसी जानकारी में मैं आपकी कैसे मदद कर सकता हूँ?"
                if response_language == "hi" else
                "Namaskar! AU Bank se judi kisi jaankari mein main aapki kaise madad kar sakta hoon?")
    return "Hello! I'm here to help with your AU Bank questions. How can I assist you?"


def run_scope_reply(question, chat_model, language_instruction):
    from inference import run_chat_model
    return run_chat_model(
        chat_model=chat_model, context="", question=question, chat_history=[],
        custom_instructions=(
            "This question is outside the AU Bank chatbot's scope. "
            "Reply briefly and politely that you can help with AU Bank products "
            "and services, such as accounts, deposits, loans, and cards. "
            "Do not answer the unrelated question. End with a friendly invitation "
            "such as: Would you like to know about any of them? "
            "Do not ask which specific product the user means. " + language_instruction),
        max_output_tokens=120, temperature=0)


def retrieval_query_in_english(question, chat_model):
    """Semantic query rewrite only; never replace the customer's original wording."""
    from inference import run_chat_model
    # A single selected-model call for translation and retrieval normalization.
    try:
        result = run_chat_model(
            chat_model=chat_model, context="", question=question, chat_history=[],
            custom_instructions=(
                "TASK: Translate/rewrite the USER QUESTION into a short, precise English "
                "banking search query. Preserve all product names, conditions, customer "
                "types, amounts, tenure, and the exact intent. Translate Gujarati, Hindi, "
                "Hinglish and any other language. Output ONLY the English search query; "
                "no explanations, no answers, no quotes, no markdown."
            ), max_output_tokens=180, temperature=0)
        result = str(result).strip().strip('\"')
        if result and len(result) < 600 and not result.startswith('{'):
            return result
    except Exception as exc:
        print('[MULTILINGUAL] Query rewrite failed; using original:', exc)
    return question


# Deterministic script-first language selection. langdetect is unreliable for
# short banking inputs (e.g. "I want PL" can be mislabeled as Swahili).
_SCRIPT_LANGUAGES = (
    (r"[\u0A80-\u0AFF]", "gu"), (r"[\u0900-\u097F]", "hi"),
    (r"[\u0A00-\u0A7F]", "pa"), (r"[\u0980-\u09FF]", "bn"),
    (r"[\u0B80-\u0BFF]", "ta"), (r"[\u0C00-\u0C7F]", "te"),
    (r"[\u0C80-\u0CFF]", "kn"), (r"[\u0D00-\u0D7F]", "ml"),
    (r"[\u0600-\u06FF]", "ur"),
)
_ROMANIZED_HINDI = re.compile(
    r"\b(?:mujhe|mera|meri|mere|kaise|kya|kitna|kitni|chahiye|chaiye|chahie|konse|kaunse|honge|batao|"
    r"bataiye|(?:iske|uske|ke)\s+liye|mein|nahi|hai|hain|karna|karo|sabse|zyada|"
    r"khata|kholna|chahata|chahta)\b", re.I)

def detect_input_language(message):
    text = str(message or '').strip()
    for pattern, code in _SCRIPT_LANGUAGES:
        if re.search(pattern, text):
            return code
    if _ROMANIZED_HINDI.search(text):
        return 'hi-Latn'
    # Latin script defaults to English. Do NOT run probabilistic langdetect
    # on short English messages, acronyms or product abbreviations.
    if re.search(r'[A-Za-z]', text):
        return 'en'
    return 'en'


def enforce_answer_language(answer, code, original_question, chat_model):
    """Repair obvious model language drift without modifying verified source URLs."""
    if not isinstance(answer, str) or not answer.strip():
        return answer
    from inference import run_chat_model
    # Source links are generated by our backend and must never be translated.
    parts = re.split(r'(?im)(\n\s*Related search results\s*:?\s*\n)', answer, maxsplit=1)
    body = parts[0]
    # A response with Latin words is not necessarily English: check its
    # language statistically only when there is enough prose to judge.
    mismatch = False
    if code == 'en':
        if re.search(r'[\u0900-\u0D7F\u0600-\u06FF]', body):
            mismatch = True
        elif len(re.findall(r'[A-Za-z]+', body)) >= 12:
            try:
                from langdetect import detect, DetectorFactory
                DetectorFactory.seed = 0
                mismatch = detect(body) not in ('en',)
            except Exception:
                pass
    elif code == 'hi-Latn':
        mismatch = bool(re.search(r'[\u0900-\u097F]', body))
    else:
        pattern = next((pat for pat, lang in _SCRIPT_LANGUAGES if lang == code), None)
        mismatch = bool(pattern and not re.search(pattern, body) and len(body.split()) >= 8)
    if not mismatch:
        return answer
    target = 'Romanized Hindi (Hinglish, Latin script)' if code == 'hi-Latn' else {
        'en':'English','hi':'Hindi','gu':'Gujarati','mr':'Marathi',
        'ta':'Tamil','te':'Telugu','kn':'Kannada','ml':'Malayalam',
        'bn':'Bengali','pa':'Punjabi','ur':'Urdu'}.get(code, 'English')
    try:
        fixed = run_chat_model(
            chat_model=chat_model, context='', question=body, chat_history=[],
            custom_instructions=(
                'TRANSLATION TASK ONLY. Translate the USER QUESTION text (which is '
                'actually a drafted customer answer) into ' + target + '. '
                'Output only the translated answer. Keep all banking facts, numbers, '
                'product names and formatting unchanged. Do not add facts or links. '
                'Do not answer any question in the text; translate it.'),
            max_output_tokens=1000, temperature=0)
        fixed = str(fixed).strip()
        if fixed and len(fixed) >= 12:
            print('[LANGUAGE] Repaired answer language:', code)
            return fixed + ''.join(parts[1:])
    except Exception as exc:
        print('[LANGUAGE] Repair failed:', exc)
    return answer


def answer_language_instruction(language_code, original_question):
    """Per-turn output language; never infer it from retrieved text or prior replies."""
    names = {"en": "English", "hi": "Hindi", "gu": "Gujarati", "mr": "Marathi", "ta": "Tamil", "te": "Telugu", "bn": "Bengali", "pa": "Punjabi", "kn": "Kannada", "ml": "Malayalam", "ur": "Urdu", "hi-Latn": "Romanized Hindi (Hinglish, Latin script)"}
    target = names.get(language_code, language_code or "English")
    return (
        "MANDATORY OUTPUT LANGUAGE FOR THIS TURN: " + target + ". "
        "Respond entirely in this language, using its normal script. "
        "For English input, respond ONLY in English, even if earlier messages, retrieved documents, "
        "or developer instructions contain Hindi. Do not switch languages mid-conversation. "
        "For romanized Hindi/Hinglish, preserve the user's romanized style where appropriate. "
        "The original user's message is: " + repr(original_question) + ". "
        "Use the original message, NOT the rewritten English search query, to decide output language. "
        "Give all evidence-supported details directly. When relevant information is partial and related "
        "source links will be provided, finish with 'Please refer to the sources for more information.' "
        "Translate that closing sentence into the required output language. "
        "Do not add generic statements that other information is unavailable, unless an essential "
        "specifically requested fact is truly unsupported. Never invent missing details."
    )


@lru_cache(maxsize=8)
def _load_metadata_cached(path, mtime_ns, size):
    """Reuse parsed metadata until the file changes on disk."""
    return load_metadata(path)




def _fd_question_intent(question):
    q = str(question or "").lower()
    is_fd = bool(re.search(r"\b(fd|fixed[ -]?deposits?|term[ -]?deposits?)\b", q))
    return {
        "fd": is_fd,
        "calculator": is_fd and bool(re.search(r"\b(calculat(?:e|or|ion)|estimate|maturity amount|returns?)\b", q)),
        "manage": bool(re.search(r"\b(manage|update|modify|change|close|renew|download|certificate|existing|track|status|premature|withdraw)\b", q)),
        "apply": bool(re.search(r"\b(open|book|apply|start|create|invest|new fd)\b", q)),
        "eligibility": bool(re.search(r"\b(eligib|qualif|who can)\b", q)),
        "documents": bool(re.search(r"\b(documents?|paperwork|kyc|proof)\b", q)),
        "green": bool(re.search(r"\bgreen[ -]?(?:fd|fixed[ -]?deposit)\b", q)),
        "bulk": bool(re.search(r"\bbulk[ -]?(?:fd|fixed[ -]?deposit)\b", q)),
        "variants": bool(re.search(r"\b(types?|variants?|compare|comparison|versus|vs)\b", q)),
    }


def _intent_profile(question):
    q = str(question or "").lower()
    return {
        "calculator": bool(re.search(r"\b(?:calculator|calculate|calculation)\b", q)),
        "documents": bool(re.search(r"\b(?:documents?|documentation|paperwork|kyc|proofs?|salary slip)\b", q)),
        "eligibility": bool(re.search(r"\b(?:eligib\w*|qualif\w*|who can)\b", q)),
        "activation": bool(re.search(r"\b(?:enable|activat\w*|register|registration|set\s*up|first.time)\b", q)),
        "opening": bool(re.search(r"\b(?:open|opening|apply|application|book|start)\b", q)),
        "servicing": bool(re.search(r"\b(?:manage|update|modify|close|renew|download|certificate|existing|track|status|premature|withdraw|block|replace|reset|activate|upgrade|redeem|repay|foreclose)\b", q)),
        "rates": bool(re.search(r"\b(?:rates?|interest|yield)\b", q)),
        "specialized": bool(re.search(r"\b(?:self.employed|freelanc\w*|without\s+(?:a\s+)?salary|nri|nre|green fd|bulk fd)\b", q)),
    }


def _page_relevance(question, record, product):
    """Conservative intent-aware score; does not treat incidental keyword mentions as evidence."""
    from urllib.parse import urlsplit
    q = str(question or "").lower()
    intent = _intent_profile(q)
    path = urlsplit(record["url"]).path.lower()
    summary = record.get("summary", "").lower()
    category = str(record.get("category", "")).lower()
    p = str(product or "").lower()
    score = 0.0
    if category == "main": score += 18
    if "/blogs/" in path: score -= 25
    if "/exclusive-news" in path: score -= 90
    if "/support/" in path: score -= 4
    if path in ("/loans", "/personal-banking/loans", "/interest-rate", "/interest-rates"):
        score -= 35
    if "crowdfunding" in path or "commercial-and-small-finance" in path: score -= 75
    if intent["documents"]:
        if re.search(r"document|kyc|salary.slip|paperwork|proof", path): score += 35
        if re.search(r"document|kyc|proof", summary): score += 10
        if "personal-loan" in path and "/blogs/" not in path: score += 48
        if not intent["specialized"] and re.search(r"without.salary|self.employed|freelanc", path): score -= 95
    if intent["eligibility"]:
        if re.search(r"eligib|qualif|criteria|requirement", path): score += 65
        if re.search(r"eligib|qualif|criteria", summary): score += 12
    if intent["activation"]:
        if re.search(r"activat|enable|registr|first.time|set.up|login|netbanking", path): score += 45
        if re.search(r"activat|enable|registr|set up", summary): score += 16
        if "digital-transactions-limit" in path: score -= 85
        if "/blogs/" in path: score -= 45
    if intent["opening"]:
        if re.search(r"open|apply|application|book", path): score += 50
        if re.search(r"open|apply|application|video kyc", summary): score += 12
        if "savings-account" in path and "/support/" not in path: score += 50
    if intent["calculator"]:
        if "calculator" in path: score += 110
        else: score -= 18
    if intent["rates"] and "interest-rate" in path: score += 38
    if not intent["servicing"] and re.search(r"interest.certificate|download|view.or.update|update.your.pan|error", path): score -= 75
    if not intent["specialized"] and re.search(r"nri.or.nre|nr.customer|green.fd|bulk.fd", path): score -= 65
    if "msme" in p:
        if re.search(r"msme|micro.small|small.business|business.loan|secured.business", path): score += 35
        if not re.search(r"msme|business.loan|secured.business|small.enterprise|micro.enterprise", path + " " + summary): score -= 65
    if "netbanking" in p or "net_banking" in p:
        if re.search(r"netbanking|net.banking|internet.banking", path): score += 55
        if not re.search(r"netbanking|net banking|internet banking", path + " " + summary): score -= 60
    return score


def _select_intent_sources(question, product, records, available_urls, candidates, limit=4):
    """Use indexed, product-matching pages; refuse irrelevant fallbacks."""
    from metadata_router import canonical_product
    from urllib.parse import urlsplit
    available = {normalize_url(u) for u in available_urls}
    target = canonical_product(product)
    aliases = {target}
    if target == "msme_loan":
        aliases.add("msme_business_loan")
    if target in {"netbanking", "au_net_banking", "net_banking", "au_0101_netbanking"}:
        # Metadata uses au_net_banking; LLM/canonicalizer may return netbanking.
        # Match both catalog identifiers without changing the routed product.
        aliases.update({"netbanking", "au_net_banking", "net_banking", "au_0101_netbanking"})
    pool = [r for r in records if normalize_url(r["url"]) in available
            and any(canonical_product(p) in aliases for p in r.get("product", []))]
    base = {normalize_url(r["url"]): float(r.get("score", 0)) for r in candidates}
    # Include pages beyond top-12 semantic candidates, but do not invent any source.
    ranked = sorted(pool, key=lambda r: (_page_relevance(question, r, product)
                     + min(15, base.get(normalize_url(r["url"]), 0)*12)), reverse=True)
    intent = _intent_profile(question)
    if intent["activation"] and "netbanking" in str(product).lower():
        ranked = [r for r in ranked if (
                      re.search(r"netbanking|net.banking|internet.banking|registration|activation", r["url"], re.I)
                      or re.search(r"(?:enable|activate|register|registration|set up).{0,75}(?:netbanking|net banking|internet banking)", r["summary"], re.I))
                  and not re.search(r"/blogs/|digital-transactions-limit", r["url"], re.I)]
    if intent["eligibility"] and "msme" in str(product).lower():
        ranked = [r for r in ranked if re.search(r"msme|business.loan|secured.business|small.enterprise|micro.enterprise", r["url"] + " " + r["summary"], re.I)
                  and not re.search(r"/blogs/(?:what-is-crowdfunding|difference-between-commercial)|exclusive-news", r["url"], re.I)]
        ranked.sort(key=lambda r: (int("msme-business-loan-documents-and-eligibility" in r["url"]),
                                   _page_relevance(question, r, product)), reverse=True)
    if intent["documents"] and "personal_loan" in str(product):
        # Documentation questions require pages about DOCUMENTS, not how to
        # click Apply in an app. Keep the primary product page and indexed
        # document/KYC-specific resources; don't pad with generic pages.
        def document_evidence_page(r):
            url = r["url"].lower()
            summary = r.get("summary", "").lower()
            if re.search(r"/savings-account/|company-secretaries|/apply-now/|/au-0101-app|/business/loans/apply-for-loan/", url):
                return False
            if re.search(r"without.salary|self.employed|freelanc", url) and not intent["specialized"]:
                return False
            if url.rstrip("/").endswith("/personal-banking/personal-loan"):
                return True
            # Strong product + documentation signals must coexist.
            is_personal = bool(re.search(r"personal[-_ ]loan", url + " " + summary))
            is_docs = bool(re.search(r"document|documentation|kyc|proof|salary.slip|bank.statement|paperwork", url + " " + summary))
            return is_personal and is_docs
        ranked = [r for r in ranked if document_evidence_page(r)]
        ranked.sort(key=lambda r: (
            int(bool(re.search(r"personal.loan.{0,55}(?:documents?|documentation|kyc)|(?:documents?|documentation|kyc).{0,55}personal.loan", r["url"].lower()))),
            int(r["url"].lower().rstrip("/").endswith("/personal-banking/personal-loan")),
            _page_relevance(question, r, product)
        ), reverse=True)
    if intent["documents"] and "personal_loan" in str(product):
        ranked = [r for r in ranked if not re.search(r"/savings-account/|company-secretaries|/au-0101-app|/apply-for-personal-loan-on-au-0101", r["url"], re.I)]
        ranked.sort(key=lambda r: (int(r["url"].endswith("/personal-banking/personal-loan")),
                                   _page_relevance(question, r, product)), reverse=True)
    if intent["opening"] and "savings_account" in str(product):
        ranked = [r for r in ranked if not re.search(r"/blogs/(?:open-2-savings|open-child-first|open-minor|open-kids)", r["url"], re.I)]
    if intent["documents"] and not intent["specialized"] and "personal_loan" in str(product):
        ranked = [r for r in ranked if not re.search(r"without.salary|self.employed|freelanc", r["url"], re.I)]
    result, seen = [], set()
    for r in ranked:
        path = urlsplit(r["url"]).path.lower().rstrip("/")
        key = "interest-rate-directory" if path in ("/interest-rate", "/interest-rates") else path
        if key in seen: continue
        seen.add(key)
        result.append(r["url"])
        if len(result) >= limit: break
    return result


# Customer-care details supplied in the AppSec/UAT issue register. Keep these
# deterministic so the model cannot omit addresses or invent alternatives.
_AU_SUPPORT_EMAILS = (
    ("Customer Care", "customercare@aubank.in"),
    ("Credit Cards", "creditcard.support@aubank.in"),
    ("Premium Credit Cards", "creditcard.priority@aubank.in"),
    ("Commercial Credit Cards", "corpcc.support@aubank.in"),
    ("NRI Services", "nriservices@aubank.in"),
    ("Investor Relations", "investorrelations@aubank.in"),
    ("Media Queries", "media@aubank.in"),
)
_AU_CARE_PHONE = "1800 1200 1200"


def _contact_request(question):
    q = str(question or "").lower()
    wants_contact = bool(re.search(r"\b(contact|customer\s*(?:care|support)|helpline|call|phone|email|e-mail|mail\s*id|reach|complaint|sampark)\b", q))
    wants_bank = bool(re.search(r"\b(au|bank|banking|card|nri|investor|media|customer)\b", q))
    return wants_contact and wants_bank


def _official_contact_answer(question):
    q = str(question or "").lower()
    categories = []
    if re.search(r"\b(premium|priority)\b", q):
        categories = ["Premium Credit Cards"]
    elif re.search(r"\b(commercial|corporate)\b", q) and "card" in q:
        categories = ["Commercial Credit Cards"]
    elif re.search(r"\bcredit\s*card", q):
        categories = ["Credit Cards"]
    elif re.search(r"\bnri\b", q):
        categories = ["NRI Services"]
    elif re.search(r"\binvestor", q):
        categories = ["Investor Relations"]
    elif re.search(r"\bmedia|press\b", q):
        categories = ["Media Queries"]
    else:
        categories = [label for label, _ in _AU_SUPPORT_EMAILS] if re.search(r"\b(email|e-mail|mail)\b", q) else ["Customer Care"]
    lines = ["You can contact us through:",
             f"Phone (Customer Care): {_AU_CARE_PHONE}", "Email:"]
    lines.extend(f"- {label}: {address}" for label, address in _AU_SUPPORT_EMAILS if label in categories)
    return "\n".join(lines)


_RELATED_STOPWORDS = set("the a an and or for to of in on at is are can i my me how what do does get want need please through with from au bank small finance account accounts card cards apply application new service services help using via mujhe mera meri hai karna ka ki ke ko se apna apni kya".split())
_RELATED_SYNONYMS = {
    'debit': {'debit', 'atm'}, 'atm': {'debit', 'atm'},
    'credit': {'credit'}, 'upgrade': {'upgrade', 'upgradation', 'upgrading'},
    'xpress': {'xpress', 'express'}, 'emi': {'emi', 'instalment', 'installment'},
    'cheque': {'cheque', 'checkbook'}, 'book': {'book', 'checkbook'},
    'email': {'email', 'contact'}, 'contact': {'contact', 'customer', 'care'},
}


def _related_topic_tokens(text):
    raw = re.findall(r"[a-z0-9]+", str(text or '').lower())
    return {w for w in raw if len(w) > 2 and w not in _RELATED_STOPWORDS}


def _directly_related_page(question, record):
    """Strictly match the requested banking service, not incidental metadata mentions.

    Used ONLY to populate Related Pages; answer retrieval/generation is unchanged.
    """
    from urllib.parse import urlsplit
    q = str(question or "").lower()
    path = urlsplit(record["url"]).path.lower()
    summary = str(record.get("summary", "")).lower()
    title = path.replace("-", " ").replace("_", " ")
    text = title + " " + summary[:650]

    # Never recommend maintenance notices, unrelated promotions, or generic news.
    if re.search(r"downtime|scheduled.system.upgrade|maintenance|exclusive.news", path):
        return False

    # Explicit service intents require a page ABOUT that exact service.
    # Requiring the service in the URL prevents incidental mentions in summaries
    # from surfacing unrelated product pages.
    card_upgrade = bool(re.search(r"\b(?:upgrad\w*)\b", q) and
                        re.search(r"\b(?:credit\s*card|card)\b", q))
    if card_upgrade:
        return bool(re.search(r"credit.card|credit.cards|card", path) and
                    re.search(r"upgrad", path))

    debit_apply = bool(re.search(r"\bdebit\s*card\b", q) and
                       re.search(r"\b(?:apply|application|request|new|issue|issuance|karna|chahiye)\b", q))
    if debit_apply:
        return bool(re.search(r"debit.card", path) and
                    re.search(r"apply|application|request|issu|new.card", path))

    if re.search(r"\b(?:xpress|express)\s*emi\b", q):
        return bool(re.search(r"(?:xpress|express)[-_ ]*emi", path))

    if _contact_request(q):
        return bool(re.search(r"contact|customer.care|support|reach.us|email|helpline", title))

    if re.search(r"\bdebit\s*card\b", q) and re.search(r"currency|forex|cross.currency|credit.card", title):
        return False
    if re.search(r"\b(?:debit\s*card|credit\s*card)\b", q) and re.search(
            r"exclusive.offerings|identify.genuine.bank.calls|find.debit.card.number", path):
        return False

    tokens = _related_topic_tokens(q)
    if not tokens:
        return False
    evidence = _related_topic_tokens(text)
    expanded = set(tokens)
    for token in tokens:
        expanded.update(_RELATED_SYNONYMS.get(token, ()))
    # A broad product keyword alone is not sufficient evidence of a match.
    return bool(expanded & evidence)

def _related_metadata_urls(question, products, ranked_by_product,
                           selected_by_product, indexed_urls, records, max_related=5):
    """Only show intent-relevant indexed resources; fewer than five is fine."""
    from metadata_router import canonical_product
    from urllib.parse import urlsplit
    available = {normalize_url(u) for u in indexed_urls}
    product_ids = {canonical_product(p) for p in products}
    if "msme_loan" in product_ids: product_ids.add("msme_business_loan")
    if product_ids.intersection({"au_net_banking", "netbanking", "net_banking", "au_0101_netbanking"}): product_ids.update({"au_net_banking", "netbanking", "net_banking", "au_0101_netbanking"})
    candidates = [r for r in records if normalize_url(r["url"]) in available
                  and any(canonical_product(p) in product_ids for p in r.get("product", []))]
    if product_ids.intersection({"au_net_banking", "netbanking", "net_banking", "au_0101_netbanking"}):
        # Metadata tags may differ from the router's chosen canonical name.
        # Restrict the fallback to verified indexed NetBanking paths.
        existing = {normalize_url(r["url"]) for r in candidates}
        for r in records:
            url = normalize_url(r["url"])
            path = urlsplit(url).path.lower()
            if (url in available and url not in existing and
                    ("netbanking" in path or "net-banking" in path)):
                candidates.append(r)
                existing.add(url)
    base = {normalize_url(c["url"]): c.get("score", 0)
            for ranked in ranked_by_product.values() for c in ranked}
    ranked = sorted(candidates, key=lambda r: max(_page_relevance(question, r, p) for p in products)
                    + min(15, base.get(normalize_url(r["url"]), 0)*12), reverse=True)
    result, seen = [], set()
    intent = _intent_profile(question)
    for r in ranked:
        path = urlsplit(r["url"]).path.lower().rstrip("/")
        key = "interest-rate-directory" if path in ("/interest-rate", "/interest-rates") else path
        score = max(_page_relevance(question, r, p) for p in products)
        if score < 0 or key in seen or not _directly_related_page(question, r): continue
        if intent["opening"] and "savings_account" in product_ids and re.search(r"/blogs/(?:open-2-savings|open-child-first|open-minor|open-kids)", path): continue
        if intent["documents"] and "au_personal_loan" in product_ids:
            if re.search(r"/savings-account/|company-secretaries|/au-0101-app|/apply-now/|/business/loans/apply-for-loan/", path): continue
            if not (path == "/personal-banking/personal-loan" or (
                re.search(r"personal.loan", path) and re.search(r"document|documentation|kyc|proof|salary.slip", path + " " + r.get("summary", "").lower())
            )): continue
        if not intent["servicing"] and re.search(r"interest.certificate|download|view.or.update|update.your.pan|error", path): continue
        if not intent["specialized"] and re.search(r"nri.or.nre|nr.customer|green.fd|bulk.fd", path): continue
        if intent["activation"] and re.search(r"/blogs/|digital-transactions-limit", path): continue
        if intent["eligibility"] and "msme" in " ".join(products).lower() and re.search(r"/blogs/(?:what-is-crowdfunding|difference-between-commercial)|exclusive-news", path): continue
        seen.add(key); result.append(r["url"])
        if len(result) >= max_related: break
    return result


def _contextual_ctas(question, candidate_urls, source_urls=(), max_ctas=2):
    """Action buttons must target the exact official product/service page.

    Never turn an informational blog or cross-sold account into an application CTA.
    """
    intent = _intent_profile(question)
    q = str(question or "").lower()
    is_savings = bool(re.search(r"\bsavings?\s+accounts?\b", q))
    is_personal_loan = bool(re.search(r"\bpersonal\s+loans?\b", q))
    is_fd = bool(re.search(r"\b(?:fd|fixed\s+deposits?)\b", q))
    is_netbanking = bool(re.search(r"\b(?:net\s*banking|internet\s+banking)\b", q))
    actions = []
    for url in candidate_urls:
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.hostname not in ("au.bank.in", "www.au.bank.in"):
            continue
        path = parts.path.lower().rstrip("/")
        if "/blogs/" in path or "/support/" in path:
            continue
        entry = None
        if is_savings and intent["opening"] and path == "/personal-banking/savings-account":
            entry = (100, "Explore Savings Accounts", "explore_savings_accounts")
        elif is_personal_loan and path == PERSONAL_LOAN_PATH:
            if intent["documents"]:
                entry = (100, "View Personal Loan Details", "view_personal_loan")
            elif intent["opening"]:
                entry = (90, "Explore Personal Loan", "explore_personal_loan")
        elif is_fd and intent["opening"] and path in (
            AU_FIXED_DEPOSIT_PATH, AU_FIXED_DEPOSIT_PATH + "/regular-fixed-deposits",
        ):
            entry = (110, "Open a Fixed Deposit", "open_fixed_deposit")
        elif is_fd and path.endswith("/fd-calculator"):
            # Rate queries should offer the calculator as a useful next step too.
            entry = (100 if intent["calculator"] else 85,
                     "Calculate FD Returns", "calculate_fd_returns")
        elif is_fd and path == "/interest-rates/fixed-deposit-interest-rates":
            entry = (95 if not intent["calculator"] else 70,
                     "View FD Interest Rates", "view_fd_interest_rates")
        elif is_netbanking and intent["activation"] and path in (
            "/personal-banking/digital-banking/au-0101/au-0101-netbanking",
            "/personal-banking/digital-banking/online-banking/au-mobile/steps-to-register-au-mobile",
        ):
            entry = (90, "Set Up NetBanking", "setup_netbanking")
        elif path.startswith((CARDS_PATH + "/", "/premium-banking/credit-cards/")) and path.endswith("credit-card"):
            entry = (85, "View Card Details", "view_card_" + path.rsplit("/", 1)[-1])
        elif path == CARDS_PATH:
            entry = (75, "Compare Credit Cards", "compare_credit_cards")
        if entry:
            priority, label, action = entry
            actions.append((priority, {"label": label, "action": action, "url": url}))
    result, used = [], set()
    for _, item in sorted(actions, key=lambda x: -x[0]):
        if item["action"] not in used:
            used.add(item["action"])
            result.append(item)
        if len(result) >= max_ctas: break
    if not result:
        url = next((url for url in source_urls if is_approved_source_url(url)), None)
        if url:
            result.append({"label": "Read More", "action": "read_more", "url": url})
    return result


@dataclass
class RetrievedAnswer:
    text: str
    related_urls: list[str]
    question: str
    action_urls: tuple[str, ...] = ()


def _split_answer_sources(answer):
    parts = re.split(r"(?im)^\s*Related search results\s*:\s*$", answer or "", maxsplit=1)
    links = parts[1].splitlines() if len(parts) > 1 else []
    urls = (line.strip() for line in links)
    return parts[0].rstrip(), list(dict.fromkeys(url for url in urls if is_approved_source_url(url)))


def _source_cards(urls):
    cards = []
    for url in urls:
        parts = urlsplit(url)
        segments = [unquote(part) for part in parts.path.split("/") if part]
        title = segments[-1].removesuffix(".pdf").replace("-", " ").title() if segments else parts.hostname
        title = re.sub(r"\b(?:Fd|Nri|Kyc|Upi|Emi|Pdf)\b", lambda word: word[0].upper(), title)
        breadcrumb = " › ".join([parts.hostname.removeprefix("www."), *segments])
        cards.append({"url": url, "title": title, "breadcrumb": breadcrumb})
    return cards


_NO_MATCH_PREFIXES = (
    "no relevant context found in the documents.",
    "i couldn't find relevant source content",
    "i couldn't find indexed information for the requested products",
    "i couldn't verify a suitable product from the indexed information",
    "sorry, i can only answer based on the provided content.",
)


def metadata_chat(
    prompt,
    conversation_state,
    loaded_session,
    faiss_index_dir,
    metadata_path,
    response_language="en",
    original_question=None
):
    route_started = time.perf_counter()
    _stage_data = _aura_stage_timings.get()
    metadata_stat = os.stat(metadata_path)
    records = _load_metadata_cached(
        metadata_path, metadata_stat.st_mtime_ns, metadata_stat.st_size
    )
    answer_instructions = (loaded_session.get("custom_prompt") or "") + "\n" + answer_language_instruction(response_language, original_question or prompt)
    answer_instructions += ("\nAU BANK EVIDENCE RULE: Answer only about AU Bank. "
        "For account-opening questions, distinguish an initial opening deposit "
        "from minimum balance and average monthly balance (AMB). "
        "If a retrieved AU Bank page states an AMB but not a one-time opening deposit, "
        "give the verified AMB with its exact account/branch qualification, "
        "and explicitly say the initial deposit is not specified. "
        "Never imply zero AMB proves zero initial deposit. "
        "Never invent financial amounts or cite irrelevant pages. "
        "If the user asks for DAILY transfer limits, do not substitute "
        "a temporary newly-added-beneficiary restriction for the daily limit. "
        "If the exact daily limit is not supported, state that it cannot be verified. ")

    answer_instructions += ("\nCONVERSATIONAL INTELLIGENCE: Be warm, engaging and context-aware. "
        "Acknowledge good news, setbacks or frustration naturally before addressing banking intent. "
        "Understand informal speech and short forms. Maintain relevant follow-up context. "
        "Be respectful with hostile language and politely ask for civility when appropriate. "
        "Do not fabricate product details or use emojis mechanically. "
        "Never let conversational tone replace verified evidence. ")

    # Universal, language-independent answer structure. Do not hardcode any
    # customer question, product procedure, or specific language response.
    answer_instructions += (
        "\nPROCEDURAL RESPONSE FORMAT: When source evidence contains a verified "
        "sequence of actions, present each action as a numbered item using "
        "exactly '1. **Short action title** Description' on its own line, "
        "then '2. **Short action title** Description', and so on. "
        "Use the customer's language for titles and descriptions. "
        "Never use 'Step 1:' or unnumbered procedural paragraphs. "
        "Never invent app screens, buttons, eligibility, or steps. "
        "If the requested operation is NOT documented, say its procedure "
        "cannot be verified. If the evidence describes a DIFFERENT operation "
        "(such as applying for a new card instead of upgrading an existing one), "
        "label that procedure explicitly as a DIFFERENT operation, and only "
        "provide its verified steps when relevant. Do not imply the alternate "
        "procedure fulfills the original request. "
        "For unsupported operations, direct the user to verified customer "
        "support details. Do not invent related pages or tell the customer "
        "to look at related results unless such results are actually provided. "
    )

    answer_instructions += (
        "\nSpeak as AU SFB. Use ‘we’, ‘our’, and ‘you’. Refer to our pages and support channels in this voice. "
        "Distinguish product discovery, new applications, and managing an existing product. "
        "When the user has not specified whether they already bank with us, cover both documented application paths. "
        "For credit card discovery, compare verified benefits that match how the customer spends or travels, "
        "and identify which card is best suited to each stated need. Keep conditions attached to each card."
    )
    answer_instructions += ("\nIf the evidence supports no part of the banking request, output exactly "
                            "NO_MATCHING_RESULTS. If part of the request is supported, answer that part.")

    # Payout mode is determined by the current user request, not by the
    # presence of other rate tables in the retrieved article.
    fd_rate_request = bool(re.search(
        r"\b(fd|fds|fixed\s+deposits?|term\s+deposits?)\b", prompt, re.I
    ) and re.search(r"\b(interest|rates?|yield|returns?)\b", prompt, re.I))
    monthly_requested = bool(re.search(
        r"\b(monthly|every\s+month|month[-\s]?wise)\b", prompt, re.I
    ))
    quarterly_requested = bool(re.search(
        r"\b(quarterly|every\s+quarter)\b", prompt, re.I
    ))
    compare_payouts = bool(re.search(
        r"\b(compare|comparison|difference|versus|vs\.?|both|all\s+payouts?)\b",
        prompt, re.I
    ))
    default_fd_payout = (fd_rate_request and not (
        monthly_requested or quarterly_requested or compare_payouts
    ))
    if default_fd_payout:
        answer_instructions += ("\nMANDATORY REGULAR FD RATE TABLE POLICY: "
            "The user has not requested monthly or quarterly payout rates. "
            "Use the standard/regular FD interest-rate table, with interest payable "
            "at maturity, as the default. For senior-citizen questions use the "
            "eligible senior-citizen column of that regular table. "
            "Do not display monthly-payout or quarterly-payout columns or "
            "their figures, and do not mix different payout tables. "
            "Do not substitute annualized yield for the quoted interest rate. "
            "Preserve verified tenures, rates, eligibility, and effective dates; "
            "if the requested table cannot be verified, say so rather than inventing it.")
    elif fd_rate_request and (monthly_requested or quarterly_requested):
        answer_instructions += ("\nFD PAYOUT TABLE POLICY: The user explicitly "
            "requested a payout frequency. Use that frequency's verified FD rate "
            "table. Do not substitute regular maturity rates for it unless the "
            "user explicitly asks for a comparison. ")

    state = dict(conversation_state)

    route = route_question_llm(
        question=prompt, records=records, conversation_state=state,
        chat_model=loaded_session.get("selected_chat_model")
    )

    old_products = state.get("products") or ([state["product"]] if state.get("product") else [])
    new_products = route.get("products", [])
    if route["status"] in ("ready", "recommend") and old_products and set(old_products) != set(new_products):
        route["state"] = dict(route["state"])
        # Keep history for the router, but avoid injecting unrelated products
        # into the evidence-based final answer on a fresh topic.
        route["state"]["history"] = state.get("history", [])[-12:]
        print("[ROUTER] Products switched:", old_products, "->", new_products)
    print("[ROUTER] Status:",route["status"],"Products:",new_products)
    if _stage_data is not None:
        _stage_data["routing"] = time.perf_counter() - route_started
    _stage_clock = time.perf_counter()

    conversation_state.clear()
    conversation_state.update(route["state"])

    if route["status"] == "out_of_scope":
        # The out-of-scope branch executes before the ready-route retrieval
        # query is computed. Use the original user question for this check.
        # This also avoids invoking translation or retrieval for rejected turns.
        # Card-upgrade requests are in scope even when the router fails to
        # associate 'upgradation' with the metadata's credit-card product.
        # Search indexed evidence instead of immediately returning a fallback.
        if (re.search(r"\b(?:upgrad\w*)\b", prompt, re.I)
                and re.search(r"\b(?:credit\s*card|card)\b", prompt, re.I)):
            route["status"] = "general"
        else:
            return scope_redirect(response_language)

    if route["status"] == "general":
        from inference import inference_faiss
        embeddings, vectorstore = _load_metadata_index(
                                      faiss_index_dir,
                                      os.stat(os.path.join(faiss_index_dir, 'index.faiss')).st_mtime_ns,
                                      os.stat(os.path.join(faiss_index_dir, 'docstore.json')).st_mtime_ns,
                                      os.stat(os.path.join(faiss_index_dir, 'mapping.json')).st_mtime_ns,
                                      os.stat(manifest_for_index(faiss_index_dir)).st_mtime_ns,
                                  )
        answer = inference_faiss(
            chat_model=loaded_session.get("selected_chat_model"), question=prompt,
            embedding_model_global=embeddings, index=vectorstore.index,
            docstore=vectorstore.docstore,
            index_to_docstore_id=vectorstore.index_to_docstore_id,
            chat_history=route["state"].get("history", []),
            custom_instructions=answer_instructions,
            max_output_tokens=bounded_inference_settings(loaded_session)["max_output_tokens"],
            top_k=bounded_inference_settings(loaded_session)["top_k"],
            temperature=bounded_inference_settings(loaded_session)["temperature"])
        append_chat_turn(conversation_state, prompt, answer)
        return answer

    if route["status"] == "recommend":
        from inference import inference_recommendation
        embeddings, vectorstore = _load_metadata_index(
                                      faiss_index_dir,
                                      os.stat(os.path.join(faiss_index_dir, 'index.faiss')).st_mtime_ns,
                                      os.stat(os.path.join(faiss_index_dir, 'docstore.json')).st_mtime_ns,
                                      os.stat(os.path.join(faiss_index_dir, 'mapping.json')).st_mtime_ns,
                                      os.stat(manifest_for_index(faiss_index_dir)).st_mtime_ns,
                                  )
        indexed = indexed_source_urls(vectorstore.docstore)
        candidates = recommendation_candidates(route.get("search_query") or route["question"], route["family"], records, indexed_urls=indexed)
        print("[RECOMMEND] Candidates:", [(x['url'], x['product']) for x in candidates[:12]])
        answer = inference_recommendation(
            chat_model=loaded_session.get("selected_chat_model"),
            question=route["question"], candidates=candidates,
            embedding_model=embeddings, docstore=vectorstore.docstore,
            index=vectorstore.index,
            index_to_docstore_id=vectorstore.index_to_docstore_id,
            custom_instructions=answer_instructions,
            max_output_tokens=bounded_inference_settings(loaded_session)["max_output_tokens"],
            top_k=bounded_inference_settings(loaded_session)["top_k"],
            temperature=bounded_inference_settings(loaded_session)["temperature"])
        append_chat_turn(conversation_state, prompt, answer)
        return answer

    if route["status"] != "ready":
        return route["response"]

    resolved_question = route["question"]
    # A product-only switch must keep the user's substantive question for
    # retrieval, while the response remains in the language of the current turn.
    # Keep original wording for response language; use English only for searching.
    search_question = route.get("search_query") or (resolved_question if response_language == "en" else
        retrieval_query_in_english(resolved_question, loaded_session.get("selected_chat_model")))
    print("[MULTILINGUAL] Retrieval query:", search_question)
    from metadata_router import deduplicate_product_aliases
    products = deduplicate_product_aliases(
        route.get("products") or [route["product"]], distinct_products(records)
    )
    if len(products) != len(route.get("products") or [route["product"]]):
        print("[ROUTER] Deduplicated product aliases:", products)
    # Guard against a generic family replacing an explicitly named product.
    # Only resolve against actual metadata IDs, never invent a product.
    if len(products) == 1 and products[0] in {"loan", "account", "deposit", "card"}:
        from metadata_router import _explicitly_named_products, canonical_product
        explicit_ids = _explicitly_named_products(prompt, distinct_products(records))
        specific_ids = [p for p in distinct_products(records)
                        if canonical_product(p) in explicit_ids and p not in
                        {"loan", "account", "deposit", "card"}]
        if len(specific_ids) == 1:
            print("[ROUTER] Recovered explicit product:", products[0], "->", specific_ids[0])
            products = specific_ids


    embeddings, vectorstore = _load_metadata_index(
                                  faiss_index_dir,
                                  os.stat(os.path.join(faiss_index_dir, 'index.faiss')).st_mtime_ns,
                                  os.stat(os.path.join(faiss_index_dir, 'docstore.json')).st_mtime_ns,
                                  os.stat(os.path.join(faiss_index_dir, 'mapping.json')).st_mtime_ns,
                                  os.stat(manifest_for_index(faiss_index_dir)).st_mtime_ns,
                              )
    available_urls = indexed_source_urls(vectorstore.docstore)

    # Prioritise the main credit-card and personal-loan pages for discovery.
    # Servicing and specialised questions keep their intent-specific evidence.
    primary_products = {
        "credit_card": CARDS_PATH,
        "au_personal_loan": PERSONAL_LOAN_PATH,
    }

    # Specific, verified answer pages for a cross-product service question.
    # The metadata tags these pages under UPI/IMPS/NEFT/NetBanking rather
    # than a generic fund_transfer product. Normal product-only filtering
    # would therefore exclude the pages containing the actual limits.
    daily_limits_request = bool(re.search(
        r"\b(daily|per\s*day|day)\b", search_question, re.I
    ) and re.search(
        r"\b(fund\s*transfers?|money\s*transfers?|transfer\s*limits?)\b",
        search_question, re.I
    ) and re.search(r"\blimits?\b", search_question, re.I))
    daily_limit_sources = [
        "https://www.au.bank.in/personal-banking/digital-banking/payments/digital-transactions-limit",
        "https://www.au.bank.in/support/contact-us/retail/payments/fund-transfers/what-are-the-daily-limits-for-online-fund-transfers",
    ]
    indexed_daily_sources = [u for u in daily_limit_sources
                             if normalize_url(u) in {normalize_url(v) for v in available_urls}]
    if daily_limits_request and indexed_daily_sources:
        # Use a single source group; never combine with an unrelated
        # beneficiary setup article or a previous product's context.
        products = [products[0]] if products else ["fund_transfer"]
        selected_by_product = {products[0]: indexed_daily_sources}
        print("[ROUTER] Verified daily-limit source URLs:", indexed_daily_sources)
        for url in indexed_daily_sources:
            record = next((r for r in records if normalize_url(r["url"]) == normalize_url(url)), None)
            if record:
                print("[URL SUMMARY]", url, "|", record["summary"])
    else:
        selected_by_product = {}
    related_candidates_by_product = {}
    for product in ([] if daily_limits_request and indexed_daily_sources else products):
        candidates = rank_metadata_urls(
            question=search_question, product=product, records=records,
            embedding_model=embeddings, limit=12, indexed_urls=available_urls
        )
        if not candidates:
            # Metadata semantic ranking can miss aliases even when indexed
            # catalog records exist. Let the intent selector inspect those records.
            print("[ROUTER] No semantic candidates; checking indexed product aliases:", product)
        related_candidates_by_product[product] = candidates
        # Keep the question-aware ranking. Do not re-sort by category: a
        # documentation FAQ/blog can be more relevant than a generic main page.
        # Include up to 3 indexed sources for complementary evidence, without
        # introducing another LLM call or permitting unindexed URLs.
        urls = _select_intent_sources(search_question, product, records, available_urls, candidates, limit=4)
        primary_path = primary_products.get(product)
        if primary_path and not _intent_profile(search_question)["servicing"]:
            primary_url = "https://www.au.bank.in" + primary_path
            if primary_url in available_urls:
                urls = [primary_url] + [url for url in urls if url != primary_url][:3]
        print("[INTENT RANKING]", product, urls)
        # Calculator instructions need the calculator page, not unrelated FD variants.
        fd_intent = _fd_question_intent(search_question)
        if fd_intent["calculator"] and product == "fixed_deposit":
            calculator_url = next((
                r["url"] for r in records
                if "fd-calculator" in normalize_url(r["url"]).lower()
                and normalize_url(r["url"]) in available_urls
            ), None)
            if calculator_url:
                urls = [calculator_url]
                print("[FD CALCULATOR] Primary calculator source selected:", calculator_url)
        # For ordinary FD rate questions, prioritize the indexed primary
        # retail FD rate sheet; exclude Green/Bulk FD and generic landing pages
        # from answer evidence unless the user explicitly asks for a variant.
        if default_fd_payout and product == "fixed_deposit":
            primary_path = "/interest-rates/fixed-deposit-interest-rates"
            primary = next((
                r["url"] for r in records
                if normalize_url(r["url"]).lower().endswith(primary_path)
                and normalize_url(r["url"]) in available_urls
            ), None)
            if primary:
                urls = [primary]
                print("[FD POLICY] Primary regular FD rate sheet selected:", primary)
            else:
                # No invented URL or unsupported primary source.
                urls = [u for u in urls if not re.search(
                    r"green[-_/]?fd|green[-_/]?fixed|bulk[-_/]?fd|bulk[-_/]?fixed",
                    u, re.I
                )]
                print("[FD POLICY] Primary FD rate sheet not indexed; using ranked non-variant evidence")
        # Prefer the verified AU Savings Account overview for generic requests.
        # Do not allow a blog fallback to obscure an indexed official overview.
        if is_generic_savings_question(search_question) and product == "savings_account":
            overview = savings_overview_urls(records, available_urls)
            if overview:
                urls = overview[:1] + [u for u in urls if u not in overview][:2]
        if not urls:
            # A model rejection is NOT permission to cite an irrelevant page.
            print("[ROUTER] No sufficiently relevant URL selected:", product)
            continue
        selected_by_product[product] = urls
        print("[ROUTER] Product:", product, "Selected URLs:", urls)
        summary_by_url = {r["url"]: r["summary"] for r in records}
        for selected_url in urls:
            print("[URL SUMMARY]", selected_url, "|", summary_by_url.get(selected_url, "NOT FOUND"))

    # Do not reject the whole request merely because the source does not
    # document an existing-card upgrade. The model can explain that limitation
    # using the available evidence, without mislabeling new-card application
    # instructions as upgrade instructions.

    if len(selected_by_product) != len(products):
        return "NO_MATCHING_RESULTS"

    if _stage_data is not None:
        _stage_data["source_selection"] = time.perf_counter() - _stage_clock
    history = route["state"].get("history", [])
    if old_products and set(old_products) != set(products) and not state.get("pending_question"):
        history = []  # new topic: do not contaminate RAG answer with old topic
    if len(products) > 1:
        from inference import inference_multiple_products
        answer = inference_multiple_products(
            chat_model=loaded_session.get("selected_chat_model"),
            question=resolved_question, embedding_model=embeddings,
            docstore=vectorstore.docstore, selected_by_product=selected_by_product,
            index=vectorstore.index,
            index_to_docstore_id=vectorstore.index_to_docstore_id,
            chat_history=history, custom_instructions=answer_instructions,
            max_output_tokens=bounded_inference_settings(loaded_session)["max_output_tokens"],
            top_k=bounded_inference_settings(loaded_session)["top_k"],
            temperature=bounded_inference_settings(loaded_session)["temperature"]
        )
    else:
        answer = inference_selected_urls(
            chat_model=loaded_session.get("selected_chat_model"),
            question=resolved_question, retrieval_question=search_question,
            embedding_model=embeddings,
            docstore=vectorstore.docstore,
            selected_urls=selected_by_product[products[0]],
            index=vectorstore.index,
            index_to_docstore_id=vectorstore.index_to_docstore_id,
            chat_history=history, custom_instructions=answer_instructions,
            max_output_tokens=bounded_inference_settings(loaded_session)["max_output_tokens"],
            top_k=bounded_inference_settings(loaded_session)["top_k"],
            temperature=bounded_inference_settings(loaded_session)["temperature"]
        )

    # Issue 4: related discovery is independent of answer evidence. These
    # URLs are NOT passed to inference_selected_urls / the answer model.
    # Use the already ranked metadata candidates: no extra embedding/LLM call.
    related_urls = _related_metadata_urls(
        search_question, products, related_candidates_by_product,
        selected_by_product, available_urls, records, max_related=5
    )
    if "savings_account" in products and _intent_profile(search_question)["opening"]:
        overview = savings_overview_urls(records, available_urls)
        related_urls = list(dict.fromkeys(overview[:1] + related_urls))[:5]
    if "au_personal_loan" in products:
        primary = "https://www.au.bank.in/personal-banking/personal-loan"
        if normalize_url(primary) in {normalize_url(u) for u in available_urls}:
            related_urls = list(dict.fromkeys([primary] + related_urls))[:5]
    # Related Pages are discovery links, not citations for the generated answer.
    # Do not require them to be in selected_by_product: that restriction
    # previously hid directly relevant indexed pages (notably Xpress EMI).
    # Require metadata + FAISS indexing + a direct service/intent match.
    indexed_normalized = {normalize_url(u) for u in available_urls}
    metadata_by_url = {normalize_url(r["url"]): r for r in records}
    selected_evidence = [u for group in selected_by_product.values() for u in group]
    candidate_urls = list(dict.fromkeys(related_urls + selected_evidence))

    # A product's router tag can be broader than its service page. Discover
    # indexed service-specific metadata without inventing any URLs.
    if re.search(r"\b(?:xpress|express)\s*emi\b", search_question, re.I):
        service_records = [r for r in records if
            normalize_url(r["url"]) in indexed_normalized and
            re.search(r"(?:xpress|express)[-_ ]*emi", r["url"], re.I)]
        candidate_urls = [r["url"] for r in service_records] + candidate_urls

    def eligible_related(url):
        key = normalize_url(url)
        record = metadata_by_url.get(key)
        return (key in indexed_normalized and record is not None and
                _directly_related_page(search_question, record))

    related_urls = list(dict.fromkeys(
        u for u in candidate_urls if eligible_related(u)
    ))[:3]
    append_chat_turn(conversation_state, prompt, answer)
    fd_url = "https://www.au.bank.in" + AU_FIXED_DEPOSIT_PATH
    action_urls = ()
    if fd_url in available_urls and not _intent_profile(search_question)["specialized"]:
        action_urls = (fd_url,)
    return RetrievedAnswer(answer, related_urls, resolved_question, action_urls)


# Lightweight, metadata-grounded typeahead (no model call required).
@app.get("/suggestions")
def get_suggestions(q: str):
    import difflib
    q = q.strip().lower()[:160]
    if len(q) < 2:
        return {"suggestions": []}
    project_dir = _au_bank_project_dir()
    try:
        index_dir, _ = active_paths(project_dir)
    except (RuntimeError, ValueError, OSError):
        return {"suggestions": []}
    path = os.path.join(index_dir, "metadata.json")
    if not os.path.isfile(path):
        return {"suggestions": []}
    try:
        records = load_metadata(path)
        candidates = []
        for record in records:
            for product in record.get("product", []):
                label = product.replace("_", " ").strip().title()
                if label:
                    candidates.append(f"Tell me about AU SFB {label}")
                    candidates.append(f"What are the eligibility criteria for {label}?")
        candidates = list(dict.fromkeys(candidates))
        tokens = q.split()
        scored = [(sum(2 for token in tokens if token in item.lower()) + difflib.SequenceMatcher(None,q,item.lower()).ratio(), item) for item in candidates]
        return {"suggestions": [item for score,item in sorted(scored,reverse=True) if score >= 0.65][:5]}
    except Exception:
        return {"suggestions": []}

_related_page_workers = ThreadPoolExecutor(max_workers=8, thread_name_prefix="related-page")


def _related_page_descriptions(urls, metadata_path=None):
    if not urls:
        return []

    records_by_url = {}
    if metadata_path:
        info = os.stat(metadata_path)
        records = _load_metadata_cached(metadata_path, info.st_mtime_ns, info.st_size)
        records_by_url = {record["url"]: record for record in records}

    def page_details(url):
        record = records_by_url.get(normalize_url(url), {})
        title = record.get("page_title", "")
        description = record.get("page_description", "")
        if not title or not description:
            live_title, live_description = fetch_page_head(url)
            title = title or live_title
            description = description or live_description
        return title, description or record.get("summary", "")

    urls = urls[:5]
    pages = []
    for card, (title, description) in zip(_source_cards(urls), _related_page_workers.map(page_details, urls)):
        pages.append({
            "url": card["url"],
            "title": title or card["title"],
            "description": shorten(customer_brand(description), width=100, placeholder="…"),
        })
    return pages


@app.post("/chat")
async def chat_with_bot(payload: ChatRequest, request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    timings = {}
    stage_token = _aura_stage_timings.set(timings)
    try:
        with chat_sessions.turn(payload.conversation_id) as (conversation_id, state):
            return _chat_with_conversation(payload.query, request, conversation_id, state, timings)
    except ConversationBusy as exc:
        raise HTTPException(status_code=409, detail="Another message is being processed.") from exc
    except (BudgetConfigurationError, BudgetExceeded, ProviderConfigurationError):
        raise
    except SearchServiceError:
        return _chat_service_error("Search service unavailable.", 503)
    except HTTPException as exc:
        if exc.status_code >= 500:
            return _chat_service_error(exc.detail, exc.status_code)
        raise
    except Exception:
        _logging.getLogger(__name__).exception("Chat processing failed")
        return _chat_service_error("Chat processing failed.", 500)
    finally:
        _aura_stage_timings.reset(stage_token)


def _chat_with_conversation(prompt, request, conversation_id, state, _stage_data):
    _request_started = time.perf_counter()
    domain_folder = _au_bank_project_dir()

    def _record_chat_response(result):
        answer = re.sub(r"(?:\\?\*){2,}", "", result.get("response", ""))
        result["response"] = customer_brand(enforce_assistant_identity(
            strip_answer_disclaimer(answer), result.get("language", "en"),
        ))
        for field in ("sources", "related_pages", "ctas"):
            for item in result.get(field, []):
                for key in ("title", "label", "description"):
                    if item.get(key):
                        item[key] = customer_brand(item[key])
        result["suggestions"] = [customer_brand(item) for item in result.get("suggestions", [])]
        result.setdefault("status", "answer")
        result.setdefault("sources", [])
        result.setdefault("ctas", [])
        result.setdefault("next_steps", result["ctas"])
        result.setdefault("related_pages", [])
        if result["status"] == "no_matching_results":
            result["help_actions"] = [{"label": "Talk to an expert", "url": "https://www.au.bank.in/support/contact-us"}]
        elif result["sources"]:
            result["help_actions"] = [
                {"label": f"Call {_AU_CARE_PHONE}", "url": "tel:180012001200"},
                {"label": "Find a branch", "url": "https://www.au.bank.in/branch-locator"},
            ]
        save_chat_log(
            question=prompt,
            answer=result.get("response", ""),
            ip=request.client.host if request.client else "unknown",
            project_name=AU_BANK_PROJECT,
        )
        result["conversation_id"] = conversation_id
        return result

    def _retrieval_response(answer, language, metadata_path=None):
        question = prompt
        action_urls = ()
        if isinstance(answer, RetrievedAnswer):
            body, source_urls = _split_answer_sources(answer.text)
            related_urls = answer.related_urls
            question = answer.question
            action_urls = answer.action_urls
        else:
            body, source_urls = _split_answer_sources(answer)
            related_urls = source_urls if metadata_path else []

        normalized = body.strip().lower()
        if normalized == "no_matching_results" or normalized.startswith(_NO_MATCH_PREFIXES):
            suggestions = get_suggestions(prompt)["suggestions"][:3]
            message = f"I Couldn’t Find An Exact Match For “{prompt}”."
            if suggestions:
                message += " Did You Mean One Of These?"
            return _record_chat_response({
                "status": "no_matching_results",
                "response": message,
                "language": language,
                "suggestions": suggestions,
            })
        if not normalized:
            raise SearchServiceError("Search returned an empty answer.")
        if metadata_path:
            language_started = time.perf_counter()
            body = enforce_answer_language(body, language, prompt, loaded_session["selected_chat_model"])
            _stage_data["language_check"] = time.perf_counter() - language_started
            _console.print("[TIMINGS] " + " | ".join(
                f"{key}={seconds:.3f}s" for key, seconds in _stage_data.items()
                if key != "metadata_pipeline"
            ) + f" | total={time.perf_counter() - _request_started:.3f}s", flush=True)
        return _record_chat_response({
            "response": clean_customer_text(finalize_answer(body, prompt, language)),
            "language": language,
            "sources": _source_cards(source_urls),
            "ctas": _contextual_ctas(question, [*action_urls, *related_urls, *source_urls], source_urls),
            "related_pages": _related_page_descriptions(related_urls, metadata_path),
        })

    # 🌐 Script-first detection: English acronyms and short inputs stay English.
    detected_lang = detect_input_language(prompt)
    reply = identity_reply(prompt, detected_lang)
    if reply is not None:
        return _record_chat_response({"response": reply, "language": detected_lang})

    journey = customer_journey(prompt, state.get("products", []))
    if journey:
        body = journey.answer
        # Keep direct journeys available even if retrieval or the provider is down.
        if journey.topic:
            state.update(products=[journey.topic], product=journey.topic,
                         pending_question=None, last_banking_question=prompt)
        append_chat_turn(state, prompt, body)
        return _record_chat_response({
            "response": body,
            "language": "en",
            "sources": _source_cards(journey.sources),
            "ctas": list(journey.actions),
        })

    reply = opening_reply(prompt, detected_lang)
    if reply is not None:
        return _record_chat_response({"response": reply, "language": detected_lang, "ctas": [], "related_pages": []})

    _console.print(f"[LANGUAGE] {detected_lang}", flush=True)

    session_file = os.path.join(domain_folder, "session_state.json")

    if not os.path.exists(session_file):
        print("⚠️ [CHAT] ➤ Session file not found.")
        raise HTTPException(status_code=503, detail="Knowledge base unavailable")

    try:
        loaded_session = load_session(domain_folder)
        print("✅ [CHAT] ➤ Session loaded.")
    except Exception as e:
        print(f"❌ [CHAT] ➤ Failed to load session state: {e}")
        raise HTTPException(status_code=500, detail="❌ Failed to load session state.")

    loaded_session["selected_chat_model"] = validate_chat_model(
        loaded_session.get("selected_chat_model")
    )

    # Snapshot one immutable published release for the entire request.
    try:
        faiss_index_dir, active_manifest = active_paths(domain_folder)
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="Knowledge base unavailable") from exc
    metadata_path = os.path.join(faiss_index_dir, "metadata.json")

    # Specialized factual routes avoid the 3-5 serial LLM calls of generic RAG.
    if os.path.isfile(metadata_path) and (
            _is_lea_query(prompt) or _is_branch_count_query(prompt)):
        t0 = time.perf_counter()
        special = _source_grounded_special_answer(prompt, loaded_session, detected_lang,
                    faiss_index_dir)
        print(f"[PERFORMANCE] Special-source answer: {time.perf_counter()-t0:.2f}s")
        return _retrieval_response(special, detected_lang)

    # Official support details are deterministic; do not depend on the model
    # extracting email addresses from the scraped Contact Us page.
    if _contact_request(prompt):
        return _record_chat_response({
            "response": clean_customer_text(finalize_answer(
                _official_contact_answer(prompt), prompt, detected_lang)),
            "language": detected_lang,
            "sources": _source_cards(["https://www.au.bank.in/support/contact-us"]),
            "ctas": [{"label": "Contact Us", "action": "contact_us", "url": "https://www.au.bank.in/support/contact-us"}],
            # Contact questions take this deterministic fast path rather than
            # metadata_chat(), so they must populate the sidebar explicitly.
            # About Us is the official bank-information page requested by UAT.
            "related_pages": _related_page_descriptions(
                [AU_ABOUT_URL], metadata_path if os.path.isfile(metadata_path) else None
            ),
        })

    # Fast, context-aware conversational safety gate. This runs BEFORE scope routing.
    # It does not block a legitimate banking question containing an expletive.
    guarded = conversational_guardrail(prompt, detected_lang)
    if guarded is not None:
        return _record_chat_response({"response": guarded, "language": detected_lang})

    # Natural social exchanges bypass retrieval and its generic banking fallback.
    if is_casual_social(prompt):
        social_reply = conversational_social_reply(
            prompt, loaded_session.get("selected_chat_model"), detected_lang)
        if social_reply:
            return _record_chat_response({"response": strip_social_links(social_reply), "language": detected_lang})

    # Social conversation is handled by the selected LLM, before RAG.
    # This intentionally does not depend on a hardcoded greeting list.
    # Only short messages need this extra classification call.
    if not state.get("products") and not state.get("pending_question") and len(prompt.split()) <= 18 and not re.search(
            r"\b(bank|fd|fixed deposit|loan|account|branch|deposit|transfer|rate|interest|card|lea|police|ncrp|complaint|balance|kyc|atm|m[ -]?pin|pin|password|otp|reset|forgot|forgotten|upi|imps|neft|rtgs|netbanking)\b",
            prompt, re.I):
        greeting = validate_greeting(prompt) if not is_casual_social(prompt) else None
        if greeting:
            return _record_chat_response({"response": greeting, "language": detected_lang})
        social_reply = conversational_social_reply(
            prompt, loaded_session.get("selected_chat_model"), detected_lang)
        if social_reply is not None:
            return _record_chat_response({
                "response": strip_social_links(social_reply),
                "language": detected_lang,
            })

    if os.path.isfile(metadata_path):
        _metadata_started = time.perf_counter()
        response = metadata_chat(
            prompt=prompt,
            conversation_state=state,
            loaded_session=loaded_session,
            faiss_index_dir=faiss_index_dir,
            metadata_path=metadata_path,
            response_language=detected_lang,
            original_question=prompt
        )

        _stage_data["metadata_pipeline"] = time.perf_counter() - _metadata_started
        return _retrieval_response(response, detected_lang, metadata_path)

    messages = state.get("history", [])
    embedding_model = get_embeddings()
    selected_chat_model = loaded_session.get("selected_chat_model", None)
    custom_prompt = (loaded_session.get("custom_prompt") or "") + "\n" + answer_language_instruction(detected_lang, prompt)
    top_k = bounded_inference_settings(loaded_session)["top_k"]
    temperature = bounded_inference_settings(loaded_session)["temperature"]

    print("🧠 [INFERENCE] ➤ Calling inference engine...")
    response = inference_from_faiss(
        selected_chat_model,
        prompt,
        embedding_model,
        messages,
        index_dir=faiss_index_dir,
        manifest=active_manifest,
        custom_instructions=custom_prompt,
        max_output_tokens=bounded_inference_settings(loaded_session)["max_output_tokens"],
        top_k=top_k,
        temperature=temperature
    )
    print("✅ [INFERENCE] ➤ Response generated.")
    append_chat_turn(state, prompt, response)

    return _retrieval_response(response, detected_lang)

# Shared theme is stored per project, not in a browser.
THEME_FIELDS = (
    "primary", "secondary", "background", "surface", "input",
    "userBubble", "botBubble", "text", "mutedText", "link"
)


class ThemeUpdate(BaseModel):
    theme: dict


@app.put("/project_theme")
async def update_project_theme(
    payload: ThemeUpdate,
    admin: bool = Depends(require_admin),
):
    project_dir = _au_bank_project_dir()
    if not os.path.isdir(project_dir):
        raise HTTPException(status_code=404, detail="Project does not exist")

    theme = payload.theme
    if set(theme) != set(THEME_FIELDS) or any(
        not isinstance(theme[key], str) or
        not re.fullmatch(r"#[0-9a-fA-F]{6}", theme[key])
        for key in THEME_FIELDS
    ):
        raise HTTPException(status_code=422, detail="Invalid theme colors")

    destination = os.path.join(project_dir, "theme.json")
    temporary = os.path.join(project_dir, f".theme-{uuid.uuid4().hex}.tmp")
    try:
        with open(temporary, "w", encoding="utf-8") as file:
            json.dump(theme, file)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return {"status": "success", "theme": theme}


@app.get("/get_config")
async def get_config():
    domain_folder = _au_bank_project_dir()
    session_file = os.path.join(domain_folder, "session_state.json")

    if not os.path.exists(session_file):
        return JSONResponse(
            status_code=404,
            content={"error": "Chatbot configuration not found"},
        )

    try:
        session_data = load_session(domain_folder)
    except Exception:
        return JSONResponse(
            status_code=500,
            content={"error": "Failed to read session state."},
        )

    saved_theme = None
    theme_path = os.path.join(domain_folder, "theme.json")
    if os.path.isfile(theme_path):
        try:
            with open(theme_path, "r", encoding="utf-8") as file:
                saved_theme = json.load(file)
        except (OSError, ValueError):
            saved_theme = None

    return {
        "theme": saved_theme,
        "chatbot_title": session_data.get("chatbot_title", "AI Chat Assistant"),
        "initial_message": session_data.get("initial_message", "Hello! 👋 How can I help you today?"),
        "quick_questions": session_data.get("quick_questions", [])  # NEW
    }


class ChatReset(BaseModel):
    conversation_id: Optional[str] = Field(default=None, max_length=128)


@app.post("/reset")
async def reset_chat(response: Response, payload: Optional[ChatReset] = None):
    response.headers["Cache-Control"] = "no-store"
    return {
        "message": "Session reset successfully.",
        "session_id": chat_sessions.reset(payload.conversation_id if payload else None),
    }


if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port, proxy_headers=False)
