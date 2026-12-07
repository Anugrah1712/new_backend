"""Secure FAISS loading, staging, and release management."""

# Keep native FAISS imports local so the embedding runtime can initialize first.
import hashlib
import json
import os
import re
import stat
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path

MAX_INDEX_BYTES = 2 * 1024**3
MAX_JSON_BYTES = 512 * 1024**2
MAX_CONTROL_JSON_BYTES = 4096

FILES = ("index.faiss", "docstore.json", "mapping.json")
SHA256_RE = re.compile(r"[0-9a-f]{64}")


@contextmanager
def _open_regular_file(path, max_bytes):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"Missing or unsafe file: {path.name}") from exc
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= max_bytes:
            raise ValueError(f"Invalid file size or type: {path.name}")
        yield handle, info.st_size


def sha256_file(path, max_bytes, snapshot=None):
    digest = hashlib.sha256()
    with _open_regular_file(path, max_bytes) as (handle, remaining):
        while remaining:
            chunk = handle.read(min(remaining, 1024 * 1024))
            if not chunk:
                raise ValueError(f"File size changed while reading: {path.name}")
            remaining -= len(chunk)
            digest.update(chunk)
            if snapshot is not None:
                snapshot.write(chunk)
        if handle.read(1):
            raise ValueError(f"File size changed while reading: {path.name}")
    return digest.hexdigest()


def _read_json(path, max_bytes, expected_hash=None):
    with _open_regular_file(path, max_bytes) as (handle, size):
        data = handle.read(size + 1)
    if len(data) != size:
        raise ValueError(f"File size changed while reading: {path.name}")
    if expected_hash is not None and hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"Integrity verification failed: {path.name}")
    return json.loads(data.decode("utf-8"))


def checked_file(folder, name, max_bytes):
    folder = Path(folder)

    if folder.is_symlink():
        raise ValueError("Symlinked index directory rejected")

    path = folder / name

    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or unsafe FAISS file: {name}")

    size = path.stat().st_size

    if not 0 < size <= max_bytes:
        raise ValueError(f"Invalid FAISS file size: {name}")

    return path




def _fsync_file(path):
    """Persist an existing regular file before publication."""
    path = Path(path)

    if path.is_symlink() or not path.is_file():
        raise ValueError("Unsafe file for fsync")

    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Not a regular file")
        os.fsync(fd)
    finally:
        os.close(fd)


def create_integrity_manifest(index_dir, manifest_path):
    """
    Administrative enrollment only.

    Call this only after independently validating the source files.
    Never call automatically during normal index loading.
    """
    folder = Path(index_dir)

    hashes = {}

    for name in FILES:
        limit = MAX_INDEX_BYTES if name == "index.faiss" else MAX_JSON_BYTES
        path = checked_file(folder, name, limit)
        hashes[name] = sha256_file(path, limit)

    manifest = {
        "version": 1,
        "sha256": hashes,
    }

    destination = Path(manifest_path)

    if destination.exists() or destination.is_symlink():
        raise ValueError("Integrity manifest already exists")

    destination.parent.mkdir(parents=True, exist_ok=True)

    fd = os.open(
        destination,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o600,
    )

    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())

    _fsync_directory(destination.parent)

    return manifest


def _verified_index_documents(index_dir, manifest_path):
    from langchain_core.documents import Document

    folder = Path(index_dir)
    manifest_file = Path(manifest_path)

    if manifest_file.parent.is_symlink() or manifest_file.is_symlink() or not manifest_file.is_file():
        raise ValueError("Trusted integrity manifest missing")

    # The manifest must be protected independently of the index files.
    if manifest_file.resolve().parent == folder.resolve():
        raise ValueError("Integrity manifest cannot reside inside index directory")

    manifest = _read_json(manifest_file, MAX_CONTROL_JSON_BYTES)

    if not isinstance(manifest, dict) or type(manifest.get("version")) is not int or manifest["version"] != 1:
        raise ValueError("Unsupported integrity manifest")

    hashes = manifest.get("sha256")

    if (
        not isinstance(hashes, dict)
        or set(hashes) != set(FILES)
        or any(not isinstance(value, str) or not SHA256_RE.fullmatch(value) for value in hashes.values())
    ):
        raise ValueError("Invalid integrity manifest")

    raw_docs = _read_json(
        checked_file(folder, "docstore.json", MAX_JSON_BYTES),
        MAX_JSON_BYTES, hashes["docstore.json"],
    )
    if not isinstance(raw_docs, dict):
        raise ValueError("Invalid JSON document store")

    documents = {}

    for document_id, item in raw_docs.items():
        if not isinstance(document_id, str) or not document_id:
            raise ValueError("Invalid document ID")

        if not isinstance(item, dict):
            raise ValueError("Invalid document record")

        if set(item) != {"page_content", "metadata"}:
            raise ValueError("Unexpected document fields")

        content = item["page_content"]
        metadata = item["metadata"]

        if not isinstance(content, str) or not isinstance(metadata, dict):
            raise ValueError("Invalid document content or metadata")

        documents[document_id] = Document(
            page_content=content,
            metadata=metadata,
        )

    return folder, hashes, documents


def load_verified_docstore(index_dir, manifest_path):
    """Read integrity-checked published passages without initializing FAISS or embeddings."""
    from langchain_community.docstore.in_memory import InMemoryDocstore

    _, _, documents = _verified_index_documents(index_dir, manifest_path)
    return InMemoryDocstore(documents)


def load_secure_faiss(index_dir, embeddings, manifest_path):
    import faiss
    from langchain_community.docstore.in_memory import InMemoryDocstore
    from langchain_community.vectorstores import FAISS

    folder, hashes, documents = _verified_index_documents(index_dir, manifest_path)
    raw_mapping = _read_json(
        checked_file(folder, "mapping.json", MAX_JSON_BYTES),
        MAX_JSON_BYTES, hashes["mapping.json"],
    )

    if not isinstance(raw_mapping, dict):
        raise ValueError("Invalid JSON index mapping")

    mapping = {}

    for key, document_id in raw_mapping.items():
        if not isinstance(key, str) or not key.isdecimal():
            raise ValueError("Invalid vector position")

        position = int(key)

        if str(position) != key or position in mapping:
            raise ValueError("Invalid or duplicate vector position")

        if not isinstance(document_id, str) or document_id not in documents:
            raise ValueError("Missing mapped document")

        mapping[position] = document_id

    if set(mapping) != set(range(len(raw_mapping))):
        raise ValueError("Incomplete vector mapping")

    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Duplicate document mappings")

    if set(mapping.values()) != set(documents):
        raise ValueError("Unmapped documents")

    index_path = checked_file(folder, "index.faiss", MAX_INDEX_BYTES)
    # Native FAISS consumes only the bytes verified in this private snapshot.
    with tempfile.TemporaryFile() as snapshot:
        if sha256_file(index_path, MAX_INDEX_BYTES, snapshot) != hashes["index.faiss"]:
            raise ValueError("Integrity verification failed: index.faiss")
        snapshot.seek(0)
        index = faiss.read_index(faiss.PyCallbackIOReader(snapshot.read))

    if not isinstance(index, faiss.IndexFlatL2):
        raise ValueError("Unsupported FAISS index type")
    if index.ntotal != len(mapping):
        raise ValueError("FAISS vector count mismatch")
    if index.d != 384:
        raise ValueError(f"Unexpected FAISS dimension: {index.d}")

    return FAISS(
        embedding_function=embeddings,
        index=index,
        docstore=InMemoryDocstore(documents),
        index_to_docstore_id=mapping,
    )


def write_faiss_staging(vectorstore, staging_directory):
    import faiss

    destination = Path(staging_directory).resolve()

    if destination.exists():
        raise FileExistsError(
            f"Staging directory already exists: {destination}"
        )

    documents = vectorstore.docstore._dict
    mapping = vectorstore.index_to_docstore_id
    index = vectorstore.index

    if index.ntotal != len(mapping):
        raise ValueError("FAISS vector count and mapping count differ")

    if len(documents) != len(mapping):
        raise ValueError("Document count and mapping count differ")

    if index.d != 384:
        raise ValueError("Unexpected embedding dimensions")

    if set(mapping) != set(range(index.ntotal)):
        raise ValueError("Invalid FAISS mapping positions")

    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Duplicate mapped document IDs")

    if set(mapping.values()) != set(documents):
        raise ValueError("Document ID mismatch")

    serialized_documents = {}

    for document_id, document in documents.items():
        if not isinstance(document_id, str):
            raise ValueError("Document ID must be a string")

        if not isinstance(document.page_content, str):
            raise ValueError("Document content must be a string")

        if not isinstance(document.metadata, dict):
            raise ValueError("Document metadata must be a dictionary")

        serialized_documents[document_id] = {
            "page_content": document.page_content,
            "metadata": document.metadata,
        }

    serialized_mapping = {
        str(position): document_id
        for position, document_id in mapping.items()
    }

    # Validate JSON compatibility before creating files.
    documents_json = json.dumps(
        serialized_documents,
        ensure_ascii=False,
    )

    mapping_json = json.dumps(
        serialized_mapping,
        ensure_ascii=False,
    )

    destination.parent.mkdir(parents=True, exist_ok=True)

    # Create a private staging directory.
    destination.mkdir(mode=0o700)

    try:
        faiss.write_index(
            index,
            str(destination / "index.faiss"),
        )
        _fsync_file(destination / "index.faiss")

        for filename, content in (
            ("docstore.json", documents_json),
            ("mapping.json", mapping_json),
        ):
            file_path = destination / filename

            fd = os.open(
                file_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
            )

            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())

        os.chmod(destination / "index.faiss", 0o600)
        _fsync_directory(destination)

    except Exception:
        # Keep partial staging files for inspection; never publish them.
        raise

    print("[PASS] FAISS staging files created")
    print("[INFO] Staging directory:", destination)
    print("[INFO] Vectors:", index.ntotal)
    print("[INFO] Documents:", len(documents))

    return str(destination)


RELEASE_RE = re.compile(r"faiss_release_[0-9a-f]{32}\Z")


def _root(project_dir):
    root = Path(project_dir).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Invalid project directory")
    return root




def _fsync_directory(directory):
    """Persist directory-entry changes after atomic replacement."""
    fd = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def active_paths(project_dir):
    root = _root(project_dir)
    pointer = root / 'faiss_active.json'
    if pointer.is_symlink() or not pointer.is_file():
        raise RuntimeError('No published FAISS index; run authenticated preprocessing')
    state = _read_json(pointer, MAX_CONTROL_JSON_BYTES)
    if not isinstance(state, dict) or type(state.get('version')) is not int or state['version'] != 1:
        raise ValueError('Invalid FAISS release pointer')
    name = state.get('release')
    if not isinstance(name, str) or not RELEASE_RE.fullmatch(name):
        raise ValueError('Invalid FAISS release pointer')
    index_dir = root / name
    manifest = root / 'faiss_manifests' / (name + '.json')
    if (
        index_dir.is_symlink()
        or not index_dir.is_dir()
        or manifest.parent.is_symlink()
        or manifest.is_symlink()
        or not manifest.is_file()
    ):
        raise RuntimeError('Active FAISS release incomplete')
    metadata = index_dir / 'metadata.json'
    if metadata.is_symlink() or not metadata.is_file():
        raise RuntimeError('Published metadata missing')
    expected_hash = state.get('metadata_sha256')
    if not isinstance(expected_hash, str) or not SHA256_RE.fullmatch(expected_hash):
        raise ValueError('Invalid FAISS metadata hash')
    if sha256_file(metadata, MAX_JSON_BYTES) != expected_hash:
        raise RuntimeError('Published metadata integrity check failed')
    return str(index_dir), str(manifest)


def manifest_for_index(index_dir):
    directory = Path(index_dir)
    root = directory.parent
    if not RELEASE_RE.fullmatch(directory.name):
        raise ValueError('Only immutable published FAISS releases may be loaded')
    return str(root / 'faiss_manifests' / (directory.name + '.json'))



def finalize_staging(project_dir, staging_dir, embeddings):
    """
    Validate staging and create an immutable release without activation.

    Caller must hold the KB lock and establish source authorization.
    Finalization does not imply approval for activation.
    """
    root = _root(project_dir)
    stage = Path(staging_dir)

    if (
        stage.is_symlink()
        or stage.parent.resolve() != root
        or not re.fullmatch(r"faiss_staging_[0-9a-f]{32}", stage.name)
    ):
        raise ValueError("Invalid staging directory")

    required = (
        "index.faiss",
        "docstore.json",
        "mapping.json",
        "metadata.json",
    )

    if not stage.is_dir():
        raise ValueError("Staging directory missing")

    for filename in required:
        file_path = stage / filename
        if file_path.is_symlink() or not file_path.is_file():
            raise ValueError("Incomplete or unsafe staging directory")

    metadata_path = stage / "metadata.json"

    with metadata_path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)

    if not isinstance(metadata, (list, dict)) or not metadata:
        raise ValueError("Empty or invalid metadata JSON")

    # Persist every required file before enrolling the release.
    for filename in required:
        _fsync_file(stage / filename)

    _fsync_directory(stage)

    name = "faiss_release_" + uuid.uuid4().hex
    destination = root / name

    manifests = root / "faiss_manifests"

    if manifests.is_symlink():
        raise ValueError("Unsafe manifest directory")

    manifests.mkdir(mode=0o700, exist_ok=True)
    os.chmod(manifests, 0o700)

    _fsync_directory(root)

    manifest = manifests / (name + ".json")

    # Staging and release are on the same filesystem.
    stage.rename(destination)
    _fsync_directory(root)

    # An unsuccessful finalization leaves an inactive release
    # for inspection. It never changes faiss_active.json.
    create_integrity_manifest(destination, manifest)
    load_secure_faiss(destination, embeddings, manifest)

    return {
        "status": "awaiting_approval",
        "release": name,
        "release_directory": str(destination),
        "manifest": str(manifest),
    }


def publish_staging(project_dir, staging_dir, embeddings):
    """Disabled legacy publication entry point."""
    raise RuntimeError(
        "Direct publication disabled; use approved journaled activation"
    )



def rollback_release(
    project_dir,
    target_release,
    embeddings,
    *,
    identity,
):
    """
    Activate a verified historical release through the durable journal.

    Caller must hold knowledge_base_lock() and enforce authorization.
    The identity must be supplied by trusted authentication.
    """
    from kb_activation import activate_release

    result = activate_release(
        project_dir=project_dir,
        target_release=target_release,
        embeddings=embeddings,
        identity=identity,
        action="rollback",
    )

    return str(
        Path(project_dir).resolve() / result["active_release"]
    )
