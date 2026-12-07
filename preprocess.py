from embedding_policy import get_embeddings
from metadata_router import is_approved_source_url, normalize_url
#preprocess.py

from PyPDF2 import PdfReader
from PyPDF2.errors import PyPdfError
from docx import Document as DocxDocument
from docx.opc.exceptions import OpcError
from lxml.etree import XMLSyntaxError
from zipfile import BadZipFile, ZipFile
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document as LangchainDocument
from fastapi import UploadFile
from io import BytesIO
import os
import re
import sys
import sqlite3
from langchain_community.vectorstores import FAISS


# Fix for FAISS SQLite dependency in some environments
sys.modules["sqlite3"] = sqlite3

# No fixed extracted-character ceiling. Resource safety is enforced through
# bounded upload sizes, DOCX expansion checks and the chunk budget.
MAX_DOCUMENT_CHARS = None
MAX_DOCUMENT_CHUNKS = int(os.getenv("MAX_DOCUMENT_CHUNKS", "25000"))
MAX_DOCX_PART_BYTES = int(os.getenv("MAX_DOCX_PART_MIB", "64")) * 1024 * 1024
MAX_DOCX_TOTAL_BYTES = int(os.getenv("MAX_DOCX_TOTAL_MIB", "256")) * 1024 * 1024


# NEW: uploaded PDFs/DOCX often contain URLs inline in their text (e.g. a
# "senior citizen FD rates" page copy-pasted into a doc, with a link to the
# full rate sheet at the bottom). We want to cite those the same way the
# chatbot already cites scraped web pages — but the URL has to be extracted
# here, at preprocessing time, since by inference time we only have raw
# chunk text and no clean way to tell "this looks like a URL" from
# "this looks like an answer".
_URL_REGEX = re.compile(r'https?://[^\s<>\[\]{}"\'()]+')


def _extract_urls(text):
    """Finds URLs embedded in document text and returns a deduped list, in
    order of first appearance. Strips trailing punctuation (periods, commas,
    colons) that's often glued onto a URL by PDF text extraction or normal
    sentence punctuation, not part of the URL itself."""
    if not text:
        return []
    cleaned = []
    for url in _URL_REGEX.findall(text):
        url = url.rstrip('.,;:!?')
        if url and url not in cleaned:
            cleaned.append(url)
    return cleaned


def _strip_boilerplate_urls(per_page_urls, min_pages=3, frequency_threshold=0.5):
    """Given one URL list per page of a SINGLE document, drops any URL that
    appears on a large fraction of that document's pages.

    Multi-page PDFs (and long DOCX exports) very often carry the same
    header/footer links — "download our app", a gift-card promo, terms &
    conditions — printed verbatim on every page. _extract_urls() has no way
    to tell those apart from a genuine in-content reference just by looking
    at one page in isolation, so without this filter every chunk of the
    document inherits the SAME footer link(s) as its `source_urls`
    metadata — and the chatbot ends up citing that one irrelevant footer
    page after every single answer, no matter what the answer is actually
    about. URLs that repeat across most pages are treated as boilerplate.
    """
    total_pages = len(per_page_urls)
    if total_pages < min_pages:
        return per_page_urls  # not enough pages to tell boilerplate from content

    url_page_counts = {}
    for urls in per_page_urls:
        for url in set(urls):
            url_page_counts[url] = url_page_counts.get(url, 0) + 1

    threshold_count = max(min_pages, int(total_pages * frequency_threshold))
    boilerplate = {url for url, count in url_page_counts.items() if count >= threshold_count}

    if not boilerplate:
        return per_page_urls

    return [[u for u in urls if u not in boilerplate] for urls in per_page_urls]


def _dedupe_urls(urls):
    """Deduplicate URLs while preserving their original order."""
    out = []
    seen = set()
    for url in urls or []:
        url = (url or "").strip().rstrip('.,;:!?')
        if is_approved_source_url(url) and url not in seen:
            seen.add(url)
            out.append(url)
    return out


def _extract_pdf_annotation_urls(page):
    """Extract clickable hyperlink targets from a PDF page when PyPDF2 exposes them.

    This complements URLs visible in extracted text. It is deliberately best-effort:
    malformed annotations are ignored rather than failing preprocessing.
    """
    urls = []
    try:
        annotations = page.get("/Annots") or []
        for annotation_ref in annotations:
            try:
                annotation = annotation_ref.get_object()
                action = annotation.get("/A")
                if action:
                    uri = action.get("/URI")
                    if uri:
                        urls.append(str(uri))
            except Exception:
                continue
    except Exception:
        pass
    return _dedupe_urls(urls)


def _docx_paragraph_urls(paragraph):
    """Return both visible and embedded hyperlink URLs for a DOCX paragraph."""
    urls = _extract_urls(paragraph.text)
    try:
        # python-docx does not include hyperlink targets in paragraph.text.
        # Resolve r:id relationships directly from the paragraph XML.
        rel_ids = paragraph._p.xpath('.//w:hyperlink/@r:id')
        for rel_id in rel_ids:
            rel = paragraph.part.rels.get(rel_id)
            if rel is not None and getattr(rel, "target_ref", None):
                target = str(rel.target_ref)
                if target.startswith(("http://", "https://")):
                    urls.append(target)
    except Exception:
        pass
    return _dedupe_urls(urls)


def _append_document_chunks(output_docs, text_splitter, text, base_metadata, urls=None):
    """Split one logical source section and attach only its own relevant URLs.

    Important: URL metadata is attached AFTER logical-source segmentation, so a
    long document containing thousands of links can never copy all of those links
    onto every FAISS chunk.
    """
    if not text or not text.strip():
        return

    urls = _dedupe_urls(urls)
    for chunk in text_splitter.split_text(text.strip()):
        if not chunk.strip():
            continue

        metadata = dict(base_metadata)
        if len(urls) == 1:
            metadata["source_url"] = urls[0]
        # Prefer URLs actually present in this chunk. If the logical section has
        # exactly one source URL, it is safe to inherit it for all child chunks.
        # If a section has multiple URLs and this chunk contains none of them, do
        # not guess: leaving the chunk uncited is better than showing a wrong link.
        chunk_urls = _extract_urls(chunk)
        relevant_urls = [u for u in urls if u in chunk_urls]
        if not relevant_urls and len(urls) == 1:
            relevant_urls = urls

        if relevant_urls:
            metadata["source_urls"] = _dedupe_urls(relevant_urls)

        if len(output_docs) >= MAX_DOCUMENT_CHUNKS:
            raise DocumentProcessingError("The upload exceeds the document chunk limit.")
        output_docs.append(LangchainDocument(page_content=chunk, metadata=metadata))



def _build_docx_sections(docx):
    """
    Supports:
    1. Structured crawled DOCX:
       1. https://example.com/page
       Full Text
       ...
       Table Summaries
       ...

    2. Existing generic DOCX behavior.
    """

    heading_pattern = re.compile(
        r"^\s*\d+\.\s+(https?://\S+)\s*$",
        re.IGNORECASE
    )

    paragraphs = [
        (p.text.strip(), _docx_paragraph_urls(p))
        for p in docx.paragraphs
    ]

    # Detect the special numbered-URL export format.
    has_numbered_url_sections = any(
        heading_pattern.fullmatch(text)
        for text, _ in paragraphs
    )

    if has_numbered_url_sections:
        sections = []
        current_url = None
        current_lines = []
        mode = None

        def flush():
            if current_url and current_lines:
                content = "\n".join(current_lines).strip()
                if content:
                    sections.append((content, [current_url]))

        for text, _ in paragraphs:
            directory_source = re.match(r"^Source:\s*(https://\S+)\s*\|\s*Source dataset:", text, re.I)
            if directory_source and is_approved_source_url(directory_source[1]):
                flush()
                current_url = normalize_url(directory_source[1])
                current_lines = []
                mode = "full_text"
                continue
            match = heading_pattern.fullmatch(text)

            if match:
                flush()
                heading_url = match.group(1)
                current_url = normalize_url(heading_url) if is_approved_source_url(heading_url) else None
                current_lines = []
                mode = None
                continue

            if not current_url or not text:
                continue

            if text == "Full Text":
                mode = "full_text"
                continue

            if text == "Table Summaries":
                mode = "table_summaries"
                continue

            if text.startswith("Words:") and "Tables:" in text:
                continue

            if mode in ("full_text", "table_summaries"):
                current_lines.append(text)

        flush()

        return sections

    # Fallback: preserve existing behavior for normal DOCX uploads.
    all_urls = _dedupe_urls(
        [u for _, urls in paragraphs for u in urls]
    )

    if len(all_urls) <= 1:
        text = "\n\n".join(
            t for t, _ in paragraphs if t
        ).strip()
        return [(text, all_urls)] if text else []

    sections = []
    current_lines = []
    current_urls = []

    def flush_generic():
        nonlocal current_lines, current_urls

        text = "\n\n".join(current_lines).strip()
        if text:
            sections.append((
                text,
                _dedupe_urls(current_urls)
            ))

        current_lines = []
        current_urls = []

    for text, urls in paragraphs:
        if urls:
            flush_generic()
            current_urls = urls
            if text:
                current_lines.append(text)
        elif text:
            current_lines.append(text)

    flush_generic()
    return sections

class DocumentProcessingError(ValueError):
    pass


def _read_docx(file_object):
    try:
        with ZipFile(file_object) as package:
            parts = package.infolist()
            names = {part.filename for part in parts}
            if len(parts) > 2048 or sum(part.file_size for part in parts) > MAX_DOCX_TOTAL_BYTES:
                raise DocumentProcessingError("DOCX package exceeds expansion limits.")
            if (
                len(names) != len(parts)
                or not {"[Content_Types].xml", "word/document.xml"} <= names
                or "word/vbaproject.bin" in {name.lower() for name in names}
                or any(part.flag_bits & 1 for part in parts)
            ):
                raise DocumentProcessingError("Unsupported DOCX package.")
            if any(part.file_size > MAX_DOCX_PART_BYTES for part in parts):
                raise DocumentProcessingError("DOCX package part exceeds the expansion limit.")
        file_object.seek(0)
        return DocxDocument(file_object)
    except DocumentProcessingError:
        raise
    except (BadZipFile, OpcError, XMLSyntaxError, KeyError, ValueError, NotImplementedError) as exc:
        raise DocumentProcessingError("Unable to read DOCX document.") from exc


def _read_pdf_pages(file_object):
    try:
        reader = PdfReader(file_object)
        if reader.is_encrypted:
            raise DocumentProcessingError("Encrypted PDFs are not supported.")
        if len(reader.pages) > 2000:
            raise DocumentProcessingError("PDF exceeds the page limit.")
        result = []
        total_chars = 0
        for page in reader.pages:
            text = page.extract_text() or ""
            total_chars += len(text)
            if MAX_DOCUMENT_CHARS is not None and total_chars > MAX_DOCUMENT_CHARS:
                raise DocumentProcessingError("PDF exceeds the extracted text limit.")
            cleaned_text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
            urls = _dedupe_urls(_extract_urls(cleaned_text) + _extract_pdf_annotation_urls(page))
            result.append((cleaned_text, urls))
        return result
    except DocumentProcessingError:
        raise
    except (PyPdfError, KeyError, ValueError) as exc:
        raise DocumentProcessingError("Unable to read PDF document.") from exc


async def preprocess_text(files: list[UploadFile], size, overlap):
    docs = []
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)

    for file in files:
        filename = file.filename
        file_object = BytesIO(await file.read())
        lower_name = filename.lower()

        # ---------------- PDF ----------------
        if lower_name.endswith(".pdf"):
            pdf_pages = _read_pdf_pages(file_object)
            filtered_url_lists = _strip_boilerplate_urls([urls for _, urls in pdf_pages])
            for page_num, ((cleaned_text, _), page_urls) in enumerate(zip(pdf_pages, filtered_url_lists)):
                if not cleaned_text.strip():
                    continue

                base_metadata = {
                    "source_type": "document",
                    "source_name": filename,
                    "page": page_num,
                }

                # Split first, then attach only locally relevant URLs. A page with
                # one genuine source URL can safely pass it to all its chunks; a
                # page with many links will only cite links actually present in a
                # particular chunk instead of blindly copying every page link.
                _append_document_chunks(
                    docs, text_splitter, cleaned_text, base_metadata, page_urls
                )

        # ---------------- DOCX ----------------
        elif lower_name.endswith(".docx"):
            docx = _read_docx(file_object)
            sections = _build_docx_sections(docx)

            if MAX_DOCUMENT_CHARS is not None and sum(len(text) for text, _ in sections) > MAX_DOCUMENT_CHARS:
                raise DocumentProcessingError("DOCX exceeds the extracted text limit.")
            for section_num, (section_text, section_urls) in enumerate(sections, start=1):
                base_metadata = {
                    "source_type": "document",
                    "source_name": filename,
                    "section": section_num,
                }
                _append_document_chunks(
                    docs, text_splitter, section_text, base_metadata, section_urls
                )

        else:
            raise DocumentProcessingError("Unsupported document type.")

    if not docs:
        raise DocumentProcessingError("The documents contain no extractable text.")
    return docs


async def stage_faiss_documents(
    doc_files, chunk_size, chunk_overlap, staging_directory,
):
    from faiss_manager import write_faiss_staging

    if not doc_files:
        raise ValueError("At least one document is required")
    if not staging_directory:
        raise ValueError("Explicit staging directory required")

    texts = await preprocess_text(doc_files, chunk_size, chunk_overlap)
    vectorstore = FAISS.from_documents(texts, get_embeddings())
    write_faiss_staging(vectorstore, staging_directory)


# LEA PDF ships with the backend and is read directly by main.py for LEA
# questions. This avoids rebuilding the large FAISS index just for one PDF.
# If a full rebuild is done later, include this PDF in doc_files and keep
# AU_LEA_PDF_URL in the corresponding metadata record.
