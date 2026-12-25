"""Document ingestion pipeline supporting PDF, DOCX, TXT, Markdown, and CSV.

Provides validation, SHA-256 duplicate detection, safe UUID file persistence,
metadata extraction, and clean section/page-aware text extraction.
"""

from __future__ import annotations

import csv
import hashlib
import io
import mimetypes
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class IngestionError(ValueError):
    """Raised when uploaded file validation or text extraction fails."""


@dataclass
class ExtractedSection:
    text: str
    page_number: Optional[int] = None
    section_heading: Optional[str] = None
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass
class ExtractedDocument:
    filename: str
    mime_type: str
    sha256_hash: str
    file_size: int
    sections: list[ExtractedSection]
    title_hint: str
    extracted_metadata: dict[str, object] = field(default_factory=dict)


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_upload(filename: str, content: bytes) -> tuple[str, str]:
    """Validate uploaded filename, extension, non-empty payload, and size limits."""
    settings = get_settings()
    safe_name = Path(filename or "upload.txt").name
    ext = Path(safe_name).suffix.lower()

    if not ext or ext not in settings.allowed_extensions_set:
        allowed = ", ".join(sorted(settings.allowed_extensions_set))
        raise IngestionError(f"Unsupported file type '{ext or 'unknown'}'. Allowed: {allowed}")

    if not content or len(content) == 0:
        raise IngestionError("Uploaded file is empty.")

    if len(content) > settings.max_upload_size_bytes:
        raise IngestionError(
            f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB."
        )

    mime_type = mimetypes.guess_type(safe_name)[0] or "application/octet-stream"
    return safe_name, mime_type


def save_upload_bytes(content: bytes, ext: str, organization_id: str) -> str:
    """Persist upload bytes under a UUID path partitioned by organization_id."""
    settings = get_settings()
    org_dir = Path(settings.upload_dir) / organization_id
    org_dir.mkdir(parents=True, exist_ok=True)
    target = org_dir / f"{uuid.uuid4().hex}{ext.lower()}"
    target.write_bytes(content)
    return str(target)


def clean_text(raw: str) -> str:
    """Normalize line endings, drop null/control chars, collapse excess blank lines."""
    if not raw:
        return ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Collapse excessive horizontal whitespace per line while keeping paragraph breaks
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _extract_markdown_sections(text: str) -> list[ExtractedSection]:
    cleaned = clean_text(text)
    if not cleaned:
        return []
    sections: list[ExtractedSection] = []
    heading_re = re.compile(r"^(#{1,4})\s+(.+?)\s*$", re.M)
    matches = list(heading_re.finditer(cleaned))

    if not matches:
        return [ExtractedSection(text=cleaned, section_heading="Overview")]

    if matches[0].start() > 0:
        preamble = cleaned[: matches[0].start()].strip()
        if preamble:
            sections.append(ExtractedSection(text=preamble, section_heading="Overview"))

    for idx, match in enumerate(matches):
        heading = match.group(2).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
        body = cleaned[start:end].strip()
        if body:
            sections.append(ExtractedSection(text=body, section_heading=heading))

    return sections


def _extract_txt_sections(text: str) -> list[ExtractedSection]:
    cleaned = clean_text(text)
    if not cleaned:
        return []
    sections: list[ExtractedSection] = []
    current_heading = "General"
    buffer: list[str] = []

    for raw_line in cleaned.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        is_heading = (
            len(line) <= 72
            and (line.isupper() or line.endswith(":"))
            and re.search(r"[A-Za-z]", line) is not None
        )
        if is_heading:
            if buffer:
                sections.append(
                    ExtractedSection(text="\n".join(buffer), section_heading=current_heading)
                )
                buffer = []
            current_heading = line.rstrip(":").title() if line.isupper() else line.rstrip(":")
        else:
            buffer.append(line)

    if buffer:
        sections.append(
            ExtractedSection(text="\n".join(buffer), section_heading=current_heading)
        )
    return sections


def _extract_csv_sections(content: bytes) -> list[ExtractedSection]:
    decoded = content.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(decoded))
    if not reader.fieldnames:
        raise IngestionError("CSV file has no header row.")

    sections: list[ExtractedSection] = []
    batch: list[str] = []
    row_count = 0

    for idx, row in enumerate(reader, start=1):
        pairs = [f"{k.strip()}: {(v or '').strip()}" for k, v in row.items() if k and (v or "").strip()]
        if not pairs:
            continue
        batch.append(f"Row {idx} — " + " | ".join(pairs))
        row_count += 1
        if len(batch) >= 8:
            sections.append(
                ExtractedSection(
                    text="\n".join(batch),
                    page_number=None,
                    section_heading=f"Rows {idx - len(batch) + 1}-{idx}",
                    metadata={"source_type": "csv", "columns": list(reader.fieldnames)},
                )
            )
            batch = []

    if batch:
        sections.append(
            ExtractedSection(
                text="\n".join(batch),
                page_number=None,
                section_heading=f"Rows {row_count - len(batch) + 1}-{row_count}",
                metadata={"source_type": "csv", "columns": list(reader.fieldnames)},
            )
        )
    return sections


def _extract_pdf_sections(content: bytes) -> list[ExtractedSection]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise IngestionError("PDF support requires 'pypdf' to be installed.") from exc

    try:
        reader = PdfReader(io.BytesIO(content))
    except Exception as exc:
        raise IngestionError(f"Failed to parse PDF document: {exc}") from exc

    sections: list[ExtractedSection] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = clean_text(raw_text)
        if not cleaned:
            continue
        first_line = cleaned.split("\n", 1)[0].strip()
        heading = first_line[:90] if len(first_line) <= 90 else f"Page {page_idx}"
        sections.append(
            ExtractedSection(
                text=cleaned,
                page_number=page_idx,
                section_heading=heading,
                metadata={"source_type": "pdf"},
            )
        )
    if not sections:
        raise IngestionError("No extractable text found in PDF (scanned image-only PDFs require OCR).")
    return sections


def _extract_docx_sections(content: bytes) -> list[ExtractedSection]:
    try:
        from docx import Document as DocxDocument
    except ImportError as exc:
        raise IngestionError("DOCX support requires 'python-docx' to be installed.") from exc

    try:
        doc = DocxDocument(io.BytesIO(content))
    except Exception as exc:
        raise IngestionError(f"Failed to parse DOCX document: {exc}") from exc

    sections: list[ExtractedSection] = []
    current_heading = "Overview"
    buffer: list[str] = []

    for para in doc.paragraphs:
        text = clean_text(para.text)
        if not text:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if "heading" in style_name or "title" in style_name:
            if buffer:
                sections.append(
                    ExtractedSection(
                        text="\n\n".join(buffer),
                        section_heading=current_heading,
                        metadata={"source_type": "docx"},
                    )
                )
                buffer = []
            current_heading = text[:120]
        else:
            buffer.append(text)

    # Extract simple tables as structured text blocks
    for table_idx, table in enumerate(doc.tables, start=1):
        rows_text: list[str] = []
        for row in table.rows:
            cells = [clean_text(cell.text) for cell in row.cells]
            if any(cells):
                rows_text.append(" | ".join(cells))
        if rows_text:
            buffer.append(f"Table {table_idx}:\n" + "\n".join(rows_text))

    if buffer:
        sections.append(
            ExtractedSection(
                text="\n\n".join(buffer),
                section_heading=current_heading,
                metadata={"source_type": "docx"},
            )
        )

    if not sections:
        raise IngestionError("No extractable text found in DOCX document.")
    return sections


def extract_document(filename: str, content: bytes) -> ExtractedDocument:
    """Validate and extract clean structured sections from any supported file format."""
    safe_name, mime_type = validate_upload(filename, content)
    ext = Path(safe_name).suffix.lower()
    sha256_hash = compute_sha256(content)

    if ext == ".md":
        sections = _extract_markdown_sections(content.decode("utf-8-sig", errors="replace"))
    elif ext == ".txt":
        sections = _extract_txt_sections(content.decode("utf-8-sig", errors="replace"))
    elif ext == ".csv":
        sections = _extract_csv_sections(content)
    elif ext == ".pdf":
        sections = _extract_pdf_sections(content)
    elif ext == ".docx":
        sections = _extract_docx_sections(content)
    else:
        raise IngestionError(f"Unsupported extension: {ext}")

    if not sections:
        raise IngestionError(f"No readable content could be extracted from '{safe_name}'.")

    title_hint = Path(safe_name).stem.replace("_", " ").replace("-", " ").strip().title() or safe_name
    total_chars = sum(len(s.text) for s in sections)
    return ExtractedDocument(
        filename=safe_name,
        mime_type=mime_type,
        sha256_hash=sha256_hash,
        file_size=len(content),
        sections=sections,
        title_hint=title_hint,
        extracted_metadata={
            "extension": ext,
            "section_count": len(sections),
            "char_count": total_chars,
        },
    )
