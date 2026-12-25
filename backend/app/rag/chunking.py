"""Configurable chunking strategies preserving document and section metadata.

Strategies:
- recursive: Recursive character splitter respecting paragraphs, newlines, sentences, words.
- token_aware: Approximate token-budgeted splitter with configurable token overlap.
- metadata_aware: Preserves Markdown/DOCX/PDF section headings and page boundaries before splitting.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from app.rag.ingestion import ExtractedSection


@dataclass
class ChunkPayload:
    chunk_index: int
    content: str
    document_id: str
    document_name: str
    organization_id: str
    version: int
    page_number: Optional[int] = None
    section_heading: Optional[str] = None
    token_count: int = 0
    category: str = "general"
    visibility: str = "public"
    metadata: dict[str, object] = field(default_factory=dict)


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~4 chars per token for English prose)."""
    if not text:
        return 0
    words = len(text.split())
    char_est = max(1, len(text) // 4)
    return max(words, char_est)


def _split_recursive(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    separators = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "]
    chosen_sep = " "
    for sep in separators:
        if sep in text:
            chosen_sep = sep
            break

    parts = text.split(chosen_sep)
    chunks: list[str] = []
    current = ""

    for part in parts:
        piece = part if not current else f"{chosen_sep}{part}"
        if len(current) + len(piece) <= chunk_size:
            current += piece
        else:
            if current.strip():
                chunks.append(current.strip())
            if len(part) > chunk_size:
                # Hard slice oversized contiguous blocks
                step = max(1, chunk_size - chunk_overlap)
                for start in range(0, len(part), step):
                    sub = part[start : start + chunk_size].strip()
                    if sub:
                        chunks.append(sub)
                current = ""
            else:
                # Seed overlap tail from previous chunk
                if chunk_overlap > 0 and chunks:
                    tail = chunks[-1][-chunk_overlap:].strip()
                    candidate = f"{tail}{chosen_sep}{part}".strip() if tail else part
                    current = candidate if len(candidate) <= chunk_size else part
                else:
                    current = part

    if current.strip():
        chunks.append(current.strip())

    # Deduplicate adjacent identical segments
    deduped: list[str] = []
    for chunk in chunks:
        if not deduped or deduped[-1] != chunk:
            deduped.append(chunk)
    return deduped


def _split_token_aware(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    # Map target token budget back to approximate word count (~1.25 tokens/word)
    words_per_chunk = max(40, int(max_tokens / 1.25))
    overlap_words = max(0, min(words_per_chunk - 10, int(overlap_tokens / 1.25)))
    step = max(1, words_per_chunk - overlap_words)

    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + words_per_chunk]
        if not window:
            break
        chunks.append(" ".join(window).strip())
        if start + words_per_chunk >= len(words):
            break
    return chunks


def chunk_sections(
    sections: list[ExtractedSection],
    *,
    document_id: str,
    document_name: str,
    organization_id: str,
    version: int = 1,
    strategy: str = "metadata_aware",
    chunk_size: int = 700,
    chunk_overlap: int = 120,
    category: str = "general",
    visibility: str = "public",
) -> list[ChunkPayload]:
    """Chunk extracted sections using the configured strategy while preserving metadata."""
    chunk_size = max(150, chunk_size)
    chunk_overlap = max(0, min(chunk_overlap, chunk_size // 2))
    results: list[ChunkPayload] = []
    chunk_index = 0

    if strategy == "recursive":
        # Merge sections while retaining the first page/heading seen per block
        merged_blocks = [s.text for s in sections if s.text.strip()]
        full_text = "\n\n".join(merged_blocks)
        for piece in _split_recursive(full_text, chunk_size, chunk_overlap):
            results.append(
                ChunkPayload(
                    chunk_index=chunk_index,
                    content=piece,
                    document_id=document_id,
                    document_name=document_name,
                    organization_id=organization_id,
                    version=version,
                    page_number=sections[0].page_number if sections else None,
                    section_heading=None,
                    token_count=estimate_tokens(piece),
                    category=category,
                    visibility=visibility,
                    metadata={"strategy": "recursive"},
                )
            )
            chunk_index += 1
        return results

    if strategy == "token_aware":
        token_budget = max(80, chunk_size // 4)
        token_overlap = max(0, chunk_overlap // 4)
        for sec in sections:
            for piece in _split_token_aware(sec.text, token_budget, token_overlap):
                results.append(
                    ChunkPayload(
                        chunk_index=chunk_index,
                        content=piece,
                        document_id=document_id,
                        document_name=document_name,
                        organization_id=organization_id,
                        version=version,
                        page_number=sec.page_number,
                        section_heading=sec.section_heading,
                        token_count=estimate_tokens(piece),
                        category=category,
                        visibility=visibility,
                        metadata={**sec.metadata, "strategy": "token_aware"},
                    )
                )
                chunk_index += 1
        return results

    # Default: metadata_aware (respects section headings & page boundaries, prefixes heading context)
    for sec in sections:
        clean_sec = re.sub(r"\n{3,}", "\n\n", sec.text).strip()
        if not clean_sec:
            continue
        pieces = _split_recursive(clean_sec, chunk_size, chunk_overlap)
        for piece in pieces:
            prefix = f"[{sec.section_heading}]\n" if sec.section_heading and sec.section_heading not in piece[:60] else ""
            final_text = f"{prefix}{piece}".strip()
            results.append(
                ChunkPayload(
                    chunk_index=chunk_index,
                    content=final_text,
                    document_id=document_id,
                    document_name=document_name,
                    organization_id=organization_id,
                    version=version,
                    page_number=sec.page_number,
                    section_heading=sec.section_heading,
                    token_count=estimate_tokens(final_text),
                    category=category,
                    visibility=visibility,
                    metadata={**sec.metadata, "strategy": "metadata_aware"},
                )
            )
            chunk_index += 1

    return results
