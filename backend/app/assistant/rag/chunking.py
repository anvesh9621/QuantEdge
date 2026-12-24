"""Structure-aware Markdown document chunking."""

from dataclasses import dataclass
import re
from typing import List, Optional

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


@dataclass(frozen=True)
class TextChunk:
    chunk_index: int
    section_heading: Optional[str]
    content: str
    token_estimate: int


def estimate_tokens(text: str) -> int:
    # Approximate token count (~4 chars per token for English technical prose)
    return max(1, (len(text) + 3) // 4)


def _split_sections(markdown_text: str) -> List[tuple[Optional[str], str]]:
    lines = markdown_text.replace("\r\n", "\n").split("\n")
    sections: List[tuple[Optional[str], List[str]]] = []
    current_heading: Optional[str] = None
    current_lines: List[str] = []

    for line in lines:
        match = _HEADING_RE.match(line)
        if match:
            if current_lines and any(l.strip() for l in current_lines):
                sections.append((current_heading, current_lines))
            current_heading = match.group(2).strip()
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines and any(l.strip() for l in current_lines):
        sections.append((current_heading, current_lines))

    return [(h, "\n".join(body).strip()) for h, body in sections if "\n".join(body).strip()]


def chunk_markdown(
    text: str,
    *,
    target_tokens: int = 550,
    max_tokens: int = 800,
    overlap_tokens: int = 100,
) -> List[TextChunk]:
    """
    Split Markdown into heading-preserving chunks targeting 500-800 tokens
    with optional overlap when a single section exceeds max_tokens.
    """
    sections = _split_sections(text)
    if not sections:
        cleaned = text.strip()
        return (
            [TextChunk(chunk_index=0, section_heading=None, content=cleaned, token_estimate=estimate_tokens(cleaned))]
            if cleaned
            else []
        )

    raw_chunks: List[tuple[Optional[str], str]] = []
    buffer_heading: Optional[str] = None
    buffer_parts: List[str] = []
    buffer_tokens = 0

    def flush_buffer() -> None:
        nonlocal buffer_heading, buffer_parts, buffer_tokens
        if buffer_parts:
            combined = "\n\n".join(buffer_parts).strip()
            if combined:
                raw_chunks.append((buffer_heading, combined))
        buffer_heading = None
        buffer_parts = []
        buffer_tokens = 0

    for heading, sec_text in sections:
        sec_tokens = estimate_tokens(sec_text)
        if sec_tokens <= max_tokens:
            if buffer_parts and (buffer_tokens + sec_tokens) <= target_tokens:
                # If the buffered block is only a top-level "# Title" line, adopt the subsection heading
                if len(buffer_parts) == 1 and "\n" not in buffer_parts[0].strip() and heading:
                    buffer_heading = heading
                buffer_parts.append(sec_text)
                buffer_tokens += sec_tokens
                if not buffer_heading:
                    buffer_heading = heading
            else:
                flush_buffer()
                buffer_heading = heading
                buffer_parts = [sec_text]
                buffer_tokens = sec_tokens
        else:
            flush_buffer()
            # Split oversized section on paragraph boundaries without cutting formulas/lists mid-line
            paragraphs = [p.strip() for p in sec_text.split("\n\n") if p.strip()]
            sub_parts: List[str] = []
            sub_tokens = 0
            max_chars_overlap = overlap_tokens * 4

            for para in paragraphs:
                p_tokens = estimate_tokens(para)
                if sub_parts and (sub_tokens + p_tokens) > max_tokens:
                    joined = "\n\n".join(sub_parts).strip()
                    raw_chunks.append((heading, joined))
                    overlap_tail = joined[-max_chars_overlap:].strip() if max_chars_overlap > 0 else ""
                    sub_parts = [overlap_tail, para] if overlap_tail else [para]
                    sub_tokens = estimate_tokens("\n\n".join(sub_parts))
                else:
                    sub_parts.append(para)
                    sub_tokens += p_tokens

            if sub_parts:
                raw_chunks.append((heading, "\n\n".join(sub_parts).strip()))

    flush_buffer()

    return [
        TextChunk(
            chunk_index=idx,
            section_heading=heading,
            content=content,
            token_estimate=estimate_tokens(content),
        )
        for idx, (heading, content) in enumerate(raw_chunks)
    ]
