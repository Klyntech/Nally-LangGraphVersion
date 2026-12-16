"""Token-based chunking that respects markdown headings and code fences.

Ported from OpenNally's nally/rag/chunking.py (simplified, no memory-trim
hooks needed on a normal host).
"""

from __future__ import annotations

import re
from functools import lru_cache

_ENC_NAME = "cl100k_base"
_FENCE_RE = re.compile(r"```[\s\S]*?```")
_HEADING_RE = re.compile(r"^#{1,6}\s")
_SENT_RE = re.compile(r"(?<=[.!?。！？])\s+|\n{2,}")


@lru_cache
def _enc():
    import tiktoken
    return tiktoken.get_encoding(_ENC_NAME)


def _tok(text: str) -> int:
    return len(_enc().encode(text))


def _tail_tokens(text: str, n: int) -> str:
    ids = _enc().encode(text)
    if len(ids) <= n:
        return text
    return _enc().decode(ids[-n:])


def _split_sections(text: str) -> list[str]:
    lines = text.split("\n")
    sections: list[str] = []
    cur: list[str] = []
    for line in lines:
        if _HEADING_RE.match(line) and cur and any(l.strip() for l in cur):
            sections.append("\n".join(cur).strip())
            cur = [line]
        else:
            cur.append(line)
    if cur and any(l.strip() for l in cur):
        sections.append("\n".join(cur).strip())
    return sections or ([text.strip()] if text.strip() else [])


def _segments(text: str) -> list[str]:
    parts: list[str] = []
    last = 0
    for m in _FENCE_RE.finditer(text):
        pre = text[last : m.start()]
        if pre.strip():
            parts.extend(_split_sections(pre))
        parts.append(m.group(0).strip())
        last = m.end()
    tail = text[last:]
    if tail.strip():
        parts.extend(_split_sections(tail))
    return [p for p in parts if p.strip()]


def _split_by_line(text: str, size: int, overlap: int) -> list[str]:
    lines = text.split("\n")
    out: list[str] = []
    buf: list[str] = []
    bl = 0
    for ln in lines:
        lt = _tok(ln) + 1
        if bl + lt > size and buf:
            out.append("\n".join(buf).strip())
            carry = _tail_tokens("\n".join(buf), overlap) if overlap else ""
            buf = [carry] if carry else []
            bl = _tok(carry) if carry else 0
        buf.append(ln)
        bl += lt
    if buf:
        out.append("\n".join(buf).strip())
    return [c for c in out if c.strip()]


def _split_by_sentence(text: str, size: int, overlap: int) -> list[str]:
    sents = _SENT_RE.split(text)
    out: list[str] = []
    buf: list[str] = []
    bl = 0
    for s in sents:
        if not s:
            continue
        st = _tok(s) + 1
        if bl + st > size and buf:
            joined = " ".join(buf).strip()
            out.append(joined)
            carry = _tail_tokens(joined, overlap) if overlap else ""
            buf = ([carry, s] if carry else [s])
            bl = (_tok(carry) if carry else 0) + st
        else:
            buf.append(s)
            bl += st
    if buf:
        out.append(" ".join(buf).strip())
    return [c for c in out if c.strip()]


def _split_long(text: str, size: int, overlap: int) -> list[str]:
    if text.lstrip().startswith("```"):
        return _split_by_line(text, size, overlap)
    return _split_by_sentence(text, size, overlap)


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into chunks of up to `size` tokens with `overlap` carry."""
    text = (text or "").strip()
    if not text:
        return []
    if overlap >= size:
        overlap = max(0, size // 4)

    units = _segments(text)
    chunks: list[str] = []
    buf: list[str] = []
    bl = 0

    def flush() -> None:
        nonlocal buf, bl
        if buf:
            chunks.append("\n".join(buf).strip())
        buf, bl = [], 0

    for unit in units:
        ut = _tok(unit)
        if ut > size:
            flush()
            chunks.extend(_split_long(unit, size, overlap))
            continue
        if bl + ut > size and buf:
            prev = "\n".join(buf)
            flush()
            if overlap:
                carry = _tail_tokens(prev, overlap)
                if carry:
                    buf = [carry]
                    bl = _tok(carry)
        buf.append(unit)
        bl += ut
    flush()
    return [c for c in chunks if c.strip()]
