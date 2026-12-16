"""Document readers and a sentence-aware chunker with overlap."""
from __future__ import annotations

import csv
import io
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime

SUPPORTED_TYPES = ["pdf", "txt", "md", "docx", "csv"]


@dataclass
class Chunk:
    cid: int
    doc_id: str
    source: str
    text: str
    page: int | None = None
    section: str = ""

    @property
    def index_text(self) -> str:
        return f"{self.section}. {self.text}" if self.section else self.text

    @property
    def label(self) -> str:
        parts = [self.source]
        if self.page is not None:
            parts.append(f"page {self.page}")
        return ", ".join(parts)


@dataclass
class Document:
    doc_id: str
    name: str
    kind: str
    pages: int
    characters: int
    segments: list[tuple[int | None, str]] = field(repr=False, default_factory=list)
    added: str = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))
    chunks: int = 0


class IngestError(Exception):
    """Raised with a user-readable message when a file cannot be read."""


def _read_pdf(data: bytes) -> list[tuple[int | None, str]]:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            reader.decrypt("")
        pages = [(i + 1, (p.extract_text() or "").strip()) for i, p in enumerate(reader.pages)]
    except Exception as exc:
        raise IngestError(f"The PDF could not be parsed ({exc.__class__.__name__}).") from exc
    pages = [(n, t) for n, t in pages if t]
    if not pages:
        raise IngestError("No extractable text found. Scanned PDFs need OCR before they can be indexed.")
    return pages


def _read_docx(data: bytes) -> list[tuple[int | None, str]]:
    import docx

    try:
        d = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise IngestError(f"The Word file could not be parsed ({exc.__class__.__name__}).") from exc
    lines = []
    for para in d.paragraphs:
        text = para.text.strip()
        if not text:
            lines.append("")
            continue
        style = (para.style.name or "") if para.style is not None else ""
        if style.lower().startswith("heading") or style.lower() == "title":
            lines.append(f"# {text}")
        else:
            lines.append(text)
    for table in d.tables:
        lines.append("")
        for row in table.rows:
            lines.append(" | ".join(c.text.strip() for c in row.cells))
    text = "\n".join(lines).strip()
    if not text:
        raise IngestError("The Word file contains no text.")
    return [(None, text)]


def _read_csv(data: bytes) -> list[tuple[int | None, str]]:
    text = data.decode("utf-8", errors="replace")
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) < 2:
        raise IngestError("The CSV needs a header row and at least one data row.")
    header = [h.strip() or f"column_{i + 1}" for i, h in enumerate(rows[0])]
    out = []
    for row in rows[1:]:
        if not any(cell.strip() for cell in row):
            continue
        out.append("; ".join(f"{h}: {v.strip()}" for h, v in zip(header, row) if v.strip()))
    return [(None, "\n\n".join(out))]


def read_file(name: str, data: bytes) -> Document:
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext == "pdf":
        segments = _read_pdf(data)
    elif ext == "docx":
        segments = _read_docx(data)
    elif ext == "csv":
        segments = _read_csv(data)
    elif ext in ("txt", "md"):
        text = data.decode("utf-8", errors="replace").strip()
        if not text:
            raise IngestError("The file is empty.")
        segments = [(None, text)]
    else:
        raise IngestError(f"Unsupported file type '.{ext}'. Supported: {', '.join(SUPPORTED_TYPES)}.")
    return make_document(name, ext, segments)


def make_document(name: str, kind: str, segments: list[tuple[int | None, str]]) -> Document:
    pages = len([p for p, _ in segments if p is not None]) or 1
    return Document(
        doc_id=uuid.uuid4().hex[:10],
        name=name,
        kind=kind,
        pages=pages,
        characters=sum(len(t) for _, t in segments),
        segments=segments,
    )


_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*\S)\s*$")


def _units(paragraph: str, limit: int) -> list[str]:
    """Split a paragraph into sentences, hard-splitting any that exceed the limit."""
    units = []
    for sentence in _SENTENCE.split(paragraph):
        sentence = sentence.strip()
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 0, limit)
            cut = cut if cut > limit // 2 else limit
            units.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if sentence:
            units.append(sentence)
    return units


def chunk_document(doc: Document, start_cid: int, size: int = 900, overlap: int = 150) -> list[Chunk]:
    """Pack sentences into chunks of roughly `size` characters, carrying `overlap` characters forward.

    Chunks never cross a page boundary, and markdown or Word headings are kept as section metadata.
    """
    size = max(200, size)
    overlap = max(0, min(overlap, size // 2))
    chunks: list[Chunk] = []
    cid = start_cid

    for page, text in doc.segments:
        section = ""
        buffer: list[str] = []
        buffer_len = 0
        buffer_section = ""

        def flush(carry: bool) -> None:
            nonlocal buffer, buffer_len, cid
            body = " ".join(buffer).strip()
            if body:
                chunks.append(Chunk(cid, doc.doc_id, doc.name, body, page, buffer_section))
                cid += 1
            if carry and overlap:
                kept, total = [], 0
                for unit in reversed(buffer):
                    if total + len(unit) > overlap:
                        break
                    kept.insert(0, unit)
                    total += len(unit) + 1
                buffer, buffer_len = kept, total
            else:
                buffer, buffer_len = [], 0

        for paragraph in re.split(r"\n\s*\n", text):
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            heading = _HEADING.match(paragraph.splitlines()[0])
            if heading:
                flush(carry=False)
                section = heading.group(1).strip()
                paragraph = "\n".join(paragraph.splitlines()[1:]).strip()
                if not paragraph:
                    continue
            paragraph = re.sub(r"\s*\n\s*", " ", paragraph)
            for unit in _units(paragraph, size):
                if buffer and buffer_len + len(unit) + 1 > size:
                    flush(carry=True)
                if not buffer:
                    buffer_section = section
                buffer.append(unit)
                buffer_len += len(unit) + 1
        flush(carry=False)
    return chunks
