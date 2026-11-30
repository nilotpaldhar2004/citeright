"""Page-aware PDF ingestion (native text + OCR fallback) and a SQLite chunk store (source of truth for BM25 + Qdrant)."""
from __future__ import annotations

import hashlib
import io
import re
import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

try:
    import pymupdf as fitz          # current import name (no FutureWarning)
except ImportError:                 # pragma: no cover - very old PyMuPDF
    import fitz  # type: ignore

from src import config

_WS_RE = re.compile(r"\s+")
MIN_CHUNK_CHARS = 20

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    session_id TEXT NOT NULL DEFAULT 'default',
    doc_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    pages INTEGER NOT NULL,
    n_chunks INTEGER NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (session_id, doc_id)
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL DEFAULT 'default',
    chunk_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    page_num INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    UNIQUE (session_id, chunk_id),
    FOREIGN KEY (session_id, doc_id) REFERENCES documents(session_id, doc_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_docs_session ON documents(session_id);
CREATE INDEX IF NOT EXISTS idx_chunks_session ON chunks(session_id);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(session_id, doc_id);
"""

_OCR_READY: Optional[bool] = None


def ocr_available() -> bool:
    """True when OCR is enabled and both pytesseract and the Tesseract binary are usable (cached)."""
    global _OCR_READY
    if not getattr(config, "OCR_ENABLED", True):
        return False
    if _OCR_READY is None:
        try:
            import pytesseract
            from PIL import Image  # noqa: F401

            pytesseract.get_tesseract_version()
            _OCR_READY = True
        except Exception:
            _OCR_READY = False
    return _OCR_READY


def _ocr_page(page: "fitz.Page") -> str:
    """Render a page and run Tesseract on it. Returns '' on any failure."""
    try:
        import pytesseract
        from PIL import Image

        dpi = int(getattr(config, "OCR_DPI", 200))
        lang = str(getattr(config, "OCR_LANG", "eng"))
        pix = page.get_pixmap(dpi=dpi)
        image = Image.open(io.BytesIO(pix.tobytes("png")))
        return pytesseract.image_to_string(image, lang=lang, timeout=60) or ""
    except Exception:
        return ""


def _extract_page_text(page: "fitz.Page", allow_ocr: bool = True) -> Tuple[str, bool]:
    """Return (text, used_ocr) for one page.

    Native text is used when the page has at least 15 characters (or OCR_MIN_CHARS if lower).
    Otherwise, if the page carries raster images (or has no text at all), the page is rendered
    and OCR'd; the OCR result replaces the native text only if it is longer. Degrades gracefully
    when Tesseract is unavailable.
    """
    try:
        native = page.get_text("text") or ""
    except Exception:
        native = ""
    stripped = native.strip()
    min_chars = min(15, int(getattr(config, "OCR_MIN_CHARS", 15)))
    if len(stripped) >= min_chars or not allow_ocr or not ocr_available():
        return native, False
    try:
        has_images = bool(page.get_images(full=True))
    except Exception:
        has_images = False
    if stripped and not has_images:            # short but genuine text page (e.g. a title page)
        return native, False
    ocr_text = _ocr_page(page)
    if len(ocr_text.strip()) > len(stripped):
        return ocr_text, True
    return native, False


@dataclass
class Chunk:
    """One retrievable text span. `id` is the SQLite rowid and doubles as the Qdrant point id."""

    doc_id: str
    filename: str
    page_num: int          # 1-based
    chunk_index: int       # index within the page
    text: str
    chunk_id: str = ""
    id: int = 0
    session_id: str = "default"


@dataclass
class IngestResult:
    """Outcome of ingesting one PDF. `new_chunks` must be passed to the retriever for indexing."""

    doc_id: str
    filename: str
    pages: int
    chunks: int
    status: str            # ok | duplicate | empty | no_text | encrypted | error
    message: str = ""
    new_chunks: List[Chunk] = field(default_factory=list)
    ocr_pages: int = 0

    def to_dict(self) -> Dict[str, object]:
        return {
            "doc_id": self.doc_id,
            "filename": self.filename,
            "pages": self.pages,
            "chunks": self.chunks,
            "status": self.status,
            "message": self.message,
            "ocr_pages": self.ocr_pages,
        }


def clean_text(text: str) -> str:
    """Strip NULs and collapse all whitespace runs to a single space."""
    return _WS_RE.sub(" ", (text or "").replace("\x00", " ")).strip()


def split_text(
    text: str,
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> List[str]:
    """Split text into overlapping character windows, preferring word boundaries."""
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be larger than overlap")
    text = clean_text(text)
    n = len(text)
    if n == 0:
        return []
    if n <= chunk_size:
        return [text]
    pieces: List[str] = []
    start = 0
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            cut = text.rfind(" ", start + chunk_size // 2, end)
            if cut != -1:
                end = cut
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= n:
            break
        nxt = end - overlap
        if nxt > 0 and text[nxt - 1] != " ":          # snap forward to a word start
            sp = text.find(" ", nxt, end)
            if sp != -1:
                nxt = sp + 1
        start = max(nxt, start + 1)
    return pieces


class ChunkStore:
    """Thread-safe SQLite persistence for documents and chunks isolated by `session_id`."""

    def __init__(self, db_path: Union[str, Path] = config.SQLITE_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._lock, closing(self._connect()) as conn:
            self._migrate_if_needed(conn)
            conn.executescript(SCHEMA)
            conn.commit()

    def _migrate_if_needed(self, conn: sqlite3.Connection) -> None:
        """Upgrade legacy single-tenant SQLite tables to include `session_id`."""
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='documents'"
        ).fetchone()
        if not row:
            return
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(documents)").fetchall()}
        if "session_id" not in cols:
            conn.executescript(
                """
                DROP TABLE IF EXISTS chunks;
                DROP TABLE IF EXISTS documents;
                """
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def has_document(self, doc_id: str, session_id: str = "default") -> bool:
        return self.get_document(doc_id, session_id=session_id) is not None

    def get_document(self, doc_id: str, session_id: str = "default") -> Optional[Dict[str, object]]:
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE session_id = ? AND doc_id = ?",
                (session_id, doc_id),
            ).fetchone()
            return dict(row) if row else None

    def add_document(
        self,
        doc_id: str,
        filename: str,
        pages: int,
        chunks: List[Chunk],
        session_id: str = "default",
    ) -> List[Chunk]:
        """Insert a document and its chunks atomically; returns chunks with `id` populated."""
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    "INSERT OR REPLACE INTO documents (session_id, doc_id, filename, pages, n_chunks, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (session_id, doc_id, filename, pages, len(chunks), time.time()),
                )
                conn.executemany(
                    "INSERT INTO chunks (session_id, chunk_id, doc_id, filename, page_num, chunk_index, text) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        (session_id, c.chunk_id, c.doc_id, c.filename, c.page_num, c.chunk_index, c.text)
                        for c in chunks
                    ],
                )
                rows = conn.execute(
                    "SELECT chunk_id, id FROM chunks WHERE session_id = ? AND doc_id = ?",
                    (session_id, doc_id),
                ).fetchall()
                id_map = {r["chunk_id"]: int(r["id"]) for r in rows}
                for c in chunks:
                    c.id = id_map[c.chunk_id]
                    c.session_id = session_id
        return chunks

    def all_chunks(self, session_id: Optional[str] = None) -> List[Chunk]:
        with self._lock, closing(self._connect()) as conn:
            if session_id is not None:
                rows = conn.execute(
                    "SELECT * FROM chunks WHERE session_id = ? ORDER BY id", (session_id,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM chunks ORDER BY id").fetchall()
        return [
            Chunk(
                doc_id=r["doc_id"],
                filename=r["filename"],
                page_num=r["page_num"],
                chunk_index=r["chunk_index"],
                text=r["text"],
                chunk_id=r["chunk_id"],
                id=r["id"],
                session_id=r["session_id"],
            )
            for r in rows
        ]

    def list_documents(self, session_id: str = "default") -> List[Dict[str, object]]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE session_id = ? ORDER BY created_at",
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def count_chunks(self, session_id: Optional[str] = None) -> int:
        with self._lock, closing(self._connect()) as conn:
            if session_id is not None:
                return int(
                    conn.execute(
                        "SELECT COUNT(*) FROM chunks WHERE session_id = ?", (session_id,)
                    ).fetchone()[0]
                )
            return int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def delete_expired_sessions(self, ttl_hours: int = config.SESSION_TTL_HOURS) -> List[str]:
        """Delete sessions whose newest document is older than `ttl_hours`; returns removed session IDs."""
        if ttl_hours <= 0:
            return []
        cutoff = time.time() - (ttl_hours * 3600)
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT session_id FROM documents GROUP BY session_id HAVING MAX(created_at) < ?",
                (cutoff,),
            ).fetchall()
            expired = [str(r["session_id"]) for r in rows]
            if expired:
                placeholders = ",".join("?" for _ in expired)
                with conn:
                    conn.execute(f"DELETE FROM chunks WHERE session_id IN ({placeholders})", expired)
                    conn.execute(f"DELETE FROM documents WHERE session_id IN ({placeholders})", expired)
        return expired

    def reset(self, session_id: Optional[str] = None) -> None:
        """Delete documents and chunks for `session_id` (or all sessions if None)."""
        with self._lock, closing(self._connect()) as conn:
            with conn:
                if session_id is not None:
                    conn.execute("DELETE FROM chunks WHERE session_id = ?", (session_id,))
                    conn.execute("DELETE FROM documents WHERE session_id = ?", (session_id,))
                else:
                    conn.execute("DELETE FROM chunks")
                    conn.execute("DELETE FROM documents")


def ingest_pdf(
    source: Union[str, Path, bytes],
    store: ChunkStore,
    filename: Optional[str] = None,
    session_id: str = "default",
) -> IngestResult:
    """Extract a PDF page-by-page (OCR fallback for scanned pages), chunk it, and persist the chunks.

    Never raises for bad input: empty, encrypted, corrupt, or unreadable files return an
    `IngestResult` with a descriptive `status` and `message`.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        filename = filename or path.name
        try:
            data = path.read_bytes()
        except OSError as exc:
            return IngestResult("", filename, 0, 0, "error", f"Cannot read file: {exc}")
    else:
        data = bytes(source)
        filename = filename or "uploaded.pdf"
    filename = Path(filename).name

    if not data:
        return IngestResult("", filename, 0, 0, "empty", "The file is empty.")

    doc_id = hashlib.sha1(data).hexdigest()[:12]
    existing = store.get_document(doc_id, session_id=session_id)
    if existing:
        return IngestResult(
            doc_id,
            str(existing["filename"]),
            int(existing["pages"]),
            int(existing["n_chunks"]),
            "duplicate",
            "This document is already indexed.",
        )

    try:
        pdf = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:  # corrupt / not a PDF
        return IngestResult(doc_id, filename, 0, 0, "error", f"Could not open PDF: {exc}")

    ocr_pages = 0
    max_ocr = int(getattr(config, "OCR_MAX_PAGES", 50))
    try:
        if pdf.needs_pass:
            return IngestResult(doc_id, filename, 0, 0, "encrypted", "Password-protected PDFs are not supported.")
        total_pages = pdf.page_count
        chunks: List[Chunk] = []
        for page_index in range(total_pages):
            try:
                page_text, used_ocr = _extract_page_text(
                    pdf[page_index], allow_ocr=ocr_pages < max_ocr
                )
            except Exception:
                continue                                   # skip unreadable page, keep the rest
            ocr_pages += int(used_ocr)
            for idx, piece in enumerate(split_text(page_text)):
                if len(piece) < MIN_CHUNK_CHARS:
                    continue
                chunks.append(
                    Chunk(
                        doc_id=doc_id,
                        filename=filename,
                        page_num=page_index + 1,
                        chunk_index=idx,
                        text=piece,
                        chunk_id=f"{doc_id}:p{page_index + 1}:c{idx}",
                        session_id=session_id,
                    )
                )
    finally:
        pdf.close()

    if not chunks:
        hint = (
            "OCR found no readable text."
            if ocr_available()
            else "This looks like a scanned PDF and OCR (Tesseract) is not available."
        )
        return IngestResult(
            doc_id,
            filename,
            total_pages,
            0,
            "no_text",
            f"No extractable text found. {hint}",
            ocr_pages=ocr_pages,
        )

    store.add_document(doc_id, filename, total_pages, chunks, session_id=session_id)
    note = f"Indexed ({ocr_pages} page(s) read with OCR)." if ocr_pages else "Indexed."
    return IngestResult(
        doc_id,
        filename,
        total_pages,
        len(chunks),
        "ok",
        note,
        new_chunks=chunks,
        ocr_pages=ocr_pages,
    )


def ingest_directory(
    directory: Union[str, Path],
    store: ChunkStore,
    session_id: str = "default",
) -> List[IngestResult]:
    """Ingest every *.pdf in a directory (non-recursive) for `session_id`."""
    return [ingest_pdf(p, store, session_id=session_id) for p in sorted(Path(directory).glob("*.pdf"))]
