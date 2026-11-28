"""Hybrid retrieval: Qdrant dense + BM25 lexical, fused with RRF and optionally cross-encoder reranked."""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src import config
from src.ingest import Chunk, ChunkStore

MODES: Tuple[str, ...] = ("dense", "hybrid_rrf", "hybrid_rerank")

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
_STOPWORDS = frozenset(
    "a an and are as at be been by do does for from has have how in is it its of on or that the "
    "their this to was were what when which who will with within can".split())


def tokenize(text: str) -> List[str]:
    """Lowercase word/number tokens (keeps values such as '99.95') minus stopwords."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = config.RRF_K) -> Dict[int, float]:
    """Fuse ranked id lists: score(d) = sum_i 1 / (k + rank_i(d)), ranks starting at 1."""
    scores: Dict[int, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return scores


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


@dataclass
class RetrievedChunk:
    """A retrieved chunk with its metadata and scores."""

    id: int
    chunk_id: str
    doc_id: str
    filename: str
    page_num: int
    text: str
    mode: str
    score: float                       # primary ranking score for the mode used
    confidence: float                  # normalised 0-1 (cosine for dense/RRF, sigmoid(logit) for rerank)
    dense_score: Optional[float] = None
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None


class HybridRetriever:
    """Keeps Qdrant (dense) and BM25 (lexical) indexes synchronised with the SQLite ChunkStore."""

    def __init__(self, store: ChunkStore, in_memory: bool = False, device: Optional[str] = None) -> None:
        self.store = store
        self.device = device or config.get_device()
        self._lock = threading.RLock()
        self._embedder: Optional[SentenceTransformer] = None
        self._ce_tok = None
        self._ce_model = None
        self._chunks: Dict[int, Chunk] = {}
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_ids: List[int] = []
        self.collection = config.QDRANT_COLLECTION
        if in_memory:
            self.client = QdrantClient(":memory:")
        elif config.QDRANT_URL:
            self.client = QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)
        else:
            config.QDRANT_PATH.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(config.QDRANT_PATH))
        self.sync()

    # ------------------------------------------------------------- models
    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(config.EMBED_MODEL, device=self.device)
        return self._embedder

    def _embedding_dim(self) -> int:
        """Embedding size; uses the new sentence-transformers method name when available."""
        emb = self.embedder
        if hasattr(emb, "get_embedding_dimension"):
            return int(emb.get_embedding_dimension())
        return int(emb.get_sentence_embedding_dimension())

    def _load_cross_encoder(self) -> None:
        if self._ce_model is None:
            self._ce_tok = AutoTokenizer.from_pretrained(config.RERANK_MODEL)
            self._ce_model = AutoModelForSequenceClassification.from_pretrained(
                config.RERANK_MODEL).to(self.device).eval()

    def warmup(self) -> None:
        """Load both models so the first user request is fast."""
        _ = self.embedder
        self._load_cross_encoder()

    def _embed(self, texts: List[str]) -> np.ndarray:
        return self.embedder.encode(texts, batch_size=64, normalize_embeddings=True,
                                    convert_to_numpy=True, show_progress_bar=False)

    def _cross_encode(self, query: str, texts: List[str], batch_size: int = 16) -> np.ndarray:
        """Raw cross-encoder logits for (query, text) pairs."""
        if not texts:
            return np.array([], dtype=np.float32)
        self._load_cross_encoder()
        out: List[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                enc = self._ce_tok([query] * len(batch), batch, padding=True, truncation="only_second",
                                   max_length=512, return_tensors="pt").to(self.device)
                out.append(self._ce_model(**enc).logits.view(-1).float().cpu().numpy())
        return np.concatenate(out)

    # ------------------------------------------------------------- index sync
    def _ensure_collection(self, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection)
        if exists and recreate:
            self.client.delete_collection(self.collection)
            exists = False
        if not exists:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(size=self._embedding_dim(),
                                                   distance=models.Distance.COSINE))

    def _qdrant_ids(self) -> set:
        ids: set = set()
        offset = None
        while True:
            points, offset = self.client.scroll(self.collection, limit=512, offset=offset,
                                                with_payload=False, with_vectors=False)
            ids.update(int(p.id) for p in points)
            if offset is None:
                return ids

    def _upsert(self, chunks: List[Chunk], batch: int = 128) -> None:
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            vectors = self._embed([c.text for c in part])
            self.client.upsert(self.collection, points=[
                models.PointStruct(id=c.id, vector=v.tolist(),
                                   payload={"doc_id": c.doc_id, "filename": c.filename,
                                            "page_num": c.page_num, "chunk_id": c.chunk_id})
                for c, v in zip(part, vectors)])

    def _rebuild_bm25(self) -> None:
        self._bm25_ids = sorted(self._chunks)
        corpus = [tokenize(self._chunks[i].text) for i in self._bm25_ids]
        self._bm25 = BM25Okapi(corpus) if corpus and any(corpus) else None

    def sync(self) -> None:
        """Make Qdrant and BM25 match SQLite exactly (call on startup; safe to call anytime)."""
        with self._lock:
            chunks = self.store.all_chunks()
            self._chunks = {c.id: c for c in chunks}
            self._ensure_collection()
            try:
                indexed = self._qdrant_ids()
            except Exception:
                indexed = None
            if indexed != set(self._chunks):
                self._ensure_collection(recreate=True)
                self._upsert(chunks)
            self._rebuild_bm25()

    def index_chunks(self, new_chunks: List[Chunk]) -> None:
        """Incrementally add freshly ingested chunks to both indexes."""
        if not new_chunks:
            return
        with self._lock:
            for c in new_chunks:
                self._chunks[c.id] = c
            self._upsert(new_chunks)
            self._rebuild_bm25()

    def reset(self) -> None:
        """Wipe SQLite, Qdrant and BM25."""
        with self._lock:
            self.store.reset()
            self._chunks = {}
            self._ensure_collection(recreate=True)
            self._rebuild_bm25()

    def close(self) -> None:
        """Release the local Qdrant file lock (needed before re-creating a retriever in one process)."""
        try:
            self.client.close()
        except Exception:
            pass

    @property
    def num_chunks(self) -> int:
        return len(self._chunks)

    def stats(self) -> Dict[str, int]:
        return {"documents": len(self.store.list_documents()), "chunks": self.num_chunks}

    # ------------------------------------------------------------- search primitives
    def _dense_search(self, qvec: np.ndarray, k: int) -> List[Tuple[int, float]]:
        res = self.client.query_points(self.collection, query=qvec.tolist(), limit=k, with_payload=False)
        return [(int(p.id), float(p.score)) for p in res.points]

    def _bm25_search(self, query: str, k: int) -> List[Tuple[int, float]]:
        tokens = tokenize(query)
        if self._bm25 is None or not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        order = np.argsort(-scores)[:k]
        return [(self._bm25_ids[i], float(scores[i])) for i in order if scores[i] > 0]

    def _cosine_scores(self, ids: List[int], qvec: np.ndarray) -> Dict[int, float]:
        recs = self.client.retrieve(self.collection, ids=ids, with_vectors=True, with_payload=False)
        return {int(r.id): float(np.dot(qvec, np.asarray(r.vector))) for r in recs}

    def _build(self, cid: int, mode: str, *, score: float, confidence: float, **extra) -> RetrievedChunk:
        c = self._chunks[cid]
        return RetrievedChunk(id=c.id, chunk_id=c.chunk_id, doc_id=c.doc_id, filename=c.filename,
                              page_num=c.page_num, text=c.text, mode=mode, score=float(score),
                              confidence=float(confidence), **extra)

    # ------------------------------------------------------------- public API
    def retrieve(self, query: str, mode: str = "hybrid_rerank",
                 top_k: int = config.FINAL_TOP_K) -> List[RetrievedChunk]:
        """Retrieve the top_k chunks for a query using one of: dense | hybrid_rrf | hybrid_rerank."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        query = (query or "").strip()
        with self._lock:
            if not query or not self._chunks:
                return []
            qvec = self._embed([query])[0]
            dense_hits = self._dense_search(qvec, config.DENSE_TOP_K)
            dense_rank = {cid: r for r, (cid, _) in enumerate(dense_hits, 1)}
            dense_score = {cid: s for cid, s in dense_hits}

            if mode == "dense":
                return [self._build(cid, mode, score=s, confidence=_clip01(s),
                                    dense_score=s, dense_rank=dense_rank[cid])
                        for cid, s in dense_hits[:top_k]]

            bm_hits = self._bm25_search(query, config.BM25_TOP_K)
            bm_rank = {cid: r for r, (cid, _) in enumerate(bm_hits, 1)}
            fused = reciprocal_rank_fusion([[c for c, _ in dense_hits], [c for c, _ in bm_hits]],
                                           k=config.RRF_K)
            ranked = sorted(fused, key=lambda c: (-fused[c], c))
            missing = [c for c in ranked if c not in dense_score]
            if missing:
                dense_score.update(self._cosine_scores(missing, qvec))

            def common(cid: int) -> dict:
                return dict(dense_score=dense_score.get(cid), dense_rank=dense_rank.get(cid),
                            bm25_rank=bm_rank.get(cid), rrf_score=fused[cid])

            if mode == "hybrid_rrf":
                return [self._build(cid, mode, score=fused[cid],
                                    confidence=_clip01(dense_score.get(cid, 0.0)), **common(cid))
                        for cid in ranked[:top_k]]

            pool = ranked[:config.RERANK_POOL]
            logits = self._cross_encode(query, [self._chunks[c].text for c in pool])
            probs = _sigmoid(logits)
            order = np.argsort(-logits)[:top_k]
            return [self._build(pool[i], mode, score=float(logits[i]), confidence=float(probs[i]),
                                rerank_score=float(logits[i]), **common(pool[i]))
                    for i in order]
