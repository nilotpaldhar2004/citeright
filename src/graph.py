"""LangGraph agent: route -> retrieve -> grade evidence -> (refuse | cited answer)."""
from __future__ import annotations

import re
import time
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple, TypedDict

from langgraph.graph import END, START, StateGraph

from src import config
from src.retriever import HybridRetriever, tokenize

SYSTEM_PROMPT = (
    "You are CiteRight, a precise document assistant. Answer ONLY from the provided context.\n"
    "Rules:\n"
    "1. Answer ONLY what was asked using exact dates, numbers, and names verbatim from each item's own "
    "entry—never mix dates between different companies/items or extrapolate new dates.\n"
    "2. End each factual sentence with the source label exactly as shown in the context, e.g. [policy.pdf, p.2].\n"
    "3. For comparison questions, use one concise bullet per item (no filler intro/outro) and cite each "
    "item's exact [filename, p.X] source.\n"
    "4. Never answer with only a citation.\n"
    "5. If the context answers only part of a multi-part question, provide the supported facts with [filename, p.X] "
    "citations first, then add a brief note stating which specific detail is not covered in the uploaded documents "
    "(do NOT use the phrase 'cannot find verified information' when giving a partial answer). "
    "ONLY when ZERO parts of the question are supported by the context, reply exactly: " + config.REFUSAL_MESSAGE + "\n\n"
    "Example\n"
    "Context:\n[guide.pdf, p.4]\nTokens expire after 30 minutes.\n\n"
    "Question: How long do tokens last?\n"
    "Answer: Tokens expire after 30 minutes. [guide.pdf, p.4]"
)
CITE_RE = re.compile(r"\[(?:Source:\s*)?([^\[\]]+?),\s*p\.?\s*(\d+)\]", re.IGNORECASE)
_SENT_RE = re.compile(r"(?<=[.!?:;])\s+")


class AgentState(TypedDict, total=False):
    question: str
    mode: str
    top_k: int
    generate: bool
    session_id: str
    chunks: List[Dict[str, Any]]
    evidence: List[Dict[str, Any]]
    confidence: float
    threshold: float
    route: str
    reason: str
    answer: str
    answer_source: str
    model_cited: bool
    citations: List[Dict[str, Any]]
    refused: bool
    retrieval_ms: float
    generation_ms: float


class LLMGenerator:
    """Answer generator for any OpenAI-compatible API (Groq, OpenAI, ...).

    provider="none" disables the LLM: generate() raises, and the agent falls back to
    extractive answers built from the retrieved evidence. No model is ever downloaded.
    """

    def __init__(self, provider: Optional[str] = None) -> None:
        self.provider = (provider or config.LLM_PROVIDER).lower()
        self._client = None

    def describe(self) -> str:
        if self.provider == "openai":
            return f"openai-compatible:{config.OPENAI_MODEL}"
        return "extractive-only"

    def generate(self, system: str, user: str) -> str:
        if self.provider != "openai":
            raise RuntimeError("No LLM configured (set LLM_PROVIDER=openai and OPENAI_API_KEY)")
        if not config.OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is not set")
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=config.OPENAI_API_KEY,
                base_url=config.OPENAI_BASE_URL,
                timeout=config.LLM_TIMEOUT_S,
                max_retries=2,
            )
        extra = {}
        # Only reasoning-model families accept this parameter; sending it to a standard model
        # (llama-3.3-70b-versatile, gpt-4o-mini, ...) would return a 400 Bad Request.
        if config.LLM_REASONING_EFFORT and any(
            k in config.OPENAI_MODEL.lower() for k in ("gpt-oss", "qwen3", "o1", "o3", "r1")
        ):
            extra["reasoning_effort"] = config.LLM_REASONING_EFFORT
        resp = self._client.chat.completions.create(
            model=config.OPENAI_MODEL,
            temperature=0,
            max_completion_tokens=config.LLM_MAX_NEW_TOKENS,   # reasoning + answer tokens share this
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **extra,
        )
        return (resp.choices[0].message.content or "").strip()


def build_context(evidence: List[Dict[str, Any]], max_chars: int = config.MAX_CONTEXT_CHARS) -> str:
    """Render evidence chunks as labelled blocks (best first), truncated to a character budget."""
    parts: List[str] = []
    used = 0
    for c in sorted(evidence, key=lambda x: -x["confidence"]):
        block = f"[{c['filename']}, p.{c['page_num']}]\n{c['text']}"
        if used + len(block) > max_chars and parts:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)


def make_citation(c: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "filename": c["filename"],
        "page_num": int(c["page_num"]),
        "doc_id": c["doc_id"],
        "chunk_id": c["chunk_id"],
        "snippet": c["text"],
        "confidence": round(float(c["confidence"]), 4),
    }


def extract_citations(answer: str, evidence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return evidence chunks the answer cites with [filename, p.X]; hallucinated sources are dropped."""
    best: Dict[tuple, Dict[str, Any]] = {}
    for c in evidence:
        key = (c["filename"].lower(), int(c["page_num"]))
        if key not in best or c["confidence"] > best[key]["confidence"]:
            best[key] = c
    cited: List[Dict[str, Any]] = []
    for m in CITE_RE.finditer(answer):
        hit = best.get((m.group(1).strip().lower(), int(m.group(2))))
        if hit is not None and hit not in cited:
            cited.append(hit)
    return cited


def is_refusal(answer: str, has_valid_citations: bool = False) -> bool:
    """Treat as full refusal only when no valid citations support a partial answer."""
    if has_valid_citations:
        return False
    return "cannot find verified information" in answer.lower()


def extractive_answer(question: str, evidence: List[Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    """Pick the evidence sentence that best overlaps the question (used when the LLM gives no real answer)."""
    q = set(tokenize(question))
    best: Optional[Tuple[str, Dict[str, Any]]] = None
    best_score = -1.0
    for c in evidence:
        for sent in _SENT_RE.split(c["text"]):
            sent = sent.strip()
            if len(sent) < 15:
                continue
            score = len(q & set(tokenize(sent))) + 0.5 * c["confidence"]
            if score > best_score:
                best, best_score = (sent, c), score
    if best is None:
        top = max(evidence, key=lambda c: c["confidence"])
        return top["text"][:300], top
    return best[0][:300], best[1]


class CiteRightAgent:
    """Stateful LangGraph pipeline with evidence grading and strict citation/refusal guardrails."""

    def __init__(self, retriever: HybridRetriever, generator: Optional[LLMGenerator] = None) -> None:
        self.retriever = retriever
        self.generator = generator or LLMGenerator()
        self.graph = self._build_graph()

    # ------------------------------------------------------------- nodes
    def _route_query(self, state: AgentState) -> AgentState:
        if not (state.get("question") or "").strip():
            return {"route": "refuse", "reason": "empty_question", "answer": "Please enter a question."}
        session_id = state.get("session_id", "default")
        if self.retriever.stats(session_id=session_id)["chunks"] == 0:
            return {
                "route": "refuse",
                "reason": "no_documents",
                "answer": "No documents are indexed yet. Please upload a PDF first.",
            }
        return {"route": "retrieve"}

    def _retrieve(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        hits = self.retriever.retrieve(
            state["question"],
            state["mode"],
            state["top_k"],
            session_id=state.get("session_id", "default"),
        )
        return {
            "chunks": [asdict(h) for h in hits],
            "retrieval_ms": (time.perf_counter() - t0) * 1000,
        }

    def _grade_evidence(self, state: AgentState) -> AgentState:
        chunks = state.get("chunks") or []
        threshold = config.GRADE_THRESHOLDS[state["mode"]]
        confidence = max((c["confidence"] for c in chunks), default=0.0)
        if not chunks or confidence < threshold:
            return {
                "confidence": confidence,
                "threshold": threshold,
                "route": "refuse",
                "reason": "low_evidence",
                "evidence": [],
            }
        return {
            "confidence": confidence,
            "threshold": threshold,
            "route": "generate",
            "reason": "",
            "evidence": chunks,
        }

    def _refuse(self, state: AgentState) -> AgentState:
        return {
            "answer": state.get("answer") or config.REFUSAL_MESSAGE,
            "refused": True,
            "citations": [],
            "reason": state.get("reason") or "low_evidence",
            "answer_source": "refusal",
            "model_cited": False,
        }

    def _generate_cited_answer(self, state: AgentState) -> AgentState:
        evidence = state["evidence"]
        question = state["question"]
        top = max(evidence, key=lambda c: c["confidence"])

        if not state.get("generate", True):       # retrieval-only mode used by the benchmark
            return {
                "answer": "",
                "refused": False,
                "citations": [make_citation(top)],
                "generation_ms": 0.0,
                "answer_source": "none",
                "model_cited": False,
            }

        t0 = time.perf_counter()
        user = (
            f"Context:\n{build_context(evidence)}\n\nQuestion: {question}\n"
            "Answer (state the fact, then cite as [filename, p.X]):"
        )
        raw, error = "", None
        try:
            raw = self.generator.generate(SYSTEM_PROMPT, user)
        except Exception as exc:                  # LLM unavailable -> extractive fallback, never crash
            error = type(exc).__name__
        gen_ms = (time.perf_counter() - t0) * 1000

        cited_precheck = extract_citations(raw, evidence) if raw else []
        if raw and is_refusal(raw, has_valid_citations=bool(cited_precheck)):
            return {
                "answer": config.REFUSAL_MESSAGE,
                "refused": True,
                "citations": [],
                "reason": "model_refusal",
                "generation_ms": gen_ms,
                "answer_source": "refusal",
                "model_cited": False,
            }

        body = CITE_RE.sub("", raw).strip(" .,;:-\n\t")
        if error or len(re.findall(r"[a-z0-9]+", body.lower())) < 2:
            # Model returned nothing useful (empty or citation-only): answer extractively.
            sentence, chunk = extractive_answer(question, evidence)
            answer = f"{sentence} [{chunk['filename']}, p.{chunk['page_num']}]"
            return {
                "answer": answer,
                "refused": False,
                "citations": [make_citation(chunk)],
                "generation_ms": gen_ms,
                "answer_source": "extractive_fallback",
                "reason": f"fallback:{error or 'empty_llm_output'}",
                "model_cited": False,
            }

        cited = cited_precheck
        model_cited = bool(cited)
        answer = raw
        if not cited:                             # guardrail: every answer must carry a citation
            cited = [top]
            answer = f"{raw.rstrip()} [{top['filename']}, p.{top['page_num']}]"
        return {
            "answer": answer,
            "refused": False,
            "citations": [make_citation(c) for c in cited],
            "generation_ms": gen_ms,
            "answer_source": "llm",
            "model_cited": model_cited,
        }

    # ------------------------------------------------------------- graph
    def _build_graph(self):
        g = StateGraph(AgentState)
        g.add_node("route_query", self._route_query)
        g.add_node("retrieve", self._retrieve)
        g.add_node("grade_evidence", self._grade_evidence)
        g.add_node("refuse", self._refuse)
        g.add_node("generate_cited_answer", self._generate_cited_answer)
        g.add_edge(START, "route_query")
        g.add_conditional_edges(
            "route_query", lambda s: s["route"], {"retrieve": "retrieve", "refuse": "refuse"}
        )
        g.add_edge("retrieve", "grade_evidence")
        g.add_conditional_edges(
            "grade_evidence",
            lambda s: s["route"],
            {"generate": "generate_cited_answer", "refuse": "refuse"},
        )
        g.add_edge("generate_cited_answer", END)
        g.add_edge("refuse", END)
        return g.compile()

    def ask(
        self,
        question: str,
        mode: str = "hybrid_rerank",
        top_k: int = config.FINAL_TOP_K,
        generate: bool = True,
        session_id: str = "default",
    ) -> Dict[str, Any]:
        """Run the pipeline scoped to `session_id`. `generate=False` skips the LLM."""
        t0 = time.perf_counter()
        s = self.graph.invoke(
            {
                "question": question,
                "mode": mode,
                "top_k": top_k,
                "generate": generate,
                "session_id": session_id,
            }
        )
        return {
            "question": question,
            "mode": mode,
            "answer": s.get("answer", config.REFUSAL_MESSAGE),
            "answer_source": s.get("answer_source", ""),
            "model_cited": bool(s.get("model_cited", False)),
            "refused": bool(s.get("refused", False)),
            "reason": s.get("reason", ""),
            "confidence": float(s.get("confidence", 0.0)),
            "threshold": float(s.get("threshold", config.GRADE_THRESHOLDS.get(mode, 0.0))),
            "citations": s.get("citations", []),
            "chunks": s.get("chunks", []),
            "retrieval_ms": round(s.get("retrieval_ms", 0.0), 1),
            "generation_ms": round(s.get("generation_ms", 0.0), 1),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
