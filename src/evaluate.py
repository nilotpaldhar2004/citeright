"""Retrieval + generation ablation benchmark across dense, hybrid RRF and hybrid + cross-encoder.

Retrieval metrics (answerable questions unless noted):
  Hit Rate@k              : ground-truth (doc, page) appears in the top-k retrieved chunks
  MRR@k                   : mean reciprocal rank of the first ground-truth chunk
  Page-Citation Precision : top-1 chunk (the page that would be cited first) is the ground-truth page
  Unanswerable Refusal    : % of out-of-scope questions refused by the evidence grader
  Answerable False-Refusal: % of answerable questions wrongly refused by the grader
  Mean Latency            : retrieval + grading only (no LLM), averaged over all questions

Generation metrics (full agent with the real LLM):
  Model cited itself      : the LLM wrote a valid [file, p.X] citation without the guardrail adding one
  Answered by LLM         : answer text came from the LLM (not the extractive fallback)
  Fact hit / Fact recall  : key tokens of the reference answer found in the answer (citation text excluded)

Run from the repo root:  python -m src.evaluate [--no-generation]
"""
from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src import config
from src.graph import CITE_RE, CiteRightAgent
from src.ingest import ChunkStore, ingest_directory
from src.retriever import MODES, HybridRetriever

EVAL_DIR = config.BASE_DIR / "eval"
MODE_LABELS: Dict[str, str] = {
    "dense": "Baseline 1: Dense-Only (MiniLM)",
    "hybrid_rrf": "Baseline 2: Hybrid (Dense + BM25 RRF)",
    "hybrid_rerank": "Full Pipeline: Hybrid RRF + Cross-Encoder",
}
_FACT_STOP = frozenset("a an the of per within up to and for is are only from or in on by at".split())
_NUM_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def load_benchmark(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Load the ground-truth Q&A benchmark JSON."""
    return json.loads(Path(path or EVAL_DIR / "qa_benchmark.json").read_text())


def build_agent() -> CiteRightAgent:
    """Build an isolated in-memory agent over sample_docs/ (used by the CLI)."""
    store = ChunkStore(Path(tempfile.mkdtemp()) / "eval.sqlite3")
    retriever = HybridRetriever(store, in_memory=True)
    for res in ingest_directory(config.BASE_DIR / "sample_docs", store):
        retriever.index_chunks(res.new_chunks)
    return CiteRightAgent(retriever)


def _gt_match(chunk: Dict[str, Any], item: Dict[str, Any]) -> bool:
    return chunk["filename"] == item["doc_name"] and int(chunk["page_num"]) == int(item["page_num"])


def evaluate_mode(agent: CiteRightAgent, qa: List[Dict[str, Any]], mode: str,
                  top_k: int = config.FINAL_TOP_K) -> Dict[str, Any]:
    """Score one retrieval configuration over the whole benchmark (retrieval + grading, no LLM)."""
    hits = top1 = false_ref = refused_unans = 0
    rr = 0.0
    n_ans = n_un = 0
    latencies: List[float] = []
    missed: List[str] = []
    false_ids: List[str] = []
    for item in qa:
        out = agent.ask(item["question"], mode, top_k, generate=False)
        latencies.append(out["latency_ms"])
        if item["answerable"]:
            n_ans += 1
            chunks = out["chunks"][:top_k]
            rank = next((i for i, c in enumerate(chunks, 1) if _gt_match(c, item)), None)
            if rank is not None:
                hits += 1
                rr += 1.0 / rank
            else:
                missed.append(item["id"])
            top1 += int(rank == 1)
            if out["refused"]:
                false_ref += 1
                false_ids.append(item["id"])
        else:
            n_un += 1
            refused_unans += int(out["refused"])
    return {
        f"Hit Rate@{top_k}": round(hits / max(n_ans, 1), 3),
        f"MRR@{top_k}": round(rr / max(n_ans, 1), 3),
        "Page-Citation Precision": round(top1 / max(n_ans, 1), 3),
        "Unanswerable Refusal Accuracy (%)": round(100 * refused_unans / max(n_un, 1), 1),
        "Answerable False-Refusal (%)": round(100 * false_ref / max(n_ans, 1), 1),
        "Mean Latency (ms/query)": round(sum(latencies) / max(len(latencies), 1), 1),
        "_missed": missed, "_false_refusals": false_ids,
    }


def run_benchmark(agent: CiteRightAgent, qa: List[Dict[str, Any]], modes: Tuple[str, ...] = MODES,
                  top_k: int = config.FINAL_TOP_K) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Evaluate every mode after a warm-up pass (so model loading does not distort latency)."""
    agent.retriever.warmup()
    for m in modes:
        agent.ask("warm up query", m, top_k, generate=False)
    rows, details = [], {}
    for m in modes:
        res = evaluate_mode(agent, qa, m, top_k)
        details[m] = {"missed_question_ids": res.pop("_missed"),
                      "false_refusal_ids": res.pop("_false_refusals")}
        rows.append({"Configuration": MODE_LABELS[m], **res})
    return pd.DataFrame(rows), details


def fact_recall(reference: str, answer: str) -> float:
    """Fraction of key tokens (numbers, nouns) of the reference answer present in the answer.

    Citations such as [file.pdf, p.3] are removed first so page numbers cannot create false matches.
    """
    key = [t for t in _NUM_RE.findall(reference.lower()) if t not in _FACT_STOP]
    if not key:
        return 0.0
    got = set(_NUM_RE.findall(CITE_RE.sub(" ", answer).lower()))
    return sum(t in got for t in key) / len(key)


def evaluate_generation(agent: CiteRightAgent, qa: List[Dict[str, Any]], mode: str = "hybrid_rerank",
                        limit: Optional[int] = None) -> Dict[str, Any]:
    """End-to-end check of the full agent with the real generator (answers, citations, refusals)."""
    answerable = [q for q in qa if q["answerable"]][:limit]
    unanswerable = [q for q in qa if not q["answerable"]]
    rows: List[Dict[str, Any]] = []
    for item in answerable:
        out = agent.ask(item["question"], mode, generate=True)
        rec = fact_recall(item["reference_answer"], out["answer"])
        rows.append({
            "id": item["id"], "answered": not out["refused"],
            "page_correct": any(c["filename"] == item["doc_name"] and c["page_num"] == item["page_num"]
                                for c in out["citations"]),
            "model_cited": out["model_cited"], "source": out["answer_source"],
            "fact_recall": rec, "fact_hit": rec >= 0.5,
            "generation_ms": out["generation_ms"], "latency_ms": out["latency_ms"],
            "reference": item["reference_answer"], "answer": out["answer"]})
    refusals = [agent.ask(q["question"], mode, generate=True)["refused"] for q in unanswerable]
    n = max(len(rows), 1)
    pct = lambda k: round(100 * sum(bool(r[k]) for r in rows) / n, 1)
    return {
        "mode": mode, "generator": agent.generator.describe(), "n_answerable": len(rows),
        "answer_rate_pct": pct("answered"),
        "citation_page_accuracy_pct": pct("page_correct"),
        "model_cited_pct": pct("model_cited"),
        "llm_answer_pct": round(100 * sum(r["source"] == "llm" for r in rows) / n, 1),
        "fact_hit_pct": pct("fact_hit"),
        "mean_fact_recall": round(sum(r["fact_recall"] for r in rows) / n, 3),
        "e2e_refusal_accuracy_pct": round(100 * sum(refusals) / max(len(refusals), 1), 1),
        "mean_generation_ms": round(sum(r["generation_ms"] for r in rows) / n, 1),
        "mean_end_to_end_ms": round(sum(r["latency_ms"] for r in rows) / n, 1),
        "rows": rows,
    }


def save_results(df: pd.DataFrame, gen: Optional[Dict[str, Any]], details: Dict[str, Any],
                 agent: CiteRightAgent, qa: List[Dict[str, Any]]) -> Path:
    """Persist results to eval/results.json and eval/results.csv (consumed by the README generator)."""
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(EVAL_DIR / "results.csv", index=False)
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "thresholds": dict(config.GRADE_THRESHOLDS),
        "generator": agent.generator.describe(),
        "n_answerable": sum(q["answerable"] for q in qa),
        "n_unanswerable": sum(not q["answerable"] for q in qa),
        "n_chunks": agent.retriever.num_chunks,
        "retrieval": json.loads(df.to_json(orient="records")),
        "details": details,
        "generation": ({k: v for k, v in gen.items() if k != "rows"} if gen else None),
        "generation_rows": gen["rows"] if gen else [],
    }
    out = EVAL_DIR / "results.json"
    out.write_text(json.dumps(payload, indent=2))
    return out


def main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description="CiteRight retrieval/generation benchmark")
    parser.add_argument("--no-generation", action="store_true", help="skip the LLM generation check")
    args = parser.parse_args()
    agent, qa = build_agent(), load_benchmark()
    df, details = run_benchmark(agent, qa)
    print(df.to_string(index=False))
    gen = None if args.no_generation else evaluate_generation(agent, qa)
    if gen:
        print({k: v for k, v in gen.items() if k != "rows"})
    print("Saved:", save_results(df, gen, details, agent, qa))


if __name__ == "__main__":
    main()
