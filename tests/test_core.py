"""Fast unit tests. Run: pytest -q"""
import pytest

from src.graph import LLMGenerator, extract_citations, extractive_answer, is_refusal
from src.ingest import split_text
from src.retriever import reciprocal_rank_fusion, tokenize


def test_split_text_respects_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(400))
    chunks = split_text(text, 450, 80)
    assert len(chunks) > 1 and all(len(c) <= 450 for c in chunks)
    assert chunks[1].split()[0] in chunks[0]


def test_split_text_empty_and_invalid():
    assert split_text("   \n ") == []
    with pytest.raises(ValueError):
        split_text("abc", 50, 80)


def test_rrf_rewards_consensus():
    scores = reciprocal_rank_fusion([[1, 2], [3, 1]], k=60)
    assert max(scores, key=scores.get) == 1


def test_tokenizer_keeps_numeric_values():
    assert "99.95" in tokenize("Business plan: 99.95 percent uptime")


def test_citations_validated_against_evidence():
    ev = [{"filename": "a.pdf", "page_num": 2, "confidence": 0.9, "text": "x", "doc_id": "d", "chunk_id": "c"}]
    assert len(extract_citations("Yes [a.pdf, p.2]", ev)) == 1
    assert extract_citations("Made up [b.pdf, p.9]", ev) == []


def test_refusal_detection():
    assert is_refusal("I cannot find verified information about this in the uploaded documents.")


def test_extractive_answer_picks_overlapping_sentence():
    ev = [{"filename": "a.pdf", "page_num": 1, "confidence": 0.9,
           "text": "Tokens expire after 60 minutes. Keys rotate yearly."}]
    sentence, chunk = extractive_answer("How long do tokens last?", ev)
    assert "60 minutes" in sentence and chunk["page_num"] == 1


def test_no_llm_provider_raises_so_agent_falls_back():
    with pytest.raises(RuntimeError):
        LLMGenerator("none").generate("system", "user")
