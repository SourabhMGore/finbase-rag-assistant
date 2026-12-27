import os
os.environ["USE_DENSE"] = "0"
os.environ.pop("GEMINI_API_KEY", None)

import numpy as np
import pytest
from fastapi.testclient import TestClient
from app import rag
from app.main import app, index

client = TestClient(app)
FD_MULTI = "What additional interest rate do senior citizens receive on fixed deposits, and what is the penalty for premature withdrawal?"


def test_ingestion_covers_all_six_pdfs():
    assert {chunk["source"] for chunk in index.chunks} == {f"sample_{n}.pdf" for n in range(1, 7)}


def test_currency_repair_is_targeted():
    assert rag.fix_currency("n1,00,000 in 12 months") == "₹1,00,000 in 12 months"
    assert rag.fix_currency("FinBase can help") == "FinBase can help"
    assert rag.fix_currency("■500") == "₹500"


def test_faq_dedup_preserves_different_policy_values():
    a = "Q001: Fee? (Operational case 1)\n3% applies [Reference Policy Section: Clause PL-REG-001]"
    b = "Q002: Fee? (Operational case 2)\n3% applies [Reference Policy Section: Clause PL-REG-002]"
    assert rag.dedupe_key(a) == rag.dedupe_key(b)
    assert rag.dedupe_key(a) != rag.dedupe_key(b.replace("3%", "1.5%"))


def test_fd_minimum_amount_retrieves_authoritative_section():
    hits, _ = index.search("What is the minimum fixed deposit amount?")
    assert hits and hits[0]["source"] == "sample_1.pdf"
    assert "Section 1" in hits[0]["section"]
    assert "₹1,000" in hits[0]["text"]


def test_personal_loan_after_30_months_retrieves_rule():
    hits, _ = index.search("How much do I pay to shut my personal loan early, after 30 months?")
    assert any(c["source"] == "sample_5.pdf" and "Section 6.2" in c["section"] and "1.5%" in c["text"] for c in hits)


def test_fd_multi_part_retrieves_both_policies():
    hits, _ = index.search(FD_MULTI)
    combined = " ".join(chunk["text"] for chunk in hits)
    assert "0.50%" in combined and "1.00%" in combined


def test_unsupported_questions_are_rejected():
    assert index.search("Who won the cricket world cup?")[0] == []
    assert index.search("Does FinBase offer a 30-year home loan?")[0] == []


def test_followup_question_uses_previous_context():
    result = rag.answer(index, "What about senior citizens?", ["What are the fixed deposit interest rates?"])
    assert result["sources"]
    assert any(source["source"] == "sample_1.pdf" for source in result["sources"])


def test_api_validation_and_health():
    assert client.post("/api/chat", json={"question": ""}).status_code == 422
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["status"] == "ok"
    assert client.get("/").status_code == 200


@pytest.mark.parametrize("reply,expected", [("3% [1]", True), ("3%", False), ("3% [99]", False)])
def test_citation_index_validation(monkeypatch, reply, expected):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(rag, "llm", lambda *args: reply)
    assert rag.answer(index, "personal loan foreclosure charge", [])["grounded"] is expected


def test_followup_detection():
    assert rag.needs_context("What about senior citizens?")
    assert not rag.needs_context("What is the penalty for premature withdrawal?")


def test_empty_index_is_safe(monkeypatch):
    monkeypatch.setattr(rag, "load_chunks", lambda: [])
    empty = rag.Index()
    assert empty.chunks == []
    assert empty.search("anything") == ([], 0.0)


def test_invalid_faiss_ids_are_filtered(monkeypatch):
    class Model:
        def query_embed(self, question):
            return [np.ones(3, dtype="float32")]
    class FakeIndex:
        def search(self, vectors, k):
            return np.array([[0.9, 0.1]], dtype="float32"), np.array([[0, -1]])
    old_model, old_faiss = index.model, index.faiss
    index.model, index.faiss = Model(), FakeIndex()
    try:
        assert index.rank("loan")[1] == [0]
    finally:
        index.model, index.faiss = old_model, old_faiss
