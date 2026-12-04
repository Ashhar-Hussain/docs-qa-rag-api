"""API tests. They use in-memory Qdrant, hashed embeddings and a fake LLM, so they run offline."""

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.config import Settings
from app.embeddings import HashEmbeddings
from app.ingest import split_document
from app.main import app
from app.rag import HashSparse, RagEngine, extractive_answer

DOC = """# Wildfire study
## Results
Six models scored 97.9 to 99.0 percent on the benchmark test set.
On an independent dataset of 2,699 images every model lost about 24 accuracy points.
## Compression
Post-training INT8 quantization cost at most one point in-domain but up to 5.8 points under shift.
"""


def make_engine(llm=None) -> RagEngine:
    settings = Settings(qdrant_url=":memory:", collection="test", retrieval_mode="hybrid", top_k=3)
    return RagEngine(settings, dense=HashEmbeddings(), sparse=HashSparse(), llm=llm)


@pytest.fixture
def client():
    app.state.engine = make_engine()
    with TestClient(app) as c:
        yield c
    app.state.engine = None


def test_health_starts_empty(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["chunks"] == 0


def test_ask_without_documents_is_409(client):
    assert client.post("/ask", json={"question": "anything here?"}).status_code == 409


def test_upload_list_ask_delete(client):
    r = client.post("/documents", files={"files": ("wildfire.md", DOC.encode(), "text/markdown")})
    assert r.status_code == 201 and r.json()["added_chunks"]["wildfire.md"] >= 1
    assert "wildfire.md" in client.get("/documents").json()["sources"]

    r = client.post("/ask", json={"question": "How many images were in the independent dataset?"})
    body = r.json()
    assert r.status_code == 200
    assert body["mode"] == "extractive"
    assert "2,699" in body["answer"]
    assert body["sources"][0]["source"] == "wildfire.md"

    assert client.delete("/documents/wildfire.md").status_code == 200
    assert client.get("/documents").json()["sources"] == {}


def test_reupload_does_not_duplicate(client):
    for _ in range(2):
        client.post("/documents/text", json={"source": "w.md", "text": DOC})
    n = client.get("/documents").json()["sources"]["w.md"]
    assert n == len(split_document(DOC, "w.md"))


def test_rejects_unsupported_file(client):
    r = client.post("/documents", files={"files": ("x.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 415


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid"])
def test_all_retrieval_modes(mode):
    eng = make_engine()
    eng.add(split_document(DOC, "w.md"))
    hits = eng.retrieve("INT8 quantization under shift", k=2, mode=mode)
    assert hits and "quantization" in hits[0][0].page_content.lower()


def test_llm_path_uses_context_and_returns_text():
    llm = FakeListChatModel(responses=["Every model lost about 24 points [1]."])
    eng = make_engine(llm=llm)
    eng.add(split_document(DOC, "w.md"))
    a = eng.ask("How much accuracy was lost under shift?")
    assert a.mode == "llm" and "[1]" in a.answer and a.sources


def test_extractive_answer_picks_matching_sentence():
    docs = split_document(DOC, "w.md")
    out = extractive_answer("What did INT8 quantization cost under shift?", docs, n_sentences=1)
    assert "5.8 points" in out
