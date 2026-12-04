"""Retrieval-augmented question answering over a Qdrant collection."""

from __future__ import annotations

import hashlib
import math
import re
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from langchain_qdrant.sparse_embeddings import SparseEmbeddings, SparseVector
from qdrant_client import QdrantClient, models

from app.config import Settings

DENSE, SPARSE = "dense", "sparse"
MODES = {"dense": RetrievalMode.DENSE, "sparse": RetrievalMode.SPARSE, "hybrid": RetrievalMode.HYBRID}

SYSTEM_PROMPT = (
    "You answer questions using only the numbered context passages. "
    "Cite the passages you use as [1], [2], ... right after the claim. "
    'If the passages do not contain the answer, say: "I don\'t know based on these documents." '
    "Be brief: at most four sentences."
)

STOPWORDS = set(
    "a an and are as at be by did do does for from how in is it its of on or that the this to "
    "was were what when where which who why with you your their there they these those than "
    "much many can could would should into about after before over under".split()
)


class HashSparse(SparseEmbeddings):
    """Term-frequency sparse vectors from hashed tokens. Offline stand-in for BM25 in tests."""

    def _vec(self, text: str) -> SparseVector:
        counts = Counter(
            int(hashlib.md5(t.encode()).hexdigest(), 16) % 100_000
            for t in re.findall(r"[a-z0-9]+", text.lower())
        )
        return SparseVector(indices=list(counts), values=[float(v) for v in counts.values()])

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> SparseVector:
        return self._vec(text)


@dataclass
class Answer:
    answer: str
    mode: str
    sources: list[dict] = field(default_factory=list)
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0


class RagEngine:
    def __init__(self, settings: Settings, dense: Embeddings, sparse: SparseEmbeddings, llm=None):
        self.settings = settings
        self.dense = dense
        self.sparse = sparse
        self.llm = llm
        if settings.qdrant_url == ":memory:":
            self.client = QdrantClient(location=":memory:")
        else:
            self.client = QdrantClient(url=settings.qdrant_url)
        self._ensure_collection()
        self.stores = {
            name: QdrantVectorStore(
                client=self.client,
                collection_name=settings.collection,
                embedding=dense,
                sparse_embedding=sparse,
                retrieval_mode=mode,
                vector_name=DENSE,
                sparse_vector_name=SPARSE,
                validate_collection_config=False,
            )
            for name, mode in MODES.items()
        }

    # ---------- collection ----------
    def _ensure_collection(self) -> None:
        name = self.settings.collection
        if self.client.collection_exists(name):
            return
        dim = len(self.dense.embed_query("dimension probe"))
        self.client.create_collection(
            collection_name=name,
            vectors_config={DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        if self.settings.qdrant_url != ":memory:":  # payload indexes only matter on a server
            self.client.create_payload_index(
                name, field_name="metadata.source", field_schema=models.PayloadSchemaType.KEYWORD
            )

    def add(self, chunks: list[Document]) -> int:
        if not chunks:
            return 0
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, c.metadata["chunk_id"])) for c in chunks]
        self.stores["hybrid"].add_documents(chunks, ids=ids)  # writes dense and sparse vectors
        return len(chunks)

    def sources(self) -> dict[str, int]:
        counts: Counter = Counter()
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.settings.collection, limit=256, offset=offset, with_payload=True
            )
            for p in points:
                counts[(p.payload or {}).get("metadata", {}).get("source", "?")] += 1
            if offset is None:
                break
        return dict(sorted(counts.items()))

    def delete_source(self, source: str) -> None:
        self.client.delete(
            self.settings.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="metadata.source", match=models.MatchValue(value=source))]
                )
            ),
        )

    # ---------- question answering ----------
    def retrieve(self, question: str, k: int, mode: str) -> list[tuple[Document, float]]:
        if mode not in self.stores:
            raise ValueError(f"mode must be one of {sorted(self.stores)}")
        return self.stores[mode].similarity_search_with_score(question, k=k)

    def ask(self, question: str, k: int | None = None, mode: str | None = None) -> Answer:
        k = k or self.settings.top_k
        mode = mode or self.settings.retrieval_mode
        t0 = time.perf_counter()
        hits = self.retrieve(question, k, mode)
        t1 = time.perf_counter()
        sources = [
            {
                "n": i + 1,
                "source": d.metadata.get("source"),
                "section": d.metadata.get("section"),
                "score": round(float(s), 4),
                "text": d.page_content,
            }
            for i, (d, s) in enumerate(hits)
        ]
        if not hits:
            return Answer("I don't know based on these documents.", "none", [], (t1 - t0) * 1000)
        if self.llm is not None:
            text, used = self._generate(question, hits), "llm"
        else:
            text, used = extractive_answer(question, [d for d, _ in hits]), "extractive"
        t2 = time.perf_counter()
        return Answer(text, used, sources, round((t1 - t0) * 1000, 1), round((t2 - t1) * 1000, 1))

    def _generate(self, question: str, hits: list[tuple[Document, float]]) -> str:
        context = "\n\n".join(
            f"[{i + 1}] ({d.metadata.get('source')} / {d.metadata.get('section') or '-'})\n{d.page_content}"
            for i, (d, _) in enumerate(hits)
        )
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}"),
        ]
        return str(self.llm.invoke(messages).content).strip()


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9][a-z0-9.\-%]*", text.lower()) if t not in STOPWORDS]


def _paragraphs(text: str) -> list[str]:
    """Re-join hard-wrapped Markdown lines into paragraphs; drop headings, tables, code and links."""
    paras, cur, in_code = [], [], False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("```"):
            in_code = not in_code
            continue
        skip = in_code or line.startswith(("#", "|", ">")) or any(c in line for c in "{}=") or "http" in line
        new_item = re.match(r"^([-*+]|\d+\.)\s", line) is not None
        if not line or skip or new_item:
            if cur:
                paras.append(" ".join(cur))
            cur = [] if (not line or skip) else [re.sub(r"^([-*+]|\d+\.)\s+", "", line)]
            continue
        cur.append(line)
    if cur:
        paras.append(" ".join(cur))
    return [re.sub(r"\*\*|__|`", "", p) for p in paras]


QUANTITY = re.compile(r"\b(how many|how much|how long|what share|what percent|accuracy|latency|rate|size)\b")


def extractive_answer(question: str, docs: list[Document], n_sentences: int = 2) -> str:
    """No-LLM fallback: return the sentences that share the most (rare) words with the question."""
    sentences, origin = [], []
    for i, d in enumerate(docs):
        for para in _paragraphs(d.page_content):
            for s in re.split(r"(?<=[.!?])\s+", para):
                s = s.strip(" -*")
                if len(s.split()) >= 5:
                    sentences.append(s)
                    origin.append(i + 1)
    if not sentences:
        return docs[0].page_content[:400]
    q = set(_tokens(question))
    wants_number = bool(QUANTITY.search(question.lower()))
    df = Counter(t for s in sentences for t in set(_tokens(s)))
    scored = []
    for idx, s in enumerate(sentences):
        toks = set(_tokens(s))
        score = sum(math.log(1 + len(sentences) / df[t]) for t in q & toks)
        if wants_number and re.search(r"\d", s):
            score *= 1.25
        scored.append((score, -idx, idx))
    best = sorted(scored, reverse=True)[:n_sentences]
    chosen = sorted(i for _, _, i in best)
    return " ".join(f"{sentences[i]} [{origin[i]}]" for i in chosen)
