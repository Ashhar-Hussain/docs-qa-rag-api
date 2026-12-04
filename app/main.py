"""FastAPI service: upload documents, ask questions, get cited answers."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.ingest import read_file, split_document
from app.rag import RagEngine


class AskRequest(BaseModel):
    question: str = Field(
        min_length=3, max_length=1000, examples=["How much accuracy did the models lose under shift?"]
    )
    top_k: int | None = Field(default=None, ge=1, le=20)
    mode: str | None = Field(default=None, pattern="^(dense|sparse|hybrid)$")


class Source(BaseModel):
    n: int
    source: str | None
    section: str | None
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    mode: str
    sources: list[Source]
    retrieval_ms: float
    generation_ms: float


class TextDocument(BaseModel):
    source: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1)


def build_engine(settings: Settings) -> RagEngine:
    """Real back-ends: FastEmbed dense (BGE-small) + BM25 sparse, optional OpenAI-compatible LLM."""
    from langchain_qdrant import FastEmbedSparse

    from app.embeddings import FastEmbedDense

    llm = None
    if settings.llm_base_url:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_s,
        )
    return RagEngine(
        settings,
        dense=FastEmbedDense(settings.dense_model),
        sparse=FastEmbedSparse(model_name=settings.sparse_model),
        llm=llm,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "engine", None) is None:  # tests inject their own engine
        app.state.engine = build_engine(get_settings())
    yield


app = FastAPI(
    title="Docs QA RAG API",
    version="1.0.0",
    description="Upload documents, ask questions, get answers with numbered sources.",
    lifespan=lifespan,
)


def engine() -> RagEngine:
    return app.state.engine


Engine = Annotated[RagEngine, Depends(engine)]


@app.get("/health")
def health(eng: Engine) -> dict:
    return {
        "status": "ok",
        "llm": eng.llm is not None,
        "retrieval_mode": eng.settings.retrieval_mode,
        "chunks": sum(eng.sources().values()),
    }


@app.post("/documents", status_code=201)
async def upload(files: Annotated[list[UploadFile], File()], eng: Engine) -> dict:
    settings = eng.settings
    added = {}
    for f in files:
        data = await f.read()
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"{f.filename} is larger than {settings.max_upload_mb} MB")
        try:
            text = read_file(f.filename or "upload.txt", data)
        except ValueError as e:
            raise HTTPException(415, str(e)) from e
        chunks = split_document(text, f.filename or "upload", settings.chunk_size, settings.chunk_overlap)
        added[f.filename] = eng.add(chunks)
    return {"added_chunks": added}


@app.post("/documents/text", status_code=201)
def upload_text(doc: TextDocument, eng: Engine) -> dict:
    s = eng.settings
    chunks = split_document(doc.text, doc.source, s.chunk_size, s.chunk_overlap)
    return {"added_chunks": {doc.source: eng.add(chunks)}}


@app.get("/documents")
def list_documents(eng: Engine) -> dict:
    return {"sources": eng.sources()}


@app.delete("/documents/{source}")
def delete_document(source: str, eng: Engine) -> dict:
    if source not in eng.sources():
        raise HTTPException(404, f"No document named {source}")
    eng.delete_source(source)
    return {"deleted": source}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, eng: Engine) -> AskResponse:
    if not eng.sources():
        raise HTTPException(409, "No documents yet. Upload some with POST /documents.")
    a = eng.ask(req.question, req.top_k, req.mode)
    return AskResponse(**a.__dict__)
