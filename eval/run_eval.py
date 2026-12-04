"""Retrieval evaluation: dense vs BM25 (sparse) vs hybrid on the sample corpus.

A question counts as a hit at k if one of the top-k chunks comes from the right
document AND contains the answer string. Reports Hit@1, Hit@3, Hit@5 and MRR@5,
with 95% bootstrap intervals for MRR, and the median retrieval latency.

Run:  python -m eval.run_eval            (uses the real FastEmbed models, CPU only)
"""

from __future__ import annotations

import json
import random
import statistics
import time
from pathlib import Path

from app.config import Settings
from app.ingest import split_document
from app.main import build_engine

ROOT = Path(__file__).resolve().parent.parent
K = 5


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def main() -> None:
    settings = Settings(qdrant_url=":memory:", collection="eval", llm_base_url="")
    engine = build_engine(settings)
    for path in sorted((ROOT / "data" / "sample_docs").glob("*.md")):
        engine.add(split_document(path.read_text(encoding="utf-8"), path.name))
    n_chunks = sum(engine.sources().values())
    questions = [json.loads(line) for line in (ROOT / "eval" / "questions.jsonl").open(encoding="utf-8")]

    results = {}
    for mode in ("dense", "sparse", "hybrid"):
        ranks, latencies = [], []
        for q in questions:
            t = time.perf_counter()
            hits = engine.retrieve(q["question"], K, mode)
            latencies.append((time.perf_counter() - t) * 1000)
            rank = next(
                (
                    i + 1
                    for i, (doc, _) in enumerate(hits)
                    if doc.metadata["source"] == q["source"] and q["answer"] in doc.page_content
                ),
                None,
            )
            ranks.append(rank)
        rr = [1 / r if r else 0.0 for r in ranks]
        lo, hi = bootstrap_ci(rr)
        results[mode] = {
            "hit@1": sum(1 for r in ranks if r == 1) / len(ranks),
            "hit@3": sum(1 for r in ranks if r and r <= 3) / len(ranks),
            "hit@5": sum(1 for r in ranks if r and r <= 5) / len(ranks),
            "mrr@5": statistics.fmean(rr),
            "mrr_ci95": [lo, hi],
            "median_ms": statistics.median(latencies),
            "misses": [q["question"] for q, r in zip(questions, ranks, strict=True) if not r],
        }

    out = {
        "questions": len(questions),
        "documents": len(engine.sources()),
        "chunks": n_chunks,
        "k": K,
        "dense_model": settings.dense_model,
        "sparse_model": settings.sparse_model,
        "results": results,
    }
    (ROOT / "eval" / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    lines = [
        f"Corpus: {out['documents']} documents, {n_chunks} chunks. {len(questions)} questions.",
        "",
        "| Retrieval | Hit@1 | Hit@3 | Hit@5 | MRR@5 (95% CI) | Median latency |",
        "|---|---|---|---|---|---|",
    ]
    names = {"dense": "Dense (BGE-small)", "sparse": "Sparse (BM25)", "hybrid": "Hybrid (RRF)"}
    for mode, r in results.items():
        lines.append(
            f"| {names[mode]} | {r['hit@1']:.2f} | {r['hit@3']:.2f} | {r['hit@5']:.2f} | "
            f"{r['mrr@5']:.3f} ({r['mrr_ci95'][0]:.3f}–{r['mrr_ci95'][1]:.3f}) | {r['median_ms']:.1f} ms |"
        )
    (ROOT / "eval" / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    for mode, r in results.items():
        if r["misses"]:
            print(f"\n{mode} misses:", *r["misses"], sep="\n  - ")


if __name__ == "__main__":
    main()
