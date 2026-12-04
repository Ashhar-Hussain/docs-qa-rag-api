"""Upload the sample documents to a running API: python scripts/ingest_samples.py [http://localhost:8000]"""

import sys
from pathlib import Path

import httpx

base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
docs = sorted((Path(__file__).resolve().parent.parent / "data" / "sample_docs").glob("*.md"))
files = [("files", (p.name, p.read_bytes(), "text/markdown")) for p in docs]
r = httpx.post(f"{base}/documents", files=files, timeout=300)
r.raise_for_status()
print(r.json())
