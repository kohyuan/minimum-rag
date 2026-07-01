"""Stage 2: embed chunks with Gemini and store them in Chroma.

Translated from the doc's OpenAI code (CLAUDE.md): only embed() changes.
Chroma is provider-agnostic — it stores whatever vectors we hand it.
"""
import json
import os
import time
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ClientError

load_dotenv()

EMBED_MODEL = "gemini-embedding-001"
# Free tier allows ~100 embedded items/minute. Stay under it.
FREE_TIER_PER_MIN = 90
_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

db = chromadb.PersistentClient(path="rag_db")
# cosine matches the "nearest by cosine similarity" mental model in the doc.
collection = db.get_or_create_collection(
    "jfsa", metadata={"hnsw:space": "cosine"})


def _embed_batch(texts: list[str], task_type: str) -> list[list[float]]:
    """One API call, retrying once on a 429 using the server's retry delay."""
    for attempt in range(2):
        try:
            resp = _client.models.embed_content(
                model=EMBED_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            return [e.values for e in resp.embeddings]
        except ClientError as e:
            if e.code == 429 and attempt == 0:
                print("  429 quota hit, waiting 60s then retrying...")
                time.sleep(60)
                continue
            raise
    raise RuntimeError("unreachable")


def embed(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT",
          batch: int = FREE_TIER_PER_MIN) -> list[list[float]]:
    """Embed texts, throttled to the free-tier per-minute quota.
    task_type=RETRIEVAL_DOCUMENT for stored chunks, RETRIEVAL_QUERY for a
    search question (asymmetric embeddings)."""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch):
        if i > 0:  # respect the per-minute quota between batches
            print(f"  ...{i}/{len(texts)} embedded, sleeping 61s for quota")
            time.sleep(61)
        vectors.extend(_embed_batch(texts[i:i + batch], task_type))
    return vectors


def index_all(chunks_dir: str = "data/chunks") -> None:
    # Load every chunk first, then embed in one throttled pass so the
    # per-minute window is respected globally (not reset per file).
    recs = []
    for path in sorted(Path(chunks_dir).glob("*.jsonl")):
        recs += [json.loads(line) for line in path.read_text(
            encoding="utf-8").splitlines() if line.strip()]

    texts = [r["text"] for r in recs]
    print(f"embedding {len(texts)} chunks (throttled ~{FREE_TIER_PER_MIN}/min)")
    vectors = embed(texts)

    collection.upsert(  # upsert so re-running doesn't duplicate
        ids=[r["id"] for r in recs],
        documents=texts,
        embeddings=vectors,
        metadatas=[{"source": r["source"]} for r in recs],
    )
    print(f"indexed {len(recs)} chunks (dim={len(vectors[0])}) | "
          f"collection 'jfsa' total: {collection.count()}")


if __name__ == "__main__":
    index_all()
