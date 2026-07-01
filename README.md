# minimum-rag

Minimum hand-built RAG (~80 lines, no framework) over a Japanese
financial-regulatory (JFSA) corpus.
Pipeline: **load → chunk → embed → store → retrieve → generate**.

- **Provider:** Google Gemini — embeddings `gemini-embedding-001`, generation
  `gemini-2.5-flash`.
- **Vector store:** ChromaDB, committed under `rag_db/` as a runnable snapshot —
  no re-index needed to start querying.

## Setup

Requires Python 3.11+ and a Gemini API key (Google AI Studio, free tier).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "GEMINI_API_KEY=your_key_here" > .env
```

## Run

`rag_db/` ships pre-built, so you can query straight away.

Ask a question (retrieve chunks + generate a grounded answer):

```bash
python generate.py "内部管理部門は何を検証しますか"
python generate.py "質問" 6          # optional k = chunks retrieved (default 4)
```

Inspect retrieval alone — the chunks, no LLM answer:

```bash
python retrieve.py "質問" [k]
```

Both embed the question via Gemini, so any query needs `GEMINI_API_KEY` set.

## Rebuild the index (optional)

Only if you change the corpus. Run in order:

```bash
python load.py          # data/raw HTML  → data/processed text
python chunk.py         # text           → data/chunks/*.jsonl  (janome, 300-token budget)
python embed_store.py   # chunks         → embeddings in rag_db/  (calls Gemini)
```
