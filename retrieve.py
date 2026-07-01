"""Stage 3: retrieve. Embed a question, ask Chroma for the nearest chunks,
and print them so we can eyeball retrieval BEFORE adding the LLM (CLAUDE.md
rule 3 — most "bad answers" are really "wrong chunks retrieved").

Usage:
    python retrieve.py "あなたの質問" [k]
"""
import sys

from embed_store import collection, embed


def retrieve(question: str, k: int = 4) -> dict:
    # RETRIEVAL_QUERY pairs with the RETRIEVAL_DOCUMENT vectors we stored.
    qvec = embed([question], task_type="RETRIEVAL_QUERY")[0]
    return collection.query(query_embeddings=[qvec], n_results=k)


def main() -> None:
    if len(sys.argv) < 2:
        print('usage: python retrieve.py "質問" [k]')
        sys.exit(1)
    question = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 4

    res = retrieve(question, k)
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]

    print(f"Q: {question}\n")
    for rank, (doc, meta, dist) in enumerate(zip(docs, metas, dists), 1):
        # cosine distance: lower = more similar (0 = identical direction).
        print(f"--- #{rank} | {meta['source']} | cos_dist={dist:.4f} ---")
        print(doc.strip())
        print()


if __name__ == "__main__":
    main()
