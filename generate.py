"""Stage 4: generate. Stuff retrieved chunks into a prompt and let the LLM
answer ONLY from them. This is the full RAG loop:
load -> chunk -> embed -> store -> retrieve -> stuff -> generate.

Translated from the doc's OpenAI answer() to Gemini (CLAUDE.md). The two
load-bearing prompt phrases are kept verbatim (rule 5):
  - "ONLY the context below"  -> stops answering from training memory
  - "I don't have enough information to answer that" -> permission to refuse

Usage:
    python generate.py "あなたの質問" [k]
"""
import sys
import time

from google.genai.errors import ServerError

from embed_store import _client
from retrieve import retrieve

GEN_MODEL = "gemini-2.5-flash"


def _generate(prompt: str, retries: int = 3) -> str:
    # gemini-2.5-flash free tier throws transient 503s under load; retry.
    for attempt in range(retries):
        try:
            resp = _client.models.generate_content(
                model=GEN_MODEL, contents=prompt)
            return resp.text
        except ServerError as e:
            if e.code == 503 and attempt < retries - 1:
                wait = 5 * (attempt + 1)
                print(f"  503 overload, retrying in {wait}s...")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("unreachable")


def answer(question: str, k: int = 4) -> str:
    res = retrieve(question, k)
    chunks = res["documents"][0]
    context = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(chunks))

    prompt = f"""Answer the question using ONLY the context below.
If the context doesn't contain the answer, say "I don't have enough information
to answer that." Cite the chunks you used like [1], [2].

Context:
{context}

Question: {question}
"""
    return _generate(prompt)


def main() -> None:
    if len(sys.argv) < 2:
        print('usage: python generate.py "質問" [k]')
        sys.exit(1)
    question = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    print(f"Q: {question}\n")
    print(answer(question, k))


if __name__ == "__main__":
    main()
