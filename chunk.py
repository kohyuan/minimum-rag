"""Stage 1 (part 2): chunk cleaned text into retrieval-sized passages.

Option D — simplest reasonable chunker for now: split on Japanese sentence
boundaries (。) and pack whole sentences up to a janome-token budget, with a
1-sentence overlap. We do NOT cut mid-sentence. Structure-aware chunking is a
later climb (see docs/chunking.md) once retrieval failures justify it.
"""
import json
import re
from pathlib import Path

from janome.tokenizer import Tokenizer

from load import load_docs

_tok = Tokenizer()


def n_tokens(text: str) -> int:
    """JP morpheme count (janome). Used only as a size ruler."""
    return sum(1 for _ in _tok.tokenize(text, wakati=True))


def split_sentences(text: str) -> list[str]:
    # Keep the 。 on each sentence. Headings/markers (no 。) ride along with
    # the next sentence, which is fine for now.
    return [s for s in re.split(r"(?<=。)", text) if s.strip()]


def chunk_text(text: str, token_budget: int = 300,
               overlap_sentences: int = 1) -> list[str]:
    sents = split_sentences(text)
    chunks: list[str] = []
    cur: list[str] = []
    cur_tok = 0
    for s in sents:
        st = n_tokens(s)
        if cur and cur_tok + st > token_budget:
            chunks.append("".join(cur))
            cur = cur[-overlap_sentences:]
            cur_tok = sum(n_tokens(x) for x in cur)
        cur.append(s)
        cur_tok += st
    if cur:
        chunks.append("".join(cur))
    return chunks


def save_chunks(out_dir: str = "data/chunks", token_budget: int = 300) -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for stem, text in load_docs().items():
        chunks = chunk_text(text, token_budget=token_budget)
        out = Path(out_dir) / f"{stem}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for i, ch in enumerate(chunks):
                rec = {"id": f"{stem}-{i}", "source": stem, "text": ch}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # Report sizes + flag oversized single-sentence chunks (fail loud).
        toks = [n_tokens(c) for c in chunks]
        oversized = sum(1 for t in toks if t > token_budget)
        toks_sorted = sorted(toks)
        med = toks_sorted[len(toks_sorted) // 2]
        print(f"{out}: {len(chunks)} chunks | tokens min {min(toks)} "
              f"med {med} max {max(toks)} | oversized(>{token_budget}): "
              f"{oversized}")


if __name__ == "__main__":
    save_chunks()
