"""Stage 1 (part 1): load HTML -> clean text, losing no content.

JFSA pages render list markers (①②③) as <img alt="マル１">, so we replace
each <img> with its alt text before extracting — otherwise enumeration is lost.
"""
from pathlib import Path
import re
from bs4 import BeautifulSoup

# Tags that are page chrome, not document content. Safe to drop.
CHROME = ["script", "style", "noscript", "button", "form",
          "nav", "header", "footer", "link", "meta", "svg"]

# Boilerplate lines that leak into #main (translate banner, share button).
JUNK_LINES = {"Tweet"}
JUNK_PREFIXES = ("Note: This page is machine translated",)


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")

    # Real content is div#main; the surrounding article also holds the
    # breadcrumb (div#location), footer sitemap (section#sitemap) and
    # back-to-top link — none of which is document content.
    root = (soup.select_one("#main") or soup.select_one("article")
            or soup.body or soup)

    for tag in root.find_all(CHROME):
        tag.decompose()

    # Preserve info carried by alt text (the マル１ list markers) before extract.
    for img in root.find_all("img"):
        img.replace_with(img.get("alt", ""))

    # separator="\n" keeps block-level text from mashing together.
    text = root.get_text(separator="\n")

    # Tidy whitespace + drop known boilerplate lines (no content lost).
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines
             if ln and ln not in JUNK_LINES
             and not ln.startswith(JUNK_PREFIXES)]
    return "\n".join(lines)


def load_docs(raw_dir: str = "data/raw") -> dict[str, str]:
    docs = {}
    for path in sorted(Path(raw_dir).glob("*.html")):
        html = path.read_text(encoding="utf-8", errors="replace")
        docs[path.stem] = html_to_text(html)
    return docs


def save_processed(out_dir: str = "data/processed") -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for stem, text in load_docs().items():
        out = Path(out_dir) / f"{stem}.txt"
        out.write_text(text, encoding="utf-8")
        marks = len(re.findall(r"マル[０-９0-9]+", text))
        print(f"{out}: {len(text)} chars, {marks} マル markers, "
              f"{text.count(chr(10)) + 1} lines")


if __name__ == "__main__":
    save_processed()
