"""build_corpus.py - PDF handbooks -> page-aware overlapping chunks (jsonl).

Usage: python build_corpus.py <pdf_v0> <pdf_v1> <corpus_dir> [--allow-skips]
Pages that fail extraction are LISTED in extraction_report.json. By default the
script stops if any page was skipped, because silently losing pages can delete
the very clause a query is about.
"""
import json
import os
import re
import sys

from pypdf import PdfReader


def chunk_words(words, size=100, stride=50):
    chunks = []
    for i in range(0, len(words), stride):
        piece = words[i:i + size]
        if piece:
            chunks.append(" ".join(piece))
        if i + size >= len(words):
            break
    return chunks


# Running page header = first two lines of a page: a page-number line ("26 | " or "|  27 ") then "Student's Handbook 2024-25".
# It names the handbook year, which would hand the retriever/LLM a version clue. Stripped ONLY at the very start of a page.
_HEADER_RE = re.compile(r"\A\s*(?:\d+\s*\|\s*|\|\s*\d+\s*)?\n?\s*Student['\u2019]s\s+Handbook\s+20\d\d\s*-\s*\d\d\s*\n")


def strip_running_header(text):
    new, k = _HEADER_RE.subn(" ", text, count=1)
    return new, bool(k)


def _pymupdf_page_text(path, n):
    """Fallback for pages pypdf cannot parse (e.g. pypdf 6.x LimitReachedError). Returns None if unavailable."""
    try:
        import pymupdf as fitz
    except ImportError:
        try:
            import fitz
        except ImportError:
            return None
    try:
        with fitz.open(path) as doc:
            return doc[n - 1].get_text()
    except Exception:
        return None


def read_pdf(path):
    """pypdf per page; if a page fails, retry THAT page with PyMuPDF and record it. Nothing is hidden."""
    pages, skipped, fallback = [], [], []
    reader = PdfReader(path)
    for n, page in enumerate(reader.pages, start=1):
        try:
            pages.append((n, page.extract_text() or ""))
        except Exception as e:
            alt = _pymupdf_page_text(path, n)
            if alt is not None:
                pages.append((n, alt))
                fallback.append({"page": n, "pypdf_error": str(e)[:120], "used": "pymupdf"})
            else:
                skipped.append({"page": n, "error": str(e)[:200]})
    return pages, skipped, fallback


def load_corpora(corpus_dir):
    corpora = {}
    for v in ("v0", "v1"):
        path = os.path.join(corpus_dir, f"corpus_{v}.jsonl")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found - run build_corpus.py first")
        with open(path, encoding="utf-8") as f:
            corpora[v] = [json.loads(line) for line in f if line.strip()]
    return corpora


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    allow = "--allow-skips" in sys.argv
    if len(args) != 3:
        sys.exit(__doc__)
    pdfs = {"v0": args[0], "v1": args[1]}
    out = args[2]
    os.makedirs(out, exist_ok=True)
    report = {}
    for v, pdf in pdfs.items():
        pages, skipped, fallback = read_pdf(pdf)
        n, stripped = 0, 0
        with open(os.path.join(out, f"corpus_{v}.jsonl"), "w", encoding="utf-8") as f:
            for pno, text in pages:
                text, hit = strip_running_header(text)
                stripped += hit
                for c in chunk_words(text.split()):
                    f.write(json.dumps({"id": f"{v}_p{pno}_c{n}", "page": pno, "text": c}) + "\n")
                    n += 1
        report[v] = {"pdf": pdf, "pages_ok": len(pages), "pages_skipped": skipped, "pages_pymupdf_fallback": fallback, "pages_header_stripped": stripped, "chunks": n}
        print(v, "chunks:", n, "skipped pages:", [s["page"] for s in skipped], "pymupdf fallback pages:", [s["page"] for s in fallback], "headers stripped:", stripped)
    with open(os.path.join(out, "extraction_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    if not allow and any(r["pages_skipped"] for r in report.values()):
        sys.exit("Pages were skipped (see extraction_report.json). Fix them or pass --allow-skips and report this in the paper.")


if __name__ == "__main__":
    main()
