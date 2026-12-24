"""Measure how often the right passage is found, and how often unrelated questions are refused.

Usage: python scripts/evaluate.py FOLDER_WITH_PDFS [ANOTHER_FOLDER ...] [--semantic]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paper_rag.chunking import make_passages
from paper_rag.pdf import read_pdf
from paper_rag.search import FastEmbedder, Hit, Index


def position(hits: list[Hit], paper: str, evidence: str) -> int | None:
    """Rank of the first passage from the right paper that contains the evidence text."""
    for rank, hit in enumerate(hits, start=1):
        if hit.passage.paper.startswith(paper) and evidence.lower() in hit.passage.text.lower():
            return rank
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--semantic", action="store_true", help="also use meaning search (downloads the model once)")
    options = parser.parse_args()

    questions = json.loads((ROOT / "evaluation" / "questions.json").read_text(encoding="utf-8"))
    for folder in options.folders:
        if not any(folder.glob("*.pdf")):
            parser.error(f"There are no PDFs in '{folder}'. Check the path.")
    files = [path for folder in options.folders for path in sorted(folder.glob("*.pdf"))]
    passages = [passage for path in files for passage in make_passages(path.name, read_pdf(path.read_bytes()))]
    names = {passage.paper for passage in passages}
    index = Index(passages, FastEmbedder(download=True) if options.semantic else None)

    print(f"{len(names)} papers, {len(passages)} passages, meaning search {'on' if options.semantic else 'off'}")
    for item in questions["answerable"]:
        if not any(name.startswith(item["paper"]) for name in names):
            parser.error(f"No PDF starting with '{item['paper']}' was found.")
        if not any(p.paper.startswith(item["paper"]) and item["evidence"].lower() in p.text.lower() for p in passages):
            print("evidence text is missing from the paper:", item)
    for wording in ("question", "reworded"):
        ranks = []
        print(f"\n== {wording}")
        for item in questions["answerable"]:
            rank = position(index.search(item[wording]), item["paper"], item["evidence"])
            ranks.append(rank)
            if rank is None:
                print("not found:", item[wording])
        total = len(ranks)
        for limit in (1, 3, 6):
            good = sum(rank is not None and rank <= limit for rank in ranks)
            print(f"right passage in top {limit}: {good}/{total} ({good / total:.0%})")
    for group in ("unrelated", "unrelated_harder"):
        accepted = [question for question in questions[group] if index.search(question)]
        print(f"\n== {group}\nrefused: {len(questions[group]) - len(accepted)}/{len(questions[group])}")
        for question in accepted:
            print("not refused:", question)


if __name__ == "__main__":
    main()
