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
    files = [path for folder in options.folders for path in sorted(folder.glob("*.pdf"))]
    passages = [passage for path in files for passage in make_passages(path.name, read_pdf(path.read_bytes()))]
    names = {passage.paper for passage in passages}
    index = Index(passages, FastEmbedder(download=True) if options.semantic else None)

    ranks = []
    for item in questions["answerable"]:
        if not any(name.startswith(item["paper"]) for name in names):
            parser.error(f"No PDF starting with '{item['paper']}' was found.")
        if not any(p.paper.startswith(item["paper"]) and item["evidence"].lower() in p.text.lower() for p in passages):
            print("evidence text is missing from the paper:", item)
        rank = position(index.search(item["question"]), item["paper"], item["evidence"])
        ranks.append(rank)
        if rank != 1:
            print(f"rank {rank}: {item['question']}")
    refused = 0
    for question in questions["unrelated"]:
        empty = not index.search(question)
        refused += empty
        if not empty:
            print("not refused:", question)

    total = len(ranks)
    print(f"\n{len(names)} papers, {len(passages)} passages, {total} questions")
    for limit in (1, 3, 6):
        good = sum(rank is not None and rank <= limit for rank in ranks)
        print(f"right passage in top {limit}: {good}/{total} ({good / total:.0%})")
    print(f"unrelated questions refused: {refused}/{len(questions['unrelated'])}")


if __name__ == "__main__":
    main()
