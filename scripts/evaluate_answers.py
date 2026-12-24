"""Ask the real AI model every test question and save the replies, so that a person can judge them.

Usage: python scripts/evaluate_answers.py FOLDER_WITH_PDFS [ANOTHER_FOLDER ...] --save replies.json

It uses the key in .streamlit/secrets.toml, and sends the questions and matching passages to the provider.
Replies that were already saved are not asked again. The saved file contains text from the papers, so do not publish it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paper_rag.answer import SYSTEM_PROMPT, build_prompt, check_answer
from paper_rag.chunking import make_passages
from paper_rag.llm import ChatModel, LlmError
from paper_rag.pdf import read_pdf
from paper_rag.search import Index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--pause", type=float, default=15, help="seconds between questions, for free limits")
    options = parser.parse_args()

    settings = tomllib.loads((ROOT / ".streamlit" / "secrets.toml").read_text(encoding="utf-8-sig"))
    model = ChatModel.from_settings({name: str(value) for name, value in settings.items()})
    if model is None:
        parser.error("There is no LLM_API_KEY in .streamlit/secrets.toml.")
    files = [path for folder in options.folders for path in sorted(folder.glob("*.pdf"))]
    if not files:
        parser.error("There are no PDFs in these folders. Check the paths.")
    index = Index([passage for path in files for passage in make_passages(path.name, read_pdf(path.read_bytes()))])

    questions = json.loads((ROOT / "evaluation" / "questions.json").read_text(encoding="utf-8"))
    todo = [("original", item["question"], item) for item in questions["answerable"]]
    todo += [(group, question, None) for group in ("unrelated", "unrelated_harder") for question in questions[group]]
    todo += [("reworded", item["reworded"], item) for item in questions["answerable"]]
    saved = json.loads(options.save.read_text(encoding="utf-8")) if options.save.exists() else {}

    results = []
    for group, question, item in todo:
        hits = index.search(question)
        prompt = build_prompt(question, hits)
        key = json.dumps([model.model, SYSTEM_PROMPT, prompt])
        if hits and key not in saved:
            try:
                saved[key] = model.complete(SYSTEM_PROMPT, prompt)
            except LlmError as error:
                print(f"Stopped at '{question}': {error} Run the same command again to continue.")
                break
            options.save.write_text(json.dumps(saved), encoding="utf-8")
            time.sleep(options.pause)
        answer = check_answer(saved[key] if hits else "", hits)
        evidence = item["evidence"].lower() if item else None
        found = [n for n, hit in enumerate(hits, 1) if evidence and evidence in hit.passage.text.lower()]
        results.append((group, answer, bool(set(found) & set(answer.cited)), bool(hits)))
        print(f"\n[{group}] {question}\n  passages with the evidence: {found or 'none'}, cited: {list(answer.cited)}")
        print(f"  {answer.text or 'NOT FOUND'}", *(f"\n  ! {warning}" for warning in answer.warnings), flush=True)

    print()
    for group in dict.fromkeys(group for group, *_ in results):
        rows = [row for row in results if row[0] == group]
        print(
            f"{group}: {len(rows)} questions, {sum(a.found for _, a, _, _ in rows)} answered, "
            f"{sum(right for *_, right, _ in rows)} cite the evidence passage, "
            f"{sum(bool(a.warnings) for _, a, _, _ in rows)} with a warning"
        )


if __name__ == "__main__":
    main()
