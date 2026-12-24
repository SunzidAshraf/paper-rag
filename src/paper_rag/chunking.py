"""Step 2: cut pages into short passages that remember where they came from."""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass

from .pdf import SOFT_HYPHEN, Page

TARGET_WORDS = 170
OVERLAP_SENTENCES = 2
MIN_WORDS = 8
_ABBREVIATION = re.compile(
    r"(?:\b(?:et al|e\.g|i\.e|fig|figs|eq|eqs|sec|ref|refs|vs|dr|prof|no|cf|approx|resp|[A-Z]))\.$", re.I
)
_SENTENCE_END = re.compile(r"[.!?][\"')\]]*\s+(?=[A-Z0-9\"'(\[])")


@dataclass(frozen=True)
class Passage:
    paper: str
    page: int
    text: str
    raw_lines: tuple[str, ...]  # the original lines, for highlighting on the page


def _join(page: Page) -> tuple[str, list[int]]:
    """Join lines into one text. Also return where each line starts in that text."""
    text, starts = "", []
    for line in page.lines:
        if text.endswith(SOFT_HYPHEN):
            text = text[:-1]  # 'head-' + 'line' becomes 'headline'
        elif text:
            text += " "
        starts.append(len(text))
        text += line.text
    return text.replace(SOFT_HYPHEN, "\u200b"), starts  # same length, so the starts stay correct


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Return (start, end) of each sentence, without splitting after 'et al.' or 'Fig.'."""
    spans, start = [], 0
    for match in _SENTENCE_END.finditer(text):
        if _ABBREVIATION.search(text[start : match.start() + 1]):
            continue
        spans.append((start, match.end()))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def _split_long(text: str, span: tuple[int, int]) -> list[tuple[int, int]]:
    """Tables have no full stops, so one 'sentence' can be huge. Cut it every TARGET_WORDS words."""
    words = list(re.finditer(r"\S+", text[span[0] : span[1]]))
    if len(words) <= TARGET_WORDS:
        return [span]
    cuts = [span[0] + words[i].start() for i in range(0, len(words), TARGET_WORDS)]
    return list(zip(cuts, [*cuts[1:], span[1]], strict=True))


def make_passages(paper: str, pages: list[Page]) -> list[Passage]:
    """Passages never cross a page, so every citation points to exactly one page."""
    passages = []
    for page in pages:
        text, starts = _join(page)
        spans = [part for span in split_sentences(text) for part in _split_long(text, span)]
        first = 0
        while first < len(spans):
            last, words = first, 0
            while last < len(spans):
                size = len(text[slice(*spans[last])].split())
                if words and words + size > TARGET_WORDS:
                    break
                words += size
                last += 1
            begin, end = spans[first][0], spans[last - 1][1]
            if words >= MIN_WORDS:
                line_from = bisect_right(starts, begin) - 1
                line_to = bisect_right(starts, end - 1)
                raw = tuple(line.raw for line in page.lines[line_from:line_to])
                passages.append(Passage(paper, page.number, text[begin:end].replace("\u200b", "").strip(), raw))
            if last >= len(spans):
                break
            first = max(first + 1, last - OVERLAP_SENTENCES)
    return passages
