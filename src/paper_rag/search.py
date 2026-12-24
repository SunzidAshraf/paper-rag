"""Step 3: find the passages that best match a question.

Keyword search (BM25) finds exact terms such as 'BanglaBERT' or '0.8231'.
Meaning search (embeddings) finds passages that use different words for the same idea.
When both are on, their two rankings are merged.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .chunking import Passage

MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_FOLDER = Path.home() / ".cache" / "paper-rag"  # the default is the Temp folder, which gets cleaned
MIN_COVERAGE = 0.4  # share of the question's important words the best passages must contain
MIN_SIMILARITY = 0.62  # or how close in meaning the best passage must be
_STOPWORDS = (
    "a an and are as at be been but by can could did do does for from had has have how i if in into is it its me many "
    "much my not of on or our paper papers study should so than that the their them then there these they this those "
    "to use used uses using was we were what when where which who whom whose why will with would you your about "
    "author authors tell explain describe give show say says between during"
)


class Embedder(Protocol):
    def passages(self, texts: Sequence[str]) -> np.ndarray: ...
    def question(self, text: str) -> np.ndarray: ...


class FastEmbedder:
    """A small embedding model that runs on a normal laptop CPU."""

    def __init__(self, download: bool = False) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(MODEL_NAME, cache_dir=str(MODEL_FOLDER), local_files_only=not download)

    def passages(self, texts: Sequence[str]) -> np.ndarray:
        # On a CPU, one at a time was about 25% faster than batches of 32, with the same result.
        return _unit(np.array(list(self._model.passage_embed(list(texts), batch_size=1))))

    def question(self, text: str) -> np.ndarray:
        return _unit(np.array(list(self._model.query_embed(text))))[0]


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def _stem(word: str) -> str:
    """Very light stemming: 'studies' -> 'study', 'teachers' -> 'teacher'."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers. 'multi-task' also gives 'multitask', because PDFs lose hyphens."""
    tokens = []
    for word in re.findall(r"[^\W_]+(?:[-.'\u2013][^\W_]+)*", text.lower()):
        parts = [word] if re.fullmatch(r"\d+(\.\d+)+", word) else re.split(r"[-.'\u2013]", word)
        tokens += [_stem(part) for part in parts]
        if len(parts) > 1:
            tokens.append(_stem("".join(parts)))
    return tokens


_STOP_STEMS = frozenset(_stem(word) for word in _STOPWORDS.split())


def question_terms(question: str) -> list[str]:
    words = re.sub(r"[-\u2013]", " ", question)
    return list(dict.fromkeys(t for t in tokenize(words) if t not in _STOP_STEMS))


class Index:
    """Everything needed to search a set of passages. Kept in memory only."""

    def __init__(
        self, passages: Sequence[Passage], embedder: Embedder | None = None, vectors: np.ndarray | None = None
    ) -> None:
        """Pass vectors when they were made earlier. Otherwise the embedder makes them now, which is slow."""
        self.passages = list(passages)
        self._counts = [Counter(tokenize(p.text)) for p in self.passages]
        lengths = np.array([sum(c.values()) for c in self._counts], dtype=float)
        self._length_ratio = lengths / max(lengths.mean(), 1.0) if len(lengths) else lengths
        self._document_frequency = Counter(term for counts in self._counts for term in counts)
        self._embedder = embedder
        if vectors is None and embedder and self.passages:
            vectors = embedder.passages([p.text for p in self.passages])
        self._vectors = vectors

    def _idf(self, term: str) -> float:
        n, df = len(self.passages), self._document_frequency[term]
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def _bm25(self, terms: Sequence[str]) -> np.ndarray:
        k1, b = 1.5, 0.75
        scores = np.zeros(len(self.passages))
        for term in terms:
            tf = np.array([counts[term] for counts in self._counts], dtype=float)
            scores += self._idf(term) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * self._length_ratio))
        return scores

    def coverage(self, question: str, hits: Sequence[Hit]) -> float:
        """How much of the question's vocabulary appears in the hits. Rare words count for more."""
        weights = {term: self._idf(term) for term in question_terms(question)}
        found = set().union(*(tokenize(hit.passage.text) for hit in hits)) if hits else set()
        total = sum(weights.values())
        return sum(w for term, w in weights.items() if term in found) / total if total else 0.0

    def search(self, question: str, limit: int = 6) -> list[Hit]:
        """Return the best passages, or an empty list when nothing in the papers looks related."""
        if not self.passages:
            return []
        keyword = self._bm25(question_terms(question))
        keyword_order = [int(i) for i in np.argsort(-keyword, kind="stable") if keyword[i] > 0][:50]
        rankings = [keyword_order]
        similarity = 0.0
        if self._embedder is not None and self._vectors is not None:
            closeness = self._vectors @ self._embedder.question(question)
            similarity = float(closeness.max())
            rankings.append([int(i) for i in np.argsort(-closeness, kind="stable")[:50]])
        merged: dict[int, float] = {}
        for ranking in rankings:  # reciprocal rank fusion: being near the top of either list helps
            for rank, index in enumerate(ranking):
                merged[index] = merged.get(index, 0.0) + 1 / (60 + rank)
        best = sorted(merged, key=lambda index: -merged[index])[:limit]
        hits = [Hit(self.passages[i], merged[i]) for i in best]
        # Judge the words by the keyword results, so that turning on meaning search does not change this check.
        by_words = [Hit(self.passages[i], keyword[i]) for i in keyword_order[:limit]]
        if self.coverage(question, by_words) < MIN_COVERAGE and similarity < MIN_SIMILARITY:
            return []
        return hits
