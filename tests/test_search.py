import numpy as np

from paper_rag.chunking import Passage, make_passages
from paper_rag.pdf import read_pdf
from paper_rag.search import Index, question_terms, tokenize


def passage(text, page=1):
    return Passage("a.pdf", page, text, (text,))


def test_finds_the_right_page(paper):
    index = Index(make_passages("a.pdf", read_pdf(paper)))
    assert index.search("What accuracy did the tracker reach?")[0].passage.page == 2
    assert index.search("How long does the battery last?")[0].passage.page == 3


def test_unrelated_question_finds_nothing(paper):
    index = Index(make_passages("a.pdf", read_pdf(paper)))
    assert index.search("How do I bake sourdough bread?") == []
    assert index.search("what is the of") == []
    assert index.search("???") == []


def test_empty_index():
    assert Index([]).search("anything") == []


def test_tokenize_keeps_numbers_and_joins_hyphens():
    assert tokenize("Multi-task F1 of 0.8231") == ["multi", "task", "multitask", "f1", "of", "0.8231"]
    assert question_terms("What does the study say about teachers?") == ["teacher"]


class FakeEmbedder:
    """Puts anything about cars on one axis and everything else on the other."""

    def _vector(self, text):
        return [1.0, 0.0] if any(w in text.lower() for w in ("car", "vehicle", "automobile")) else [0.0, 1.0]

    def passages(self, texts):
        return np.array([self._vector(t) for t in texts])

    def question(self, text):
        return np.array(self._vector(text))


def test_meaning_search_finds_different_words():
    passages = [passage("Bread needs flour, water and salt."), passage("The automobile stopped at the red light.")]
    assert Index(passages).search("vehicle") == []
    assert Index(passages, FakeEmbedder()).search("vehicle")[0].passage.text.startswith("The automobile")
