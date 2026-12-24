from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import numpy as np
import pytest
from reportlab.pdfgen.canvas import Canvas

from paper_rag import pdf
from paper_rag.chunking import make_passages, split_sentences
from paper_rag.pdf import SOFT_HYPHEN, Line, Page, PdfError, read_pdf, render_page


def test_headers_page_numbers_and_references_are_removed(paper):
    pages = read_pdf(paper)
    text = " ".join(line.text for page in pages for line in page.lines)
    assert [page.number for page in pages] == [1, 2, 3, 4]
    assert "91.4" in text
    assert "Journal of Tests" not in text
    assert "A. Author" not in text
    assert pages[3].lines == ()


@pytest.mark.parametrize("data", [b"", b"hello, not a pdf"])
def test_broken_file_gives_clear_error(data):
    with pytest.raises(PdfError, match="could not be opened"):
        read_pdf(data)


def test_locked_and_scanned_files_give_clear_errors(make_pdf):
    with pytest.raises(PdfError, match="password"):
        read_pdf(make_pdf(["secret"], password="pw"))
    with pytest.raises(PdfError, match="scan"):
        read_pdf(make_pdf([]))


def test_appendix_after_references_is_kept(make_pdf):
    filler = ["This sentence is only here to fill the page with some text."] * 2
    pages = read_pdf(make_pdf(filler, ["References", "[1] Old work."], ["Appendix A", "Extra results are here."]))
    text = " ".join(line.text for page in pages for line in page.lines)
    assert "Old work" not in text
    assert "Extra results" in text


def test_sentences_do_not_split_after_abbreviations():
    text = "Smith et al. Found it in Fig. 3 of the paper. It was new."
    assert [text[a:b].strip() for a, b in split_sentences(text)] == [
        "Smith et al. Found it in Fig. 3 of the paper.",
        "It was new.",
    ]


def test_split_words_are_joined_and_keep_their_lines():
    lines = (
        Line("We detect head" + SOFT_HYPHEN, "We detect head" + SOFT_HYPHEN),
        Line("line and body pairs in news.", "line and body pairs in news."),
    )
    (passage,) = make_passages("a.pdf", [Page(5, lines)])
    assert passage.text == "We detect headline and body pairs in news."
    assert passage.page == 5
    assert passage.raw_lines == tuple(line.raw for line in lines)


def test_long_text_is_cut_and_nothing_is_lost():
    words = [f"w{n}" for n in range(1000)]  # one huge 'sentence', like a table
    passages = make_passages("a.pdf", [Page(1, (Line(" ".join(words), " ".join(words)),))])
    assert max(len(p.text.split()) for p in passages) <= 170
    assert {w for p in passages for w in p.text.split()} == set(words)


def test_highlight_marks_only_the_chosen_line(paper):
    plain = render_page(paper, 2, (), 1.0)
    marked = render_page(paper, 2, ("The tracker reached an accuracy of 91.4 percent.",), 1.0)
    assert plain.size == marked.size
    yellow = [
        (i % marked.width, i // marked.width) for i, p in enumerate(marked.get_flattened_data()) if p == (255, 236, 130)
    ]
    assert yellow
    baseline = marked.height - (780 - 16)
    assert all(baseline - 14 <= y <= baseline + 6 for _, y in yellow)


def test_many_visitors_at_once(paper):
    """PDFium is not thread-safe. Without the lock this crashes."""
    expected = read_pdf(paper)

    def visit(_):
        render_page(paper, 2, ("The tracker reached an accuracy of 91.4 percent.",))
        return read_pdf(paper) == expected

    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(visit, range(80)))


def test_huge_page_does_not_make_a_huge_picture():
    buffer = BytesIO()
    canvas = Canvas(buffer, pagesize=(14000, 14000))
    canvas.drawString(60, 60, "Poster")
    canvas.save()
    assert max(render_page(buffer.getvalue(), 1).size) <= 2401


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        ("the token \ud45d and the total \ud441", "the token p and the total N"),  # cut-off math letters
        ("\ud55c\uad6d\uc5b4 \ub17c\ubb38", "\ud55c\uad6d\uc5b4 \ub17c\ubb38"),  # a real Korean paper
    ],
)
def test_cut_math_letters_are_repaired_but_korean_is_kept(monkeypatch, stored, expected):
    class FakePage:
        def get_textpage(self):
            return self

        def get_text_range(self):
            return stored

    class FakeDocument(list):
        def close(self):
            pass

    monkeypatch.setattr(pdf, "_open", lambda _: FakeDocument([FakePage()]))
    ((line,),) = pdf._read_lines(b"")
    assert (line.raw, line.text) == (stored, expected)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_highlight_is_on_the_text_when_the_page_is_stored_sideways(rotation):
    buffer = BytesIO()
    canvas = Canvas(buffer, pagesize=(400, 600))
    canvas.setPageRotation(rotation)
    canvas.drawString(60, 300, "The tracker reached an accuracy")
    canvas.save()
    picture = render_page(buffer.getvalue(), 1, ("The tracker reached an accuracy",), 1.0)
    pixels = [(i % picture.width, i // picture.width, p) for i, p in enumerate(picture.get_flattened_data())]

    def box(points):
        xs, ys = zip(*points, strict=True)
        return np.array([min(xs), min(ys), max(xs), max(ys)])

    marked = box([(x, y) for x, y, p in pixels if p == (255, 236, 130)])
    text = box([(x, y) for x, y, p in pixels if sum(p) < 200])
    assert abs(marked - text).max() <= 5
