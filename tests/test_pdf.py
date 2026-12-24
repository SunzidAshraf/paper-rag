import pytest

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
