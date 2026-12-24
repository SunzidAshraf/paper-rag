"""Step 1: turn a PDF into clean lines of text, page by page."""

from __future__ import annotations

import re
import threading
import unicodedata
from collections import Counter
from dataclasses import dataclass

import pypdfium2 as pdfium
from PIL import Image, ImageChops, ImageDraw

MAX_PAGES = 300
MAX_PICTURE_SIDE = 2400  # pixels, so a PDF with a poster-sized page cannot use up the memory
_PDFIUM = threading.Lock()  # PDFium crashes when two visitors use it at the same moment
SOFT_HYPHEN = "\ufffe"  # PDFium puts this where a word was split at the end of a line
_PLAIN = str.maketrans(
    {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl"}
    # Equations use special italic and bold letters. Turn them into normal ones so they can be searched.
    | {chr(c): unicodedata.normalize("NFKC", chr(c)) for c in range(0x1D400, 0x1D800)}
)
# PDFium cuts the codes of those letters to 16 bits on Windows, which turns an italic p into a Korean syllable.
_CUT_MATH = str.maketrans({chr(c - 0x10000): unicodedata.normalize("NFKC", chr(c)) for c in range(0x1D400, 0x1D800)})
_KOREAN = re.compile(r"[\uac00-\ud3ff]")  # syllables that cannot come from that fault
_LINE_BREAK = re.compile(r"\r\n|\r|\n|(?<=\ufffe)")  # a split word also marks the end of a line
_REFERENCES = re.compile(r"^(\d+|[ivx]+)?\.?(references|bibliography|literaturecited)$")
_APPENDIX = re.compile(r"^([A-Z]\.?\s+)?(appendix|appendices|supplementary)\b", re.IGNORECASE)


class PdfError(ValueError):
    """The PDF cannot be used. The message is written for the person who uploaded it."""


@dataclass(frozen=True)
class Line:
    raw: str  # exactly as stored in the PDF, used to find the line again for highlighting
    text: str  # cleaned, used for search


@dataclass(frozen=True)
class Page:
    number: int  # position in the file, starting at 1 (not the number printed on the page)
    lines: tuple[Line, ...]


def _open(data: bytes) -> pdfium.PdfDocument:
    try:
        return pdfium.PdfDocument(data)
    except pdfium.PdfiumError as error:
        if "password" in str(error).lower():
            raise PdfError("This PDF is locked with a password.") from error
        raise PdfError("This file could not be opened as a PDF.") from error


def _clean(raw: str) -> str:
    text = raw.translate(_PLAIN).replace("\u00ad", "")
    text = re.sub(r"[\x00-\x1f\x7f]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _pattern(text: str) -> str:
    """Make 'Page 3 of 9' and 'Page 4 of 9' look the same, so repeated headers can be counted."""
    return re.sub(r"\d+", "#", text.lower())


def _drop_headers_and_footers(pages: list[list[Line]]) -> list[list[Line]]:
    """Remove lines that repeat at the top or bottom of many pages, and lone page numbers there."""
    edge = 3
    counts: Counter[str] = Counter()
    for lines in pages:
        counts.update({_pattern(line.text) for line in lines[:edge] + lines[-edge:]})
    needed = max(3, round(len(pages) * 0.3))
    cleaned = []
    for lines in pages:
        kept = []
        for index, line in enumerate(lines):
            at_edge = index < edge or index >= len(lines) - edge
            repeated = counts[_pattern(line.text)] >= needed
            if at_edge and (repeated or re.fullmatch(r"\d{1,4}", line.text)):
                continue
            kept.append(line)
        cleaned.append(kept)
    return cleaned


def _drop_references(pages: list[list[Line]]) -> list[list[Line]]:
    """Remove the reference list. It is full of keywords but holds no answers."""
    result: list[list[Line]] = []
    inside = False
    for index, lines in enumerate(pages):
        kept = []
        for line in lines:
            heading = line.text.replace(" ", "").lower().rstrip(":")
            if index >= len(pages) * 0.3 and _REFERENCES.match(heading):
                inside = True
            elif inside and _APPENDIX.match(line.text):
                inside = False
            if not inside:
                kept.append(line)
        result.append(kept)
    return result


def read_pdf(data: bytes) -> list[Page]:
    """Read every page. Raises PdfError when there is no usable text."""
    with _PDFIUM:
        pages = _read_lines(data)
    if sum(len(line.text) for lines in pages for line in lines) < 100:
        raise PdfError("No text was found. This PDF is probably a scan, which this app cannot read yet.")
    pages = _drop_references(_drop_headers_and_footers(pages))
    return [Page(number, tuple(lines)) for number, lines in enumerate(pages, start=1)]


def _read_lines(data: bytes) -> list[list[Line]]:
    document = _open(data)
    try:
        if len(document) > MAX_PAGES:
            raise PdfError(f"This PDF has {len(document)} pages. The limit is {MAX_PAGES}.")
        texts = [page.get_textpage().get_text_range() for page in document]
    except pdfium.PdfiumError as error:
        raise PdfError("This PDF is damaged and could not be read.") from error
    finally:
        document.close()
    korean = any(_KOREAN.search(text) for text in texts)
    pages = []
    for text in texts:
        lines = [Line(raw, _clean(raw if korean else raw.translate(_CUT_MATH))) for raw in _LINE_BREAK.split(text)]
        pages.append([line for line in lines if line.text])
    return pages


def render_page(data: bytes, number: int, highlight: tuple[str, ...] = (), scale: float = 1.6) -> Image.Image:
    """Draw one page as a picture, with the given raw lines marked in yellow."""
    with _PDFIUM:
        return _draw(data, number, highlight, scale)


def _draw(data: bytes, number: int, highlight: tuple[str, ...], scale: float) -> Image.Image:
    document = _open(data)
    try:
        page = document[number - 1]
        scale = min(scale, MAX_PICTURE_SIDE / max(page.get_size()))
        bitmap = page.render(scale=scale)
        picture = bitmap.to_pil().convert("RGB")
        overlay = Image.new("RGB", picture.size, "white")
        draw = ImageDraw.Draw(overlay)
        textpage = page.get_textpage()
        position = bitmap.get_posconv(page)  # also handles pages that are stored sideways
        for raw in highlight:
            words = raw.replace(SOFT_HYPHEN, "").strip()
            if len(words) < 4:
                continue
            found = textpage.search(words, match_case=True).get_next()
            if found is None:
                continue
            for rect in range(textpage.count_rects(*found)):
                left, bottom, right, top = textpage.get_rect(rect)
                (x0, y0), (x1, y1) = position.to_bitmap(left, top), position.to_bitmap(right, bottom)
                box = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
                draw.rectangle(box, fill=(255, 236, 130))
        return ImageChops.multiply(picture, overlay)
    finally:
        document.close()
