"""Step 1: turn a PDF into clean lines of text, page by page."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import pypdfium2 as pdfium
from PIL import Image, ImageChops, ImageDraw

MAX_PAGES = 300
Box = tuple[float, float, float, float]
SOFT_HYPHEN = "\ufffe"  # PDFium puts this where a word was split at the end of a line
_PLAIN = str.maketrans(
    {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl"}
    # Equations use special italic and bold letters. Turn them into normal ones so they can be searched.
    | {chr(c): unicodedata.normalize("NFKC", chr(c)) for c in range(0x1D400, 0x1D800)}
)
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
    document = _open(data)
    try:
        if len(document) > MAX_PAGES:
            raise PdfError(f"This PDF has {len(document)} pages. The limit is {MAX_PAGES}.")
        pages: list[list[Line]] = []
        for page in document:
            raw_lines = _LINE_BREAK.split(page.get_textpage().get_text_range())
            lines = [Line(raw, _clean(raw)) for raw in raw_lines]
            pages.append([line for line in lines if line.text])
    finally:
        document.close()
    if sum(len(line.text) for lines in pages for line in lines) < 100:
        raise PdfError("No text was found. This PDF is probably a scan, which this app cannot read yet.")
    pages = _drop_references(_drop_headers_and_footers(pages))
    return [Page(number, tuple(lines)) for number, lines in enumerate(pages, start=1)]


def render_page(data: bytes, number: int, highlight: tuple[str, ...] = (), scale: float = 1.6) -> Image.Image:
    """Draw one page as a picture, with the given raw lines marked in yellow."""
    document = _open(data)
    try:
        page = document[number - 1]
        picture = page.render(scale=scale).to_pil().convert("RGB")
        overlay = Image.new("RGB", picture.size, "white")
        draw = ImageDraw.Draw(overlay)
        textpage = page.get_textpage()
        to_pixels = _converter(page, picture.size)
        for raw in highlight:
            words = raw.replace(SOFT_HYPHEN, "").strip()
            if len(words) < 4:
                continue
            found = textpage.search(words, match_case=True).get_next()
            if found is None:
                continue
            for rect in range(textpage.count_rects(*found)):
                draw.rectangle(to_pixels(textpage.get_rect(rect)), fill=(255, 236, 130))
        return ImageChops.multiply(picture, overlay)
    finally:
        document.close()


def _converter(page: pdfium.PdfPage, size: tuple[int, int]) -> Callable[[Box], Box]:
    """PDF coordinates start at the bottom left; pictures start at the top left."""
    left, bottom, right, top = page.get_cropbox()
    x_scale, y_scale = size[0] / (right - left), size[1] / (top - bottom)

    def convert(rect: Box) -> Box:
        x0, y0, x1, y1 = rect
        return ((x0 - left) * x_scale, (top - y1) * y_scale, (x1 - left) * x_scale, (top - y0) * y_scale)

    return convert
