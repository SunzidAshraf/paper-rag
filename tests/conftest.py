from __future__ import annotations

import sys
from collections.abc import Callable
from io import BytesIO
from pathlib import Path

import pytest
from reportlab.pdfgen.canvas import Canvas

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

MakePdf = Callable[..., bytes]


@pytest.fixture
def make_pdf() -> MakePdf:
    """Build a small PDF. Each page is a list of lines."""

    def build(*pages: list[str], password: str | None = None) -> bytes:
        buffer = BytesIO()
        canvas = Canvas(buffer, encrypt=password)
        for lines in pages:
            for number, line in enumerate(lines):
                canvas.drawString(60, 780 - number * 16, line)
            canvas.showPage()
        canvas.save()
        return buffer.getvalue()

    return build


@pytest.fixture
def paper(make_pdf: MakePdf) -> bytes:
    def page(number: int, *body: str) -> list[str]:
        return [f"Journal of Tests, vol. 4, page {number}", *body, str(number)]

    return make_pdf(
        page(1, "We study rickshaw traffic in Dhaka with small cameras.", "The study covers twelve busy junctions."),
        page(2, "The tracker reached an accuracy of 91.4 percent.", "Night scenes were harder than day scenes."),
        page(3, "Each camera costs forty dollars and runs on a battery.", "The battery lasts for nine hours."),
        page(4, "References", "[1] A. Author. Rickshaw accuracy battery camera traffic. 2020."),
    )
