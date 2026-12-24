"""Run the real page without a browser."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from paper_rag import search

APP = str(Path(__file__).resolve().parents[1] / "app" / "app.py")


@pytest.fixture
def app(monkeypatch):
    for name in ("LLM_API_KEY", "LLM_URL", "LLM_MODEL", "DOWNLOAD_SEARCH_MODEL"):
        monkeypatch.setenv(name, "")

    def no_model(*_args):
        raise RuntimeError("not downloaded")

    monkeypatch.setattr(search.FastEmbedder, "__init__", no_model)
    return AppTest.from_file(APP, default_timeout=30).run()


def test_empty_page(app):
    assert not app.exception
    assert app.chat_input[0].disabled


def test_ask_and_get_the_page(app, paper):
    app.file_uploader[0].upload("traffic.pdf", paper, "application/pdf").run()
    assert not app.exception
    app.chat_input[0].set_value("What accuracy did the tracker reach?").run()
    assert not app.exception
    assert app.expander[0].label == "[1] traffic.pdf, page 2"
    app.chat_input[0].set_value("How do I bake sourdough bread?").run()
    assert "Not found in your papers" in app.chat_message[-1].markdown[0].value


def test_bad_file_is_explained(app):
    app.file_uploader[0].upload("bad.pdf", b"nope", "application/pdf").run()
    assert not app.exception
    assert "could not be opened" in app.error[0].value
