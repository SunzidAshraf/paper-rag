"""Run the real page without a browser."""

from pathlib import Path

import numpy as np
import pytest
import streamlit
from streamlit import config
from streamlit.runtime.secrets import secrets_singleton
from streamlit.testing.v1 import AppTest

from paper_rag import search
from paper_rag.llm import ChatModel

APP = str(Path(__file__).resolve().parents[1] / "app" / "app.py")


@pytest.fixture
def app(monkeypatch):
    for name in ("LLM_API_KEY", "LLM_URL", "LLM_MODEL", "DOWNLOAD_SEARCH_MODEL", "DAILY_ANSWERS"):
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
    assert app.expander[0].label == "[1] Page 2 · traffic"
    app.chat_input[0].set_value("How do I bake sourdough bread?").run()
    assert "Not found in your papers" in app.chat_message[-1].markdown[0].value


def test_bad_file_is_explained(app):
    app.file_uploader[0].upload("bad.pdf", b"nope", "application/pdf").run()
    assert not app.exception
    assert "could not be opened" in app.error[0].value


def press(app, label):
    next(button for button in app.button if button.label == label).click().run()


def test_clearing_questions_does_not_reset_the_limit(app, paper):
    app.file_uploader[0].upload("traffic.pdf", paper, "application/pdf").run()
    app.session_state.asked = 29
    app.chat_input[0].set_value("What accuracy did the tracker reach?").run()
    assert app.chat_input[0].disabled
    press(app, "Clear questions")
    assert not app.chat_message
    assert app.chat_input[0].disabled


def test_failed_download_can_be_tried_again(app, monkeypatch):
    attempts = []

    def failing(_self, download=False):
        attempts.append(download)
        raise RuntimeError("no internet")

    monkeypatch.setattr(search.FastEmbedder, "__init__", failing)
    assert not app.warning
    app.toggle[0].set_value(True).run()
    assert "could not be downloaded" in app.warning[0].value
    app.run()
    assert attempts.count(True) == 1  # not on every click
    press(app, "Try again")
    assert attempts.count(True) == 2
    assert not app.exception


def test_written_answer_cannot_load_images(app, paper, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setattr(ChatModel, "complete", lambda *_: "It was 91.4 percent [1]. ![x](https://evil.test/?q=1)")
    app.file_uploader[0].upload("traffic.pdf", paper, "application/pdf").run()
    app.chat_input[0].set_value("What accuracy did the tracker reach?").run()
    assert not app.exception
    assert r"!\[x\]" in app.chat_message[-1].markdown[0].value
    assert "can be wrong" in app.chat_message[-1].caption[0].value


def test_adding_a_paper_does_not_repeat_the_slow_work(app, paper, make_pdf, monkeypatch):
    done = []

    class FakeEmbedder:
        def __init__(self, download=False):
            pass

        def passages(self, texts):
            done.append(len(texts))
            return np.ones((len(texts), 2)) / np.sqrt(2)

        def question(self, text):
            return np.array([1.0, 0.0])

    monkeypatch.setattr(search, "FastEmbedder", FakeEmbedder)
    app.file_uploader[0].upload("traffic.pdf", paper, "application/pdf").run()
    assert done == []  # off until asked for
    app.toggle[0].set_value(True).run()
    assert len(done) == 1
    other = make_pdf(["Solar panels in Sylhet produced more power in the dry season than in the rainy season."] * 2)
    # The test tool forgets earlier files on every run, so both are given again.
    app.file_uploader[0].upload("traffic.pdf", paper).upload("solar.pdf", other).run()
    assert not app.exception
    assert "2 papers ready" in app.caption[-1].value
    assert len(done) == 2
    app.chat_input[0].set_value("How much power did solar panels produce?").run()
    assert not app.exception
    assert "solar" in app.expander[0].label


def test_not_found_by_the_model_shows_the_closest_passages(app, paper, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setattr(ChatModel, "complete", lambda *_: "NOT_FOUND")
    app.file_uploader[0].upload("traffic.pdf", paper, "application/pdf").run()
    app.chat_input[0].set_value("What accuracy did the tracker reach?").run()
    message = app.chat_message[-1]
    assert "Not found" in message.markdown[0].value
    assert len(message.expander) in (1, 2)
    assert not any("None" in text.value for text in message.markdown)


def test_replaced_paper_does_not_show_the_wrong_page(app, paper, make_pdf):
    app.file_uploader[0].upload("traffic.pdf", paper, "application/pdf").run()
    app.chat_input[0].set_value("What accuracy did the tracker reach?").run()
    app.file_uploader[0].upload("traffic.pdf", paper).run()
    assert [toggle.label for toggle in app.toggle].count("Show on the page") > 0
    other = make_pdf(["Solar panels in Sylhet produced more power in the dry season than in the rainy season."] * 2)
    app.file_uploader[0].upload("traffic.pdf", other).run()
    assert not app.exception
    assert [toggle.label for toggle in app.toggle].count("Show on the page") == 0


@pytest.mark.parametrize(("content", "warned", "status"), [("abc", True, "off"), ('"abc"', False, "on")])
def test_mistake_in_the_key_file_is_explained(monkeypatch, tmp_path, content, warned, status):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    file = tmp_path / "secrets.toml"
    file.write_text(f"LLM_API_KEY = {content}")
    before = config.get_option("secrets.files")
    config.set_option("secrets.files", [str(file)])
    secrets_singleton._reset()
    try:
        page = AppTest.from_file(APP, default_timeout=30).run()
    finally:
        config.set_option("secrets.files", before)
        secrets_singleton._reset()
    assert not page.exception
    assert any("quotes" in warning.value for warning in page.warning) == warned
    assert any(f"Written answers: {status}" in text.value for text in page.markdown)


def test_daily_limit_is_shared_and_search_still_works(app, paper, monkeypatch):
    asked = []
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setenv("DAILY_ANSWERS", "2")
    monkeypatch.setattr(ChatModel, "complete", lambda *_: asked.append(1) or "It was 91.4 percent [1].")
    streamlit.cache_resource.clear()
    for visitor in range(3):  # each one is a new visit, like reloading the page
        page = AppTest.from_file(APP, default_timeout=30).run()
        page.file_uploader[0].upload("traffic.pdf", paper, "application/pdf").run()
        page.chat_input[0].set_value("What accuracy did the tracker reach?").run()
        assert not page.exception
        assert page.expander[0].label == "[1] Page 2 · traffic"
        assert any("used up" in info.value for info in page.info) == (visitor == 2)
    assert len(asked) == 2
    streamlit.cache_resource.clear()
