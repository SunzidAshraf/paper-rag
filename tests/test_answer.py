import pytest
import requests

from paper_rag.answer import answer_question, build_prompt, check_answer
from paper_rag.chunking import Passage
from paper_rag.llm import DEFAULT_MODEL, ChatModel, LlmError
from paper_rag.search import Hit

HITS = [
    Hit(Passage("a.pdf", 2, "The tracker reached an accuracy of 91.4 percent on 1,200 clips.", ()), 1.0),
    Hit(Passage("b.pdf", 7, "Night scenes were harder.", ()), 0.5),
]


class FakeModel:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def complete(self, system, user):
        self.prompts.append(user)
        return self.reply


def test_good_answer_keeps_its_citation():
    answer = answer_question("Accuracy?", HITS, FakeModel("It reached 91.4 percent on 1200 clips [1]."))
    assert (answer.found, answer.cited, answer.warnings) == (True, (1,), ())


def test_model_is_not_asked_when_nothing_was_found():
    model = FakeModel("I will guess!")
    assert not answer_question("Bread?", [], model).found
    assert model.prompts == []


def test_not_found_reply():
    assert not check_answer("NOT_FOUND", HITS).found


def test_made_up_citations_are_removed():
    answer = check_answer("Night was harder [2][9]. Also [1, 8].", HITS)
    assert answer.text == "Night was harder [2]. Also [1]."
    assert answer.cited == (1, 2)


def test_other_bracket_style_is_understood():
    assert check_answer("Night was harder【2】.", HITS).text == "Night was harder[2]."


def test_warns_about_missing_citation_and_wrong_number():
    assert "no valid citation" in check_answer("It is good.", HITS).warnings[0]
    assert "95.2" in check_answer("Accuracy was 95.2 percent [1].", HITS).warnings[0]


def test_prompt_shows_paper_and_page():
    assert "[2] (b.pdf, page 7)" in build_prompt("Why?", HITS)


def test_settings():
    assert ChatModel.from_settings({}) is None
    assert ChatModel.from_settings({"LLM_API_KEY": "  "}) is None
    model = ChatModel.from_settings({"LLM_API_KEY": "abc", "LLM_URL": "https://example.test/v1/"})
    assert model is not None
    assert (model.url, model.model) == ("https://example.test/v1", DEFAULT_MODEL)
    assert "abc" not in repr(model)


class Reply:
    def __init__(self, status, body=None):
        self.status_code, self.ok, self._body = status, status < 400, body

    def json(self):
        if self._body is None:
            raise ValueError
        return self._body


@pytest.mark.parametrize(
    ("reply", "message"),
    [(Reply(401), "key"), (Reply(429), "limit"), (Reply(404), "LLM_MODEL"), (Reply(500), "500"), (Reply(200), "read"),
     (Reply(200, {"choices": [{"message": {"content": ""}}]}), "empty")],
)  # fmt: skip
def test_provider_errors_are_explained(monkeypatch, reply, message):
    monkeypatch.setattr(requests, "post", lambda *a, **k: reply)
    with pytest.raises(LlmError, match=message):
        ChatModel("k").complete("s", "u")


def test_successful_call(monkeypatch):
    sent = {}

    def post(url, **options):
        sent.update(options, url=url)
        return Reply(200, {"choices": [{"message": {"content": " Hi [1]. "}}]})

    monkeypatch.setattr(requests, "post", post)
    assert ChatModel("k", "https://example.test/v1", "m").complete("s", "u") == "Hi [1]."
    assert sent["url"] == "https://example.test/v1/chat/completions"
    assert sent["headers"] == {"Authorization": "Bearer k"}
