"""The web page. Run with: streamlit run app/app.py"""

from __future__ import annotations

import html
import os
import re
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paper_rag.answer import Answer, answer_question, plain_markdown
from paper_rag.chunking import Passage, make_passages
from paper_rag.limit import DailyLimit
from paper_rag.llm import ChatModel, LlmError
from paper_rag.pdf import PdfError, read_pdf, render_page
from paper_rag.search import FastEmbedder, Hit, Index

MAX_PAPERS = 10
MAX_QUESTIONS = 30  # per visit
DAILY_ANSWERS = 80  # written answers a day for all visitors together; Groq's free limit was 100 requests a day


def settings() -> dict[str, str]:
    """Environment variables first, then .streamlit/secrets.toml."""
    names = ("LLM_API_KEY", "LLM_URL", "LLM_MODEL", "DOWNLOAD_SEARCH_MODEL", "DAILY_ANSWERS")
    values = {name: os.environ[name] for name in names if name in os.environ}
    try:
        values = {name: str(st.secrets[name]) for name in names if name in st.secrets} | values
    except FileNotFoundError:  # Streamlit also raises this when the file exists but has a mistake in it
        if any(Path(file).exists() for file in st.config.get_option("secrets.files")):
            st.warning('The file secrets.toml has a mistake in it. The key must be in quotes: LLM_API_KEY = "your key"')
    return values


@st.cache_resource(show_spinner=False)
def daily_limit(answers: str) -> DailyLimit:
    """One counter for all visitors, because cache_resource is shared between them."""
    return DailyLimit(int(answers) if answers.strip().isdecimal() else DAILY_ANSWERS)


@st.cache_resource(show_spinner="Loading meaning search…")
def load_embedder() -> FastEmbedder:
    """Raises when the model cannot be downloaded. Errors are not cached, so it can be tried again."""
    try:
        return FastEmbedder()
    except Exception:  # not on this computer yet
        return FastEmbedder(download=True)


@st.cache_data(show_spinner=False, max_entries=20)
def passages_from(name: str, data: bytes) -> list[Passage]:
    return make_passages(name, read_pdf(data))


@st.cache_data(show_spinner=False, max_entries=20)
def vectors_from(name: str, data: bytes, _embedder: FastEmbedder) -> np.ndarray:
    """Kept for each paper, so adding a paper does not repeat the slow work for the others."""
    return _embedder.passages([passage.text for passage in passages_from(name, data)])


@st.cache_data(show_spinner=False, max_entries=40)
def page_picture(data: bytes, page: int, lines: tuple[str, ...]) -> bytes:
    buffer = BytesIO()
    render_page(data, page, lines).save(buffer, "PNG")
    return buffer.getvalue()


def source_label(number: int, passage: Passage) -> str:
    """The page comes first, because long file names wrap on a phone."""
    name = re.sub(r"\.pdf$", "", passage.paper, flags=re.IGNORECASE)
    return f"[{number}] Page {passage.page} · " + re.sub(r"([\\`*_\[\]<>$:~#])", r"\\\1", name)


def show_sources(hits: list[Hit], numbers: list[int], papers: dict[str, bytes], key: str) -> None:
    for number in numbers:
        passage = hits[number - 1].passage
        with st.expander(source_label(number, passage), expanded=number == numbers[0]):
            st.markdown(f"<div class='passage'>{html.escape(passage.text)}</div>", unsafe_allow_html=True)
            if passage.paper in papers and st.toggle("Show on the page", key=f"{key}-{number}"):
                st.image(page_picture(papers[passage.paper], passage.page, passage.raw_lines))


def show_entry(entry: dict, papers: dict[str, bytes], key: str) -> None:
    # A paper may have been replaced by another file with the same name since this question was asked.
    papers = {name: data for name, data in papers.items() if entry["versions"].get(name) == hash(data)}
    with st.chat_message("user"):
        st.text(entry["question"])
    with st.chat_message("assistant"):
        hits: list[Hit] = entry["hits"]
        answer: Answer | None = entry["answer"]
        if entry["error"]:
            st.error(entry["error"])
        if entry["limited"]:
            st.info("Today's limit for written answers is used up. Search still works.")
        if not hits or (answer and not answer.found):
            st.write("**Not found in your papers.** Try the words the paper itself would use.")
            if hits:
                st.caption("These were the closest passages:")
                show_sources(hits, list(range(1, min(len(hits), 2) + 1)), papers, key)
        elif answer:
            st.markdown(plain_markdown(answer.text))
            for warning in answer.warnings:
                st.warning(warning)
            st.caption("Written by AI, and it can be wrong. Check it against the page below.")
            show_sources(hits, list(answer.cited) or list(range(1, len(hits) + 1)), papers, key)
        else:
            st.write("Best matching passages:")
            show_sources(hits, list(range(1, len(hits) + 1)), papers, key)


def main() -> None:
    st.set_page_config("Paper Assistant", ":material/menu_book:", layout="centered")
    st.html("<style>.passage{white-space:pre-wrap;line-height:1.55}</style>")
    if "history" not in st.session_state:
        st.session_state.history = []
        st.session_state.asked = 0  # kept apart from the history, so clearing it does not reset the limit

    st.title("Paper Assistant")
    st.write("Upload research papers, ask a question, and see the exact page each answer comes from.")
    values = settings()
    model = ChatModel.from_settings(values)

    uploads = st.file_uploader(
        f"Research papers (PDF, up to {MAX_PAPERS})", type="pdf", accept_multiple_files=True, max_upload_size=25
    )
    if model:
        st.caption(
            "Your question and the matching passages are sent to an AI provider. The full PDF is not. "
            "Do not upload confidential papers."
        )
    with st.sidebar:
        st.subheader("Options")
        embedder = None
        if st.toggle(
            "Meaning search",
            value=values.get("DOWNLOAD_SEARCH_MODEL") == "1",
            help="Also finds passages that use different words. Slower to prepare, and downloads a 67 MB model "
            "from Hugging Face the first time.",
        ):
            if not st.session_state.get("download_failed", False):
                try:
                    embedder = load_embedder()
                except Exception:
                    st.session_state.download_failed = True
            if embedder is None:
                st.warning("The search model could not be downloaded. Check your internet connection.")
                if st.button("Try again"):
                    st.session_state.download_failed = False
                    st.rerun()
        st.write("Written answers: " + ("on" if model else "off (no API key)"))
        if st.session_state.history and st.button("Clear questions"):
            st.session_state.history = []
            st.rerun()

    if len(uploads) > MAX_PAPERS:
        st.warning(f"Only the first {MAX_PAPERS} papers are used.")
    papers: dict[str, bytes] = {}
    passages: list[Passage] = []
    for upload in uploads[:MAX_PAPERS]:
        name = upload.name
        if name in papers:
            st.warning(f"{name} was uploaded twice. Only the first copy is used.")
            continue
        data = upload.getvalue()
        try:
            with st.spinner(f"Reading {name}…"):
                passages += passages_from(name, data)
        except PdfError as error:
            st.error(f"{name}: {error}")
            continue
        papers[name] = data

    signature = (tuple((name, hash(data)) for name, data in papers.items()), embedder is not None)
    if st.session_state.get("signature") != signature:
        vectors = []
        for name, data in papers.items():
            if embedder and passages_from(name, data):
                with st.spinner(f"Preparing meaning search for {name}…"):
                    vectors.append(vectors_from(name, data, embedder))
        st.session_state.index = Index(passages, embedder, np.concatenate(vectors) if vectors else None)
        st.session_state.signature = signature
    index: Index = st.session_state.index

    if papers:
        st.caption(f"{len(papers)} paper{'s' if len(papers) != 1 else ''} ready, {len(passages)} passages.")
    else:
        st.info("Add one or more PDFs to start.")

    for number, earlier in enumerate(st.session_state.history):
        show_entry(earlier, papers, f"q{number}")

    full = st.session_state.asked >= MAX_QUESTIONS
    question = st.chat_input(
        "Question limit reached for this visit" if full else "Ask about your papers",
        disabled=not papers or full,
        max_chars=500,
    )
    if question and question.strip() and not full:
        st.session_state.asked += 1
        with st.chat_message("user"):
            st.text(question.strip())
        versions = {name: hash(data) for name, data in papers.items()}
        entry: dict = {
            "question": question.strip(),
            "answer": None,
            "error": "",
            "limited": False,
            "versions": versions,
        }
        with st.spinner("Searching your papers…"):
            entry["hits"] = index.search(question)
            if model and entry["hits"] and not daily_limit(values.get("DAILY_ANSWERS", "")).take():
                entry["limited"] = True
            elif model and entry["hits"]:
                try:
                    entry["answer"] = answer_question(question, entry["hits"], model)
                except LlmError as error:
                    entry["error"] = str(error)
        st.session_state.history.append(entry)
        st.rerun()  # draws the answer, and updates the sidebar and the question limit


main()
