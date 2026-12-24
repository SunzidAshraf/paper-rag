"""The web page. Run with: streamlit run app/app.py"""

from __future__ import annotations

import contextlib
import html
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paper_rag.answer import Answer, answer_question
from paper_rag.chunking import Passage, make_passages
from paper_rag.llm import ChatModel, LlmError
from paper_rag.pdf import PdfError, read_pdf, render_page
from paper_rag.search import FastEmbedder, Hit, Index

MAX_PAPERS = 10
MAX_QUESTIONS = 30  # per visit, so one visitor cannot use up the free limit


def settings() -> dict[str, str]:
    """Environment variables first, then .streamlit/secrets.toml."""
    names = ("LLM_API_KEY", "LLM_URL", "LLM_MODEL", "DOWNLOAD_SEARCH_MODEL")
    values = {name: os.environ[name] for name in names if name in os.environ}
    with contextlib.suppress(FileNotFoundError):  # no secrets file: the app still works as a search tool
        values = {name: str(st.secrets[name]) for name in names if name in st.secrets} | values
    return values


@st.cache_resource(show_spinner="Loading meaning search…")
def load_embedder(download: bool) -> FastEmbedder | None:
    try:
        return FastEmbedder(download)
    except Exception:  # the model is not on this computer, or the download failed
        return None


@st.cache_data(show_spinner=False, max_entries=20)
def passages_from(name: str, data: bytes) -> list[Passage]:
    return make_passages(name, read_pdf(data))


@st.cache_data(show_spinner=False, max_entries=40)
def page_picture(data: bytes, page: int, lines: tuple[str, ...]) -> bytes:
    from io import BytesIO

    buffer = BytesIO()
    render_page(data, page, lines).save(buffer, "PNG")
    return buffer.getvalue()


def show_sources(hits: list[Hit], numbers: list[int], papers: dict[str, bytes], key: str) -> None:
    for number in numbers:
        passage = hits[number - 1].passage
        with st.expander(f"[{number}] {passage.paper}, page {passage.page}", expanded=number == numbers[0]):
            st.markdown(f"<div class='passage'>{html.escape(passage.text)}</div>", unsafe_allow_html=True)
            if passage.paper in papers and st.toggle("Show on the page", key=f"{key}-{number}"):
                st.image(page_picture(papers[passage.paper], passage.page, passage.raw_lines))


def show_entry(entry: dict, papers: dict[str, bytes], key: str) -> None:
    with st.chat_message("user"):
        st.text(entry["question"])
    with st.chat_message("assistant"):
        hits: list[Hit] = entry["hits"]
        answer: Answer | None = entry["answer"]
        if entry["error"]:
            st.error(entry["error"])
        if not hits or (answer and not answer.found):
            st.write("**Not found in your papers.** Try the words the paper itself would use.")
            if hits:
                st.caption("These were the closest passages:")
                show_sources(hits, [1, 2], papers, key) if len(hits) > 1 else show_sources(hits, [1], papers, key)
        elif answer:
            st.markdown(answer.text.replace("$", "\\$"))
            for warning in answer.warnings:
                st.warning(warning)
            show_sources(hits, list(answer.cited) or list(range(1, len(hits) + 1)), papers, key)
        else:
            st.write("Best matching passages:")
            show_sources(hits, list(range(1, len(hits) + 1)), papers, key)


def main() -> None:
    st.set_page_config("Paper Assistant", ":material/menu_book:", layout="centered")
    st.html("<style>.passage{white-space:pre-wrap;line-height:1.55}</style>")
    values = settings()
    model = ChatModel.from_settings(values)
    if "history" not in st.session_state:
        st.session_state.history = []

    st.title("Paper Assistant")
    st.write("Upload research papers, ask a question, and see the exact page each answer comes from.")

    with st.sidebar:
        uploads = st.file_uploader("Research papers (PDF)", type="pdf", accept_multiple_files=True, max_upload_size=25)
        wanted = values.get("DOWNLOAD_SEARCH_MODEL") == "1" or st.session_state.get("download_model", False)
        embedder = load_embedder(wanted)
        st.subheader("Status")
        st.write("Meaning search: " + ("on" if embedder else "off (keywords only)"))
        if embedder is None:
            if wanted:
                st.warning("The search model could not be downloaded.")
            elif st.button("Turn on meaning search", help="Downloads a 67 MB model from Hugging Face, once."):
                st.session_state.download_model = True
                st.rerun()
        st.write("Written answers: " + ("on" if model else "off (no API key)"))
        if model:
            st.caption("Your question and the matching passages are sent to the AI provider. The full PDF is not.")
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
        with st.spinner("Preparing search…"):
            st.session_state.index = Index(passages, embedder)
        st.session_state.signature = signature
    index: Index = st.session_state.index

    if papers:
        st.caption(f"{len(papers)} paper{'s' if len(papers) != 1 else ''} ready, {len(passages)} passages.")
    else:
        st.info("Add one or more PDFs in the sidebar to start.")

    for number, earlier in enumerate(st.session_state.history):
        show_entry(earlier, papers, f"q{number}")

    full = len(st.session_state.history) >= MAX_QUESTIONS
    question = st.chat_input(
        "Question limit reached for this visit" if full else "Ask about your papers",
        disabled=not papers or full,
        max_chars=500,
    )
    if question and question.strip():
        entry: dict = {"question": question.strip(), "answer": None, "error": ""}
        with st.spinner("Searching your papers…"):
            entry["hits"] = index.search(question)
            if model and entry["hits"]:
                try:
                    entry["answer"] = answer_question(question, entry["hits"], model)
                except LlmError as error:
                    entry["error"] = str(error)
        st.session_state.history.append(entry)
        show_entry(entry, papers, f"q{len(st.session_state.history) - 1}")


main()
