# Paper Assistant

Ask questions about research papers and see the exact page each answer comes from.

- Upload up to 10 PDFs and ask in plain English.
- Every source opens on the original page with the passage highlighted.
- If the papers do not contain the answer, it says so instead of guessing.
- Citations and numbers in a written answer are checked against the source text.

## Run it

Needs Python 3.11 or newer.

```
python -m venv .venv
.venv\Scripts\activate          (Windows)
source .venv/bin/activate       (Mac or Linux)
pip install -r requirements.txt
streamlit run app/app.py
```

It works straight away as a search tool. Two parts are optional:

| Part | What it adds | How to turn it on |
|---|---|---|
| Written answers | A short answer with citations | Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add an API key from Groq or another provider with an OpenAI-style API |
| Meaning search | Finds passages that use different words from your question | Press **Turn on meaning search** (downloads a 67 MB model once) |

**Privacy:** papers are kept in memory only. With written answers on, your question and up to six matching passages are sent to the AI provider. The full PDF is not.

## How it works

1. **Read:** take the text from each page; remove repeated headers, page numbers and the reference list.
2. **Split:** cut each page into passages of up to 170 words. A passage never crosses a page, so a citation always means one page.
3. **Search:** rank passages by keywords (BM25) and, when on, by meaning (embeddings). The two rankings are merged.
4. **Answer:** a language model writes an answer from the top six passages only.
5. **Check:** made-up citations are removed, and numbers missing from the cited passages are flagged.

More detail: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)

## Results

Keyword search only, on 20 published papers (1,057 passages):

| Measure | Result |
|---|---|
| Right passage ranked first | 10 of 24 |
| Right passage in the top 3 | 20 of 24 |
| Right passage in the top 6 | 22 of 24 |
| Unrelated questions refused | 8 of 8 |

This is a small test. The questions were written while looking at the papers, so real questions may do worse. Meaning search and written answers have not been measured yet. The papers are not included because of copyright; the questions are in `evaluation/questions.json`.

```
python scripts/evaluate.py FOLDER_WITH_PDFS
```

## Limits

- English papers with real text. Scanned papers need OCR, which is not included.
- Tables and equations are read as plain text, so their layout is lost.
- Page numbers are positions in the PDF, which can differ from the printed number.
- A sentence that continues on the next page is cut in two.

## Tests

```
pip install -r requirements-dev.txt
pytest
```
