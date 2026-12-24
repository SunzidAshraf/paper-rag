# Paper Assistant

Ask questions about research papers and see the exact page each answer comes from.

**[Try it online](https://sunzidashraf-paper-rag-appapp-krshrb.streamlit.app)** (it may need a minute to wake up). Please do not upload confidential papers.

- Upload up to 10 PDFs and ask in plain English.
- Every source opens on the original page with the passage highlighted.
- If nothing in the papers looks related, it says so. Questions close to the topic can still get through; see [Results](#results).
- Citations and numbers in a written answer are checked against the source text.

<img src="docs/screenshot.png" width="620" alt="A question, the written answer with its citation, and the cited passage highlighted on the PDF page">

*The live app answering a question about this project's own guide. Always check the answer against the page.*

## Run it

Needs Python 3.11 or newer.

```
python -m venv .venv
.venv\Scripts\activate          (Windows)
source .venv/bin/activate       (Mac or Linux)
pip install -r requirements.txt
streamlit run app/app.py
```

Run these inside the project folder. From anywhere else, the settings and your API key are not found.

It works straight away as a search tool. Two parts are optional:

| Part | What it adds | How to turn it on |
|---|---|---|
| Written answers | A short answer with citations | Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add an API key from Groq or another provider with an OpenAI-style API |
| Meaning search | Finds passages that use different words from your question | Switch on **Meaning search** in the sidebar (downloads a 67 MB model once, to `.cache/paper-rag` in your user folder) |

**Privacy:** papers are kept in memory only, on the computer that runs the app. With written answers on, your question and up to six matching passages are sent to the AI provider. The full PDF is not.

## Put it online

On [Streamlit Community Cloud](https://share.streamlit.io), choose this repository, the branch `main` and the file `app/app.py`. Paste the contents of your `secrets.toml` into the app's **Secrets** box. Never commit that file.

## How it works

1. **Read:** take the text from each page; remove repeated headers, page numbers and the reference list.
2. **Split:** cut each page into passages of up to 170 words. A passage never crosses a page, so a citation always means one page.
3. **Search:** rank passages by keywords (BM25) and, when on, by meaning (embeddings). The two rankings are merged.
4. **Answer:** a language model writes an answer from the top six passages only.
5. **Check:** made-up citations are removed, and numbers missing from the cited passages are flagged.

More detail: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)

## Results

On 19 published papers. The test used 20 PDF files (1,057 passages), but one paper was in there twice under two names. Without the copy (999 passages), every search result below stays the same. Each question was asked twice: once written while looking at the paper, and once reworded to avoid the paper's own terms.

| Measure | Keywords only | Keywords + meaning |
|---|---|---|
| **Original questions:** right passage first | 10 of 24 | 12 of 24 |
| Right passage in the top 3 | 20 of 24 | 19 of 24 |
| Right passage in the top 6 | 22 of 24 | 22 of 24 |
| **Reworded questions:** right passage first | 7 of 24 | 7 of 24 |
| Right passage in the top 3 | 14 of 24 | 14 of 24 |
| Right passage in the top 6 | 17 of 24 | 16 of 24 |
| Unrelated questions refused | 8 of 8 | 7 of 8 |
| Harder unrelated questions refused | 2 of 6 | 2 of 6 |

What this shows:

- **Meaning search did not clearly help**, so it is off by default. It found some passages that keywords missed and lost others.
- **Wording matters.** Rewording the questions lowered the top 6 result from 22 to 17.
- **Refusing is weak on harder questions.** For example, "What learning rate was used to train GPT-4?" shares common research words with the papers, so passages are shown.

Meaning search took about 40 to 55 ms per passage to prepare on a laptop CPU, so roughly 2 seconds for a typical paper. Keyword search needs no preparation worth noticing.

This is a small test, so differences of one or two questions mean little. The reworded and harder questions were written by the AI assistant used on this project, not by real users. The papers are not included because of copyright; the questions are in `evaluation/questions.json`.

### Written answers

The same questions, answered by `openai/gpt-oss-120b` on Groq with keyword search:

| Result | Original questions | Reworded questions |
|---|---|---|
| Correct | 21 of 24 | 18 of 24 |
| Partly correct | 1 | 3 |
| Wrong | 1 | 0 |
| "Not found", although the paper has the answer | 1 | 3 |

All 14 unrelated questions were refused: search stopped 10, and the model refused the other 4.

- **The wrong answer looked convincing.** Asked about the MicroBERT loss formula, the model listed the wrong terms, with real citations and no warning. Search had not found the passage with the formula, so the model pieced an answer together from related text. A stricter prompt did not fix it.
- **Most other weak answers had the same cause:** the right passage was not among the six the model was given.
- **How they were judged:** each question was asked once. The AI assistant used on this project compared the answers with the expected evidence, and looked up the doubtful ones in the papers. No independent person has checked them.

```
python scripts/evaluate.py FOLDER_WITH_PDFS
python scripts/evaluate.py FOLDER_WITH_PDFS --semantic
python scripts/evaluate_answers.py FOLDER_WITH_PDFS --save replies.json
```

## Limits

- English papers with real text. Scanned papers need OCR, which is not included.
- Tables and equations are read as plain text, so their layout is lost.
- Page numbers are positions in the PDF, which can differ from the printed number.
- Each question is answered on its own. Follow-ups such as "and the second one?" do not remember the last answer.
- A visit is limited to 30 questions, and all visitors share 80 written answers a day (`DAILY_ANSWERS`). After that, search still works. The count is kept in memory, so restarting the app resets it. With a paid key, also set a spending limit at the AI provider.
- A sentence that continues on the next page is cut in two.

## Tests

```
pip install -r requirements-dev.txt
pytest
```

## Licence

[MIT](LICENSE)
