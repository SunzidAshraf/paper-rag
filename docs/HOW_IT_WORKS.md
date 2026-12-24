# How it works, in simple words

**RAG** means *retrieval-augmented generation*: first **find** the right text, then let a language model **write** an answer from it. The model does not need to remember the paper, because we hand it the relevant parts.

| File | Job | Main idea |
|---|---|---|
| `pdf.py` | PDF to clean lines | Lines that repeat on many pages are headers, so they are removed |
| `chunking.py` | Lines to passages | Up to 170 words, two sentences of overlap, never across pages |
| `search.py` | Question to best passages | BM25 for exact words, embeddings for meaning, merged by rank |
| `llm.py` | Talk to the AI provider | One function that sends text and explains errors |
| `answer.py` | Passages to checked answer | Strict prompt, then code that checks the reply |
| `limit.py` | Protect the API key | One daily count shared by all visitors |
| `app/app.py` | The web page | Streamlit |

## Design questions

**Why not send the whole paper to the model?**
It costs more, hits free limits quickly, and makes it harder to know which page an answer came from.

**What is BM25?**
A keyword score. A passage scores higher when it contains the question's words, and rare words count for more than common ones. Long passages get a small penalty.

**What is an embedding?**
A list of numbers that represents the meaning of a text. Texts with similar meaning get similar numbers, so "car" can match "vehicle".

**Why use both?**
Keywords are good at names and numbers such as "BanglaBERT" or "0.8231". Embeddings are good at different wording. Each covers the other's weak spot.

**How are the two rankings merged?**
With *reciprocal rank fusion*. Each passage gets `1 / (60 + its position)` from each list, and the scores are added. This avoids comparing two scores that use different scales.

**Why do passages overlap?**
So that an idea sitting on the border between two passages is complete in at least one of them.

**How do you reduce made-up answers?**
Four steps: weak matches are refused before the model is asked; the prompt allows only the given passages; citations to passages that don't exist are removed; numbers missing from the cited passages are flagged. This lowers the risk but does not remove it. A wrong sentence can still carry a real citation, which is why the page is shown.

**How did you test it?**
24 questions with known evidence, each asked in two wordings, and 14 unrelated questions, on 20 papers. With keywords, the right passage was in the top 6 for 22 of 24 original questions and 17 of 24 reworded ones. It is a small test and I say so.

**How good are the written answers?**
On 24 questions, 21 answers were correct, 1 was partly correct, 1 was wrong, and 1 was "not found" although the paper had the answer. With reworded questions, 18 were correct. All 14 unrelated questions were refused. The wrong answer had real citations and no warning, because search missed the right passage and the model used related text instead. So better search would help more than a better prompt.

**Did meaning search help?**
Not clearly. It put 12 right passages first instead of 10, but it also lost some passages that keywords had found. On reworded questions, where I expected it to win, it did not. So it is off by default. Possible reasons are the small model, long passages that mix several ideas, and research papers being full of exact terms. I have not tested which one it is.

**What if a PDF contains hidden instructions for the model?**
The prompt says to ignore them, but a prompt is not a guarantee. So links and images in an answer are also switched off in code. Otherwise a hidden instruction could make the browser load an image from a stranger's website and leak the question.

**What happens when several people use it at once?**
The PDF library crashes if two threads use it together, and Streamlit gives each visitor a thread. A lock lets one PDF be read at a time. A test with 8 threads fails without the lock.

**Why no vector database?**
A few thousand passages fit in memory, and comparing them all is fast. For millions I would use FAISS or a vector database.

**What would you improve next?**
OCR for scans, better table reading, a larger test written by other people, and Bangla support with a multilingual embedding model.

## Try this yourself

1. Change `TARGET_WORDS` in `chunking.py` to 80, then 300. Run `scripts/evaluate.py` each time. What happens, and why?
2. Set `MIN_COVERAGE` in `search.py` to 0. Which unrelated questions are no longer refused?
3. Add five questions of your own to `evaluation/questions.json`.
