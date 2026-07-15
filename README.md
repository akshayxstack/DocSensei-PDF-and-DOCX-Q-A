# DocSensei: PDF and DOCX Q&A

Upload a PDF or DOCX, ask questions, get answers grounded strictly in the
document with inline citations back to the source page/section — or an
honest "I do not know" when the answer isn't there.

## What's in this project

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI — sidebar nav (Ask Document / Upload & Index / Compare Chunking), document status card, chat with citation pills, sources panel with confidence scores, document insights, live chunking comparison (deliverable #1) |
| `.streamlit/config.toml` | Indigo/purple theme so buttons and accents match the design |
| `document_loader.py` | Loads PDF (per-page) / DOCX (per-section) with citation metadata |
| `chunking_strategies.py` | Two chunking strategies: fixed-size vs paragraph-aware |
| `rag_pipeline.py` | Embeddings, Chroma vector store, LLM call, strict citation + "I do not know" prompt, relevance-score retrieval (deliverable #2) |
| `evaluate_chunking.py` | Compares the two chunking strategies on retrieval quality — also used live from the "Compare Chunking" page in the app (deliverable #3) |
| `test_questions_example.json` | Example question set for the evaluation script |
| `requirements.txt` | Dependencies |

## App structure

- **Ask Document** — the main chat page. Shows a document status card (filename, size, pages, chunking strategy badge, index status), a chat thread with citation pills under each answer, and a right-hand panel with retrieved sources (page + confidence score), document insights, and a chunking-comparison summary if you've run one.
- **Upload & Index** — upload a PDF/DOCX, pick a chunking strategy and chunk size, build the index.
- **Compare Chunking** — upload a test-questions JSON (or use the bundled example), run both chunking strategies live on your indexed document, and see a side-by-side accuracy comparison with a "which strategy wins" verdict — this is deliverable #3, runnable straight from the UI instead of only the CLI script.


## 1. Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

You'll need an API key from **one** of: Google Gemini (free tier, get one at
[aistudio.google.com/apikey](https://aistudio.google.com/apikey)), Anthropic,
or OpenAI — pick whichever in the sidebar. Embeddings run locally for free
(sentence-transformers), so only the answer-generation step needs a key.

## 2. Run locally

```bash
streamlit run app.py
```

Open the local URL Streamlit prints (usually `http://localhost:8501`),
paste your API key into the sidebar, upload a PDF or DOCX, click
**Build index**, then ask questions.

## 3. Deliverable #1 — Accuracy + citations + deployment

- Citations: every answer cites `[1]`, `[2]`, etc., matching the numbered
  excerpts shown in the expandable "Sources" panel, each tagged with the
  source file and page/section number.
- To deploy live on **Streamlit Community Cloud** (free):
  1. Push this folder to a public GitHub repo.
  2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with
     GitHub, click "New app", point it at your repo and `app.py`.
  3. In the app's **Settings → Secrets**, add:
     ```toml
     GOOGLE_API_KEY = "AIza..."
     ```
     (or `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`, matching whichever provider you use).
  4. Deploy. The app reads secrets automatically as the sidebar's default key.

## 4. Deliverable #2 — Honest "I do not know"

The prompt in `rag_pipeline.py` (`SYSTEM_PROMPT`) instructs the model to
answer *only* from the retrieved excerpts and to reply exactly
`"I do not know."` when the context doesn't contain the answer. Test this
by asking something unrelated to your uploaded document.

## 5. Deliverable #3 — Compare chunking strategies

```bash
python evaluate_chunking.py path/to/your_document.pdf test_questions_example.json
```

Steps to do this properly for your report:
1. Pick your actual academic document (lecture notes/slides).
2. Write 5–10 real questions about it in a JSON file shaped like
   `test_questions_example.json` — for each, list a few keywords/phrases
   you'd expect the correct passage to contain.
3. Run the script. It builds two separate vector indexes (fixed-size vs
   paragraph-aware) on the *same* document, retrieves top-k chunks per
   question for each, and reports:
   - **Hit Rate@k** — fraction of questions where a relevant chunk was retrieved
   - **MRR@k** — how highly-ranked the first relevant chunk was (higher = better)
   - Chunk count / average chunk length, for context
4. It writes `chunking_comparison_report.md` with a table and a one-line
   conclusion — use this directly in your write-up.

**Why paragraph-aware usually wins:** fixed-size chunking can cut a
sentence or idea in half at an arbitrary character boundary, splitting the
answer to a question across two separate chunks (hurting recall).
Paragraph-aware chunking keeps ideas intact, generally improving MRR — but
it can produce more uneven chunk sizes. Your actual numbers may vary by
document; report what you measure, not just this expectation.

## Notes on your domain (academic documents)

- Lecture slides exported to PDF often have very little text per page —
  fixed-size chunking may end up merging multiple slides per chunk while
  paragraph-aware chunking keeps them separate. Worth commenting on in your report.
- If your class notes are in DOCX, note that DOCX has no native "pages" —
  `document_loader.py` creates synthetic ~800-character "sections" instead
  of pages so citations still work.

## Troubleshooting

- **Slow first run**: the local embedding model downloads once (~90MB) the
  first time you build an index.
- **"I do not know" for everything**: check the document actually indexed
  (see the success message with chunk count) and that your question relates
  to its content.
- **Chroma errors on re-index**: the app deletes and rebuilds the persisted
  index directory each time, so re-uploading a new file is safe.
