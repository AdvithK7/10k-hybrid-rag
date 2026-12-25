# 10-K Q&A: Hybrid RAG in plain Python

Data: Apple FY2022, Microsoft FY2023, Amazon FY2022 10-K PDFs in `data/`
(copies from the FinanceBench repo, https://github.com/patronus-ai/financebench).

## Run it (Python 3.10+)

1. `python -m venv .venv` then `source .venv/bin/activate` (Windows: `.venv\Scripts\activate`)
2. `pip install -r requirements.txt`
3. `python -m unittest tests.test_core`  (no API key needed)
4. `python -m eval.evaluate bm25 dense hybrid rerank`  (first run downloads models)
5. Set your key: `export ANTHROPIC_API_KEY=...` (PowerShell: `$env:ANTHROPIC_API_KEY="..."`)
6. `uvicorn app:app --reload`, open http://127.0.0.1:8000/docs and try POST /ask

## Flow
PDF -> page-bounded chunks -> BM25 + embeddings -> rank fusion -> reranker
-> Claude with a JSON Schema -> quote verification -> Pydantic response

## Known limits
- Tables are read as plain text; column headers can be separated from values.
- A verified quote proves the text exists, not that it supports the answer.
- `confidence` is the model's own rating and is not calibrated.
- Company is detected by name only ("AWS" or "iPhone" will not filter).
- Embeddings are rebuilt at every start.

## Retrieval results

| Mode   | hit@6 | MRR  |
|--------|-------|------|
| bm25   | 9/9   | 0.70 |
| dense  | 9/9   | 0.93 |
| hybrid | 9/9   | 0.89 |
| rerank | 9/9   | 0.94 |

Measured on 9 factual questions, too few to separate dense, hybrid and rerank.

## Failure found and fixed

The second chunk of Apple's balance sheet (page 34) had figures but no title,
units or dates. Table headings are now repeated on later chunks from the same
page. BM25 still found all 9 answers, but its MRR was lower after the change.
