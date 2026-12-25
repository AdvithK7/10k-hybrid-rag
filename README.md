# 10-K Q&A: Hybrid RAG in plain Python

A question-answering API over three 10-K filings: Apple (FY2022), Microsoft
(FY2023) and Amazon (FY2022). Retrieval, chunking and API retries are written in
plain Python, without LangChain or LlamaIndex.

## How it works
PDF -> page-bounded chunks -> BM25 + embeddings -> rank fusion -> reranker
-> Gemini or Claude with a JSON Schema -> quote verification -> Pydantic response

Answers include citations and a confidence rating, or return
`insufficient_context`. An answer with an unverifiable quote is refused.

## Run it (Windows PowerShell, Python 3.10+)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m unittest tests.test_core
python -m eval.evaluate bm25 dense hybrid rerank
$env:GEMINI_API_KEY="your_key"
uvicorn app:app --reload
```
Then open http://127.0.0.1:8000/docs.

## Retrieval results
| Mode   | hit@6 | MRR  |
|--------|-------|------|
| bm25   | 15/23 | 0.40 |
| dense  | 23/23 | 0.70 |
| hybrid | 17/23 | 0.61 |
| rerank | 22/23 | 0.71 |

Measured on 23 test lines (comparison questions count once per company).
Synonyms were added after seeing failures, so these scores are optimistic.
Dense and rerank are too close to separate. Hybrid scored below dense alone.

### Held-out questions
10 questions written after tuning and not used to change anything.

| Mode   | hit@6 | MRR  |
|--------|-------|------|
| dense  | 9/10  | 0.62 |
| rerank | 8/10  | 0.53 |

Dense missed Amazon's advertising revenue. Rerank missed Apple's dividends paid
and Amazon's technology and content spending. The reranker did not improve on
dense retrieval here.

## What I found
- **Split tables lost their headings.** Apple's balance sheet figures had no
  dates or units in the second chunk. Headings are now repeated on later chunks,
  though MRR on the first 9 questions fell slightly.
- **"Headcount" missed in every mode.** The filing says "employees". Adding
  synonyms to the query fixed both Apple headcount questions.
- **A wider reranker shortlist did not help.** Raising it from 30 to 60
  candidates left the scores unchanged, so I reverted it.

## Refusal check
Run with Gemini (`gemini-3.5-flash-lite`) and dense retrieval.

- 3 of 3 answerable questions were answered with the correct figures.
- 3 of 3 unanswerable questions returned `insufficient_context`.

This is a small check with fairly easy refusals. Harder near-misses, such as a
year one filing does not cover, have not been tested.

## Known limits
- Tables are read as plain text.
- The synonym list is hand-written and covers only a few terms.
- A verified quote proves the text exists, not that it supports the answer.
- `confidence` is the model's own rating and is not calibrated.
- Company filtering works only when the company is named.
- Embeddings are rebuilt at every start.
- The live answer step has only been spot-checked, on Gemini. The Claude path
  has not been run live.

## Data
PDFs are copies from [FinanceBench](https://github.com/patronus-ai/financebench).