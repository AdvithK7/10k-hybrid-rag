import os
from functools import lru_cache
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ValidationError
from rag.llm import LLMError
from rag.pipeline import answer, build_retriever
from rag.schema import Answer

app = FastAPI(title="10-K Q&A (Hybrid RAG)")

@lru_cache(maxsize=1)
def retriever():
    return build_retriever(mode=os.getenv("RAG_MODE", "rerank"))

class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)

@app.post("/ask", response_model=Answer)
def ask(q: Question):
    try:
        return answer(q.question, retriever())
    except (LLMError, ValidationError) as e:
        raise HTTPException(502, str(e))
