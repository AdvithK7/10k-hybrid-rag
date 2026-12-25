"""The answer contract."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_id: str
    quote: str = Field(description="Short text copied exactly from that chunk")

class ModelAnswer(BaseModel):
    """What the LLM must return."""
    model_config = ConfigDict(extra="forbid")
    status: Literal["answered", "insufficient_context"]
    answer: str
    confidence: Literal["high", "medium", "low"]
    citations: list[Citation]

class Source(Citation):
    company: str
    year: int
    page: int

class Answer(BaseModel):
    """What the API returns."""
    status: Literal["answered", "insufficient_context"]
    answer: str
    confidence: Literal["high", "medium", "low"]
    citations: list[Source]

    @model_validator(mode="after")
    def answered_needs_evidence(self):
        if self.status == "answered" and not self.citations:
            raise ValueError("an answered response must cite a source")
        return self
