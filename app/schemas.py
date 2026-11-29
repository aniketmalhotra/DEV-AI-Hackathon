cat << 'EOF' > app/schemas.py
from pydantic import BaseModel, Field, field_validator
from typing import List

class SupportNote(BaseModel):
    id: str = Field(..., min_length=1, description="Unique note identifier")
    content: str = Field(..., min_length=1, description="Support documentation text")

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    notes: List[SupportNote] = Field(default_factory=list)

    @field_validator("question")
    @classmethod
    def normalize_question(cls, v: str) -> str:
        return " ".join(v.strip().split())

class AnswerPayload(BaseModel):
    text: str
    source: str

class QueryResponse(BaseModel):
    answer: AnswerPayload
    tools: List[str]
EOF
