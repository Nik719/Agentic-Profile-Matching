"""Request and response models. Length limits that come from settings (MAX_JD_CHARS,
MAX_MESSAGE_CHARS) are checked in api/main.py; everything else is checked here."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Skill = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MatchRequest(_Request):
    query: NonBlank
    mode: Literal["semantic", "hybrid", "hybrid_rerank"] = "hybrid"
    top_k: int = Field(10, ge=1, le=20)
    min_years: int = Field(0, ge=0, le=60)
    must_have_skills: list[Skill] = Field(default_factory=list, max_length=50)


class CreateSessionRequest(_Request):
    job_description: NonBlank


class MessageRequest(_Request):
    message: NonBlank


class Health(BaseModel):
    status: str
    indexed_resumes: int


class MatchItem(BaseModel):
    candidate_name: str
    resume_path: str
    match_score: float
    matched_skills: list[str]
    semantic_score: float | None = None
    keyword_score: float | None = None
    rerank_score: float | None = None
    reasoning: str | None = None


class MatchResponse(BaseModel):
    matches: list[MatchItem]


class SampleJD(BaseModel):
    name: str
    text: str


class RequirementsOut(BaseModel):
    must_have_skills: list[str] = []
    nice_to_have_skills: list[str] = []
    min_years_experience: int = 0


class Verdict(BaseModel):
    recommendation: str | None = None
    confidence: str | None = None
    justification: str | None = None


class CandidateOut(BaseModel):
    name: str
    score: float
    matched_skills: list[str]
    report: str | None = None
    recommendation: Verdict | None = None  # only the top 5 get a final verdict


class HistoryEntry(BaseModel):
    role: str
    content: str


class SessionOut(BaseModel):
    session_id: str
    requirements: RequirementsOut
    candidates: list[CandidateOut]


class SessionDetail(SessionOut):
    history: list[HistoryEntry]


class TurnOut(SessionOut):
    intent: str
    reply: str
