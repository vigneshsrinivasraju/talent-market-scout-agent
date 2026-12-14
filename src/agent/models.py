"""Pydantic schemas for model outputs and the final market brief."""

from typing import Literal

from pydantic import BaseModel, Field


class IntakeDetails(BaseModel):
    """Fields extracted from the user's request before the clarity check."""

    role: str | None = Field(
        default=None,
        description="Role title from the request; keep broad wording if it is ambiguous.",
    )
    location: str | None = Field(
        default=None,
        description="Location from the request; do not guess a city within a state.",
    )
    seniority: str | None = Field(default=None, description="Seniority only when the user mentions it.")
    remote_pref: str | None = Field(
        default=None,
        description="Remote, hybrid, or on-site only when the user mentions a preference.",
    )
    currency: str | None = Field(
        default=None,
        description="Explicitly requested salary currency as a code such as INR or USD; otherwise null.",
    )


class SearchPlan(BaseModel):
    """Search choices that the fetch node can translate into API calls."""

    title_variants: list[str] = Field(
        min_length=2,
        max_length=3,
        description="Two or three equivalent job titles to search for.",
    )
    location: str = Field(description="The place the job search should cover.")
    country_code: str = Field(
        min_length=2,
        max_length=2,
        description="Two-letter Adzuna country code for the location, such as in or us.",
    )
    max_days_old: int = Field(
        default=30,
        ge=1,
        description="How many days back to include when searching for postings.",
    )
    target_postings: int = Field(
        default=50,
        ge=1,
        description="Desired number of unique postings before analysis.",
    )


class ClarityCheck(BaseModel):
    """Structured decision about whether the request needs user input."""

    is_clear: bool = Field(description="True when role and location are specific enough to search.")
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Up to three targeted questions; leave empty when the request is clear.",
    )


class PostingSkillExtraction(BaseModel):
    """Skills found in one posting, tied back to its stable posting ID."""

    posting_id: str = Field(description="ID of the posting whose description was analysed.")
    skills: list[str] = Field(
        default_factory=list,
        description="Skills explicitly requested or emphasized in this posting.",
    )


class BatchAnalysis(BaseModel):
    """Skill extraction results for a batch of postings."""

    posting_skills: list[PostingSkillExtraction] = Field(
        description="One skill list per posting so Python can count each skill once per job."
    )


class RelevanceDecision(BaseModel):
    """LLM decision for one borderline posting in the relevance filter."""

    posting_index: int = Field(
        ge=0,
        description="Zero-based index of the posting in the full relevance-filter input list.",
    )
    relevant: bool = Field(description="Whether the posting matches the requested role.")
    reason: str = Field(description="Short explanation for the decision.")


class RelevanceBatch(BaseModel):
    """Structured relevance decisions for a batch of borderline postings."""

    decisions: list[RelevanceDecision]


class Insight(BaseModel):
    """One evidence-backed finding with its confidence and sample size."""

    text: str = Field(description="A concise market finding based on computed evidence.")
    confidence: Literal["High", "Medium", "Low"]
    posting_count: int = Field(ge=0, description="Number of postings supporting this finding.")


class Recommendation(BaseModel):
    """Suggested role framing and compensation for the hiring request."""

    job_title: str
    salary_band: str = Field(description="Suggested compensation band in the requested currency.")
    top_skills: list[str] = Field(description="Skills to emphasize in the job description.")


class HiringOutlook(BaseModel):
    """One hiring outlook label and a single-line explanation."""

    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str = Field(
        min_length=1,
        pattern=r"^[^\r\n]+$",
        description="One-line reason for the selected outlook.",
    )


class MarketBrief(BaseModel):
    """Final client-facing brief, ready to serialize as JSON or Markdown."""

    summary: str = Field(description="Two or three sentences summarizing the local role market.")
    insights: list[Insight]
    recommendations: list[Recommendation]
    outlook: HiringOutlook  # A single object ensures the brief selects exactly one outlook.
    run_notes: list[str] = Field(
        default_factory=list,
        description="Questions, answers, assumptions, and data limitations for this run."
    )
