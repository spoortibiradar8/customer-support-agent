"""Pydantic v2 contracts for the Post-Interaction Summary Agent (Milestone 4)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SentimentJourneyPoint(BaseModel):
    """Per-customer-turn sentiment, frustration, and escalation telemetry."""

    model_config = ConfigDict(extra="ignore")

    turn: int = Field(..., ge=1)
    emotion: str = Field(..., min_length=1)
    sentiment: str = Field(..., min_length=1)
    frustration: int = Field(..., ge=0, le=100)
    escalation_risk: int = Field(..., ge=0, le=100)
    note: str = Field(default="", description="One-line observation for this customer turn.")


class ScoreComponent(BaseModel):
    """Weighted quality breakdown dimension (weights sum to 1.0)."""

    model_config = ConfigDict(extra="ignore")

    dimension: str = Field(..., min_length=1)
    weight: float = Field(..., gt=0.0, le=1.0)
    sub_score: int = Field(..., ge=0, le=100)
    reason: str = Field(..., min_length=3)

    @property
    def weighted_points(self) -> float:
        return round(self.sub_score * self.weight, 2)


class KeyMoments(BaseModel):
    """Key moments extracted from the interaction."""

    model_config = ConfigDict(extra="ignore")

    best_agent_reply: str = Field(...)
    biggest_missed_opportunity: str = Field(...)
    peak_risk_turn: str = Field(...)


class CoachingRecommendationItem(BaseModel):
    """Personalized, turn-referenced coaching recommendation with rewrite."""

    model_config = ConfigDict(extra="ignore")

    turn_ref: str = Field(..., min_length=1)
    what_you_did: str = Field(..., min_length=3)
    what_to_do_instead: str = Field(..., min_length=3)
    rewritten_reply: str = Field(..., min_length=5)


class KnowledgeUsageSummary(BaseModel):
    """Summary of KB documents surfaced and whether agent replies used them."""

    model_config = ConfigDict(extra="ignore")

    surfaced_documents: list[str] = Field(default_factory=list)
    used_in_replies: bool = Field(default=False)
    note: str = Field(default="")


class PostInteractionSummaryOutput(BaseModel):
    """Structured JSON output produced by the Post-Interaction Summary Agent."""

    model_config = ConfigDict(extra="ignore")

    summary: str = Field(..., min_length=15)
    outcome: Literal["Resolved", "Partially resolved", "Unresolved", "Escalated"]
    outcome_reason: str = Field(..., min_length=3)
    sentiment_journey: list[SentimentJourneyPoint] = Field(default_factory=list)
    journey_insight: str = Field(..., min_length=5)
    resolution_quality_score: int = Field(..., ge=0, le=100)
    score_breakdown: list[ScoreComponent] = Field(..., min_length=6, max_length=6)
    key_moments: KeyMoments
    coaching_recommendations: list[CoachingRecommendationItem] = Field(..., min_length=1, max_length=5)
    strengths: list[str] = Field(default_factory=list)
    improvement_areas: list[str] = Field(default_factory=list)
    knowledge_usage: KnowledgeUsageSummary
    used_llm: bool = Field(default=False)
    generation_mode: Literal["AI-generated", "Heuristic"] = Field(default="Heuristic")
    model: str = Field(default="heuristic")

    @model_validator(mode="after")
    def sync_weighted_total(self) -> PostInteractionSummaryOutput:
        """Ensure resolution_quality_score strictly equals the weighted sum of score_breakdown."""
        if self.score_breakdown:
            weighted_total = sum(c.sub_score * c.weight for c in self.score_breakdown)
            self.resolution_quality_score = max(0, min(100, int(round(weighted_total))))
        return self
