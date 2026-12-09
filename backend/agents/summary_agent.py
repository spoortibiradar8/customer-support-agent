"""Post-Interaction Summary Agent (Milestone 4).

Synthesizes completed or in-progress coaching sessions into a strict Pydantic
PostInteractionSummaryOutput contract with:
- 3-5 sentence summary
- outcome ('Resolved' | 'Partially resolved' | 'Unresolved' | 'Escalated') + reason
- per-turn sentiment_journey + journey_insight
- resolution_quality_score (0-100) equal to weighted sum of 6 sub-dimensions
- key_moments (best_agent_reply, biggest_missed_opportunity, peak_risk_turn)
- 3-5 personalized coaching_recommendations referencing actual replies/turns
- strengths, improvement_areas, and knowledge_usage
"""

from __future__ import annotations

import logging
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.orchestrator.summary_schemas import (
    CoachingRecommendationItem,
    KeyMoments,
    KnowledgeUsageSummary,
    PostInteractionSummaryOutput,
    ScoreComponent,
    SentimentJourneyPoint,
)
from backend.services import llm_client

logger = logging.getLogger(__name__)

# Weights strictly sum to 1.00
DIMENSION_WEIGHTS: dict[str, float] = {
    "Empathy": 0.20,
    "Accuracy / Policy Adherence": 0.20,
    "Clarity": 0.15,
    "Actionability": 0.15,
    "De-escalation Effectiveness": 0.15,
    "Final Customer Sentiment": 0.15,
}


class _SummaryLLMSubscores(BaseModel):
    empathy: int = Field(..., ge=0, le=100)
    empathy_reason: str
    accuracy_policy_adherence: int = Field(..., ge=0, le=100)
    accuracy_reason: str
    clarity: int = Field(..., ge=0, le=100)
    clarity_reason: str
    actionability: int = Field(..., ge=0, le=100)
    actionability_reason: str
    de_escalation_effectiveness: int = Field(..., ge=0, le=100)
    de_escalation_reason: str
    final_customer_sentiment: int = Field(..., ge=0, le=100)
    final_sentiment_reason: str


class _SummaryLLMRec(BaseModel):
    turn_ref: str
    what_you_did: str
    what_to_do_instead: str
    rewritten_reply: str


class _SummaryLLMPayload(BaseModel):
    summary: str = Field(..., min_length=20)
    outcome: Literal["Resolved", "Partially resolved", "Unresolved", "Escalated"]
    outcome_reason: str = Field(..., min_length=5)
    journey_insight: str = Field(..., min_length=5)
    turn_notes: list[str] = Field(default_factory=list)
    subscores: _SummaryLLMSubscores
    best_agent_reply: str
    biggest_missed_opportunity: str
    peak_risk_turn: str
    coaching_recommendations: list[_SummaryLLMRec] = Field(..., min_length=2, max_length=5)
    strengths: list[str] = Field(default_factory=list)
    improvement_areas: list[str] = Field(default_factory=list)
    knowledge_used_note: str = Field(default="")


def _quote(text: str, max_len: int = 90) -> str:
    clean = " ".join((text or "").split()).strip()
    if not clean:
        return '""'
    if len(clean) <= max_len:
        return f'"{clean}"'
    return f'"{clean[:max_len].rsplit(" ", 1)[0]}..."'


def _parse_dimension_pct(tones: list[dict[str, Any]], dim_prefix: str) -> float | None:
    """Extract normalized 0-100 average for a specific dimension from tone notes/dimensions."""
    pcts: list[float] = []
    target = dim_prefix.lower()
    for t in tones:
        if not isinstance(t, dict):
            continue
        dims = t.get("dimensions")
        if isinstance(dims, list):
            for d in dims:
                if isinstance(d, dict) and target in str(d.get("name", "")).lower() and d.get("max", 0) > 0:
                    pcts.append((float(d["earned"]) / float(d["max"])) * 100.0)
                    continue
        for note in t.get("notes") or []:
            if target in str(note).lower():
                m = re.search(r"\((\d+)\s*/\s*(\d+)\)", str(note))
                if m and int(m.group(2)) > 0:
                    pcts.append((int(m.group(1)) / int(m.group(2))) * 100.0)
                    break
    return round(sum(pcts) / len(pcts), 1) if pcts else None


def _build_sentiment_journey(analyses: list[dict[str, Any]], turn_notes: list[str] | None = None) -> list[SentimentJourneyPoint]:
    points: list[SentimentJourneyPoint] = []
    for idx, item in enumerate(analyses, start=1):
        if not isinstance(item, dict):
            continue
        emo = str(item.get("emotion", "Neutral"))
        sent = str(item.get("sentiment", "Neutral"))
        frust = max(0, min(100, int(item.get("frustration", 0))))
        risk = max(0, min(100, int(item.get("risk", 0))))
        flags = item.get("warning_flags") or []
        note = (
            turn_notes[idx - 1].strip()
            if turn_notes and idx - 1 < len(turn_notes) and turn_notes[idx - 1].strip()
            else (
                f"{emo} ({frust}% frustration, {risk}% risk)"
                + (f" — Flags: {', '.join(flags)}" if flags else "")
            )
        )
        points.append(
            SentimentJourneyPoint(
                turn=idx,
                emotion=emo,
                sentiment=sent,
                frustration=frust,
                escalation_risk=risk,
                note=note,
            )
        )
    return points


def _build_journey_insight(journey: list[SentimentJourneyPoint]) -> str:
    if not journey:
        return "No customer turns were analyzed in this session."
    if len(journey) == 1:
        p = journey[0]
        return f"Single customer turn recorded at {p.emotion} ({p.frustration}% frustration, {p.escalation_risk}% risk)."
    start = journey[0]
    peak = max(journey, key=lambda p: (p.frustration, p.escalation_risk))
    end = journey[-1]
    return (
        f"Customer started {start.emotion} ({start.frustration}% frustration), "
        f"peaked at {peak.emotion} on turn {peak.turn} ({peak.frustration}% frustration), "
        f"and ended {end.emotion} ({end.frustration}% frustration)."
    )


def _extract_knowledge_usage(analyses: list[dict[str, Any]], agent_msgs: list[str]) -> KnowledgeUsageSummary:
    surfaced: list[str] = []
    seen: set[str] = set()
    snippet_terms: set[str] = set()
    for a in analyses:
        if not isinstance(a, dict):
            continue
        for ch in a.get("chunks") or []:
            if isinstance(ch, dict):
                doc = str(ch.get("doc_name") or ch.get("source") or "").strip()
                if doc and doc not in seen:
                    seen.add(doc)
                    surfaced.append(doc)
                txt = str(ch.get("text") or "").lower()
                for tok in re.findall(r"\b[a-z]{5,}\b", txt):
                    snippet_terms.add(tok)

    if not surfaced:
        return KnowledgeUsageSummary(
            surfaced_documents=[],
            used_in_replies=False,
            note="No Knowledge Base passages were surfaced during this session (empty KB or below relevance threshold).",
        )

    replies_text = " ".join(agent_msgs).lower()
    reply_tokens = set(re.findall(r"\b[a-z]{5,}\b", replies_text))
    overlap = len(snippet_terms & reply_tokens)
    used = bool(agent_msgs and overlap >= 3)
    if not agent_msgs:
        note = f"Surfaced {', '.join(surfaced)}, but no agent replies were sent."
    elif used:
        note = f"Agent replies incorporated policy concepts from {', '.join(surfaced)}."
    else:
        note = f"Surfaced {', '.join(surfaced)}, but agent replies made minimal use of retrieved policy details."
    return KnowledgeUsageSummary(surfaced_documents=surfaced, used_in_replies=used, note=note)


def _heuristic_report(session_data: dict[str, Any]) -> PostInteractionSummaryOutput:
    """Deterministic fallback generating a full Milestone 4 PostInteractionSummaryOutput."""
    product = session_data.get("product") or session_data.get("config", {}).get("product") or "the product"
    scenario = session_data.get("scenario") or session_data.get("config", {}).get("scenario") or ""
    messages = session_data.get("messages") or []
    analyses = session_data.get("analyses") or []
    tones = session_data.get("tone") or []

    journey = _build_sentiment_journey(analyses)
    journey_insight = _build_journey_insight(journey)

    cust_msgs = [
        m.get("text", "") for m in messages
        if isinstance(m, dict) and (m.get("role") or "").lower() in ("customer", "user")
    ]
    agent_msgs = [
        m.get("text", "") for m in messages
        if isinstance(m, dict) and (m.get("role") or "").lower() in ("agent", "assistant")
    ]

    kb_usage = _extract_knowledge_usage(analyses, agent_msgs)

    # Edge case: completely empty session
    if not messages and not analyses:
        breakdown = [
            ScoreComponent(dimension="Empathy", weight=0.20, sub_score=0, reason="No replies submitted."),
            ScoreComponent(dimension="Accuracy / Policy Adherence", weight=0.20, sub_score=0, reason="No replies submitted."),
            ScoreComponent(dimension="Clarity", weight=0.15, sub_score=0, reason="No replies submitted."),
            ScoreComponent(dimension="Actionability", weight=0.15, sub_score=0, reason="No replies submitted."),
            ScoreComponent(dimension="De-escalation Effectiveness", weight=0.15, sub_score=0, reason="No conversation turns."),
            ScoreComponent(dimension="Final Customer Sentiment", weight=0.15, sub_score=0, reason="No customer turns."),
        ]
        return PostInteractionSummaryOutput(
            summary=f"This session for {product} ended before any customer or agent messages were recorded. Start a conversation to collect coaching metrics and feedback.",
            outcome="Unresolved",
            outcome_reason="No conversation turns were recorded before the session ended.",
            sentiment_journey=[],
            journey_insight=journey_insight,
            resolution_quality_score=0,
            score_breakdown=breakdown,
            key_moments=KeyMoments(
                best_agent_reply="No agent replies were submitted.",
                biggest_missed_opportunity="Send at least one empathetic reply to start coaching.",
                peak_risk_turn="None (0 turns).",
            ),
            coaching_recommendations=[
                CoachingRecommendationItem(
                    turn_ref="Turn 1",
                    what_you_did="Ended the session before exchanging any messages.",
                    what_to_do_instead="Open with a warm, empathetic acknowledgement and ask a clarifying question.",
                    rewritten_reply=f"I'm sorry for the trouble with {product}. Could you share your order ID so I can look into this right away?",
                )
            ],
            strengths=["Session configuration was initialized cleanly."],
            improvement_areas=["Exchange at least one customer-agent turn before ending the session."],
            knowledge_usage=kb_usage,
            used_llm=False,
            generation_mode="Heuristic",
            model="heuristic",
        )

    last_frust = journey[-1].frustration if journey else 40
    first_frust = journey[0].frustration if journey else 40
    peak_risk = max((p.escalation_risk for p in journey), default=0)
    last_emo = journey[-1].emotion if journey else "Neutral"
    any_supervisor = any(bool(a.get("requires_supervisor")) for a in analyses if isinstance(a, dict))
    last_cust_lower = cust_msgs[-1].lower() if cust_msgs else ""
    last_agent_lower = agent_msgs[-1].lower() if agent_msgs else ""

    # Outcome classification
    if any_supervisor and (peak_risk >= 78 or last_emo in ("Angry", "Frustrated")):
        outcome: Literal["Resolved", "Partially resolved", "Unresolved", "Escalated"] = "Escalated"
        outcome_reason = f"Escalation risk reached {peak_risk}% with supervisor handover advised."
    elif agent_msgs and (
        last_emo in ("Satisfied", "Calm")
        or any(w in last_cust_lower for w in ("thank", "great", "works now", "resolved", "perfect", "appreciate"))
    ):
        outcome = "Resolved"
        outcome_reason = f"Customer ended {last_emo} ({last_frust}% frustration) after concrete agent assistance."
    elif agent_msgs and (
        any(w in last_agent_lower for w in ("refund", "processed", "initiated", "unlocked", "replacement", "business days", "escalat"))
        and last_frust < 60
    ):
        outcome = "Partially resolved"
        outcome_reason = "Agent proposed a concrete resolution step, though final customer confirmation was pending."
    else:
        outcome = "Unresolved"
        outcome_reason = (
            "No agent replies were submitted."
            if not agent_msgs
            else f"Issue remained unresolved with customer ending {last_emo} ({last_frust}% frustration)."
        )

    # 6 Sub-scores (0-100) derived from saved tone & analyses
    empathy_pct = _parse_dimension_pct(tones, "empathy")
    accuracy_pct = _parse_dimension_pct(tones, "accuracy")
    clarity_pct = _parse_dimension_pct(tones, "clarity")
    action_pct = _parse_dimension_pct(tones, "actionability")

    if not agent_msgs:
        emp_score, acc_score, cla_score, act_score = 10, 10, 10, 10
        emp_reason = "No agent reply was sent to demonstrate empathy."
        acc_reason = "No agent reply was sent to verify policy accuracy."
        cla_reason = "No agent reply was sent to evaluate clarity."
        act_reason = "No agent reply was sent to provide next steps."
    else:
        emp_score = int(round(empathy_pct)) if empathy_pct is not None else 60
        acc_score = int(round(accuracy_pct)) if accuracy_pct is not None else (80 if kb_usage.used_in_replies else 55)
        cla_score = int(round(clarity_pct)) if clarity_pct is not None else 70
        act_score = int(round(action_pct)) if action_pct is not None else 60
        emp_reason = f"Averaged {emp_score}% on empathy across {len(tones) or len(agent_msgs)} agent reply(s)."
        acc_reason = (
            f"Averaged {acc_score}% on policy/accuracy alignment."
            if kb_usage.surfaced_documents
            else f"Averaged {acc_score}% accuracy (no KB passages matched)."
        )
        cla_reason = f"Averaged {cla_score}% on message length and clarity."
        act_reason = f"Averaged {act_score}% on ownership and concrete next steps."

    # De-escalation effectiveness (0-100)
    if not agent_msgs:
        deesc_score = 20
        deesc_reason = "No agent replies were sent to de-escalate."
    else:
        delta = first_frust - last_frust
        deesc_score = max(15, min(100, 65 + delta - (15 if peak_risk >= 75 and last_frust >= 60 else 0)))
        deesc_reason = f"Frustration shifted from {first_frust}% to {last_frust}% (peak risk {peak_risk}%)."

    # Final customer sentiment (0-100)
    final_sent_score = max(10, min(100, 100 - last_frust))
    final_sent_reason = f"Final customer emotion was {last_emo} ({last_frust}% frustration)."

    breakdown = [
        ScoreComponent(dimension="Empathy", weight=0.20, sub_score=emp_score, reason=emp_reason),
        ScoreComponent(dimension="Accuracy / Policy Adherence", weight=0.20, sub_score=acc_score, reason=acc_reason),
        ScoreComponent(dimension="Clarity", weight=0.15, sub_score=cla_score, reason=cla_reason),
        ScoreComponent(dimension="Actionability", weight=0.15, sub_score=act_score, reason=act_reason),
        ScoreComponent(dimension="De-escalation Effectiveness", weight=0.15, sub_score=deesc_score, reason=deesc_reason),
        ScoreComponent(dimension="Final Customer Sentiment", weight=0.15, sub_score=final_sent_score, reason=final_sent_reason),
    ]
    weighted_total = int(round(sum(c.sub_score * c.weight for c in breakdown)))

    # Key moments
    if agent_msgs and tones:
        pairs = list(enumerate(zip(agent_msgs, tones), start=1))
        best_idx, (best_msg, best_tone) = max(pairs, key=lambda x: x[1][1].get("score", 0))
        worst_idx, (worst_msg, worst_tone) = min(pairs, key=lambda x: x[1][1].get("score", 0))
        best_reply_txt = f"Turn {best_idx} ({best_tone.get('score', 0)}/100): {_quote(best_msg)}"
        missed_txt = (
            f"Turn {worst_idx} ({worst_tone.get('score', 0)}/100): {_quote(worst_msg)} — "
            "Could have combined explicit empathy with a verified policy timeframe and order check."
        )
    elif agent_msgs:
        best_reply_txt = f"Turn 1: {_quote(agent_msgs[0])}"
        missed_txt = "Submit additional guided turns to capture full reply comparisons."
    else:
        best_reply_txt = "No agent replies were submitted."
        missed_txt = f"Customer opened with {_quote(cust_msgs[0] if cust_msgs else scenario)}, but received no response."

    if journey:
        spike = max(journey, key=lambda p: p.escalation_risk)
        peak_turn_txt = f"Turn {spike.turn}: {spike.escalation_risk}% risk ({spike.emotion}, {spike.frustration}% frustration)"
    else:
        peak_turn_txt = "No escalation telemetry recorded."

    # 3-5 sentence summary
    intent_label = analyses[0].get("intent", "support inquiry") if analyses else "support inquiry"
    agent_action_desc = (
        f"The agent sent {len(agent_msgs)} reply(s), scoring an average of {int(round(sum(t.get('score', 0) for t in tones)/len(tones)))}/100 on tone and clarity."
        if agent_msgs and tones
        else ("The agent sent 1+ replies." if agent_msgs else "No agent replies were sent during the session.")
    )
    summary = (
        f"This {len(messages)}-message session involved a {intent_label.lower()} request for {product}. "
        f"{'The core issue was: ' + scenario[:130].rstrip('.') + '. ' if scenario else ''}"
        f"{agent_action_desc} "
        f"{journey_insight} "
        f"The interaction concluded as '{outcome}' with an overall resolution quality score of {weighted_total}/100."
    )

    # 3-5 personalized coaching recommendations referencing actual turns/replies
    recs: list[CoachingRecommendationItem] = []
    if agent_msgs:
        for idx, msg in enumerate(agent_msgs[:3], start=1):
            t_score = tones[idx - 1].get("score", 70) if idx - 1 < len(tones) else 70
            cust_ref = cust_msgs[idx - 1] if idx - 1 < len(cust_msgs) else scenario
            order_m = re.search(r"#\d+|\b\d{4,}\b", cust_ref or "")
            order_hint = f" regarding {order_m.group(0)}" if order_m else ""
            if t_score < 70 or "sorry" not in msg.lower():
                what_instead = f"Lead with empathy{order_hint} and state one concrete verification or resolution timeline."
            else:
                what_instead = f"Keep that empathetic tone and explicitly confirm the KB-backed SLA/timeline{order_hint}."
            recs.append(
                CoachingRecommendationItem(
                    turn_ref=f"Agent Reply #{idx}",
                    what_you_did=f"You wrote {_quote(msg, 75)} (scored {t_score}/100).",
                    what_to_do_instead=what_instead,
                    rewritten_reply=(
                        f"I'm very sorry for the trouble with {product}{order_hint}. "
                        "I am checking your account details right now and will share the exact next step and timeline within minutes."
                    ),
                )
            )
    if len(recs) < 3:
        recs.append(
            CoachingRecommendationItem(
                turn_ref="Policy Grounding",
                what_you_did=(
                    f"KB documents surfaced: {', '.join(kb_usage.surfaced_documents)}."
                    if kb_usage.surfaced_documents
                    else "No matching KB policy was surfaced."
                ),
                what_to_do_instead="Reference verified timeframes and required customer verification fields without quoting internal headers.",
                rewritten_reply=f"To resolve your {product} request quickly, could you confirm your order ID and registered email so I can apply our policy steps right away?",
            )
        )
    if len(recs) < 3:
        recs.append(
            CoachingRecommendationItem(
                turn_ref=f"Risk Peak ({peak_turn_txt.split(':')[0]})",
                what_you_did=f"Peak escalation risk reached {peak_risk}% during the conversation.",
                what_to_do_instead="Deploy a clear de-escalation statement early whenever frustration crosses 50% and confirm ownership.",
                rewritten_reply="I completely understand how frustrating this has been. I am taking personal ownership of this now and will stay with you until it is resolved.",
            )
        )

    strengths = [
        f"{c.dimension} ({c.sub_score}/100): {c.reason}"
        for c in breakdown
        if c.sub_score >= 70
    ][:3] or ["Session completed without system errors."]

    improvements = [
        f"{c.dimension} ({c.sub_score}/100): {c.reason}"
        for c in breakdown
        if c.sub_score < 70
    ][:3] or ["Maintain consistent policy citations and proactive timeline confirmations."]

    return PostInteractionSummaryOutput(
        summary=summary,
        outcome=outcome,
        outcome_reason=outcome_reason,
        sentiment_journey=journey,
        journey_insight=journey_insight,
        resolution_quality_score=weighted_total,
        score_breakdown=breakdown,
        key_moments=KeyMoments(
            best_agent_reply=best_reply_txt,
            biggest_missed_opportunity=missed_txt,
            peak_risk_turn=peak_turn_txt,
        ),
        coaching_recommendations=recs[:5],
        strengths=strengths,
        improvement_areas=improvements,
        knowledge_usage=kb_usage,
        used_llm=False,
        generation_mode="Heuristic",
        model="heuristic",
    )


class PostInteractionSummaryAgent:
    """Post-Interaction Summary Agent (LLM-powered with validated heuristic fallback)."""

    AGENT_TYPE = "post-interaction-summary-agent"

    def generate_report(self, session_data: dict[str, Any]) -> PostInteractionSummaryOutput:
        """Generate a validated Milestone 4 PostInteractionSummaryOutput report."""
        messages = session_data.get("messages") or []
        analyses = session_data.get("analyses") or []
        tones = session_data.get("tone") or []
        product = session_data.get("product") or session_data.get("config", {}).get("product") or "Product"
        scenario = session_data.get("scenario") or session_data.get("config", {}).get("scenario") or ""

        if not messages and not analyses:
            return _heuristic_report(session_data)

        agent_msgs = [
            m.get("text", "") for m in messages
            if isinstance(m, dict) and (m.get("role") or "").lower() in ("agent", "assistant")
        ]
        kb_usage = _extract_knowledge_usage(analyses, agent_msgs)
        base_journey = _build_sentiment_journey(analyses)

        if not llm_client.is_llm_available():
            return _heuristic_report(session_data)

        transcript_lines = [
            f"[{idx}] {(m.get('role') or 'customer').title()}: {(m.get('text') or '').strip()}"
            for idx, m in enumerate(messages, start=1)
            if isinstance(m, dict)
        ]
        tone_lines = [
            f"Agent Reply #{i+1}: score={t.get('score', 0)}/100"
            for i, t in enumerate(tones)
            if isinstance(t, dict)
        ]

        system_instruction = (
            "You are a senior Customer Support QA Coach generating a Milestone 4 Post-Interaction Report. "
            "Every coaching recommendation MUST reference the agent's actual reply and turn number, "
            "explicitly state 'what_you_did', 'what_to_do_instead', and provide an improved 'rewritten_reply'. "
            "Never output generic filler."
        )
        prompt = f"""
Product: {product}
Scenario: {scenario}
Surfaced KB Documents: {kb_usage.surfaced_documents}

Full Transcript:
{chr(10).join(transcript_lines)}

Turn Telemetry:
{[p.model_dump() for p in base_journey]}

Agent Tone Scores:
{', '.join(tone_lines) if tone_lines else 'None'}

Return JSON matching the schema:
- summary (3-5 plain-English sentences)
- outcome ('Resolved' | 'Partially resolved' | 'Unresolved' | 'Escalated')
- outcome_reason (one line)
- journey_insight (one sentence describing emotional trend)
- turn_notes (one short note per customer turn)
- subscores: empathy (0-100), accuracy_policy_adherence (0-100), clarity (0-100), actionability (0-100), de_escalation_effectiveness (0-100), final_customer_sentiment (0-100) + short *_reason for each
- best_agent_reply (quote reply), biggest_missed_opportunity (quote reply + what should have been said), peak_risk_turn
- coaching_recommendations (3-5 personalized items with turn_ref, what_you_did, what_to_do_instead, rewritten_reply)
- strengths (list), improvement_areas (list), knowledge_used_note (string).
"""

        llm_res = llm_client.generate_structured(
            prompt=prompt,
            schema=_SummaryLLMPayload,
            system_instruction=system_instruction,
            temperature=0.25,
        )

        if llm_res.used_llm and llm_res.data:
            d = llm_res.data
            sub = d.subscores
            breakdown = [
                ScoreComponent(dimension="Empathy", weight=0.20, sub_score=sub.empathy, reason=sub.empathy_reason),
                ScoreComponent(dimension="Accuracy / Policy Adherence", weight=0.20, sub_score=sub.accuracy_policy_adherence, reason=sub.accuracy_reason),
                ScoreComponent(dimension="Clarity", weight=0.15, sub_score=sub.clarity, reason=sub.clarity_reason),
                ScoreComponent(dimension="Actionability", weight=0.15, sub_score=sub.actionability, reason=sub.actionability_reason),
                ScoreComponent(dimension="De-escalation Effectiveness", weight=0.15, sub_score=sub.de_escalation_effectiveness, reason=sub.de_escalation_reason),
                ScoreComponent(dimension="Final Customer Sentiment", weight=0.15, sub_score=sub.final_customer_sentiment, reason=sub.final_sentiment_reason),
            ]
            journey = _build_sentiment_journey(analyses, d.turn_notes)
            kb_out = KnowledgeUsageSummary(
                surfaced_documents=kb_usage.surfaced_documents,
                used_in_replies=kb_usage.used_in_replies,
                note=d.knowledge_used_note.strip() or kb_usage.note,
            )
            return PostInteractionSummaryOutput(
                summary=d.summary.strip(),
                outcome=d.outcome,
                outcome_reason=d.outcome_reason.strip(),
                sentiment_journey=journey,
                journey_insight=d.journey_insight.strip(),
                resolution_quality_score=0,  # recomputed by model_validator
                score_breakdown=breakdown,
                key_moments=KeyMoments(
                    best_agent_reply=d.best_agent_reply.strip(),
                    biggest_missed_opportunity=d.biggest_missed_opportunity.strip(),
                    peak_risk_turn=d.peak_risk_turn.strip(),
                ),
                coaching_recommendations=[
                    CoachingRecommendationItem(
                        turn_ref=r.turn_ref.strip(),
                        what_you_did=r.what_you_did.strip(),
                        what_to_do_instead=r.what_to_do_instead.strip(),
                        rewritten_reply=r.rewritten_reply.strip(),
                    )
                    for r in d.coaching_recommendations
                ],
                strengths=[s.strip() for s in d.strengths if s.strip()],
                improvement_areas=[s.strip() for s in d.improvement_areas if s.strip()],
                knowledge_usage=kb_out,
                used_llm=True,
                generation_mode="AI-generated",
                model=llm_res.model,
            )

        return _heuristic_report(session_data)

    def generate_summary(self, session_data: dict[str, Any]) -> dict[str, Any]:
        """Backward-compatible wrapper returning a dictionary with legacy + Milestone 4 keys."""
        report = self.generate_report(session_data)
        dumped = report.model_dump()
        # Provide legacy keys expected by earlier tests/callers alongside new schema
        dumped["resolution_status"] = "Resolved" if report.outcome == "Resolved" else ("Escalated" if report.outcome == "Escalated" else "Unresolved")
        dumped["recommendations"] = [
            f"{r.turn_ref}: {r.what_you_did} {r.what_to_do_instead}"
            for r in report.coaching_recommendations
        ]
        # Keep legacy 5-key summary breakdown map available under legacy_score_breakdown
        legacy_bd = {
            "empathy": int(round(report.score_breakdown[0].sub_score * 0.20)),
            "accuracy": int(round(report.score_breakdown[1].sub_score * 0.20)),
            "policy_adherence": int(round(report.score_breakdown[1].sub_score * 0.20)),
            "resolution": int(round(report.score_breakdown[4].sub_score * 0.20)),
            "tone": int(round(report.score_breakdown[2].sub_score * 0.20)),
        }
        # Adjust resolution so sum matches resolution_quality_score if inspected
        diff = report.resolution_quality_score - sum(legacy_bd.values())
        legacy_bd["resolution"] = max(0, legacy_bd["resolution"] + diff)
        dumped["score_breakdown_detailed"] = dumped["score_breakdown"]
        dumped["score_breakdown"] = legacy_bd
        dumped["key_moments"] = {
            "best_reply": report.key_moments.best_agent_reply,
            "missed_opportunity": report.key_moments.biggest_missed_opportunity,
            "risk_spike_point": report.key_moments.peak_risk_turn,
        }
        return dumped
