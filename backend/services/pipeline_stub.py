"""Unified agent pipeline coordinator connecting all specialized agents with safe fallbacks."""

from __future__ import annotations

from typing import Any

from backend.agents.coaching_agent import CoachingResponseAgent
from backend.agents.escalation_agent import EscalationRiskMonitorAgent
from backend.agents.intent_sentiment_agent import IntentSentimentAgent
from backend.agents.knowledge_agent import KnowledgeRecommendationAgent, derive_recommendation_type
from backend.agents.simulator_agent import CustomerSimulatorAgent
from backend.agents.summary_agent import PostInteractionSummaryAgent
from backend.config import RAG_RELEVANCE_THRESHOLD
from backend.orchestrator.escalation_schemas import EscalationRiskRequest
from backend.orchestrator.knowledge_schemas import KnowledgeExecutionStatus, KnowledgeRecommendationRequest
from backend.services import rag_stub

_simulator_agent = CustomerSimulatorAgent()
_intent_sentiment_agent = IntentSentimentAgent()
_knowledge_agent = KnowledgeRecommendationAgent(min_score_threshold=RAG_RELEVANCE_THRESHOLD)
_coaching_agent = CoachingResponseAgent(min_policy_score=RAG_RELEVANCE_THRESHOLD)
_escalation_agent = EscalationRiskMonitorAgent()
_summary_agent = PostInteractionSummaryAgent()


def simulate_customer_detailed(
    cfg: dict[str, Any],
    turn: int,
    history: list[dict[str, Any]] | None = None,
    kb_context: list[dict[str, Any]] | str | None = None,
) -> dict[str, Any]:
    """Generate a simulated customer message and return full metadata (including used_llm)."""
    cfg_dict = cfg if isinstance(cfg, dict) else getattr(cfg, "__dict__", {})
    product = cfg_dict.get("product", "Acme Online Store")
    scenario = cfg_dict.get("scenario", "")
    persona = cfg_dict.get("customer_type") or cfg_dict.get("persona", "Calm")
    progression = cfg_dict.get("emotional_progression") or "stays_calm"
    max_turns = int(cfg_dict.get("max_turns") or 5)

    # Optionally supply brief KB context for realistic customer behavior
    if kb_context is None and scenario:
        try:
            kb_context = rag_stub.retrieve(scenario, k=2, product=product, min_score=RAG_RELEVANCE_THRESHOLD)
        except Exception:
            kb_context = []

    return _simulator_agent.generate_turn(
        product=product,
        scenario=scenario,
        persona=persona,
        emotional_progression=progression,
        turn=turn,
        max_turns=max_turns,
        history=history or [],
        kb_context=kb_context,
    )


def simulate_customer(
    cfg: dict[str, Any],
    turn: int,
    history: list[dict[str, Any]] | None = None,
    kb_context: list[dict[str, Any]] | str | None = None,
) -> str:
    """Return simulated customer message text (backward-compatible signature)."""
    res = simulate_customer_detailed(cfg, turn, history=history, kb_context=kb_context)
    return res["message"]


def analyze_turn(
    text: str,
    history: list[dict[str, Any]],
    cfg: dict[str, Any] | Any,
    last_tone_score: int | None = None,
) -> dict[str, Any]:
    """Run Intent & Sentiment, Knowledge Recommendation, Escalation Monitor, and Coaching Suggestion."""
    cfg_dict = cfg if isinstance(cfg, dict) else getattr(cfg, "__dict__", {})
    product = cfg_dict.get("product")
    persona = cfg_dict.get("customer_type") or cfg_dict.get("persona")

    # 1. Intent & Sentiment Analysis Agent (context-aware + consistency validated)
    intent_res = _intent_sentiment_agent.analyze(
        message=text,
        history=history,
        product=product,
        cfg=cfg_dict,
    )
    intent = intent_res["intent"]
    emotion = intent_res["emotion"]
    sentiment = intent_res["sentiment"]
    frustration = intent_res["frustration_score"]

    # 2. Knowledge Recommendation Agent (multi-turn query, product-scoped, thresholded >= 0.35)
    prior_history = history[:-1] if history and history[-1].get("text") == text else history
    kb_req = KnowledgeRecommendationRequest(
        message=text,
        intent=intent,
        product=product,
        history=prior_history,
        limit=3,
    )
    kb_resp = _knowledge_agent.recommend(kb_req)
    chunks = [p.model_dump() for p in kb_resp.passages]

    # 3. Escalation Risk Monitor Agent (fixed repeat-contact + quality + trend)
    n_cust = sum(
        1 for m in history
        if (m.get("role") if isinstance(m, dict) else getattr(m, "speaker", None)) in ("customer", "user")
    )
    esc_req = EscalationRiskRequest(
        message=text,
        history=prior_history,
        frustration_score=frustration,
        turn_count=max(1, n_cust),
        customer_type=persona,
        product=product,
        last_agent_tone_score=last_tone_score,
    )
    esc_response = _escalation_agent.analyze(esc_req)

    # 4. Coaching & Response Suggestion Agent (LLM grounded ONLY in valid chunks)
    sugg_res = _coaching_agent.suggest_response_detailed(
        customer_text=text,
        session=cfg_dict,
        history=history,
        intent=intent,
        emotion=emotion,
        escalation_response=esc_response,
        policy_chunks=chunks,
    )

    agent_statuses = {
        "intent": "LLM" if intent_res.get("used_llm") else "Fallback",
        "sentiment": "LLM" if intent_res.get("used_llm") else "Fallback",
        "knowledge": "Matched" if kb_resp.status == KnowledgeExecutionStatus.SUCCESS else "No match",
        "coaching": "LLM" if sugg_res.get("used_llm") else "Fallback",
        "escalation": "LLM" if esc_response.used_llm else "Fallback",
    }
    heuristic_mode = not (intent_res.get("used_llm") or sugg_res.get("used_llm"))

    return {
        "intent": intent,
        "secondary_intents": intent_res.get("secondary_intents", []),
        "emotion": emotion,
        "sentiment": sentiment,
        "frustration": frustration,
        "satisfaction_trend": intent_res.get("satisfaction_trend", "Stable"),
        "rationale": intent_res.get("rationale", ""),
        "risk": esc_response.risk_score,
        "risk_level": esc_response.risk_level.value,
        "risk_reason": "; ".join(esc_response.reasons) or "No strong escalation signals.",
        "strategy": esc_response.recommended_strategy,
        "interventions": esc_response.interventions,
        "warning_flags": esc_response.warning_flags,
        "flag_details": [f.model_dump() for f in esc_response.flag_details],
        "requires_supervisor": esc_response.requires_supervisor,
        "tier2_eligible": esc_response.tier2_eligible,
        "frustration_trend": esc_response.frustration_trend,
        "suggested_de_escalation_phrase": esc_response.suggested_de_escalation_phrase,
        "suggestion": sugg_res["reply"],
        "suggestion_citations": sugg_res["citations"],
        "grounded_in_kb": sugg_res["grounded_in_kb"],
        "kb_policy_note": sugg_res["kb_policy_note"],
        "kb_query": kb_resp.query,
        "chunks": chunks,
        "agent_statuses": agent_statuses,
        "heuristic_mode": heuristic_mode,
    }


def evaluate_agent_reply(
    text: str,
    customer_message: str | None = None,
    history: list[dict[str, Any]] | None = None,
    policies: list[dict[str, Any]] | None = None,
    product_name: str | None = None,
) -> dict[str, Any]:
    """Evaluate an agent reply across 8 coaching dimensions using CoachingResponseAgent."""
    return _coaching_agent.evaluate_reply(
        reply_text=text,
        customer_message=customer_message,
        history=history,
        policies=policies,
        product_name=product_name,
    )


def generate_report(session_data: dict[str, Any]) -> dict[str, Any]:
    """Generate a validated Milestone 4 Post-Interaction Summary report dictionary."""
    return _summary_agent.generate_report(session_data).model_dump()


def generate_session_summary(session_data: dict[str, Any]) -> dict[str, Any]:
    """Generate the Post-Interaction Summary report (backward-compatible alias)."""
    return generate_report(session_data)


SAMPLE_TRANSCRIPT = """Customer: Hi, my refund for order #4521 still hasn't arrived after 10 days.
Agent: Hello! I'm sorry about the delay. Let me check the status for you.
Customer: This is the third time I'm contacting you. It's ridiculous!
Agent: I understand your frustration. I can see the refund was initiated on the 3rd and is pending at the bank.
Customer: I don't care about the bank. I want my money back or I'll cancel my account.
Agent: I'm escalating this now and will email you a confirmation within 24 hours.
Customer: Okay, thanks. Please make sure it actually happens this time.
"""
