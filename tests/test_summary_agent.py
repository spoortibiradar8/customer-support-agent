"""Tests for Milestone 4 Post-Interaction Summary Agent & Report Schema."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from backend.agents.summary_agent import PostInteractionSummaryAgent
from backend.orchestrator.summary_schemas import PostInteractionSummaryOutput
from backend.services import pipeline_stub


def _sample_session() -> dict:
    return {
        "session_id": "sess-m4sum1",
        "mode": "Simulator",
        "product": "Acme Online Store",
        "scenario": "Customer was charged twice for order #4821 and wants the duplicate payment refunded.",
        "messages": [
            {"role": "customer", "text": "Hi, I noticed I was charged twice for order #4821."},
            {"role": "agent", "text": "I'm very sorry about that! Let me verify order #4821 and initiate your refund right now."},
            {"role": "customer", "text": "Thank you, how many business days will the refund take?"},
            {"role": "agent", "text": "Refunds go back to your original payment method within 5 to 7 business days."},
        ],
        "analyses": [
            {
                "intent": "Refund / billing",
                "emotion": "Frustrated",
                "sentiment": "Negative",
                "frustration": 58,
                "risk": 52,
                "warning_flags": ["FINANCIAL_FRAUD_DISPUTE"],
                "requires_supervisor": False,
                "chunks": [{"doc_name": "returns_and_refunds.pdf", "text": "Refunds go back to the original payment method within 5 to 7 business days."}],
            },
            {
                "intent": "Refund / billing",
                "emotion": "Satisfied",
                "sentiment": "Positive",
                "frustration": 12,
                "risk": 10,
                "warning_flags": [],
                "requires_supervisor": False,
                "chunks": [{"doc_name": "returns_and_refunds.pdf", "text": "Refunds go back to the original payment method within 5 to 7 business days."}],
            },
        ],
        "tone": [
            {
                "score": 92,
                "notes": [
                    "Empathy (15/15): Good.",
                    "Tone (10/10): Calm.",
                    "Clarity (15/15): Clear.",
                    "Accuracy (15/15): Verified.",
                    "Actionability (15/15): Clear next step.",
                ],
            },
            {
                "score": 95,
                "notes": [
                    "Empathy (15/15): Good.",
                    "Tone (10/10): Calm.",
                    "Clarity (15/15): Clear.",
                    "Accuracy (15/15): Verified.",
                    "Actionability (15/15): Clear next step.",
                ],
            },
        ],
    }


def test_summary_agent_schema_and_weighted_score():
    agent = PostInteractionSummaryAgent()
    with patch("backend.services.llm_client.get_api_key", return_value=""):
        report = agent.generate_report(_sample_session())

    assert isinstance(report, PostInteractionSummaryOutput)
    assert report.generation_mode == "Heuristic"
    assert report.used_llm is False
    assert report.outcome in ("Resolved", "Partially resolved", "Unresolved", "Escalated")
    assert len(report.score_breakdown) == 6
    assert abs(sum(c.weight for c in report.score_breakdown) - 1.0) < 1e-6

    expected_total = int(round(sum(c.sub_score * c.weight for c in report.score_breakdown)))
    assert report.resolution_quality_score == expected_total
    assert len(report.sentiment_journey) == 2
    assert len(report.coaching_recommendations) >= 2
    assert "returns_and_refunds.pdf" in report.knowledge_usage.surfaced_documents

    # Recommendations reference actual agent turns/replies
    all_recs_text = " ".join(
        f"{r.turn_ref} {r.what_you_did} {r.what_to_do_instead}"
        for r in report.coaching_recommendations
    ).lower()
    assert "#4821" in all_recs_text or "refund" in all_recs_text


def test_summary_agent_edge_cases():
    agent = PostInteractionSummaryAgent()
    with patch("backend.services.llm_client.get_api_key", return_value=""):
        # 1. Completely empty session
        empty_rep = agent.generate_report({"session_id": "sess-empty", "product": "Acme", "messages": [], "analyses": [], "tone": []})
        assert empty_rep.outcome == "Unresolved"
        assert empty_rep.resolution_quality_score == 0
        assert len(empty_rep.score_breakdown) == 6

        # 2. 1 customer turn, zero agent replies, empty KB
        one_turn = agent.generate_report({
            "session_id": "sess-1turn",
            "mode": "Manual",
            "product": "Acme",
            "messages": [{"role": "customer", "text": "Where is my order?"}],
            "analyses": [{"intent": "Delivery / order", "emotion": "Neutral", "sentiment": "Neutral", "frustration": 35, "risk": 25, "chunks": []}],
            "tone": [],
        })
        assert one_turn.outcome == "Unresolved"
        assert len(one_turn.sentiment_journey) == 1
        assert one_turn.knowledge_usage.surfaced_documents == []

        # 3. Replay session via pipeline_stub.generate_report
        replay_dict = pipeline_stub.generate_report({
            "session_id": "sess-rep1",
            "mode": "Replay",
            "product": "Acme",
            "messages": [
                {"role": "customer", "text": "My password reset link expired."},
                {"role": "agent", "text": "I can help with that. Reset links are valid for 30 minutes; please request a new one."},
            ],
            "analyses": [{"intent": "Account access", "emotion": "Confused", "sentiment": "Neutral", "frustration": 30, "risk": 20, "chunks": []}],
            "tone": [{"score": 85, "notes": ["Empathy (15/15)"]}],
        })
        assert replay_dict["outcome"] in ("Resolved", "Partially resolved", "Unresolved", "Escalated")
        assert 0 <= replay_dict["resolution_quality_score"] <= 100


def test_summary_agent_mocked_llm_and_bad_json_fallback():
    agent = PostInteractionSummaryAgent()
    valid_llm_json = json.dumps({
        "summary": "The customer reported a duplicate charge on order #4821. The agent apologized immediately, verified the order, and issued a refund within 5-7 business days. Customer ended satisfied.",
        "outcome": "Resolved",
        "outcome_reason": "Duplicate charge refunded with clear timeline.",
        "journey_insight": "Customer started Frustrated on turn 1 and ended Satisfied on turn 2.",
        "turn_notes": ["Reported duplicate charge", "Confirmed satisfaction with timeline"],
        "subscores": {
            "empathy": 95,
            "empathy_reason": "Warm apology on turn 1.",
            "accuracy_policy_adherence": 90,
            "accuracy_reason": "Quoted exact 5-7 business day policy.",
            "clarity": 90,
            "clarity_reason": "Concise replies.",
            "actionability": 95,
            "actionability_reason": "Initiated refund immediately.",
            "de_escalation_effectiveness": 92,
            "de_escalation_reason": "Frustration dropped from 58% to 12%.",
            "final_customer_sentiment": 90,
            "final_sentiment_reason": "Ended Satisfied.",
        },
        "best_agent_reply": "Turn 1: \"I'm very sorry about that! Let me verify order #4821...\"",
        "biggest_missed_opportunity": "Could have sent email confirmation reference proactively.",
        "peak_risk_turn": "Turn 1 (52% risk)",
        "coaching_recommendations": [
            {
                "turn_ref": "Agent Reply #1",
                "what_you_did": "Apologized and started verifying #4821.",
                "what_to_do_instead": "Also state the exact 5-7 business day refund timeline right away.",
                "rewritten_reply": "I'm very sorry about the duplicate charge on #4821—I'm issuing the refund now, and it will appear in 5–7 business days.",
            },
            {
                "turn_ref": "Agent Reply #2",
                "what_you_did": "Provided accurate 5-7 business day timeline.",
                "what_to_do_instead": "Confirm an email receipt will follow.",
                "rewritten_reply": "Refunds arrive within 5 to 7 business days, and I've emailed your confirmation receipt.",
            },
        ],
        "strengths": ["Strong empathy and policy accuracy"],
        "improvement_areas": ["Proactive confirmation receipt mention"],
        "knowledge_used_note": "Used returns_and_refunds.pdf accurately.",
    })

    with patch("backend.services.llm_client.get_api_key", return_value="fake-key"), \
         patch("backend.services.llm_client._call_gemini_api", return_value=valid_llm_json):
        res_llm = agent.generate_report(_sample_session())
    assert res_llm.used_llm is True
    assert res_llm.generation_mode == "AI-generated"
    assert res_llm.outcome == "Resolved"
    expected = int(round(sum(c.sub_score * c.weight for c in res_llm.score_breakdown)))
    assert res_llm.resolution_quality_score == expected

    # Bad JSON from LLM must fall back safely to Heuristic mode without crashing
    with patch("backend.services.llm_client.get_api_key", return_value="fake-key"), \
         patch("backend.services.llm_client._call_gemini_api", return_value="{bad json!!!"):
        res_fallback = agent.generate_report(_sample_session())
    assert res_fallback.used_llm is False
    assert res_fallback.generation_mode == "Heuristic"
    assert 0 <= res_fallback.resolution_quality_score <= 100
