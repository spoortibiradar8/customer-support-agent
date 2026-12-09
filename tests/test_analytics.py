"""Tests for Milestone 4 Cross-Session Analytics module."""

from __future__ import annotations

import json

from backend.services import analytics


def _write_session(path, sid: str, mode: str, product: str, created_at: str, intent: str, risk: int, frust: int, tone_score: int, flags: list[str], chunks: list[dict], res_score: int):
    payload = {
        "session_id": sid,
        "mode": mode,
        "product": product,
        "scenario": f"Scenario for {sid}",
        "created_at": created_at,
        "messages": [
            {"role": "customer", "text": f"Help with {intent}"},
            {"role": "agent", "text": "I'm sorry for the trouble, let me check that."},
        ],
        "analyses": [
            {
                "intent": intent,
                "emotion": "Frustrated" if frust >= 50 else "Calm",
                "sentiment": "Negative" if frust >= 50 else "Neutral",
                "frustration": frust,
                "risk": risk,
                "warning_flags": flags,
                "flag_details": [{"code": f, "matched_cues": ["refund"]} for f in flags],
                "requires_supervisor": risk >= 70,
                "chunks": chunks,
            }
        ],
        "tone": [
            {
                "score": tone_score,
                "notes": [
                    f"Empathy ({15 if tone_score >= 80 else 0}/15): ...",
                    "Tone (10/10): ...",
                    "Clarity (15/15): ...",
                    "Actionability (15/15): ...",
                ],
            }
        ],
        "report": {"resolution_quality_score": res_score, "outcome": "Resolved" if res_score >= 75 else "Unresolved"},
    }
    (path / f"{sid}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_analytics_empty_corrupted_and_test_files(tmp_path):
    # Empty directory
    empty = analytics.compute_analytics(tmp_path, indexed_documents=["doc1.pdf", "doc2.pdf"])
    assert empty["total_sessions"] == 0
    assert empty["documents_never_surfaced"] == ["doc1.pdf", "doc2.pdf"]

    # Corrupted JSON, empty JSON, and test-* files should all be skipped safely
    (tmp_path / "corrupted.json").write_text("{invalid json", encoding="utf-8")
    (tmp_path / "sess-empty.json").write_text(json.dumps({"session_id": "sess-empty", "messages": []}), encoding="utf-8")
    _write_session(
        tmp_path, "test-rep", "Replay", "TestProd", "2026-12-01T10:00:00+05:30",
        "Refund / billing", 80, 70, 50, ["CHURN_THREAT"], [], 50,
    )

    res = analytics.compute_analytics(tmp_path, indexed_documents=["doc1.pdf"])
    assert res["total_sessions"] == 0


def test_analytics_aggregation_filters_trends_and_gaps(tmp_path):
    # Create 10 chronological sessions (5 older lower-scoring, 5 newer higher-scoring)
    for i in range(10):
        is_recent = i >= 5
        _write_session(
            tmp_path,
            sid=f"sess-0{i}",
            mode="Simulator" if i % 2 == 0 else "Manual",
            product="Acme Online Store" if i < 7 else "NovaCart Laptop",
            created_at=f"2026-12-{i+1:02d}T12:00:00+05:30",
            intent="Refund / billing" if i < 6 else "Technical issue",
            risk=78 if i in (0, 1, 2) else 28,
            frust=65 if i < 5 else 25,
            tone_score=65 if not is_recent else 90,
            flags=["CHURN_THREAT"] if i in (0, 1) else (["FINANCIAL_FRAUD_DISPUTE"] if i == 2 else []),
            chunks=[] if i == 8 else [{"doc_name": "returns_and_refunds.pdf", "score": 0.65}],
            res_score=60 if not is_recent else 88,
        )

    agg = analytics.compute_analytics(
        tmp_path,
        indexed_documents=["returns_and_refunds.pdf", "shipping_and_delivery.pdf"],
    )
    assert agg["total_sessions"] == 10
    assert agg["escalated_count"] == 3
    assert agg["escalation_rate"] == 30.0
    assert agg["avg_resolution_score"] == 74.0
    assert agg["top_flags"][0]["flag"] == "CHURN_THREAT"
    assert len(agg["knowledge_gaps"]) == 1
    assert agg["knowledge_gaps_by_intent"][0]["intent"] == "Technical issue"
    assert agg["documents_never_surfaced"] == ["shipping_and_delivery.pdf"]

    # Improvement deltas: last 5 vs previous 5
    imp = agg["improvement"]
    assert imp["has_comparison"] is True
    assert imp["resolution_delta"] == 28.0
    assert imp["tone_delta"] == 25.0
    assert imp["risk_delta"] == -30.0
    assert len(imp["insights"]) >= 2

    # Per-dimension tone averages parsed from notes
    dim_names = {d["dimension"] for d in agg["dimension_averages"]}
    assert "Empathy" in dim_names

    # Filtering by product and mode
    nova = analytics.compute_analytics(tmp_path, product_filter="NovaCart Laptop")
    assert nova["total_sessions"] == 3
    sim_only = analytics.compute_analytics(tmp_path, mode_filter="Simulator")
    assert sim_only["total_sessions"] == 5
    date_filtered = analytics.compute_analytics(tmp_path, start_date="2026-12-06", end_date="2026-12-10")
    assert date_filtered["total_sessions"] == 5


def test_generate_demo_sessions(tmp_path):
    created = analytics.generate_demo_sessions(sessions_dir=tmp_path, count=8)
    assert len(created) == 8
    agg = analytics.compute_analytics(tmp_path)
    assert agg["total_sessions"] == 8
    assert agg["improvement"]["has_comparison"] is True
