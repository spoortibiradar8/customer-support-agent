"""Tests for Altair v6 chart rendering and defensive UI wrappers in report.py."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

from frontend.views import report


def test_score_breakdown_chart_all_bands_no_exception() -> None:
    """Breakdown dataframe and Altair chart build & serialize cleanly for scores 90, 60, 20, and 0."""
    breakdown = [
        {"dimension": "Empathy", "weight": 0.25, "sub_score": 90, "reason": "Warm apology and validation"},
        {"dimension": "Accuracy / Policy Adherence", "weight": 0.25, "sub_score": 60, "reason": "Mostly accurate"},
        {"dimension": "Clarity", "weight": 0.25, "sub_score": 20, "reason": "Too vague"},
        {"dimension": "Actionability", "weight": 0.25, "sub_score": 0, "reason": "No concrete next step"},
    ]

    df_bd = report.build_score_breakdown_df(breakdown)
    assert list(df_bd["Score"]) == [90, 60, 20, 0]
    assert list(df_bd["Band"]) == ["Strong", "Fair", "Needs work", "Needs work"]

    chart = report.build_score_breakdown_chart(df_bd)
    spec = chart.to_dict()
    assert spec["mark"]["type"] == "bar"
    color_enc = spec["encoding"]["color"]
    assert color_enc["field"] == "Band"
    assert color_enc["scale"]["domain"] == ["Strong", "Fair", "Needs work"]
    assert color_enc["scale"]["range"] == ["#0E7A6D", "#B5541B", "#C2347A"]


def test_sentiment_journey_chart_builds_and_serializes() -> None:
    """Sentiment journey Altair layered chart builds and serializes cleanly with 70% threshold."""
    journey = [
        {"turn": 1, "emotion": "Neutral", "sentiment": "Neutral", "frustration": 22, "escalation_risk": 15, "note": "Opening"},
        {"turn": 2, "emotion": "Frustrated", "sentiment": "Negative", "frustration": 64, "escalation_risk": 70, "note": "Peak"},
        {"turn": 3, "emotion": "Satisfied", "sentiment": "Positive", "frustration": 16, "escalation_risk": 10, "note": "Resolved"},
    ]
    chart = report.build_sentiment_journey_chart(journey)
    spec = chart.to_dict()
    assert len(spec.get("layer", [])) == 3


def test_safe_chart_swallows_exception_and_uses_fallback(monkeypatch, caplog) -> None:
    """safe_chart logs exception, runs fallback or caption, and never raises."""
    captions: list[str] = []
    monkeypatch.setattr(report.st, "caption", lambda msg: captions.append(msg))

    def _boom() -> None:
        raise TypeError("broken altair condition")

    with caplog.at_level(logging.ERROR):
        ok = report.safe_chart(_boom, fallback_fn=None, label="test_chart")

    assert ok is False
    assert any("test_chart" in rec.message for rec in caplog.records)
    assert captions == ["Chart unavailable for this session."]

    fallback_called = MagicMock()
    ok2 = report.safe_chart(_boom, fallback_fn=fallback_called, label="test_chart_fb")
    assert ok2 is False
    fallback_called.assert_called_once()


def test_safe_section_swallows_exception(monkeypatch, caplog) -> None:
    """_safe_section catches section errors and renders an info notice without raising."""
    infos: list[str] = []
    monkeypatch.setattr(report.st, "info", lambda msg: infos.append(msg))

    def _bad_section() -> None:
        raise RuntimeError("section blew up")

    with caplog.at_level(logging.ERROR):
        report._safe_section("Quality score breakdown", _bad_section)

    assert len(infos) == 1
    assert "Quality score breakdown" in infos[0]
