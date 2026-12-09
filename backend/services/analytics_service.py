"""Compatibility wrapper re-exporting cross-session analytics functions."""

from backend.services.analytics import compute_analytics, generate_demo_sessions

__all__ = ["compute_analytics", "generate_demo_sessions"]
