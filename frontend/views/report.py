"""Post-interaction coaching report with Altair visualizations, weighted score breakdown, and PDF/Markdown export."""

from __future__ import annotations

from datetime import datetime
import logging
from typing import Any, Callable

import altair as alt
import pandas as pd
import streamlit as st
from fpdf import FPDF

from backend.services import pipeline_stub as pipe
from backend.services import storage

logger = logging.getLogger(__name__)

OUTCOME_COLORS = {
    "Resolved": ("#DDF5F1", "#0E7A6D"),
    "Partially resolved": ("#FFE9DC", "#9C3E08"),
    "Unresolved": ("#F1F0F4", "#6B6475"),
    "Escalated": ("#FFF0F2", "#B42318"),
}

EMOTION_COLORS = {
    "Satisfied": ("#DDF5F1", "#0E7A6D"),
    "Calm": ("#ECE8FB", "#6D5BD0"),
    "Neutral": ("#F1F0F4", "#4B4D58"),
    "Confused": ("#FFF7E0", "#946200"),
    "Frustrated": ("#FFE9DC", "#9C3E08"),
    "Angry": ("#FFF0F2", "#B42318"),
}


def _format_date(ts_str: str | None) -> str:
    if not ts_str:
        return "—"
    try:
        dt = datetime.fromisoformat(str(ts_str))
        return dt.strftime("%d %b %Y, %H:%M")
    except Exception:
        return str(ts_str)[:16]


def _is_valid_m4_report(rep: Any) -> bool:
    """Check whether a cached report conforms to the Milestone 4 schema."""
    return (
        isinstance(rep, dict)
        and "outcome" in rep
        and isinstance(rep.get("score_breakdown"), list)
        and isinstance(rep.get("coaching_recommendations"), list)
        and isinstance(rep.get("knowledge_usage"), dict)
    )


def _build_markdown_report(session_data: dict[str, Any], report_data: dict[str, Any]) -> str:
    """Format the Milestone 4 Post-Interaction Report as clean Markdown."""
    sid = session_data.get("session_id") or "session"
    product = session_data.get("product") or "Support"
    mode = session_data.get("mode") or "Simulator"
    scenario = session_data.get("scenario") or "—"
    created = _format_date(session_data.get("created_at"))
    km = report_data.get("key_moments", {})
    ku = report_data.get("knowledge_usage", {})

    lines = [
        f"# Post-Interaction Coaching Report — {sid}",
        f"- **Product:** {product} | **Mode:** {mode} | **Date:** {created}",
        f"- **Scenario:** {scenario}",
        f"- **Outcome:** {report_data.get('outcome', 'Unresolved')} — {report_data.get('outcome_reason', '')}",
        f"- **Resolution Quality Score:** {report_data.get('resolution_quality_score', 0)}/100 ({report_data.get('generation_mode', 'Heuristic')})",
        "",
        "## Interaction Summary",
        report_data.get("summary", ""),
        "",
        "## Sentiment Journey",
        report_data.get("journey_insight", ""),
    ]
    for pt in report_data.get("sentiment_journey", []):
        lines.append(
            f"- Turn {pt['turn']}: {pt['emotion']} ({pt['sentiment']}) | Frustration: {pt['frustration']}% | Risk: {pt['escalation_risk']}% — {pt.get('note', '')}"
        )

    lines.extend(["", "## Score Breakdown (Weighted Total = 100)"])
    for c in report_data.get("score_breakdown", []):
        w_pct = int(round(c.get("weight", 0) * 100))
        lines.append(f"- **{c['dimension']}** ({w_pct}% weight): {c['sub_score']}/100 — {c['reason']}")

    lines.extend([
        "",
        "## Key Moments",
        f"- **Best Agent Reply:** {km.get('best_agent_reply', '—')}",
        f"- **Biggest Missed Opportunity:** {km.get('biggest_missed_opportunity', '—')}",
        f"- **Peak Escalation Risk Turn:** {km.get('peak_risk_turn', '—')}",
        "",
        "## Strengths",
    ])
    for s in report_data.get("strengths", []):
        lines.append(f"- {s}")

    lines.extend(["", "## Areas for Improvement"])
    for imp in report_data.get("improvement_areas", []):
        lines.append(f"- {imp}")

    lines.extend(["", "## Personalized Coaching Recommendations"])
    for rec in report_data.get("coaching_recommendations", []):
        lines.append(f"- **{rec['turn_ref']}**")
        lines.append(f"  - *What you did:* {rec['what_you_did']}")
        lines.append(f"  - *What to do instead:* {rec['what_to_do_instead']}")
        lines.append(f"  - *Example rewrite:* \"{rec['rewritten_reply']}\"")

    lines.extend([
        "",
        "## Knowledge Base Usage",
        f"- **Surfaced documents:** {', '.join(ku.get('surfaced_documents', [])) or 'None'}",
        f"- **Used in replies:** {'Yes' if ku.get('used_in_replies') else 'No'}",
        f"- **Notes:** {ku.get('note', '')}",
        "",
        "## Full Transcript",
    ])
    for m in session_data.get("messages") or []:
        role = str(m.get("role", "customer")).title()
        lines.append(f"- **{role}:** {m.get('text', '')}")

    return "\n".join(lines)


def _safe_latin1(text: str) -> str:
    return (
        (text or "")
        .replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .encode("latin-1", "replace")
        .decode("latin-1")
    )


def _build_pdf_report(markdown_text: str) -> bytes:
    """Render the coaching report to a clean PDF using fpdf2."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    usable_w = max(40.0, float(pdf.epw))

    for raw_line in markdown_text.splitlines():
        line = _safe_latin1(raw_line.strip())
        if not line:
            pdf.ln(3)
            continue
        pdf.set_x(pdf.l_margin)
        if line.startswith("# "):
            pdf.set_font("Helvetica", style="B", size=14)
            pdf.multi_cell(usable_w, 7, line[2:], wrapmode="CHAR")
            pdf.set_font("Helvetica", size=10)
            pdf.ln(1)
        elif line.startswith("## "):
            pdf.ln(2)
            pdf.set_font("Helvetica", style="B", size=11)
            pdf.multi_cell(usable_w, 6, line[3:], wrapmode="CHAR")
            pdf.set_font("Helvetica", size=10)
        else:
            clean_line = line.replace("**", "").replace("*", "")
            pdf.multi_cell(usable_w, 5, clean_line, wrapmode="CHAR")

    return bytes(pdf.output())


BAND_ORDER = ["Strong", "Fair", "Needs work"]
BAND_COLORS = ["#0E7A6D", "#B5541B", "#C2347A"]


def safe_chart(
    render_fn: Callable[[], Any],
    fallback_fn: Callable[[], Any] | None = None,
    label: str = "chart",
) -> bool:
    """Execute a chart render function inside try/except without surfacing tracebacks to the UI."""
    try:
        render_fn()
        return True
    except Exception:
        logger.exception("Chart render failed for %s", label)
        if fallback_fn is not None:
            try:
                fallback_fn()
                return False
            except Exception:
                logger.exception("Chart fallback render failed for %s", label)
        st.caption("Chart unavailable for this session.")
        return False


def _safe_section(section_name: str, render_fn: Callable[[], Any]) -> None:
    """Render a report body section safely so one failing section never breaks the rest."""
    try:
        render_fn()
    except Exception:
        logger.exception("Report section failed: %s", section_name)
        st.info(f"{section_name} could not be displayed for this session.")


def _score_band(score: int | float) -> str:
    """Map a 0-100 sub-score to its display band label."""
    if score >= 70:
        return "Strong"
    if score >= 45:
        return "Fair"
    return "Needs work"


def build_sentiment_journey_chart(journey: list[dict[str, Any]]) -> alt.LayerChart:
    """Build the Altair Sentiment Journey line chart with emotion labels and 70% threshold line."""
    df_wide = pd.DataFrame(journey)
    df_long = df_wide.melt(
        id_vars=["turn", "emotion", "sentiment", "note"],
        value_vars=["frustration", "escalation_risk"],
        var_name="metric",
        value_name="score",
    )
    df_long["metric"] = df_long["metric"].map({
        "frustration": "Frustration %",
        "escalation_risk": "Escalation Risk %",
    })

    lines = (
        alt.Chart(df_long)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("turn:O", title="Customer Turn"),
            y=alt.Y("score:Q", title="Percentage (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color(
                "metric:N",
                scale=alt.Scale(domain=["Frustration %", "Escalation Risk %"], range=["#6D5BD0", "#C2347A"]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["turn:O", "metric:N", "score:Q", "emotion:N", "sentiment:N", "note:N"],
        )
    )

    labels = (
        alt.Chart(df_wide)
        .mark_text(dy=-12, fontSize=11, fontWeight="bold", color="#2B2433")
        .encode(
            x=alt.X("turn:O"),
            y=alt.Y("frustration:Q"),
            text="emotion:N",
        )
    )

    threshold = (
        alt.Chart(pd.DataFrame({"y": [70], "label": ["High-Risk Threshold (70%)"]}))
        .mark_rule(color="#D92D20", strokeDash=[6, 4], strokeWidth=1.5)
        .encode(y="y:Q", tooltip="label:N")
    )

    return (lines + labels + threshold).properties(height=270)


def _render_sentiment_journey_chart(journey: list[dict[str, Any]]) -> None:
    """Render Altair line chart safely with a plain line_chart fallback."""
    def _render_alt() -> None:
        st.altair_chart(build_sentiment_journey_chart(journey), use_container_width=True)

    def _fallback() -> None:
        df_fb = pd.DataFrame(journey).set_index("turn")[["frustration", "escalation_risk"]]
        st.line_chart(df_fb)

    safe_chart(_render_alt, fallback_fn=_fallback, label="sentiment_journey_chart")


def build_score_breakdown_df(breakdown: list[dict[str, Any]]) -> pd.DataFrame:
    """Build the dataframe for the quality score breakdown horizontal bar chart."""
    rows = []
    for c in breakdown:
        score = int(c["sub_score"])
        rows.append({
            "Dimension": f"{c['dimension']} ({int(round(c['weight']*100))}%)",
            "Score": score,
            "Weighted Pts": round(score * c["weight"], 1),
            "Band": _score_band(score),
            "Reason": c["reason"],
        })
    return pd.DataFrame(rows)


def build_score_breakdown_chart(df_bd: pd.DataFrame) -> alt.Chart:
    """Build the horizontal score breakdown Altair chart without nested conditions."""
    return (
        alt.Chart(df_bd)
        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
        .encode(
            x=alt.X("Score:Q", title="Sub-score (0–100)", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("Dimension:N", sort=None, title=None),
            color=alt.Color(
                "Band:N",
                scale=alt.Scale(domain=BAND_ORDER, range=BAND_COLORS),
                legend=alt.Legend(title=None),
            ),
            tooltip=["Dimension:N", "Score:Q", "Weighted Pts:Q", "Band:N", "Reason:N"],
        )
        .properties(height=230)
    )


def _render_score_breakdown_chart(breakdown: list[dict[str, Any]]) -> None:
    """Render horizontal bar chart of the 6 quality score dimensions safely."""
    df_bd = build_score_breakdown_df(breakdown)

    def _render_alt() -> None:
        st.altair_chart(build_score_breakdown_chart(df_bd), use_container_width=True)

    def _fallback() -> None:
        st.bar_chart(df_bd.set_index("Dimension")[["Score"]])

    safe_chart(_render_alt, fallback_fn=_fallback, label="score_breakdown_chart")


def render() -> None:
    """Render the Milestone 4 Post-Interaction Report using persisted or newly generated summary output."""
    session = st.session_state
    sid = getattr(session, "sid", None) or session.get("sid") or "session"
    saved_disk = storage.load(sid) or {}
    config = getattr(session, "config", None) or {}

    messages = list(getattr(session, "messages", []) or saved_disk.get("messages") or [])
    analyses = list(getattr(session, "analyses", []) or saved_disk.get("analyses") or [])
    tone = list(getattr(session, "tone", []) or saved_disk.get("tone") or [])

    session_data = {
        "session_id": sid,
        "mode": config.get("mode") or saved_disk.get("mode", "Simulator"),
        "product": config.get("product") or saved_disk.get("product", "Acme Online Store"),
        "scenario": config.get("scenario") or saved_disk.get("scenario", ""),
        "created_at": saved_disk.get("created_at", ""),
        "messages": messages,
        "analyses": analyses,
        "tone": tone,
    }

    # Check if saved report exists (reuse on reopen unless user clicks Regenerate)
    existing_report = getattr(session, "report", None) or session.get("report") or saved_disk.get("report")
    force_regen = st.session_state.pop("force_regen_report", False)

    if not _is_valid_m4_report(existing_report) or force_regen:
        with st.spinner("Generating post-interaction coaching report..."):
            report_data = pipe.generate_report(session_data)
            session.report = report_data
            session["report"] = report_data
            to_save = dict(saved_disk) if saved_disk else dict(session_data)
            to_save.update({
                "session_id": sid,
                "mode": session_data["mode"],
                "product": session_data["product"],
                "scenario": session_data["scenario"],
                "status": "completed",
                "messages": messages,
                "analyses": analyses,
                "tone": tone,
                "report": report_data,
            })
            storage.save(to_save)
    else:
        report_data = existing_report

    # Header with outcome badge, AI/Heuristic badge, and Regenerate button
    outcome = report_data.get("outcome", "Unresolved")
    out_bg, out_fg = OUTCOME_COLORS.get(outcome, ("#F1F0F4", "#4B4D58"))
    gen_mode = report_data.get("generation_mode", "AI-generated" if report_data.get("used_llm") else "Heuristic")
    gen_bg, gen_fg = ("#DDF5F1", "#0E7A6D") if gen_mode == "AI-generated" else ("#FFE9DC", "#9C3E08")

    col_h1, col_h2 = st.columns([5, 1.3], gap="small")
    with col_h1:
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">'
            f'<h1 style="margin:0;">Post-Interaction Report</h1>'
            f'<span style="background:{out_bg};color:{out_fg};font-size:0.8rem;font-weight:700;padding:3px 10px;border-radius:12px;">{outcome}</span>'
            f'<span style="background:{gen_bg};color:{gen_fg};font-size:0.75rem;font-weight:600;padding:3px 9px;border-radius:12px;">{gen_mode}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        cust_turns_cnt = sum(1 for m in messages if (m.get("role") or "").lower() in ("customer", "user"))
        st.caption(
            f"Session `{sid}` · Mode: **{session_data['mode']}** · Product: **{session_data['product']}** · "
            f"Date: {_format_date(session_data['created_at'])} · Turns: **{cust_turns_cnt}**"
        )
        if session_data["scenario"]:
            st.caption(f"Scenario: *{session_data['scenario']}*")

    with col_h2:
        if st.button("🔄 Regenerate", use_container_width=True, key="btn_regenerate_report"):
            st.session_state["force_regen_report"] = True
            st.rerun()

    st.caption(f"**Outcome reason:** {report_data.get('outcome_reason', '')}")

    # Friendly empty/short session notice
    if not messages and not analyses:
        st.info("This session has no conversation messages yet. Return to the Console to exchange messages and generate full metrics.")
    else:
        quality = report_data.get("resolution_quality_score", 0)
        peak_risk = max((int(item.get("risk", 0)) for item in analyses), default=0)
        avg_tone = int(round(sum(t.get("score", 0) for t in tone) / len(tone))) if tone else 0
        final_sent = (
            f"{analyses[-1].get('emotion', 'Neutral')} ({analyses[-1].get('sentiment', 'Neutral')})"
            if analyses else "—"
        )
        total_turns = len(analyses) or sum(1 for m in messages if (m.get("role") or "").lower() in ("customer", "user"))

        # 1. Metric Cards
        def _sec_metrics() -> None:
            with st.container(border=True):
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Resolution quality", f"{quality}/100")
                c2.metric("Peak escalation risk", f"{peak_risk}%")
                c3.metric("Avg tone score", f"{avg_tone}/100" if tone else "—")
                c4.metric("Final sentiment", final_sent)
                c5.metric("Customer turns", total_turns)

        _safe_section("Key metrics", _sec_metrics)
        st.write("")

        # 2. Sentiment Journey Chart & Emotion Timeline Strip
        def _sec_journey() -> None:
            journey = report_data.get("sentiment_journey", [])
            with st.container(border=True):
                st.markdown('<p class="section-heading">Sentiment Journey</p>', unsafe_allow_html=True)
                st.caption(report_data.get("journey_insight", ""))
                if journey:
                    _render_sentiment_journey_chart(journey)
                    chips = []
                    for pt in journey:
                        ebg, efg = EMOTION_COLORS.get(pt.get("emotion", "Neutral"), ("#F1F0F4", "#4B4D58"))
                        chips.append(
                            f'<span style="display:inline-block;background:{ebg};color:{efg};padding:3px 9px;'
                            f'border-radius:10px;font-size:0.78rem;font-weight:600;margin:2px 4px 2px 0;">'
                            f'T{pt["turn"]}: {pt["emotion"]} ({pt["frustration"]}% / {pt["escalation_risk"]}%)</span>'
                        )
                    st.markdown(" ".join(chips), unsafe_allow_html=True)
                else:
                    st.caption("No customer turn telemetry recorded.")

        _safe_section("Sentiment journey", _sec_journey)
        st.write("")

        # 3. Summary, Key Moments & Score Breakdown Bar Chart
        col_sum, col_bd = st.columns([1.15, 1], gap="medium")

        with col_sum:
            def _sec_summary() -> None:
                with st.container(border=True):
                    st.markdown('<p class="section-heading">Interaction Summary & Key Moments</p>', unsafe_allow_html=True)
                    st.write(report_data.get("summary", ""))
                    km = report_data.get("key_moments", {})
                    st.markdown(f"- **Best agent reply:** {km.get('best_agent_reply', '—')}")
                    st.markdown(f"- **Biggest missed opportunity:** {km.get('biggest_missed_opportunity', '—')}")
                    st.markdown(f"- **Peak escalation risk turn:** {km.get('peak_risk_turn', '—')}")

                    ku = report_data.get("knowledge_usage", {})
                    docs_str = ", ".join(ku.get("surfaced_documents", [])) or "None"
                    st.markdown(f"- **Knowledge usage:** {docs_str} — {ku.get('note', '')}")

            _safe_section("Interaction summary & key moments", _sec_summary)

        with col_bd:
            def _sec_breakdown() -> None:
                with st.container(border=True):
                    st.markdown(f'<p class="section-heading">Quality Score Breakdown ({quality}/100)</p>', unsafe_allow_html=True)
                    breakdown = report_data.get("score_breakdown", [])
                    if breakdown:
                        _render_score_breakdown_chart(breakdown)
                        with st.expander("Dimension weights & reasons", expanded=False):
                            for c in breakdown:
                                st.caption(
                                    f"**{c['dimension']}** ({int(round(c['weight']*100))}%): "
                                    f"**{c['sub_score']}/100** — {c['reason']}"
                                )

            _safe_section("Quality score breakdown", _sec_breakdown)

        st.write("")

        # 4. Strengths, Improvement Areas & Personalized Recommendations
        col_st, col_im = st.columns(2, gap="medium")
        with col_st:
            def _sec_strengths() -> None:
                with st.container(border=True):
                    st.markdown('<p class="section-heading">Strengths</p>', unsafe_allow_html=True)
                    for s in report_data.get("strengths", []):
                        st.markdown(f"- ✅ {s}")

            _safe_section("Strengths", _sec_strengths)

        with col_im:
            def _sec_improvements() -> None:
                with st.container(border=True):
                    st.markdown('<p class="section-heading">Areas to Improve</p>', unsafe_allow_html=True)
                    for imp in report_data.get("improvement_areas", []):
                        st.markdown(f"- 🔧 {imp}")

            _safe_section("Areas to improve", _sec_improvements)

        st.write("")

        def _sec_recommendations() -> None:
            with st.container(border=True):
                st.markdown('<p class="section-heading">Personalized Coaching Recommendations</p>', unsafe_allow_html=True)
                for idx, rec in enumerate(report_data.get("coaching_recommendations", []), start=1):
                    st.markdown(f"**{idx}. {rec.get('turn_ref', f'Item {idx}')}**")
                    st.markdown(f"- **What you did:** {rec.get('what_you_did', '')}")
                    st.markdown(f"- **What to do instead:** {rec.get('what_to_do_instead', '')}")
                    st.info(f"**Example rewrite:** \"{rec.get('rewritten_reply', '')}\"")

        _safe_section("Coaching recommendations", _sec_recommendations)

        # 5. Annotated Full Transcript Expander
        def _sec_transcript() -> None:
            with st.expander("Full transcript (annotated)", expanded=False):
                cust_idx = 0
                agent_idx = 0
                for m in messages:
                    role = (m.get("role") or "customer").lower()
                    txt = m.get("text", "")
                    if role in ("customer", "user"):
                        if cust_idx < len(analyses):
                            a = analyses[cust_idx]
                            tag = f"`{a.get('emotion', 'Neutral')} · {a.get('frustration', 0)}% frust · {a.get('risk', 0)}% risk`"
                        else:
                            tag = ""
                        cust_idx += 1
                        st.markdown(f"**Customer #{cust_idx}** {tag}: {txt}")
                    else:
                        if agent_idx < len(tone):
                            t_sc = tone[agent_idx].get("score", 0)
                            tag = f"`Tone {t_sc}/100`"
                        else:
                            tag = ""
                        agent_idx += 1
                        st.markdown(f"**Agent #{agent_idx}** {tag}: {txt}")

        _safe_section("Full transcript", _sec_transcript)

        # 6. Download Buttons (Markdown & PDF)
        def _sec_downloads() -> None:
            md_report = _build_markdown_report(session_data, report_data)
            pdf_bytes = _build_pdf_report(md_report)
            col_dl_md, col_dl_pdf = st.columns(2, gap="small")
            with col_dl_md:
                st.download_button(
                    "Download report (Markdown)",
                    data=md_report,
                    file_name=f"{sid}_report.md",
                    mime="text/markdown",
                    use_container_width=True,
                    key="btn_dl_report_md",
                )
            with col_dl_pdf:
                st.download_button(
                    "Download report (PDF)",
                    data=pdf_bytes,
                    file_name=f"{sid}_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    key="btn_dl_report_pdf",
                )

        _safe_section("Report downloads", _sec_downloads)

    st.write("")

    col_rep_new, col_rep_back = st.columns(2)
    with col_rep_new:
        if st.button("Start new session", type="primary", use_container_width=True, key="btn_report_start_new"):
            session.view = "setup"
            session["view"] = "setup"
            st.session_state["view"] = "setup"
            session.sid = None
            st.query_params.clear()
            if "page_dashboard" in st.session_state:
                st.switch_page(st.session_state["page_dashboard"])
            else:
                st.rerun()
    with col_rep_back:
        if st.button("Return to Console", use_container_width=True, key="btn_report_return_console"):
            session.view = "console"
            session["view"] = "console"
            st.session_state["view"] = "console"
            st.rerun()
