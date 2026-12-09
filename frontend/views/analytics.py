"""Cross-session Performance Analytics view (Milestone 4)."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from backend.services import analytics
from frontend.views.report import safe_chart


def render() -> None:
    """Render the cross-session Performance Analytics dashboard with filters, Altair charts, and demo generator."""
    st.markdown('<div style="height: 12px;"></div>', unsafe_allow_html=True)

    col_hdr, col_demo = st.columns([4, 1.4], gap="small")
    with col_hdr:
        st.markdown("<h1>Performance Analytics</h1>", unsafe_allow_html=True)
        st.markdown(
            '<p class="page-subtitle">'
            "Cross-session resolution trends, tone breakdown, escalation hotspots, intent distribution, and knowledge gaps."
            "</p>",
            unsafe_allow_html=True,
        )
    with col_demo:
        st.write("")
        if st.button("✨ Generate demo data", use_container_width=True, key="btn_gen_demo_analytics"):
            created = analytics.generate_demo_sessions(count=9)
            st.toast(f"Created {len(created)} realistic demo sessions", icon="✅")
            st.rerun()

    # Load unfiltered metadata first to populate filter choices
    base_data = analytics.compute_analytics()

    # Filter bar
    with st.container(border=True):
        f1, f2, f3, f4 = st.columns(4, gap="small")
        with f1:
            mode_opts = ["All"] + base_data.get("available_modes", [])
            sel_mode = st.selectbox("Mode", options=mode_opts, key="an_filter_mode")
        with f2:
            prod_opts = ["All"] + base_data.get("available_products", [])
            sel_prod = st.selectbox("Product", options=prod_opts, key="an_filter_prod")
        with f3:
            start_dt = st.date_input("From date", value=None, key="an_filter_start")
        with f4:
            end_dt = st.date_input("To date", value=None, key="an_filter_end")

    data = analytics.compute_analytics(
        mode_filter=sel_mode,
        product_filter=sel_prod,
        start_date=start_dt.isoformat() if start_dt else None,
        end_date=end_dt.isoformat() if end_dt else None,
    )

    if data["total_sessions"] < 2:
        with st.container(border=True):
            st.info(
                f"Currently **{data['total_sessions']}** matching session(s) found. "
                "Complete at least 2 sessions (or click **✨ Generate demo data** above) to view full cross-session trends and comparisons."
            )
        if data["total_sessions"] == 0:
            return

    # 1. KPI Stat Cards
    c1, c2, c3, c4, c5 = st.columns(5, gap="small")
    cards = [
        (c1, data["total_sessions"], "Total Sessions"),
        (c2, f"{data['avg_resolution_score']}/100", "Avg Resolution"),
        (c3, f"{data['avg_tone_score']}/100", "Avg Tone Score"),
        (c4, f"{data['escalation_rate']}%", f"Escalation Rate ({data['escalated_count']})"),
        (c5, data["avg_customer_turns"], "Avg Customer Turns"),
    ]
    for col, val, lbl in cards:
        with col:
            st.markdown(
                f"""
                <div class="stat-card" style="background:#DDF5F1;height:74px;">
                    <div class="stat-val" style="color:#0E7A6D;">{val}</div>
                    <div class="stat-lbl" style="color:#0E7A6D;">{lbl}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")

    # 2. Improvement Indicators (Last 5 vs Previous 5)
    imp = data["improvement"]
    with st.container(border=True):
        st.markdown('<div class="card-title-16" style="color:#0E7A6D;">Agent Improvement Indicators (Last 5 vs Previous 5 Sessions)</div>', unsafe_allow_html=True)
        if not imp["has_comparison"]:
            st.caption(
                f"Showing recent {imp['recent_count']} session(s). Complete at least 6 sessions to unlock last-5 vs previous-5 delta comparisons."
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Recent Avg Resolution", f"{imp['recent_resolution'] or 0}/100")
            m2.metric("Recent Avg Tone", f"{imp['recent_tone'] or 0}/100")
            m3.metric("Recent Avg Peak Risk", f"{imp['recent_risk'] or 0}%")
        else:
            m1, m2, m3 = st.columns(3)
            res_d = imp["resolution_delta"]
            tone_d = imp["tone_delta"]
            risk_d = imp["risk_delta"]
            m1.metric(
                "Avg Resolution Score (Last 5)",
                f"{imp['recent_resolution']}/100",
                f"{res_d:+.1f} vs prev 5" if res_d is not None else None,
            )
            m2.metric(
                "Avg Tone Score (Last 5)",
                f"{imp['recent_tone']}/100",
                f"{tone_d:+.1f} vs prev 5" if tone_d is not None else None,
            )
            m3.metric(
                "Avg Peak Risk (Last 5)",
                f"{imp['recent_risk']}%",
                f"{risk_d:+.1f}% vs prev 5" if risk_d is not None else None,
                delta_color="inverse",
            )
            for insight in imp.get("insights", []):
                st.caption(f"💡 {insight}")

    st.write("")

    # 3. Resolution & Tone Score Trend + Per-Dimension Tone Averages
    col_trend, col_dims = st.columns([1.3, 1], gap="medium")

    with col_trend:
        with st.container(border=True):
            st.markdown('<div class="card-title-16" style="color:#0E7A6D;">Resolution & Tone Score Trend Over Time</div>', unsafe_allow_html=True)
            trend_rows = data["resolution_trend"]
            if trend_rows:
                df_tr = pd.DataFrame(trend_rows)
                df_tr["order"] = range(1, len(df_tr) + 1)
                df_melt = df_tr.melt(
                    id_vars=["order", "session_id", "date_label", "product", "mode"],
                    value_vars=["resolution_score", "avg_tone"],
                    var_name="metric",
                    value_name="score",
                )
                df_melt["metric"] = df_melt["metric"].map({
                    "resolution_score": "Resolution Score",
                    "avg_tone": "Avg Tone Score",
                })
                chart_tr = (
                    alt.Chart(df_melt)
                    .mark_line(point=True, strokeWidth=2.5)
                    .encode(
                        x=alt.X("order:O", title="Session Sequence"),
                        y=alt.Y("score:Q", title="Score (0–100)", scale=alt.Scale(domain=[0, 100])),
                        color=alt.Color(
                            "metric:N",
                            scale=alt.Scale(domain=["Resolution Score", "Avg Tone Score"], range=["#0E7A6D", "#6D5BD0"]),
                            legend=alt.Legend(orient="top", title=None),
                        ),
                        tooltip=["session_id:N", "date_label:N", "product:N", "mode:N", "metric:N", "score:Q"],
                    )
                    .properties(height=250)
                )
                safe_chart(
                    lambda: st.altair_chart(chart_tr, use_container_width=True),
                    fallback_fn=lambda: st.line_chart(df_tr.set_index("order")[["resolution_score", "avg_tone"]]),
                    label="analytics_trend_chart",
                )
            else:
                st.caption("No scored sessions to plot.")

    with col_dims:
        with st.container(border=True):
            st.markdown('<div class="card-title-16" style="color:#0E7A6D;">Per-Dimension Tone Averages</div>', unsafe_allow_html=True)
            dim_rows = data.get("dimension_averages", [])
            if dim_rows:
                df_dims = pd.DataFrame(dim_rows)
                bar_dims = (
                    alt.Chart(df_dims)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#6D5BD0")
                    .encode(
                        x=alt.X("avg_score:Q", title="Average (%)", scale=alt.Scale(domain=[0, 100])),
                        y=alt.Y("dimension:N", sort="-x", title=None),
                        tooltip=["dimension:N", "avg_score:Q"],
                    )
                    .properties(height=250)
                )
                safe_chart(
                    lambda: st.altair_chart(bar_dims, use_container_width=True),
                    fallback_fn=lambda: st.bar_chart(df_dims.set_index("dimension")[["avg_score"]]),
                    label="analytics_dimension_chart",
                )
            else:
                st.caption("Submit agent replies to populate per-dimension tone averages.")

    st.write("")

    # 4. Escalation Triggers & Intent Distribution (with avg risk)
    col_flags, col_intents = st.columns(2, gap="medium")

    with col_flags:
        with st.container(border=True):
            st.markdown('<div class="card-title-16" style="color:#0E7A6D;">Common Escalation Triggers</div>', unsafe_allow_html=True)
            if data["top_flags"]:
                df_fl = pd.DataFrame(data["top_flags"])
                bar_fl = (
                    alt.Chart(df_fl)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#C2347A")
                    .encode(
                        x=alt.X("count:Q", title="Occurrences"),
                        y=alt.Y("flag:N", sort="-x", title=None),
                        tooltip=["flag:N", "count:Q"],
                    )
                    .properties(height=200)
                )
                safe_chart(
                    lambda: st.altair_chart(bar_fl, use_container_width=True),
                    fallback_fn=lambda: st.bar_chart(df_fl.set_index("flag")[["count"]]),
                    label="analytics_flags_chart",
                )
                if data.get("high_risk_triggers"):
                    st.markdown("**Top high-risk phrases / contexts:**")
                    for tr in data["high_risk_triggers"][:4]:
                        st.caption(f"• `{tr['trigger']}` ({tr['count']}x)")
            else:
                st.success("No escalation warning flags triggered in the selected sessions.")

    with col_intents:
        with st.container(border=True):
            st.markdown('<div class="card-title-16" style="color:#0E7A6D;">Intent Distribution & Average Risk</div>', unsafe_allow_html=True)
            if data["intent_distribution"]:
                df_in = pd.DataFrame(data["intent_distribution"])
                bar_in = (
                    alt.Chart(df_in)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                    .encode(
                        x=alt.X("count:Q", title="Customer Turns"),
                        y=alt.Y("intent:N", sort="-x", title=None),
                        color=alt.Color("avg_risk:Q", title="Avg Risk %", scale=alt.Scale(scheme="orangered")),
                        tooltip=["intent:N", "count:Q", "avg_risk:Q"],
                    )
                    .properties(height=200)
                )
                safe_chart(
                    lambda: st.altair_chart(bar_in, use_container_width=True),
                    fallback_fn=lambda: st.bar_chart(df_in.set_index("intent")[["count"]]),
                    label="analytics_intent_chart",
                )
                riskiest = max(data["intent_distribution"], key=lambda x: x["avg_risk"])
                st.caption(
                    f"Highest average risk intent: **{riskiest['intent']}** ({riskiest['avg_risk']}% avg risk)."
                )
            else:
                st.caption("No intents recorded yet.")

    st.write("")

    # 5. Knowledge Gaps & Never-Surfaced Documents
    with st.container(border=True):
        st.markdown('<div class="card-title-16" style="color:#0E7A6D;">Knowledge Gaps & Unsurfaced Documents</div>', unsafe_allow_html=True)
        col_g1, col_g2 = st.columns([2, 1], gap="medium")
        with col_g1:
            if data["knowledge_gaps"]:
                if data.get("knowledge_gaps_by_intent"):
                    chips = " · ".join(f"**{g['intent']}** ({g['count']})" for g in data["knowledge_gaps_by_intent"])
                    st.markdown(f"Gaps by topic: {chips}")
                df_gaps = pd.DataFrame(data["knowledge_gaps"])
                df_gaps.columns = ["Session", "Product", "Intent", "Top Score", "Unmatched Query"]
                st.dataframe(df_gaps, use_container_width=True, hide_index=True)
            else:
                st.success("Zero knowledge gaps detected—all customer turns matched relevant KB passages.")
        with col_g2:
            st.markdown("**Documents never surfaced:**")
            never = data.get("documents_never_surfaced", [])
            if never:
                for doc in never:
                    st.caption(f"📄 {doc}")
            else:
                st.caption("All indexed KB documents have been surfaced in at least one session.")
