"""AI Customer Support Coaching Assistant."""

from __future__ import annotations

import sys
from pathlib import Path

# Bootstrap repository root into sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from backend.services import rag_stub, storage
from frontend.theme import PAGE_THEMES, apply_theme
from frontend.views import (
    agent_workflow_demo,
    analytics,
    architecture,
    console,
    sessions,
    setup,
)

# Configure Streamlit page settings
st.set_page_config(
    page_title="Support Coach",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Define application pages
page_dashboard = st.Page(
    setup.render,
    title="Dashboard",
    url_path="dashboard",
    default=True,
)
page_console = st.Page(
    console.render,
    title="Coaching Console",
    url_path="console",
)
page_sessions = st.Page(
    sessions.render,
    title="Sessions",
    url_path="sessions",
)
page_analytics = st.Page(
    analytics.render,
    title="Analytics",
    url_path="analytics",
)
page_architecture = st.Page(
    architecture.render,
    title="Architecture",
    url_path="architecture",
)
page_milestone2 = st.Page(
    agent_workflow_demo.render,
    title="Workflow Demo",
    url_path="workflow-demo",
)

# Stash page objects in session state for programmatic switching
st.session_state["page_dashboard"] = page_dashboard
st.session_state["page_console"] = page_console
st.session_state["page_sessions"] = page_sessions
st.session_state["page_analytics"] = page_analytics

# Navigation with hidden native position for custom styled sidebar
nav = st.navigation(
    [page_dashboard, page_console, page_sessions, page_analytics, page_architecture, page_milestone2],
    position="hidden",
)

# Centralized theme applied based on active page title
try:
    active_title = nav.title
except Exception:
    active_title = "Dashboard"

apply_theme(active_title)

# Active theme variables for sidebar accents
active_theme = PAGE_THEMES.get(active_title, PAGE_THEMES["Dashboard"])
brand_color = active_theme["brand_color"]

# Render Left Sidebar
with st.sidebar:
    st.markdown(
        f"""
        <div class="sb-brand" style="color: {brand_color};">
            <span>🎧</span> Support Coach
        </div>
        <div class="sb-tagline">AI coaching for support teams</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sb-section-label">Navigation</div>', unsafe_allow_html=True)
    st.page_link(page_dashboard, label="Dashboard", icon=":material/dashboard:")
    st.page_link(page_console, label="Coaching Console", icon=":material/forum:")
    st.page_link(page_sessions, label="Sessions", icon=":material/list_alt:")
    st.page_link(page_analytics, label="Analytics", icon=":material/analytics:")
    st.page_link(page_architecture, label="Architecture", icon=":material/account_tree:")
    st.page_link(page_milestone2, label="Workflow Demo", icon=":material/psychology:")

    st.markdown(
        '<div class="sb-section-label" style="margin-top:0.75rem;">Recent Sessions</div>',
        unsafe_allow_html=True,
    )
    all_recent = storage.list_sessions(limit=15)
    # Filter out stale/demo test-* sessions or empty 0-message sessions unless nothing else exists
    filtered_recent = []
    for item in all_recent:
        sid = item[0]
        if sid.startswith("test-"):
            continue
        s_data = storage.load(sid) or {}
        msgs = s_data.get("messages") or []
        tx = s_data.get("replay_transcript") or []
        msg_cnt = len(msgs) if msgs else len(tx)
        if msg_cnt == 0 and s_data.get("status") != "completed":
            continue
        filtered_recent.append((item, msg_cnt))
        if len(filtered_recent) >= 5:
            break

    if not filtered_recent:
        st.caption("No active sessions yet.")
    else:
        for item, msg_cnt in filtered_recent:
            sid, created_at, mode, product, persona, max_turns = item
            prod_short = (product or "Product")[:18]
            turns_lbl = f"{msg_cnt} msgs" if msg_cnt else f"{max_turns or 5} turns"
            mode_short = mode[:3].upper() if mode else "SIM"

            c_info, c_del = st.columns([5, 1], gap="small")
            with c_info:
                if st.button(
                    f"{prod_short} · {mode_short} · {turns_lbl}",
                    key=f"sb_open_{sid}",
                    use_container_width=True,
                    help=f"Open {sid} ({product})",
                ):
                    console.load_session_into_state(sid)
                    st.switch_page(page_console)
            with c_del:
                if st.button("🗑️", key=f"sb_del_{sid}", help=f"Delete {sid}"):
                    storage.delete_session(sid)
                    st.toast(f"Deleted {sid}", icon="🗑️")
                    st.rerun()

    st.markdown(
        f"""
        <div style="margin-top:1.0rem;padding-top:0.5rem;border-top:1px solid {active_theme['border']};">
            <div style="font-size:0.68rem;color:#8C8496;">Orchestrator: <code>run_workflow()</code></div>
            <div style="font-size:0.68rem;color:#8C8496;margin-top:2px;">Store: <code>data/sessions/</code></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Reset demo button with confirmation step
    st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)
    if not st.session_state.get("confirm_reset_demo", False):
        if st.button("Reset demo", use_container_width=True, key="btn_reset_demo_init"):
            st.session_state["confirm_reset_demo"] = True
            st.rerun()
    else:
        st.markdown(
            '<div style="font-size:0.72rem;font-weight:600;color:#9C3E08;margin-bottom:4px;">'
            'Reset all sessions and reload sample KB?'
            '</div>',
            unsafe_allow_html=True,
        )
        col_c1, col_c2 = st.columns(2, gap="small")
        if col_c1.button("Confirm", type="primary", use_container_width=True, key="btn_confirm_reset_demo"):
            storage.delete_all_sessions()
            rag_stub.clear()
            rag_stub.load_sample_pdfs()
            st.session_state["confirm_reset_demo"] = False
            st.session_state["accuracy_card_val"] = "15/15 . 15/15"
            st.session_state["cached_eval_res"] = None
            st.session_state["field_product"] = ""
            st.session_state["field_problem"] = ""
            st.session_state["field_mood"] = "Calm"
            st.session_state["load_example_sel"] = "Choose..."
            st.toast("Demo reset: sessions cleared and sample KB reloaded", icon="🔄")
            st.rerun()
        if col_c2.button("Cancel", use_container_width=True, key="btn_cancel_reset_demo"):
            st.session_state["confirm_reset_demo"] = False
            st.rerun()

# Render active flash / toast notifications
if "flash" in st.session_state and st.session_state["flash"]:
    for flash_msg in st.session_state["flash"]:
        st.toast(flash_msg, icon="✅")
    st.session_state["flash"] = []

# Execute active view
nav.run()
