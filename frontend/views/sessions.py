"""Sessions view for viewing, inspecting, replaying, reporting, and managing saved coaching sessions."""

from __future__ import annotations

import json
from datetime import datetime
import pandas as pd
import streamlit as st

from backend.services import storage


def _format_created(ts_str: str) -> str:
    """Format an ISO timestamp to '23 Oct, 12:48'."""
    try:
        dt = datetime.fromisoformat(str(ts_str))
        return dt.strftime("%d %b, %H:%M")
    except Exception:
        return str(ts_str)[:16]


def render() -> None:
    """Render the Sessions management page in lavender theme."""
    st.markdown('<div style="height: 16px;"></div>', unsafe_allow_html=True)

    col_h, col_filter = st.columns([3, 1.5], gap="small")
    with col_h:
        st.markdown("<h1>Saved Sessions</h1>", unsafe_allow_html=True)
    with col_filter:
        hide_stale = st.checkbox("Hide empty / demo sessions", value=True, key="sessions_hide_stale")

    raw_sessions = storage.list_sessions()

    all_sessions = []
    for item in raw_sessions:
        sid = item[0]
        s_data = storage.load(sid) or {}
        msgs = s_data.get("messages") or []
        tx = s_data.get("replay_transcript") or []
        msg_cnt = len(msgs) if msgs else len(tx)
        if hide_stale and (sid.startswith("test-") or (msg_cnt == 0 and s_data.get("status") != "completed")):
            continue
        all_sessions.append((item, s_data, msg_cnt))

    # Metric row
    total_count = len(all_sessions)
    sim_count = sum(1 for (item, _, _) in all_sessions if str(item[2]).capitalize() == "Simulator")
    man_count = sum(1 for (item, _, _) in all_sessions if str(item[2]).capitalize() == "Manual")
    rep_count = sum(1 for (item, _, _) in all_sessions if str(item[2]).capitalize() == "Replay")

    c1, c2, c3, c4 = st.columns(4, gap="small")
    for col, val, lbl in [
        (c1, total_count, "Total Sessions"),
        (c2, sim_count, "Simulator"),
        (c3, man_count, "Manual"),
        (c4, rep_count, "Replay"),
    ]:
        with col:
            st.markdown(
                f"""
                <div class="stat-card" style="background:#ECE8FB;height:68px;">
                    <div class="stat-val" style="color:#6D5BD0;">{val}</div>
                    <div class="stat-lbl" style="color:#6D5BD0;">{lbl}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")

    if not all_sessions:
        with st.container(border=True):
            st.write("No matching saved sessions yet. Uncheck 'Hide empty / demo sessions' or start a new session on the Dashboard.")
        return

    # Table
    table_rows = []
    for (sid, created_at, mode, product, persona, max_turns), s_data, msg_cnt in all_sessions:
        rep = s_data.get("report")
        score_str = f"{rep['resolution_quality_score']}/100" if isinstance(rep, dict) and "resolution_quality_score" in rep else "—"
        table_rows.append({
            "Session": sid,
            "Mode": str(mode or "Simulator"),
            "Product": str(product or "—"),
            "Messages": msg_cnt,
            "Quality": score_str,
            "Status": s_data.get("status", "configured"),
            "Created": _format_created(created_at),
        })

    df_sessions = pd.DataFrame(table_rows)
    st.dataframe(df_sessions, use_container_width=True, hide_index=True)

    st.write("")

    # Detail card
    with st.container(border=True):
        st.markdown('<div class="card-title-16" style="color:#6D5BD0;">Session Detail</div>', unsafe_allow_html=True)

        session_ids = [item[0][0] for item in all_sessions]
        selected_sid = st.selectbox(
            "Select session",
            options=session_ids,
            key="sessions_picker",
            label_visibility="collapsed",
        )

        session_data = storage.load(selected_sid) if selected_sid else None

        if session_data:
            col_left, col_right = st.columns([1, 1], gap="medium")

            mode = session_data.get("mode", "Simulator")
            product = session_data.get("product", "—")
            scenario = session_data.get("scenario", "")
            persona = session_data.get("persona") or "—"
            max_turns = session_data.get("max_turns") or "—"
            status = session_data.get("status", "configured")
            created_fmt = _format_created(session_data.get("created_at", ""))
            kb_docs = session_data.get("kb_documents") or []
            saved_report = session_data.get("report")

            with col_left:
                st.markdown(
                    f'<div style="margin-bottom:6px;">'
                    f'<span style="font-weight:600;font-size:1.05rem;color:#2B2433;">{session_data["session_id"]}</span> '
                    f'<span class="sb-mode-badge" style="background:#ECE8FB;color:#6D5BD0;font-size:0.75rem;padding:2px 8px;border-radius:6px;font-weight:600;">{mode}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(f"**Product:** {product}")
                if scenario:
                    st.markdown(
                        f'<div style="background:#F7F6FC;border-left:3px solid #6D5BD0;padding:8px 12px;border-radius:0 8px 8px 0;margin:6px 0;font-style:italic;font-size:0.86rem;">'
                        f'"{scenario}"'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            with col_right:
                st.markdown(f"**Persona:** `{persona}` · **Turns:** `{max_turns}`")
                st.markdown(f"**Status:** `{status}` · **Created:** {created_fmt}")
                if isinstance(saved_report, dict):
                    st.markdown(f"**Saved Report:** `{saved_report.get('resolution_status', 'Done')}` · `{saved_report.get('resolution_quality_score', 0)}/100`")

                if kb_docs:
                    chips_html = " ".join(
                        f'<span style="display:inline-block;background:#ECE8FB;color:#6D5BD0;padding:2px 7px;border-radius:6px;font-size:0.75rem;margin:2px 4px 2px 0;">📄 {doc}</span>'
                        for doc in kb_docs
                    )
                    st.markdown(f"**KB Documents:** {chips_html}", unsafe_allow_html=True)
                else:
                    st.markdown("**KB Documents:** None linked at start")

            with st.expander("Raw JSON", expanded=False):
                st.json(session_data)

            msgs_to_replay = session_data.get("messages") or session_data.get("replay_transcript") or []
            can_replay = len(msgs_to_replay) >= 2
            has_report = isinstance(saved_report, dict) or bool(session_data.get("analyses"))

            col_open, col_rep, col_rpt, col_dl, col_del = st.columns([1.1, 1.1, 1.1, 0.9, 0.9], gap="small")

            with col_open:
                if st.button("Open Console 💬", type="secondary", use_container_width=True, key=f"btn_open_{selected_sid}"):
                    from frontend.views.console import load_session_into_state
                    load_session_into_state(selected_sid, target_view="console")
                    if "page_console" in st.session_state:
                        st.switch_page(st.session_state["page_console"])
                    else:
                        st.rerun()

            with col_rep:
                if st.button("Replay 🔁", type="primary", disabled=not can_replay, use_container_width=True, key=f"btn_rep_{selected_sid}", help="Replay this session turn-by-turn with live coaching analysis"):
                    from backend.core.data_models import Session
                    from backend.orchestrator import orchestrator
                    from frontend.views.console import load_session_into_state

                    clean_script = []
                    for m in msgs_to_replay:
                        r = (m.get("role") or m.get("speaker") or "customer").lower()
                        t = m.get("text") or m.get("content") or ""
                        if t.strip():
                            clean_script.append({"role": r, "text": t.strip()})

                    new_sid = storage.new_id()
                    scen = session_data.get("scenario", "").strip()
                    if len(scen) < 10:
                        scen = f"Replay of session {selected_sid}: {scen or 'Customer support issue'}"

                    rep_session = Session(
                        session_id=new_sid,
                        mode="Replay",
                        product=session_data.get("product", "Acme Online Store"),
                        scenario=scen,
                        replay_transcript=clean_script,
                        kb_documents=list(session_data.get("kb_documents") or []),
                        status="configured",
                    )
                    storage.save(rep_session)
                    orchestrator.run_workflow(session_id=new_sid, mode="Replay")
                    load_session_into_state(new_sid)
                    if "page_console" in st.session_state:
                        st.switch_page(st.session_state["page_console"])
                    else:
                        st.rerun()

            with col_rpt:
                if st.button("View Report 📊", disabled=not has_report, use_container_width=True, key=f"btn_rpt_{selected_sid}"):
                    from frontend.views.console import load_session_into_state
                    load_session_into_state(selected_sid, target_view="report")
                    if "page_console" in st.session_state:
                        st.switch_page(st.session_state["page_console"])
                    else:
                        st.rerun()

            with col_dl:
                json_str = json.dumps(session_data, indent=2)
                st.download_button(
                    label="JSON",
                    data=json_str,
                    file_name=f"{selected_sid}.json",
                    mime="application/json",
                    use_container_width=True,
                    key=f"btn_dl_{selected_sid}",
                )

            with col_del:
                confirm_key = f"confirm_del_state_{selected_sid}"
                is_confirming = st.session_state.get(confirm_key, False)

                if not is_confirming:
                    if st.button("Delete", key=f"btn_del_init_{selected_sid}", use_container_width=True):
                        st.session_state[confirm_key] = True
                        st.rerun()
                else:
                    col_yes, col_no = st.columns(2, gap="small")
                    if col_yes.button("Confirm", type="primary", use_container_width=True, key=f"btn_del_confirm_{selected_sid}"):
                        storage.delete_session(selected_sid)
                        st.session_state[confirm_key] = False
                        st.toast(f"Session {selected_sid} deleted", icon="🗑️")
                        st.rerun()
                    if col_no.button("Cancel", use_container_width=True, key=f"btn_del_cancel_{selected_sid}"):
                        st.session_state[confirm_key] = False
                        st.rerun()
