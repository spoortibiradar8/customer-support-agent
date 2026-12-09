"""Three-panel live coaching console for conversation, coaching, and knowledge."""

from __future__ import annotations

import streamlit as st

from backend.config import RAG_RELEVANCE_THRESHOLD, REPLAY_SAMPLE_PATH
from backend.services import llm_client, rag_stub, storage, validation
from backend.services import pipeline_stub as pipe
from backend.services.validation import validate_message

# Show a prominent alert overlay/banner when escalation risk reaches this value.
RISK_ALERT = 70


def load_session_into_state(sid: str, target_view: str = "console") -> bool:
    """Load a session from storage into st.session_state."""
    data = storage.load(sid)
    if not data:
        return False
    session = st.session_state
    session.sid = sid
    mode = data.get("mode", "Simulator")
    replay_script = data.get("replay_transcript") or data.get("replay_script", [])
    if mode == "Replay" and not replay_script and REPLAY_SAMPLE_PATH.exists():
        replay_script = validation.parse_transcript(REPLAY_SAMPLE_PATH.read_text(encoding="utf-8"))

    session.config = {
        "mode": mode,
        "product": data.get("product", "Acme Online Store"),
        "scenario": data.get("scenario", ""),
        "persona": data.get("persona", "Calm"),
        "emotional_progression": data.get("emotional_progression", "stays_calm"),
        "max_turns": data.get("max_turns", 5),
        "replay_script": replay_script,
    }
    session.messages = list(data.get("messages", []))
    session.analyses = list(data.get("analyses", []))
    session.tone = list(data.get("tone", []))
    session.replay_idx = data.get("replay_idx", 0)
    session.replay_transcript = replay_script
    session.report = data.get("report")
    session["report"] = data.get("report")
    session.view = target_view
    session["view"] = target_view
    session["console_session_picker"] = sid
    session["alert_dismissed_turn"] = None
    session["last_alerted_turn"] = None
    session["was_below_alert"] = True
    return True


def _ensure_session_initialized():
    """Ensure st.session_state is safely populated with a valid active session."""
    session = st.session_state
    sid = getattr(session, "sid", None)
    config = getattr(session, "config", None)

    if not sid or not config:
        recent = storage.list_sessions(limit=1)
        if recent:
            load_session_into_state(recent[0][0])
        else:
            default_sid = storage.new_id()
            session.sid = default_sid
            session.config = {
                "mode": "Simulator",
                "product": "Acme Online Store",
                "scenario": "Customer was charged twice for order #4821 and wants the duplicate payment refunded.",
                "persona": "Frustrated",
                "emotional_progression": "stays_calm",
                "max_turns": 5,
                "replay_script": [],
            }
            session.messages = []
            session.analyses = []
            session.tone = []
            session.replay_idx = 0
            session.report = None
            session.view = "console"
            storage.save(session)

    if getattr(session, "config", {}).get("mode") == "Replay" and not session.config.get("replay_script"):
        if REPLAY_SAMPLE_PATH.exists():
            session.config["replay_script"] = validation.parse_transcript(REPLAY_SAMPLE_PATH.read_text(encoding="utf-8"))

    for attr, default in (
        ("messages", []),
        ("analyses", []),
        ("tone", []),
        ("replay_idx", 0),
        ("view", "console"),
    ):
        if not hasattr(session, attr) or getattr(session, attr) is None:
            setattr(session, attr, default)


def _run_customer_analysis_with_spinners(text: str) -> dict:
    """Execute the multi-agent customer pipeline with step-by-step loading spinners."""
    session = st.session_state
    last_tone_score = session.tone[-1]["score"] if session.tone else None
    cfg = dict(session.config)
    cfg["analyses"] = list(session.analyses)

    with st.spinner("Analyzing customer..."):
        intent_res = pipe._intent_sentiment_agent.analyze(
            message=text,
            history=session.messages,
            product=cfg.get("product"),
            cfg=cfg,
        )

    with st.spinner("Retrieving knowledge..."):
        prior_history = session.messages[:-1] if session.messages and session.messages[-1].get("text") == text else session.messages
        kb_req = pipe.KnowledgeRecommendationRequest(
            message=text,
            intent=intent_res["intent"],
            product=cfg.get("product"),
            history=prior_history,
            limit=3,
        )
        kb_resp = pipe._knowledge_agent.recommend(kb_req)
        chunks = [p.model_dump() for p in kb_resp.passages]

    with st.spinner("Checking escalation risk..."):
        n_cust = sum(
            1 for m in session.messages
            if (m.get("role") if isinstance(m, dict) else getattr(m, "speaker", None)) in ("customer", "user")
        )
        esc_req = pipe.EscalationRiskRequest(
            message=text,
            history=prior_history,
            frustration_score=intent_res["frustration_score"],
            turn_count=max(1, n_cust),
            customer_type=cfg.get("customer_type") or cfg.get("persona"),
            product=cfg.get("product"),
            last_agent_tone_score=last_tone_score,
        )
        esc_response = pipe._escalation_agent.analyze(esc_req)

    with st.spinner("Generating suggestion..."):
        sugg_res = pipe._coaching_agent.suggest_response_detailed(
            customer_text=text,
            session=cfg,
            history=session.messages,
            intent=intent_res["intent"],
            emotion=intent_res["emotion"],
            escalation_response=esc_response,
            policy_chunks=chunks,
        )

    agent_statuses = {
        "intent": "LLM" if intent_res.get("used_llm") else "Fallback",
        "sentiment": "LLM" if intent_res.get("used_llm") else "Fallback",
        "knowledge": "Matched" if kb_resp.status == pipe.KnowledgeExecutionStatus.SUCCESS else "No match",
        "coaching": "LLM" if sugg_res.get("used_llm") else "Fallback",
        "escalation": "LLM" if esc_response.used_llm else "Fallback",
    }
    heuristic_mode = not (intent_res.get("used_llm") or sugg_res.get("used_llm"))

    return {
        "intent": intent_res["intent"],
        "secondary_intents": intent_res.get("secondary_intents", []),
        "emotion": intent_res["emotion"],
        "sentiment": intent_res["sentiment"],
        "frustration": intent_res["frustration_score"],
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


def add_message(role: str, text: str, show_spinners: bool = True) -> None:
    """Append a message, run coaching/analysis for customer or agent turns, and save."""
    session = st.session_state
    session.messages.append({"role": role, "text": text})
    session.report = None  # invalidate cached report on new turns

    if role == "customer":
        prev_risk = session.analyses[-1]["risk"] if session.analyses else 0
        session["was_below_alert"] = prev_risk < RISK_ALERT

        if show_spinners:
            analysis = _run_customer_analysis_with_spinners(text)
        else:
            last_tone = session.tone[-1]["score"] if session.tone else None
            cfg = dict(session.config)
            cfg["analyses"] = list(session.analyses)
            analysis = pipe.analyze_turn(text, session.messages, cfg, last_tone_score=last_tone)

        session.analyses.append(analysis)
        if analysis["risk"] >= RISK_ALERT and session.get("was_below_alert", True):
            # Trigger alert overlay once upon crossing >= 70
            session["alert_dismissed_turn"] = None
            session["last_alerted_turn"] = len(session.analyses)
    else:
        customer_msg = None
        for m in reversed(session.messages):
            if m.get("role") == "customer":
                customer_msg = m.get("text")
                break
        policies = session.analyses[-1].get("chunks") if session.analyses else None
        product = session.config.get("product") if isinstance(session.config, dict) else None

        if show_spinners:
            with st.spinner("Evaluating your reply..."):
                tone_eval = pipe.evaluate_agent_reply(
                    text,
                    customer_message=customer_msg,
                    history=session.messages,
                    policies=policies,
                    product_name=product,
                )
        else:
            tone_eval = pipe.evaluate_agent_reply(
                text,
                customer_message=customer_msg,
                history=session.messages,
                policies=policies,
                product_name=product,
            )
        session.tone.append(tone_eval)

    storage.save(session)


def n_customer() -> int:
    """Count customer messages in the current conversation."""
    return sum(
        message.get("role") == "customer"
        for message in st.session_state.messages
    )


def _render_agent_status_strip(analysis: dict | None) -> None:
    """Render compact agent status strip (Intent, Sentiment, Knowledge, Coaching, Escalation)."""
    if analysis and analysis.get("agent_statuses"):
        statuses = analysis["agent_statuses"]
    else:
        mode_lbl = "LLM" if llm_client.is_llm_available() else "Fallback"
        statuses = {
            "intent": mode_lbl,
            "sentiment": mode_lbl,
            "knowledge": "Ready",
            "coaching": mode_lbl,
            "escalation": mode_lbl,
        }

    def _pill(name: str, val: str) -> str:
        is_ok = val in ("LLM", "Matched", "Ready")
        bg = "#DDF5F1" if is_ok else ("#FFE9DC" if val == "Fallback" else "#F1F0F4")
        fg = "#0E7A6D" if is_ok else ("#9C3E08" if val == "Fallback" else "#6B6475")
        return (
            f'<span style="display:inline-flex;align-items:center;gap:4px;background:{bg};color:{fg};'
            f'padding:2px 8px;border-radius:10px;font-size:0.72rem;font-weight:600;margin-right:6px;">'
            f'{name}: {val}</span>'
        )

    strip_html = (
        '<div style="display:flex;flex-wrap:wrap;gap:4px;margin-bottom:8px;align-items:center;">'
        + _pill("Intent", statuses.get("intent", "Fallback"))
        + _pill("Sentiment", statuses.get("sentiment", "Fallback"))
        + _pill("Knowledge", statuses.get("knowledge", "Ready"))
        + _pill("Coaching", statuses.get("coaching", "Fallback"))
        + _pill("Escalation", statuses.get("escalation", "Fallback"))
        + "</div>"
    )
    st.markdown(strip_html, unsafe_allow_html=True)


def _render_alert_overlay(analysis: dict | None) -> None:
    """Show dismissible high-risk alert overlay once per >= 70 threshold crossing."""
    if not analysis or analysis.get("risk", 0) < RISK_ALERT:
        return

    session = st.session_state
    current_turn = len(session.analyses)
    alert_turn = session.get("last_alerted_turn")
    dismissed_turn = session.get("alert_dismissed_turn")

    # Show only when crossed threshold and not dismissed for this crossing
    if alert_turn is None:
        alert_turn = current_turn
        session["last_alerted_turn"] = alert_turn

    if dismissed_turn == alert_turn:
        return

    with st.container(border=True):
        st.markdown(
            f'<div style="background:#FFF0F2;border:2px solid #D92D20;border-radius:8px;padding:12px 14px;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<strong style="color:#B42318;font-size:0.98rem;">🚨 ESCALATION ALERT ({analysis["risk"]}% Risk)</strong>'
            f'<span style="font-size:0.75rem;color:#B42318;font-weight:600;">{str(analysis.get("risk_level", "HIGH")).upper()}</span>'
            f'</div>'
            f'<div style="font-size:0.86rem;color:#3A3344;margin-top:6px;"><strong>Strategy:</strong> {analysis.get("strategy", "")}</div>'
            f'<div style="font-size:0.86rem;color:#3A3344;margin-top:4px;"><strong>Calming phrase:</strong> <em>"{analysis.get("suggested_de_escalation_phrase", "")}"</em></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if st.button("Dismiss alert", key=f"btn_dismiss_alert_{alert_turn}", use_container_width=True):
            session["alert_dismissed_turn"] = alert_turn
            st.rerun()


def conversation_panel() -> None:
    """Display the conversation and controls for the selected mode."""
    session = st.session_state
    config = session.config
    mode = config.get("mode", "Simulator")

    st.markdown('<p class="section-heading">Conversation</p>', unsafe_allow_html=True)

    conversation_box = st.container(height=380, border=True)
    with conversation_box:
        if not session.messages:
            if mode == "Simulator":
                st.caption("No messages yet. Click 'Start simulation' below to begin.")
            elif mode == "Manual":
                st.caption("No messages yet. Click 'Start session with customer issue' or paste customer messages below.")
            else:
                st.caption("No messages yet. Click 'Start replay' below to begin transcript playback.")

        for message in session.messages:
            chat_role = "user" if message["role"] == "customer" else "assistant"
            with st.chat_message(chat_role):
                st.write(message["text"])

    if mode == "Simulator":
        if not session.messages:
            if st.button("Start simulation", type="primary", use_container_width=True, key="btn_start_sim"):
                with st.spinner("Simulating customer opening message..."):
                    first_msg = pipe.simulate_customer(config, 0, history=[])
                add_message("customer", first_msg)
                st.rerun()
        else:
            reply_form("Your reply to the customer", after=simulate_next)

    elif mode == "Manual":
        if not session.messages:
            scenario_text = config.get("scenario", "").strip()
            if scenario_text:
                if st.button(
                    "Start session with customer issue",
                    type="primary",
                    use_container_width=True,
                    key="btn_manual_start_issue",
                ):
                    add_message("customer", scenario_text)
                    st.rerun()

            with st.expander("Paste single or multiple customer messages", expanded=not bool(scenario_text)):
                with st.form("manual_multi_first", clear_on_submit=True):
                    custom_text = st.text_area(
                        "Customer message(s) — one per line to add several",
                        value="",
                        placeholder="Paste one or more customer messages (one per line)...",
                        height=90,
                    )
                    submitted = st.form_submit_button("Add customer message(s)", use_container_width=True)
                    if submitted:
                        lines = [ln.strip() for ln in (custom_text or "").splitlines() if ln.strip()]
                        if not lines:
                            st.error("Customer message cannot be empty.")
                        else:
                            for ln in lines:
                                err = validate_message(ln, "Customer message")
                                if err:
                                    st.error(err)
                                    break
                            else:
                                for ln in lines:
                                    add_message("customer", ln, show_spinners=len(lines) == 1)
                                st.rerun()
        else:
            last_role = session.messages[-1].get("role")
            if last_role == "customer":
                reply_form("Your reply to the customer")

            with st.expander("Add / paste customer message(s)", expanded=(last_role != "customer")):
                with st.form(f"customer_next_{len(session.messages)}", clear_on_submit=True):
                    next_text = st.text_area(
                        "Customer message(s) — paste multiple lines if needed",
                        placeholder="Paste incoming customer message(s)...",
                        height=80,
                    )
                    col_sub, col_sim = st.columns(2)
                    sub = col_sub.form_submit_button("Add customer message(s)", type="primary", use_container_width=True)
                    sim = col_sim.form_submit_button("Simulate AI reply", use_container_width=True)
                    if sub:
                        lines = [ln.strip() for ln in (next_text or "").splitlines() if ln.strip()]
                        if not lines:
                            st.error("Customer message cannot be empty.")
                        else:
                            for ln in lines:
                                err = validate_message(ln, "Customer message")
                                if err:
                                    st.error(err)
                                    break
                            else:
                                for ln in lines:
                                    add_message("customer", ln, show_spinners=len(lines) == 1)
                                st.rerun()
                    elif sim:
                        with st.spinner("Simulating customer reply..."):
                            sim_msg = pipe.simulate_customer(config, n_customer(), history=session.messages)
                        add_message("customer", sim_msg)
                        st.rerun()

    else:  # Replay mode
        script = config.get("replay_script", [])
        if not script and REPLAY_SAMPLE_PATH.exists():
            script = validation.parse_transcript(REPLAY_SAMPLE_PATH.read_text(encoding="utf-8"))
            config["replay_script"] = script
            session.config["replay_script"] = script

        index = session.replay_idx
        total = len(script)

        if not session.messages:
            col_r1, col_r2 = st.columns(2)
            if col_r1.button("Start replay", type="primary", use_container_width=True, disabled=total == 0, key="btn_start_replay"):
                if script:
                    first_msg = script[0]
                    session.replay_idx = 1
                    add_message(first_msg["role"], first_msg["text"])
                    st.rerun()
            if col_r2.button("Replay all turns", use_container_width=True, disabled=total == 0, key="btn_replay_all_init"):
                with st.spinner("Replaying and analyzing all transcript turns..."):
                    for msg in script:
                        session.replay_idx += 1
                        add_message(msg["role"], msg["text"], show_spinners=False)
                st.rerun()
        else:
            progress = min(index / total, 1.0) if total else 0
            st.progress(progress, text=f"Message {index} of {total}")

            col_next, col_all, col_restart = st.columns(3)
            btn_label = f"Next ({index + 1}/{total})" if index < total else "Complete"
            if col_next.button(btn_label, type="primary", disabled=index >= total, use_container_width=True, key="btn_replay_next"):
                message = script[index]
                session.replay_idx += 1
                add_message(message["role"], message["text"])
                st.rerun()

            if col_all.button("Replay rest", disabled=index >= total, use_container_width=True, key="btn_replay_rest"):
                with st.spinner("Replaying remaining turns..."):
                    while session.replay_idx < total:
                        message = script[session.replay_idx]
                        session.replay_idx += 1
                        add_message(message["role"], message["text"], show_spinners=False)
                st.rerun()

            if col_restart.button("Restart", use_container_width=True, key="btn_replay_restart"):
                session.messages = []
                session.analyses = []
                session.tone = []
                session.replay_idx = 0
                session.report = None
                storage.save(session)
                st.rerun()

            if index >= total:
                st.success("Replay finished.")
                if st.button("End session & view report 📊", type="primary", use_container_width=True, key="btn_end_replay_done"):
                    session_dict = {
                        "session_id": session.sid,
                        "mode": config.get("mode", "Replay"),
                        "product": config.get("product", "Acme Online Store"),
                        "scenario": config.get("scenario", ""),
                        "messages": list(session.messages),
                        "analyses": list(session.analyses),
                        "tone": list(session.tone),
                    }
                    with st.spinner("Generating post-interaction report..."):
                        gen_rep = pipe.generate_report(session_dict)
                    session.report = gen_rep
                    session["report"] = gen_rep
                    session.view = "report"
                    session["view"] = "report"
                    session.status = "completed"
                    session["status"] = "completed"
                    storage.save(session)
                    st.rerun()


def simulate_next() -> None:
    """Add the next simulated customer message after an agent reply."""
    session = st.session_state
    config = session.config
    customer_count = n_customer()
    max_turns = config.get("max_turns", 5)

    if customer_count < max_turns:
        with st.spinner("Simulating customer reply..."):
            next_msg = pipe.simulate_customer(config, customer_count, history=session.messages)
        add_message("customer", next_msg)
    else:
        session.flash = [
            "Simulation limit reached. Click 'End session' to inspect the final performance report."
        ]


def reply_form(label: str, after=None) -> None:
    """Display a form for the agent to submit a reply, supporting prefill from 'Use this reply'."""
    msg_count = len(st.session_state.messages)
    reply_widget_key = f"reply_text_box_{msg_count}"

    # Apply queued prefill before widget instantiates
    if "pending_reply_prefill" in st.session_state:
        st.session_state[reply_widget_key] = st.session_state.pop("pending_reply_prefill")

    with st.form(f"reply_{msg_count}", clear_on_submit=True):
        text = st.text_area(label, height=85, key=reply_widget_key)
        submitted = st.form_submit_button("Send reply", type="primary", use_container_width=True)

        if submitted:
            error = validate_message(text, "Reply")
            if error:
                st.error(error)
            else:
                add_message("agent", text.strip())
                if after:
                    after()
                st.rerun()


def coaching_panel(analysis: dict | None) -> None:
    """Render Coaching Feed in strict order:
    Timeline -> Sentiment/Intent -> Gauges -> Alert -> Suggested response -> Tone feedback.
    """
    st.markdown('<p class="section-heading">Coaching Feed</p>', unsafe_allow_html=True)

    session = st.session_state
    if not analysis:
        st.info("Waiting for the first customer message...")
        return

    # 0. Small per-turn timeline (turn number, emotion, risk)
    if session.analyses:
        timeline_chips = " ".join(
            f'<span style="display:inline-block;background:#F1F0F4;color:#2B2433;padding:2px 7px;'
            f'border-radius:6px;font-size:0.72rem;margin:2px 3px 4px 0;">'
            f'<strong>T{i}</strong> · {a.get("emotion", "Neutral")} · {a.get("risk", 0)}%</span>'
            for i, a in enumerate(session.analyses, start=1)
        )
        st.markdown(f'<div style="margin-bottom:6px;">{timeline_chips}</div>', unsafe_allow_html=True)

    # 1. Sentiment & Intent
    col_sentiment, col_intent = st.columns(2)
    col_sentiment.metric(
        "Sentiment",
        analysis.get("sentiment", "Neutral"),
        f"{analysis.get('emotion', 'Neutral')} · {analysis.get('satisfaction_trend', 'Stable')}",
        delta_color="off",
    )
    col_intent.metric("Intent", analysis.get("intent", "General inquiry"))

    if analysis.get("rationale"):
        st.caption(analysis["rationale"])

    # 2. Frustration + Escalation Gauges
    st.caption(f"Frustration — {analysis['frustration']}%")
    st.progress(max(0.0, min(1.0, analysis["frustration"] / 100)))

    risk_score = analysis.get("risk", 0)
    risk_level = str(analysis.get("risk_level", "low")).upper()
    st.caption(f"Escalation risk — {risk_score}% ({risk_level})")
    st.progress(max(0.0, min(1.0, risk_score / 100)))

    flags = analysis.get("warning_flags", [])
    if flags:
        st.markdown(f"**Flags:** {' '.join(f'`{f}`' for f in flags)}")

    st.write(f"**Why:** {analysis.get('risk_reason', '')}")
    if analysis.get("interventions"):
        for inv in analysis["interventions"][:2]:
            st.caption(f"• {inv}")

    # 3. Alert (inline indicator when supervisor advised or risk >= 70)
    if analysis.get("requires_supervisor") or risk_score >= RISK_ALERT:
        st.error("⚠️ **Supervisor / De-escalation Intervention Recommended**")
        st.warning(f"**Strategy:** {analysis.get('strategy', '')}")

    # 4. Suggested response + "Use this reply" button + separate small citations
    with st.container(border=True):
        st.markdown("**Suggested response**")
        st.write(analysis["suggestion"])

        citations = analysis.get("suggestion_citations") or []
        if citations:
            st.caption(f"Sources: {', '.join(citations)}")
        elif analysis.get("kb_policy_note"):
            st.caption(f"Note: {analysis['kb_policy_note']}")

        if st.button("Use this reply", key=f"btn_use_reply_{len(session.messages)}", use_container_width=True):
            st.session_state["pending_reply_prefill"] = analysis["suggestion"]
            st.rerun()

    # 5. Tone feedback of last reply
    if session.tone:
        latest_tone = session.tone[-1]
        with st.container(border=True):
            st.markdown(f"**Your last reply — tone & clarity: {latest_tone['score']}/100**")

            if latest_tone.get("what_did_well"):
                st.markdown("**What you did well:**")
                for w in latest_tone["what_did_well"]:
                    st.caption(f"✅ {w}")

            if latest_tone.get("what_to_improve"):
                st.markdown("**What to improve:**")
                for imp in latest_tone["what_to_improve"]:
                    st.caption(f"🔧 {imp}")

            if latest_tone.get("rewritten_reply"):
                with st.expander("Suggested rewrite of your reply", expanded=False):
                    st.write(latest_tone["rewritten_reply"])

            with st.expander("8-Dimension Score Breakdown", expanded=False):
                for note in latest_tone.get("notes", []):
                    st.write(note)


def knowledge_panel(analysis: dict | None) -> None:
    """Show product-scoped knowledge chunks with type tag, why_relevant, and clean excerpt."""
    st.markdown('<p class="section-heading">Knowledge</p>', unsafe_allow_html=True)

    session = st.session_state
    product = session.config.get("product", "")

    if not analysis:
        scoped_docs = rag_stub.get_docs_for_product(product)
        if scoped_docs:
            st.caption(f"Scoped KB for **{product}**: {', '.join(scoped_docs)}")
        else:
            st.caption(f"No KB documents tagged for **{product or 'this product'}**.")
        st.caption("Relevant passages appear after each customer message.")
        return

    if rag_stub.stats()["total"] == 0:
        st.warning("Knowledge base is empty. Upload PDFs on the Dashboard.")
        return

    chunks = analysis.get("chunks") or []
    if not chunks:
        st.info(f"No relevant knowledge found (threshold ≥ {RAG_RELEVANCE_THRESHOLD:.2f}) for **{product}**.")
        return

    for index, chunk in enumerate(chunks, 1):
        rec_type = chunk.get("recommendation_type") or pipe.derive_recommendation_type(chunk)
        why_rel = chunk.get("why_relevant") or ""
        excerpt = chunk.get("clean_excerpt") or rag_stub.clean_excerpt(chunk.get("text", ""), max_chars=280)

        with st.container(border=True):
            st.markdown(
                f"**#{index} — {chunk['source']}** (p.{chunk.get('page', 1)}) "
                f'<span class="badge-orange">{rec_type}</span> '
                f'<span style="font-size:11px;font-weight:600;color:#6B6475;">score {chunk["score"]}</span>',
                unsafe_allow_html=True,
            )
            if why_rel:
                st.markdown(f"<div style='font-size:12px;color:#0E7A6D;margin:3px 0;'><em>{why_rel}</em></div>", unsafe_allow_html=True)
            st.caption(excerpt)


def render() -> None:
    """Render the page header, status strip, alert overlay, and three console panels."""
    _ensure_session_initialized()
    session = st.session_state

    if session.get("view") == "report":
        from frontend.views import report
        report.render()
        return

    config = session.config
    all_sessions = storage.list_sessions()
    session_options = [s[0] for s in all_sessions]
    if session.sid not in session_options:
        session_options = [session.sid] + session_options

    analysis = session.analyses[-1] if session.analyses else None
    is_heuristic = analysis.get("heuristic_mode", not llm_client.is_llm_available()) if analysis else (not llm_client.is_llm_available())

    col_title, col_sel, col_new, col_end = st.columns([4, 3, 2, 2], gap="small")

    with col_title:
        heuristic_badge = (
            '<span style="margin-left:8px;font-size:0.72rem;font-weight:600;'
            'background:#FFE9DC;color:#9C3E08;padding:2px 8px;border-radius:10px;">Heuristic mode</span>'
            if is_heuristic
            else '<span style="margin-left:8px;font-size:0.72rem;font-weight:600;'
            'background:#DDF5F1;color:#0E7A6D;padding:2px 8px;border-radius:10px;">Gemini LLM</span>'
        )
        st.markdown(
            f"<h1 style='margin-bottom:2px; font-size:1.8rem;'>Live Coaching Console{heuristic_badge}</h1>",
            unsafe_allow_html=True,
        )
        st.caption(
            f"Mode: **{config.get('mode', 'Simulator')}** · Product: **{config.get('product', 'Acme Online Store')}**"
        )

    with col_sel:
        if session.sid and session.sid in session_options:
            current_idx = session_options.index(session.sid)
            st.session_state["console_session_picker"] = session.sid
        else:
            current_idx = 0

        chosen_sid = st.selectbox(
            "Select active session",
            options=session_options,
            index=current_idx,
            key="console_session_picker",
            label_visibility="collapsed",
        )
        if chosen_sid and chosen_sid != session.sid:
            load_session_into_state(chosen_sid)
            st.rerun()

    with col_new:
        if st.button("New session", use_container_width=True, key="btn_new_session_header"):
            session.view = "setup"
            session["view"] = "setup"
            if "page_dashboard" in st.session_state:
                st.switch_page(st.session_state["page_dashboard"])
            else:
                st.rerun()

    with col_end:
        if st.button("End session", type="primary", use_container_width=True, key="btn_end_session_header"):
            session_dict = {
                "session_id": session.sid,
                "mode": config.get("mode", "Simulator"),
                "product": config.get("product", "Acme Online Store"),
                "scenario": config.get("scenario", ""),
                "messages": list(session.messages),
                "analyses": list(session.analyses),
                "tone": list(session.tone),
            }
            with st.spinner("Generating post-interaction report..."):
                gen_rep = pipe.generate_report(session_dict)
            session.report = gen_rep
            session["report"] = gen_rep
            session.view = "report"
            session["view"] = "report"
            session.status = "completed"
            session["status"] = "completed"
            storage.save(session)
            st.rerun()

    # Agent Status Strip
    _render_agent_status_strip(analysis)

    if session.get("flash"):
        flash_val = session.pop("flash")
        if isinstance(flash_val, list):
            for f in flash_val:
                st.info(f)
        elif flash_val:
            st.info(str(flash_val))

    # Dismissible Alert Overlay (once per >= 70 threshold crossing)
    _render_alert_overlay(analysis)

    left, middle, right = st.columns([5, 4, 4], gap="medium")

    with left:
        conversation_panel()

    analysis = session.analyses[-1] if session.analyses else None

    with middle:
        coaching_panel(analysis)

    with right:
        knowledge_panel(analysis)
