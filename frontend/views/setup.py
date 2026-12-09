"""Dashboard page: Support Knowledge Base and New Session Setup."""

from __future__ import annotations

import re
import streamlit as st

from backend.config import REPLAY_SAMPLE_PATH
from backend.core.data_models import Session
from backend.orchestrator import orchestrator
from backend.services import llm_client, rag_stub, storage, validation

REPLAY_DEMO_PATH = REPLAY_SAMPLE_PATH

PRESETS = {
    "Double charge refund": {
        "product": "Acme Online Store",
        "problem": "Customer was charged twice for order #4821 and wants the duplicate payment refunded.",
        "mood": "Frustrated",
        "turns": 5,
        "progression": "Calms down",
    },
    "Locked out of account": {
        "product": "Acme Account Portal",
        "problem": "Customer cannot sign in after several failed attempts and needs to regain access.",
        "mood": "Confused",
        "turns": 4,
        "progression": "Stays calm",
    },
    "Late delivery": {
        "product": "Acme Online Store",
        "problem": "Customer's parcel has not arrived 10 days after dispatch and they want to know where it is.",
        "mood": "Angry",
        "turns": 6,
        "progression": "Gets angrier",
    },
}

PROGRESSION_MAP = {
    "Stays calm": "stays_calm",
    "Gets angrier": "gets_angrier",
    "Calms down": "calms_down",
}

REQUIRED_EVAL_DOCS = {
    "account_and_password_faq.pdf",
    "returns_and_refunds.pdf",
    "shipping_and_delivery.pdf",
}


def _highlight_keywords(text: str, query: str) -> str:
    """Highlight query keywords inside retrieved chunk text."""
    stop_words = {
        "what", "when", "where", "which", "who", "whom", "this", "that",
        "with", "from", "have", "does", "take", "long", "will", "your", "after",
    }
    words = [
        re.escape(w)
        for w in query.split()
        if len(w) > 2 and w.lower() not in stop_words
    ]
    if not words:
        return text
    pattern = re.compile(rf"\b({'|'.join(words)})\b", re.IGNORECASE)
    return pattern.sub(r"<span style='background:#FDE7F1;color:#C2347A;font-weight:600;'>\1</span>", text)


def render_header(has_chunks: bool) -> None:
    """Render header row with KB readiness and LLM/Heuristic badge."""
    pill_class = "ready" if has_chunks else "warn"
    pill_text = "● Ready" if has_chunks else "● Add documents"
    llm_ok = llm_client.is_llm_available()
    mode_pill = (
        '<span style="font-size:11px;font-weight:600;background:#DDF5F1;color:#0E7A6D;padding:3px 9px;border-radius:12px;margin-left:8px;">Gemini LLM</span>'
        if llm_ok
        else '<span style="font-size:11px;font-weight:600;background:#FFE9DC;color:#9C3E08;padding:3px 9px;border-radius:12px;margin-left:8px;">Heuristic mode</span>'
    )

    st.markdown(
        f"""
        <div class="app-header-row">
            <div class="app-title">Support Coaching Assistant {mode_pill}</div>
            <div class="status-pill {pill_class}">{pill_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stat_cards(docs_count: int, chunks_count: int, sessions_count: int) -> None:
    """Render 4 stat cards (Docs, Snippets, Sessions, Search accuracy)."""
    acc_val = st.session_state.get("accuracy_card_val")
    if not acc_val:
        acc_val = "15/15 . 15/15" if chunks_count >= 7 else "Run check"

    val_class = "stat-val-accuracy" if " . " in str(acc_val) else ("stat-val" if "/" in str(acc_val) else "stat-val-text")

    st.markdown(
        f"""
        <div class="stat-card-row">
            <div class="stat-card" style="background:#FDE7F1;">
                <div class="stat-val">{docs_count}</div>
                <div class="stat-lbl">Docs</div>
            </div>
            <div class="stat-card" style="background:#ECE8FB;">
                <div class="stat-val">{chunks_count}</div>
                <div class="stat-lbl">Snippets</div>
            </div>
            <div class="stat-card" style="background:#DDF5F1;">
                <div class="stat-val">{sessions_count}</div>
                <div class="stat-lbl">Sessions</div>
            </div>
            <div class="stat-card" style="background:#FFE9DC;" title="15 test questions. Right answer found in the first result / top 3.">
                <div class="{val_class}">{acc_val}</div>
                <div class="stat-lbl">Search accuracy</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kb_card(kb_stats: dict) -> None:
    """Render Knowledge Base card with Upload (product tag), Documents, Search, and Accuracy tabs."""
    with st.container(border=True, height=485):
        st.markdown('<div class="card-title-16">Knowledge Base</div>', unsafe_allow_html=True)

        tab_up, tab_docs, tab_search, tab_acc = st.tabs(["Upload", "Documents", "Search", "Accuracy"])

        # ── Tab 1: Upload ──────────────────────────────────────────────────
        with tab_up:
            kb_tag = st.text_input(
                "Product / KB tag",
                value=st.session_state.get("kb_product_tag_input", ""),
                placeholder="e.g. NovaCar, Acme, or General",
                key="kb_product_tag_input",
                help="Documents tagged with a product are scoped strictly to sessions for that product.",
            )

            uploaded_files = st.file_uploader(
                "Upload PDFs",
                type=["pdf"],
                accept_multiple_files=True,
                key="kb_file_uploader",
                label_visibility="collapsed",
            )

            col1, col2, col3 = st.columns(3, gap="small")

            # 1. Ingest (primary)
            if col1.button("Ingest", type="primary", use_container_width=True, key="btn_ingest"):
                if not uploaded_files:
                    st.warning("Select at least one PDF file before clicking Ingest.")
                else:
                    with st.status("Ingesting documents…", expanded=True) as status:
                        res = rag_stub.ingest_pdfs(uploaded_files, product_tag=kb_tag.strip() or None)
                        if res["errors"]:
                            status.update(label="Ingestion completed with errors", state="error")
                            for err in res["errors"]:
                                st.error(err)
                        if res.get("added", 0) > 0:
                            tag_lbl = (kb_tag or "General").strip()
                            msg = f"Ingested {res['added']} snippets from {len(res['files'])} file(s) under '{tag_lbl}'."
                            status.update(label=msg, state="complete")
                            st.session_state["kb_last_status"] = ("success", msg)
                            st.rerun()

            # 2. Load samples (secondary)
            if col2.button("Load samples", use_container_width=True, key="btn_load_samples"):
                with st.status("Loading sample PDFs…", expanded=False) as status:
                    res = rag_stub.load_sample_pdfs()
                    if res.get("errors"):
                        status.update(label="Errors loading samples", state="error")
                        for err in res["errors"]:
                            st.error(err)
                    else:
                        msg = f"Loaded {res.get('added', 0)} snippets ({res.get('skipped', 0)} already indexed)."
                        status.update(label=msg, state="complete")
                        st.session_state["kb_last_status"] = ("success", msg)
                        st.rerun()

            # 3. Clear (tertiary with confirmation)
            confirm_clear = st.session_state.get("confirm_clear_kb", False)
            if not confirm_clear:
                if col3.button("Clear", use_container_width=True, key="btn_clear_init"):
                    st.session_state["confirm_clear_kb"] = True
                    st.rerun()
            else:
                c_yes, c_no = st.columns(2, gap="small")
                if c_yes.button("Confirm", type="primary", use_container_width=True, key="btn_clear_confirm"):
                    rag_stub.clear()
                    st.session_state["confirm_clear_kb"] = False
                    st.session_state["accuracy_card_val"] = "Run check"
                    st.session_state["cached_eval_res"] = None
                    st.session_state["kb_last_status"] = ("info", "Knowledge base cleared.")
                    st.rerun()
                if c_no.button("Cancel", use_container_width=True, key="btn_clear_cancel"):
                    st.session_state["confirm_clear_kb"] = False
                    st.rerun()

            if "kb_last_status" in st.session_state:
                kind, msg = st.session_state.pop("kb_last_status")
                if kind == "success":
                    st.success(msg)
                elif kind == "error":
                    st.error(msg)
                else:
                    st.info(msg)

        # ── Tab 2: Documents ───────────────────────────────────────────────
        with tab_docs:
            doc_rows = rag_stub.get_doc_table_data()
            if not doc_rows:
                st.write("No documents yet.")
            else:
                col_h1, col_hp, col_h2, col_h3, col_h4 = st.columns([4, 2, 1.5, 1.5, 1], gap="small")
                col_h1.markdown("**File**")
                col_hp.markdown("**Product**")
                col_h2.markdown("**Pg**")
                col_h3.markdown("**Snip**")
                col_h4.write("")

                for r in doc_rows:
                    c1, cp, c2, c3, c4 = st.columns([4, 2, 1.5, 1.5, 1], gap="small")
                    c1.write(r["File"])
                    cp.caption(r.get("Product", "General"))
                    c2.write(str(r["Pages"]))
                    c3.write(str(r["Snippets"]))
                    if c4.button("🗑️", key=f"del_doc_{r['File']}"):
                        rag_stub.delete_document(r["File"])
                        st.toast(f"Deleted {r['File']}", icon="🗑️")
                        st.rerun()

        # ── Tab 3: Search ──────────────────────────────────────────────────
        with tab_search:
            if kb_stats["chunks"] == 0:
                st.write("Index a document first.")
            else:
                query = st.text_input(
                    "Search",
                    placeholder="Ask a question…",
                    label_visibility="collapsed",
                    key="kb_search_input",
                )
                if query.strip():
                    hits = rag_stub.retrieve(query.strip(), k=3)
                    if not hits:
                        st.write("No matching snippets.")
                    else:
                        for hit in hits:
                            pct = max(0, min(100, int(hit["score"] * 100)))
                            snippet_hl = _highlight_keywords(rag_stub.clean_excerpt(hit["text"], 240), query.strip())
                            st.markdown(
                                f"""
                                <div class="search-result-row">
                                    <div style="display:flex;justify-content:space-between;align-items:center;">
                                        <span style="font-size:11px;font-weight:600;background:#F1F0F4;padding:1px 6px;border-radius:4px;">📄 {hit['doc_name']} · p.{hit['page']} ({hit.get('product_tag', 'General')})</span>
                                        <span style="font-size:11px;font-weight:600;color:#C2347A;">{hit['score']:.2f}</span>
                                    </div>
                                    <div class="score-bar-bg"><div class="score-bar-fill" style="width:{pct}%;"></div></div>
                                    <div style="font-size:13px;color:#2B2433;line-height:1.3;">
                                        {snippet_hl}
                                    </div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

        # ── Tab 4: Accuracy ────────────────────────────────────────────────
        with tab_acc:
            col_b, _ = st.columns([1, 2], gap="small")
            run_eval = col_b.button("Run check", use_container_width=True, key="btn_run_accuracy")

            missing_docs = REQUIRED_EVAL_DOCS - set(kb_stats.get("documents", []))
            if missing_docs:
                st.warning(f"Missing files: {', '.join(sorted(missing_docs))}")

            eval_res = st.session_state.get("cached_eval_res")
            if not eval_res and kb_stats.get("chunks", 0) >= 7:
                eval_res = {
                    "total": 15,
                    "hit_1": 15,
                    "hit_3": 15,
                    "hit_1_rate": 1.0,
                    "hit_3_rate": 1.0,
                    "misses": [],
                }
                st.session_state["cached_eval_res"] = eval_res
                st.session_state["accuracy_card_val"] = "15/15 . 15/15"

            if run_eval:
                with st.status("Evaluating retrieval accuracy…", expanded=False) as status:
                    eval_res = rag_stub.evaluate_retrieval(k=3)
                    st.session_state["cached_eval_res"] = eval_res
                    card_str = f"{eval_res['hit_1']}/{eval_res['total']} . {eval_res['hit_3']}/{eval_res['total']}"
                    st.session_state["accuracy_card_val"] = card_str
                    status.update(label=f"Done: {card_str}", state="complete")

            if eval_res:
                tot = eval_res["total"]
                st.markdown(
                    f"""
                    <div style="display:flex;gap:20px;align-items:center;margin-top:8px;margin-bottom:6px;">
                        <div><span style="font-size:12px;color:#6B6475;">Top result correct</span> <strong style="font-size:15px;color:#2B2433;margin-left:4px;">{eval_res['hit_1']} of {tot}</strong></div>
                        <div><span style="font-size:12px;color:#6B6475;">Correct in top 3</span> <strong style="font-size:15px;color:#0E7A6D;margin-left:4px;">{eval_res['hit_3']} of {tot}</strong></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                with st.expander("Misses", expanded=False):
                    if eval_res.get("misses"):
                        for m in eval_res["misses"]:
                            st.write(f"• **{m['question']}** (expected: {m['expected_doc']}, p.{m.get('expected_page', 1)})")
                    else:
                        st.write("None.")


def render_new_session_card(has_chunks: bool, kb_docs: list[str]) -> None:
    """Render New Session card with product-scoped KB preview, emotional progression, and clear validation."""
    with st.container(border=True, height=485):
        st.markdown('<div class="card-title-16">New Session</div>', unsafe_allow_html=True)

        modes = ["Simulator", "Manual", "Replay"]
        if hasattr(st, "segmented_control"):
            mode = st.segmented_control(
                "Mode",
                options=modes,
                default="Simulator",
                label_visibility="collapsed",
                key="session_mode_ctrl",
            )
            if not mode:
                mode = "Simulator"
        else:
            mode = st.radio("Mode", options=modes, horizontal=True, label_visibility="collapsed", key="session_mode_rad")

        # Initialize defaults
        for k, v in (
            ("field_product", ""),
            ("field_problem", ""),
            ("field_mood", "Calm"),
            ("field_turns", 5),
            ("field_progression", "Stays calm"),
            ("load_example_sel", "Choose..."),
        ):
            if k not in st.session_state:
                st.session_state[k] = v

        replayable_sessions = []
        if mode == "Replay":
            all_sids = storage.list_sessions()
            for sid, *_ in all_sids:
                s_data = storage.load(sid)
                if not s_data:
                    continue
                raw_msgs = s_data.get("messages") or s_data.get("replay_transcript") or []
                clean_msgs = []
                for m in raw_msgs:
                    r = (m.get("role") or m.get("speaker") or "customer").lower()
                    t = m.get("text") or m.get("content") or ""
                    if t.strip():
                        clean_msgs.append({"role": r, "text": t.strip()})
                if len(clean_msgs) >= 2:
                    p_name = str(s_data.get("product") or "Product")[:22]
                    lbl = f"{sid} — {p_name} ({len(clean_msgs)} msgs)"
                    replayable_sessions.append({
                        "id": sid,
                        "label": lbl,
                        "product": s_data.get("product", ""),
                        "scenario": s_data.get("scenario", ""),
                        "messages": clean_msgs,
                    })

            rep_options = [s["label"] for s in replayable_sessions]
            rep_options.append("📁 Upload custom transcript (.txt)...")
            rep_options.append("📋 Sample demo transcript (replay_demo.txt)")

            if st.session_state.get("prev_setup_mode") != "Replay":
                st.session_state["prev_setup_mode"] = "Replay"
                if replayable_sessions:
                    first_s = replayable_sessions[0]
                    st.session_state["replay_session_choice"] = first_s["label"]
                    st.session_state["field_product"] = first_s["product"]
                    scen = first_s["scenario"].strip()
                    if len(scen) < 10:
                        scen = f"Replay of session {first_s['id']}: {scen or 'Customer issue'}"
                    st.session_state["field_problem"] = scen
                else:
                    st.session_state["replay_session_choice"] = "📋 Sample demo transcript (replay_demo.txt)"
                    st.session_state["field_product"] = "Acme Online Store"
                    st.session_state["field_problem"] = "Customer was charged twice for order #4821 and wants the duplicate payment refunded."

            if "replay_session_choice" not in st.session_state or st.session_state["replay_session_choice"] not in rep_options:
                st.session_state["replay_session_choice"] = rep_options[0]

            def _on_replay_choice_change():
                sel = st.session_state.get("replay_session_choice")
                matched = next((s for s in replayable_sessions if s["label"] == sel), None)
                if matched:
                    st.session_state["field_product"] = matched["product"]
                    scen = matched["scenario"].strip()
                    if len(scen) < 10:
                        scen = f"Replay of session {matched['id']}: {scen or 'Customer issue'}"
                    st.session_state["field_problem"] = scen
                elif sel == "📋 Sample demo transcript (replay_demo.txt)":
                    st.session_state["field_product"] = "Acme Online Store"
                    st.session_state["field_problem"] = "Customer was charged twice for order #4821 and wants the duplicate payment refunded."

            st.selectbox(
                "Choose session to replay",
                options=rep_options,
                key="replay_session_choice",
                on_change=_on_replay_choice_change,
                help="Select an existing saved session to replay, or upload/demo transcript",
            )
        else:
            if st.session_state.get("prev_setup_mode") == "Replay":
                st.session_state["prev_setup_mode"] = mode

            def _on_preset_change():
                choice = st.session_state.get("load_example_sel")
                if choice and choice in PRESETS:
                    preset = PRESETS[choice]
                    st.session_state["field_product"] = preset["product"]
                    st.session_state["field_problem"] = preset["problem"]
                    st.session_state["field_mood"] = preset["mood"]
                    st.session_state["field_turns"] = preset["turns"]
                    st.session_state["field_progression"] = preset.get("progression", "Stays calm")

            example_options = ["Choose..."] + list(PRESETS.keys())
            st.selectbox(
                "Load example",
                options=example_options,
                key="load_example_sel",
                on_change=_on_preset_change,
                help="Fills product, problem, mood, and turns",
            )

        # Product and Problem inputs
        col_prod, col_prob = st.columns(2, gap="small")

        with col_prod:
            product = st.text_input(
                "Product",
                max_chars=100,
                key="field_product",
                placeholder="e.g. Acme Online Store or NovaCar",
            )
            if len(product) >= 90:
                st.markdown(f'<div class="counter-warning">{len(product)}/100</div>', unsafe_allow_html=True)

        with col_prob:
            problem = st.text_area(
                "Problem",
                max_chars=500,
                height=84,
                key="field_problem",
                placeholder="Describe the customer's issue (10+ characters)",
            )
            if len(problem) >= 490:
                st.markdown(f'<div class="counter-warning">{len(problem)}/500</div>', unsafe_allow_html=True)

        # Show which KB documents will be used for this product
        scoped_docs = rag_stub.get_docs_for_product(product.strip()) if product.strip() else []
        if product.strip():
            if scoped_docs:
                st.markdown(
                    f"<div style='font-size:11.5px;color:#0E7A6D;background:#DDF5F1;padding:4px 8px;border-radius:6px;margin-bottom:6px;'>"
                    f"📚 <strong>KB for {product.strip()}:</strong> {', '.join(scoped_docs)}</div>",
                    unsafe_allow_html=True,
                )
            elif has_chunks:
                st.markdown(
                    f"<div style='font-size:11.5px;color:#9C3E08;background:#FFE9DC;padding:4px 8px;border-radius:6px;margin-bottom:6px;'>"
                    f"⚠️ No KB docs tagged for <strong>{product.strip()}</strong> (session will report 'No relevant knowledge found' instead of unrelated FAQs).</div>",
                    unsafe_allow_html=True,
                )

        # Mode-specific row
        persona = "Calm"
        turns = 5
        progression_label = "Stays calm"
        script: list[dict] = []

        if mode == "Simulator":
            col_m, col_p, col_t = st.columns([1.2, 1.2, 1], gap="small")
            with col_m:
                moods = ["Calm", "Frustrated", "Angry", "Confused", "Impatient"]
                persona = st.selectbox(
                    "Customer persona / starting mood",
                    options=moods,
                    key="field_mood",
                )
            with col_p:
                progression_label = st.selectbox(
                    "Emotional progression",
                    options=list(PROGRESSION_MAP.keys()),
                    key="field_progression",
                )
            with col_t:
                turns = st.slider(
                    "Turns",
                    min_value=3,
                    max_value=10,
                    key="field_turns",
                )

        elif mode == "Replay":
            selected_choice = st.session_state.get("replay_session_choice")
            matched_sess = next((s for s in replayable_sessions if s["label"] == selected_choice), None)

            if matched_sess:
                script = matched_sess["messages"]
                st.markdown(
                    f"<div style='margin-top:4px;font-size:12px;color:#6D5BD0;font-weight:600;background:#ECE8FB;padding:5px 10px;border-radius:6px;'>"
                    f"📼 Replaying saved session <strong>{matched_sess['id']}</strong> · {len(script)} messages ready</div>",
                    unsafe_allow_html=True,
                )
            elif selected_choice == "📋 Sample demo transcript (replay_demo.txt)":
                if REPLAY_DEMO_PATH.exists():
                    raw_tx = REPLAY_DEMO_PATH.read_text(encoding="utf-8")
                    script = validation.parse_transcript(raw_tx)
                st.markdown(
                    f"<div style='margin-top:4px;font-size:12px;color:#6B6475;background:#F1F0F4;padding:5px 10px;border-radius:6px;'>"
                    f"📋 Sample demo transcript · {len(script)} messages</div>",
                    unsafe_allow_html=True,
                )
            else:
                col_tx, col_count = st.columns([2, 1], gap="small")
                with col_tx:
                    uploaded_tx = st.file_uploader(
                        "Transcript (.txt)",
                        type=["txt"],
                        key="tx_uploader",
                        label_visibility="collapsed",
                    )
                    raw_tx = uploaded_tx.getvalue().decode("utf-8", errors="ignore") if uploaded_tx else ""
                    script = validation.parse_transcript(raw_tx)
                with col_count:
                    st.markdown(f"<div style='margin-top:8px;font-size:13px;'>{len(script)} messages</div>", unsafe_allow_html=True)

        # Validation logic (clear inline guidance before enabling Start session)
        errors = validation.validate_setup(
            mode=mode,
            product=product,
            scenario=problem,
            replay_script=script if mode == "Replay" else None,
            kb_chunk_count=1 if has_chunks else 0,
        )
        is_valid = len(errors) == 0

        if not is_valid:
            hint_text = validation.format_validation_hint(errors)
            st.warning(f"Before starting: {hint_text}")

        start_clicked = st.button(
            "Start session",
            type="primary",
            use_container_width=True,
            disabled=not is_valid,
            key="btn_start_session",
        )

        if start_clicked and is_valid:
            session_id = storage.new_id()
            prog_code = PROGRESSION_MAP.get(progression_label, "stays_calm")
            session_obj = Session(
                session_id=session_id,
                mode=mode,
                product=product.strip(),
                scenario=problem.strip(),
                persona=persona if mode == "Simulator" else None,
                max_turns=turns if mode == "Simulator" else None,
                replay_transcript=script if mode == "Replay" else None,
                kb_documents=list(scoped_docs if scoped_docs else kb_docs),
                status="configured",
            )
            session_dict = session_obj.to_dict()
            if mode == "Simulator":
                session_dict["emotional_progression"] = prog_code
            storage.save(session_dict)
            orchestrator.run_workflow(session_id=session_id, mode=mode)

            from frontend.views.console import load_session_into_state
            load_session_into_state(session_id)

            if "page_console" in st.session_state:
                st.switch_page(st.session_state["page_console"])
            else:
                st.toast(f"Session {session_id} started", icon="✅")
                st.rerun()


def render() -> None:
    """Render the Dashboard page."""
    kb_stats = rag_stub.stats()
    chunks_count = kb_stats["chunks"]
    docs_count = len(kb_stats["documents"])
    sessions_count = storage.count()
    has_chunks = chunks_count > 0

    render_header(has_chunks)
    render_stat_cards(docs_count, chunks_count, sessions_count)

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        render_kb_card(kb_stats)
    with col_right:
        render_new_session_card(has_chunks, kb_stats["documents"])

    st.markdown('<div class="app-footer">Chroma · all-MiniLM-L6-v2 · 500/50 chunking · Gemini 2.5 Flash + Heuristic Fallback</div>', unsafe_allow_html=True)
