"""End-to-end Milestone 4 tests across Simulator, Manual, and Replay modes."""

from __future__ import annotations

from unittest.mock import patch

from backend.core.data_models import InteractionMode, Session
from backend.services import analytics, pipeline_stub, rag_stub, storage


def test_e2e_all_three_modes_refund_scenario(tmp_path, monkeypatch):
    """Run full refund scenario (#4821 charged twice) across Simulator, Manual, Replay -> report -> analytics."""
    monkeypatch.setattr(storage, "DIR", tmp_path)
    rag_stub.load_sample_pdfs()

    scenario = "Customer was charged twice for order #4821 and wants the duplicate payment refunded."
    agent_replies = [
        "I'm very sorry about the duplicate charge on order #4821. Let me verify the transaction right away.",
        "I have confirmed the duplicate payment for #4821 and initiated a full refund to your original card.",
        "Refunds typically take 5 to 7 business days to reflect on your bank statement.",
        "Yes, I have sent the refund confirmation email and I am here if you need anything else.",
    ]

    # --- 1. Simulator Mode (4 turns) ---
    sim_id = storage.new_id()
    sim_sess = Session(
        session_id=sim_id,
        mode=InteractionMode.SIMULATOR,
        product="Acme Online Store",
        scenario=scenario,
        persona="Frustrated",
        max_turns=4,
    )
    storage.save(sim_sess)

    sim_msgs, sim_analyses, sim_tones = [], [], []
    cfg_sim = {"product": "Acme Online Store", "scenario": scenario, "persona": "Frustrated", "emotional_progression": "calms_down", "max_turns": 4}

    with patch("backend.services.llm_client.get_api_key", return_value=""):
        for t in range(4):
            cust_txt = pipeline_stub.simulate_customer(cfg_sim, t, history=sim_msgs)
            sim_msgs.append({"role": "customer", "text": cust_txt})
            a = pipeline_stub.analyze_turn(cust_txt, sim_msgs, cfg_sim)
            assert 0 <= a["frustration"] <= 100
            assert 0 <= a["risk"] <= 100
            assert "suggestion" in a and a["suggestion"]
            sim_analyses.append(a)

            tone_res = pipeline_stub.evaluate_agent_reply(
                agent_replies[t],
                customer_message=cust_txt,
                history=sim_msgs,
                policies=a["chunks"],
                product_name="Acme Online Store",
            )
            assert 0 <= tone_res["score"] <= 100
            sim_tones.append(tone_res)
            sim_msgs.append({"role": "agent", "text": agent_replies[t]})

        sim_data = storage.load(sim_id)
        sim_data.update({"messages": sim_msgs, "analyses": sim_analyses, "tone": sim_tones, "status": "completed"})
        sim_data["report"] = pipeline_stub.generate_report(sim_data)
        storage.save(sim_data)

    reloaded_sim = storage.load(sim_id)
    assert reloaded_sim["status"] == "completed"
    assert reloaded_sim["report"]["outcome"] in ("Resolved", "Partially resolved", "Unresolved", "Escalated")

    # --- 2. Manual Mode (4 turns) ---
    man_id = storage.new_id()
    man_sess = Session(session_id=man_id, mode=InteractionMode.MANUAL, product="Acme Online Store", scenario=scenario)
    storage.save(man_sess)

    manual_cust = [
        "Hi, I was charged twice for order #4821 and need a refund.",
        "Thanks, the duplicate charge was $49.99 on my card.",
        "How many business days will the refund take?",
        "Great, thank you so much!",
    ]
    man_msgs, man_analyses, man_tones = [], [], []
    cfg_man = {"product": "Acme Online Store", "scenario": scenario}

    with patch("backend.services.llm_client.get_api_key", return_value=""):
        for t in range(4):
            man_msgs.append({"role": "customer", "text": manual_cust[t]})
            a = pipeline_stub.analyze_turn(manual_cust[t], man_msgs, cfg_man)
            assert 0 <= a["frustration"] <= 100 and 0 <= a["risk"] <= 100
            man_analyses.append(a)
            tone_res = pipeline_stub.evaluate_agent_reply(agent_replies[t], customer_message=manual_cust[t], history=man_msgs, policies=a["chunks"], product_name="Acme Online Store")
            man_tones.append(tone_res)
            man_msgs.append({"role": "agent", "text": agent_replies[t]})

        man_data = storage.load(man_id)
        man_data.update({"messages": man_msgs, "analyses": man_analyses, "tone": man_tones, "status": "completed"})
        man_data["report"] = pipeline_stub.generate_report(man_data)
        storage.save(man_data)

    # --- 3. Replay Mode (4 customer turns + 4 agent turns) ---
    rep_id = storage.new_id()
    replay_script = []
    for t in range(4):
        replay_script.append({"role": "customer", "text": manual_cust[t]})
        replay_script.append({"role": "agent", "text": agent_replies[t]})
    rep_sess = Session(session_id=rep_id, mode=InteractionMode.REPLAY, product="Acme Online Store", scenario=scenario, replay_transcript=replay_script)
    storage.save(rep_sess)

    rep_msgs, rep_analyses, rep_tones = [], [], []
    with patch("backend.services.llm_client.get_api_key", return_value=""):
        for item in replay_script:
            rep_msgs.append(item)
            if item["role"] == "customer":
                a = pipeline_stub.analyze_turn(item["text"], rep_msgs, cfg_man)
                rep_analyses.append(a)
            else:
                t_res = pipeline_stub.evaluate_agent_reply(item["text"], customer_message=rep_msgs[-2]["text"], history=rep_msgs, policies=rep_analyses[-1]["chunks"], product_name="Acme Online Store")
                rep_tones.append(t_res)

        rep_data = storage.load(rep_id)
        rep_data.update({"messages": rep_msgs, "analyses": rep_analyses, "tone": rep_tones, "status": "completed"})
        rep_data["report"] = pipeline_stub.generate_report(rep_data)
        storage.save(rep_data)

    # Verify Analytics includes all 3 sessions
    agg = analytics.compute_analytics(tmp_path)
    assert agg["total_sessions"] == 3
    assert len(agg["resolution_trend"]) == 3


def test_e2e_no_crash_on_empty_kb(tmp_path, monkeypatch):
    """Verify full turn pipeline + report generation works safely with zero KB chunks."""
    monkeypatch.setattr(storage, "DIR", tmp_path)
    with patch("backend.services.rag_stub.retrieve", return_value=[]), \
         patch("backend.services.llm_client.get_api_key", return_value=""):
        msgs = [{"role": "customer", "text": "I was charged twice for order #4821."}]
        a = pipeline_stub.analyze_turn(msgs[0]["text"], msgs, {"product": "UnknownProduct"})
        assert a["chunks"] == []
        assert a["suggestion"]
        rep = pipeline_stub.generate_report({
            "session_id": "sess-nokb",
            "mode": "Manual",
            "product": "UnknownProduct",
            "messages": msgs,
            "analyses": [a],
            "tone": [],
        })
        assert rep["knowledge_usage"]["surfaced_documents"] == []
        assert 0 <= rep["resolution_quality_score"] <= 100
