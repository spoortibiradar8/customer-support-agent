"""Comprehensive tests for LLM-powered agents, fallbacks, RAG scoping, escalation fixes,
summary agent, analytics aggregation, and 3-mode 5-turn refund scenario flows.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.agents.coaching_agent import CoachingResponseAgent
from backend.agents.escalation_agent import EscalationRiskMonitorAgent
from backend.agents.intent_sentiment_agent import (
    IntentSentimentAgent,
    validate_and_align_consistency,
)
from backend.agents.knowledge_agent import KnowledgeRecommendationAgent
from backend.agents.simulator_agent import CustomerSimulatorAgent, _contains_verbatim_scenario
from backend.agents.summary_agent import PostInteractionSummaryAgent
from backend.orchestrator.escalation_schemas import EscalationRiskRequest
from backend.orchestrator.knowledge_schemas import (
    KnowledgeExecutionStatus,
    KnowledgeRecommendationRequest,
)
from backend.services import analytics_service, llm_client, pipeline_stub, rag_stub


# ---------------------------------------------------------------------------
# 1. LLM Client: Retry Once + Safe Fallback
# ---------------------------------------------------------------------------

def test_llm_client_retries_once_and_falls_back(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    from pydantic import BaseModel

    class DummyOut(BaseModel):
        value: str

    calls = {"count": 0}

    def flaky_call(**kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise TimeoutError("15s timeout")
        return '{"value": "ok"}'

    with patch("backend.services.llm_client._call_gemini_api", side_effect=flaky_call):
        res = llm_client.generate_structured(prompt="hi", schema=DummyOut, max_retries=1)
        assert res.used_llm is True
        assert res.data is not None and res.data.value == "ok"
        assert calls["count"] == 2

    # When both attempts fail, never raises; falls back cleanly
    with patch("backend.services.llm_client._call_gemini_api", side_effect=RuntimeError("API down")):
        res_fail = llm_client.generate_structured(prompt="hi", schema=DummyOut, max_retries=1)
        assert res_fail.used_llm is False
        assert res_fail.heuristic_mode is True
        assert res_fail.data is None


# ---------------------------------------------------------------------------
# 2. Customer Simulator Agent (Mocked LLM + Fallback, No Verbatim Scenario Leak)
# ---------------------------------------------------------------------------

def test_simulator_reacts_to_agent_and_never_leaks_scenario():
    scenario = "Customer was charged twice for order #4821 and wants the duplicate payment refunded."
    sim = CustomerSimulatorAgent()

    # Fallback mode (no API key)
    with patch("backend.services.llm_client.get_api_key", return_value=""):
        t0 = sim.generate_turn(
            product="Acme Online Store",
            scenario=scenario,
            persona="Frustrated",
            emotional_progression="calms_down",
            turn=0,
            history=[],
        )
        assert not _contains_verbatim_scenario(t0["message"], scenario)
        assert "#4821" in t0["message"]

        history = [
            {"role": "customer", "text": t0["message"]},
            {"role": "agent", "text": "I'm sorry about that! I have initiated your refund for #4821 and it will arrive in 5 to 7 business days."},
        ]
        t1 = sim.generate_turn(
            product="Acme Online Store",
            scenario=scenario,
            persona="Frustrated",
            emotional_progression="calms_down",
            turn=1,
            history=history,
        )
        assert t1["message"] != t0["message"]
        assert not _contains_verbatim_scenario(t1["message"], scenario)

    # Mocked LLM returning verbatim scenario -> guard catches it and falls back safely
    mock_bad_json = json.dumps({"message": scenario, "mood_state": "Frustrated", "resolved": False})
    with patch("backend.services.llm_client.get_api_key", return_value="fake-key"), \
         patch("backend.services.llm_client._call_gemini_api", return_value=mock_bad_json):
        res = sim.generate_turn(product="Acme Online Store", scenario=scenario, turn=0, history=[])
        assert not _contains_verbatim_scenario(res["message"], scenario)

    # Mocked LLM returning genuine reactive reply
    mock_good_json = json.dumps({
        "message": "Thanks for checking #4821 so fast—will I get a confirmation email for the refund?",
        "mood_state": "Calm",
        "resolved": False,
    })
    with patch("backend.services.llm_client.get_api_key", return_value="fake-key"), \
         patch("backend.services.llm_client._call_gemini_api", return_value=mock_good_json):
        res_llm = sim.generate_turn(
            product="Acme Online Store",
            scenario=scenario,
            turn=1,
            history=[
                {"role": "customer", "text": "Hey, I got double billed for order #4821."},
                {"role": "agent", "text": "I've issued the refund right away."},
            ],
        )
        assert res_llm["used_llm"] is True
        assert "confirmation email" in res_llm["message"]


# ---------------------------------------------------------------------------
# 3. Intent Persistence & Sentiment/Frustration Consistency Validator
# ---------------------------------------------------------------------------

def test_intent_persists_across_followup_turns():
    agent = IntentSentimentAgent()
    history = [
        {"role": "customer", "text": "I was charged twice for order #4821 and want a refund."},
        {"role": "agent", "text": "Let me check that billing entry for you."},
    ]
    # Follow-up with no explicit 'refund' keyword
    with patch("backend.services.llm_client.get_api_key", return_value=""):
        res = agent.analyze(
            message="I tried refreshing my bank app but it's still the same.",
            history=history,
            product="Acme Online Store",
        )
    assert res["intent"] == "Refund / billing"

    # Even if mocked LLM returns 'General inquiry' on a follow-up, persistence keeps prior intent
    bad_llm = json.dumps({
        "intent": "General inquiry",
        "secondary_intents": [],
        "sentiment": "Negative",
        "emotion": "Frustrated",
        "frustration_score": 55,
        "satisfaction_trend": "Declining",
        "rationale": "Customer is still experiencing the same issue.",
    })
    with patch("backend.services.llm_client.get_api_key", return_value="fake-key"), \
         patch("backend.services.llm_client._call_gemini_api", return_value=bad_llm):
        res_llm = agent.analyze(
            message="I tried that but it's still the same.",
            history=history,
            product="Acme Online Store",
        )
    assert res_llm["intent"] == "Refund / billing"


def test_sentiment_frustration_consistency_validator():
    # Contradiction 1: frustration=48% labelled Neutral with Declining trend -> corrected to Negative / Frustrated
    sent, emo, score, trend = validate_and_align_consistency(
        sentiment="Neutral",
        emotion="Neutral",
        frustration_score=48,
        satisfaction_trend="Declining",
    )
    assert sent == "Negative"
    assert emo == "Frustrated"
    assert score == 48

    # Contradiction 2: high frustration 82% labelled Satisfied/Positive -> corrected to Negative / Angry
    sent2, emo2, score2, _ = validate_and_align_consistency(
        sentiment="Positive",
        emotion="Satisfied",
        frustration_score=82,
        satisfaction_trend="Declining",
    )
    assert sent2 == "Negative"
    assert emo2 == "Angry"
    assert score2 == 82


# ---------------------------------------------------------------------------
# 4. Knowledge Threshold & Product Scoping
# ---------------------------------------------------------------------------

def test_retrieval_threshold_rejects_weak_and_out_of_domain():
    agent = KnowledgeRecommendationAgent(min_score_threshold=0.35)
    weak_hits = [
        {"text": "Shipping takes 3 to 5 days.", "doc_name": "shipping.pdf", "page": 1, "score": 0.24}
    ]
    with patch("backend.services.rag_stub.retrieve", return_value=weak_hits):
        resp = agent.recommend(KnowledgeRecommendationRequest(message="How do I bake sourdough bread?"))
    assert resp.status == KnowledgeExecutionStatus.NO_MATCH
    assert resp.no_match is True
    assert resp.passages == []


def test_product_scoping_blocks_acme_leakage_for_novacar(tmp_path, monkeypatch):
    monkeypatch.setattr(rag_stub, "KB_PRODUCT_MAP_PATH", tmp_path / "kb_products.json")
    rag_stub.set_doc_product_tag("returns_and_refunds.pdf", "Acme")
    rag_stub.set_doc_product_tag("novacar_warranty.pdf", "NovaCar")

    with patch("backend.services.rag_stub.stats", return_value={"documents": ["novacar_warranty.pdf", "returns_and_refunds.pdf"]}):
        novacar_docs = rag_stub.get_docs_for_product("NovaCar EV")
        assert novacar_docs == ["novacar_warranty.pdf"]
        assert "returns_and_refunds.pdf" not in novacar_docs

        # Unrelated product with no matching PDFs gets empty list (no Acme fallback!)
        unknown_docs = rag_stub.get_docs_for_product("QuantumPhone")
        assert unknown_docs == []


# ---------------------------------------------------------------------------
# 5. Escalation Risk Monitor False-Trigger Fix
# ---------------------------------------------------------------------------

def test_escalation_repeat_contact_fatigue_no_false_trigger():
    esc = EscalationRiskMonitorAgent()
    # Turn 3 in the same chat with calm/mildly annoyed follow-up WITHOUT prior-contact cues
    req_normal = EscalationRiskRequest(
        message="Here is my order number #4821, let me know when you check it.",
        history=[
            {"role": "customer", "text": "Hi, I have a billing issue."},
            {"role": "agent", "text": "Sure, can you share your order ID?"},
            {"role": "customer", "text": "Let me look it up."},
            {"role": "agent", "text": "Take your time."},
        ],
        frustration_score=45,
        turn_count=3,
    )
    resp_normal = esc.analyze(req_normal)
    assert "REPEAT_CONTACT_FATIGUE" not in resp_normal.warning_flags

    # Genuine repeat contact ("third time" / "contacted again") DOES trigger REPEAT_CONTACT_FATIGUE
    req_repeat = EscalationRiskRequest(
        message="This is the third time I'm contacting you and nothing has changed!",
        history=[{"role": "customer", "text": "Still waiting."}],
        frustration_score=65,
        turn_count=2,
    )
    resp_repeat = esc.analyze(req_repeat)
    assert "REPEAT_CONTACT_FATIGUE" in resp_repeat.warning_flags


# ---------------------------------------------------------------------------
# 6. Coaching Evaluation Score Consistency
# ---------------------------------------------------------------------------

def test_coaching_score_matches_dimension_sum():
    coach = CoachingResponseAgent()
    res = coach.evaluate_reply(
        "I'm very sorry for the delay on order #4821. Let me check the refund status and update you within 24 hours.",
        customer_message="Where is my refund for order #4821?",
        product_name="Acme Online Store",
    )
    dims = res["dimensions"]
    assert sum(d["earned"] for d in dims) == res["earned_points"]
    assert sum(d["max"] for d in dims) == res["possible_points"]
    expected = int(round((res["earned_points"] / res["possible_points"]) * 100))
    assert res["score"] == expected
    for d in dims:
        assert f"({d['earned']}/{d['max']})" in d["note"]
    assert len(res["what_did_well"]) >= 1
    assert len(res["what_to_improve"]) >= 1
    assert len(res["rewritten_reply"]) >= 10


# ---------------------------------------------------------------------------
# 7. Summary Agent Schema & Analytics Aggregation
# ---------------------------------------------------------------------------

def test_summary_agent_output_schema():
    agent = PostInteractionSummaryAgent()
    session_data = {
        "session_id": "sess-sum01",
        "product": "Acme Online Store",
        "mode": "Simulator",
        "scenario": "Charged twice for order #4821.",
        "messages": [
            {"role": "customer", "text": "I was charged twice for order #4821."},
            {"role": "agent", "text": "I'm sorry about that! I've initiated your refund for #4821 today."},
            {"role": "customer", "text": "Thank you so much, how many days will it take?"},
            {"role": "agent", "text": "Refunds appear within 5 to 7 business days on your original card."},
        ],
        "analyses": [
            {"intent": "Refund / billing", "emotion": "Frustrated", "sentiment": "Negative", "frustration": 55, "risk": 52},
            {"intent": "Refund / billing", "emotion": "Satisfied", "sentiment": "Positive", "frustration": 10, "risk": 10},
        ],
        "tone": [
            {"score": 90, "notes": ["Empathy (15/15)"]},
            {"score": 95, "notes": ["Accuracy (15/15)"]},
        ],
    }
    with patch("backend.services.llm_client.get_api_key", return_value=""):
        report = agent.generate_summary(session_data)

    assert len(report["summary"]) >= 20
    assert report["resolution_status"] in ("Resolved", "Unresolved", "Escalated")
    bd = report["score_breakdown"]
    assert sum(bd.values()) == report["resolution_quality_score"]
    assert set(bd.keys()) == {"empathy", "accuracy", "policy_adherence", "resolution", "tone"}
    assert set(report["key_moments"].keys()) == {"best_reply", "missed_opportunity", "risk_spike_point"}
    assert 1 <= len(report["recommendations"]) <= 5
    # Personalized recommendation quotes an actual agent reply
    assert any("refund" in r.lower() for r in report["recommendations"])


def test_analytics_aggregation_and_empty_handling(tmp_path):
    empty_res = analytics_service.compute_analytics(tmp_path)
    assert empty_res["total_sessions"] == 0

    for i in range(6):
        s_file = tmp_path / f"sess-an{i}.json"
        s_file.write_text(
            json.dumps({
                "session_id": f"sess-an{i}",
                "mode": "Simulator",
                "product": "Acme Online Store",
                "created_at": f"2026-12-0{i+1}T10:00:00+05:30",
                "messages": [
                    {"role": "customer", "text": "Where is my refund?"},
                    {"role": "agent", "text": "I am sorry, let me refund order #4821 now."},
                ],
                "analyses": [
                    {
                        "intent": "Refund / billing",
                        "emotion": "Frustrated",
                        "frustration": 60 - i * 5,
                        "risk": 75 if i == 0 else 40,
                        "warning_flags": ["FINANCIAL_FRAUD_DISPUTE"] if i == 0 else [],
                        "requires_supervisor": i == 0,
                        "chunks": [] if i == 2 else [{"doc_name": "returns_and_refunds.pdf"}],
                    }
                ],
                "tone": [{"score": 70 + i * 3, "notes": []}],
            }),
            encoding="utf-8",
        )

    agg = analytics_service.compute_analytics(tmp_path)
    assert agg["total_sessions"] == 6
    assert agg["escalated_count"] == 1
    assert agg["avg_tone_score"] > 70
    assert agg["top_intents"][0]["intent"] == "Refund / billing"
    assert len(agg["knowledge_gaps"]) == 1
    assert agg["improvement"]["has_comparison"] is True


# ---------------------------------------------------------------------------
# 8. End-to-End 5-Turn Refund Flow Across All 3 Modes (Simulator, Manual, Replay)
# ---------------------------------------------------------------------------

def test_refund_scenario_all_three_modes_five_turns_no_irrelevant_kb():
    """Run a 5-turn refund scenario (#4821 charged twice) across Simulator, Manual, and Replay."""
    rag_stub.load_sample_pdfs()
    scenario = "Customer was charged twice for order #4821 and wants the duplicate payment refunded."
    cfg = {
        "product": "Acme Online Store",
        "scenario": scenario,
        "persona": "Frustrated",
        "emotional_progression": "calms_down",
        "max_turns": 5,
    }

    agent_replies = [
        "I'm very sorry you were charged twice for order #4821. Let me verify the duplicate payment and start the refund now.",
        "I've confirmed the duplicate charge on #4821 and initiated a full refund to your original payment method.",
        "Refunds typically take 5 to 7 business days to reflect on your bank statement.",
        "Yes, I have sent the refund confirmation receipt to your email address.",
        "You're very welcome! Please reach out anytime if you need anything else.",
    ]

    with patch("backend.services.llm_client.get_api_key", return_value=""):
        # --- Mode 1: Simulator (5 turns) ---
        sim_history = []
        for turn in range(5):
            cust_msg = pipeline_stub.simulate_customer(cfg, turn, history=sim_history)
            assert not _contains_verbatim_scenario(cust_msg, scenario)
            sim_history.append({"role": "customer", "text": cust_msg})
            analysis = pipeline_stub.analyze_turn(cust_msg, sim_history, cfg)
            assert "Account And Password Faq" not in analysis["suggestion"]
            for ch in analysis["chunks"]:
                assert ch["doc_name"] != "account_and_password_faq.pdf"
            sim_history.append({"role": "agent", "text": agent_replies[turn]})
        assert len([m for m in sim_history if m["role"] == "customer"]) == 5

        # --- Mode 2: Manual (5 turns) ---
        manual_cust_msgs = [
            "Hi, I noticed I was charged twice for order #4821 on Acme Online Store.",
            "Yes, the duplicate charge was $49.99 on my Visa card.",
            "How many days will it take for the refund to show up?",
            "Will I receive an email confirmation for order #4821?",
            "Great, thank you for resolving that!",
        ]
        man_history = []
        for turn in range(5):
            man_history.append({"role": "customer", "text": manual_cust_msgs[turn]})
            analysis = pipeline_stub.analyze_turn(manual_cust_msgs[turn], man_history, cfg)
            assert "Account And Password Faq" not in analysis["suggestion"]
            for ch in analysis["chunks"]:
                assert ch["doc_name"] != "account_and_password_faq.pdf"
            man_history.append({"role": "agent", "text": agent_replies[turn]})
        assert len([m for m in man_history if m["role"] == "customer"]) == 5

        # --- Mode 3: Replay (5 customer turns + agent turns) ---
        replay_script = []
        for i in range(5):
            replay_script.append({"role": "customer", "text": manual_cust_msgs[i]})
            replay_script.append({"role": "agent", "text": agent_replies[i]})

        rep_history = []
        rep_analyses = []
        rep_tones = []
        for item in replay_script:
            rep_history.append(item)
            if item["role"] == "customer":
                a = pipeline_stub.analyze_turn(item["text"], rep_history, cfg)
                for ch in a["chunks"]:
                    assert ch["doc_name"] != "account_and_password_faq.pdf"
                rep_analyses.append(a)
            else:
                t = pipeline_stub.evaluate_agent_reply(
                    item["text"],
                    customer_message=rep_history[-2]["text"],
                    history=rep_history,
                    policies=rep_analyses[-1]["chunks"],
                    product_name=cfg["product"],
                )
                rep_tones.append(t)
        assert len(rep_analyses) == 5
        assert len(rep_tones) == 5


def test_rude_agent_raises_frustration_and_no_repeated_welcome_greeting():
    """Verify rude/vague replies raise frustration and Turn 2+ never repeats welcome greeting."""
    scenario = "Customer cannot sign in after several failed attempts and needs to regain access."
    cfg = {
        "product": "keyboard",
        "scenario": scenario,
        "persona": "Confused",
        "emotional_progression": "stays_calm",
        "max_turns": 5,
    }
    with patch("backend.services.llm_client.get_api_key", return_value=""):
        hist = []
        m0 = pipeline_stub.simulate_customer(cfg, 0, history=hist)
        assert not _contains_verbatim_scenario(m0, scenario)
        hist.append({"role": "customer", "text": m0})
        a0 = pipeline_stub.analyze_turn(m0, hist, cfg)

        # Turn 2: customer confused follow-up should NOT repeat welcome greeting
        hist.append({"role": "agent", "text": a0["suggestion"]})
        m1 = "Sorry, I don't understand what you mean. Where do I find that?"
        hist.append({"role": "customer", "text": m1})
        a1 = pipeline_stub.analyze_turn(m1, hist, cfg)
        assert not a1["suggestion"].lower().startswith("hello, thank you for contacting")
        assert a1["suggestion"] != a0["suggestion"]

        # Turn 3: rude agent reply -> customer pushes back & frustration RISES
        hist.append({"role": "agent", "text": "r u stupid"})
        m2 = pipeline_stub.simulate_customer(cfg, 2, history=hist)
        assert "thank" not in m2.lower()
        assert "supervisor" in m2.lower() or "manager" in m2.lower() or "unacceptable" in m2.lower()
        hist.append({"role": "customer", "text": m2})
        a2 = pipeline_stub.analyze_turn(m2, hist, cfg)
        assert a2["frustration"] > a1["frustration"]


def test_novacart_pushback_never_quotes_page4_coaching_header():
    """Ensure internal PDF headers/training tips never leak into Suggested Response and pushback raises frustration."""
    coach = CoachingResponseAgent(min_policy_score=0.35)
    bad_page4_chunk = {
        "text": (
            "NovaCart | Sample Support Knowledge Base Page 4 Acknowledge the impact: "
            "'I understand why this delay is frustrating.' Take ownership: 'I will review the tracking history "
            "and raise an investigation if needed.' Give a concrete next step: explain what will be checked."
        ),
        "doc_name": "NovaCart_Customer_Support_Knowledge_Base.pdf",
        "source": "NovaCart_Customer_Support_Knowledge_Base.pdf",
        "page": 4,
        "score": 0.52,
    }
    good_warranty_chunk = {
        "text": (
            "Eligible electronic products include a 12-month limited warranty from the delivery date. "
            "To request warranty service, collect the order ID, product serial number, purchase date and a description of the fault."
        ),
        "doc_name": "NovaCart_Customer_Support_Knowledge_Base.pdf",
        "source": "NovaCart_Customer_Support_Knowledge_Base.pdf",
        "page": 3,
        "score": 0.50,
    }

    history = [
        {"role": "customer", "text": "Hi, I'm contacting support regarding an issue I'm having with NovaCart Laptop."},
        {"role": "agent", "text": "Thanks for reaching out about NovaCart Laptop."},
        {"role": "customer", "text": "That didn't answer my question at all—my NovaCart Laptop issue still isn't fixed. What are you actually going to do to resolve it?"},
    ]

    # 1. Sentiment/frustration must recognize pushback as Negative / Frustrated (never Neutral / Improving)
    intent_agent = IntentSentimentAgent()
    with patch("backend.services.llm_client.get_api_key", return_value=""):
        sent_res = intent_agent.analyze(
            message=history[-1]["text"],
            history=history,
            product="NovaCart Laptop",
            cfg={"analyses": [{"intent": "Technical issue", "frustration": 36}]},
        )
    assert sent_res["sentiment"] == "Negative"
    assert sent_res["emotion"] in ("Frustrated", "Angry")
    assert sent_res["frustration_score"] >= 48
    assert sent_res["satisfaction_trend"] == "Declining"

    # 2. Suggestion must NEVER quote Page 4 header or 'Acknowledge the impact:' / 'Take ownership:'
    with patch("backend.services.llm_client.get_api_key", return_value=""):
        sugg = coach.suggest_response(
            customer_text=history[-1]["text"],
            session={"product": "NovaCart Laptop"},
            history=history,
            intent="Technical issue",
            emotion=sent_res["emotion"],
            policy_chunks=[bad_page4_chunk, good_warranty_chunk],
        )
    assert "Sample Support Knowledge Base" not in sugg
    assert "Acknowledge the impact" not in sugg
    assert "Take ownership:" not in sugg
    assert "sorry" in sugg.lower() or "apologize" in sugg.lower()
    assert "order id" in sugg.lower() or "serial" in sugg.lower()


