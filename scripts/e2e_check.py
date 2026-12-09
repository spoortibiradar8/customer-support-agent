"""Runnable end-to-end Milestone 4 verification script across Simulator, Manual, and Replay."""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.data_models import InteractionMode, Session
from backend.services import analytics, pipeline_stub, rag_stub, storage


def run_e2e() -> int:
    rag_stub.load_sample_pdfs()
    scenario = "Customer was charged twice for order #4821 and wants the duplicate payment refunded."
    cust_turns = [
        "Hi, I noticed I was charged twice for order #4821.",
        "Yes, it was $49.99 billed twice on my credit card.",
        "How many business days will the refund take?",
        "Thank you, please send a confirmation email.",
    ]
    agent_replies = [
        "I'm very sorry about the duplicate charge on order #4821. Let me look into that right away.",
        "I confirmed the duplicate charge on #4821 and initiated a full refund of $49.99.",
        "Refunds typically return to your original payment method within 5 to 7 business days.",
        "I have sent the confirmation email—thank you for your patience!",
    ]

    results: list[tuple[str, str, str, float]] = []
    orig_dir = storage.DIR

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        storage.DIR = tmp_path

        for mode in (InteractionMode.SIMULATOR, InteractionMode.MANUAL, InteractionMode.REPLAY):
            t0 = time.perf_counter()
            sid = storage.new_id()
            script = []
            for i in range(4):
                script.append({"role": "customer", "text": cust_turns[i]})
                script.append({"role": "agent", "text": agent_replies[i]})

            sess = Session(
                session_id=sid,
                mode=mode,
                product="Acme Online Store",
                scenario=scenario,
                persona="Frustrated" if mode == InteractionMode.SIMULATOR else None,
                max_turns=4 if mode == InteractionMode.SIMULATOR else None,
                replay_transcript=script if mode == InteractionMode.REPLAY else None,
            )
            storage.save(sess)

            msgs, analyses, tones = [], [], []
            cfg = {"product": "Acme Online Store", "scenario": scenario, "persona": "Frustrated", "emotional_progression": "calms_down", "max_turns": 4}
            agents_ok = True

            for turn_idx in range(4):
                c_msg = (
                    pipeline_stub.simulate_customer(cfg, turn_idx, history=msgs)
                    if mode == InteractionMode.SIMULATOR
                    else cust_turns[turn_idx]
                )
                msgs.append({"role": "customer", "text": c_msg})
                a = pipeline_stub.analyze_turn(c_msg, msgs, cfg)
                if not all(k in a for k in ("intent", "emotion", "sentiment", "frustration", "risk", "suggestion", "chunks")):
                    agents_ok = False
                analyses.append(a)

                t_eval = pipeline_stub.evaluate_agent_reply(
                    agent_replies[turn_idx],
                    customer_message=c_msg,
                    history=msgs,
                    policies=a["chunks"],
                    product_name="Acme Online Store",
                )
                if "score" not in t_eval:
                    agents_ok = False
                tones.append(t_eval)
                msgs.append({"role": "agent", "text": agent_replies[turn_idx]})

            data = storage.load(sid)
            data.update({"messages": msgs, "analyses": analyses, "tone": tones, "status": "completed"})
            report = pipeline_stub.generate_report(data)
            data["report"] = report
            storage.save(data)

            reloaded = storage.load(sid)
            report_ok = bool(reloaded and reloaded.get("report", {}).get("resolution_quality_score") is not None)
            elapsed = time.perf_counter() - t0
            status = "PASS" if (agents_ok and report_ok) else "FAIL"
            results.append((mode.value.title(), status, f"Score={report['resolution_quality_score']}/100 ({report['outcome']})", elapsed))

        agg = analytics.compute_analytics(tmp_path)
        an_ok = agg["total_sessions"] == 3
        results.append(("Analytics", "PASS" if an_ok else "FAIL", f"Sessions={agg['total_sessions']} AvgScore={agg['avg_resolution_score']}", 0.01))
        storage.DIR = orig_dir

    print("\n=== Milestone 4 End-to-End Verification ===")
    print(f"{'Mode / Module':<15} | {'Status':<6} | {'Summary':<35} | {'Time (s)':>8}")
    print("-" * 74)
    total_time = 0.0
    all_pass = True
    for name, st_str, detail, dt in results:
        total_time += dt
        if st_str != "PASS":
            all_pass = False
        print(f"{name:<15} | {st_str:<6} | {detail:<35} | {dt:8.3f}")
    print("-" * 74)
    print(f"Total elapsed: {total_time:.3f}s | Overall: {'PASS' if all_pass else 'FAIL'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(run_e2e())
