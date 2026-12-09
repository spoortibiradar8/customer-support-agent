"""Pure cross-session Performance Analytics aggregation service (Milestone 4).

Contains zero Streamlit imports so all aggregation, filtering, trend,
knowledge-gap, and demo-data generation logic is directly unit-testable.
"""

from __future__ import annotations

import json
import re
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from backend.agents.summary_agent import PostInteractionSummaryAgent
from backend.config import RAG_RELEVANCE_THRESHOLD, SESSIONS_DIR
from backend.services import storage

_summary_agent = PostInteractionSummaryAgent()

TONE_DIMENSIONS = [
    "Empathy",
    "Tone",
    "Clarity",
    "Relevance",
    "Accuracy",
    "Actionability",
    "Personalization",
    "Professionalism",
]


def _parse_iso_date(ts_str: str | None) -> datetime | None:
    if not ts_str:
        return None
    try:
        return datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
    except Exception:
        return None


def _extract_dimension_scores(tones: list[dict[str, Any]]) -> dict[str, list[float]]:
    """Extract normalized 0-100 scores per coaching dimension across tone entries."""
    dim_buckets: dict[str, list[float]] = defaultdict(list)
    for t in tones:
        if not isinstance(t, dict):
            continue
        dims = t.get("dimensions")
        if isinstance(dims, list) and dims:
            for d in dims:
                if not isinstance(d, dict):
                    continue
                name = str(d.get("name", "")).strip()
                mx = float(d.get("max", 0) or 0)
                if name and mx > 0:
                    dim_buckets[name].append(round((float(d.get("earned", 0)) / mx) * 100.0, 1))
            continue

        # Fallback: parse 'Empathy (15/15): ...' from notes
        for note in t.get("notes") or []:
            note_str = str(note)
            for dim_name in TONE_DIMENSIONS:
                if dim_name.lower() in note_str.lower():
                    m = re.search(r"\((\d+)\s*/\s*(\d+)\)", note_str)
                    if m and int(m.group(2)) > 0:
                        dim_buckets[dim_name].append(round((int(m.group(1)) / int(m.group(2))) * 100.0, 1))
                    break
    return dim_buckets


def _safe_indexed_docs() -> list[str]:
    """Safely inspect currently indexed KB documents without failing if vector DB is unavailable."""
    try:
        from backend.services import rag_stub

        return list(rag_stub.stats().get("documents") or [])
    except Exception:
        return []


def compute_analytics(
    sessions_dir: Path | None = None,
    *,
    mode_filter: str | None = None,
    product_filter: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    relevance_threshold: float = RAG_RELEVANCE_THRESHOLD,
    indexed_documents: list[str] | None = None,
) -> dict[str, Any]:
    """Aggregate saved sessions into KPIs, trends, triggers, intents, gaps, and deltas."""
    target_dir = sessions_dir or SESSIONS_DIR
    if not target_dir.exists():
        return _empty_analytics(indexed_documents=indexed_documents)

    files = sorted(target_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        return _empty_analytics(indexed_documents=indexed_documents)

    start_dt = _parse_iso_date(start_date)
    end_dt = _parse_iso_date(end_date)

    raw_valid_records: list[dict[str, Any]] = []
    available_modes: set[str] = set()
    available_products: set[str] = set()

    for fp in files:
        # Ignore test files (e.g. test-rep.json, test-*.json)
        if fp.stem.startswith("test-"):
            continue
        try:
            raw = json.loads(fp.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                continue
            data = storage._normalize_session_dict(raw, fp.stem)
        except Exception:
            continue

        messages = data.get("messages") or []
        analyses = data.get("analyses") or []
        tones = data.get("tone") or []
        if not messages and not analyses:
            continue

        mode = str(data.get("mode") or "Simulator")
        product = str(data.get("product") or "Unknown")
        available_modes.add(mode)
        available_products.add(product)

        # Apply filters
        if mode_filter and mode_filter.lower() != "all" and mode.lower() != mode_filter.lower():
            continue
        if product_filter and product_filter.lower() != "all" and product.lower() != product_filter.lower():
            continue

        created_dt = _parse_iso_date(data.get("created_at"))
        if created_dt:
            c_date = created_dt.date()
            if start_dt and c_date < start_dt.date():
                continue
            if end_dt and c_date > end_dt.date():
                continue

        # Reuse persisted Milestone 4 report or compute safely
        report = data.get("report")
        if not isinstance(report, dict) or "resolution_quality_score" not in report:
            report = _summary_agent.generate_report(data).model_dump()

        res_score = int(report.get("resolution_quality_score", 0))
        sess_tones = [int(t["score"]) for t in tones if isinstance(t, dict) and "score" in t]
        avg_sess_tone = round(sum(sess_tones) / len(sess_tones), 1) if sess_tones else None

        peak_risk = max((int(a.get("risk", 0)) for a in analyses if isinstance(a, dict)), default=0)
        any_sup = any(bool(a.get("requires_supervisor")) for a in analyses if isinstance(a, dict))
        is_escalated = peak_risk >= 70 or any_sup

        cust_turns_cnt = (
            len(analyses)
            if analyses
            else sum(1 for m in messages if isinstance(m, dict) and (m.get("role") or "").lower() in ("customer", "user"))
        )
        avg_frust = (
            round(sum(int(a.get("frustration", 0)) for a in analyses if isinstance(a, dict)) / len(analyses), 1)
            if analyses
            else None
        )

        dim_scores = _extract_dimension_scores(tones)

        raw_valid_records.append({
            "data": data,
            "session_id": data["session_id"],
            "created_at": str(data.get("created_at") or ""),
            "mode": mode,
            "product": product,
            "resolution_score": res_score,
            "avg_tone": avg_sess_tone,
            "sess_tones": sess_tones,
            "peak_risk": peak_risk,
            "avg_frustration": avg_frust,
            "escalated": is_escalated,
            "customer_turns": cust_turns_cnt,
            "dim_scores": dim_scores,
        })

    if not raw_valid_records:
        out = _empty_analytics(indexed_documents=indexed_documents)
        out["available_modes"] = sorted(available_modes)
        out["available_products"] = sorted(available_products)
        return out

    # Chronological order for trends and last-5 vs prev-5 comparison
    raw_valid_records.sort(key=lambda r: r["created_at"])

    flag_counter: Counter[str] = Counter()
    intent_counter: Counter[str] = Counter()
    intent_risks: dict[str, list[int]] = defaultdict(list)
    high_risk_phrases: Counter[str] = Counter()
    surfaced_docs_set: set[str] = set()
    knowledge_gaps: list[dict[str, Any]] = []
    gaps_by_intent: Counter[str] = Counter()
    all_tone_scores: list[int] = []
    all_dim_buckets: dict[str, list[float]] = defaultdict(list)
    escalated_count = 0

    for rec in raw_valid_records:
        data = rec["data"]
        analyses = data.get("analyses") or []
        messages = data.get("messages") or []
        all_tone_scores.extend(rec["sess_tones"])
        if rec["escalated"]:
            escalated_count += 1

        for d_name, vals in rec["dim_scores"].items():
            all_dim_buckets[d_name].extend(vals)

        cust_msgs = [
            m.get("text", "")
            for m in messages
            if isinstance(m, dict) and (m.get("role") or "").lower() in ("customer", "user")
        ]

        for idx, a in enumerate(analyses):
            if not isinstance(a, dict):
                continue
            intent = str(a.get("intent") or "General inquiry")
            risk_val = int(a.get("risk", 0))
            intent_counter[intent] += 1
            intent_risks[intent].append(risk_val)

            for fl in a.get("warning_flags") or []:
                flag_counter[str(fl)] += 1

            # Collect phrases/cues that led to high risk
            if risk_val >= 70:
                for fd in a.get("flag_details") or []:
                    if isinstance(fd, dict):
                        for cue in fd.get("matched_cues") or []:
                            high_risk_phrases[f"{cue} ({intent})"] += 1
                if not a.get("flag_details"):
                    high_risk_phrases[f"High frustration in {intent}"] += 1

            chunks = a.get("chunks") or []
            has_scored = any(isinstance(c, dict) and c.get("score") is not None for c in chunks)
            top_score = max(
                (float(c.get("score", 0.0)) for c in chunks if isinstance(c, dict) and c.get("score") is not None),
                default=0.0,
            )
            for c in chunks:
                if isinstance(c, dict):
                    doc = c.get("doc_name") or c.get("source")
                    if doc:
                        surfaced_docs_set.add(str(doc))

            if len(chunks) == 0 or (has_scored and top_score < relevance_threshold):
                query_txt = cust_msgs[idx] if idx < len(cust_msgs) else str(a.get("kb_query") or "")
                gaps_by_intent[intent] += 1
                if query_txt:
                    knowledge_gaps.append({
                        "session_id": rec["session_id"],
                        "product": rec["product"],
                        "intent": intent,
                        "top_score": round(top_score, 3),
                        "query": query_txt[:140],
                    })

    total_sessions = len(raw_valid_records)
    avg_resolution_score = round(sum(r["resolution_score"] for r in raw_valid_records) / total_sessions, 1)
    avg_tone_score = round(sum(all_tone_scores) / len(all_tone_scores), 1) if all_tone_scores else 0.0
    escalation_rate = round((escalated_count / total_sessions) * 100.0, 1)
    avg_customer_turns = round(sum(r["customer_turns"] for r in raw_valid_records) / total_sessions, 1)

    intent_distribution = [
        {
            "intent": intent,
            "count": count,
            "avg_risk": round(sum(intent_risks[intent]) / len(intent_risks[intent]), 1),
        }
        for intent, count in intent_counter.most_common()
    ]

    gaps_grouped = [
        {"intent": intent, "count": cnt}
        for intent, cnt in gaps_by_intent.most_common()
    ]

    docs_universe = indexed_documents if indexed_documents is not None else _safe_indexed_docs()
    documents_never_surfaced = sorted([d for d in docs_universe if d not in surfaced_docs_set])

    dimension_averages = [
        {
            "dimension": dim,
            "avg_score": round(sum(all_dim_buckets[dim]) / len(all_dim_buckets[dim]), 1),
        }
        for dim in TONE_DIMENSIONS
        if all_dim_buckets.get(dim)
    ]

    # Improvement indicators: last 5 vs previous 5
    recent_5 = raw_valid_records[-5:]
    prev_5 = raw_valid_records[-10:-5]

    def _avg_field(items: list[dict[str, Any]], key: str) -> float | None:
        vals = [i[key] for i in items if i.get(key) is not None]
        return round(sum(vals) / len(vals), 1) if vals else None

    recent_res = _avg_field(recent_5, "resolution_score")
    prev_res = _avg_field(prev_5, "resolution_score")
    recent_tone = _avg_field(recent_5, "avg_tone")
    prev_tone = _avg_field(prev_5, "avg_tone")
    recent_risk = _avg_field(recent_5, "peak_risk")
    prev_risk = _avg_field(prev_5, "peak_risk")
    recent_frust = _avg_field(recent_5, "avg_frustration")
    prev_frust = _avg_field(prev_5, "avg_frustration")

    res_delta = round(recent_res - prev_res, 1) if (recent_res is not None and prev_res is not None) else None
    tone_delta = round(recent_tone - prev_tone, 1) if (recent_tone is not None and prev_tone is not None) else None
    risk_delta = round(recent_risk - prev_risk, 1) if (recent_risk is not None and prev_risk is not None) else None
    frust_delta = round(recent_frust - prev_frust, 1) if (recent_frust is not None and prev_frust is not None) else None

    # Check per-dimension improvement (e.g., Empathy improved by X points)
    insights: list[str] = []
    if prev_5:
        if res_delta is not None:
            direction = "improved" if res_delta >= 0 else "dropped"
            insights.append(f"Resolution quality {direction} by {res_delta:+.1f} points (last 5 vs previous 5).")
        if tone_delta is not None:
            direction = "improved" if tone_delta >= 0 else "dropped"
            insights.append(f"Agent tone & clarity {direction} by {tone_delta:+.1f} points.")
        if risk_delta is not None:
            direction = "decreased" if risk_delta <= 0 else "increased"
            insights.append(f"Peak escalation risk {direction} by {abs(risk_delta):.1f}%.")

        for dim_name in ("Empathy", "Actionability", "Clarity"):
            r_vals = [v for r in recent_5 for v in r["dim_scores"].get(dim_name, [])]
            p_vals = [v for r in prev_5 for v in r["dim_scores"].get(dim_name, [])]
            if r_vals and p_vals:
                d_val = round((sum(r_vals) / len(r_vals)) - (sum(p_vals) / len(p_vals)), 1)
                if abs(d_val) >= 2.0:
                    verb = "improved" if d_val > 0 else "declined"
                    insights.append(f"{dim_name} {verb} by {abs(d_val):.1f} points.")

    improvement = {
        "has_comparison": bool(prev_5),
        "recent_count": len(recent_5),
        "prev_count": len(prev_5),
        "recent_resolution": recent_res,
        "prev_resolution": prev_res,
        "resolution_delta": res_delta,
        "recent_tone": recent_tone,
        "prev_tone": prev_tone,
        "tone_delta": tone_delta,
        "recent_risk": recent_risk,
        "prev_risk": prev_risk,
        "risk_delta": risk_delta,
        "recent_frustration": recent_frust,
        "prev_frustration": prev_frust,
        "frustration_delta": frust_delta,
        "insights": insights,
    }

    return {
        "total_sessions": total_sessions,
        "avg_resolution_score": avg_resolution_score,
        "avg_tone_score": avg_tone_score,
        "escalation_rate": escalation_rate,
        "escalated_count": escalated_count,
        "avg_customer_turns": avg_customer_turns,
        "resolution_trend": [
            {
                "session_id": r["session_id"],
                "created_at": r["created_at"],
                "date_label": r["created_at"][:10] if r["created_at"] else r["session_id"],
                "mode": r["mode"],
                "product": r["product"],
                "resolution_score": r["resolution_score"],
                "avg_tone": r["avg_tone"] if r["avg_tone"] is not None else 0,
                "peak_risk": r["peak_risk"],
                "customer_turns": r["customer_turns"],
            }
            for r in raw_valid_records
        ],
        "top_flags": [{"flag": k, "count": v} for k, v in flag_counter.most_common(8)],
        "high_risk_triggers": [{"trigger": k, "count": v} for k, v in high_risk_phrases.most_common(6)],
        "top_intents": [{"intent": d["intent"], "count": d["count"]} for d in intent_distribution[:6]],
        "intent_distribution": intent_distribution,
        "knowledge_gaps": knowledge_gaps[-15:][::-1],
        "knowledge_gaps_by_intent": gaps_grouped,
        "documents_never_surfaced": documents_never_surfaced,
        "dimension_averages": dimension_averages,
        "improvement": improvement,
        "available_modes": sorted(available_modes),
        "available_products": sorted(available_products),
    }


def _empty_analytics(indexed_documents: list[str] | None = None) -> dict[str, Any]:
    docs_universe = indexed_documents if indexed_documents is not None else _safe_indexed_docs()
    return {
        "total_sessions": 0,
        "avg_resolution_score": 0.0,
        "avg_tone_score": 0.0,
        "escalation_rate": 0.0,
        "escalated_count": 0,
        "avg_customer_turns": 0.0,
        "resolution_trend": [],
        "top_flags": [],
        "high_risk_triggers": [],
        "top_intents": [],
        "intent_distribution": [],
        "knowledge_gaps": [],
        "knowledge_gaps_by_intent": [],
        "documents_never_surfaced": sorted(docs_universe),
        "dimension_averages": [],
        "improvement": {
            "has_comparison": False,
            "recent_count": 0,
            "prev_count": 0,
            "recent_resolution": None,
            "prev_resolution": None,
            "resolution_delta": None,
            "recent_tone": None,
            "prev_tone": None,
            "tone_delta": None,
            "recent_risk": None,
            "prev_risk": None,
            "risk_delta": None,
            "recent_frustration": None,
            "prev_frustration": None,
            "frustration_delta": None,
            "insights": [],
        },
        "available_modes": [],
        "available_products": [],
    }


def generate_demo_sessions(sessions_dir: Path | None = None, count: int = 10) -> list[str]:
    """Create realistic sample coaching sessions across varied products, modes, and outcomes."""
    target_dir = sessions_dir or SESSIONS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    templates = [
        ("Simulator", "Acme Online Store", "Refund / billing", "Customer was charged twice for order #4821.", 55, 75, ["FINANCIAL_FRAUD_DISPUTE"], True, 68, "returns_and_refunds.pdf"),
        ("Manual", "Acme Account Portal", "Account access", "Locked out after 5 failed password attempts.", 45, 38, [], False, 82, "account_and_password_faq.pdf"),
        ("Replay", "Acme Online Store", "Delivery / order", "Parcel missing 9 days after dispatch.", 62, 58, ["SLA_TIME_CRITICALITY"], False, 76, "shipping_and_delivery.pdf"),
        ("Simulator", "NovaCart Laptop", "Technical issue", "Laptop battery overheating during charging.", 78, 86, ["ABUSIVE_OR_EXTREME_FRUSTRATION"], True, 71, "NovaCart_Customer_Support_Knowledge_Base.pdf"),
        ("Manual", "Acme Online Store", "Cancellation", "Wants to cancel annual plan due to slow delivery.", 72, 74, ["CHURN_THREAT"], True, 79, "returns_and_refunds.pdf"),
        ("Simulator", "Acme Online Store", "Refund / billing", "Return request for unopened headphones within 30 days.", 25, 18, [], False, 91, "returns_and_refunds.pdf"),
        ("Replay", "Acme Account Portal", "Account access", "Password reset email link expired after 30 minutes.", 35, 22, [], False, 88, "account_and_password_faq.pdf"),
        ("Simulator", "NovaCart Headset", "Technical issue", "Bluetooth audio crackling on calls.", 42, 34, [], False, 85, None),
        ("Manual", "Acme Online Store", "Delivery / order", "Needs to change shipping address before dispatch.", 30, 20, [], False, 92, "shipping_and_delivery.pdf"),
        ("Simulator", "Acme Online Store", "Refund / billing", "Duplicate charge on order #7712 resolved quickly.", 20, 15, [], False, 95, "returns_and_refunds.pdf"),
    ]

    created_ids: list[str] = []
    base_dt = datetime.now().astimezone() - timedelta(days=count)

    for idx in range(min(count, len(templates))):
        mode, prod, intent, scen, frust, risk, flags, req_sup, tone_sc, doc_name = templates[idx]
        sid = f"sess-demo{uuid.uuid4().hex[:6]}"
        ts = (base_dt + timedelta(days=idx)).isoformat(timespec="seconds")

        messages = [
            {"role": "customer", "text": f"Hi, I need help with {prod}. {scen}"},
            {"role": "agent", "text": f"I'm very sorry for the trouble with {prod}. Let me check your details and resolve this right away."},
            {"role": "customer", "text": "Thank you, please let me know the timeline."},
            {"role": "agent", "text": "I have processed the next step for you—it typically completes within 3 to 5 business days."},
        ]
        chunks = [{"doc_name": doc_name, "source": doc_name, "page": 1, "score": 0.62, "text": f"Policy guidance for {intent}."}] if doc_name else []

        analyses = [
            {
                "intent": intent,
                "emotion": "Frustrated" if frust >= 50 else "Calm",
                "sentiment": "Negative" if frust >= 50 else "Neutral",
                "frustration": frust,
                "risk": risk,
                "risk_level": "high" if risk >= 70 else ("medium" if risk >= 35 else "low"),
                "warning_flags": flags,
                "flag_details": [{"code": f, "matched_cues": [intent.lower()]} for f in flags],
                "requires_supervisor": req_sup,
                "chunks": chunks,
            },
            {
                "intent": intent,
                "emotion": "Satisfied" if tone_sc >= 85 else "Calm",
                "sentiment": "Positive" if tone_sc >= 85 else "Neutral",
                "frustration": max(10, frust - 25),
                "risk": max(10, risk - 30),
                "risk_level": "low",
                "warning_flags": [],
                "flag_details": [],
                "requires_supervisor": False,
                "chunks": chunks,
            },
        ]

        emp = 15 if tone_sc >= 75 else 0
        tone = [
            {
                "score": tone_sc,
                "notes": [
                    f"Empathy ({emp}/15): Sample evaluation.",
                    "Tone (10/10): Calm phrasing.",
                    "Clarity (15/15): Concise length.",
                    "Relevance (15/15): On topic.",
                    "Accuracy (15/15): Grounded in policy.",
                    "Actionability (15/15): Clear next step.",
                    "Personalization (10/10): Referenced product.",
                    "Professionalism (5/5): Professional.",
                ],
            }
        ]

        payload: dict[str, Any] = {
            "session_id": sid,
            "mode": mode,
            "product": prod,
            "scenario": scen,
            "persona": "Frustrated" if frust >= 50 else "Calm",
            "max_turns": 4 if mode == "Simulator" else None,
            "replay_transcript": messages if mode == "Replay" else None,
            "kb_documents": [doc_name] if doc_name else [],
            "status": "completed",
            "created_at": ts,
            "messages": messages,
            "analyses": analyses,
            "tone": tone,
        }
        payload["report"] = _summary_agent.generate_report(payload).model_dump()
        (target_dir / f"{sid}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        created_ids.append(sid)

    return created_ids
