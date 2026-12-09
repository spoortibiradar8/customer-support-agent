# Architecture — AI Customer Support Coaching Assistant

## 1. High-Level System Flow (Milestones 1–4)

```text
+-------------------+        Turn input / PDF        +----------------------------------+
|                   | -----------------------------> |     Streamlit Frontend           |
|   Support Agent   |                                |  (dashboard, console, sessions,  |
|   / Trainee       | <----------------------------- |   report, analytics, arch)       |
+-------------------+   Coaching, Charts & Exports   +----------------------------------+
                                                          |        |            ^
                       Save / Load JSON                   |        |            |
            +---------------------------------------------+        |            |
            v                                                      |            |
+-----------------------+                                          v            |
|  File Session Store   |                            +-------------------------------+
|  (data/sessions/*.json|                            |   Pipeline & Orchestrator     |
|   via storage.py)     |                            | (pipeline_stub / orchestrator)|
+-----------------------+                            +-------------------------------+
   |                  |                                |    |      |      |     |
   | Completed        | All Sessions                   v    v      v      v     v
   | Session JSON     | JSON + KB                   +----+ +----+ +----+ +----+ +----+
   v                  v                             | A1 | | A2 | | A3 | | A4 | | A5 |
+-----------+   +-------------------------+         |Sim.| |Int.| |Know| |Cch.| |Esc.|
|  Summary  |   |   Analytics Module      |         +----+ +----+ +----+ +----+ +----+
|  Agent    |   | (backend/services/      |                         |
|  (A6)     |   |  analytics.py)          |                         v  Cosine vector search
+-----------+   +-------------------------+                +-----------------------------+
      |                       |                            |   ChromaDB RAG Store        |
      v                       v                            | (rag_stub.py + MiniLM-L6-v2)|
+-----------+   +-------------------------+                +-----------------------------+
|  Report   |   |  Analytics Dashboard    |
|  Page     |   | (frontend/views/        |
| (report.py|   |  analytics.py)          |
+-----------+   +-------------------------+
```

---

## 2. Multi-Agent Ecosystem (6 Specialized Agents)

All agents share a unified Gemini JSON-mode client (`backend/services/llm_client.py`) with Pydantic v2 validation, a 15-second timeout, 1 retry, and deterministic heuristic fallbacks when `GEMINI_API_KEY` is absent or unavailable.

| Agent | File | Role | Key Output |
|---|---|---|---|
| **A1. Customer Simulator** | `backend/agents/simulator_agent.py` | Generates reactive 1st-person customer messages in Simulator mode without leaking scenario text | Natural short reply reacting to agent tone/quality |
| **A2. Intent & Sentiment** | `backend/agents/intent_sentiment_agent.py` | Context-aware intent classification, emotion tracking, frustration scoring (`0-100`), trend detection | Validated sentiment/emotion/frustration tuple + rationale |
| **A3. Knowledge Recommendation** | `backend/agents/knowledge_agent.py` | Synthesizes multi-turn query + product-scoped ChromaDB search above similarity threshold | Tagged KB excerpts (`FAQ`, `Article`, `Troubleshooting`) + relevance note |
| **A4. Coaching Response** | `backend/agents/coaching_agent.py` | Suggests grounded 3-part replies and grades trainee replies on 6 rubric dimensions (`0-100`) | `SuggestedResponse` & `ToneEvaluation` |
| **A5. Escalation Risk Monitor** | `backend/agents/escalation_agent.py` | Detects rising frustration, profanity, unresolved loops, or churn/supervisory threats | Risk (`0-100`), level (`LOW`/`MEDIUM`/`HIGH`), `warning_flags` |
| **A6. Post-Interaction Summary** | `backend/agents/summary_agent.py` | Builds persisted `PostInteractionSummaryOutput` at session end or Report view open | Weighted quality score (`6` dimensions), sentiment journey, quoted key moments, personalized recommendations |

---

## 3. Knowledge Retrieval (RAG) Design
- **Ingestion**: PDFs uploaded in `Dashboard` are parsed via `pypdf`, chunked cleanly, tagged with `product` / KB metadata, and indexed in persistent ChromaDB (`data/chroma_db/`) using `all-MiniLM-L6-v2` embeddings.
- **Querying**: `KnowledgeRecommendationAgent` combines the last 2–3 customer turns with detected intent, filters by session `product`, applies a configurable relevance threshold (`0.35` default), and returns clean sentence-boundary excerpts or `"No relevant knowledge found"`.

---

## 4. Storage, Reporting & Analytics
- **Session Store (`backend/services/storage.py`)**: Persists normalized JSON files under `data/sessions/<session_id>.json`, storing `messages`, `analyses`, `tone`, `mode`, `product`, `scenario`, `emotional_progression`, `status`, and cached Milestone 4 `report` output.
- **Post-Interaction Report (`frontend/views/report.py`)**: Renders KPI cards, Altair Sentiment Journey timeline with 70% threshold rule, colored emotion chips, weighted score breakdown bars, personalized recommendations, annotated transcript expander, Markdown export, PDF export (`fpdf2`), and a **Regenerate** button.
- **Cross-Session Analytics (`backend/services/analytics.py` + `frontend/views/analytics.py`)**: Pure Python aggregation (`compute_analytics`, `generate_demo_sessions`) powering trend charts, Last-5 vs. Previous-5 deltas, per-dimension tone averages, escalation triggers, intent risk breakdown, and knowledge gap + unsurfaced document tracking.
