# Technical Documentation — AI Customer Support Coaching Assistant

## 1. System Overview
The **AI Customer Support Coaching Assistant** is a multi-agent training and live-coaching platform built with a Streamlit frontend (`frontend/`), a Python backend (`backend/`), and a local ChromaDB vector store (`data/chroma_db/`) backed by file-based JSON session storage (`data/sessions/`).

Every AI agent uses a shared Gemini structured-JSON client (`backend/services/llm_client.py`) validated with Pydantic v2 schemas and falls back deterministically to heuristic logic when `GEMINI_API_KEY` is absent or an API call fails, ensuring zero UI crashes.

---

## 2. Repository Architecture

```text
customer-support-coach-v1.4/
├── frontend/
│   ├── app.py                   # Multipage Streamlit entry point & sidebar navigation
│   ├── theme.py                 # Visual theme, CSS styling, badge helpers
│   └── views/
│       ├── dashboard.py         # Session setup (Simulator / Manual / Replay) & KB PDF upload
│       ├── console.py           # 3-panel Live Coaching Console (Chat / Coaching Feed / KB)
│       ├── sessions.py          # Saved sessions table, open/replay/report/download/delete
│       ├── report.py            # Milestone 4 Post-Interaction Report, Altair charts, MD/PDF export
│       ├── analytics.py         # Milestone 4 Cross-Session Performance Analytics dashboard
│       └── architecture.py      # Interactive Graphviz architecture & system design view
├── backend/
│   ├── config.py                # Paths (DATA_DIR, SESSIONS_DIR, KB_DIR, CHROMA_DIR, DOCS_DIR)
│   ├── core/
│   │   ├── data_models.py       # Session, ConversationMessage, AgentResult, InteractionMode enums
│   │   ├── base_agent.py        # BaseAgent interface
│   │   └── state_manager.py     # Conversation state utilities
│   ├── orchestrator/
│   │   ├── schemas.py           # WorkflowRequest, WorkflowResponse, IntentSentimentOutput, etc.
│   │   ├── summary_schemas.py   # Milestone 4 Pydantic schemas for PostInteractionSummaryOutput
│   │   ├── orchestrator.py      # Multi-agent orchestration & generate_report()
│   │   └── context_builder.py   # Shared prompt & history formatting helpers
│   ├── agents/
│   │   ├── simulator_agent.py   # CustomerSimulatorAgent
│   │   ├── intent_sentiment_agent.py # IntentSentimentAgent
│   │   ├── knowledge_agent.py   # KnowledgeRecommendationAgent
│   │   ├── coaching_agent.py    # CoachingResponseAgent (suggested reply + tone/clarity grading)
│   │   ├── escalation_agent.py  # EscalationRiskMonitorAgent
│   │   └── summary_agent.py     # PostInteractionSummaryAgent (Milestone 4)
│   └── services/
│       ├── llm_client.py        # Gemini JSON-mode client (15s timeout, 1 retry, pydantic validation)
│       ├── pipeline_stub.py     # Primary Streamlit -> backend facade (simulate, analyze, grade, report)
│       ├── rag_stub.py          # ChromaDB + all-MiniLM-L6-v2 ingestion, threshold filtering, product scoping
│       ├── storage.py           # Session JSON load/save/list/delete + schema normalization
│       └── analytics.py         # Pure Python cross-session KPI, trend, trigger, and gap aggregation
├── data/
│   ├── sessions/                # Persisted session JSON files (messages, analyses, tone, report)
│   ├── kb/                      # Uploaded product knowledge base PDFs
│   └── chroma_db/               # Persistent ChromaDB embeddings
├── scripts/
│   └── e2e_check.py             # End-to-end verification script for Simulator, Manual, Replay & Analytics
└── tests/                       # Pytest test suite
```

---

## 3. Agent Specifications

| # | Agent Class | Module | Inputs | Output | Fallback |
|---|---|---|---|---|---|
| 1 | `CustomerSimulatorAgent` | `backend/agents/simulator_agent.py` | Product, scenario, persona, emotional progression, history, KB snippets | 1st-person customer reply reacting to last agent message | Contextual non-leaking ladder & anger/calm reactivity |
| 2 | `IntentSentimentAgent` | `backend/agents/intent_sentiment_agent.py` | Customer text, turn history, prior intent | `intent`, `secondary_intents`, `sentiment`, `emotion`, `frustration_score`, `satisfaction_trend`, `rationale` | Keyword + profanity/insult escalation rules + intent persistence |
| 3 | `KnowledgeRecommendationAgent` | `backend/agents/knowledge_agent.py` + `rag_stub.py` | Last 2-3 turns, detected intent, product/KB tag | Top chunks above cosine threshold (`0.35`), tagged `FAQ`/`Article`/`Troubleshooting`, clean excerpts | Keyword/metadata match or `"No relevant knowledge found"` |
| 4 | `CoachingResponseAgent` | `backend/agents/coaching_agent.py` | History, intent/sentiment, escalation risk, KB chunks; or agent reply | Policy-grounded `SuggestedResponse` (3-part coaching format) & `ToneEvaluation` (6 dimensions / 100 pts) | Deterministic structured coaching template + heuristic rubric |
| 5 | `EscalationRiskMonitorAgent` | `backend/agents/escalation_agent.py` | Sentiment, emotion, frustration, satisfaction trend, customer/agent text | Risk score (`0-100`), level (`LOW`/`MEDIUM`/`HIGH`), trigger flags (`warning_flags`), short explanation | Deterministic signal-based escalation scorer |
| 6 | `PostInteractionSummaryAgent` | `backend/agents/summary_agent.py` | Complete session dict (`messages`, `analyses`, `tone`, `mode`, `product`, `scenario`) | `PostInteractionSummaryOutput` (`summary`, `outcome`, `sentiment_journey`, weighted breakdown, `key_moments`, personalized `coaching_recommendations`, `knowledge_usage`) | Deterministic heuristic report builder from saved turn metadata |

---

## 4. Data Flows

### 4.1 Live Coaching & Turn Pipeline
1. **Customer Input**: Either generated by `CustomerSimulatorAgent` (Simulator mode), typed manually / replayed from a saved transcript (Manual / Replay modes).
2. **Analysis (`pipeline_stub.analyze_turn`)**:
   - `IntentSentimentAgent` classifies intent, emotion, sentiment, and frustration (`0-100`) using multi-turn context.
   - `KnowledgeRecommendationAgent` builds a multi-turn query scoped to the session's `product` KB tag and filters out chunks below the relevance threshold.
   - `EscalationRiskMonitorAgent` computes escalation risk (`0-100`) and warning triggers.
   - `CoachingResponseAgent` synthesizes a concrete suggested reply grounded in surfaced KB excerpts.
3. **Agent Evaluation (`pipeline_stub.evaluate_agent_reply`)**: Scores the trainee's reply across Empathy (15), Tone (10), Relevance (15), Clarity (15), Accuracy (15), and Actionability (30) and checks policy alignment against surfaced KB chunks.
4. **Persistence (`storage.save`)**: Writes the normalized session JSON to `data/sessions/<session_id>.json`.

### 4.2 Post-Interaction Report Pipeline (Milestone 4)
```text
data/sessions/<id>.json ──► pipeline_stub.generate_report() ──► PostInteractionSummaryAgent
                                                                         │
                                      ┌── Gemini JSON (if key present) ──┤
                                      └── Heuristic Builder (fallback) ──┘
                                                                         │
                                                                         ▼
                                                       session["report"] persisted
                                                                         │
                                                                         ▼
                                               frontend/views/report.py (Charts + PDF/MD)
```
- Triggered automatically when clicking **End session** in `frontend/views/console.py`, or on demand when opening `frontend/views/report.py` without a cached `"report"` key.
- Saved directly inside `session["report"]` so subsequent opens reuse the cached output instantly unless the user clicks **Regenerate**.

### 4.3 Cross-Session Analytics Pipeline (Milestone 4)
```text
data/sessions/*.json + rag_stub KB inventory ──► backend/services/analytics.py::compute_analytics()
                                                          │
                                                          ▼
                                            frontend/views/analytics.py
                                   (KPIs, Last-5 vs Prev-5 Deltas, Altair Charts, Gaps)
```
- `backend/services/analytics.py` has **zero Streamlit imports** so it can be unit-tested and imported from scripts or APIs independently of the UI.

---

## 5. LLM Configuration & Environment Variables
Configure via `.env` (see `.env.example`):
- `GEMINI_API_KEY`: Google Gemini API key. When empty or unset, all agents run cleanly in Heuristic fallback mode and display a `Heuristic` / `Heuristic mode` badge.
- `GEMINI_MODEL`: Optional model override (default `gemini-2.5-flash`).
- `RAG_RELEVANCE_THRESHOLD`: Cosine similarity cutoff for surfaced KB chunks (default `0.35`).
