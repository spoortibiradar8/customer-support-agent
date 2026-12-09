# Project Report — AI Customer Support Coaching Assistant

## 1. Executive Summary
The **AI Customer Support Coaching Assistant** is an end-to-end multi-agent coaching workbench designed to train customer support agents, monitor live escalation risk, recommend grounded knowledge base articles, and deliver measurable post-interaction feedback and cross-session analytics.

Across four development milestones, the project evolved from an initial prototype with stubbed responses into a modular 6-agent architecture supporting three training modes (**Simulator**, **Manual**, and **Replay**), ChromaDB Retrieval-Augmented Generation (RAG) scoped by product, structured post-interaction reporting with PDF/Markdown export, and cross-session performance analytics.

---

## 2. Milestone Progression

### Milestone 1 — Core Foundation & Console Layout
- Established the 3-panel Live Coaching Console (`Conversation`, `Coaching Feed`, `Knowledge`) and Dashboard session configurator in Streamlit.
- Implemented file-based session storage (`backend/services/storage.py`) and initial session lifecycle management.

### Milestone 2 — Multi-Agent Ecosystem & Product-Scoped RAG
- Built the ChromaDB + `all-MiniLM-L6-v2` vector pipeline (`backend/services/rag_stub.py`) with PDF upload, chunking, product/KB metadata scoping, and configurable similarity thresholds.
- Separated specialized agents in `backend/agents/`: `CustomerSimulatorAgent`, `IntentSentimentAgent`, `KnowledgeRecommendationAgent`, `CoachingResponseAgent`, and `EscalationRiskMonitorAgent`.

### Milestone 3 — Live LLM Integration & Behavioral Quality Fixes
- Introduced `backend/services/llm_client.py` with Gemini JSON-mode structured output, Pydantic schema validation, 15-second timeout, single retry, and safe deterministic heuristic fallbacks.
- Fixed simulator responsiveness (eliminated verbatim scenario leaks and canned repetition), preserved multi-turn intent context, enforced sentiment/frustration consistency, removed weak RAG matches, and upgraded suggested replies to actionable 3-part coaching responses.

### Milestone 4 — Post-Interaction Summary, Report Upgrade & Cross-Session Analytics
- **Post-Interaction Summary Agent** (`backend/agents/summary_agent.py` + `backend/orchestrator/summary_schemas.py`): Computes weighted resolution quality across 6 transparent dimensions, reconstructs the turn-by-turn sentiment journey, extracts quoted key moments (best reply & missed opportunity), and generates personalized coaching recommendations referencing exact turns and rewritten replies.
- **Upgraded Report View** (`frontend/views/report.py`): Displays outcome and mode badges (`AI-generated` / `Heuristic`), 5 KPI cards, an Altair Sentiment Journey timeline with the 70% high-risk threshold line, colored emotion timeline chips, horizontal score-breakdown bars, annotated transcript expander, persistent JSON `"report"` caching with one-click **Regenerate**, and downloadable **Markdown** and **PDF** (`fpdf2`) reports.
- **Cross-Session Analytics** (`backend/services/analytics.py` + `frontend/views/analytics.py`): Aggregates trends over time, Last-5 vs. Previous-5 improvement deltas, per-dimension tone scores, recurring escalation warning flags, intent distribution with average risk, KB knowledge gaps alongside unsurfaced KB documents, mode/product/date filters, and an interactive **Generate demo data** button for empty workspaces.

---

## 3. Key Architectural Decisions & Trade-offs
1. **Dual-Mode Execution (LLM + Deterministic Heuristic Fallback)**:
   - *Decision*: Every agent attempts Gemini JSON-mode inference when `GEMINI_API_KEY` is configured and automatically falls back to deterministic rules when offline or unconfigured.
   - *Trade-off*: Increases code surface per agent slightly, but guarantees the demo, UI, and automated test suite remain 100% functional without network access or API credits.
2. **Weighted Resolution Quality Verification in Pydantic**:
   - *Decision*: Enforce `total = round(sum(weight * sub_score))` in `PostInteractionSummaryOutput`'s model validator.
   - *Trade-off*: Prevents LLM arithmetic drift between reported dimension sub-scores and the overall resolution quality score.
3. **Pure-Python Analytics Layer**:
   - *Decision*: Isolate `backend/services/analytics.py` completely from Streamlit UI primitives.
   - *Benefit*: Enables fast headless testing and clean reuse across reports, scripts, and future APIs.
4. **JSON-Per-Session Persistence**:
   - *Decision*: Store transcripts, per-turn analyses, tone grades, and cached `"report"` objects together in `data/sessions/<id>.json`.
   - *Trade-off*: Ideal for single-user / workshop workloads and trivial to inspect or export; multi-tenant deployments could later swap `storage.py` for PostgreSQL or SQLite without changing agent contracts.

---

## 4. Known Limitations & Future Scope
- **Evaluation Harness**: With a live `GEMINI_API_KEY`, LLM-mode prompt variance across edge personas can be benchmarked further using automated LLM-as-judge rubrics.
- **Knowledge Base Scope**: Currently optimized for PDF uploads per product; adding Confluence/Zendesk connectors or URL ingestion would expand enterprise readiness.
- **Multi-User Auth & Role Management**: Supervisor vs. trainee views currently share the local Streamlit session directory (`data/sessions/`). Adding authentication and team cohorts would enable manager dashboards.
