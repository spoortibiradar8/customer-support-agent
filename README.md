# AI Customer Support Coaching Assistant

![Tests](https://img.shields.io/badge/tests-144%20passing-brightgreen)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Frontend](https://img.shields.io/badge/UI-Streamlit-ff4b4b)

A multi-agent **AI Customer Support Coaching Assistant** that simulates realistic customers, detects live intent, sentiment, and escalation risk, recommends product-scoped Knowledge Base articles via ChromaDB RAG, scores trainee responses in real time, and produces detailed **Post-Interaction Reports** and **Cross-Session Analytics**.

---

## Key Features (Milestones 1–4)

### 1. Three Training Modes
- **Simulator Mode**: `CustomerSimulatorAgent` generates reactive 1st-person customer messages in response to your replies, without leaking scenario prompts.
- **Manual Mode**: Practice coaching analysis turn-by-turn on custom pasted customer messages.
- **Replay Mode**: Step through saved session transcripts turn-by-turn (`Replay 🔁` from **Sessions**) to review coaching signals and outcomes.

### 2. Six Specialized AI Agents + Safe Heuristic Fallback
Every agent uses `backend/services/llm_client.py` (Gemini JSON mode, Pydantic validation, 15s timeout, 1 retry) and automatically falls back to deterministic heuristics when `GEMINI_API_KEY` is absent or an API call fails—never crashing the console.
1. `CustomerSimulatorAgent` (`backend/agents/simulator_agent.py`)
2. `IntentSentimentAgent` (`backend/agents/intent_sentiment_agent.py`)
3. `KnowledgeRecommendationAgent` (`backend/agents/knowledge_agent.py` + `backend/services/rag_stub.py`)
4. `CoachingResponseAgent` (`backend/agents/coaching_agent.py`)
5. `EscalationRiskMonitorAgent` (`backend/agents/escalation_agent.py`)
6. `PostInteractionSummaryAgent` (`backend/agents/summary_agent.py`)

### 3. Product-Scoped RAG Knowledge Base
- Upload PDFs in **Dashboard** (`pypdf` + ChromaDB + `all-MiniLM-L6-v2`) tagged to a product/KB.
- Multi-turn retrieval scoped to the session's `product`, filtered by relevance threshold (`0.35` default), tagged by type (`FAQ`, `Article`, `Troubleshooting`), with clean sentence-boundary excerpts.

### 4. Upgraded Post-Interaction Report (`frontend/views/report.py`)
- Persisted inside `data/sessions/<session_id>.json` under `"report"` on **End session** or report open, with an instant **Regenerate** button and **`AI-generated` / `Heuristic`** badge.
- **5 Metric Cards**: Resolution Quality (weighted 0–100 across 6 dimensions), Peak Escalation Risk, Average Tone Score, Final Customer Sentiment, and Turns.
- **Visualizations (Altair)**:
  - **Sentiment Journey** chart plotting Frustration and Escalation Risk per customer turn, emotion markers/tooltips, and a `70%` high-risk threshold line.
  - **Emotion Timeline Strip** (colored per-turn chips).
  - **Weighted Score Breakdown** horizontal bar chart (`Empathy`, `Accuracy & Policy`, `Clarity`, `Actionability`, `De-escalation`, `Final Sentiment`).
- **Personalized Coaching**: Best reply quote, biggest missed opportunity, peak escalation turn, and 3–5 concrete coaching items (`What you did`, `What to do instead`, and rewritten reply).
- **Knowledge Usage & Annotated Transcript** + one-click **Download Markdown** and **Download PDF** (`fpdf2`).

### 5. Cross-Session Performance Analytics (`frontend/views/analytics.py`)
- Powered by pure Python aggregation in `backend/services/analytics.py` (zero Streamlit dependency).
- Interactive **Mode**, **Product**, and **Date range** filters.
- **KPIs & Last-5 vs. Previous-5 Deltas** for Resolution Quality, Escalation Rate, and Average Tone Score.
- **Charts**: Resolution Quality & Escalation Trend over time, Tone Score by Dimension bars, Escalation Triggers & Phrases, Intent Distribution + Average Risk, and Knowledge Gaps + Unsurfaced KB Documents.
- Includes a one-click **Generate demo data** button when fewer than 2 sessions exist.

---

## Quickstart

### 1. Install Dependencies
```powershell
py -3 -m pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and add your Gemini API key if using live LLM mode (optional — Heuristic mode works out of the box):
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
RAG_RELEVANCE_THRESHOLD=0.35
```

### 3. Run the Application
```powershell
py -3 -m streamlit run frontend/app.py
```
Open `http://localhost:8501` in your browser.

---

## Testing & Verification

Run the full test suite (`144 passed`):
```powershell
py -3 -m pytest -q
```

Run the Milestone 4 end-to-end verification script (Simulator, Manual, Replay, and Analytics):
```powershell
py -3 scripts/e2e_check.py
```

---

## Documentation
- [Architecture Overview](docs/architecture.md)
- [Technical Documentation](docs/technical_documentation.md)
- [Project Report](docs/project_report.md)
- [Live Demo Script](docs/demo_script.md)
