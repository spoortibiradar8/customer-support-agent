# Live Demo Script (5–7 Minutes)

This script walks through all core capabilities of the **AI Customer Support Coaching Assistant**, from PDF Knowledge Base ingestion through Live Coaching, Post-Interaction Reporting, and Cross-Session Analytics.

---

## Setup Checklist Before Starting
1. Open a terminal in the project root and launch Streamlit:
   ```powershell
   py -3 -m streamlit run frontend/app.py --server.port 8501
   ```
2. Open `http://localhost:8501` in Chrome/Edge.
3. Confirm `.env` either has `GEMINI_API_KEY` set (for `AI-generated` live mode) or is left unset (demonstrating seamless zero-crash `Heuristic mode`).

---

## Act 1 — Knowledge Base Ingestion & Session Setup (Dashboard, ~1 min)
1. Click **Dashboard** in the left sidebar.
2. Point out the **Knowledge Base PDF Uploader** (`Upload PDF(s)`), noting how uploaded manuals are chunked and tagged by product in ChromaDB (`data/chroma_db/`).
3. Configure a **Simulator** session:
   - **Product**: `NovaCart Laptop` (or an uploaded KB product)
   - **Scenario**: `Customer charged twice for the same order and wants an immediate refund.`
   - **Persona**: `Frustrated regular buyer`
   - **Emotional Progression**: `gets_angrier`
4. Click **Start session** -> automatically navigates to **Coaching Console**.

---

## Act 2 — Live Multi-Agent Coaching Console (~2 min)
1. Show the 3-panel layout:
   - **Left — Conversation**: Customer's natural first-person opening message (never leaking the raw scenario prompt), with a reply input box below.
   - **Center — Coaching Feed**: Real-time badges (`Intent`, `Sentiment`, `Frustration %`, `Escalation risk`, `Why`, structured **Suggested response**, and **Tone & Clarity /100** rubric on prior replies).
   - **Right — Knowledge**: Product-scoped RAG excerpts tagged with type (`FAQ` / `Article` / `Troubleshooting`), page number, cosine score, and relevance summary.
2. Demonstrate coaching reactivity across 2–3 turns:
   - Send a weak or dismissive reply -> observe **frustration** and **escalation risk** rising, coaching warnings appearing, and the customer pushing back.
   - Click **Use this reply** on the grounded **Suggested response** (or write an empathetic, policy-backed reply) and send -> show **Tone & Clarity** improving and customer frustration stabilizing.
3. Click **End session** -> generates and persists `session["report"]` automatically and navigates to the **Post-Interaction Report**.

---

## Act 3 — Post-Interaction Report (~1.5 min)
1. Point out the header metadata (`session_id`, mode, product, scenario, outcome badge, and `AI-generated` / `Heuristic` badge).
2. Review the 5 KPI cards: **Resolution Quality**, **Peak Escalation Risk**, **Avg Tone Score**, **Final Sentiment**, and **Turns**.
3. Hover over the **Sentiment Journey** chart to show per-turn emotion markers, frustration vs. escalation-risk trajectories, and the dashed `70%` high-risk threshold, followed by the colored **Emotion Timeline Strip**.
4. Expand **Score Breakdown**, **Key Moments** (quoted best reply & missed opportunity), **Personalized Coaching Recommendations** (`What you did`, `What to do instead`, and rewritten example reply), **Knowledge Usage**, and **Full Annotated Transcript**.
5. Click **Download Markdown** and **Download PDF** to demonstrate portable coaching artifacts, then click **Regenerate** to show live report regeneration.

---

## Act 4 — Saved Sessions, Replay & Analytics (~1.5 min)
1. Open **Sessions** in the sidebar -> show saved session list with status, mode, product, and action buttons (**Open Console**, **Replay**, **View Report**, **Download JSON**, **Delete**).
2. Open **Analytics** in the sidebar:
   - If fewer than 2 sessions exist, click **Generate demo data** to populate diverse sample sessions across products and modes.
   - Filter by **Mode**, **Product**, and **Date range**.
   - Highlight **Last 5 vs. Previous 5** improvement deltas, **Resolution Quality & Escalation Trend** chart, **Tone Score by Dimension** horizontal bars, **Escalation Triggers**, **Intent Distribution**, and **Knowledge Gaps & Unsurfaced KB Docs**.
3. Briefly click **Architecture** in the sidebar to show the updated 6-agent + Report + Analytics system diagram.
