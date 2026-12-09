"""Architecture and System Design view with multi-agent specifications and data models."""

from __future__ import annotations

import inspect
from pathlib import Path
import pandas as pd
import streamlit as st

from backend.core import data_models
from backend.config import DOCS_DIR

STUDY_NOTES_PATH = DOCS_DIR / "study_notes.md"
DESIGN_DECISIONS_PATH = DOCS_DIR / "design_decisions.md"


def render_graphviz_diagram() -> None:
    """Render the orchestration and multi-agent flow diagram using Graphviz."""
    dot_code = """
    digraph G {
        rankdir=LR;
        node [shape=box, style="filled,rounded", fontname="sans-serif", fontsize=10, margin="0.2,0.1"];
        edge [color="#6B6475", fontname="sans-serif", fontsize=9];

        // Nodes
        User [label="Frontline Agent\\n(Browser)", fillcolor="#FFF0F6", color="#C2347A"];
        Frontend [label="Streamlit App\\n(app.py & views/)", fillcolor="#FDE7F1", color="#C2347A"];
        Store [label="Session Store\\n(data/sessions/)", fillcolor="#ECE8FB", color="#6D5BD0"];
        RAG [label="Vector Store & RAG\\n(ChromaDB MiniLM)", fillcolor="#DDF5F1", color="#0E9F8E"];
        Orchestrator [label="Workflow Orchestrator\\n(run_workflow)", fillcolor="#FFE9DC", color="#B5541B"];

        subgraph cluster_agents {
            label = "Specialized Agent Ecosystem";
            style = "dashed";
            color = "#6B6475";
            fontname = "sans-serif";
            fontsize = 10;

            A1 [label="Customer Simulator\\n(Gemini + Heuristic)", fillcolor="#FFFFFF", color="#6B6475"];
            A2 [label="Intent & Sentiment\\n(Gemini + Validator)", fillcolor="#FFFFFF", color="#6B6475"];
            A3 [label="Knowledge Recommendation\\n(Scoped RAG >= 0.35)", fillcolor="#FFFFFF", color="#6B6475"];
            A4 [label="Coaching & Response\\n(Gemini Grounded)", fillcolor="#FFFFFF", color="#6B6475"];
            A5 [label="Escalation Risk Monitor\\n(Trend + Threats + Quality)", fillcolor="#FFFFFF", color="#6B6475"];
            A6 [label="Post-Interaction Summary\\n(& Cross-Session Analytics)", fillcolor="#FFFFFF", color="#6B6475"];
        }

        // Edges
        User -> Frontend [label="Turn input / PDF"];
        Frontend -> Store [label="Save / Load JSON"];
        Frontend -> RAG [label="Ingest / Query"];
        Frontend -> Orchestrator [label="WorkflowRequest"];
        Orchestrator -> A1 [style="dotted"];
        Orchestrator -> A2;
        Orchestrator -> A3;
        Orchestrator -> A4;
        Orchestrator -> A5;
        Orchestrator -> A6 [style="dotted"];
        A3 -> RAG [label="Cosine vector search", dir="both", style="dashed"];
        Orchestrator -> Frontend [label="WorkflowResponse"];
        Report [label="Post-Interaction Report\n(frontend/views/report.py)", shape=box, style="rounded,filled", fillcolor="#F5EBE0"];
        Analytics [label="Analytics Module & UI\n(backend/services/analytics.py)", shape=box, style="rounded,filled", fillcolor="#F5EBE0"];
        Store -> A6 [label="Completed Session JSON"];
        A6 -> Report [label="PostInteractionSummaryOutput"];
        Store -> Analytics [label="All Sessions JSON"];
        Analytics -> Frontend [label="KPIs, Trends, Gaps"];
    }
    """
    st.graphviz_chart(dot_code, use_container_width=True)


def render() -> None:
    """Render the Architecture, Agent specifications, Data models, and Study notes."""
    st.markdown("<h1>System Architecture & Multi-Agent Design</h1>", unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">'
        "Architectural specifications, agent roles, data contracts, and engineering notes."
        "</p>",
        unsafe_allow_html=True,
    )

    tab_overview, tab_agents, tab_models, tab_rag, tab_notes = st.tabs([
        "Overview & Flow",
        "Agent Ecosystem (6 Agents)",
        "Data Models",
        "RAG Pipeline Design",
        "Study Notes",
    ])

    with tab_overview:
        st.markdown('<div class="card-title">Orchestration & Data Flow Architecture</div>', unsafe_allow_html=True)
        st.caption("Interactive system topology mapping frontend, storage, vector RAG, and multi-agent coordination.")
        render_graphviz_diagram()

        col1, col2 = st.columns(2)
        with col1:
            with st.container(border=True):
                st.markdown("**Core Design Tenets**")
                st.markdown(
                    "- **LLM-First + Safe Heuristic Fallback:** Centralized `llm_client.py` calls Gemini 2.5 Flash with JSON-mode Pydantic validation, 15s timeout, 1 retry, and graceful heuristic fallback.\n"
                    "- **Deterministic Contracts:** Pydantic models validate workflow boundaries at every step.\n"
                    "- **Product-Scoped RAG:** Local MiniLM embeddings + ChromaDB filter documents by product tag and enforce a 0.35 cosine similarity threshold.\n"
                    "- **State Resiliency & Analytics:** Saved JSON files preserve transcripts, coaching evaluations, generated reports, and cross-session analytics."
                )
        with col2:
            with st.container(border=True):
                st.markdown("**Platform Capabilities**")
                st.markdown(
                    "- **Core Foundation:** Decoupled architecture, session persistence, vector RAG, and strict schemas.\n"
                    "- **Dialogue Simulation:** Customer Simulator Agent with affective state engine and persona ladders.\n"
                    "- **Policy Grounding:** Dense vector retrieval with ChromaDB, confidence thresholds, and clue synthesis.\n"
                    "- **Quality & Coaching:** Real-time sentiment tracking, empathy scoring, and IR evaluation benchmarks."
                )

    with tab_agents:
        st.markdown('<div class="card-title">Specialized Agent Responsibilities & Topology Matrix</div>', unsafe_allow_html=True)
        st.caption("Six specialized agents coordinated by the central orchestrator across the platform lifecycle.")

        agents_data = [
            {
                "Agent Name": "Customer Simulator",
                "Functional Layer": "Dialogue Simulation",
                "Primary Responsibility": "Gemini LLM + reactive fallback generating natural first-person turns without leaking scenario text.",
                "Input Context": "Product, scenario, persona, emotional progression, full history, KB context",
                "Output Artifact": "1-3 sentence customer message reacting to last agent reply",
            },
            {
                "Agent Name": "Intent & Sentiment",
                "Functional Layer": "Real-Time Telemetry",
                "Primary Responsibility": "Gemini LLM + validated fallback classifying intent (persistent across follow-ups), sentiment, emotion, frustration, and trend.",
                "Input Context": "Latest customer turn, full dialogue history, product context",
                "Output Artifact": "Primary/secondary intents, sentiment, emotion, frustration (0–100%), trend, rationale",
            },
            {
                "Agent Name": "Knowledge Recommendation",
                "Functional Layer": "Policy Grounding",
                "Primary Responsibility": "Product-scoped ChromaDB search using multi-turn queries, 0.35 cosine threshold, re-ranking, and type tagging.",
                "Input Context": "Last 2–3 turns, detected intent, product/KB tag",
                "Output Artifact": "Top-3 FAQ/Article/Troubleshooting excerpts with why-relevant notes",
            },
            {
                "Agent Name": "Coaching & Response",
                "Functional Layer": "Live Coaching",
                "Primary Responsibility": "Gemini LLM + fallback generating policy-grounded replies (separate citations) and 8-dimension feedback + rewrite.",
                "Input Context": "Customer turn / trainee reply, valid KB chunks, intent, escalation telemetry",
                "Output Artifact": "Suggested reply, 0–100 score (sum of dimensions), strengths/improvements/rewrite",
            },
            {
                "Agent Name": "Escalation Risk Monitor",
                "Functional Layer": "Risk Mitigation",
                "Primary Responsibility": "Combines frustration trend, explicit threats, repeat-contact cues, unresolved turns, and agent reply quality.",
                "Input Context": "History, frustration trend, threat cues, last agent tone score",
                "Output Artifact": "Risk score (0–100%), warning flags, 1–2 interventions, alert overlay trigger",
            },
            {
                "Agent Name": "Post-Interaction Summary & Analytics",
                "Functional Layer": "Performance Analytics",
                "Primary Responsibility": "Gemini LLM + fallback generating 5-part score breakdown, key moments, personalized quotes, and cross-session analytics.",
                "Input Context": "Complete session transcript, turn telemetry, tone evaluations, session store",
                "Output Artifact": "Persisted JSON/MD/PDF report & cross-session Analytics dashboard",
            },
        ]
        df_agents = pd.DataFrame(agents_data)
        st.dataframe(df_agents, use_container_width=True, hide_index=True)

    with tab_models:
        st.markdown('<div class="card-title">Domain Data Models (`data_models.py`)</div>', unsafe_allow_html=True)
        st.caption("Source code inspected directly from `backend/core/data_models.py` via `inspect.getsource`.")

        model_classes = [
            ("Session", data_models.Session),
            ("ConversationMessage", data_models.ConversationMessage),
            ("AgentResult", data_models.AgentResult),
            ("InteractionMode", data_models.InteractionMode),
            ("SessionStatus", data_models.SessionStatus),
            ("Speaker", data_models.Speaker),
        ]

        for name, cls_obj in model_classes:
            with st.expander(f"Class: {name}", expanded=(name == "Session")):
                src = inspect.getsource(cls_obj)
                st.code(src, language="python")

    with tab_rag:
        st.markdown('<div class="card-title">Support Knowledge Base RAG Design</div>', unsafe_allow_html=True)
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            with st.container(border=True):
                st.markdown("**1. Ingestion & Preprocessing**")
                st.markdown(
                    "- **PDF Extraction:** Extracts text per page using `pypdf.PdfReader`.\n"
                    "- **Size Guard:** Strict 20 MB file size limit protects memory.\n"
                    "- **Text Validation:** Detects scanned PDFs without OCR and alerts the user cleanly."
                )
            with st.container(border=True):
                st.markdown("**2. Chunking Strategy**")
                st.markdown(
                    "- **Window Size:** 500 characters per chunk.\n"
                    "- **Overlap:** 50 characters between sequential windows.\n"
                    "- **Metadata Preservation:** Injects `doc_name`, `page`, and SHA-256 hash into each chunk."
                )
        with col_r2:
            with st.container(border=True):
                st.markdown("**3. Dense Embeddings & Vector Storage**")
                st.markdown(
                    "- **Embedding Model:** Local `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions).\n"
                    "- **Vector Database:** `ChromaDB PersistentClient` at `data/chroma/`.\n"
                    "- **Distance Metric:** Cosine similarity ($1 - \\text{distance}$).\n"
                    "- **Deduplication:** Hash-based deterministic IDs (`<hash>_p<page>_c<idx>`) prevent duplicate chunks on re-upload."
                )

    with tab_notes:
        sub_study, sub_design = st.tabs(["Study Notes", "Design Decisions"])
        with sub_study:
            st.markdown('<div class="card-title">Study Notes: Support, Coaching & Architecture</div>', unsafe_allow_html=True)
            if STUDY_NOTES_PATH.exists():
                st.markdown(STUDY_NOTES_PATH.read_text(encoding="utf-8"))
            else:
                st.warning("Study notes file not found.")
        with sub_design:
            st.markdown('<div class="card-title">Engineering & Architectural Decisions</div>', unsafe_allow_html=True)
            if DESIGN_DECISIONS_PATH.exists():
                st.markdown(DESIGN_DECISIONS_PATH.read_text(encoding="utf-8"))
            else:
                st.warning("Design decisions file not found.")
