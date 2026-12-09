"""Coaching & Response Suggestion Agent (Member 4).

Evaluates trainee support representative replies across 8 coaching dimensions
(with total score strictly matching the normalized sum of evaluated dimensions
and LLM-generated strengths / improvements / rewrite) and generates concise,
empathetic, policy-grounded suggested responses using the local ChromaDB RAG pipeline.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from pydantic import BaseModel, Field

from backend.config import RAG_RELEVANCE_THRESHOLD
from backend.core.data_models import AgentResult, Session
from backend.services import llm_client, rag_stub

logger = logging.getLogger(__name__)

# Domain keyword clusters for relevance matching (generic 'order' excluded to require specific topic indicators)
DOMAINS: dict[str, list[str]] = {
    "refund / billing": [
        "refund", "refunds", "charge", "charged", "billing", "invoice",
        "payment", "card", "fee", "cost", "money", "deducted", "double",
    ],
    "shipping / delivery": [
        "shipping", "ship", "delivery", "delivered", "parcel",
        "tracking", "courier", "dispatch", "late", "arrive", "transit",
        "carrier", "delayed", "lost package", "shipped",
    ],
    "account access": [
        "password", "account", "login", "locked", "signin", "sign-in",
        "email", "2fa", "two-step", "verification", "profile", "reset",
        "code", "credentials",
    ],
    "cancellation": [
        "cancel", "cancellation", "unsubscribe", "close account", "stop subscription",
    ],
    "returns / damaged": [
        "return", "returns", "exchange", "damaged", "broken", "faulty",
        "replacement", "warranty", "box", "package", "label",
    ],
}

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "i", "my", "me", "you",
    "your", "we", "our", "to", "for", "in", "on", "at", "by", "from",
    "and", "or", "so", "it", "this", "that", "do", "does", "did", "can",
    "could", "would", "should", "have", "has", "had", "please", "thanks", "thank",
    "order",
}


class SuggestedReplyLLMOutput(BaseModel):
    """Structured JSON output for LLM-generated suggested agent reply."""

    reply: str = Field(..., min_length=10, description="Short, empathetic, customer-facing reply (2-3 sentences).")
    cited_sources: list[str] = Field(default_factory=list, description="List of KB source citations used.")
    grounded_in_kb: bool = Field(default=False, description="True if reply relies on provided KB passages.")


class ReplyFeedbackLLMOutput(BaseModel):
    """Structured JSON output for LLM qualitative coaching feedback."""

    what_did_well: list[str] = Field(..., min_length=1, max_length=3)
    what_to_improve: list[str] = Field(..., min_length=1, max_length=3)
    rewritten_reply: str = Field(..., min_length=10)


def _eval_empathy(lower_text: str) -> tuple[int, str]:
    """Dimension 1: Empathy (15 points)."""
    empathy_keywords = [
        "sorry", "apologize", "apologies", "understand",
        "frustrat", "inconvenience", "thank", "thanks", "appreciate",
        "glad", "happy to help", "my pleasure",
    ]
    if any(keyword in lower_text for keyword in empathy_keywords):
        return 15, "Empathy (15/15): Acknowledged customer feelings and expressed courtesy."
    return 0, "Empathy (0/15): Missing validation or apology. Consider saying 'I understand your frustration' or 'I apologize for the trouble'."


def _eval_tone(text: str, lower_text: str) -> tuple[int, str]:
    """Dimension 2: Tone (10 points)."""
    defensive_phrases = [
        "not our fault", "not our problem", "you should have",
        "you failed to", "as i already said", "policy says no",
        "read the terms", "you must wait", "calm down",
    ]
    found_defensive = [phrase for phrase in defensive_phrases if phrase in lower_text]
    words = text.split()
    is_shouting = (len(words) >= 3 and text.isupper()) or text.count("!") > 2

    if found_defensive:
        return 0, f"Tone (0/10): Defensive language detected ('{found_defensive[0]}'). Aim for a supportive tone."
    if is_shouting:
        return 3, "Tone (3/10): Avoid ALL CAPS and excessive exclamation marks ('!')."
    return 10, "Tone (10/10): Calm, warm, and respectful phrasing."


def _eval_clarity(word_count: int) -> tuple[int, str]:
    """Dimension 3: Clarity (15 points)."""
    if 12 <= word_count <= 70:
        return 15, f"Clarity (15/15): Well-paced, clear length ({word_count} words)."
    if 8 <= word_count < 12:
        return 10, f"Clarity (10/15): Slightly brief ({word_count} words). Ensure the explanation is fully detailed."
    if 71 <= word_count <= 95:
        return 10, f"Clarity (10/15): Slightly long ({word_count} words). Aim to keep turns concise."
    if word_count < 8:
        return 4, f"Clarity (4/15): Too brief ({word_count} words) for a helpful support explanation."
    return 5, f"Clarity (5/15): Overly long ({word_count} words). Break long explanations into shorter turns."


def _eval_relevance(
    lower_reply: str,
    customer_message: str | None,
    history: list[dict[str, Any]] | None = None,
) -> tuple[int, str] | None:
    """Dimension 4: Relevance (15 points)."""
    customer_texts: list[str] = []
    if customer_message and customer_message.strip():
        customer_texts.append(customer_message.strip().lower())

    if history:
        for item in history:
            speaker = ""
            content = ""
            if isinstance(item, dict):
                speaker = (item.get("role") or item.get("speaker") or "").lower()
                content = item.get("text") or item.get("content") or ""
            elif hasattr(item, "speaker"):
                sp = getattr(item, "speaker", "")
                speaker = getattr(sp, "value", str(sp)).lower()
                content = getattr(item, "content", "") or getattr(item, "text", "")

            if speaker in ("customer", "user") and content.strip():
                customer_texts.append(content.strip().lower())

    if not customer_texts:
        return None

    cust_full_text = " ".join(customer_texts)

    cust_domains = [d for d, kws in DOMAINS.items() if any(k in cust_full_text for k in kws)]
    if cust_domains:
        matched_domains = [d for d in cust_domains if any(k in lower_reply for k in DOMAINS[d])]
        if matched_domains:
            return 15, f"Relevance (15/15): Directly addresses customer's {matched_domains[0]} issue."
        return 0, f"Relevance (0/15): Customer asked about {cust_domains[0]}, but your reply does not address it."

    cust_tokens = set(re.findall(r"\b[a-z]{3,}\b", cust_full_text)) - STOP_WORDS
    reply_tokens = set(re.findall(r"\b[a-z]{3,}\b", lower_reply)) - STOP_WORDS
    overlap = cust_tokens & reply_tokens

    if len(overlap) >= 2:
        return 15, "Relevance (15/15): Directly on-topic with the customer's specific inquiry."
    if len(overlap) == 1:
        return 8, "Relevance (8/15): Partially on-topic; make sure to address the core problem directly."
    return 0, "Relevance (0/15): Reply does not seem to address what the customer asked."


def _eval_accuracy(lower_reply: str, policies: list[dict[str, Any]] | None) -> tuple[int, str] | None:
    """Dimension 5: Accuracy & Knowledge Alignment (15 points)."""
    if not policies:
        return None

    policy_corpus = " ".join((p.get("text") or "") for p in policies).lower()
    if not policy_corpus.strip():
        return None

    timeframe_matches = re.findall(
        r"\b(\d+\s*(?:business\s*)?(?:days?|hours?|weeks?|mins?|minutes?))\b",
        lower_reply,
    )
    guarantee_terms = ["guarantee", "guaranteed", "promise", "free replacement immediately"]
    found_guarantees = [g for g in guarantee_terms if g in lower_reply]

    if timeframe_matches:
        unsupported_tf = [tf for tf in timeframe_matches if tf not in policy_corpus]
        if unsupported_tf:
            return 0, f"⚠️ Accuracy (0/15): Stated timeframe ('{unsupported_tf[0]}') is not found in retrieved policy guidelines."
        return 15, f"✅ Accuracy (15/15): Stated timeframe ('{timeframe_matches[0]}') is verified by official policy."

    if found_guarantees:
        unsupported_g = [g for g in found_guarantees if g not in policy_corpus]
        if unsupported_g:
            return 0, f"Accuracy (0/15): Unverified commitment ('{unsupported_g[0]}') is not supported by policy guidelines."
        return 15, f"Accuracy (15/15): Specific commitment ('{found_guarantees[0]}') is verified by official policy."

    SPECIFIC_POLICY_RULES = [
        "original receipt", "original packaging", "prepaid label", "return label",
        "store credit", "bank transfer", "proof of purchase", "restocking fee",
        "rma", "serial number", "carrier tracking", "standard delivery", "express delivery",
    ]
    verified_rules = [rule for rule in SPECIFIC_POLICY_RULES if rule in lower_reply and rule in policy_corpus]
    if verified_rules:
        return 15, f"Accuracy (15/15): Specific policy rule ('{verified_rules[0]}') verified against retrieved documentation."

    return 10, "Accuracy (10/15): General response with no detected unsupported claims; add specific policy details if applicable."


def _eval_actionability(lower_text: str, text: str) -> tuple[int, str]:
    """Dimension 6: Actionability & Ownership (15 points)."""
    ownership_phrases = [
        "i will", "let me", "i have", "we will", "i am escalating",
        "i'm checking", "i am looking", "let's", "i can check", "i'll", "i've",
    ]
    action_steps = [
        "check", "track", "refund", "update", "verify", "status",
        "cancel", "submit", "please provide", "could you", "can you",
        "confirm", "share", "process", "initiate", "send", "unlock",
    ]

    has_ownership = any(phrase in lower_text for phrase in ownership_phrases)
    has_action = any(term in lower_text for term in action_steps) or "?" in text

    if has_ownership and has_action:
        return 15, "Actionability (15/15): Took personal ownership and gave a clear next step or question."
    if has_ownership or has_action:
        return 10, "Actionability (10/15): Has ownership or action step; combine both with a clear next-step timeline."
    return 0, "Actionability (0/15): Passive response. State clearly what you will do next or ask a guiding question."


def _eval_personalization(
    lower_reply: str,
    customer_message: str | None,
    history: list[dict[str, Any]] | None,
    product_name: str | None,
) -> tuple[int, str] | None:
    """Dimension 7: Personalization & Context Awareness (10 points)."""
    customer_texts: list[str] = []
    if customer_message and customer_message.strip():
        customer_texts.append(customer_message.strip())

    if history:
        for item in history:
            speaker = ""
            content = ""
            if isinstance(item, dict):
                speaker = (item.get("role") or item.get("speaker") or "").lower()
                content = item.get("text") or item.get("content") or ""
            elif hasattr(item, "speaker"):
                sp = getattr(item, "speaker", "")
                speaker = getattr(sp, "value", str(sp)).lower()
                content = getattr(item, "content", "") or getattr(item, "text", "")

            if speaker in ("customer", "user") and content.strip():
                customer_texts.append(content.strip())

    if not customer_texts:
        return None

    combined_cust_text = " ".join(customer_texts)
    cust_order_ids = re.findall(r"#\d+|\b\d{4,}\b", combined_cust_text)
    cust_product = (product_name or "").lower().strip()

    used_order_id = any(oid.lower() in lower_reply for oid in cust_order_ids)
    used_product = bool(cust_product and cust_product != "our store" and cust_product in lower_reply)

    if cust_order_ids and used_order_id:
        return 10, f"✅ Personalization (10/10): Referenced customer's specific order identifier ({cust_order_ids[0]})."
    if used_product:
        return 10, f"✅ Personalization (10/10): Specifically referenced the product ({product_name})."

    if cust_order_ids and not used_order_id:
        return 3, f"⚠️ Personalization (3/10): Customer mentioned order {cust_order_ids[0]} in the conversation. Acknowledge their specific order number."

    has_detail_ask = any(
        phrase in lower_reply
        for phrase in [
            "order number", "order id", "order details", "tracking number",
            "account details", "receipt", "email address", "your order",
        ]
    )
    if has_detail_ask:
        return 10, "✅ Personalization (10/10): Appropriately asked for customer details to personalize the interaction."

    return 5, "⚠️ Personalization (5/10): Response is somewhat generic. Reference the customer's specific issue or ask for their details."


def _eval_professionalism(text: str, lower_text: str) -> tuple[int, str]:
    """Dimension 8: Professionalism (5 points)."""
    slang_words = ["idk", "gonna", "wanna", "dunno", "nope", "yeah", "kinda", "ya", "u"]
    found_slang = [s for s in slang_words if re.search(rf"\b{s}\b", lower_text)]
    repeated_punct = bool(re.search(r"\?{2,}|\!{2,}", text))

    if found_slang:
        return 0, f"⚠️ Professionalism (0/5): Avoid informal slang ('{found_slang[0]}') in customer support."
    if repeated_punct:
        return 2, "⚠️ Professionalism (2/5): Avoid repeated punctuation ('??', '!!')."
    return 5, "✅ Professionalism (5/5): Professional phrasing, calm formatting, and zero slang."


_META_COACHING_CUES = (
    "acknowledge the impact",
    "take ownership",
    "give a concrete next step",
    "do not argue",
    "do not promise",
    "do not attempt to diagnose",
    "document purpose",
    "sample training data",
    "communication standards",
    "support representatives must",
    "representatives must verify",
    "flag the case",
    "escalate immediately when",
    "escalate to a supervisor when",
    "when escalating, record",
    "end of sample knowledge base",
    "quick reference table",
)


def _clean_policy_fact(chunk_text: str) -> str:
    """Extract a clean, complete customer-facing policy sentence.

    Strips PDF page headers and skips internal agent-coaching instructions or
    mid-sentence fragments so suggested replies never read like raw PDF dumps.
    """
    clean = rag_stub._strip_pdf_running_headers(chunk_text or "")
    if not clean:
        return ""

    # Strip numbered section headings like "2. Returns and Refund Policy" or "7. Warranty and Replacement"
    clean = re.sub(r"\b\d+\.\s+[A-Z][A-Za-z\s&,/]{3,45}(?=\s+[A-Z])", "", clean).strip()

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
    usable: list[str] = []
    for s in sentences:
        low = s.lower()
        if len(s) < 25 or len(s) > 190:
            continue
        if not s[0].isupper() or not s.endswith((".", "!")):
            continue
        if s.endswith("?") or "|" in s:
            continue
        if any(cue in low for cue in _META_COACHING_CUES):
            continue
        usable.append(s)

    return usable[0] if usable else ""


class CoachingResponseAgent:
    """Coaching & Response Suggestion Agent for customer support trainees."""

    AGENT_TYPE = "coaching-response-agent"

    def __init__(self, min_policy_score: float = RAG_RELEVANCE_THRESHOLD) -> None:
        self.min_policy_score = min_policy_score

    def _heuristic_feedback(
        self,
        *,
        reply_text: str,
        dimensions: list[dict[str, Any]],
        customer_message: str | None,
        policies: list[dict[str, Any]] | None,
        product_name: str | None,
    ) -> dict[str, Any]:
        """Build deterministic qualitative feedback + suggested rewrite when LLM is unavailable."""
        strengths = [
            f"{d['name']} ({d['earned']}/{d['max']}): Strong performance."
            for d in dimensions
            if d["max"] > 0 and d["earned"] >= d["max"]
        ][:3]
        if not strengths:
            strengths = ["You responded promptly to keep the conversation moving."]

        improvements = [
            d["note"]
            for d in dimensions
            if d["max"] > 0 and d["earned"] < d["max"]
        ][:3]
        if not improvements:
            improvements = ["Great work across all evaluated dimensions—consider confirming the customer feels fully supported."]

        # Construct a clean rewritten reply incorporating missing empathy / actionability / personalization
        has_empathy = any(d["name"] == "Empathy" and d["earned"] == d["max"] for d in dimensions)
        has_action = any(d["name"] == "Actionability" and d["earned"] == d["max"] for d in dimensions)
        order_match = re.search(r"#\d+|\b\d{4,}\b", customer_message or "")
        order_ref = f" for order {order_match.group(0)}" if order_match else ""
        prod_ref = f" with {product_name}" if product_name and product_name.lower() != "our store" else ""

        parts = []
        if not has_empathy:
            parts.append(f"I completely understand how frustrating this has been{prod_ref}, and I apologize for the inconvenience.")
        parts.append(reply_text.strip().rstrip(".!?") + ".")
        if not has_action:
            parts.append(f"I am checking your account{order_ref} right now and will update you with the exact next step shortly.")
        rewritten = " ".join(parts)

        return {
            "what_did_well": strengths,
            "what_to_improve": improvements,
            "rewritten_reply": rewritten,
            "used_llm": False,
        }

    def evaluate_reply(
        self,
        reply_text: str,
        customer_message: str | None = None,
        history: list[dict[str, Any]] | None = None,
        policies: list[dict[str, Any]] | None = None,
        product_name: str | None = None,
    ) -> dict[str, Any]:
        """Evaluate a support representative's reply across 8 coaching dimensions."""
        text = (reply_text or "").strip()
        if not text:
            return {
                "score": 0,
                "notes": ["⚠️ The reply is empty. Please provide a helpful response."],
                "dimensions": [],
                "what_did_well": [],
                "what_to_improve": ["Write a clear, empathetic reply addressing the customer's question."],
                "rewritten_reply": "",
                "used_llm": False,
            }

        words = text.split()
        word_count = len(words)
        lower_text = text.lower()

        total_earned = 0
        total_possible = 0
        notes: list[str] = []
        dimensions: list[dict[str, Any]] = []

        # 1. Empathy (15)
        earned, note = _eval_empathy(lower_text)
        total_earned += earned
        total_possible += 15
        notes.append(note)
        dimensions.append({"name": "Empathy", "earned": earned, "max": 15, "note": note})

        # 2. Tone (10)
        earned, note = _eval_tone(text, lower_text)
        total_earned += earned
        total_possible += 10
        notes.append(note)
        dimensions.append({"name": "Tone", "earned": earned, "max": 10, "note": note})

        # 3. Clarity (15)
        earned, note = _eval_clarity(word_count)
        total_earned += earned
        total_possible += 15
        notes.append(note)
        dimensions.append({"name": "Clarity", "earned": earned, "max": 15, "note": note})

        # 4. Relevance (15)
        res_relevance = _eval_relevance(lower_text, customer_message, history)
        if res_relevance is not None:
            earned, note = res_relevance
            total_earned += earned
            total_possible += 15
            notes.append(note)
            dimensions.append({"name": "Relevance", "earned": earned, "max": 15, "note": note})
        else:
            notes.append("ℹ️ Relevance: Skipped (no customer message provided to compare).")

        # 5. Accuracy (15)
        res_accuracy = _eval_accuracy(lower_text, policies)
        if res_accuracy is not None:
            earned, note = res_accuracy
            total_earned += earned
            total_possible += 15
            notes.append(note)
            dimensions.append({"name": "Accuracy", "earned": earned, "max": 15, "note": note})
        else:
            notes.append("ℹ️ Accuracy: Skipped (no retrieved policy documents provided for verification).")

        # 6. Actionability (15)
        earned, note = _eval_actionability(lower_text, text)
        total_earned += earned
        total_possible += 15
        notes.append(note)
        dimensions.append({"name": "Actionability", "earned": earned, "max": 15, "note": note})

        # 7. Personalization (10)
        res_personal = _eval_personalization(lower_text, customer_message, history, product_name)
        if res_personal is not None:
            earned, note = res_personal
            total_earned += earned
            total_possible += 10
            notes.append(note)
            dimensions.append({"name": "Personalization", "earned": earned, "max": 10, "note": note})
        else:
            notes.append("ℹ️ Personalization: Skipped (no customer message or context provided to compare).")

        # 8. Professionalism (5)
        earned, note = _eval_professionalism(text, lower_text)
        total_earned += earned
        total_possible += 5
        notes.append(note)
        dimensions.append({"name": "Professionalism", "earned": earned, "max": 5, "note": note})

        # Strict consistency: total score matches exact sum of evaluated dimensions normalized to 100
        if total_possible > 0:
            final_score = int(round((total_earned / total_possible) * 100))
            final_score = max(0, min(100, final_score))
        else:
            final_score = 0

        # LLM qualitative coaching section (what you did well / what to improve / rewrite)
        feedback = None
        if llm_client.is_llm_available():
            policy_ctx = "\n".join(
                f"- {p.get('doc_name', 'KB')} (p.{p.get('page', 1)}): {p.get('text', '')[:250]}"
                for p in (policies or [])[:2]
            )
            prompt = (
                f"Product: {product_name or 'Support'}\n"
                f"Customer message: {customer_message or '(not provided)'}\n"
                f"Agent reply: {text}\n"
                f"Score breakdown ({final_score}/100): {[(d['name'], d['earned'], d['max']) for d in dimensions]}\n"
                f"Relevant KB policies:\n{policy_ctx or '(none)'}\n\n"
                "Return JSON with:\n"
                "- what_did_well: 1-3 short bullet strings praising specific strengths\n"
                "- what_to_improve: 1-3 short bullet strings pointing out concrete improvements\n"
                "- rewritten_reply: an improved, empathetic, concise customer-facing rewrite (2-3 sentences)."
            )
            llm_res = llm_client.generate_structured(
                prompt=prompt,
                schema=ReplyFeedbackLLMOutput,
                system_instruction="You are a supportive customer support coach. Keep feedback concise, specific, and grounded.",
                temperature=0.3,
            )
            if llm_res.used_llm and llm_res.data:
                feedback = {
                    "what_did_well": llm_res.data.what_did_well,
                    "what_to_improve": llm_res.data.what_to_improve,
                    "rewritten_reply": llm_res.data.rewritten_reply.strip(),
                    "used_llm": True,
                }

        if feedback is None:
            feedback = self._heuristic_feedback(
                reply_text=text,
                dimensions=dimensions,
                customer_message=customer_message,
                policies=policies,
                product_name=product_name,
            )

        return {
            "score": final_score,
            "earned_points": total_earned,
            "possible_points": total_possible,
            "notes": notes,
            "dimensions": dimensions,
            "what_did_well": feedback["what_did_well"],
            "what_to_improve": feedback["what_to_improve"],
            "rewritten_reply": feedback["rewritten_reply"],
            "used_llm": feedback["used_llm"],
        }

    def suggest_response_detailed(
        self,
        customer_text: str,
        session: Any = None,
        history: list[dict[str, Any]] | None = None,
        intent: str | None = None,
        emotion: str | None = None,
        escalation_response: Any = None,
        policy_chunks: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Generate a polite, empathetic, policy-grounded response with separate citations."""
        product_name = None
        if isinstance(session, dict):
            product_name = session.get("product") or session.get("config", {}).get("product")
        elif session:
            product_name = getattr(session, "product", None)
            if not product_name and hasattr(session, "config") and isinstance(session.config, dict):
                product_name = session.config.get("product")
        if not product_name or str(product_name).strip() in ("", "None"):
            product_name = "our store"
        product_name = str(product_name).strip()

        query = (customer_text or "").strip()
        if not query:
            return {
                "reply": f"Hello! How may I assist you with your {product_name} inquiry today?",
                "citations": [],
                "grounded_in_kb": False,
                "kb_policy_note": "",
                "used_llm": False,
            }

        # Filter to ONLY relevant chunks above threshold
        retrieved_chunks = policy_chunks
        if retrieved_chunks is None:
            try:
                retrieved_chunks = rag_stub.retrieve(query=query, k=3, product=product_name if product_name != "our store" else None)
            except TypeError:
                retrieved_chunks = rag_stub.retrieve(query=query, k=3)
            except Exception as exc:
                logger.warning("RAG retrieval failed during response suggestion: %s", exc)
                retrieved_chunks = []

        valid_chunks = [
            chunk for chunk in (retrieved_chunks or [])
            if chunk.get("score") is None or float(chunk.get("score", 0.0)) >= self.min_policy_score
        ]

        citations = [
            f"{c.get('doc_name') or c.get('source', 'KB')} (p.{c.get('page', 1)})"
            for c in valid_chunks[:2]
        ]

        # Try LLM generation grounded strictly in valid_chunks
        if llm_client.is_llm_available():
            hist_list = history or []
            hist_lines = []
            for m in hist_list[-6:]:
                r = (m.get("role") or m.get("speaker") or "customer") if isinstance(m, dict) else "customer"
                t = (m.get("text") or m.get("content") or "") if isinstance(m, dict) else ""
                if t.strip():
                    hist_lines.append(f"{r.title()}: {t.strip()}")

            if valid_chunks:
                kb_block = "\n".join(
                    f"[{i}] {c.get('doc_name', 'KB')} (p.{c.get('page', 1)}): {rag_stub._strip_pdf_running_headers(c.get('text', ''))}"
                    for i, c in enumerate(valid_chunks[:3], start=1)
                )
                kb_instruction = (
                    "Base your policy facts ONLY on the Knowledge Base Passages below. "
                    "Do NOT put filenames, page numbers, PDF headers, or internal coaching notes "
                    "(like 'Acknowledge the impact:' or 'Take ownership:') inside the customer-facing reply."
                )
            else:
                kb_block = "(No matching policy found in the Knowledge Base for this product/query.)"
                kb_instruction = (
                    "No KB policy exists for this query. Write a short, empathetic, helpful agent reply "
                    "offering a concrete next step or asking for clarifying details, and do NOT invent any specific policy timeframes or rules."
                )

            esc_note = ""
            if escalation_response:
                esc_note = f"Escalation Risk: {getattr(escalation_response, 'risk_score', 0)}% | Strategy: {getattr(escalation_response, 'recommended_strategy', '')}"

            system_instruction = (
                "You are an expert customer support representative writing a direct reply to a customer. "
                "Write in first person ('I'), warm, empathetic, concise (2-3 sentences), with a concrete next step. "
                + kb_instruction
            )
            prompt = (
                f"Product: {product_name}\n"
                f"Detected Intent: {intent or 'General inquiry'} | Customer Emotion: {emotion or 'Neutral'}\n"
                f"{esc_note}\n"
                f"Recent Conversation:\n{chr(10).join(hist_lines) or '(First turn)'}\n\n"
                f"Latest Customer Message: {query}\n\n"
                f"Knowledge Base Passages:\n{kb_block}\n\n"
                "Return JSON with: reply (string), cited_sources (list of source labels used), grounded_in_kb (boolean)."
            )
            llm_res = llm_client.generate_structured(
                prompt=prompt,
                schema=SuggestedReplyLLMOutput,
                system_instruction=system_instruction,
                temperature=0.35,
            )
            if llm_res.used_llm and llm_res.data:
                return {
                    "reply": llm_res.data.reply.strip(),
                    "citations": citations if valid_chunks else [],
                    "grounded_in_kb": bool(valid_chunks),
                    "kb_policy_note": "" if valid_chunks else "Knowledge base has no matching policy for this query.",
                    "used_llm": True,
                }

        # Safe heuristic fallback (never injects raw filename/FAQ header boilerplate)
        reply = self._heuristic_suggest_response(
            query=query,
            product_name=product_name,
            history=history or [],
            session=session,
            intent=intent,
            emotion=emotion,
            escalation_response=escalation_response,
            valid_chunks=valid_chunks,
        )
        return {
            "reply": reply,
            "citations": citations if valid_chunks else [],
            "grounded_in_kb": bool(valid_chunks),
            "kb_policy_note": "" if valid_chunks else "Knowledge base has no matching policy for this query.",
            "used_llm": False,
        }

    def _heuristic_suggest_response(
        self,
        *,
        query: str,
        product_name: str,
        history: list[dict[str, Any]],
        session: Any,
        intent: str | None,
        emotion: str | None,
        escalation_response: Any,
        valid_chunks: list[dict[str, Any]],
    ) -> str:
        """Clean, natural heuristic fallback suggestion without raw PDF filename dumps."""
        query_lower = query.lower()

        hist_list = history
        if not hist_list and session:
            hist_list = session.get("messages", []) if isinstance(session, dict) else getattr(session, "messages", []) or []

        customer_turns = [
            m for m in hist_list
            if (isinstance(m, dict) and m.get("role") in ("customer", "user"))
            or (hasattr(m, "speaker") and str(getattr(m, "speaker", "")).lower() in ("customer", "user"))
        ]
        is_first_turn = len(customer_turns) <= 1

        order_match = re.search(r"\b(#\d+|[A-Za-z]{2,}-\d+|\d{4,})\b", query)
        order_val = order_match.group(1) if order_match else ""
        if not order_val and hist_list:
            for m in hist_list:
                prev_text = m.get("text") if isinstance(m, dict) else getattr(m, "text", "")
                m_match = re.search(r"\b(#\d+|[A-Za-z]{2,}-\d+|\d{4,})\b", str(prev_text or ""))
                if m_match:
                    order_val = m_match.group(1)
                    break

        if not intent:
            if any(w in query_lower for w in ["refund", "charge", "billing", "invoice", "payment", "money", "twice"]):
                intent = "Refund / billing"
            elif any(w in query_lower for w in ["cancel", "close my account", "unsubscribe"]):
                intent = "Cancellation"
            elif any(w in query_lower for w in ["delivery", "order", "shipping", "package", "tracking", "arrived"]):
                intent = "Delivery / order"
            elif any(w in query_lower for w in ["password", "account", "locked", "sign in", "login"]):
                intent = "Account access"
            elif any(w in query_lower for w in ["error", "broken", "bug", "not working", "crash"]):
                intent = "Technical issue"
            else:
                intent = "General inquiry"

        # Pick a chunk that hasn't already been echoed verbatim in prior agent replies
        past_agent_texts = " ".join(
            str(m.get("text") if isinstance(m, dict) else getattr(m, "text", "") or "").lower()
            for m in hist_list
            if (isinstance(m, dict) and (m.get("role") or m.get("speaker") or "").lower() in ("agent", "assistant"))
        )
        policy_fact = ""
        alt_policy_fact = ""
        for ch in valid_chunks:
            fact = _clean_policy_fact(ch.get("text", ""))
            if not fact:
                continue
            if not policy_fact and fact[:40].lower() not in past_agent_texts:
                policy_fact = fact
            elif not alt_policy_fact:
                alt_policy_fact = fact
        if not policy_fact and valid_chunks:
            policy_fact = _clean_policy_fact(valid_chunks[0].get("text", ""))

        requires_supervisor = bool(getattr(escalation_response, "requires_supervisor", False)) if escalation_response else False
        warning_flags = getattr(escalation_response, "warning_flags", []) if escalation_response else []
        suggested_phrase = getattr(escalation_response, "suggested_de_escalation_phrase", "") if escalation_response else ""
        if not requires_supervisor:
            requires_supervisor = any(w in query_lower for w in ["supervisor", "manager", "team lead", "transfer me"])

        # Closing / gratitude
        if any(w in query_lower for w in ["thank you", "thanks", "great", "perfect", "appreciate", "works now", "that helped", "all set", "goodbye", "ok thanks"]):
            return (
                f"You're very welcome! I'm glad I could help with your {product_name} request today. "
                "Please let me know if anything else comes up!"
            )

        # Supervisor request
        if requires_supervisor or "SUPERVISOR_REQUEST" in warning_flags:
            return (
                f"I completely understand your frustration and your request to speak with a supervisor. "
                f"I am preparing a warm transfer for your {product_name} case right away so you won't have to repeat anything, "
                "and I can also start resolving the issue immediately while we connect."
            )

        # Churn / Legal threat
        if suggested_phrase and ("CHURN_THREAT" in warning_flags or "LEGAL_REGULATORY_THREAT" in warning_flags):
            return (
                f"I truly apologize for this experience with {product_name}. {suggested_phrase} "
                "Please let me know your preferred resolution so I can take immediate action."
            )

        # Direct refund request
        is_direct_refund_req = any(
            p in query_lower
            for p in [
                "can you refund", "can u refund", "will you refund", "will i get a refund",
                "can i get a refund", "refund my amount", "refund my money", "i want a refund",
                "give me a refund", "get a refund", "refund me", "process my refund", "issue a refund",
            ]
        ) or (("refund" in query_lower or "charged twice" in query_lower or "duplicate" in query_lower) and any(w in query_lower for w in ["can", "please", "want", "my", "amount", "money"]))

        if is_direct_refund_req:
            fact_note = f" {policy_fact}" if policy_fact else ""
            if order_val:
                return (
                    f"I'm very sorry about the billing issue on {product_name} order {order_val}.{fact_note} "
                    "I can verify the transaction and initiate the refund right away—shall I go ahead and process that to your original payment method?"
                )
            return (
                f"I'm sorry about the billing trouble with {product_name}.{fact_note} "
                "Could you please share your order number or account email so I can verify the charge and issue the refund right away?"
            )

        # Turn 2+: Confusion / "where do I find" / "explain step by step"
        is_confusion_or_howto = any(
            p in query_lower
            for p in ("don't understand", "dont understand", "confused", "step by step", "where do i", "how do i", "what do you mean", "explain")
        )
        if not is_first_turn and is_confusion_or_howto:
            if policy_fact:
                return (
                    f"Of course—let's walk through this step by step. {policy_fact} "
                    "Once you try that step, let me know what appears on your screen so I can guide you further."
                )
            return (
                f"Of course—let me break this down clearly for your {product_name} issue. "
                "First, confirm the account email or order number you're using, and tell me the exact error or screen you see so we can take the next step together."
            )

        # Turn 2+: Customer pushing back on unhelpful/incomplete response ("didn't answer my question", "still isn't fixed")
        is_pushback = any(
            p in query_lower
            for p in (
                "didn't answer", "didnt answer", "isn't fixed", "isnt fixed", "not fixed",
                "going in circles", "what are you actually", "brushing it off", "nothing has changed",
            )
        )
        if not is_first_turn and is_pushback:
            fact_clause = f" {policy_fact}" if policy_fact else ""
            if intent == "Technical issue":
                return (
                    f"I'm really sorry my last reply didn't give you a clear answer on your {product_name} issue.{fact_clause} "
                    "I will take ownership of this right now—please share your order ID (or serial number) and what happens when you try to use it so I can start diagnostics or a warranty/replacement review."
                )
            if intent == "Refund / billing":
                return (
                    f"I apologize for not giving you a concrete resolution yet on {product_name}.{fact_clause} "
                    "If you share your order ID and transaction reference, I will verify the payment right away and open a billing review for you."
                )
            if intent == "Delivery / order":
                return (
                    f"I understand why this delay is frustrating, and I'm sorry for the unclear response.{fact_clause} "
                    "Please share your order ID so I can check the carrier tracking history right now and start an investigation if needed."
                )
            if intent == "Account access":
                return (
                    f"I'm sorry for not answering clearly earlier.{fact_clause} "
                    "Please confirm the registered email on your account and whether you see a lock message or missing reset email so I can resolve access right away."
                )
            return (
                f"I apologize that my previous message wasn't helpful for your {product_name} issue.{fact_clause} "
                "Please share your order ID and a quick description of the exact problem so I can take concrete action right now."
            )

        # Turn 2+: Customer tried a step / asks "did it work?" / still unresolved
        is_followup_check = any(
            p in query_lower
            for p in ("tried", "didn't work", "did not work", "not sure it worked", "did it", "still", "same", "again")
        )
        if not is_first_turn and is_followup_check:
            next_fact = alt_policy_fact or policy_fact
            if next_fact and next_fact[:40].lower() not in past_agent_texts:
                return (
                    f"Thanks for checking that. {next_fact} "
                    "If the issue persists after this check, I can escalate your case for specialist review right away."
                )
            return (
                f"Thank you for trying that and letting me know. Since it still hasn't updated on {product_name}, "
                "I'm checking your case status directly now and will escalate it to our specialist team if needed—could you confirm your order ID?"
            )

        # Turn 2+: General follow-up (NEVER repeat welcome greeting on Turn 2+)
        if not is_first_turn:
            if emotion in ("Angry", "Frustrated"):
                return (
                    f"I apologize for the continued trouble with {product_name}. "
                    f"{policy_fact + ' ' if policy_fact else ''}"
                    "Let me take ownership and verify your account details right now so we can get this settled."
                )
            if policy_fact:
                return (
                    f"Got it—here is the next detail for {product_name}: {policy_fact} "
                    "Let me know if you'd like me to proceed with this on your account."
                )
            return (
                f"Thanks for the update on {product_name}. I'm reviewing your details now—"
                "please let me know what you'd like me to check or confirm next."
            )

        # Turn 1 only: Initial greeting + policy or clarifying question
        if policy_fact:
            empathy = (
                f"I'm very sorry for the trouble with {product_name}. "
                if emotion in ("Angry", "Frustrated")
                else f"Thanks for reaching out about {product_name}. "
            )
            if order_val:
                return (
                    f"{empathy}I've pulled up order {order_val}. {policy_fact} "
                    "I'll take care of the next step for you right now—would you like me to proceed?"
                )
            return (
                f"{empathy}{policy_fact} "
                "Could you share your order number or account email so I can complete this for you?"
            )

        if emotion in ("Angry", "Frustrated"):
            return (
                f"I'm really sorry for the frustration this has caused with {product_name}. "
                "I don't see a specific policy document covering this case in our knowledge base, "
                "so I'll review your account details directly—could you confirm your order number or what you've tried so far?"
            )
        return (
            f"Hello! Thanks for reaching out about {product_name}. "
            "Could you share a few more details (such as your order number or account email) so I can look into this and help you right away?"
        )

    def suggest_response(
        self,
        customer_text: str,
        session: Any = None,
        history: list[dict[str, Any]] | None = None,
        intent: str | None = None,
        emotion: str | None = None,
        escalation_response: Any = None,
        policy_chunks: list[dict[str, Any]] | None = None,
    ) -> str:
        """Return the suggested customer-facing response text."""
        res = self.suggest_response_detailed(
            customer_text=customer_text,
            session=session,
            history=history,
            intent=intent,
            emotion=emotion,
            escalation_response=escalation_response,
            policy_chunks=policy_chunks,
        )
        return res["reply"]

    def run(self, session: Any, message: str, role: str | None = None) -> AgentResult:
        """Standard orchestrator agent entry point: agent.run(session, message) -> AgentResult."""
        clean_message = (message or "").strip()
        session_id = getattr(session, "session_id", "sess-default") or "sess-default"
        normalized_role = str(role).lower().strip() if role else None

        if normalized_role in ("agent", "representative", "reply"):
            customer_msg = None
            history = None
            product = None

            if isinstance(session, dict):
                history = session.get("messages", [])
                product = session.get("product")
            elif session:
                history = getattr(session, "messages", None)
                product = getattr(session, "product", None)

            if history:
                for item in reversed(history):
                    speaker = ""
                    text = ""
                    if isinstance(item, dict):
                        speaker = (item.get("role") or item.get("speaker") or "").lower()
                        text = item.get("text") or item.get("content") or ""
                    elif hasattr(item, "speaker"):
                        sp = getattr(item, "speaker", "")
                        speaker = getattr(sp, "value", str(sp)).lower()
                        text = getattr(item, "content", "") or getattr(item, "text", "")

                    if speaker in ("customer", "user") and text.strip():
                        customer_msg = text.strip()
                        break

            policies = None
            if customer_msg:
                try:
                    policies = rag_stub.retrieve(
                        query=customer_msg,
                        k=2,
                        product=product,
                        min_score=self.min_policy_score,
                    )
                except Exception:
                    policies = None

            evaluation = self.evaluate_reply(
                clean_message,
                customer_message=customer_msg,
                history=history,
                policies=policies,
                product_name=product,
            )
            payload = {
                "action": "evaluate_reply",
                "score": evaluation["score"],
                "notes": evaluation["notes"],
                "evaluation": evaluation,
            }
        else:
            suggestion = self.suggest_response(clean_message, session)
            payload = {
                "action": "suggest_response",
                "suggestion": suggestion,
                "suggested_response": suggestion,
            }

        return AgentResult(
            session_id=session_id,
            agent_type=self.AGENT_TYPE,
            result=payload,
        )
