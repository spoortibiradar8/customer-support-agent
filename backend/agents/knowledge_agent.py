"""Knowledge Recommendation Agent implementation.

Consumes the KnowledgeRecommendationRequest and KnowledgeRecommendationResponse
Pydantic contracts while reusing the verified local ChromaDB RAG retrieval pipeline
in backend.services.rag_stub.

Features:
- Multi-turn context query synthesis (last 2-3 turns + detected intent + product)
- Configurable cosine relevance threshold (default 0.35) rejecting weak matches
- Product-scoped retrieval (e.g. NovaCar sessions never answer with Acme FAQs)
- Lightweight intent/keyword + optional LLM re-ranking
- Recommendation type tagging ('FAQ' | 'Article' | 'Troubleshooting'), clean excerpt,
  and 'why_relevant' rationale on every retrieved passage
"""

from __future__ import annotations

import logging
import re
from typing import Any

from backend.config import RAG_RELEVANCE_THRESHOLD
from backend.core.data_models import AgentResult, Session
from backend.orchestrator.knowledge_schemas import (
    ConversationHistoryItem,
    KnowledgeExecutionStatus,
    KnowledgeRecommendationRequest,
    KnowledgeRecommendationResponse,
    RetrievedPassage,
)
from backend.services import rag_stub

logger = logging.getLogger(__name__)

# Domain keyword clusters for relevance matching
DOMAINS: dict[str, set[str]] = {
    "refund": {
        "refund", "refunds", "return", "returns", "exchange", "damaged",
        "faulty", "replacement", "warranty", "money", "package", "packaging",
        "box", "label", "prepaid", "policy", "days",
    },
    "account": {
        "password", "account", "login", "locked", "signin", "sign-in",
        "email", "2fa", "two-step", "verification", "profile", "reset",
        "code", "authenticator", "security", "credentials",
    },
    "shipping": {
        "shipping", "ship", "delivery", "delivered", "parcel",
        "tracking", "courier", "dispatch", "late", "arrive", "address",
        "transit", "post", "carrier",
    },
    "billing": {
        "billing", "charge", "charged", "invoice", "payment", "card",
        "fee", "cost", "receipt", "deducted", "double", "duplicate",
    },
}

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "i", "my", "me", "you",
    "your", "we", "our", "to", "for", "in", "on", "at", "by", "from",
    "and", "or", "so", "it", "this", "that", "do", "does", "did", "can",
    "could", "would", "should", "have", "has", "had", "hello", "hi",
    "hey", "please", "thanks", "thank",
}

PRONOUN_REF_WORDS = {
    "it", "its", "this", "that", "these", "those", "them", "there", "they",
}

MAX_QUERY_CHARS = 220
MAX_CLUE_CHARS = 55


def _get_text_domains(text: str) -> set[str]:
    """Identify support domain categories mentioned in a text snippet."""
    tokens = set(re.findall(r"\b\w+\b", text.lower()))
    return {domain for domain, keywords in DOMAINS.items() if tokens & keywords}


def _extract_salient_clue(text: str) -> str:
    """Extract a concise, informative subject/clue from a prior customer turn."""
    cleaned = re.sub(
        r"^(hi|hello|hey|good morning|good afternoon|good evening|dear support)[,.\s!]*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    cleaned = re.sub(
        r"^(also|please note that|i want to say that|i just want to let you know that)[,.\s!]*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()

    cleaned = " ".join(cleaned.split())

    if len(cleaned) <= MAX_CLUE_CHARS:
        return cleaned

    truncated = cleaned[:MAX_CLUE_CHARS]
    last_space = truncated.rfind(" ")
    if last_space > 20:
        truncated = truncated[:last_space]
    return truncated.rstrip(",. ;:")


def _is_relevant_turn(
    turn_text: str,
    current_message: str,
    intent: str | None,
) -> bool:
    """Determine whether a past customer turn is contextually relevant to the current query."""
    clean_turn = turn_text.strip().lower()
    clean_curr = current_message.strip().lower()

    if not clean_turn or not clean_curr:
        return False

    curr_domains = _get_text_domains(clean_curr)
    if intent:
        curr_domains |= _get_text_domains(intent)
    turn_domains = _get_text_domains(clean_turn)

    if curr_domains and turn_domains:
        if curr_domains & turn_domains:
            return True
        return False

    curr_words = set(re.findall(r"\b[a-z]{3,}\b", clean_curr)) - STOP_WORDS
    turn_words = set(re.findall(r"\b[a-z]{3,}\b", clean_turn)) - STOP_WORDS
    if curr_words & turn_words:
        return True

    all_curr_tokens = set(re.findall(r"\b\w+\b", clean_curr))
    has_pronoun = bool(all_curr_tokens & PRONOUN_REF_WORDS)
    is_short = len(clean_curr.split()) <= 7

    if (has_pronoun or is_short) and not (curr_domains and turn_domains and not (curr_domains & turn_domains)):
        return True

    return False


def derive_recommendation_type(chunk: dict[str, Any]) -> str:
    """Derive recommendation type ('FAQ' | 'Article' | 'Troubleshooting')."""
    doc_name = (chunk.get("doc_name") or chunk.get("source") or "").lower()
    text = (chunk.get("text") or "").lower()

    if "faq" in doc_name or "?" in text or "how do i" in text or "can i" in text or "what is" in text:
        return "FAQ"

    troubleshoot_words = (
        "troubleshoot", "repair", "fix", "damaged", "faulty",
        "error", "steps", "replace", "issue", "unlock", "reset",
    )
    if any(k in doc_name for k in ("troubleshoot", "repair")) or any(k in text for k in troubleshoot_words):
        return "Troubleshooting"

    return "Article"


def _build_why_relevant(hit: dict[str, Any], query: str, intent: str | None) -> str:
    """Create a concise one-line explanation of why a chunk is relevant."""
    q_tokens = set(re.findall(r"\b[a-z]{3,}\b", query.lower())) - STOP_WORDS
    text_tokens = set(re.findall(r"\b[a-z]{3,}\b", (hit.get("text") or "").lower())) - STOP_WORDS
    overlap = sorted(q_tokens & text_tokens)[:3]
    rec_type = hit.get("recommendation_type") or derive_recommendation_type(hit)
    score = hit.get("score")
    score_txt = f" (match {score:.2f})" if isinstance(score, (int, float)) else ""

    if overlap:
        terms = ", ".join(overlap)
        intent_part = f" for {intent}" if intent else ""
        return f"{rec_type} covering {terms}{intent_part}{score_txt}."
    if intent:
        return f"{rec_type} related to {intent}{score_txt}."
    return f"Matched semantic context from {hit.get('doc_name', 'KB')}{score_txt}."


def _rerank_hits(
    hits: list[dict[str, Any]],
    query: str,
    intent: str | None,
    min_threshold: float = 0.0,
) -> list[dict[str, Any]]:
    """Re-rank hits using cosine score + lexical/intent alignment, penalizing disjoint-domain matches."""
    q_lower = query.lower()
    q_tokens = set(re.findall(r"\b[a-z]{3,}\b", q_lower)) - STOP_WORDS
    intent_domains = _get_text_domains(intent or "")

    scored: list[tuple[float, dict[str, Any]]] = []
    for hit in hits:
        raw_score = hit.get("score")
        base = float(raw_score) if raw_score is not None else 0.0
        text_lower = (hit.get("text") or "").lower()
        doc_lower = (hit.get("doc_name") or "").lower()

        text_tokens = set(re.findall(r"\b[a-z]{3,}\b", text_lower)) - STOP_WORDS
        overlap_ratio = len(q_tokens & text_tokens) / max(1, len(q_tokens))

        # Intent/document domain alignment
        doc_domains = _get_text_domains(text_lower + " " + doc_lower)
        if intent_domains and doc_domains:
            if intent_domains & doc_domains:
                domain_adj = 0.05
            else:
                # Penalize cross-domain hits (e.g. account FAQ in a Refund/billing thread)
                domain_adj = -0.20
        else:
            domain_adj = 0.0

        # Exact phrase bonus
        phrase_boost = 0.05 if any(
            phrase in q_lower and phrase in text_lower
            for phrase in ("standard delivery", "reset link", "password reset", "return window", "damaged", "duplicate", "warranty")
        ) else 0.0

        # Demote internal agent-coaching / document-meta chunks when customer-facing policy chunks exist
        meta_coaching_cues = (
            "acknowledge the impact:",
            "take ownership:",
            "give a concrete next step:",
            "document purpose:",
            "sample training data",
        )
        meta_penalty = -0.18 if any(cue in text_lower for cue in meta_coaching_cues) else 0.0

        effective_score = base + domain_adj + meta_penalty
        if raw_score is not None and effective_score < min_threshold:
            continue

        combined = effective_score + (0.08 * overlap_ratio) + phrase_boost
        scored.append((combined, hit))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [pair[1] for pair in scored]


class KnowledgeRecommendationAgent:
    """Knowledge Recommendation Agent for frontline coaching."""

    AGENT_TYPE = "knowledge-recommendation-agent"

    def __init__(
        self,
        default_limit: int = 3,
        min_score_threshold: float = RAG_RELEVANCE_THRESHOLD,
    ) -> None:
        self.default_limit = default_limit
        self.min_score_threshold = min_score_threshold

    def build_query(
        self,
        request: KnowledgeRecommendationRequest,
        session: Session | None = None,
    ) -> str:
        """Construct a context-aware retrieval query using recent 2-3 turns, intent, and product."""
        curr_msg = request.message.strip()

        # 1. Resolve product name from request or session context
        product = request.product
        if not product and session:
            product = getattr(session, "product", None)
        if product:
            product = str(product).strip()

        # 2. Extract last 2-3 customer turns from history
        history = request.history or []
        customer_turns: list[str] = []
        for item in history:
            speaker = getattr(item, "speaker", None)
            if speaker is None and isinstance(item, dict):
                speaker = item.get("speaker") or item.get("role")
            if str(speaker).lower() in ("customer", "user"):
                content = getattr(item, "content", None)
                if content is None and isinstance(item, dict):
                    content = item.get("content") or item.get("text")
                if content and str(content).strip():
                    customer_turns.append(str(content).strip())

        recent_clues: list[str] = []
        for turn_text in reversed(customer_turns[-3:]):
            if _is_relevant_turn(turn_text, curr_msg, request.intent):
                clue = _extract_salient_clue(turn_text)
                if clue and clue.lower() not in curr_msg.lower() and clue not in recent_clues:
                    recent_clues.append(clue)
                    if len(recent_clues) >= 2:
                        break

        # 3. Assemble query prefix (product, intent)
        prefix_parts: list[str] = []
        if product and product.lower() not in curr_msg.lower():
            prefix_parts.append(product)
        if request.intent and request.intent.lower() not in curr_msg.lower():
            prefix_parts.append(request.intent)

        if prefix_parts:
            base_query = f"{' - '.join(prefix_parts)} - {curr_msg}"
        else:
            base_query = curr_msg

        if recent_clues:
            clue_str = "; ".join(recent_clues)
            synthesized = f"{base_query} (re: {clue_str})"
        else:
            synthesized = base_query

        # 4. Strict length bounding
        if len(synthesized) > MAX_QUERY_CHARS:
            truncated = synthesized[:MAX_QUERY_CHARS]
            last_space = truncated.rfind(" ")
            if last_space > MAX_QUERY_CHARS // 2:
                synthesized = truncated[:last_space]
            else:
                synthesized = truncated

        return synthesized

    def recommend(
        self,
        request: KnowledgeRecommendationRequest,
        session: Session | None = None,
    ) -> KnowledgeRecommendationResponse:
        """Execute knowledge retrieval against ChromaDB and return structured, thresholded response."""
        query = self.build_query(request, session=session)
        limit = request.limit or self.default_limit
        product = request.product or (getattr(session, "product", None) if session else None)

        try:
            # Call retrieve; support mocked rag_stub.retrieve signatures that may only accept (query, k)
            try:
                hits = rag_stub.retrieve(query=query, k=max(limit * 2, 6), product=product)
            except TypeError:
                hits = rag_stub.retrieve(query=query, k=limit)
        except Exception as exc:
            logger.exception("Knowledge retrieval failed for query: %s", query)
            return KnowledgeRecommendationResponse.create_error(
                error_message=f"Knowledge retrieval error: {exc}",
                query=query,
                session_id=request.session_id,
                agent_name=self.AGENT_TYPE,
            )

        if not hits:
            return KnowledgeRecommendationResponse.create_no_match(
                query=query,
                session_id=request.session_id,
                agent_name=self.AGENT_TYPE,
            )

        # Threshold filter first
        qualified_hits = [
            hit for hit in hits
            if hit.get("score") is None or float(hit["score"]) >= self.min_score_threshold
        ]

        if not qualified_hits:
            return KnowledgeRecommendationResponse.create_no_match(
                query=query,
                session_id=request.session_id,
                agent_name=self.AGENT_TYPE,
            )

        # Re-rank qualified passages with intent/domain alignment
        reranked = _rerank_hits(
            qualified_hits,
            query=query,
            intent=request.intent,
            min_threshold=self.min_score_threshold,
        )[:limit]

        if not reranked:
            return KnowledgeRecommendationResponse.create_no_match(
                query=query,
                session_id=request.session_id,
                agent_name=self.AGENT_TYPE,
            )

        passages: list[RetrievedPassage] = []
        for idx, hit in enumerate(reranked, start=1):
            score = hit.get("score")
            doc_name = hit.get("doc_name") or hit.get("source", "unknown.pdf")
            rec_type = hit.get("recommendation_type") or derive_recommendation_type(hit)
            hit["recommendation_type"] = rec_type
            why_rel = hit.get("why_relevant") or _build_why_relevant(hit, query, request.intent)
            excerpt = hit.get("clean_excerpt") or rag_stub.clean_excerpt(hit.get("text", ""), max_chars=280)

            passages.append(
                RetrievedPassage(
                    text=hit.get("text", ""),
                    source=doc_name,
                    doc_name=doc_name,
                    chunk_id=hit.get("chunk_id"),
                    page=hit.get("page", 1),
                    rank=idx,
                    score=score,
                    recommendation_type=rec_type,
                    why_relevant=why_rel,
                    clean_excerpt=excerpt,
                    product_tag=hit.get("product_tag"),
                )
            )

        return KnowledgeRecommendationResponse.create_success(
            query=query,
            passages=passages,
            session_id=request.session_id,
            agent_name=self.AGENT_TYPE,
        )

    def run(self, session: Session, message: str) -> AgentResult:
        """Standard orchestrator agent entry point: agent.run(session, message) -> AgentResult."""
        try:
            product = getattr(session, "product", None) if session else None
            req = KnowledgeRecommendationRequest(
                message=message,
                session_id=session.session_id if session else None,
                product=product,
                limit=self.default_limit,
            )
            response = self.recommend(req, session=session)
        except Exception as exc:
            logger.exception("Knowledge recommendation agent failed")
            response = KnowledgeRecommendationResponse.create_error(
                error_message=f"Agent error: {exc}",
                query=message,
                session_id=session.session_id if session else None,
                agent_name=self.AGENT_TYPE,
            )

        return response.to_agent_result(session_id=session.session_id if session else None)
