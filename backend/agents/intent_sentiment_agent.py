"""Intent & Sentiment Analysis Agent (LLM-powered with consistent heuristic fallback).

Analyzes the latest customer message WITH full conversation history to produce:
- intent (primary, persistent across contextual follow-ups)
- secondary_intents
- sentiment (Positive / Neutral / Negative)
- emotion (Calm / Confused / Neutral / Frustrated / Angry / Satisfied)
- frustration_score (0-100)
- satisfaction_trend (Improving / Stable / Declining)
- rationale (one-line explanation)

Enforces strict consistency between sentiment, emotion, frustration_score, and trend.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.services import llm_client

logger = logging.getLogger(__name__)

PRIMARY_INTENTS = [
    "Refund / billing",
    "Cancellation",
    "Technical issue",
    "Delivery / order",
    "Account access",
    "General inquiry",
]

INTENT_KEYWORDS: dict[str, list[str]] = {
    "Refund / billing": [
        "refund", "charge", "charged", "billing", "invoice", "payment",
        "money", "twice", "double", "duplicate", "overcharged", "fee", "credit",
    ],
    "Cancellation": [
        "cancel", "cancellation", "close my account", "unsubscribe", "end subscription",
    ],
    "Technical issue": [
        "error", "not working", "broken", "crash", "bug", "defect",
        "faulty", "switch", "switches", "mouse", "keyboard", "damaged", "warranty",
    ],
    "Delivery / order": [
        "delivery", "shipping", "shipped", "parcel", "package",
        "tracking", "courier", "arrived", "dispatch", "late", "delayed",
    ],
    "Account access": [
        "password", "account", "locked", "lockout", "access", "sign in",
        "signin", "login", "2fa", "two-step", "authenticator", "reset",
        "change email", "update email",
    ],
}

NEG_WORDS = [
    "angry", "ridiculous", "unacceptable", "worst", "terrible", "furious",
    "useless", "waiting", "never", "not working", "broken", "cancel",
    "lawyer", "complaint", "charged", "twice", "problem", "issue",
    "frustrated", "annoyed", "suffered", "delay", "delayed", "still",
    "again", "disappointed", "scam", "fraud", "didn't answer", "didnt answer",
    "not fixed", "isn't fixed", "isnt fixed", "going in circles", "unhelpful",
    "at all",
]
POS_WORDS = [
    "thanks", "thank you", "great", "perfect", "appreciate", "resolved",
    "works", "happy", "helpful", "awesome", "wonderful", "relieved", "fixed",
]
CONFUSED_WORDS = [
    "confused", "don't understand", "not sure", "where do i", "how do i",
    "what do you mean", "unclear", "lost", "explain",
]


class IntentSentimentLLMOutput(BaseModel):
    """Structured JSON schema returned by Gemini for intent & sentiment analysis."""

    intent: str = Field(..., description="Primary customer intent category.")
    secondary_intents: list[str] = Field(default_factory=list, description="Any secondary intents detected.")
    sentiment: Literal["Positive", "Neutral", "Negative"] = Field(..., description="Overall sentiment polarity.")
    emotion: Literal["Calm", "Confused", "Neutral", "Frustrated", "Angry", "Satisfied"] = Field(
        ..., description="Primary customer emotion."
    )
    frustration_score: int = Field(..., ge=0, le=100, description="Frustration percentage (0-100).")
    satisfaction_trend: Literal["Improving", "Stable", "Declining"] = Field(
        ..., description="Direction of customer satisfaction across the conversation."
    )
    rationale: str = Field(..., min_length=3, description="Concise one-line rationale.")


def validate_and_align_consistency(
    *,
    sentiment: str,
    emotion: str,
    frustration_score: int,
    satisfaction_trend: str,
    previous_frustration: int | None = None,
) -> tuple[str, str, int, str]:
    """Enforce logical consistency across sentiment, emotion, frustration_score, and trend.

    Prevents contradictions such as frustration=48% labelled as plain 'Neutral'
    with a 'Declining' trend, or 'Satisfied' with high frustration.
    """
    score = max(0, min(100, int(round(frustration_score))))
    sent = sentiment if sentiment in ("Positive", "Neutral", "Negative") else "Neutral"
    emo = emotion if emotion in ("Calm", "Confused", "Neutral", "Frustrated", "Angry", "Satisfied") else "Neutral"
    trend = satisfaction_trend if satisfaction_trend in ("Improving", "Stable", "Declining") else "Stable"

    # Align trend with prior frustration delta if clearly contradicted
    if previous_frustration is not None:
        delta = score - previous_frustration
        if delta >= 15 and trend == "Improving":
            trend = "Declining"
        elif delta <= -15 and trend == "Declining":
            trend = "Improving"

    # High frustration rules (>= 72)
    if score >= 72:
        sent = "Negative"
        if emo not in ("Angry", "Frustrated"):
            emo = "Angry" if score >= 78 else "Frustrated"
        elif emo == "Frustrated" and score >= 85:
            emo = "Angry"
    # Moderate frustration rules (42 - 71): cannot be plain Neutral or Positive/Calm/Satisfied
    elif score >= 42:
        sent = "Negative"
        if emo in ("Neutral", "Calm", "Satisfied"):
            emo = "Frustrated"
    # Moderate-low frustration (35 - 41) with declining trend cannot be plain Neutral
    elif score >= 35 and trend == "Declining":
        sent = "Negative"
        if emo in ("Neutral", "Calm", "Satisfied"):
            emo = "Frustrated"
    # Low frustration rules (< 42)
    else:
        if emo in ("Angry", "Frustrated"):
            # If model explicitly selected Angry/Frustrated, lift score or relax emotion
            if sent == "Negative":
                score = max(score, 45)
                emo = "Frustrated" if score < 75 else "Angry"
            else:
                emo = "Calm" if score <= 25 else "Neutral"
        elif emo == "Satisfied" or sent == "Positive":
            sent = "Positive"
            emo = "Satisfied"
            score = min(score, 25)
        elif emo == "Confused":
            sent = "Neutral"
        elif emo == "Calm":
            sent = "Neutral" if score > 20 else "Positive" if trend == "Improving" else "Neutral"
        else:
            # Plain Neutral
            sent = "Neutral"
            if trend == "Declining" and score >= 30:
                sent = "Negative"
                emo = "Frustrated"
                score = max(score, 42)

    return sent, emo, score, trend


def _extract_prior_intent_and_frustration(
    history: list[dict[str, Any]],
    cfg: dict[str, Any] | None = None,
    current_message: str | None = None,
) -> tuple[str | None, int | None]:
    """Infer the active intent and prior frustration from prior conversation history or config."""
    prior_intent: str | None = None
    prior_frustration: int | None = None

    # Exclude the latest message if already appended to history
    prior_hist = list(history)
    if prior_hist and current_message:
        last_item = prior_hist[-1]
        last_txt = (last_item.get("text") or last_item.get("content") or "") if isinstance(last_item, dict) else ""
        if last_txt.strip() == current_message.strip():
            prior_hist = prior_hist[:-1]

    # Check stored analyses if attached to cfg/session
    if cfg and isinstance(cfg, dict):
        prev_analyses = cfg.get("analyses") or []
        if prev_analyses and isinstance(prev_analyses[-1], dict):
            cand_intent = prev_analyses[-1].get("intent")
            if cand_intent and cand_intent != "General inquiry":
                prior_intent = cand_intent
            if "frustration" in prev_analyses[-1]:
                prior_frustration = int(prev_analyses[-1]["frustration"])

    # Scan prior customer messages in history for persistent intent (use word boundaries)
    if not prior_intent:
        for item in prior_hist:
            role = (item.get("role") or item.get("speaker") or "").lower() if isinstance(item, dict) else ""
            text = (item.get("text") or item.get("content") or "") if isinstance(item, dict) else ""
            if role in ("customer", "user") and text:
                lower = text.lower()
                for name, words in INTENT_KEYWORDS.items():
                    if any(re.search(rf"\b{re.escape(w)}\b", lower) for w in words):
                        prior_intent = name
                        break

    # Also check scenario in cfg as background intent hint
    if not prior_intent and cfg and isinstance(cfg, dict):
        scen = str(cfg.get("scenario") or "").lower()
        for name, words in INTENT_KEYWORDS.items():
            if any(re.search(rf"\b{re.escape(w)}\b", scen) for w in words):
                prior_intent = name
                break

    return prior_intent, prior_frustration


def _heuristic_analyze(
    text: str,
    history: list[dict[str, Any]],
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Context-aware keyword/heuristic fallback for intent and sentiment analysis."""
    clean = (text or "").strip()
    t = clean.lower()

    neg = sum(1 for word in NEG_WORDS if word in t)
    pos = sum(1 for word in POS_WORDS if word in t)
    n_cust = sum(
        1 for m in history
        if (m.get("role") if isinstance(m, dict) else getattr(m, "speaker", None)) in ("customer", "user")
    )

    urgency = 8 if any(w in t for w in ("today", "asap", "immediately", "urgent", "right now")) else 0
    billing_issue = 8 if any(w in t for w in ("charged", "twice", "double", "unauthorized", "fraud", "scam")) else 0
    exclamations = 10 if clean.count("!") >= 2 else 0
    caps_boost = 12 if len([w for w in clean.split() if len(w) >= 3 and w.isupper() and w.isalpha()]) >= 2 else 0
    repeat_frust = 8 if any(p in t for p in ("still the same", "still not", "again", "third time", "nothing has changed")) else 0

    prior_intent, prior_frustration = _extract_prior_intent_and_frustration(history, cfg, current_message=clean)

    # Check quality / helpfulness of the most recent agent reply in history
    last_agent_msg = ""
    prior_hist = list(history)
    if prior_hist:
        last_item = prior_hist[-1]
        if isinstance(last_item, dict) and (last_item.get("text") or last_item.get("content") or "").strip() == clean:
            prior_hist = prior_hist[:-1]
    for item in reversed(prior_hist):
        if isinstance(item, dict) and (item.get("role") or item.get("speaker") or "").lower() in ("agent", "assistant"):
            last_agent_msg = (item.get("text") or item.get("content") or "").strip().lower()
            break

    bad_agent_penalty = 0
    if last_agent_msg:
        is_rude_agent = any(w in last_agent_msg for w in ("stupid", "idiot", "dumb", "shut up", "useless", "not our problem", "whatever"))
        is_too_short_unhelpful = len(last_agent_msg.split()) < 5 and not any(w in last_agent_msg for w in ("sorry", "refund", "check", "help", "yes", "sure"))
        if is_rude_agent:
            bad_agent_penalty = 22
        elif is_too_short_unhelpful:
            bad_agent_penalty = 10

    # Mild turn fatigue only when negative/unresolved signals exist (do not artificially escalate calm turns)
    is_pushback = any(
        p in t
        for p in (
            "didn't answer", "didnt answer", "isn't fixed", "isnt fixed", "not fixed",
            "going in circles", "what are you actually", "brushing it off", "nothing has changed",
        )
    )
    is_confused_or_unresolved = is_pushback or any(w in t for w in CONFUSED_WORDS) or any(
        p in t for p in ("not sure it worked", "didn't work", "did it", "still", "explain step by step")
    )
    turn_factor = min(14, n_cust * 4) if (neg > 0 or repeat_frust > 0 or is_confused_or_unresolved) else 0
    pushback_boost = 18 if is_pushback else 0

    raw_frustration = max(
        0,
        min(
            100,
            22 + neg * 11 - pos * 20 + billing_issue + urgency + exclamations + caps_boost + repeat_frust + turn_factor + bad_agent_penalty + pushback_boost,
        ),
    )

    # Prevent frustration from artificially dropping on unresolved follow-up turns unless customer expressed relief/thanks
    if prior_frustration is not None and pos == 0:
        if bad_agent_penalty > 0 or is_pushback:
            raw_frustration = max(raw_frustration, min(100, prior_frustration + max(12, bad_agent_penalty)))
        elif is_confused_or_unresolved or neg > 0:
            raw_frustration = max(raw_frustration, prior_frustration)

    # Trend calculation
    if prior_frustration is not None:
        delta = raw_frustration - prior_frustration
        if delta >= 10:
            trend = "Declining"
        elif delta <= -10 or pos > 0:
            trend = "Improving"
        else:
            trend = "Stable"
    elif pos > 0 and neg == 0:
        trend = "Improving"
    elif raw_frustration >= 50:
        trend = "Declining"
    else:
        trend = "Stable"

    # Initial emotion & sentiment before consistency validation
    if raw_frustration >= 75:
        emotion = "Angry"
        sentiment = "Negative"
    elif raw_frustration >= 45:
        emotion = "Frustrated"
        sentiment = "Negative"
    elif raw_frustration <= 22 and pos > 0:
        emotion = "Satisfied"
        sentiment = "Positive"
    elif any(w in t for w in CONFUSED_WORDS) and "?" in clean and neg == 0:
        emotion = "Confused"
        sentiment = "Neutral"
    elif raw_frustration <= 30:
        emotion = "Calm"
        sentiment = "Neutral"
    else:
        emotion = "Neutral"
        sentiment = "Neutral"

    sentiment, emotion, frustration, trend = validate_and_align_consistency(
        sentiment=sentiment,
        emotion=emotion,
        frustration_score=raw_frustration,
        satisfaction_trend=trend,
        previous_frustration=prior_frustration,
    )

    # Primary & secondary intents with persistence across follow-up turns (word-boundary matching)
    intent_scores: list[tuple[int, str]] = []
    for name, words in INTENT_KEYWORDS.items():
        hits = sum(
            1 for word in words
            if re.search(rf"\b{re.escape(word)}\b", t)
        )
        if hits > 0:
            intent_scores.append((hits, name))

    intent_scores.sort(key=lambda pair: pair[0], reverse=True)
    matched_intents = [name for _, name in intent_scores]

    if matched_intents:
        top_hits, top_intent = intent_scores[0]
        # On a follow-up turn, keep prior_intent unless current message has strong (>=2) new-domain cues
        # or explicitly matches prior_intent
        if prior_intent and prior_intent in matched_intents:
            intent = prior_intent
            secondary_intents = [n for n in matched_intents if n != prior_intent]
        elif prior_intent and top_hits < 2 and len(history) >= 1:
            intent = prior_intent
            secondary_intents = [n for n in matched_intents if n != prior_intent]
        else:
            intent = top_intent
            secondary_intents = matched_intents[1:]
    elif prior_intent:
        # Follow-up persistence: e.g. "I tried that but it's still the same" keeps prior intent
        intent = prior_intent
        secondary_intents = []
    else:
        intent = "General inquiry"
        secondary_intents = []

    rationale_parts = [f"Detected {emotion.lower()} tone ({frustration}% frustration)"]
    if matched_intents:
        rationale_parts.append(f"with direct {intent.lower()} cues")
    elif prior_intent and intent == prior_intent:
        rationale_parts.append(f"continuing prior {intent.lower()} thread")
    rationale = " ".join(rationale_parts) + "."

    return {
        "intent": intent,
        "secondary_intents": secondary_intents,
        "sentiment": sentiment,
        "emotion": emotion,
        "frustration_score": frustration,
        "satisfaction_trend": trend,
        "rationale": rationale,
        "used_llm": False,
        "model": "heuristic",
    }


class IntentSentimentAgent:
    """Intent & Sentiment Analysis Agent (LLM-powered with validated heuristic fallback)."""

    AGENT_TYPE = "intent-sentiment-agent"

    def analyze(
        self,
        *,
        message: str,
        history: list[dict[str, Any]] | None = None,
        product: str | None = None,
        cfg: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Analyze customer message with full conversation context."""
        clean_msg = (message or "").strip()
        hist = history or []
        prior_intent, prior_frustration = _extract_prior_intent_and_frustration(hist, cfg, current_message=clean_msg)

        if not clean_msg:
            return {
                "intent": prior_intent or "General inquiry",
                "secondary_intents": [],
                "sentiment": "Neutral",
                "emotion": "Neutral",
                "frustration_score": 0,
                "satisfaction_trend": "Stable",
                "rationale": "Empty customer message.",
                "used_llm": False,
                "model": "heuristic",
                "fallback_reason": None,
            }

        history_lines = []
        for item in hist[-8:]:
            role = (item.get("role") or item.get("speaker") or "customer").lower() if isinstance(item, dict) else "customer"
            text = (item.get("text") or item.get("content") or "").strip() if isinstance(item, dict) else ""
            if text:
                history_lines.append(f"{'Customer' if role in ('customer', 'user') else 'Agent'}: {text}")

        history_block = "\n".join(history_lines) if history_lines else "(First message in conversation)"

        system_instruction = (
            "You are an expert customer support conversation analyst. "
            "Analyze the latest customer message in the context of the full dialogue history. "
            "CRITICAL RULES:\n"
            "1. Intent persistence: If the customer sends a follow-up (e.g. 'I tried that but it is still the same', 'here is #4821', 'how long will that take?'), preserve the active domain intent from the conversation (e.g. 'Refund / billing'), NEVER revert to 'General inquiry'.\n"
            "2. Consistency: sentiment, emotion, frustration_score (0-100), and satisfaction_trend MUST strictly agree. If frustration_score >= 45, sentiment must be 'Negative' and emotion must be 'Frustrated' or 'Angry' (never plain 'Neutral').\n"
            "3. Primary intent should prefer one of: 'Refund / billing', 'Cancellation', 'Technical issue', 'Delivery / order', 'Account access', 'General inquiry'."
        )

        prompt = f"""
Product: {product or 'Customer Support'}
Prior Detected Intent: {prior_intent or 'None'}
Prior Frustration Score: {prior_frustration if prior_frustration is not None else 'None'}

Conversation History:
{history_block}

Latest Customer Message:
{clean_msg}

Return JSON with:
- intent (string)
- secondary_intents (list of strings)
- sentiment ('Positive' | 'Neutral' | 'Negative')
- emotion ('Calm' | 'Confused' | 'Neutral' | 'Frustrated' | 'Angry' | 'Satisfied')
- frustration_score (integer 0-100)
- satisfaction_trend ('Improving' | 'Stable' | 'Declining')
- rationale (one concise sentence)
"""

        llm_res = llm_client.generate_structured(
            prompt=prompt,
            schema=IntentSentimentLLMOutput,
            system_instruction=system_instruction,
            temperature=0.1,
        )

        if llm_res.used_llm and llm_res.data:
            data = llm_res.data
            intent = data.intent.strip() or prior_intent or "General inquiry"
            # Extra context-persistence guard if LLM returned General inquiry on a clear follow-up
            if intent == "General inquiry" and prior_intent and len(hist) >= 1:
                # Keep prior intent unless customer explicitly changed to a brand new unrelated question
                if not any(w in clean_msg.lower() for w in ("different question", "unrelated", "another topic", "by the way")):
                    intent = prior_intent

            sent, emo, score, trend = validate_and_align_consistency(
                sentiment=data.sentiment,
                emotion=data.emotion,
                frustration_score=data.frustration_score,
                satisfaction_trend=data.satisfaction_trend,
                previous_frustration=prior_frustration,
            )

            return {
                "intent": intent,
                "secondary_intents": data.secondary_intents,
                "sentiment": sent,
                "emotion": emo,
                "frustration_score": score,
                "satisfaction_trend": trend,
                "rationale": data.rationale.strip(),
                "used_llm": True,
                "model": llm_res.model,
                "fallback_reason": None,
            }

        fallback = _heuristic_analyze(clean_msg, hist, cfg)
        fallback["fallback_reason"] = llm_res.error
        return fallback
