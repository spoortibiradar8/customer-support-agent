"""Customer Simulator Agent (LLM-powered with safe reactive heuristic fallback).

Generates realistic, first-person customer turns that:
- Never paste the raw scenario description verbatim
- Directly react to the agent's most recent reply
- Keep scenario facts (product, order IDs, amounts) consistent
- Modulate mood/emotional progression based on agent reply quality
- Stay short (1-3 sentences) and persona-authentic
"""

from __future__ import annotations

import logging
import re
from typing import Any

from pydantic import BaseModel, Field

from backend.services import llm_client

logger = logging.getLogger(__name__)


class SimulatorTurnOutput(BaseModel):
    """Structured JSON output from the Customer Simulator LLM."""

    message: str = Field(..., min_length=3, description="Single first-person customer message (1-3 sentences).")
    mood_state: str = Field(default="Neutral", description="Customer's current emotional state.")
    resolved: bool = Field(default=False, description="Whether the customer feels the issue is resolved.")


def _extract_facts(scenario: str) -> dict[str, str]:
    """Extract order numbers, monetary amounts, and timeframes from scenario text."""
    text = scenario or ""
    order_match = re.search(r"(#\d+|[A-Za-z]{2,}-\d+|\border\s+\d{3,}\b)", text, re.IGNORECASE)
    amount_match = re.search(r"(\$\d+(?:\.\d{2})?)", text)
    days_match = re.search(r"(\b\d+\s+(?:business\s+)?days?\b)", text, re.IGNORECASE)
    return {
        "order_id": order_match.group(1) if order_match else "",
        "amount": amount_match.group(1) if amount_match else "",
        "timeframe": days_match.group(1) if days_match else "",
    }


def _contains_verbatim_scenario(message: str, scenario: str) -> bool:
    """Detect if the generated message leaks the raw scenario text verbatim."""
    msg_norm = " ".join((message or "").lower().split())
    scen_norm = " ".join((scenario or "").lower().split())
    if not scen_norm or len(scen_norm) < 18:
        return False
    if scen_norm in msg_norm:
        return True
    # Also check long 30-char contiguous slice of scenario
    if len(scen_norm) >= 32:
        snippet = scen_norm[:32]
        if snippet in msg_norm:
            return True
    return False


def _scenario_to_first_person(scenario: str, product: str, persona: str) -> str:
    """Convert a third-person scenario description into natural first-person customer dialogue."""
    raw = " ".join((scenario or "").split()).strip()
    lower = raw.lower()
    facts = _extract_facts(raw)
    prod = (product or "my order").strip()

    # Check common scenario archetypes to avoid literal third-person phrasing
    if "charged twice" in lower or "double charge" in lower or "duplicate" in lower:
        oid = f" for order {facts['order_id']}" if facts["order_id"] else ""
        amt = f" ({facts['amount']})" if facts["amount"] else ""
        if persona in ("Angry", "Impatient"):
            return f"Hey, I just checked my bank statement and I was charged twice{oid}{amt} on {prod}! I need that extra charge refunded right away."
        if persona == "Confused":
            return f"Hi, I'm looking at my statement for {prod} and it looks like I got billed twice{oid}{amt}—could you help me check what happened?"
        return f"Hi there, I noticed a duplicate charge{oid}{amt} for my {prod} purchase and wanted to get the extra payment refunded."

    if "sign in" in lower or "locked" in lower or "password" in lower or "access" in lower:
        if persona in ("Angry", "Impatient"):
            return f"I'm locked out of my {prod} account after a couple of tries and I urgently need to get back in!"
        if persona == "Confused":
            return f"Hi, I keep trying to log into {prod} and it won't let me in—I'm not sure what I'm doing wrong, can you help?"
        return f"Hi, I'm having trouble signing into my {prod} account after a few failed login attempts. How can I regain access?"

    if "parcel" in lower or "arrived" in lower or "late" in lower or "delivery" in lower or "shipping" in lower:
        days = facts["timeframe"] or "several days"
        if persona in ("Angry", "Impatient"):
            return f"It's been {days} since my {prod} order shipped and it still hasn't shown up! Where is my package?"
        return f"Hi, my {prod} package still hasn't arrived even though it shipped {days} ago. Could you check where it is?"

    # Generic third-person -> first-person cleanup
    cleaned = re.sub(r"^(the\s+)?customer('s|s)?\s+", "my ", raw, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bthey\s+want\s+to\b", "I want to", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bthey\s+need\s+to\b", "I need to", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bthey\b", "I", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\btheir\b", "my", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bcannot\b", "can't", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bhas not\b", "hasn't", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bwas charged\b", "got charged", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.rstrip(".")

    # Ensure it doesn't match verbatim
    if cleaned.lower().startswith("my "):
        body = cleaned[0].lower() + cleaned[1:]
    else:
        body = cleaned[0].lower() + cleaned[1:] if cleaned else f"an issue with {prod}"

    if persona == "Angry":
        return f"This is really frustrating—{body} on {prod} and I need someone to sort this out now!"
    if persona == "Impatient":
        return f"Hi, I need quick help with {prod}: {body}. Can we fix this fast?"
    if persona == "Confused":
        return f"Hi, sorry to bother you, I'm a bit lost with {prod} because {body}. Could you walk me through what to do?"
    return f"Hi, I'm reaching out about {prod}—{body}. Could you help me with this?"


def _classify_last_agent_reply(last_agent: str) -> dict[str, bool]:
    """Inspect the last agent message to drive reactive heuristic responses."""
    t = (last_agent or "").lower().strip()
    rude_phrases = (
        "stupid", "idiot", "dumb", "shut up", "useless", "your fault",
        "not my problem", "don't care", "dont care", "whatever", "go away",
    )
    is_rude = any(p in t for p in rude_phrases)
    has_empathy = (not is_rude) and any(w in t for w in ("sorry", "apologize", "understand", "frustrat", "glad to help"))
    gave_resolution = (not is_rude) and any(w in t for w in ("refund", "processed", "initiated", "unlocked", "replacement", "credited", "reship", "escalat"))
    asked_details = (not is_rude) and any(w in t for w in ("order", "email", "account", "tracking", "confirm", "share", "provide", "step"))
    gave_timeline = bool(re.search(r"\b\d+\s*(?:to\s*\d+\s*)?(?:business\s*)?(?:days?|hours?|minutes?)\b", t))
    is_vague = (
        is_rude
        or len(t.split()) < 6
        or any(p in t for p in ("not our fault", "wait", "cannot help", "policy says no", "no what will"))
    )
    return {
        "is_rude": is_rude,
        "has_empathy": has_empathy,
        "asked_details": asked_details,
        "gave_resolution": gave_resolution,
        "gave_timeline": gave_timeline,
        "is_defensive_or_vague": is_vague,
    }


def _heuristic_simulate_turn(
    *,
    product: str,
    scenario: str,
    persona: str,
    emotional_progression: str,
    turn: int,
    history: list[dict[str, Any]],
) -> str:
    """Reactive, non-repeating heuristic customer simulator (fallback when LLM is unavailable)."""
    facts = _extract_facts(scenario)
    prod = (product or "your product").strip()
    past_customer_msgs = {
        " ".join(str(m.get("text") or m.get("content") or "").lower().split())
        for m in history
        if (m.get("role") or m.get("speaker") or "").lower() in ("customer", "user")
    }

    last_agent = ""
    for m in reversed(history):
        if (m.get("role") or m.get("speaker") or "").lower() in ("agent", "assistant", "representative"):
            last_agent = str(m.get("text") or m.get("content") or "").strip()
            break

    # Turn 0 or no prior customer message: natural opening in first person
    if turn == 0 or not past_customer_msgs:
        opening = _scenario_to_first_person(scenario, prod, persona)
        if _contains_verbatim_scenario(opening, scenario):
            oid = f" for {facts['order_id']}" if facts["order_id"] else ""
            opening = f"Hi, I'm contacting support regarding an issue I'm having with {prod}{oid}. Could you please help me fix it?"
        return opening

    # Compute reactive target tone based on progression & agent quality
    agent_signals = _classify_last_agent_reply(last_agent)
    prog = (emotional_progression or "stays_calm").lower()

    is_rude = agent_signals.get("is_rude", False)
    is_escalating = is_rude or (prog == "gets_angrier" and not agent_signals["gave_resolution"]) or agent_signals["is_defensive_or_vague"]
    is_calming = (not is_rude) and (not agent_signals["is_defensive_or_vague"]) and (
        prog == "calms_down" or agent_signals["gave_resolution"] or (agent_signals["has_empathy"] and agent_signals["gave_timeline"])
    )

    oid_str = facts["order_id"] or ""
    oid_phrase = f" ({oid_str})" if oid_str else ""
    amt_str = facts["amount"] or "the extra amount"

    candidates: list[str] = []

    if is_rude:
        candidates.extend([
            f"Excuse me? That is completely unprofessional and unacceptable. I'm just trying to get help with {prod}—please connect me with a supervisor right now!",
            f"Are you seriously talking to a customer like that? My {prod} issue still isn't resolved and I want a manager immediately!",
            f"That's outrageous. I won't tolerate being spoken to that way—escalate my {prod} case to a team lead now.",
        ])
    elif agent_signals["gave_resolution"] and agent_signals["gave_timeline"]:
        candidates.extend([
            f"Okay, thank you for actually taking care of my {prod} issue{oid_phrase}. Will I get a confirmation email once that goes through?",
            f"That's a relief, thanks for handling that on {prod}. Is there anything else I need to do on my side?",
            "Got it, appreciate the clear timeline and help. Thanks!",
        ])
    elif agent_signals["gave_resolution"]:
        candidates.extend([
            f"Thanks for getting that started for {prod}{oid_phrase}. How long will it take before it's fully resolved?",
            f"Okay, good to hear you're processing that for my {prod} issue. When should I expect an update?",
            "Appreciate you actioning that! Could you confirm the exact timeline so I know when to check back?",
        ])
    elif is_escalating:
        candidates.extend([
            f"That didn't answer my question at all—my {prod} issue{oid_phrase} still isn't fixed. What are you actually going to do to resolve it?",
            f"I feel like we're going in circles here. Can you give me a real, concrete step to fix my {prod} problem instead of brushing it off?",
            f"This is getting frustrating. If you can't help me with {prod}{oid_phrase} right now, please transfer me to a supervisor.",
        ])
    elif agent_signals["asked_details"]:
        if facts["order_id"]:
            candidates.append(
                f"Sure, the order number is {facts['order_id']} and the product is {prod}. Can you look into it now?"
            )
        candidates.extend([
            f"I'm using the email on my {prod} account, and the issue is still happening right now. What's the next step?",
            f"Here are my details—it's for {prod}{oid_phrase} and it's still unresolved. How fast can we get this sorted?",
            "Okay I double-checked that on my end and it's still showing the same problem. What else do you need from me?",
        ])
    elif persona in ("Angry", "Impatient"):
        candidates.extend([
            f"This is taking too long for a straightforward {prod} problem. Can you give me a concrete step and timeline?",
            f"I really need this {prod} issue resolved today—what's the exact status right now?",
        ])
    elif is_calming:
        candidates.extend([
            f"Thanks for explaining that calmly. Let me check on my {prod} account and follow up if anything looks off.",
            "Okay, that makes sense. I'll try that step now—thank you for walking me through it.",
            "Alright, I appreciate the clear explanation. Thanks for your help today!",
        ])
    else:
        candidates.extend([
            f"Okay, I tried checking my {prod} details just now and it still looks the same. Could you walk me through what to do next?",
            f"I see, thanks. For {prod}{oid_phrase}, how long does this usually take to resolve?",
            "Got it—could you let me know what the specific next step is so we can wrap this up?",
        ])

    for cand in candidates:
        cand_norm = " ".join(cand.lower().split())
        if cand_norm not in past_customer_msgs and not _contains_verbatim_scenario(cand, scenario):
            return cand

    return f"Just following up on my {prod} request (turn {turn + 1})—could you confirm what happens next?"


class CustomerSimulatorAgent:
    """LLM-driven Customer Simulator Agent with reactive heuristic fallback."""

    AGENT_TYPE = "customer-simulator-agent"

    def generate_turn(
        self,
        *,
        product: str,
        scenario: str,
        persona: str = "Calm",
        emotional_progression: str = "stays_calm",
        turn: int = 0,
        max_turns: int = 5,
        history: list[dict[str, Any]] | None = None,
        kb_context: list[dict[str, Any]] | str | None = None,
    ) -> dict[str, Any]:
        """Generate one realistic first-person customer message."""
        hist = history or []
        prod = (product or "Acme Online Store").strip()
        scen = (scenario or "").strip()
        pers = (persona or "Calm").strip()
        prog = (emotional_progression or "stays_calm").strip()

        # Format KB summary cleanly (without dumping unrelated stuff)
        kb_summary = ""
        if isinstance(kb_context, str):
            kb_summary = kb_context.strip()[:600]
        elif isinstance(kb_context, list) and kb_context:
            snippets = [str(c.get("text") or "")[:200] for c in kb_context[:2] if isinstance(c, dict)]
            kb_summary = " | ".join(s for s in snippets if s)

        history_lines = []
        past_customer_msgs = []
        last_agent_reply = ""
        for item in hist:
            role = (item.get("role") or item.get("speaker") or "customer").lower()
            text = (item.get("text") or item.get("content") or "").strip()
            if not text:
                continue
            label = "Customer" if role in ("customer", "user") else "Agent"
            history_lines.append(f"{label}: {text}")
            if label == "Customer":
                past_customer_msgs.append(" ".join(text.lower().split()))
            else:
                last_agent_reply = text

        history_block = "\n".join(history_lines) if history_lines else "(No prior messages yet — this is your opening message.)"

        system_instruction = (
            "You are a realistic human customer contacting customer support. "
            "Stay 100% in character as the customer. NEVER act like an AI or support agent. "
            "Write ONLY 1-3 short, natural first-person sentences. "
            "CRITICAL RULE: NEVER copy or paste the scenario description verbatim. Rephrase the problem naturally in your own voice. "
            "React directly to the agent's latest message if one exists, keep all facts (order IDs, product, amounts) consistent, and NEVER repeat an earlier message."
        )

        prompt = f"""
### Simulation Context
- Product / Service: {prod}
- Background Scenario (for your knowledge ONLY — do NOT copy verbatim): {scen}
- Customer Persona / Starting Mood: {pers}
- Emotional Progression Target (soft target, adjust based on how helpful the agent is): {prog}
- Current Customer Turn: {turn + 1} of {max_turns}
{f'- Relevant Policy Context (do not quote policy wording as a customer, just reflect realistic expectations): {kb_summary}' if kb_summary else ''}

### Conversation History So Far
{history_block}

### Latest Agent Reply to React To
{last_agent_reply or "(None yet — write your opening message explaining your issue naturally in first person.)"}

### Instructions
1. Output valid JSON with fields: "message" (string, 1-3 sentences), "mood_state" (string), "resolved" (boolean).
2. If this is Turn 1, introduce your problem naturally in your own words (never start with "Customer was..." or paste the scenario sentence verbatim).
3. If the agent replied, directly address what they said: answer their question, push back if they were vague/unhelpful or ignored facts, get calmer if they were empathetic and gave a concrete step, or escalate if they failed to help.
4. Match persona style ({pers}): casual, possibly minor natural phrasing/typos if Impatient/Angry/Confused; polite if Calm.
"""

        llm_res = llm_client.generate_structured(
            prompt=prompt,
            schema=SimulatorTurnOutput,
            system_instruction=system_instruction,
            temperature=0.65,
        )

        if llm_res.used_llm and llm_res.data:
            candidate = llm_res.data.message.strip()
            cand_norm = " ".join(candidate.lower().split())
            if (
                candidate
                and not _contains_verbatim_scenario(candidate, scen)
                and cand_norm not in past_customer_msgs
            ):
                return {
                    "message": candidate,
                    "mood_state": llm_res.data.mood_state,
                    "resolved": llm_res.data.resolved,
                    "used_llm": True,
                    "model": llm_res.model,
                    "fallback_reason": None,
                }
            logger.warning("LLM simulator output violated verbatim/repeat guard; using heuristic fallback.")

        fallback_msg = _heuristic_simulate_turn(
            product=prod,
            scenario=scen,
            persona=pers,
            emotional_progression=prog,
            turn=turn,
            history=hist,
        )
        return {
            "message": fallback_msg,
            "mood_state": pers,
            "resolved": False,
            "used_llm": False,
            "model": "heuristic",
            "fallback_reason": llm_res.error,
        }
