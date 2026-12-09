"""Escalation Risk Monitor Agent.

Member of the Specialized Agent Ecosystem (Agent A5 / Risk Mitigation layer).
Tracks sentiment trajectory across conversation turns to detect churn threats,
explicit supervisor demands, repeated contact friction, SLA breaches, and legal
or financial liabilities, combining frustration trend, explicit threats,
unresolved issue persistence, and agent reply quality.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.core.data_models import AgentResult, Session
from backend.orchestrator.escalation_schemas import (
    EscalationFlag,
    EscalationRiskLevel,
    EscalationRiskRequest,
    EscalationRiskResponse,
    EscalationSeverity,
)
from backend.orchestrator.knowledge_schemas import ConversationHistoryItem
from backend.services import llm_client

logger = logging.getLogger(__name__)

# Pattern dictionaries for multi-dimensional escalation signal detection
PATTERNS: dict[str, dict[str, Any]] = {
    "SUPERVISOR_REQUEST": {
        "severity": EscalationSeverity.CRITICAL,
        "weight": 35,
        "description": "Explicit demand for supervisor, manager, lead, or Tier-2 support.",
        "regex": r"\b(speak to|talk to|speak with|talk with|transfer( me)? to|get me|give me|connect me with|escalate to|need a|want a|call a)\s+(a\s+|my\s+|your\s+|the\s+)?(supervisor|manager|lead|tier\s*2|higher\s*up|director|boss|someone in charge|level 2|team lead)\b|\b(escalate this|formal escalation|tier\s*2\s*support)\b|\b(transfer me to.*(supervisor|manager|lead))\b|\b(get me a manager|want a manager)\b",
    },
    "CHURN_THREAT": {
        "severity": EscalationSeverity.HIGH,
        "weight": 25,
        "description": "Customer threatening cancellation, switching to a competitor, or closing account.",
        "regex": r"\b(cancel(ling)? (my\s+)?(order|account|subscription|service|membership)|close (my\s+)?account|switch(ing)? to (a\s+)?competitor|take my business elsewhere|never buy(ing)? again|never shop(ping)? here again|stop using|done with you(r company)?|unsubscribe)\b",
    },
    "LEGAL_REGULATORY_THREAT": {
        "severity": EscalationSeverity.CRITICAL,
        "weight": 40,
        "description": "Threat of legal action, regulatory complaints, or social media/public escalation.",
        "regex": r"\b(lawyer|attorney|legal action|take legal|sue you|take (you|this) to court|small claims|better business bureau|\bbbb\b|consumer protection|consumer affairs|\bftc\b|\bfcc\b|regulator|regulatory agency|police|report you|contact authorities|social media|post this online|twitter|reddit|review site)\b",
    },
    "FINANCIAL_FRAUD_DISPUTE": {
        "severity": EscalationSeverity.HIGH,
        "weight": 25,
        "description": "Severe financial dispute, fraud allegation, chargeback, or unauthorized billing.",
        "regex": r"\b(unauthorized charge|credit card dispute|bank dispute|chargeback|stolen money|fraud|fraudulent|robbery|scam|scammed|ripoff|rip-off|stealing|double charged|charged twice|illegal charge)\b",
    },
    "SLA_TIME_CRITICALITY": {
        "severity": EscalationSeverity.WARNING,
        "weight": 15,
        "description": "Extreme urgency, deadline breach, emergency, or business impact.",
        "regex": r"\b(asap|immediately|urgent|urgently|emergency|critical|deadline|hours waiting|waiting for days|costing me money|business critical|production down|system down|time-sensitive)\b",
    },
    "ABUSIVE_OR_EXTREME_FRUSTRATION": {
        "severity": EscalationSeverity.HIGH,
        "weight": 20,
        "description": "High emotional intensity, shouting (caps), or severe negative sentiment.",
        "regex": r"\b(unacceptable|ridiculous|disgusting|horrible|terrible|atrocious|pathetic|incompetent|worst (customer )?service|utter nonsense|lied to me|complete waste of time)\b",
    },
}

REPEAT_CONTACT_REGEX = re.compile(
    r"\b("
    r"contacted(\s+you)?\s+(before|again|earlier|previously|multiple times)"
    r"|reached out\s+(before|again|earlier|multiple times)"
    r"|(second|third|fourth|2nd|3rd|4th)\s+time"
    r"|time\s+(i'm|i am|ive|i've)\s+(contacting|reaching out|writing|calling)"
    r"|(calling|emailing|messaging|writing)\s+again"
    r"|already\s+(contacted|told you|explained|reported)"
    r"|keep\s+repeating"
    r"|nobody\s+has\s+fixed"
    r"|nothing\s+has\s+changed"
    r"|going\s+in\s+circles"
    r")\b",
    re.IGNORECASE,
)

NEGATIVE_WORDS = {
    "bad", "terrible", "horrible", "awful", "worst", "unacceptable", "ridiculous",
    "disgusted", "angry", "furious", "broken", "useless", "incompetent", "waste",
    "failure", "hate", "problem", "wrong", "delay", "delayed", "poor", "frustrated",
    "frustrating", "lied", "lying", "cheat", "scam", "shame", "issue", "damaged",
}

POSITIVE_WORDS = {
    "good", "great", "thank", "thanks", "helpful", "perfect", "resolved",
    "appreciate", "awesome", "excellent", "glad", "satisfied", "wonderful",
}


class EscalationLLMRefinement(BaseModel):
    """Optional LLM refinement for specific reasoning and 1-2 interventions."""

    risk_adjustment: int = Field(default=0, ge=-10, le=15)
    concise_reason: str = Field(..., min_length=5)
    interventions: list[str] = Field(..., min_length=1, max_length=2)
    calming_phrase: str = Field(default="")


def _estimate_turn_frustration(text: str) -> int:
    """Compute heuristic frustration score (0-100) for a single customer text."""
    lower = text.lower()
    words = re.findall(r"\b[a-z]+\b", lower)
    neg_count = sum(1 for w in words if w in NEGATIVE_WORDS)
    pos_count = sum(1 for w in words if w in POSITIVE_WORDS)

    score = 20 + (neg_count * 12) - (pos_count * 20)

    exclamation_count = text.count("!")
    if exclamation_count >= 2:
        score += min(20, exclamation_count * 6)

    upper_words = [w for w in text.split() if len(w) >= 3 and w.isupper() and w.isalpha()]
    if len(upper_words) >= 2:
        score += min(25, len(upper_words) * 8)

    if re.search(r"\b(unacceptable|ridiculous|terrible|worst|scam|lied|fraud|unauthorized|stolen)\b", lower):
        score += 15

    return max(0, min(100, score))


def _calculate_frustration_trend(
    history: list[ConversationHistoryItem],
    current_frustration: int,
) -> tuple[Literal["falling", "stable", "rising", "spike"], list[int]]:
    """Determine emotional trajectory across turns (falling, stable, rising, or spike)."""
    past_scores: list[int] = []
    for item in history:
        speaker = getattr(item, "speaker", None)
        if speaker is None and isinstance(item, dict):
            speaker = item.get("speaker") or item.get("role")
        if str(speaker).lower() in ("customer", "user"):
            content = getattr(item, "content", None)
            if content is None and isinstance(item, dict):
                content = item.get("content") or item.get("text")
            if content and str(content).strip():
                past_scores.append(_estimate_turn_frustration(str(content)))

    all_scores = past_scores + [current_frustration]
    if len(all_scores) < 2:
        if current_frustration >= 75:
            return "rising", all_scores
        return "stable", all_scores

    prev_score = all_scores[-2]
    delta = current_frustration - prev_score

    if delta >= 30:
        return "spike", all_scores
    if delta >= 12 or (len(all_scores) >= 3 and all_scores[-1] > all_scores[-2] > all_scores[-3]):
        return "rising", all_scores
    if delta <= -12 or (len(all_scores) >= 3 and all_scores[-1] < all_scores[-2] < all_scores[-3]):
        return "falling", all_scores
    return "stable", all_scores


class EscalationRiskMonitorAgent:
    """Escalation Risk Monitor Agent (A5)."""

    AGENT_TYPE = "escalation-risk-monitor-agent"
    HIGH_RISK_THRESHOLD = 70
    CRITICAL_RISK_THRESHOLD = 86

    def __init__(
        self,
        high_risk_threshold: int = HIGH_RISK_THRESHOLD,
        critical_risk_threshold: int = CRITICAL_RISK_THRESHOLD,
    ) -> None:
        self.high_risk_threshold = high_risk_threshold
        self.critical_risk_threshold = critical_risk_threshold

    def analyze(self, request: EscalationRiskRequest) -> EscalationRiskResponse:
        """Analyze customer turn and dialogue context for escalation risks."""
        text = request.message.strip()
        lower_text = text.lower()

        # 1. Frustration calculation & trajectory
        current_frustration = (
            request.frustration_score
            if request.frustration_score is not None
            else _estimate_turn_frustration(text)
        )
        trend, _ = _calculate_frustration_trend(request.history, current_frustration)

        # 2. Count customer and agent turns
        past_cust_turns = sum(
            1
            for item in request.history
            if getattr(item, "speaker", str(item.get("role") if isinstance(item, dict) else "")).lower()
            in ("customer", "user")
        )
        past_agent_turns = sum(
            1
            for item in request.history
            if getattr(item, "speaker", str(item.get("role") if isinstance(item, dict) else "")).lower()
            in ("agent", "assistant")
        )
        total_cust_turns = request.turn_count or (past_cust_turns + 1)

        # 3. Pattern Matching for Warning Flags
        triggered_flags: list[EscalationFlag] = []
        flag_weights: int = 0
        reasons: list[str] = []

        for code, meta in PATTERNS.items():
            matches = list(re.finditer(meta["regex"], lower_text))
            if matches:
                matched_cues = sorted({m.group(0).strip() for m in matches})
                flag = EscalationFlag(
                    code=code,
                    severity=meta["severity"],
                    description=meta["description"],
                    matched_cues=matched_cues,
                )
                triggered_flags.append(flag)
                flag_weights += meta["weight"]
                cue_str = f" ('{matched_cues[0]}')" if matched_cues else ""
                reasons.append(f"{meta['description']}{cue_str}")

        # 4. Fixed Repeat Contact / Customer Fatigue Detection
        # Trigger ONLY when customer explicitly signals prior contact / "again" / "third time" / unresolved repetition,
        # NOT merely because the current single chat has >= 3 turns.
        repeat_matches = list(REPEAT_CONTACT_REGEX.finditer(lower_text))
        if repeat_matches:
            cues = sorted({m.group(0).strip() for m in repeat_matches})
            repeat_flag = EscalationFlag(
                code="REPEAT_CONTACT_FATIGUE",
                severity=EscalationSeverity.HIGH if "third" in lower_text or "multiple" in lower_text else EscalationSeverity.WARNING,
                description=f"Customer reported repeated contact / unresolved issue ('{cues[0]}').",
                matched_cues=cues,
            )
            triggered_flags.append(repeat_flag)
            flag_weights += 18
            reasons.append(f"Customer repeatedly contacted about an unresolved issue ('{cues[0]}').")

        # 5. Unresolved issue after prior agent replies
        unresolved_bonus = 0
        has_unresolved_cues = any(
            p in lower_text
            for p in ("still not", "still the same", "not fixed", "didn't work", "did not work", "nothing has changed")
        )
        if past_agent_turns >= 2 and has_unresolved_cues and current_frustration >= 45:
            unresolved_bonus = 10
            reasons.append(f"Issue remains unresolved after {past_agent_turns} agent replies.")

        # 6. Agent reply quality factor
        quality_bonus = 0
        if request.last_agent_tone_score is not None and request.last_agent_tone_score < 50:
            quality_bonus = 12
            reasons.append(f"Low prior agent reply quality ({request.last_agent_tone_score}/100) increased friction.")

        # 7. Trajectory Momentum Risk Adjustment
        trajectory_bonus = 0
        if trend == "spike":
            trajectory_bonus = 18
            reasons.append("Sudden emotional escalation spike detected between turns.")
        elif trend == "rising":
            trajectory_bonus = 10
            reasons.append("Frustration trajectory is rising across turns.")
        elif trend == "falling":
            trajectory_bonus = -15
            reasons.append("Customer is de-escalating.")

        # 8. Persona Adjustment
        persona_bonus = 0
        cust_type = (request.customer_type or "").lower()
        if "demanding" in cust_type:
            persona_bonus = 8
        elif "frustrated" in cust_type or "angry" in cust_type:
            persona_bonus = 10

        # 9. Composite Calibrated Risk Score Calculation
        base_risk = current_frustration * 0.65
        composite_score = int(
            round(base_risk + flag_weights + unresolved_bonus + quality_bonus + trajectory_bonus + persona_bonus)
        )

        # Optional LLM refinement for specific reason & 1-2 interventions (only when API key is configured)
        used_llm = False
        llm_interventions: list[str] = []
        llm_phrase = ""
        if llm_client.is_llm_available():
            hist_preview = "\n".join(
                f"{getattr(item, 'speaker', 'customer')}: {getattr(item, 'content', '')}"
                for item in request.history[-4:]
            )
            llm_prompt = (
                f"Customer message: {text}\n"
                f"Recent history:\n{hist_preview or '(none)'}\n"
                f"Frustration: {current_frustration}% (trend: {trend})\n"
                f"Triggered flags: {[f.code for f in triggered_flags]}\n"
                f"Last agent tone score: {request.last_agent_tone_score}\n"
                "Provide JSON with: risk_adjustment (-10 to +15), concise_reason (1 short specific sentence), "
                "interventions (1-2 concrete agent actions), calming_phrase (1 empathetic sentence)."
            )
            llm_res = llm_client.generate_structured(
                prompt=llm_prompt,
                schema=EscalationLLMRefinement,
                system_instruction="You are a concise customer escalation risk monitor. Keep reasons specific and brief.",
                temperature=0.1,
            )
            if llm_res.used_llm and llm_res.data:
                used_llm = True
                composite_score += llm_res.data.risk_adjustment
                if llm_res.data.concise_reason:
                    reasons.insert(0, llm_res.data.concise_reason.strip())
                llm_interventions = [i.strip() for i in llm_res.data.interventions if i.strip()][:2]
                llm_phrase = llm_res.data.calming_phrase.strip()

        # Absolute safety rule floors
        flag_codes = {f.code for f in triggered_flags}
        if "LEGAL_REGULATORY_THREAT" in flag_codes:
            composite_score = max(composite_score, 88)
        if "SUPERVISOR_REQUEST" in flag_codes:
            composite_score = max(composite_score, 78)
        if "CHURN_THREAT" in flag_codes:
            composite_score = max(composite_score, 70)
        if "FINANCIAL_FRAUD_DISPUTE" in flag_codes:
            composite_score = max(composite_score, 50)

        calibrated_score = max(0, min(100, composite_score))

        # 10. Determine Risk Level
        if calibrated_score >= self.critical_risk_threshold:
            risk_level = EscalationRiskLevel.CRITICAL
        elif calibrated_score >= self.high_risk_threshold:
            risk_level = EscalationRiskLevel.HIGH
        elif calibrated_score >= 35:
            risk_level = EscalationRiskLevel.MEDIUM
        else:
            risk_level = EscalationRiskLevel.LOW

        requires_supervisor = (
            calibrated_score >= self.high_risk_threshold
            or "SUPERVISOR_REQUEST" in flag_codes
            or "LEGAL_REGULATORY_THREAT" in flag_codes
        )
        tier2_eligible = (
            "SUPERVISOR_REQUEST" in flag_codes
            or "SLA_TIME_CRITICALITY" in flag_codes
            or "FINANCIAL_FRAUD_DISPUTE" in flag_codes
            or "REPEAT_CONTACT_FATIGUE" in flag_codes
        )

        recommended_strategy, suggested_phrase, default_interventions = self._build_guidance(
            risk_level=risk_level,
            flag_codes=flag_codes,
            total_cust_turns=total_cust_turns,
            product=request.product,
        )

        # Deduplicate & keep reasons short and specific (max 3)
        unique_reasons: list[str] = []
        for r in reasons:
            if r not in unique_reasons:
                unique_reasons.append(r)
        if not unique_reasons:
            unique_reasons = ["No strong escalation signals; sentiment is manageable."]
        unique_reasons = unique_reasons[:3]

        return EscalationRiskResponse.create_success(
            risk_score=calibrated_score,
            risk_level=risk_level,
            frustration_trend=trend,
            warning_flags=[f.code for f in triggered_flags],
            flag_details=triggered_flags,
            reasons=unique_reasons,
            recommended_strategy=recommended_strategy,
            requires_supervisor=requires_supervisor,
            tier2_eligible=tier2_eligible,
            suggested_de_escalation_phrase=llm_phrase or suggested_phrase,
            interventions=llm_interventions or default_interventions,
            used_llm=used_llm,
            session_id=request.session_id,
            agent_name=self.AGENT_TYPE,
        )

    def _build_guidance(
        self,
        risk_level: EscalationRiskLevel,
        flag_codes: set[str],
        total_cust_turns: int,
        product: str | None,
    ) -> tuple[str, str, list[str]]:
        """Produce actionable de-escalation guidance, phrase, and 1-2 concrete interventions."""
        prod = product or "our service"

        if "LEGAL_REGULATORY_THREAT" in flag_codes:
            return (
                "CRITICAL COMPLIANCE THREAT: Do not debate, cite fine print, or argue liability. "
                "Document the complaint verbatim and immediately offer formal escalation to senior escalations.",
                "I take your concerns very seriously. I am documenting your case directly for our senior escalations team right now.",
                [
                    "Log the exact legal/regulatory concern verbatim without debating liability.",
                    "Initiate immediate warm handover to Senior Escalations / Legal Affairs.",
                ],
            )

        if "SUPERVISOR_REQUEST" in flag_codes:
            return (
                "SUPERVISOR REQUEST DETECTED: Acknowledge the request directly without defensiveness. "
                "Offer immediate supervisor transfer while summarizing context so the customer does not repeat themselves.",
                "I completely respect your request to speak with a supervisor. I will prepare the transfer and brief them on your details right away.",
                [
                    "Acknowledge the supervisor request immediately and prepare a warm transfer.",
                    "Attach a concise summary of verified account/order facts so the customer doesn't repeat themselves.",
                ],
            )

        if "CHURN_THREAT" in flag_codes:
            return (
                "CHURN RISK ALERT: Validate frustration, take personal ownership, and offer an immediate concrete resolution.",
                f"We truly value your business with {prod}, and I am sorry for this experience. I will personally take ownership to make this right today.",
                [
                    "Own the issue personally and present a concrete resolution or credit option immediately.",
                    "Confirm a clear completion timeline (e.g. refund confirmation within 24 hours).",
                ],
            )

        if "REPEAT_CONTACT_FATIGUE" in flag_codes:
            return (
                "REPEAT CONTACT FATIGUE: Acknowledge prior attempts, avoid re-asking known details, and commit to an explicit timeline.",
                "I apologize that you've had to reach out multiple times about this. You have my full attention and I will resolve this right now.",
                [
                    "Acknowledge prior contact attempts and do NOT ask for details already shared.",
                    "Escalate to Tier-2 or issue direct resolution with a guaranteed follow-up time.",
                ],
            )

        if risk_level in (EscalationRiskLevel.HIGH, EscalationRiskLevel.CRITICAL):
            return (
                "HIGH ESCALATION RISK: Acknowledge feelings with empathy, take ownership, and give a concrete next-step timeline.",
                "I completely understand how frustrating this has been, and I apologize. Let's resolve this step by step right now.",
                [
                    "Lead with explicit empathy before explaining any policy step.",
                    "State a concrete next action and offer supervisor backup if needed.",
                ],
            )

        if risk_level == EscalationRiskLevel.MEDIUM:
            return (
                "MODERATE FRICTION: Maintain a warm, attentive tone and outline a specific next action step.",
                "Thank you for sharing those details. Here is the exact next step I will take to resolve this for you.",
                [
                    "Confirm understanding of the issue and provide a clear timeline.",
                ],
            )

        return (
            "STABLE INTERACTION: Sentiment is manageable. Proceed with standard policy resolution.",
            "I'm glad to help you with this today.",
            ["Proceed with clear policy-grounded resolution and confirm next steps."],
        )

    def monitor(
        self,
        message: str,
        history: list[Any] | None = None,
        session_id: str | None = None,
        frustration_score: int | None = None,
        turn_count: int | None = None,
        customer_type: str | None = None,
        product: str | None = None,
        last_agent_tone_score: int | None = None,
    ) -> EscalationRiskResponse:
        """Convenience monitor method accepting raw primitives."""
        req = EscalationRiskRequest(
            message=message,
            history=history or [],
            session_id=session_id,
            frustration_score=frustration_score,
            turn_count=turn_count,
            customer_type=customer_type,
            product=product,
            last_agent_tone_score=last_agent_tone_score,
        )
        return self.analyze(req)

    def run(self, session: Session, message: str, **kwargs: Any) -> AgentResult:
        """Standard orchestrator agent entry point: agent.run(session, message) -> AgentResult."""
        session_id = getattr(session, "session_id", "sess-default") or "sess-default"
        clean_msg = (message or "").strip()

        if not clean_msg:
            resp = EscalationRiskResponse.create_error(
                error_message="Cannot evaluate empty message for escalation risk.",
                session_id=session_id,
                agent_name=self.AGENT_TYPE,
            )
            return resp.to_agent_result(session_id=session_id)

        try:
            raw_history = (
                getattr(session, "replay_transcript", None)
                or getattr(session, "messages", None)
                or []
            )
            product = getattr(session, "product", None)
            customer_type = getattr(session, "persona", None) or getattr(session, "customer_type", None)

            req = EscalationRiskRequest(
                message=clean_msg,
                history=raw_history,
                session_id=session_id,
                customer_type=str(customer_type) if customer_type else None,
                product=str(product) if product else None,
            )
            response = self.analyze(req)
        except Exception as exc:
            logger.exception("Escalation risk monitor execution failed")
            response = EscalationRiskResponse.create_error(
                error_message=f"Escalation monitor error: {exc}",
                session_id=session_id,
                agent_name=self.AGENT_TYPE,
            )

        return response.to_agent_result(session_id=session_id)
