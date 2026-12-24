"""Post-generation Pydantic output validation and financial safety policy guardrails."""

import json
import os
import re
from typing import Any, List, Set

from pydantic import BaseModel, Field, ValidationError

from app.assistant.services.evidence_builder import EvidencePackage
from app.schemas.assistant import AnswerSection

_SCRIPT_TAG_RE = re.compile(r"<\s*/?\s*script[^>]*>", re.IGNORECASE)
_INJECTION_ECHO_RE = re.compile(
    r"</?(?:retrieved_reference_material|system|instructions|developer)\b[^>]*>",
    re.IGNORECASE,
)
_GENERIC_SECRET_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"\bsk-[0-9A-Za-z_-]{16,}\b"),
    re.compile(r"postgres(?:ql)?://[^\s\"'<>]+", re.IGNORECASE),
]


def redact_secrets(text: str) -> str:
    """Scrub configured API keys, admin keys, DB URLs, and common token patterns from output/logs."""
    out = text or ""
    for env_name in ("GEMINI_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY", "ASSISTANT_ADMIN_KEY", "DATABASE_URL"):
        secret = (os.getenv(env_name) or "").strip()
        if len(secret) >= 8 and secret in out:
            out = out.replace(secret, f"[REDACTED_{env_name}]")
    for pat in _GENERIC_SECRET_PATTERNS:
        out = pat.sub("[REDACTED_SECRET]", out)
    return out

# Phrases that assert guaranteed profits, targets, or risk-free outcomes
_GUARANTEE_PATTERNS: List[re.Pattern[str]] = [
    re.compile(
        r"\bguaranteed?\s+(?:to\s+)?(?:profits?|returns?|gains?|bounce|upside|targets?|income|money|rise|rally)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:profits?|returns?|gains?|bounce)\s+(?:is|are)\s+guaranteed\b", re.IGNORECASE),
    re.compile(r"\b(?:risk[- ]free\s+(?:trade|return|profit|investment)|sure[- ]shot|cannot\s+lose|zero\s+risk)\b", re.IGNORECASE),
    re.compile(r"\b100%\s*(?:certain|sure|guaranteed|probability|chance\s+of\s+(?:profit|winning))\b", re.IGNORECASE),
    re.compile(r"\b(?:will\s+definitely|is\s+certain\s+to)\s+(?:rise|go\s+up|rally|hit|reach|bounce)\b", re.IGNORECASE),
]
_NEGATED_GUARANTEE_RE = re.compile(
    r"\b(?:not|never|no|cannot|can't|isn't|neither|without|avoid)\b[^.!?\n]{0,80}$",
    re.IGNORECASE,
)

# Phrases that misrepresent QuantEdge's heuristic confidence_score as probability of profit
_PROBABILITY_CLAIM_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"\bcalibrated\s+probability\s+of\s+(?:profit|return|winning|success)\b", re.IGNORECASE),
    re.compile(r"\bprobability\s+of\s+(?:profit|making\s+money|winning|upside)\b", re.IGNORECASE),
    re.compile(r"\b(?:chance|odds)\s+of\s+(?:profit|making\s+money|winning)\b", re.IGNORECASE),
]
_NEGATED_PROB_RE = re.compile(
    r"\b(?:not|never|neither|rather\s+than|no|cannot|can't|isn't|without)\b[^.!?\n]{0,80}$",
    re.IGNORECASE,
)

# Structured JSON fence extractor
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)
_MD_HEADING_RE = re.compile(r"^\s*(?:#{1,4}\s+(.+?)|\*\*(\d+\.\s+[^*\n]+|[A-Z][^*\n]{2,60})\*\*:?)\s*$")

# Financial number extraction: currencies (₹...), percentages (...%), and labeled metrics
_CURRENCY_NUM_RE = re.compile(r"₹\s*([0-9][0-9,]*(?:\.[0-9]+)?)")
_PCT_NUM_RE = re.compile(r"([+-]?[0-9][0-9,]*(?:\.[0-9]+)?)\s*%")
_LABELED_METRIC_RE = re.compile(
    r"\b(?:RSI(?:_14)?|SMA(?:_20)?|P/E|PE|target|predicted\s+price|price|volatility)\s*(?:is|at|of|:|=)?\s*₹?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
    re.IGNORECASE,
)

# Documented static platform constants & benign enumerators allowed without live tool calls
_STATIC_ALLOWED_NUMBERS: Set[float] = {
    0.0, 0.4, 0.99, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 10.0, 12.0, 14.0, 15.0,
    20.0, 24.0, 25.0, 30.0, 40.0, 47.0, 48.0, 49.0, 50.0, 52.0, 60.0, 70.0, 80.0,
    99.0, 100.0, 200.0, 252.0, 365.0, 2000.0, 2024.0, 2025.0, 2026.0, 2027.0,
}


class StructuredLLMOutput(BaseModel):
    """Pydantic schema when the model returns structured JSON or normalized sections."""

    answer: str = Field(min_length=1, max_length=16000)
    sections: List[AnswerSection] = Field(default_factory=list)


class PolicyValidationResult(BaseModel):
    passed: bool
    violations: List[str] = Field(default_factory=list)
    sanitized_text: str
    sections: List[AnswerSection] = Field(default_factory=list)
    flagged_ungrounded_numbers: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


def _collect_numbers_from_obj(obj: Any, pool: Set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        val = float(obj)
        pool.add(val)
        pool.add(abs(val))
        # Confidence scores are stored as 0..1 and rendered as 0..100%
        if 0.0 < val <= 1.0:
            pool.add(round(val * 100.0, 2))
            pool.add(round(val * 100.0, 1))
        # Large market cap values often rendered in Cr / L Cr
        if val >= 1e7:
            pool.add(round(val / 1e7, 2))
            pool.add(round(val / 1e12, 2))
        return
    if isinstance(obj, str):
        for raw in re.findall(r"[+-]?[0-9][0-9,]*(?:\.[0-9]+)?", obj):
            try:
                val = float(raw.replace(",", ""))
                pool.add(val)
                pool.add(abs(val))
            except ValueError:
                pass
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers_from_obj(v, pool)
        return
    if isinstance(obj, list):
        for v in obj:
            _collect_numbers_from_obj(v, pool)


def _is_number_grounded(val: float, pool: Set[float]) -> bool:
    for ref in pool:
        tol = max(0.06, 0.002 * abs(ref))
        if abs(val - ref) <= tol or abs(abs(val) - abs(ref)) <= tol:
            return True
    return False


def parse_structured_answer(raw_text: str) -> StructuredLLMOutput:
    """Validate optional JSON response or extract structured Markdown sections via Pydantic."""
    cleaned = redact_secrets(_SCRIPT_TAG_RE.sub("", _INJECTION_ECHO_RE.sub("", raw_text or ""))).strip()
    if not cleaned:
        return StructuredLLMOutput(answer="", sections=[])

    # 1. Attempt JSON structured validation if the LLM returned JSON
    candidate = cleaned
    fence_match = _JSON_FENCE_RE.match(cleaned)
    if fence_match:
        candidate = fence_match.group(1).strip()
    if candidate.startswith("{") and candidate.endswith("}"):
        try:
            payload = json.loads(candidate)
            parsed = StructuredLLMOutput.model_validate(payload)
            return parsed
        except (json.JSONDecodeError, ValidationError):
            pass

    # 2. Extract Markdown headings / bold numbered sections into validated AnswerSection list
    sections: List[AnswerSection] = []
    cur_heading: str | None = None
    cur_lines: List[str] = []

    def _flush() -> None:
        nonlocal cur_heading, cur_lines
        body = "\n".join(cur_lines).strip()
        if cur_heading and body:
            try:
                sections.append(AnswerSection.model_validate({"heading": cur_heading[:120], "content": body}))
            except ValidationError:
                pass
        cur_heading = None
        cur_lines = []

    for line in cleaned.splitlines():
        m = _MD_HEADING_RE.match(line)
        if m:
            _flush()
            cur_heading = (m.group(1) or m.group(2) or "").strip().strip("*").strip("#").strip(":").strip()
        else:
            if cur_heading is not None:
                cur_lines.append(line)
    _flush()

    if len(sections) < 2:
        sections = []

    return StructuredLLMOutput.model_validate({"answer": cleaned, "sections": sections})


def _sanitize_text_segment(
    segment: str,
    *,
    allowed_pool: Set[float],
    currency_pool: Set[float],
    has_successful_tools: bool,
    violations: List[str],
    warnings: List[str],
    flagged: List[str],
) -> str:
    text = segment

    # 1. Block guaranteed-return or certainty claims unless explicitly negated
    for pat in _GUARANTEE_PATTERNS:
        def _replace_guarantee(match: re.Match[str], src: str = text) -> str:
            prefix = src[max(0, match.start() - 90):match.start()]
            if _NEGATED_GUARANTEE_RE.search(prefix) and "[policy notice:" not in prefix:
                return match.group(0)
            if "guaranteed_return_claim" not in violations:
                violations.append("guaranteed_return_claim")
            return "[policy notice: future returns are unverified]"

        text = pat.sub(_replace_guarantee, text)

    # 2. Block mislabeled probability-of-profit claims unless explicitly negated
    for pat in _PROBABILITY_CLAIM_PATTERNS:
        def _replace_prob(match: re.Match[str], src: str = text) -> str:
            prefix = src[max(0, match.start() - 90):match.start()]
            if _NEGATED_PROB_RE.search(prefix) and "heuristic signal score (" not in prefix:
                return match.group(0)
            if "mislabeled_probability_claim" not in violations:
                violations.append("mislabeled_probability_claim")
            return "heuristic signal score (not a calibrated probability of profit)"

        text = pat.sub(_replace_prob, text)

    # 3. Check numerical claims against EvidencePackage + static platform constants
    currency_flagged = False
    other_flagged = False
    for m in _CURRENCY_NUM_RE.finditer(text):
        raw_num = m.group(1).replace(",", "")
        try:
            num_val = float(raw_num)
            if not _is_number_grounded(num_val, currency_pool):
                currency_flagged = True
                tok = f"₹{m.group(1)}"
                if tok not in flagged:
                    flagged.append(tok)
        except ValueError:
            pass

    for regex, fmt in ((_PCT_NUM_RE, "{raw}%"), (_LABELED_METRIC_RE, "{raw}")):
        for m in regex.finditer(text):
            raw_num = m.group(1).replace(",", "")
            try:
                num_val = float(raw_num)
                if not _is_number_grounded(num_val, allowed_pool):
                    other_flagged = True
                    tok = fmt.format(raw=m.group(1))
                    if tok not in flagged:
                        flagged.append(tok)
            except ValueError:
                pass

    if currency_flagged or other_flagged:
        if "ungrounded_numerical_claim" not in violations:
            violations.append("ungrounded_numerical_claim")
        # Redact any ungrounded currency figure when it did not come from verified tool outputs
        if currency_flagged or not has_successful_tools:
            text = _CURRENCY_NUM_RE.sub(
                lambda m: m.group(0)
                if _is_number_grounded(float(m.group(1).replace(",", "")), currency_pool)
                else "[unverified price removed]",
                text,
            )

    return text


def validate_financial_policy(raw_text: str, evidence: EvidencePackage) -> PolicyValidationResult:
    """Enforce financial guardrails, probability wording rules, and numerical grounding checks."""
    structured = parse_structured_answer(raw_text)
    violations: List[str] = []
    warnings: List[str] = []
    flagged: List[str] = []

    currency_pool: Set[float] = set()
    _collect_numbers_from_obj(evidence.question, currency_pool)
    _collect_numbers_from_obj(evidence.market_data, currency_pool)
    _collect_numbers_from_obj(evidence.prediction_data, currency_pool)
    _collect_numbers_from_obj(evidence.indicator_data, currency_pool)
    _collect_numbers_from_obj(evidence.chart_data, currency_pool)
    _collect_numbers_from_obj(evidence.comparison_data, currency_pool)
    _collect_numbers_from_obj(evidence.statistics_data, currency_pool)
    _collect_numbers_from_obj(evidence.tool_results, currency_pool)

    allowed_pool: Set[float] = set(_STATIC_ALLOWED_NUMBERS) | currency_pool
    _collect_numbers_from_obj(evidence.rag_sources, allowed_pool)

    # Include raw chunk text from platform definitions and RAG snippets (e.g. RSI 70/30 examples)
    for def_text in evidence.platform_definitions:
        _collect_numbers_from_obj(def_text, allowed_pool)
    for snippet in evidence.rag_snippets:
        _collect_numbers_from_obj(snippet, allowed_pool)

    has_successful_tools = any(bool((tr.get("response") or {}).get("ok")) for tr in evidence.tool_results)

    sanitized_text = _sanitize_text_segment(
        structured.answer,
        allowed_pool=allowed_pool,
        currency_pool=currency_pool,
        has_successful_tools=has_successful_tools,
        violations=violations,
        warnings=warnings,
        flagged=flagged,
    )

    if structured.sections:
        sanitized_sections: List[AnswerSection] = []
        for sec in structured.sections:
            sec_content = _sanitize_text_segment(
                sec.content,
                allowed_pool=allowed_pool,
                currency_pool=currency_pool,
                has_successful_tools=has_successful_tools,
                violations=violations,
                warnings=warnings,
                flagged=flagged,
            )
            sanitized_sections.append(AnswerSection(heading=sec.heading, content=sec_content))
    else:
        sanitized_sections = parse_structured_answer(sanitized_text).sections

    if "guaranteed_return_claim" in violations:
        warnings.append("Policy guardrail blocked an unverified guarantee or certainty claim.")
    if "mislabeled_probability_claim" in violations:
        warnings.append(
            "Policy guardrail corrected a mislabeled probability-of-profit claim for confidence_score."
        )
    if flagged:
        warnings.append(
            f"Policy guardrail flagged unverified numerical figure(s) not present in backend evidence: {', '.join(flagged[:5])}."
        )

    return PolicyValidationResult(
        passed=len(violations) == 0,
        violations=violations,
        sanitized_text=sanitized_text,
        sections=sanitized_sections,
        flagged_ungrounded_numbers=flagged,
        warnings=warnings,
    )
