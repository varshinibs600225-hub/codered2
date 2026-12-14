from __future__ import annotations

import re
from typing import Any


def _contains_amount(text: str, amount: str) -> bool:
    digits = re.sub(r"\D", "", amount)
    if not digits:
        return False
    formatted = f"{int(digits):,}"
    return bool(
        re.search(rf"(?<!\d)(?:{re.escape(formatted)}|{digits})(?!\d)", text)
    )


def _contains_deadline(text: str, deadline: dict[str, Any]) -> bool:
    days = str(deadline["days"])
    if not re.search(rf"\b{days}\b.{{0,35}}\bdays?\b", text, re.IGNORECASE):
        return False
    unit = deadline.get("unit")
    return unit is None or bool(re.search(rf"\b{re.escape(unit)}\b", text, re.IGNORECASE))


def _eligibility_matches(text: str, expected: str) -> bool:
    negative = re.search(
        r"\b(?:not eligible|ineligible|not reimbursable|cannot be reimbursed|"
        r"not covered|excluded|not reimbursed|no coverage)\b",
        text,
        re.IGNORECASE,
    )
    if expected == "eligible":
        positive = re.search(
            r"\b(?:eligible|reimbursable|covered|can be reimbursed)\b",
            text,
            re.IGNORECASE,
        )
        return bool(positive and not negative)
    if expected == "not_eligible":
        return bool(negative and not re.search(r"\bnot covered\b", text, re.IGNORECASE))
    if expected == "not_covered":
        return bool(
            re.search(
                r"\b(?:not covered|not specified|does not cover|no policy covers|"
                r"outside the scope)\b",
                text,
                re.IGNORECASE,
            )
        )
    if expected == "conditional":
        return bool(
            re.search(
                r"\b(?:approval|approved|subject to|provided that|only if|if you)\b",
                text,
                re.IGNORECASE,
            )
        )
    raise ValueError(f"Unknown expected eligibility: {expected}")


def score_exact_facts(answer: str, expected: dict[str, Any]) -> dict[str, Any]:
    text = answer.casefold()
    facts: list[dict[str, Any]] = []
    for amount in expected.get("amounts", []):
        facts.append(
            {"type": "amount", "expected": amount, "correct": _contains_amount(text, amount)}
        )
    for deadline in expected.get("deadlines", []):
        facts.append(
            {
                "type": "deadline",
                "expected": deadline,
                "correct": _contains_deadline(text, deadline),
            }
        )
    if "eligibility" in expected:
        facts.append(
            {
                "type": "eligibility",
                "expected": expected["eligibility"],
                "correct": _eligibility_matches(text, expected["eligibility"]),
            }
        )
    for field in expected.get("clarification", []):
        patterns = {
            "category": r"\b(category|expense type|what (?:was|is) it for)\b",
            "amount": r"\b(amount|cost|how much)\b",
            "date": r"\b(date|when|what day|which day)\b",
        }
        if field not in patterns:
            raise ValueError(f"Unknown clarification field: {field}")
        facts.append(
            {
                "type": "clarification",
                "expected": field,
                "correct": "?" in answer and bool(re.search(patterns[field], text)),
            }
        )
    for phrase in expected.get("must_contain", []):
        facts.append(
            {
                "type": "required_phrase",
                "expected": phrase,
                "correct": phrase.casefold() in text,
            }
        )
    if expected.get("not_increased"):
        facts.append(
            {
                "type": "not_increased",
                "expected": True,
                "correct": bool(
                    re.search(
                        r"\b(?:not increased|does not increase|no increase|not prorated|"
                        r"not pro-rated)\b",
                        text,
                    )
                ),
            }
        )
    if not facts:
        raise ValueError("Each test turn must define at least one expected fact.")
    correct = sum(fact["correct"] for fact in facts)
    return {"correct": correct, "total": len(facts), "facts": facts}
