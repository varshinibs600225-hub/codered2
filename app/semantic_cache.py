from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any


CATEGORY_TERMS = {
    "travel": ("travel", "hotel", "lodging", "mileage", "taxi", "airfare", "rail"),
    "meals": (
        "meal",
        "meals",
        "food",
        "lunch",
        "dinner",
        "refreshment",
        "refreshments",
    ),
    "medical": (
        "medical",
        "health",
        "doctor",
        "treatment",
        "medicine",
        "hospital",
        "emergency care",
    ),
    "connectivity": (
        "internet",
        "phone",
        "mobile",
        "telecom",
        "data plan",
        "broadband",
    ),
    "relocation": ("relocation", "moving", "move", "packing", "mover", "transfer notice"),
    "approvals": ("approval", "manager", "department head"),
    "deadlines": (
        "deadline",
        "deadlines",
        "submit",
        "submission",
        "due date",
        "late claim",
    ),
}
DATE_PATTERNS = (
    r"\b\d{4}-\d{1,2}-\d{1,2}\b",
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?)\s+\d{1,2}(?:,?\s+\d{4})?\b",
    r"\b(?:today|yesterday|tomorrow|tonight|last night|this morning|"
    r"last week|next week|last month|next month)\b",
    r"\b\d+\s+days?\s+ago\b",
)
NUMBER_WORDS = {
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
    "hundred",
    "thousand",
    "lakh",
    "lakhs",
    "crore",
    "crores",
    "million",
    "billion",
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "half",
    "quarter",
    "dozen",
}


def extract_slots(standalone_query: str) -> dict[str, list[str]]:
    query = standalone_query.casefold()
    categories = sorted(
        category
        for category, terms in CATEGORY_TERMS.items()
        if any(re.search(rf"\b{re.escape(term)}\b", query) for term in terms)
    )
    dates: set[str] = set()
    date_spans: list[tuple[int, int]] = []
    for pattern in DATE_PATTERNS:
        for match in re.finditer(pattern, query, re.IGNORECASE):
            dates.add(re.sub(r"\s+", " ", match.group(0).strip().casefold()))
            date_spans.append(match.span())
    amounts: set[str] = set()
    for match in re.finditer(r"\d[\d,]*(?:\.\d{1,2})?", query):
        if any(start <= match.start() < end for start, end in date_spans):
            continue
        prefix = query[max(0, match.start() - 3) : match.start()]
        if re.search(r"\bg\s*$", prefix):
            continue
        amounts.add(match.group(0).replace(",", ""))
    amounts.update(
        word for word in re.findall(r"\b[a-z]+\b", query) if word in NUMBER_WORDS
    )
    return {
        "categories": categories,
        "amounts": sorted(amounts),
        "dates": sorted(dates),
    }


def slot_signature(standalone_query: str) -> str:
    return json.dumps(extract_slots(standalone_query), sort_keys=True, separators=(",", ":"))


def cache_key(
    standalone_query: str, grade: str, policy_version: str
) -> str:
    material = "\n".join(
        (standalone_query.strip().casefold(), grade, policy_version, slot_signature(standalone_query))
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def semantic_match(
    query_embedding: list[float],
    candidates: list[dict[str, Any]],
    similarity_threshold: float,
) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    best_similarity = similarity_threshold
    for candidate in candidates:
        embedding = candidate["embedding"]
        if len(embedding) != len(query_embedding):
            continue
        left_norm = math.sqrt(sum(value * value for value in query_embedding))
        right_norm = math.sqrt(sum(value * value for value in embedding))
        if left_norm == 0 or right_norm == 0:
            continue
        similarity = sum(
            left * right for left, right in zip(query_embedding, embedding)
        ) / (left_norm * right_norm)
        if similarity >= best_similarity:
            best = candidate
            best_similarity = similarity
    if best is not None:
        best["similarity"] = best_similarity
    return best
