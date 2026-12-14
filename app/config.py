from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def load_config() -> dict[str, Any]:
    path = ROOT / "config.yaml"
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return config


CONFIG = load_config()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


def configured_price(model_key: str, usage: dict[str, int]) -> float:
    if CONFIG["provider"]["name"] == "ollama":
        return 0.0
    model = CONFIG["provider"]["models"][model_key]
    input_rate = model["input_usd_per_million_tokens"]
    output_rate = model["output_usd_per_million_tokens"]
    cached_input_rate = model["cached_input_usd_per_million_tokens"]
    return (
        usage["input_tokens"] * input_rate
        + usage["output_tokens"] * output_rate
    ) / 1_000_000 + usage.get("cached_input_tokens", 0) * (
        cached_input_rate - input_rate
    ) / 1_000_000


def simulated_api_costs(input_tokens: int, output_tokens: int) -> dict[str, Any]:
    simulation = CONFIG["demo_cost_simulation"]
    benchmark = simulation["benchmark"]
    baseline_cost = (
        input_tokens * simulation["input_usd_per_million_tokens"]
        + output_tokens * simulation["output_usd_per_million_tokens"]
    ) / 1_000_000
    optimized_fraction = simulation["optimized_cost_fraction"]
    local_and_hosting = (
        benchmark["local_compute_cost_per_conversation_usd"]
        + benchmark["monthly_hosting_usd"]
        / CONFIG["cost_assumptions"]["assumed_conversations_per_month"]
    )
    return {
        "label": "Simulation — estimated API costs",
        "reference": simulation["reference_label"],
        "baseline_api_cost_usd": baseline_cost,
        "optimized_api_cost_usd": baseline_cost * optimized_fraction,
        "estimated_savings_usd": baseline_cost * (1 - optimized_fraction),
        "assumed_savings_percent": (1 - optimized_fraction) * 100,
        "baseline_full_cost_usd": baseline_cost + local_and_hosting,
        "optimized_full_cost_usd": baseline_cost * optimized_fraction + local_and_hosting,
    }
