from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import CONFIG, OPENAI_API_KEY, configured_price
from app import db


class ProviderError(RuntimeError):
    pass


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    usage: dict[str, int]
    cost_usd: float
    duration_ms: float


async def answer(
    model_key: str,
    messages: list[dict[str, str]],
) -> tuple[str, str, dict[str, int], float]:
    provider = CONFIG["provider"]
    model_config = provider["models"][model_key]
    if provider["name"] == "ollama":
        url = f"{provider['base_url'].rstrip('/')}/api/chat"
        request = {
            "model": model_config["name"],
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0, "num_predict": 900},
        }
        try:
            async with httpx.AsyncClient(timeout=provider["timeout_seconds"]) as client:
                response = await client.post(url, json=request)
                response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                raise ProviderError(
                    f"Ollama returned HTTP 404. Start Ollama and download "
                    f"'{model_config['name']}' with 'ollama pull {model_config['name']}'."
                ) from exc
            raise ProviderError(
                f"Ollama returned HTTP {exc.response.status_code}; no response was generated."
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Could not reach local Ollama ({type(exc).__name__}); "
                "start Ollama and retry."
            ) from exc
        try:
            payload: dict[str, Any] = response.json()
            text = payload["message"]["content"]
            usage = {
                "input_tokens": int(payload["prompt_eval_count"]),
                "output_tokens": int(payload["eval_count"]),
                "cached_input_tokens": 0,
            }
            response_model = str(payload["model"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderError(
                "Ollama response omitted answer text, model name, or token counts."
            ) from exc
        if not isinstance(text, str) or not text.strip():
            raise ProviderError("Ollama returned empty answer text.")
        return text.strip(), response_model, usage, 0.0

    if provider["name"] != "openai":
        raise ProviderError(f"Unsupported LLM provider: {provider['name']}.")
    if not OPENAI_API_KEY:
        raise ProviderError(
            "OPENAI_API_KEY is missing. Add it to the project .env file; no response was generated."
        )
    url = f"{provider['base_url'].rstrip('/')}/chat/completions"
    async with httpx.AsyncClient(timeout=provider["timeout_seconds"]) as client:
        try:
            response = await client.post(
                url,
                headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
                json={
                    "model": model_config["name"],
                    "messages": messages,
                    "temperature": 0,
                    "max_tokens": 900,
                },
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise ProviderError(
                f"LLM provider returned HTTP {exc.response.status_code}; no response was generated."
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"LLM provider request failed ({type(exc).__name__}); no response was generated."
            ) from exc
    try:
        payload: dict[str, Any] = response.json()
        text = payload["choices"][0]["message"]["content"]
        raw_usage = payload["usage"]
        usage = {
            "input_tokens": int(raw_usage["prompt_tokens"]),
            "output_tokens": int(raw_usage["completion_tokens"]),
            "cached_input_tokens": int(
                raw_usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
            ),
        }
        response_model = str(payload["model"])
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ProviderError(
            "LLM response omitted answer text, model name, or API-reported token usage."
        ) from exc
    if not isinstance(text, str) or not text.strip():
        raise ProviderError("LLM provider returned empty answer text.")
    cost = configured_price(model_key, usage)
    return text.strip(), response_model, usage, cost


async def tracked_answer(
    turn_id: str,
    stage: str,
    model_key: str,
    messages: list[dict[str, str]],
) -> LLMResult:
    started = time.perf_counter()
    model_name = CONFIG["provider"]["models"][model_key]["name"]
    try:
        text, model, usage, cost = await answer(model_key, messages)
    except ProviderError as exc:
        duration_ms = (time.perf_counter() - started) * 1000
        db.record_llm_call(
            turn_id, model_name, duration_ms, stage=stage, error=str(exc)
        )
        raise
    duration_ms = (time.perf_counter() - started) * 1000
    db.record_llm_call(
        turn_id, model, duration_ms, stage=stage, usage=usage, cost_usd=cost
    )
    db.record_stage(
        turn_id,
        f"llm_{stage}",
        duration_ms,
        units=usage["input_tokens"] + usage["output_tokens"],
        details={"model": model, **usage, "cost_usd": cost},
    )
    return LLMResult(text, model, usage, cost, duration_ms)
