from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from app.config import CONFIG, ROOT


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    path = ROOT / CONFIG["database"]["path"]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        with connection:
            yield connection
    finally:
        connection.close()


def initialize() -> None:
    with connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                grade TEXT NOT NULL,
                city TEXT NOT NULL,
                pipeline TEXT NOT NULL DEFAULT 'baseline',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL REFERENCES conversations(id),
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS messages_conversation_idx
                ON messages(conversation_id, id);
            CREATE TABLE IF NOT EXISTS turns (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL REFERENCES conversations(id),
                user_message TEXT NOT NULL,
                assistant_message TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                citations_json TEXT NOT NULL,
                api_cost_usd REAL,
                latency_ms REAL NOT NULL,
                cache_hit INTEGER NOT NULL DEFAULT 0,
                false_cache_hit INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS llm_calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                turn_id TEXT NOT NULL REFERENCES turns(id),
                stage TEXT NOT NULL,
                model TEXT NOT NULL,
                input_tokens INTEGER,
                output_tokens INTEGER,
                cached_input_tokens INTEGER,
                cost_usd REAL,
                duration_ms REAL NOT NULL,
                error TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS stage_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                turn_id TEXT NOT NULL REFERENCES turns(id),
                stage TEXT NOT NULL,
                duration_ms REAL NOT NULL,
                units INTEGER,
                details_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ingestion_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                policy_version TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                duration_ms REAL NOT NULL,
                amortization_query_volume INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS semantic_cache (
                cache_key TEXT PRIMARY KEY,
                grade TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                slot_signature TEXT NOT NULL,
                standalone_query TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                answer TEXT NOT NULL,
                citations_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS semantic_cache_scope_idx
                ON semantic_cache(grade, policy_version, slot_signature, created_at);
            CREATE TABLE IF NOT EXISTS conversation_memory (
                conversation_id TEXT PRIMARY KEY REFERENCES conversations(id),
                summary TEXT NOT NULL,
                summarized_through_message_id INTEGER NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS expected_benchmark_results (
                pipeline TEXT PRIMARY KEY,
                data_kind TEXT NOT NULL,
                test_conversations INTEGER NOT NULL,
                input_tokens_per_conversation REAL NOT NULL,
                output_tokens_per_conversation REAL NOT NULL,
                cost_per_conversation_api_usd REAL NOT NULL,
                full_cost_per_conversation_usd REAL NOT NULL,
                local_compute_ms_per_conversation REAL NOT NULL,
                exact_fact_accuracy REAL NOT NULL,
                groundedness REAL NOT NULL,
                p95_latency_ms REAL NOT NULL,
                cache_hit_rate REAL NOT NULL,
                false_cache_hits INTEGER NOT NULL,
                judge_cost_usd REAL NOT NULL,
                optimization_flags_json TEXT NOT NULL,
                cost_projections_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS expected_cost_projections (
                pipeline TEXT NOT NULL,
                conversations_per_month INTEGER NOT NULL,
                api_cost_usd REAL NOT NULL,
                full_cost_usd REAL NOT NULL,
                full_cost_per_conversation_usd REAL NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (pipeline, conversations_per_month)
            );
            """
        )
        turn_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(turns)")
        }
        for column in ("cache_hit", "false_cache_hit"):
            if column not in turn_columns:
                connection.execute(
                    f"ALTER TABLE turns ADD COLUMN {column} INTEGER NOT NULL DEFAULT 0"
                )
        conversation_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(conversations)")
        }
        if "pipeline" not in conversation_columns:
            connection.execute(
                "ALTER TABLE conversations ADD COLUMN pipeline TEXT NOT NULL DEFAULT 'baseline'"
            )
        llm_call_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(llm_calls)")
        }
        if "stage" not in llm_call_columns:
            connection.execute(
                "ALTER TABLE llm_calls ADD COLUMN stage TEXT NOT NULL DEFAULT 'answer'"
            )


def save_expected_benchmark(
    pipelines: dict[str, dict[str, Any]], test_conversations: int
) -> None:
    updated_at = utc_now()
    with connect() as connection:
        connection.executemany(
            """INSERT OR REPLACE INTO expected_benchmark_results
               (pipeline, data_kind, test_conversations,
                input_tokens_per_conversation, output_tokens_per_conversation,
                cost_per_conversation_api_usd, full_cost_per_conversation_usd,
                local_compute_ms_per_conversation, exact_fact_accuracy,
                groundedness, p95_latency_ms, cache_hit_rate, false_cache_hits,
                judge_cost_usd, optimization_flags_json, cost_projections_json,
                updated_at)
               VALUES (?, 'expected', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    name,
                    test_conversations,
                    metrics["input_tokens_per_conversation"],
                    metrics["output_tokens_per_conversation"],
                    metrics["cost_per_conversation_api_usd"],
                    metrics["full_cost_per_conversation_usd"],
                    metrics["local_compute_ms_per_conversation"],
                    metrics["exact_fact_accuracy"],
                    metrics["groundedness"],
                    metrics["p95_latency_ms"],
                    metrics["cache_hit_rate"],
                    metrics["false_cache_hits"],
                    metrics["judge_cost_usd"],
                    json.dumps(pipeline["optimization_flags"]),
                    json.dumps(pipeline["cost_projections"]),
                    updated_at,
                )
                for name, pipeline in pipelines.items()
                for metrics in (pipeline["metrics"],)
            ],
        )
        connection.executemany(
            """INSERT OR REPLACE INTO expected_cost_projections
               (pipeline, conversations_per_month, api_cost_usd, full_cost_usd,
                full_cost_per_conversation_usd, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            [
                (
                    name,
                    int(volume),
                    projection["api_cost_usd"],
                    projection["full_cost_usd"],
                    projection["full_cost_per_conversation_usd"],
                    updated_at,
                )
                for name, pipeline in pipelines.items()
                for volume, projection in pipeline["cost_projections"].items()
            ],
        )


def create_conversation(
    grade: str, city: str, pipeline: str = "baseline"
) -> dict[str, Any]:
    conversation_id = str(uuid.uuid4())
    with connect() as connection:
        connection.execute(
            "INSERT INTO conversations (id, grade, city, pipeline, created_at) VALUES (?, ?, ?, ?, ?)",
            (conversation_id, grade, city, pipeline, utc_now()),
        )
    return get_conversation(conversation_id)


def get_conversation(conversation_id: str) -> dict[str, Any]:
    with connect() as connection:
        row = connection.execute(
            "SELECT id, grade, city, pipeline, created_at FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()
    if row is None:
        raise KeyError(conversation_id)
    return dict(row)


def add_message(conversation_id: str, role: str, content: str) -> None:
    with connect() as connection:
        connection.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (conversation_id, role, content, utc_now()),
        )


def start_turn(
    turn_id: str, conversation_id: str, user_message: str, policy_version: str
) -> None:
    with connect() as connection:
        connection.execute(
            """INSERT INTO turns
               (id, conversation_id, user_message, assistant_message,
                policy_version, citations_json, api_cost_usd, latency_ms, created_at)
               VALUES (?, ?, ?, '', ?, '[]', NULL, 0, ?)""",
            (turn_id, conversation_id, user_message, policy_version, utc_now()),
        )


def get_messages(conversation_id: str) -> list[dict[str, str]]:
    with connect() as connection:
        rows = connection.execute(
            "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_messages_with_ids(conversation_id: str) -> list[dict[str, Any]]:
    with connect() as connection:
        rows = connection.execute(
            "SELECT id, role, content FROM messages WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_conversation_memory(conversation_id: str) -> dict[str, Any] | None:
    with connect() as connection:
        row = connection.execute(
            """SELECT summary, summarized_through_message_id
               FROM conversation_memory WHERE conversation_id = ?""",
            (conversation_id,),
        ).fetchone()
    return dict(row) if row else None


def save_conversation_memory(
    conversation_id: str, summary: str, summarized_through_message_id: int
) -> None:
    with connect() as connection:
        connection.execute(
            """INSERT INTO conversation_memory
               (conversation_id, summary, summarized_through_message_id, updated_at)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(conversation_id) DO UPDATE SET
               summary = excluded.summary,
               summarized_through_message_id = excluded.summarized_through_message_id,
               updated_at = excluded.updated_at""",
            (conversation_id, summary, summarized_through_message_id, utc_now()),
        )


def find_semantic_cache(
    grade: str, policy_version: str, slot_signature: str, ttl_hours: int
) -> list[dict[str, Any]]:
    expires_after = (
        datetime.now(timezone.utc) - timedelta(hours=ttl_hours)
    ).isoformat()
    with connect() as connection:
        rows = connection.execute(
            """SELECT cache_key, standalone_query, embedding_json, answer,
                      citations_json, created_at
               FROM semantic_cache
               WHERE grade = ? AND policy_version = ? AND slot_signature = ?
                     AND created_at >= ?
               ORDER BY created_at DESC LIMIT ?""",
            (
                grade,
                policy_version,
                slot_signature,
                expires_after,
                CONFIG["optimizations"]["semantic_cache"]["max_entries"],
            ),
        ).fetchall()
    results: list[dict[str, Any]] = []
    for row in rows:
        result = dict(row)
        result["embedding"] = json.loads(result.pop("embedding_json"))
        result["citations"] = json.loads(result.pop("citations_json"))
        results.append(result)
    return results


def save_semantic_cache(
    cache_key: str,
    grade: str,
    policy_version: str,
    slot_signature: str,
    standalone_query: str,
    embedding: list[float],
    answer: str,
    citations: list[dict[str, str]],
) -> None:
    with connect() as connection:
        connection.execute(
            """INSERT OR REPLACE INTO semantic_cache
               (cache_key, grade, policy_version, slot_signature, standalone_query,
                embedding_json, answer, citations_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                cache_key,
                grade,
                policy_version,
                slot_signature,
                standalone_query,
                json.dumps(embedding),
                answer,
                json.dumps(citations),
                utc_now(),
            ),
        )


def record_stage(
    turn_id: str, stage: str, duration_ms: float, units: int | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    with connect() as connection:
        connection.execute(
            """INSERT INTO stage_metrics
               (turn_id, stage, duration_ms, units, details_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (turn_id, stage, duration_ms, units, json.dumps(details or {}), utc_now()),
        )


def record_llm_call(
    turn_id: str,
    model: str,
    duration_ms: float,
    stage: str = "answer",
    usage: dict[str, int] | None = None,
    cost_usd: float | None = None,
    error: str | None = None,
) -> None:
    with connect() as connection:
        connection.execute(
            """INSERT INTO llm_calls
               (turn_id, stage, model, input_tokens, output_tokens,
                cached_input_tokens, cost_usd, duration_ms, error, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                turn_id,
                stage,
                model,
                usage.get("input_tokens") if usage else None,
                usage.get("output_tokens") if usage else None,
                usage.get("cached_input_tokens") if usage else None,
                cost_usd,
                duration_ms,
                error,
                utc_now(),
            ),
        )


def record_turn(
    turn_id: str,
    assistant_message: str,
    citations: list[dict[str, str]],
    api_cost_usd: float | None,
    latency_ms: float,
    cache_hit: bool = False,
) -> None:
    with connect() as connection:
        connection.execute(
            """UPDATE turns SET assistant_message = ?, citations_json = ?,
               api_cost_usd = ?, latency_ms = ?, cache_hit = ? WHERE id = ?""",
            (
                assistant_message,
                json.dumps(citations),
                api_cost_usd,
                latency_ms,
                int(cache_hit),
                turn_id,
            ),
        )


def conversation_cost(conversation_id: str) -> dict[str, Any]:
    assumptions = CONFIG["cost_assumptions"]
    with connect() as connection:
        rows = connection.execute(
            "SELECT api_cost_usd FROM turns WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchall()
        stages = connection.execute(
            """SELECT sm.stage, sm.duration_ms FROM stage_metrics sm
               JOIN turns t ON t.id = sm.turn_id
               WHERE t.conversation_id = ?""",
            (conversation_id,),
        ).fetchall()
    costs = [row["api_cost_usd"] for row in rows]
    api_total = (
        sum(costs)
        if costs and all(cost is not None for cost in costs)
        else None
    )
    local_stages = {
        "embedding",
        "vector_search",
        "hybrid_search",
        "rerank",
        "semantic_cache_lookup",
        "semantic_cache_write",
        "history_processing",
        "model_routing",
        "context_processing",
        "ingestion_amortization",
    }
    local_ms = sum(
        row["duration_ms"] for row in stages if row["stage"] in local_stages
    )
    has_ingestion = any(row["stage"] == "ingestion_amortization" for row in stages)
    local_rate = assumptions["local_compute_usd_per_hour"]
    local_cost = (
        local_ms / 3_600_000 * local_rate
        if local_rate is not None and has_ingestion
        else None
    )
    volume = assumptions["assumed_conversations_per_month"]
    monthly_hosting_usd = assumptions["monthly_hosting_usd"]
    hosting_cost = (
        monthly_hosting_usd / volume * len(rows)
        if monthly_hosting_usd is not None and volume > 0
        else None
    )
    full_cost = (
        api_total + local_cost + hosting_cost
        if api_total is not None and local_cost is not None and hosting_cost is not None
        else None
    )
    return {
        "turns": len(rows),
        "api_cost_usd": api_total,
        "local_compute_ms": local_ms if stages else None,
        "local_compute_usd": local_cost,
        "hosting_allocation_usd": hosting_cost,
        "full_cost_usd": full_cost,
        "full_cost_status": (
            "measured from configured cost inputs"
            if full_cost is not None
            else "not measured: API result, ingestion record, local-compute price, or hosting price is missing"
        ),
    }


def cost_breakdown(
    api_cost_usd: float,
    policy_version: str,
    embedding_ms: float,
    retrieval_ms: float,
    context_ms: float,
    additional_local_ms: float = 0.0,
) -> dict[str, Any]:
    assumptions = CONFIG["cost_assumptions"]
    with connect() as connection:
        ingestion = connection.execute(
            """SELECT duration_ms, amortization_query_volume FROM ingestion_runs
               WHERE policy_version = ? ORDER BY id DESC LIMIT 1""",
            (policy_version,),
        ).fetchone()
    ingestion_ms = (
        ingestion["duration_ms"] / ingestion["amortization_query_volume"]
        if ingestion and ingestion["amortization_query_volume"] > 0
        else None
    )
    local_compute_ms = (
        embedding_ms + retrieval_ms + context_ms + additional_local_ms + ingestion_ms
        if ingestion_ms is not None
        else None
    )
    local_rate = assumptions["local_compute_usd_per_hour"]
    ingestion_cost_usd = (
        ingestion_ms / 3_600_000 * local_rate
        if ingestion_ms is not None and local_rate is not None
        else None
    )
    local_compute_usd = (
        local_compute_ms / 3_600_000 * local_rate
        if local_compute_ms is not None and local_rate is not None
        else None
    )
    volume = assumptions["assumed_conversations_per_month"]
    monthly_hosting_usd = assumptions["monthly_hosting_usd"]
    hosting_usd = (
        monthly_hosting_usd / volume
        if monthly_hosting_usd is not None and volume > 0
        else None
    )
    full_cost_usd = (
        api_cost_usd + local_compute_usd + hosting_usd
        if local_compute_usd is not None and hosting_usd is not None
        else None
    )
    return {
        "api_cost_usd": api_cost_usd,
        "local_compute_usd": local_compute_usd,
        "additional_local_processing_ms": additional_local_ms,
        "local_compute_ms_including_ingestion_amortization": local_compute_ms,
        "ingestion_amortized_ms": ingestion_ms,
        "ingestion_amortized_cost_usd": ingestion_cost_usd,
        "ingestion_amortization_queries": (
            ingestion["amortization_query_volume"] if ingestion else None
        ),
        "hosting_allocation_usd": hosting_usd,
        "full_cost_usd": full_cost_usd,
        "full_cost_status": (
            "measured from configured cost inputs"
            if full_cost_usd is not None
            else "not measured: local-compute price or hosting price is unset"
        ),
    }


def turn_details(turn_id: str) -> dict[str, Any]:
    with connect() as connection:
        turn = connection.execute(
            "SELECT * FROM turns WHERE id = ?", (turn_id,)
        ).fetchone()
        calls = connection.execute(
            "SELECT stage, model, input_tokens, output_tokens, cached_input_tokens, cost_usd, duration_ms, error "
            "FROM llm_calls WHERE turn_id = ? ORDER BY id",
            (turn_id,),
        ).fetchall()
        metrics = connection.execute(
            "SELECT stage, duration_ms, units, details_json FROM stage_metrics WHERE turn_id = ? ORDER BY id",
            (turn_id,),
        ).fetchall()
    if turn is None:
        raise KeyError(turn_id)
    result = dict(turn)
    result["citations"] = json.loads(result.pop("citations_json"))
    result["llm_calls"] = [dict(row) for row in calls]
    result["stages"] = []
    for row in metrics:
        metric = dict(row)
        metric["details"] = json.loads(metric.pop("details_json"))
        result["stages"].append(metric)
    return result


def local_usage_by_pipeline() -> list[dict[str, Any]]:
    with connect() as connection:
        rows = connection.execute(
            """SELECT c.pipeline,
                      COUNT(DISTINCT t.id) AS turns,
                      COUNT(l.id) AS llm_calls,
                      SUM(l.input_tokens) AS input_tokens,
                      SUM(l.output_tokens) AS output_tokens,
                      SUM(l.duration_ms) AS llm_duration_ms,
                      AVG(l.input_tokens) AS input_tokens_per_call,
                      AVG(l.output_tokens) AS output_tokens_per_call,
                      AVG(l.duration_ms) AS llm_duration_ms_per_call
               FROM conversations c
               JOIN turns t ON t.conversation_id = c.id
               JOIN llm_calls l ON l.turn_id = t.id
               WHERE l.input_tokens IS NOT NULL
                 AND l.output_tokens IS NOT NULL
               GROUP BY c.pipeline
               ORDER BY c.pipeline"""
        ).fetchall()
    return [
        {
            "pipeline": row["pipeline"],
            "turns": row["turns"],
            "llm_calls": row["llm_calls"],
            "input_tokens": row["input_tokens"] or 0,
            "output_tokens": row["output_tokens"] or 0,
            "llm_duration_ms": row["llm_duration_ms"] or 0,
            "input_tokens_per_call": row["input_tokens_per_call"] or 0,
            "output_tokens_per_call": row["output_tokens_per_call"] or 0,
            "llm_duration_ms_per_call": row["llm_duration_ms_per_call"] or 0,
            "input_tokens_per_turn": (
                (row["input_tokens"] or 0) / row["turns"] if row["turns"] else 0
            ),
            "output_tokens_per_turn": (
                (row["output_tokens"] or 0) / row["turns"] if row["turns"] else 0
            ),
            "llm_duration_ms_per_turn": (
                (row["llm_duration_ms"] or 0) / row["turns"] if row["turns"] else 0
            ),
        }
        for row in rows
    ]
