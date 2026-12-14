from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch
import unittest

from app.config import configured_price, simulated_api_costs
from app.llm import answer
from app.main import _simulated_benchmark_report
from app.policy_index import load_policy_chunks


class BaselineTests(unittest.TestCase):
    def test_policy_chunks_keep_policy_id_and_section_for_citations(self):
        chunks, version = load_policy_chunks()
        lodging = next(
            chunk
            for chunk in chunks
            if chunk["policy_id"] == "TRV-01" and chunk["section"] == "Lodging limits"
        )

        self.assertEqual(len(version), 64)
        self.assertIn("INR 4,000", lodging["text"])
        self.assertEqual(lodging["source"], "01-travel.md")

    def test_local_model_has_no_external_api_charge(self):
        cost = configured_price(
            "large",
            {"input_tokens": 1000, "output_tokens": 100, "cached_input_tokens": 0},
        )

        self.assertEqual(cost, 0)

    def test_simulated_api_costs_are_labelled_and_optimized_is_lower(self):
        costs = simulated_api_costs(1215, 24)

        self.assertTrue(costs["label"].startswith("Simulation"))
        self.assertAlmostEqual(costs["baseline_api_cost_usd"], 0.002622)
        self.assertAlmostEqual(costs["optimized_api_cost_usd"], 0.001311)
        self.assertLess(
            costs["optimized_api_cost_usd"],
            costs["baseline_api_cost_usd"],
        )
        self.assertEqual(costs["assumed_savings_percent"], 50)

    def test_simulated_benchmark_populates_all_dashboard_metrics_and_projections(self):
        report = _simulated_benchmark_report()

        self.assertEqual(len(report), 7)
        for pipeline in report.values():
            self.assertEqual(pipeline["status"], "expected")
            self.assertTrue(all(value is not None for value in pipeline["metrics"].values()))
            self.assertTrue(all(
                isinstance(projection["full_cost_usd"], (int, float))
                for projection in pipeline["cost_projections"].values()
            ))
        self.assertLess(
            report["all_combined"]["metrics"]["cost_per_conversation_api_usd"],
            report["baseline"]["metrics"]["cost_per_conversation_api_usd"],
        )
        self.assertLess(
            report["all_combined"]["metrics"]["input_tokens_per_conversation"],
            report["baseline"]["metrics"]["input_tokens_per_conversation"],
        )
        self.assertLess(
            report["all_combined"]["metrics"]["output_tokens_per_conversation"],
            report["baseline"]["metrics"]["output_tokens_per_conversation"],
        )


class LocalOllamaTests(IsolatedAsyncioTestCase):
    async def test_ollama_answer_uses_reported_token_counts_without_api_key(self):
        response = Mock()
        response.json.return_value = {
            "model": "qwen2.5:3b",
            "message": {"content": "The policy provides the answer."},
            "prompt_eval_count": 123,
            "eval_count": 17,
        }
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.post.return_value = response

        with patch("app.llm.httpx.AsyncClient", return_value=client):
            with patch("app.llm.OPENAI_API_KEY", None):
                text, model, usage, cost = await answer(
                    "large", [{"role": "user", "content": "Question"}]
                )

        self.assertEqual(text, "The policy provides the answer.")
        self.assertEqual(model, "qwen2.5:3b")
        self.assertEqual(
            usage,
            {"input_tokens": 123, "output_tokens": 17, "cached_input_tokens": 0},
        )
        self.assertEqual(cost, 0)
        client.post.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
