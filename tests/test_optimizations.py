import unittest

from app.config import CONFIG
from app.optimization import active_flags, route_model, trim_history
from app.semantic_cache import cache_key, extract_slots, semantic_match, slot_signature


class OptimizationTests(unittest.TestCase):
    def test_semantic_cache_scope_changes_with_policy_identity(self):
        query = "Can I claim INR 3,000 for a hotel on 2025-03-20?"

        self.assertNotEqual(
            cache_key(query, "G1", "policy-a"),
            cache_key(query, "G2", "policy-a"),
        )
        self.assertNotEqual(
            cache_key(query, "G1", "policy-a"),
            cache_key(query, "G1", "policy-b"),
        )

    def test_cache_slots_reject_category_amount_and_date_changes(self):
        original = "Can I claim INR 3,000 for a hotel on 2025-03-20?"

        self.assertEqual(
            extract_slots(original),
            {"categories": ["travel"], "amounts": ["3000"], "dates": ["2025-03-20"]},
        )
        self.assertNotEqual(
            slot_signature(original),
            slot_signature("Can I claim INR 3,000 for meals on 2025-03-20?"),
        )
        self.assertNotEqual(
            slot_signature(original),
            slot_signature("Can I claim INR 3,500 for a hotel on 2025-03-20?"),
        )
        self.assertNotEqual(
            slot_signature(original),
            slot_signature("Can I claim INR 3,000 for a hotel on 2025-03-21?"),
        )
        self.assertNotEqual(
            slot_signature("Can I claim five thousand rupees for a hotel?"),
            slot_signature("Can I claim six thousand rupees for a hotel?"),
        )

    def test_semantic_match_observes_threshold_and_embedding_dimensions(self):
        candidate = {"embedding": [1.0, 0.0], "answer": "cached"}

        self.assertIsNone(semantic_match([0.0, 1.0], [candidate], 0.96))
        self.assertIsNone(semantic_match([1.0], [candidate], 0.96))
        self.assertEqual(
            semantic_match([1.0, 0.0], [candidate], 0.96)["answer"],
            "cached",
        )

    def test_history_trimming_keeps_the_newest_contiguous_messages(self):
        messages = [
            {"role": "user", "content": "old"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "newest"},
        ]

        self.assertEqual(trim_history(messages, 12), messages[-2:])
        self.assertEqual(trim_history(messages, 2), messages[-1:])

    def test_routing_requires_a_close_retrieval_match(self):
        close_chunk = [{"distance": 0.2}]
        weak_chunk = [{"distance": 0.9}]

        self.assertEqual(route_model("What is the hotel limit?", close_chunk)[0], "small")
        self.assertEqual(route_model("What if I exceed the limit?", close_chunk)[0], "large")
        self.assertEqual(route_model("What is the hotel limit?", weak_chunk)[0], "large")

    def test_pipeline_flags_are_individually_configured(self):
        baseline = active_flags("baseline")
        optimized = active_flags("optimized")

        self.assertTrue(all(not enabled for enabled in baseline.values()))
        self.assertEqual(
            optimized,
            {
                name: settings["enabled"]
                for name, settings in CONFIG["optimizations"].items()
            },
        )


if __name__ == "__main__":
    unittest.main()
