import unittest

from evaluation.run import VARIANTS, _not_measured_report, load_dataset
from evaluation.scoring import score_exact_facts


class EvaluationTests(unittest.TestCase):
    def test_final_set_has_30_separate_multiturn_conversations(self):
        conversations = load_dataset()

        self.assertEqual(len(conversations), 30)
        self.assertTrue(all(len(item["turns"]) >= 2 for item in conversations))

    def test_exact_fact_scorer_checks_amount_eligibility_and_deadline(self):
        result = score_exact_facts(
            "The G2 monthly limit is INR 1,500. An amount above it is not eligible. "
            "Submit within 30 calendar days.",
            {
                "amounts": ["INR 1,500"],
                "eligibility": "not_eligible",
                "deadlines": [{"days": 30, "unit": "calendar"}],
            },
        )

        self.assertEqual(result["correct"], 3)
        self.assertEqual(result["total"], 3)

    def test_clarification_scorer_requires_the_missing_field(self):
        result = score_exact_facts(
            "What date did you incur the expense?",
            {"clarification": ["date", "amount"]},
        )

        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["total"], 2)

    def test_evaluation_matrix_includes_individual_ablations_and_all_features(self):
        names = {name for name, _ in VARIANTS}
        optimization_names = {
            name for name, enabled in VARIANTS if name != "baseline" and name != "all_combined"
        }

        self.assertIn("baseline", names)
        self.assertIn("all_combined", names)
        self.assertEqual(
            optimization_names,
            {
                "semantic_cache",
                "routing",
                "hybrid_retrieval",
                "history_summarization",
                "provider_prompt_cache",
            },
        )
        self.assertEqual(
            set(dict(VARIANTS)["all_combined"]),
            optimization_names,
        )

    def test_missing_api_key_marks_every_variant_not_measured(self):
        report = _not_measured_report("missing key", 30)

        self.assertEqual(len(report["pipelines"]), len(VARIANTS))
        self.assertTrue(
            all(item["status"] == "not measured" for item in report["pipelines"].values())
        )


if __name__ == "__main__":
    unittest.main()
