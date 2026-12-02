import unittest

from unittest.mock import Mock

from src.triage_agent import (
    BiomedicalTriageAgent,
    prepare_qa_input
)


class TestTriageAgent(unittest.TestCase):

    def setUp(self):

        self.agent = BiomedicalTriageAgent(
            qa_bundle={},
            vectorizer=Mock(),
            model=Mock(),
            tokenizer=Mock()
        )

    def test_missing_claim(self):

        result = self.agent.verify_claim(
            "",
            ["Some evidence."]
        )

        self.assertEqual(result["decision"], "defer")

    def test_missing_claim_evidence(self):

        result = self.agent.verify_claim(
            "The treatment was effective.",
            []
        )

        self.assertEqual(result["decision"], "defer")

    def test_missing_question(self):

        result = self.agent.answer_question(
            "",
            ["Some evidence."]
        )

        self.assertEqual(result["decision"], "defer")

    def test_missing_qa_evidence(self):

        result = self.agent.answer_question(
            "Was the treatment effective?",
            []
        )

        self.assertEqual(result["decision"], "defer")

    def test_qa_input(self):

        data = prepare_qa_input(
            "Was the treatment effective?",
            "The comparison produced p = 0.009.",
            True
        )

        self.assertEqual(len(data), 1)

        self.assertIn("normalized_text", data.columns)
        self.assertIn("question_coverage", data.columns)
        self.assertEqual(data.iloc[0]["results_available"], 1)


if __name__ == "__main__":
    unittest.main()
