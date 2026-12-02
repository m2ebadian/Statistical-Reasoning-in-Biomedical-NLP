import unittest

from sklearn.feature_extraction.text import TfidfVectorizer

from src.claim_conditioned_normalization import (
    select_claim_evidence,
    prepare_ccsen_context
)


class TestCCSEN(unittest.TestCase):

    def setUp(self):

        self.claim = "Blood pressure was positively correlated with age."

        self.passages = [
            "Blood pressure and age were correlated (r = 0.35).",
            "Cholesterol and weight were correlated (r = -0.45)."
        ]

        self.vectorizer = TfidfVectorizer(
            stop_words="english"
        )

        self.vectorizer.fit(
            self.passages + [self.claim]
        )

    def test_evidence_selection(self):

        index, scores = select_claim_evidence(
            self.claim,
            self.passages,
            self.vectorizer
        )

        self.assertEqual(index, 0)

    def test_selective_normalization(self):

        context, index = prepare_ccsen_context(
            self.claim,
            self.passages,
            self.vectorizer
        )

        self.assertEqual(index, 0)
        self.assertIn("positive correlation", context)
        self.assertNotIn("negative correlation", context)
        self.assertIn(self.passages[1], context)

    def test_ambiguous_selection(self):

        index, scores = select_claim_evidence(
            self.claim,
            [self.passages[0], self.passages[0]],
            self.vectorizer
        )

        self.assertIsNone(index)

    def test_empty_evidence(self):

        index, scores = select_claim_evidence(
            self.claim,
            [],
            self.vectorizer
        )

        self.assertIsNone(index)

    def test_reversed_passages(self):

        index, scores = select_claim_evidence(
            self.claim,
            self.passages[::-1],
            self.vectorizer
        )

        self.assertEqual(index, 1)


if __name__ == "__main__":
    unittest.main()
