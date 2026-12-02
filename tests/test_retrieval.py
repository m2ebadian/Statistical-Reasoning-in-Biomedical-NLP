import unittest

from src.data_loader import load_split
from src.retrieval import EvidenceRetriever, extract_passages


class TestRetrieval(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.data = load_split("development")
        cls.retriever = EvidenceRetriever(cls.data)

    def test_passage_extraction(self):

        passages = extract_passages(self.data.iloc[0])

        self.assertGreater(len(passages), 0)

        for passage in passages:

            self.assertTrue(passage["text"].strip())
            self.assertIn("section", passage)

    def test_tfidf_retrieval(self):

        study = self.data.iloc[0]

        passages = extract_passages(study)

        ranked = self.retriever.retrieve_tfidf(
            study["question"],
            passages,
            top_k=1
        )

        self.assertEqual(len(ranked), 1)

        self.assertIn(
            ranked.iloc[0]["text"],
            [p["text"] for p in passages]
        )


if __name__ == "__main__":
    unittest.main()
