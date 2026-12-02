import unittest

from src.data_loader import load_split


class TestDataLoader(unittest.TestCase):

    def test_split_sizes(self):

        self.assertEqual(len(load_split("pilot")), 30)
        self.assertEqual(len(load_split("development")), 300)
        self.assertEqual(len(load_split("heldout")), 670)

    def test_no_split_overlap(self):

        pilot = set(load_split("pilot")["pmid"])
        dev = set(load_split("development")["pmid"])
        heldout = set(load_split("heldout")["pmid"])

        self.assertFalse(pilot & dev)
        self.assertFalse(pilot & heldout)
        self.assertFalse(dev & heldout)

    def test_valid_labels(self):

        data = load_split("development")

        self.assertTrue(
            set(data["label"]).issubset(
                {"yes", "no", "maybe"}
            )
        )


if __name__ == "__main__":
    unittest.main()
