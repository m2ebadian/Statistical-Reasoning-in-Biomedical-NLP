import unittest

from src.statistical_normalization import normalize_statistics_v4


class TestStatisticalNormalization(unittest.TestCase):

    def test_significant_p_value(self):

        result = normalize_statistics_v4(
            "The comparison produced p = 0.009."
        )

        self.assertIn(
            "statistically significant at alpha=0.05",
            result
        )

    def test_positive_correlation(self):

        result = normalize_statistics_v4(
            "The correlation was r = 0.35."
        )

        self.assertIn("positive correlation", result)

    def test_negative_correlation(self):

        result = normalize_statistics_v4(
            "The correlation was r = -0.35."
        )

        self.assertIn("negative correlation", result)

    def test_original_value_preserved(self):

        result = normalize_statistics_v4(
            "The correlation was r = 0.35."
        )

        self.assertIn("0.35", result)

    def test_text_without_statistics(self):

        text = "The patients completed the study."

        self.assertEqual(
            normalize_statistics_v4(text),
            text
        )


if __name__ == "__main__":
    unittest.main()
