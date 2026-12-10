import unittest

import analyze_videos


class UncertaintyOutputBandTests(unittest.TestCase):
    def test_output_band_boundaries(self):
        cases = [
            (0.60, "likely_true", "TRUE", False),
            (0.599, "uncertain_leaning_true", "UNCERTAIN_TRUE", True),
            (0.50, "uncertain_leaning_true", "UNCERTAIN_TRUE", True),
            (0.499, "uncertain_leaning_false", "UNCERTAIN_FALSE", True),
            (0.40, "uncertain_leaning_false", "UNCERTAIN_FALSE", True),
            (0.399, "not_detected", "FALSE", False),
        ]

        for confidence, expected_band, expected_label, expected_uncertain in cases:
            with self.subTest(confidence=confidence):
                decision = analyze_videos.classify_output_band(confidence)
                self.assertEqual(decision["output_band"], expected_band)
                self.assertEqual(decision["output_label"], expected_label)
                self.assertEqual(decision["is_uncertain"], expected_uncertain)

    def test_decision_rule_documents_thresholds(self):
        decision = analyze_videos.classify_output_band(0.57)
        self.assertEqual(
            decision["decision_rule"],
            ">=60 TRUE; 50-59 uncertain leaning TRUE; 40-49 uncertain leaning FALSE; <40 FALSE",
        )


if __name__ == "__main__":
    unittest.main()
