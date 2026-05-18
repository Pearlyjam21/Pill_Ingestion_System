import unittest

from event_style import EventStyleAggregate, classify_event_style


BASE = dict(
    dwell=0.35,
    withdrew_enough=True,
    partial_withdrawal_seen=False,
    peak_mouth_contact=0.60,
    palm_lower_mouth_ratio=0.20,
    min_palm_to_lower_mouth_norm=0.70,
    flat_palm_frame_ratio=0.60,
    pinch_frame_ratio=0.0,
    loose_grip_frame_ratio=0.0,
    holding_object_frame_ratio=0.0,
    mouth_visible_frame_ratio=0.80,
    peak_mouth_occlusion_score=0.20,
    palm_overlap_ratio_of_event=0.10,
    peak_mouth_open_ratio=0.20,
    occlusion_moderate_score=0.45,
)


class EventStyleClassificationTests(unittest.TestCase):
    def classify(self, **overrides):
        values = dict(BASE)
        values.update(overrides)
        return classify_event_style(EventStyleAggregate(**values))

    def test_palm_dump_delivery_matches_legacy_conditions(self):
        result = self.classify()

        self.assertEqual(result.event_style, "palm_dump_delivery")
        self.assertTrue(result.possible_palm_dump_delivery)
        self.assertFalse(result.likely_mouth_cover)
        self.assertTrue(result.palm_dump_temporal_order_valid)
        self.assertTrue(result.delivery_like_occlusion)

    def test_mouth_cover_matches_legacy_flat_palm_non_delivery_conditions(self):
        result = self.classify(
            dwell=1.20,
            withdrew_enough=False,
            partial_withdrawal_seen=False,
            palm_lower_mouth_ratio=0.0,
            min_palm_to_lower_mouth_norm=1.60,
            mouth_visible_frame_ratio=0.20,
            peak_mouth_occlusion_score=0.70,
            palm_overlap_ratio_of_event=0.40,
            peak_mouth_open_ratio=0.50,
        )

        self.assertEqual(result.event_style, "mouth_cover")
        self.assertFalse(result.possible_palm_dump_delivery)
        self.assertTrue(result.likely_mouth_cover)
        self.assertTrue(result.cover_like_occlusion)
        self.assertEqual(result.cover_like_reason, "long_dwell, no_withdrawal, high_palm_overlap")

    def test_pinch_delivery_takes_precedence_after_palm_dump_and_cover_fail(self):
        result = self.classify(
            flat_palm_frame_ratio=0.10,
            pinch_frame_ratio=0.20,
            loose_grip_frame_ratio=0.0,
            holding_object_frame_ratio=0.0,
        )

        self.assertEqual(result.event_style, "pinch_delivery")
        self.assertFalse(result.possible_palm_dump_delivery)
        self.assertFalse(result.likely_mouth_cover)

    def test_unknown_matches_legacy_fallback(self):
        result = self.classify(
            flat_palm_frame_ratio=0.10,
            pinch_frame_ratio=0.0,
            loose_grip_frame_ratio=0.0,
            holding_object_frame_ratio=0.0,
            palm_lower_mouth_ratio=0.0,
            min_palm_to_lower_mouth_norm=1.80,
        )

        self.assertEqual(result.event_style, "unknown")
        self.assertFalse(result.possible_palm_dump_delivery)
        self.assertFalse(result.likely_mouth_cover)


if __name__ == "__main__":
    unittest.main()
