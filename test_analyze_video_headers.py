import unittest

import analyze_videos


HAND_SHAPE_COLUMNS = [
    "pinch",
    "loose_grip",
    "flat_palm",
    "holding_object",
    "hold_type",
    "pinch_ratio",
    "flat_palm_ratio",
    "extended_count",
    "fist",
]

MOUTH_OCCLUSION_COLUMNS = [
    "hand_bbox_mouth_overlap_ratio",
    "palm_center_in_mouth_roi",
    "palm_to_mouth_dist",
    "palm_to_mouth_norm",
    "fingertip_to_mouth_norm",
    "palm_vs_fingertip_mouth_delta",
    "mouth_occlusion_score",
    "mouth_visible_during_contact",
    "occlusion_type",
]

EVENT_OCCLUSION_COLUMNS = [
    "peak_mouth_occlusion_score",
    "avg_mouth_occlusion_score",
    "palm_overlap_frame_count",
    "palm_overlap_ratio_of_event",
    "mouth_visible_frame_ratio",
    "mouth_activity_points",
    "fingertip_delivery_points",
    "mouth_occlusion_penalty_points",
    "partial_withdrawal_points",
    "occlusion_reasons",
]

EVENT_STYLE_COLUMNS = [
    "flat_palm_frame_ratio",
    "pinch_frame_ratio",
    "loose_grip_frame_ratio",
    "holding_object_frame_ratio",
    "possible_palm_dump_delivery",
    "likely_mouth_cover",
    "event_style",
    "mouth_activity_cap_points",
    "flat_palm_cover_penalty_points",
]

UNKNOWN_OPEN_MOUTH_CAP_COLUMNS = [
    "unknown_open_mouth_no_delivery_geometry",
    "unknown_open_mouth_no_delivery_cap_points",
    "pre_unknown_open_mouth_cap_score",
]
PALM_DUMP_SCORING_COLUMNS = [
    "strong_palm_dump_geometry",
    "palm_dump_geometry_reward_points",
    "weak_palm_dump_no_lower_mouth_geometry",
    "weak_palm_dump_no_lower_mouth_cap_points",
    "pre_weak_palm_dump_cap_score",
]
GEOMETRY_NORMALIZATION_COLUMNS = [
    "mouth_contact_px_based",
    "mouth_contact_norm_based",
    "mouth_contact_delta_norm_minus_px",
    "near_mouth_px_based",
    "near_mouth_norm_based",
    "approach_speed_norm",
    "avg_approach_norm",
    "approach_std_norm",
    "withdrawal_delta_norm",
    "withdrew_enough_norm_based",
    "withdrew_enough_px_based",
]

UNCERTAINTY_COLUMNS = [
    "output_band",
    "output_label",
    "is_uncertain",
    "decision_rule",
]

FEATURE2E_FRAME_DIAGNOSTIC_COLUMNS = [
    "head_pitch_proxy",
    "head_face_height",
    "head_eye_width",
    "palm_center_in_lower_mouth_roi",
    "palm_to_lower_mouth_dist",
    "palm_to_lower_mouth_norm",
    "hand_center_x_offset_from_mouth_norm",
    "side_face_linger_score",
]

FEATURE2E_EVENT_DIAGNOSTIC_COLUMNS = [
    "head_pitch_at_event_start",
    "peak_head_pitch_delta",
    "min_head_pitch_delta",
    "head_tilt_back_detected",
    "head_tilt_back_frame_count",
    "palm_center_in_lower_mouth_roi",
    "palm_to_lower_mouth_norm",
    "min_palm_to_lower_mouth_norm",
    "palm_lower_mouth_frame_count",
    "palm_lower_mouth_ratio",
    "flat_palm_lower_mouth_ratio",
    "palm_dump_brief_contact",
    "palm_dump_valid_contact_duration",
    "palm_dump_approach_then_withdrawal",
    "palm_dump_temporal_order_valid",
    "delivery_like_occlusion",
    "cover_like_occlusion",
    "cover_like_reason",
]


class AnalyzeVideoHeaderTests(unittest.TestCase):
    def test_default_output_is_labeled_feature2e(self):
        self.assertEqual(analyze_videos.DEFAULT_OUTPUT.name, "feature2e.xlsx")

    def test_sheet_titles_are_labeled_feature2e(self):
        self.assertEqual(analyze_videos.sheet_title("Video Summary"), "feature2e Video Summary")
        self.assertEqual(analyze_videos.sheet_title("Frame Debug"), "feature2e Frame Debug")

    def test_frame_headers_include_hand_shape_columns(self):
        for column in HAND_SHAPE_COLUMNS:
            self.assertIn(column, analyze_videos.FRAME_HEADERS)

    def test_frame_headers_append_mouth_occlusion_columns_after_hand_shape_columns(self):
        expected_suffix = HAND_SHAPE_COLUMNS + MOUTH_OCCLUSION_COLUMNS + FEATURE2E_FRAME_DIAGNOSTIC_COLUMNS
        self.assertEqual(analyze_videos.FRAME_HEADERS[-len(expected_suffix):], expected_suffix)

    def test_event_headers_append_mouth_occlusion_score_debug_columns(self):
        for column in EVENT_OCCLUSION_COLUMNS:
            self.assertIn(column, analyze_videos.EVENT_HEADERS)

    def test_event_headers_append_event_style_score_debug_columns(self):
        for column in EVENT_STYLE_COLUMNS:
            self.assertIn(column, analyze_videos.EVENT_HEADERS)

    def test_event_headers_include_unknown_open_mouth_cap_debug_columns(self):
        for column in UNKNOWN_OPEN_MOUTH_CAP_COLUMNS:
            self.assertIn(column, analyze_videos.EVENT_HEADERS)

    def test_event_headers_include_palm_dump_scoring_debug_columns(self):
        for column in PALM_DUMP_SCORING_COLUMNS:
            self.assertIn(column, analyze_videos.EVENT_HEADERS)

    def test_headers_include_geometry_normalization_debug_columns(self):
        for column in GEOMETRY_NORMALIZATION_COLUMNS:
            self.assertIn(column, analyze_videos.FRAME_HEADERS)
            self.assertIn(column, analyze_videos.EVENT_HEADERS)

    def test_headers_include_uncertainty_output_columns(self):
        for column in UNCERTAINTY_COLUMNS:
            self.assertIn(column, analyze_videos.SUMMARY_HEADERS)
            self.assertIn(column, analyze_videos.FEATURE_HEADERS)
            self.assertIn(column, analyze_videos.EVENT_HEADERS)

    def test_headers_include_feature2e_frame_diagnostics(self):
        for column in FEATURE2E_FRAME_DIAGNOSTIC_COLUMNS:
            self.assertIn(column, analyze_videos.FRAME_HEADERS)

    def test_headers_include_feature2e_event_diagnostics(self):
        for column in FEATURE2E_EVENT_DIAGNOSTIC_COLUMNS:
            self.assertIn(column, analyze_videos.EVENT_HEADERS)

    def test_existing_frame_headers_are_preserved_as_exact_prefix(self):
        previous_headers = [
            "run_id",
            "video_name",
            "actual",
            "frame_number",
            "timestamp",
            "hand_id",
            "frame_confidence",
            "event_confidence",
            "fingertip_to_mouth",
            "approach_speed",
            "avg_approach",
            "approach_std",
            "is_approaching",
            "near_mouth",
            "mouth_contact",
            "peak_mouth_contact",
            "in_mouth_zone_occurred",
            "mouth_open_occurred",
            "peak_mouth_open_ratio",
            "in_mouth_zone",
            "mouth_open",
            "mouth_open_allowed",
            "mouth_open_ratio",
            "nearest_pill_dist",
            "pill_detected",
            "was_near_mouth",
            "dwell_so_far",
            "event_detected",
            "status",
        ]

        self.assertEqual(analyze_videos.FRAME_HEADERS[: len(previous_headers)], previous_headers)
        self.assertEqual(
            analyze_videos.FRAME_HEADERS[len(previous_headers):],
            GEOMETRY_NORMALIZATION_COLUMNS
            + HAND_SHAPE_COLUMNS
            + MOUTH_OCCLUSION_COLUMNS
            + FEATURE2E_FRAME_DIAGNOSTIC_COLUMNS,
        )


if __name__ == "__main__":
    unittest.main()
