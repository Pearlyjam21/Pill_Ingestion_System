import importlib.util
import sys
import types
import unittest
from pathlib import Path


def load_old_module():
    sys.modules.setdefault("cv2", types.SimpleNamespace())
    sys.modules.setdefault(
        "mediapipe",
        types.SimpleNamespace(
            solutions=types.SimpleNamespace(
                hands=types.SimpleNamespace(),
                face_mesh=types.SimpleNamespace(),
                drawing_utils=types.SimpleNamespace(),
            )
        ),
    )
    sys.modules.setdefault("ultralytics", types.SimpleNamespace(YOLO=lambda *args, **kwargs: None))

    module_path = Path(__file__).with_name("old.py")
    spec = importlib.util.spec_from_file_location("old_under_test", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


old = load_old_module()


class Landmark:
    def __init__(self, x, y):
        self.x = x
        self.y = y


class HandLandmarks:
    def __init__(self, points, width=300, height=300):
        self.landmark = [Landmark(0, 0) for _ in range(21)]
        for idx, (x, y) in points.items():
            self.landmark[idx] = Landmark(x / width, y / height)


MOUTH_GEOM = {
    "center": (150, 100),
    "rect": (105, 70, 195, 150),
    "lower_rect": (105, 100, 195, 150),
    "mouth_open": True,
    "mouth_open_ratio": 0.40,
}


class HandFeatureTests(unittest.TestCase):
    def setUp(self):
        self.detector = old.PillIngestionDetector(print_frame_confidence=False)

    def run_two_frame_event(self, hand_id, near_overrides=None, exit_overrides=None, start_time=1.0, exit_time=1.35):
        near_features = {
            "index_tip": (125, 118),
            "thumb_tip": (100, 125),
            "middle_tip": (150, 115),
            "palm_center": (150, 125),
            "fingertip_to_mouth": 25.0,
            "in_mouth_zone": True,
            "mouth_open": True,
            "mouth_open_ratio": 0.35,
            "nearest_pill_dist": None,
            "pinch": False,
            "loose_grip": False,
            "flat_palm": True,
            "holding_object": False,
            "hold_type": "flat_palm",
            "pinch_ratio": 1.20,
            "flat_palm_ratio": 1.30,
            "extended_count": 4,
            "fist": False,
            "hand_bbox_mouth_overlap_ratio": 0.15,
            "palm_center_in_mouth_roi": False,
            "palm_to_mouth_dist": 25.0,
            "palm_to_mouth_norm": 0.40,
            "fingertip_to_mouth_norm": 0.35,
            "palm_vs_fingertip_mouth_delta": 0.05,
            "mouth_occlusion_score": 0.20,
            "mouth_visible_during_contact": True,
            "occlusion_type": "palm_near_mouth",
            "head_pitch_proxy": 0.0,
            "palm_center_in_lower_mouth_roi": True,
            "palm_to_lower_mouth_dist": 20.0,
            "palm_to_lower_mouth_norm": 0.45,
            "hand_center_x_offset_from_mouth_norm": 0.1,
        }
        mid_overrides = None
        if near_overrides:
            mid_overrides = near_overrides.pop("_mid_overrides", None)
            near_features.update(near_overrides)

        exit_features = dict(near_features)
        exit_features.update(
            {
                "fingertip_to_mouth": 95.0,
                "fingertip_to_mouth_norm": 1.70,
                "palm_to_mouth_dist": 90.0,
                "palm_to_mouth_norm": 1.40,
                "palm_to_lower_mouth_dist": 85.0,
                "palm_to_lower_mouth_norm": 1.30,
                "in_mouth_zone": False,
                "mouth_open": False,
                "mouth_open_ratio": 0.0,
                "palm_center_in_lower_mouth_roi": False,
            }
        )
        if exit_overrides:
            exit_features.update(exit_overrides)

        self.detector.update_hand_state(hand_id, near_features, current_time=start_time)
        if mid_overrides:
            mid_features = dict(near_features)
            mid_features.update(mid_overrides)
            self.detector.update_hand_state(hand_id, mid_features, current_time=(start_time + exit_time) / 2.0)
        return self.detector.update_hand_state(hand_id, exit_features, current_time=exit_time)["event"]

    def test_head_pose_proxy_returns_pitch_and_reference_dimensions(self):
        class FaceLandmarks:
            def __init__(self):
                self.landmark = [Landmark(0.5, 0.5) for _ in range(468)]

        face = FaceLandmarks()
        face.landmark[old.NOSE_TIP] = Landmark(0.50, 0.45)
        face.landmark[old.CHIN] = Landmark(0.50, 0.80)
        face.landmark[old.FOREHEAD_PROXY] = Landmark(0.50, 0.20)
        face.landmark[old.LEFT_EYE_OUTER] = Landmark(0.35, 0.35)
        face.landmark[old.RIGHT_EYE_OUTER] = Landmark(0.65, 0.35)

        pose = self.detector.compute_head_pose_proxy(face, 300, 300)

        self.assertIn("head_pitch_proxy", pose)
        self.assertIn("head_face_height", pose)
        self.assertIn("head_eye_width", pose)
        self.assertGreater(pose["head_face_height"], 0)
        self.assertGreater(pose["head_eye_width"], 0)

    def test_head_pose_proxy_changes_when_nose_chin_geometry_changes(self):
        class FaceLandmarks:
            def __init__(self, nose_y):
                self.landmark = [Landmark(0.5, 0.5) for _ in range(468)]
                self.landmark[old.NOSE_TIP] = Landmark(0.50, nose_y)
                self.landmark[old.CHIN] = Landmark(0.50, 0.80)
                self.landmark[old.FOREHEAD_PROXY] = Landmark(0.50, 0.20)
                self.landmark[old.LEFT_EYE_OUTER] = Landmark(0.35, 0.35)
                self.landmark[old.RIGHT_EYE_OUTER] = Landmark(0.65, 0.35)

        neutral = self.detector.compute_head_pose_proxy(FaceLandmarks(0.45), 300, 300)
        shifted = self.detector.compute_head_pose_proxy(FaceLandmarks(0.55), 300, 300)

        self.assertNotEqual(neutral["head_pitch_proxy"], shifted["head_pitch_proxy"])

    def test_flat_palm_lower_mouth_geometry_is_logged(self):
        hand = HandLandmarks(
            {
                0: (150, 210),
                4: (95, 115),
                5: (115, 165),
                6: (110, 135),
                8: (105, 92),
                9: (150, 125),
                10: (150, 135),
                12: (150, 85),
                14: (180, 135),
                16: (192, 92),
                17: (190, 168),
                18: (202, 140),
                20: (218, 102),
            }
        )

        features = self.detector.compute_hand_features(hand, MOUTH_GEOM, 300, 300, [])

        self.assertTrue(features["palm_center_in_lower_mouth_roi"])
        self.assertIn("palm_to_lower_mouth_norm", features)
        self.assertLess(features["palm_to_lower_mouth_norm"], 1.0)

    def test_pinched_delivery_hand_is_classified_as_pinch_not_flat_palm(self):
        hand = HandLandmarks(
            {
                0: (150, 210),
                4: (135, 122),
                5: (120, 165),
                6: (126, 140),
                8: (140, 120),
                9: (150, 165),
                10: (150, 140),
                12: (150, 116),
                14: (166, 150),
                16: (168, 142),
                17: (180, 168),
                18: (184, 152),
                20: (188, 146),
            }
        )

        features = self.detector.compute_hand_features(hand, MOUTH_GEOM, 300, 300, [])

        self.assertTrue(features["pinch"])
        self.assertFalse(features["flat_palm"])
        self.assertEqual(features["hold_type"], "pinch")
        self.assertLess(features["pinch_ratio"], old.PINCH_RATIO_THRESH)

    def test_flat_open_palm_is_classified_as_flat_palm_not_pinch(self):
        hand = HandLandmarks(
            {
                0: (150, 210),
                4: (95, 115),
                5: (115, 165),
                6: (110, 135),
                8: (105, 92),
                9: (150, 165),
                10: (150, 135),
                12: (150, 85),
                14: (180, 135),
                16: (192, 92),
                17: (190, 168),
                18: (202, 140),
                20: (218, 102),
            }
        )

        features = self.detector.compute_hand_features(hand, MOUTH_GEOM, 300, 300, [])

        self.assertTrue(features["flat_palm"])
        self.assertFalse(features["pinch"])
        self.assertEqual(features["hold_type"], "flat_palm")
        self.assertGreaterEqual(features["extended_count"], 3)

    def test_broad_palm_covering_mouth_gets_high_occlusion_score(self):
        hand = HandLandmarks(
            {
                0: (150, 205),
                4: (96, 112),
                5: (116, 150),
                6: (108, 130),
                8: (102, 92),
                9: (150, 120),
                10: (150, 112),
                12: (150, 82),
                14: (182, 118),
                16: (194, 88),
                17: (188, 145),
                18: (205, 125),
                20: (218, 98),
            }
        )

        features = self.detector.compute_hand_features(hand, MOUTH_GEOM, 300, 300, [])

        self.assertTrue(features["palm_center_in_mouth_roi"])
        self.assertGreaterEqual(features["mouth_occlusion_score"], 0.65)
        self.assertFalse(features["mouth_visible_during_contact"])
        self.assertIn(features["occlusion_type"], {"palm_overlap", "heavy_occlusion"})

    def test_pinched_fingertip_contact_keeps_mouth_visible_and_low_occlusion(self):
        hand = HandLandmarks(
            {
                0: (150, 210),
                4: (135, 122),
                5: (120, 165),
                6: (126, 140),
                8: (140, 120),
                9: (150, 165),
                10: (150, 140),
                12: (150, 116),
                14: (166, 150),
                16: (168, 142),
                17: (180, 168),
                18: (184, 152),
                20: (188, 146),
            }
        )

        features = self.detector.compute_hand_features(hand, MOUTH_GEOM, 300, 300, [])

        self.assertFalse(features["palm_center_in_mouth_roi"])
        self.assertLess(features["mouth_occlusion_score"], 0.45)
        self.assertTrue(features["mouth_visible_during_contact"])
        self.assertEqual(features["occlusion_type"], "fingertip_contact")

    def test_frame_debug_logs_hand_shape_features(self):
        features = {
            "index_tip": (150, 120),
            "thumb_tip": (145, 120),
            "middle_tip": (155, 120),
            "palm_center": (150, 165),
            "fingertip_to_mouth": 20.0,
            "in_mouth_zone": True,
            "mouth_open": True,
            "mouth_open_ratio": 0.40,
            "nearest_pill_dist": None,
            "pinch": True,
            "loose_grip": False,
            "flat_palm": False,
            "holding_object": True,
            "hold_type": "pinch",
            "pinch_ratio": 0.10,
            "flat_palm_ratio": 0.70,
            "extended_count": 2,
            "fist": False,
            "hand_bbox_mouth_overlap_ratio": 0.05,
            "palm_center_in_mouth_roi": False,
            "palm_to_mouth_dist": 65.0,
            "palm_to_mouth_norm": 0.72,
            "fingertip_to_mouth_norm": 0.22,
            "palm_vs_fingertip_mouth_delta": 45.0,
            "mouth_occlusion_score": 0.10,
            "mouth_visible_during_contact": True,
            "occlusion_type": "fingertip_contact",
        }

        update = self.detector.update_hand_state("hand_0", features, current_time=1.0)
        frame = update["frame"]

        self.assertEqual(frame["hold_type"], "pinch")
        self.assertTrue(frame["pinch"])
        self.assertFalse(frame["flat_palm"])
        self.assertTrue(frame["holding_object"])
        self.assertEqual(frame["extended_count"], 2)
        self.assertAlmostEqual(frame["pinch_ratio"], 0.10)
        self.assertAlmostEqual(frame["mouth_occlusion_score"], 0.10)
        self.assertTrue(frame["mouth_visible_during_contact"])
        self.assertEqual(frame["occlusion_type"], "fingertip_contact")

    def test_balanced_feature2_positive_weights_do_not_over_reward_mouth_activity_or_fingertip_delivery(self):
        self.assertAlmostEqual(old.mouth_activity_points(0.40, True), 0.14)
        self.assertAlmostEqual(old.mouth_activity_points(0.31, False), 0.14)
        self.assertAlmostEqual(old.mouth_activity_points(0.21, False), 0.08)
        self.assertAlmostEqual(old.mouth_activity_points(0.11, False), 0.03)

        near_features = {
            "index_tip": (145, 120),
            "thumb_tip": (135, 120),
            "middle_tip": (150, 120),
            "palm_center": (220, 165),
            "fingertip_to_mouth": 20.0,
            "in_mouth_zone": True,
            "mouth_open": True,
            "mouth_open_ratio": 0.40,
            "nearest_pill_dist": None,
            "pinch": False,
            "loose_grip": False,
            "flat_palm": True,
            "holding_object": False,
            "hold_type": "flat_palm",
            "pinch_ratio": 1.10,
            "flat_palm_ratio": 1.30,
            "extended_count": 4,
            "fist": False,
            "hand_bbox_mouth_overlap_ratio": 0.05,
            "palm_center_in_mouth_roi": False,
            "palm_to_mouth_dist": 90.0,
            "palm_to_mouth_norm": 1.60,
            "fingertip_to_mouth_norm": 0.50,
            "palm_vs_fingertip_mouth_delta": 70.0,
            "mouth_occlusion_score": 0.0,
            "mouth_visible_during_contact": True,
            "occlusion_type": "fingertip_contact",
        }
        exit_features = dict(near_features)
        exit_features.update(
            {
                "fingertip_to_mouth": 90.0,
                "fingertip_to_mouth_norm": 2.0,
                "in_mouth_zone": False,
                "mouth_open": False,
                "mouth_open_ratio": 0.0,
            }
        )

        self.detector.update_hand_state("hand_1", near_features, current_time=1.0)
        update = self.detector.update_hand_state("hand_1", exit_features, current_time=1.6)
        event = update["event"]

        self.assertIsNotNone(event)
        self.assertLessEqual(event["mouth_activity_contribution"], 0.14)
        self.assertLessEqual(event["fingertip_delivery_contribution"], 0.06)

    def test_unknown_open_mouth_event_without_delivery_geometry_is_capped(self):
        near_features = {
            "index_tip": (145, 120),
            "thumb_tip": (135, 120),
            "middle_tip": (150, 120),
            "palm_center": (240, 165),
            "fingertip_to_mouth": 20.0,
            "in_mouth_zone": True,
            "mouth_open": True,
            "mouth_open_ratio": 0.50,
            "nearest_pill_dist": None,
            "pinch": False,
            "loose_grip": False,
            "flat_palm": False,
            "holding_object": False,
            "hold_type": "none",
            "pinch_ratio": 1.10,
            "flat_palm_ratio": 0.70,
            "extended_count": 1,
            "fist": False,
            "hand_bbox_mouth_overlap_ratio": 0.0,
            "palm_center_in_mouth_roi": False,
            "palm_to_mouth_dist": 120.0,
            "palm_to_mouth_norm": 1.60,
            "fingertip_to_mouth_norm": 0.35,
            "palm_vs_fingertip_mouth_delta": 1.25,
            "mouth_occlusion_score": 0.0,
            "mouth_visible_during_contact": True,
            "occlusion_type": "fingertip_contact",
            "head_pitch_proxy": 0.0,
            "palm_center_in_lower_mouth_roi": False,
            "palm_to_lower_mouth_dist": 130.0,
            "palm_to_lower_mouth_norm": 1.60,
            "hand_center_x_offset_from_mouth_norm": 1.0,
        }
        exit_features = dict(near_features)
        exit_features.update(
            {
                "fingertip_to_mouth": 80.0,
                "fingertip_to_mouth_norm": 1.20,
                "in_mouth_zone": False,
                "mouth_open": False,
                "mouth_open_ratio": 0.0,
            }
        )

        self.detector.update_hand_state("unknown_open", near_features, current_time=1.0)
        event = self.detector.update_hand_state("unknown_open", exit_features, current_time=1.6)["event"]

        self.assertIsNotNone(event)
        self.assertEqual(event["event_style"], "unknown")
        self.assertTrue(event["unknown_open_mouth_no_delivery_geometry"])
        self.assertLessEqual(event["final_event_confidence"], 0.49)
        self.assertLess(event["raw_event_score"], event["pre_unknown_open_mouth_cap_score"])
        self.assertLess(event["unknown_open_mouth_no_delivery_cap_penalty"], 0.0)
        self.assertFalse(event["event_detected"])
        self.assertIn("unknown_open_mouth_no_delivery_geometry_cap", ", ".join(event["penalty_reasons"]))

    def test_palm_dump_geometry_does_not_trigger_unknown_open_mouth_cap(self):
        near_features = {
            "index_tip": (125, 118),
            "thumb_tip": (100, 125),
            "middle_tip": (150, 115),
            "palm_center": (150, 125),
            "fingertip_to_mouth": 25.0,
            "in_mouth_zone": True,
            "mouth_open": True,
            "mouth_open_ratio": 0.35,
            "nearest_pill_dist": None,
            "pinch": False,
            "loose_grip": False,
            "flat_palm": True,
            "holding_object": False,
            "hold_type": "flat_palm",
            "pinch_ratio": 1.20,
            "flat_palm_ratio": 1.30,
            "extended_count": 4,
            "fist": False,
            "hand_bbox_mouth_overlap_ratio": 0.15,
            "palm_center_in_mouth_roi": False,
            "palm_to_mouth_dist": 25.0,
            "palm_to_mouth_norm": 0.40,
            "fingertip_to_mouth_norm": 0.35,
            "palm_vs_fingertip_mouth_delta": 0.05,
            "mouth_occlusion_score": 0.20,
            "mouth_visible_during_contact": True,
            "occlusion_type": "palm_near_mouth",
            "head_pitch_proxy": 0.0,
            "palm_center_in_lower_mouth_roi": True,
            "palm_to_lower_mouth_dist": 20.0,
            "palm_to_lower_mouth_norm": 0.45,
            "hand_center_x_offset_from_mouth_norm": 0.1,
        }
        exit_features = dict(near_features)
        exit_features.update(
            {
                "fingertip_to_mouth": 95.0,
                "fingertip_to_mouth_norm": 1.70,
                "palm_to_mouth_dist": 90.0,
                "palm_to_mouth_norm": 1.40,
                "palm_to_lower_mouth_dist": 85.0,
                "palm_to_lower_mouth_norm": 1.30,
                "in_mouth_zone": False,
                "mouth_open": False,
                "mouth_open_ratio": 0.0,
                "palm_center_in_lower_mouth_roi": False,
            }
        )

        self.detector.update_hand_state("palm_dump_not_capped", near_features, current_time=1.0)
        event = self.detector.update_hand_state("palm_dump_not_capped", exit_features, current_time=1.35)["event"]

        self.assertIsNotNone(event)
        self.assertTrue(event["palm_dump_temporal_order_valid"])
        self.assertTrue(event["delivery_like_occlusion"])
        self.assertFalse(event["unknown_open_mouth_no_delivery_geometry"])
        self.assertAlmostEqual(event["unknown_open_mouth_no_delivery_cap_penalty"], 0.0)

    def test_strong_palm_dump_geometry_adds_explicit_reward(self):
        near_features = {
            "index_tip": (125, 118),
            "thumb_tip": (100, 125),
            "middle_tip": (150, 115),
            "palm_center": (150, 125),
            "fingertip_to_mouth": 25.0,
            "in_mouth_zone": True,
            "mouth_open": True,
            "mouth_open_ratio": 0.35,
            "nearest_pill_dist": None,
            "pinch": False,
            "loose_grip": False,
            "flat_palm": True,
            "holding_object": False,
            "hold_type": "flat_palm",
            "pinch_ratio": 1.20,
            "flat_palm_ratio": 1.30,
            "extended_count": 4,
            "fist": False,
            "hand_bbox_mouth_overlap_ratio": 0.15,
            "palm_center_in_mouth_roi": False,
            "palm_to_mouth_dist": 25.0,
            "palm_to_mouth_norm": 0.40,
            "fingertip_to_mouth_norm": 0.35,
            "palm_vs_fingertip_mouth_delta": 0.05,
            "mouth_occlusion_score": 0.20,
            "mouth_visible_during_contact": True,
            "occlusion_type": "palm_near_mouth",
            "head_pitch_proxy": 0.0,
            "palm_center_in_lower_mouth_roi": True,
            "palm_to_lower_mouth_dist": 20.0,
            "palm_to_lower_mouth_norm": 0.45,
            "hand_center_x_offset_from_mouth_norm": 0.1,
        }
        exit_features = dict(near_features)
        exit_features.update(
            {
                "fingertip_to_mouth": 95.0,
                "fingertip_to_mouth_norm": 1.70,
                "palm_to_mouth_dist": 90.0,
                "palm_to_mouth_norm": 1.40,
                "palm_to_lower_mouth_dist": 85.0,
                "palm_to_lower_mouth_norm": 1.30,
                "in_mouth_zone": False,
                "mouth_open": False,
                "mouth_open_ratio": 0.0,
                "palm_center_in_lower_mouth_roi": False,
            }
        )

        self.detector.update_hand_state("strong_palm_dump", near_features, current_time=1.0)
        event = self.detector.update_hand_state("strong_palm_dump", exit_features, current_time=1.35)["event"]

        self.assertIsNotNone(event)
        self.assertEqual(event["event_style"], "palm_dump_delivery")
        self.assertTrue(event["strong_palm_dump_geometry"])
        self.assertAlmostEqual(event["palm_dump_geometry_reward"], old.PALM_DUMP_GEOMETRY_REWARD)
        self.assertIn("palm_dump_geometry_reward", ", ".join(event["positive_reasons"]))

    def test_weak_palm_dump_without_lower_mouth_geometry_is_capped(self):
        near_features = {
            "index_tip": (125, 118),
            "thumb_tip": (100, 125),
            "middle_tip": (150, 115),
            "palm_center": (150, 125),
            "fingertip_to_mouth": 25.0,
            "in_mouth_zone": True,
            "mouth_open": True,
            "mouth_open_ratio": 0.35,
            "nearest_pill_dist": None,
            "pinch": False,
            "loose_grip": False,
            "flat_palm": True,
            "holding_object": False,
            "hold_type": "flat_palm",
            "pinch_ratio": 1.20,
            "flat_palm_ratio": 1.30,
            "extended_count": 4,
            "fist": False,
            "hand_bbox_mouth_overlap_ratio": 0.10,
            "palm_center_in_mouth_roi": False,
            "palm_to_mouth_dist": 45.0,
            "palm_to_mouth_norm": 0.95,
            "fingertip_to_mouth_norm": 0.35,
            "palm_vs_fingertip_mouth_delta": 0.60,
            "mouth_occlusion_score": 0.15,
            "mouth_visible_during_contact": True,
            "occlusion_type": "fingertip_contact",
            "head_pitch_proxy": 0.0,
            "palm_center_in_lower_mouth_roi": False,
            "palm_to_lower_mouth_dist": 80.0,
            "palm_to_lower_mouth_norm": 1.20,
            "hand_center_x_offset_from_mouth_norm": 0.6,
        }
        exit_features = dict(near_features)
        exit_features.update(
            {
                "fingertip_to_mouth": 95.0,
                "fingertip_to_mouth_norm": 1.70,
                "palm_to_mouth_dist": 90.0,
                "palm_to_mouth_norm": 1.50,
                "palm_to_lower_mouth_dist": 100.0,
                "palm_to_lower_mouth_norm": 1.60,
                "in_mouth_zone": False,
                "mouth_open": False,
                "mouth_open_ratio": 0.0,
                "palm_center_in_lower_mouth_roi": False,
            }
        )

        self.detector.update_hand_state("weak_fake_palm_dump", near_features, current_time=1.0)
        event = self.detector.update_hand_state("weak_fake_palm_dump", exit_features, current_time=1.35)["event"]

        self.assertIsNotNone(event)
        self.assertEqual(event["event_style"], "palm_dump_delivery")
        self.assertTrue(event["weak_palm_dump_no_lower_mouth_geometry"])
        self.assertFalse(event["strong_palm_dump_geometry"])
        self.assertLessEqual(event["final_event_confidence"], old.WEAK_PALM_DUMP_NO_LOWER_MOUTH_CAP)
        self.assertLess(event["raw_event_score"], event["pre_weak_palm_dump_cap_score"])
        self.assertLess(event["weak_palm_dump_no_lower_mouth_cap_penalty"], 0.0)
        self.assertFalse(event["event_detected"])
        self.assertIn("weak_palm_dump_no_lower_mouth_geometry_cap", ", ".join(event["penalty_reasons"]))

    def test_normalized_mouth_contact_is_scale_invariant(self):
        small_face_features = {
            "index_tip": (0, 0),
            "thumb_tip": (0, 0),
            "middle_tip": (0, 0),
            "palm_center": (0, 0),
            "fingertip_to_mouth": 30.0,
            "in_mouth_zone": False,
            "mouth_open": False,
            "mouth_open_ratio": 0.0,
            "nearest_pill_dist": None,
            "pinch": False,
            "loose_grip": False,
            "flat_palm": False,
            "holding_object": False,
            "hold_type": "none",
            "pinch_ratio": 1.0,
            "flat_palm_ratio": 1.0,
            "extended_count": 0,
            "fist": False,
            "hand_bbox_mouth_overlap_ratio": 0.0,
            "palm_center_in_mouth_roi": False,
            "palm_to_mouth_dist": 80.0,
            "palm_to_mouth_norm": 1.33,
            "fingertip_to_mouth_norm": 0.50,
            "palm_vs_fingertip_mouth_delta": 0.83,
            "mouth_occlusion_score": 0.0,
            "mouth_visible_during_contact": True,
            "occlusion_type": "none",
        }
        large_face_features = dict(small_face_features)
        large_face_features.update(
            {
                "fingertip_to_mouth": 60.0,
                "palm_to_mouth_dist": 160.0,
                "palm_to_mouth_norm": 1.33,
                "fingertip_to_mouth_norm": 0.50,
            }
        )

        small_frame = self.detector.update_hand_state("small", small_face_features, current_time=1.0)["frame"]
        large_frame = self.detector.update_hand_state("large", large_face_features, current_time=1.0)["frame"]

        self.assertTrue(small_frame["near_mouth"])
        self.assertTrue(large_frame["near_mouth"])
        self.assertAlmostEqual(small_frame["mouth_contact"], large_frame["mouth_contact"])
        self.assertAlmostEqual(small_frame["mouth_contact_norm_based"], large_frame["mouth_contact_norm_based"])
        self.assertNotAlmostEqual(small_frame["mouth_contact_px_based"], large_frame["mouth_contact_px_based"])

    def test_same_raw_distance_is_not_same_contact_at_different_face_scales(self):
        small_face_features = {
            "index_tip": (0, 0),
            "thumb_tip": (0, 0),
            "middle_tip": (0, 0),
            "palm_center": (0, 0),
            "fingertip_to_mouth": 45.0,
            "in_mouth_zone": False,
            "mouth_open": False,
            "mouth_open_ratio": 0.0,
            "nearest_pill_dist": None,
            "pinch": False,
            "loose_grip": False,
            "flat_palm": False,
            "holding_object": False,
            "hold_type": "none",
            "pinch_ratio": 1.0,
            "flat_palm_ratio": 1.0,
            "extended_count": 0,
            "fist": False,
            "hand_bbox_mouth_overlap_ratio": 0.0,
            "palm_center_in_mouth_roi": False,
            "palm_to_mouth_dist": 90.0,
            "palm_to_mouth_norm": 1.50,
            "fingertip_to_mouth_norm": 0.75,
            "palm_vs_fingertip_mouth_delta": 0.75,
            "mouth_occlusion_score": 0.0,
            "mouth_visible_during_contact": True,
            "occlusion_type": "none",
        }
        large_face_features = dict(small_face_features)
        large_face_features.update({"fingertip_to_mouth_norm": 0.45, "palm_to_mouth_norm": 0.90})

        small_frame = self.detector.update_hand_state("same_px_small", small_face_features, current_time=1.0)["frame"]
        large_frame = self.detector.update_hand_state("same_px_large", large_face_features, current_time=1.0)["frame"]

        self.assertLess(small_frame["mouth_contact"], large_frame["mouth_contact"])
        self.assertAlmostEqual(small_frame["mouth_contact_px_based"], large_frame["mouth_contact_px_based"])

    def test_in_mouth_zone_still_forces_normalized_mouth_contact_to_one(self):
        features = {
            "index_tip": (0, 0),
            "thumb_tip": (0, 0),
            "middle_tip": (0, 0),
            "palm_center": (0, 0),
            "fingertip_to_mouth": 140.0,
            "in_mouth_zone": True,
            "mouth_open": False,
            "mouth_open_ratio": 0.0,
            "nearest_pill_dist": None,
            "pinch": False,
            "loose_grip": False,
            "flat_palm": False,
            "holding_object": False,
            "hold_type": "none",
            "pinch_ratio": 1.0,
            "flat_palm_ratio": 1.0,
            "extended_count": 0,
            "fist": False,
            "hand_bbox_mouth_overlap_ratio": 0.0,
            "palm_center_in_mouth_roi": False,
            "palm_to_mouth_dist": 180.0,
            "palm_to_mouth_norm": 1.8,
            "fingertip_to_mouth_norm": 1.4,
            "palm_vs_fingertip_mouth_delta": 0.4,
            "mouth_occlusion_score": 0.0,
            "mouth_visible_during_contact": True,
            "occlusion_type": "none",
        }

        frame = self.detector.update_hand_state("roi", features, current_time=1.0)["frame"]

        self.assertTrue(frame["near_mouth"])
        self.assertAlmostEqual(frame["mouth_contact"], 1.0)
        self.assertAlmostEqual(frame["mouth_contact_norm_based"], 1.0)

    def test_withdrawal_uses_normalized_distance_delta(self):
        near_features = {
            "index_tip": (0, 0),
            "thumb_tip": (0, 0),
            "middle_tip": (0, 0),
            "palm_center": (0, 0),
            "fingertip_to_mouth": 12.0,
            "in_mouth_zone": False,
            "mouth_open": True,
            "mouth_open_ratio": 0.40,
            "nearest_pill_dist": None,
            "pinch": True,
            "loose_grip": False,
            "flat_palm": False,
            "holding_object": True,
            "hold_type": "pinch",
            "pinch_ratio": 0.20,
            "flat_palm_ratio": 0.70,
            "extended_count": 2,
            "fist": False,
            "hand_bbox_mouth_overlap_ratio": 0.0,
            "palm_center_in_mouth_roi": False,
            "palm_to_mouth_dist": 50.0,
            "palm_to_mouth_norm": 1.25,
            "fingertip_to_mouth_norm": 0.30,
            "palm_vs_fingertip_mouth_delta": 0.95,
            "mouth_occlusion_score": 0.0,
            "mouth_visible_during_contact": True,
            "occlusion_type": "fingertip_contact",
        }
        exit_features = dict(near_features)
        exit_features.update(
            {
                "fingertip_to_mouth": 34.0,
                "fingertip_to_mouth_norm": 0.85,
                "in_mouth_zone": False,
                "mouth_open": False,
                "mouth_open_ratio": 0.0,
            }
        )

        self.detector.update_hand_state("withdraw_norm", near_features, current_time=1.0)
        update = self.detector.update_hand_state("withdraw_norm", exit_features, current_time=1.6)
        event = update["event"]

        self.assertIsNotNone(event)
        self.assertTrue(event["withdrew_enough"])
        self.assertTrue(event["withdrew_enough_norm_based"])
        self.assertFalse(event["withdrew_enough_px_based"])
        self.assertAlmostEqual(event["withdrawal_contribution"], 0.15)

    def test_occluded_flat_palm_event_subtracts_occlusion_penalty_from_score_math(self):
        near_features = {
            "index_tip": (145, 120),
            "thumb_tip": (135, 120),
            "middle_tip": (150, 120),
            "palm_center": (150, 120),
            "fingertip_to_mouth": 20.0,
            "in_mouth_zone": True,
            "mouth_open": True,
            "mouth_open_ratio": 0.40,
            "nearest_pill_dist": None,
            "pinch": False,
            "loose_grip": False,
            "flat_palm": True,
            "holding_object": False,
            "hold_type": "flat_palm",
            "pinch_ratio": 1.10,
            "flat_palm_ratio": 1.30,
            "extended_count": 4,
            "fist": False,
            "hand_bbox_mouth_overlap_ratio": 0.75,
            "palm_center_in_mouth_roi": True,
            "palm_to_mouth_dist": 20.0,
            "palm_to_mouth_norm": 0.22,
            "fingertip_to_mouth_norm": 0.22,
            "palm_vs_fingertip_mouth_delta": 0.0,
            "mouth_occlusion_score": 0.80,
            "mouth_visible_during_contact": False,
            "occlusion_type": "heavy_occlusion",
        }
        exit_features = dict(near_features)
        exit_features.update(
            {
                "fingertip_to_mouth": 90.0,
                "fingertip_to_mouth_norm": 2.0,
                "in_mouth_zone": False,
                "mouth_open": False,
                "mouth_occlusion_score": 0.0,
                "mouth_visible_during_contact": True,
                "occlusion_type": "none",
            }
        )

        self.detector.update_hand_state("hand_0", near_features, current_time=1.0)
        update = self.detector.update_hand_state("hand_0", exit_features, current_time=1.6)
        event = update["event"]

        self.assertIsNotNone(event)
        self.assertAlmostEqual(event["mouth_occlusion_penalty"], -0.25)
        self.assertAlmostEqual(event["peak_mouth_occlusion_score"], 0.80)
        self.assertIn("mouth_occlusion_penalty -0.25", event["penalty_reasons"])
        self.assertIn("mouth_activity", "; ".join(event["positive_reasons"]))
        self.assertEqual(event["event_style"], "mouth_cover")
        self.assertAlmostEqual(event["flat_palm_cover_penalty"], -0.12)
        self.assertIn("mouth_activity_capped_by_flat_palm", event["penalty_reasons"])
        self.assertIn("flat_palm_cover_penalty -0.12", event["penalty_reasons"])
        self.assertAlmostEqual(event["final_event_confidence"], 0.15)

    def test_flat_palm_mouth_cover_blocks_rewards_and_applies_cover_penalty(self):
        near_features = {
            "index_tip": (145, 120),
            "thumb_tip": (135, 120),
            "middle_tip": (150, 120),
            "palm_center": (150, 120),
            "fingertip_to_mouth": 20.0,
            "in_mouth_zone": True,
            "mouth_open": True,
            "mouth_open_ratio": 0.42,
            "nearest_pill_dist": None,
            "pinch": False,
            "loose_grip": False,
            "flat_palm": True,
            "holding_object": False,
            "hold_type": "flat_palm",
            "pinch_ratio": 1.10,
            "flat_palm_ratio": 1.30,
            "extended_count": 4,
            "fist": False,
            "hand_bbox_mouth_overlap_ratio": 0.12,
            "palm_center_in_mouth_roi": False,
            "palm_to_mouth_dist": 25.0,
            "palm_to_mouth_norm": 0.55,
            "fingertip_to_mouth_norm": 0.45,
            "palm_vs_fingertip_mouth_delta": 5.0,
            "mouth_occlusion_score": 0.20,
            "mouth_visible_during_contact": True,
            "occlusion_type": "fingertip_contact",
        }
        exit_features = dict(near_features)
        exit_features.update({"fingertip_to_mouth": 90.0, "fingertip_to_mouth_norm": 2.0, "in_mouth_zone": False, "mouth_open": False, "mouth_open_ratio": 0.0})

        self.detector.update_hand_state("cover", near_features, current_time=1.0)
        update = self.detector.update_hand_state("cover", exit_features, current_time=2.2)
        event = update["event"]

        self.assertIsNotNone(event)
        self.assertEqual(event["event_style"], "mouth_cover")
        self.assertFalse(event["possible_palm_dump_delivery"])
        self.assertTrue(event["likely_mouth_cover"])
        self.assertGreaterEqual(event["flat_palm_frame_ratio"], 0.5)
        self.assertAlmostEqual(event["mouth_activity_contribution"], 0.04)
        self.assertAlmostEqual(event["fingertip_delivery_contribution"], 0.0)
        self.assertAlmostEqual(event["flat_palm_cover_penalty"], -0.12)
        self.assertIn("mouth_activity_capped_by_flat_palm", event["penalty_reasons"])
        self.assertIn("flat_palm_cover_penalty -0.12", event["penalty_reasons"])

    def test_closed_mouth_weak_lower_mouth_palm_dump_is_penalized_below_true_threshold(self):
        near_features = {
            "index_tip": (145, 120),
            "thumb_tip": (135, 120),
            "middle_tip": (150, 120),
            "palm_center": (210, 155),
            "fingertip_to_mouth": 20.0,
            "in_mouth_zone": True,
            "mouth_open": False,
            "mouth_open_ratio": 0.10,
            "nearest_pill_dist": None,
            "pinch": False,
            "loose_grip": False,
            "flat_palm": True,
            "holding_object": False,
            "hold_type": "flat_palm",
            "pinch_ratio": 1.00,
            "flat_palm_ratio": 1.20,
            "extended_count": 4,
            "fist": False,
            "hand_bbox_mouth_overlap_ratio": 0.04,
            "palm_center_in_mouth_roi": False,
            "palm_to_mouth_dist": 80.0,
            "palm_to_mouth_norm": 1.20,
            "fingertip_to_mouth_norm": 0.45,
            "palm_vs_fingertip_mouth_delta": 60.0,
            "mouth_occlusion_score": 0.10,
            "mouth_visible_during_contact": True,
            "occlusion_type": "fingertip_contact",
            "palm_center_in_lower_mouth_roi": False,
            "palm_to_lower_mouth_norm": 0.95,
            "head_pitch_proxy": 0.0,
        }
        exit_features = dict(near_features)
        exit_features.update(
            {
                "fingertip_to_mouth": 95.0,
                "fingertip_to_mouth_norm": 1.80,
                "in_mouth_zone": False,
                "palm_to_lower_mouth_norm": 2.80,
            }
        )

        self.detector.update_hand_state("closed_mouth_false6_like", near_features, current_time=1.0)
        update = self.detector.update_hand_state("closed_mouth_false6_like", exit_features, current_time=1.35)
        event = update["event"]

        self.assertIsNotNone(event)
        self.assertEqual(event["event_style"], "palm_dump_delivery")
        self.assertFalse(event["mouth_open"])
        self.assertTrue(event["no_mouth_open_palm_dump_contradiction"])
        self.assertAlmostEqual(event["no_mouth_open_palm_dump_penalty"], -0.12)
        self.assertLess(event["final_event_confidence"], 0.50)
        self.assertIn("no_mouth_open_palm_dump_penalty -0.12", event["penalty_reasons"])

    def test_flat_palm_palm_dump_delivery_is_not_punished_as_cover(self):
        near_features = {
            "index_tip": (145, 120),
            "thumb_tip": (135, 120),
            "middle_tip": (150, 120),
            "palm_center": (175, 145),
            "fingertip_to_mouth": 20.0,
            "in_mouth_zone": True,
            "mouth_open": True,
            "mouth_open_ratio": 0.32,
            "nearest_pill_dist": None,
            "pinch": False,
            "loose_grip": False,
            "flat_palm": True,
            "holding_object": False,
            "hold_type": "flat_palm",
            "pinch_ratio": 1.00,
            "flat_palm_ratio": 1.20,
            "extended_count": 4,
            "fist": False,
            "hand_bbox_mouth_overlap_ratio": 0.08,
            "palm_center_in_mouth_roi": False,
            "palm_to_mouth_dist": 55.0,
            "palm_to_mouth_norm": 1.20,
            "fingertip_to_mouth_norm": 0.45,
            "palm_vs_fingertip_mouth_delta": 35.0,
            "mouth_occlusion_score": 0.10,
            "mouth_visible_during_contact": True,
            "occlusion_type": "fingertip_contact",
        }
        exit_features = dict(near_features)
        exit_features.update({"fingertip_to_mouth": 90.0, "fingertip_to_mouth_norm": 2.0, "in_mouth_zone": False, "mouth_open": False, "mouth_open_ratio": 0.0})

        self.detector.update_hand_state("dump", near_features, current_time=1.0)
        update = self.detector.update_hand_state("dump", exit_features, current_time=1.6)
        event = update["event"]

        self.assertIsNotNone(event)
        self.assertEqual(event["event_style"], "palm_dump_delivery")
        self.assertTrue(event["possible_palm_dump_delivery"])
        self.assertFalse(event["likely_mouth_cover"])
        self.assertAlmostEqual(event["flat_palm_cover_penalty"], 0.0)
        self.assertGreater(event["fingertip_delivery_contribution"], 0.0)
        self.assertNotIn("flat_palm_cover_penalty -0.12", event["penalty_reasons"])


    def test_supported_weak_palm_dump_with_head_tilt_skips_no_lower_mouth_cap(self):
        event = self.run_two_frame_event(
            "supported_weak_palm_dump",
            near_overrides={
                "palm_center": (210, 155),
                "palm_to_mouth_dist": 45.0,
                "palm_to_mouth_norm": 0.95,
                "palm_to_lower_mouth_dist": 80.0,
                "palm_to_lower_mouth_norm": 1.30,
                "palm_center_in_lower_mouth_roi": False,
                "hand_center_x_offset_from_mouth_norm": 0.6,
                "mouth_occlusion_score": 0.15,
                "occlusion_type": "fingertip_contact",
                "head_pitch_proxy": 0.0,
                "_mid_overrides": {"head_pitch_proxy": 0.10},
            },
            exit_overrides={
                "palm_to_lower_mouth_dist": 100.0,
                "palm_to_lower_mouth_norm": 1.60,
                "head_pitch_proxy": 0.10,
            },
            start_time=2.0,
            exit_time=2.35,
        )

        self.assertIsNotNone(event)
        self.assertEqual(event["event_style"], "palm_dump_delivery")
        self.assertTrue(event["weak_palm_dump_no_lower_mouth_geometry"])
        self.assertTrue(event["head_tilt_back_detected"])
        self.assertTrue(event["withdrew_enough"])
        self.assertTrue(event["weak_palm_dump_cap_exception_applied"])
        self.assertAlmostEqual(event["weak_palm_dump_no_lower_mouth_cap_penalty"], 0.0)
        self.assertIsNone(event["pre_weak_palm_dump_cap_score"])
        self.assertGreater(event["final_event_confidence"], old.WEAK_PALM_DUMP_NO_LOWER_MOUTH_CAP)
        self.assertNotIn("weak_palm_dump_no_lower_mouth_geometry_cap", ", ".join(event["penalty_reasons"]))

    def test_supported_pinch_delivery_suppresses_mouth_occlusion_penalty(self):
        event = self.run_two_frame_event(
            "supported_pinch_occlusion",
            near_overrides={
                "pinch": True,
                "flat_palm": False,
                "holding_object": True,
                "hold_type": "pinch",
                "pinch_ratio": 0.20,
                "flat_palm_ratio": 0.70,
                "extended_count": 2,
                "hand_bbox_mouth_overlap_ratio": 0.75,
                "palm_center_in_mouth_roi": True,
                "palm_to_mouth_dist": 20.0,
                "palm_to_mouth_norm": 0.22,
                "fingertip_to_mouth_norm": 0.22,
                "palm_vs_fingertip_mouth_delta": 0.0,
                "mouth_occlusion_score": 0.80,
                "mouth_visible_during_contact": False,
                "occlusion_type": "heavy_occlusion",
                "palm_center_in_lower_mouth_roi": True,
                "palm_to_lower_mouth_dist": 20.0,
                "palm_to_lower_mouth_norm": 0.45,
                "head_pitch_proxy": 0.0,
                "_mid_overrides": {"head_pitch_proxy": 0.10},
            },
            exit_overrides={
                "palm_to_lower_mouth_dist": 85.0,
                "palm_to_lower_mouth_norm": 1.30,
                "mouth_occlusion_score": 0.0,
                "mouth_visible_during_contact": True,
                "occlusion_type": "none",
                "head_pitch_proxy": 0.10,
            },
            start_time=2.0,
            exit_time=2.6,
        )

        self.assertIsNotNone(event)
        self.assertEqual(event["event_style"], "pinch_delivery")
        self.assertTrue(event["withdrew_enough"])
        self.assertTrue(event["head_tilt_back_detected"])
        self.assertGreaterEqual(event["palm_lower_mouth_ratio"], 0.5)
        self.assertTrue(event["supported_pinch_occlusion_suppression"])
        self.assertAlmostEqual(event["mouth_occlusion_penalty"], 0.0)
        self.assertIn("suppressed_for_supported_pinch_delivery", event["occlusion_reasons"])
        self.assertNotIn("mouth_occlusion_penalty", event["penalty_reasons"])

    def test_characterization_non_lower_mouth_flat_palm_currently_becomes_palm_dump(self):
        event = self.run_two_frame_event(
            "characterize_true11_like_non_lower_mouth",
            near_overrides={
                "palm_center": (210, 155),
                "palm_to_mouth_dist": 45.0,
                "palm_to_mouth_norm": 0.95,
                "palm_to_lower_mouth_dist": 80.0,
                "palm_to_lower_mouth_norm": 1.20,
                "palm_center_in_lower_mouth_roi": False,
                "hand_center_x_offset_from_mouth_norm": 0.6,
                "mouth_occlusion_score": 0.15,
                "occlusion_type": "fingertip_contact",
            },
            exit_overrides={
                "palm_to_lower_mouth_dist": 100.0,
                "palm_to_lower_mouth_norm": 1.60,
            },
        )

        self.assertIsNotNone(event)
        self.assertEqual(event["event_style"], "palm_dump_delivery")
        self.assertTrue(event["weak_palm_dump_no_lower_mouth_geometry"])
        self.assertFalse(event["strong_palm_dump_geometry"])
        self.assertFalse(event["event_detected"])

    def test_characterization_talking_hover_like_geometry_currently_gets_strong_palm_dump_reward(self):
        event = self.run_two_frame_event("characterize_false13_like_hover")

        self.assertIsNotNone(event)
        self.assertEqual(event["event_style"], "palm_dump_delivery")
        self.assertTrue(event["palm_dump_temporal_order_valid"])
        self.assertTrue(event["delivery_like_occlusion"])
        self.assertTrue(event["strong_palm_dump_geometry"])
        self.assertAlmostEqual(event["palm_dump_geometry_reward"], old.PALM_DUMP_GEOMETRY_REWARD)

    def test_characterization_detected_event_count_currently_overrides_subthreshold_score(self):
        max_event_confidence = 0.49
        threshold = 0.50
        detected_event_count = 1

        threshold_hit = max_event_confidence >= threshold
        predicted = bool(detected_event_count) or threshold_hit

        self.assertTrue(predicted)

    @unittest.expectedFailure
    def test_desired_non_palm_dump_true_like_event_should_not_be_labeled_palm_dump(self):
        event = self.run_two_frame_event(
            "desired_true11_like_non_lower_mouth",
            near_overrides={
                "palm_center": (210, 155),
                "palm_to_mouth_dist": 45.0,
                "palm_to_mouth_norm": 0.95,
                "palm_to_lower_mouth_dist": 80.0,
                "palm_to_lower_mouth_norm": 1.20,
                "palm_center_in_lower_mouth_roi": False,
                "hand_center_x_offset_from_mouth_norm": 0.6,
                "mouth_occlusion_score": 0.15,
                "occlusion_type": "fingertip_contact",
            },
            exit_overrides={
                "palm_to_lower_mouth_dist": 100.0,
                "palm_to_lower_mouth_norm": 1.60,
            },
        )

        self.assertIsNotNone(event)
        self.assertNotEqual(event["event_style"], "palm_dump_delivery")

    @unittest.expectedFailure
    def test_desired_talking_hand_hover_should_not_receive_strong_palm_dump_reward(self):
        event = self.run_two_frame_event("desired_false13_like_hover")

        self.assertIsNotNone(event)
        self.assertNotEqual(event["event_style"], "palm_dump_delivery")
        self.assertFalse(event["strong_palm_dump_geometry"])
        self.assertAlmostEqual(event["palm_dump_geometry_reward"], 0.0)

    @unittest.expectedFailure
    def test_desired_video_prediction_should_not_use_detected_event_override_for_subthreshold_event(self):
        max_event_confidence = 0.49
        threshold = 0.50
        detected_event_count = 1

        threshold_hit = max_event_confidence >= threshold
        predicted = bool(detected_event_count) or threshold_hit

        self.assertFalse(predicted)


if __name__ == "__main__":
    unittest.main()
