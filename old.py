#line 607 line592
import cv2
import time
import math
import numpy as np
import mediapipe as mp
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from event_style import EventStyleAggregate, classify_event_style
from ultralytics import YOLO

# =========================================================
# Configuration
# =========================================================
CAMERA_INDEX = 0
MAX_HANDS = 2

# Mouth ROI scaling
MOUTH_ZONE_SCALE_X = 1.8
MOUTH_ZONE_SCALE_Y = 2.0

# Distance / timing thresholds
MOUTH_NEAR_DISTANCE_PX = 60
MOUTH_NEAR_DISTANCE_NORM = 0.75
APPROACH_SPEED_THRESHOLD = 4.0
APPROACH_SPEED_THRESHOLD_NORM = 0.05
AT_MOUTH_MIN_DURATION = 0.25
AT_MOUTH_MAX_DURATION = 1.5
LONG_DWELL_PENALTY_THRESHOLD = 2.0
WITHDRAW_DISTANCE_DELTA = 25
WITHDRAW_DISTANCE_DELTA_NORM = 0.30
ERRATIC_APPROACH_STD_NORM = 0.18
EVENT_COOLDOWN = 1.5

YOLO_PILL_DETECTION_ENABLED = False

# Pill detection tuning
PILL_CONFIDENCE_THRESHOLD = 0.69
PILL_NEAR_HAND_DIST = 60
PILL_PERSIST_FRAMES = 8
PILL_LOSS_FRAMES = 8
# Rolling window removed; use instant confidence values
# ROLLING_WINDOW_SECONDS = 5.0
# FAST_DECAY_WINDOW_SECONDS = 1.0
# Grip thresholds
PINCH_RATIO_THRESH = 0.38
LOOSE_GRIP_RATIO_THRESH = 0.75
FLAT_PALM_RATIO_THRESH = 0.95
FINGER_EXTENDED_THRESH = 1.12

# Smoothing
FEATURE_BUFFER = 8
OCCLUSION_HEAVY_SCORE = 0.65
OCCLUSION_MODERATE_SCORE = 0.45
OCCLUSION_HEAVY_EVENT_RATIO = 0.30
OCCLUSION_MODERATE_EVENT_RATIO = 0.20
OCCLUSION_HEAVY_PENALTY = 0.20
OCCLUSION_MODERATE_PENALTY = 0.12
OCCLUSION_FLAT_PALM_PENALTY = 0.15

DRAW_LANDMARKS = False
SHOW_DEBUG = True


# Face mesh mouth landmarks
UPPER_LIP = 13
LOWER_LIP = 14
LEFT_MOUTH = 61
RIGHT_MOUTH = 291
NOSE_TIP = 1
CHIN = 152
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263
FOREHEAD_PROXY = 10
HEAD_TILT_BACK_DELTA_THRESHOLD = 0.08
UNKNOWN_OPEN_MOUTH_NO_DELIVERY_CAP = 0.49
PALM_DUMP_GEOMETRY_REWARD = 0.22
WEAK_PALM_DUMP_NO_LOWER_MOUTH_CAP = 0.49

WEIGHTS_PATH = "runs/detect/train13/weights/best.pt"
ROI_PAD = 25

# =========================================================
# MediaPipe setup
# =========================================================
mp_hands = mp.solutions.hands
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils


# =========================================================
# Helper functions
# =========================================================
def euclidean(p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
    return float(math.hypot(p1[0] - p2[0], p1[1] - p2[1]))


def to_pixel_coords(norm_landmark, width: int, height: int) -> Tuple[int, int]:
    return int(norm_landmark.x * width), int(norm_landmark.y * height)


def moving_toward(prev_dist: Optional[float], curr_dist: float) -> float:
    if prev_dist is None:
        return 0.0
    return prev_dist - curr_dist  # positive = moving closer


def hand_label_from_index(index: int) -> str:
    return f"hand_{index}"


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def is_extended(
    tip_pt: Tuple[int, int],
    pip_pt: Tuple[int, int],
    center_pt: Tuple[int, int],
    threshold: float = FINGER_EXTENDED_THRESH,
) -> bool:
    tip_dist = euclidean(tip_pt, center_pt)
    pip_dist = euclidean(pip_pt, center_pt)
    return tip_dist > pip_dist * threshold


def rect_intersection_area(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float((x2 - x1) * (y2 - y1))


def rect_area(rect: Tuple[int, int, int, int]) -> float:
    return float(max(0, rect[2] - rect[0]) * max(0, rect[3] - rect[1]))


def point_inside_rect(point: Tuple[float, float], rect: Tuple[float, float, float, float]) -> bool:
    x, y = point
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2


def rect_overlap_ratio(rect_a: Tuple[float, float, float, float], rect_b: Tuple[float, float, float, float]) -> float:
    intersection = rect_intersection_area(rect_a, rect_b)
    return min(1.0, intersection / max(1.0, rect_area(rect_b)))


def mouth_activity_points(peak_mouth_open_ratio: float, mouth_open_occurred: bool) -> float:
    if mouth_open_occurred:
        return 0.14
    if peak_mouth_open_ratio >= 0.30:
        return 0.14
    if peak_mouth_open_ratio >= 0.20:
        return 0.08
    if peak_mouth_open_ratio >= 0.10:
        return 0.03
    return 0.0


def compute_mouth_occlusion_score(
    hand_bbox_mouth_overlap_ratio: float,
    palm_center_in_mouth_roi: bool,
    palm_to_mouth_norm: float,
    fingertip_to_mouth_norm: float,
    flat_palm: bool,
) -> Tuple[float, str]:
    score = 0.0
    if hand_bbox_mouth_overlap_ratio >= 0.60:
        score += 0.45
    elif hand_bbox_mouth_overlap_ratio >= 0.30:
        score += 0.30
    elif hand_bbox_mouth_overlap_ratio >= 0.10:
        score += 0.15

    if palm_center_in_mouth_roi:
        score += 0.25

    palm_close = palm_to_mouth_norm <= 1.25
    palm_as_close_as_fingertip = palm_to_mouth_norm <= fingertip_to_mouth_norm + 0.25
    if palm_close and palm_as_close_as_fingertip:
        score += 0.20

    if flat_palm and score >= 0.35:
        score += 0.10

    score = min(score, 1.0)
    if score >= OCCLUSION_HEAVY_SCORE:
        occlusion_type = "heavy_occlusion"
    elif score < OCCLUSION_MODERATE_SCORE and fingertip_to_mouth_norm <= 1.0:
        occlusion_type = "fingertip_contact"
    elif palm_center_in_mouth_roi or hand_bbox_mouth_overlap_ratio >= 0.30:
        occlusion_type = "palm_overlap"
    elif fingertip_to_mouth_norm <= 1.0:
        occlusion_type = "fingertip_contact"
    else:
        occlusion_type = "none"
    return score, occlusion_type


# =========================================================

# =========================================================
@dataclass
class HandTrackState:
    prev_index_tip: Optional[Tuple[int, int]] = None
    prev_mouth_dist: Optional[float] = None
    prev_mouth_dist_norm: Optional[float] = None
    at_mouth_start_time: Optional[float] = None
    was_near_mouth: bool = False
    last_contact_dist: Optional[float] = None
    last_contact_dist_norm: Optional[float] = None
    peak_mouth_contact: float = 0.0
    in_mouth_zone_occurred: bool = False
    mouth_open_occurred: bool = False
    peak_mouth_open_ratio: float = 0.0
    peak_mouth_occlusion_score: float = 0.0
    mouth_occlusion_score_sum: float = 0.0
    mouth_occlusion_frame_count: int = 0
    palm_overlap_frame_count: int = 0
    mouth_visible_frame_count: int = 0
    flat_palm_overlap_frame_count: int = 0
    flat_palm_frame_count: int = 0
    pinch_frame_count: int = 0
    loose_grip_frame_count: int = 0
    holding_object_frame_count: int = 0
    min_fingertip_to_mouth_norm: Optional[float] = None
    min_palm_to_mouth_norm: Optional[float] = None
    min_palm_to_lower_mouth_norm: Optional[float] = None
    partial_withdrawal_seen: bool = False
    head_pitch_at_event_start: Optional[float] = None
    peak_head_pitch_delta: float = 0.0
    min_head_pitch_delta: float = 0.0
    head_tilt_back_detected: bool = False
    head_tilt_back_frame_count: int = 0
    palm_lower_mouth_frame_count: int = 0
    flat_palm_lower_mouth_frame_count: int = 0
    last_seen_time: float = field(default_factory=time.time)

    recent_distances: List[float] = field(default_factory=list)
    recent_approaches: List[float] = field(default_factory=list)
    recent_approaches_norm: List[float] = field(default_factory=list)

    event_confidence: float = 0.0  # Confidence from last evaluated ingestion event
    event_confidence_time: float = 0.0  # When this confidence was last updated
    frame_confidence: float = 0.0  # Real-time frame-level confidence

    pill_detected: bool = False  # Set to True once a solid pill detection is confirmed
    pill_seen_frames: int = 0
    pill_loss_frames: int = 0
    pill_positions: List[Tuple[int, int]] = field(default_factory=list)  # Track detected pill centers


# Events removed - tracking confidence percentages only


# =========================================================
# Detector
# =========================================================
class PillIngestionDetector:
    def __init__(self, print_frame_confidence: bool = True):
        self.hand_states: Dict[str, HandTrackState] = {}
        self.last_event_time = 0.0
        self.last_status = "IDLE"
        self.print_frame_confidence = print_frame_confidence

        self.highest_5s_confidence = 0.0
        self.stop_on_full_confidence = False
        self.should_stop = False
        self.model = None
        # YOLO pill detection is intentionally disabled for the default runtime path.
        # It can be re-enabled later if object verification is needed for offline analysis.
        # if YOLO_PILL_DETECTION_ENABLED:
        #     self.model = YOLO(WEIGHTS_PATH)

    def _print_event_debug(
        self,
        hand_id: str,
        features: dict,
        curr_dist: float,
        mouth_contact: float,
        approach_std: float,
        dwell: float,
        withdrew_enough: bool,
        mouth_contact_contribution: float,
        dwell_contribution: float,
        withdrawal_contribution: float,
        old_confidence: float,
        new_confidence: float,
        reasons: List[str],
    ) -> None:
        print(f"\n[{hand_id}] Event confidence breakdown")
        print(f"  fingertip_to_mouth: {curr_dist:.2f}")
        print(f"  in_mouth_zone: {features.get('in_mouth_zone', False)}")
        print(f"  mouth_contact: {mouth_contact:.2f}")
        print(f"  mouth_open: {features.get('mouth_open', False)}")
        print(f"  mouth_open_ratio: {features.get('mouth_open_ratio', 0.0):.3f}")
        print(f"  approach_std: {approach_std:.3f}")
        print(f"  dwell: {dwell:.3f}")
        print(f"  withdrew_enough: {withdrew_enough}")
        print(f"  nearest_pill_dist: {features.get('nearest_pill_dist', None)}")
        print(f"  mouth_contact_contribution: +{mouth_contact_contribution:.3f}")
        print(f"  dwell_contribution: +{dwell_contribution:.3f}")
        print(f"  withdrawal_contribution: +{withdrawal_contribution:.3f}")
        print(f"  reasons: {', '.join(reasons) if reasons else 'none'}")
        print(f"  old_event_confidence: {old_confidence*100:.1f}%")
        print(f"  new_event_confidence: {new_confidence*100:.1f}%")

    def compute_head_pose_proxy(self, face_landmarks, width: int, height: int):
        nose = to_pixel_coords(face_landmarks.landmark[NOSE_TIP], width, height)
        chin = to_pixel_coords(face_landmarks.landmark[CHIN], width, height)
        forehead = to_pixel_coords(face_landmarks.landmark[FOREHEAD_PROXY], width, height)
        left_eye = to_pixel_coords(face_landmarks.landmark[LEFT_EYE_OUTER], width, height)
        right_eye = to_pixel_coords(face_landmarks.landmark[RIGHT_EYE_OUTER], width, height)

        face_height = max(1.0, euclidean(forehead, chin))
        eye_width = max(1.0, euclidean(left_eye, right_eye))
        nose_to_chin_y = (chin[1] - nose[1]) / face_height
        forehead_to_nose_y = (nose[1] - forehead[1]) / face_height
        pitch_proxy = nose_to_chin_y - forehead_to_nose_y

        return {
            "head_pitch_proxy": pitch_proxy,
            "head_face_height": face_height,
            "head_eye_width": eye_width,
            "head_nose_x": nose[0],
            "head_nose_y": nose[1],
            "head_chin_x": chin[0],
            "head_chin_y": chin[1],
        }

    def compute_mouth_geometry(self, face_landmarks, width: int, height: int):
        upper = to_pixel_coords(face_landmarks.landmark[UPPER_LIP], width, height)
        lower = to_pixel_coords(face_landmarks.landmark[LOWER_LIP], width, height)
        left = to_pixel_coords(face_landmarks.landmark[LEFT_MOUTH], width, height)
        right = to_pixel_coords(face_landmarks.landmark[RIGHT_MOUTH], width, height)

        mouth_center = (
            int((left[0] + right[0]) / 2),
            int((upper[1] + lower[1]) / 2),
        )

        mouth_width = max(10, euclidean(left, right))
        mouth_height = max(8, euclidean(upper, lower))

        mouth_open_ratio = mouth_height / mouth_width
        mouth_open = mouth_open_ratio > 0.35

        zone_w = int(mouth_width * MOUTH_ZONE_SCALE_X)
        zone_h = int(max(mouth_height * 2.2, mouth_width * 0.6) * MOUTH_ZONE_SCALE_Y)

        x1 = mouth_center[0] - zone_w // 2
        y1 = mouth_center[1] - zone_h // 2
        x2 = mouth_center[0] + zone_w // 2
        y2 = mouth_center[1] + zone_h // 2

        # Lower half mouth ROI (focus on lower end of mouth for ingestion path)
        lower_y1 = int(mouth_center[1])
        lower_y2 = y2

        # clamp within frame boundaries in caller where needed
        lower_rect = (x1, lower_y1, x2, lower_y2)

        return {
            "center": mouth_center,
            "upper": upper,
            "lower": lower,
            "left": left,
            "right": right,
            "width": mouth_width,
            "height": mouth_height,
            "rect": (x1, y1, x2, y2),
            "lower_rect": lower_rect,
            "mouth_open_ratio": mouth_open_ratio,
            "mouth_open": mouth_open,
            **self.compute_head_pose_proxy(face_landmarks, width, height),
        }

    def point_in_rect(self, pt: Tuple[int, int], rect: Tuple[int, int, int, int]) -> bool:
        x1, y1, x2, y2 = rect
        return x1 <= pt[0] <= x2 and y1 <= pt[1] <= y2

    def compute_hand_roi(self, hand_landmarks, width: int, height: int, pad: int = ROI_PAD):
        xs = [lm.x * width for lm in hand_landmarks.landmark]
        ys = [lm.y * height for lm in hand_landmarks.landmark]

        x1 = int(min(xs)) - pad
        y1 = int(min(ys)) - pad
        x2 = int(max(xs)) + pad
        y2 = int(max(ys)) + pad

        x1 = clamp(x1, 0, width - 1)
        y1 = clamp(y1, 0, height - 1)
        x2 = clamp(x2, 0, width - 1)
        y2 = clamp(y2, 0, height - 1)

        return x1, y1, x2, y2

    def compute_pill_spatial_consistency(self, pill_positions: List[Tuple[int, int]]) -> float:
        """Compute consistency score for pill detections in same area. Returns 0-1."""
        if not pill_positions or len(pill_positions) < 2:
            return 0.0
        
        # Spatial variance of positions
        xs = [p[0] for p in pill_positions]
        ys = [p[1] for p in pill_positions]
        
        x_std = float(np.std(xs))
        y_std = float(np.std(ys))
        
        # Lower variance = higher consistency
        # Cap at 150px variance for consistency score
        max_variance = 150.0
        consistency = max(0.0, 1.0 - (x_std + y_std) / (2.0 * max_variance))
        
        return consistency

    def _buffer_push(self, arr: List[float], value: float, max_len: int = FEATURE_BUFFER):
        arr.append(value)
        if len(arr) > max_len:
            arr.pop(0)

    def compute_hand_features(self, hand_landmarks, mouth_geom, width: int, height: int, pill_detections: List[Tuple[int, int, int, int]]):
        # Core landmarks
        wrist = to_pixel_coords(hand_landmarks.landmark[0], width, height)

        thumb_tip = to_pixel_coords(hand_landmarks.landmark[4], width, height)

        index_mcp = to_pixel_coords(hand_landmarks.landmark[5], width, height)
        index_pip = to_pixel_coords(hand_landmarks.landmark[6], width, height)
        index_tip = to_pixel_coords(hand_landmarks.landmark[8], width, height)

        middle_mcp = to_pixel_coords(hand_landmarks.landmark[9], width, height)
        middle_pip = to_pixel_coords(hand_landmarks.landmark[10], width, height)
        middle_tip = to_pixel_coords(hand_landmarks.landmark[12], width, height)

        ring_pip = to_pixel_coords(hand_landmarks.landmark[14], width, height)
        ring_tip = to_pixel_coords(hand_landmarks.landmark[16], width, height)

        pinky_mcp = to_pixel_coords(hand_landmarks.landmark[17], width, height)
        pinky_pip = to_pixel_coords(hand_landmarks.landmark[18], width, height)
        pinky_tip = to_pixel_coords(hand_landmarks.landmark[20], width, height)

        # Palm geometry
        palm_center = middle_mcp
        palm_width = euclidean(index_mcp, pinky_mcp)
        palm_length = euclidean(wrist, palm_center)
        palm_size = max(25.0, (palm_width + palm_length) / 2.0)

        # Hand-shape features: distinguish pinched delivery from flat-palm mouth covering.
        index_ext = is_extended(index_tip, index_pip, palm_center)
        middle_ext = is_extended(middle_tip, middle_pip, palm_center)
        ring_ext = is_extended(ring_tip, ring_pip, palm_center)
        pinky_ext = is_extended(pinky_tip, pinky_pip, palm_center)
        extended_count = sum([index_ext, middle_ext, ring_ext, pinky_ext])
        fist = extended_count <= 1

        thumb_index_dist = euclidean(thumb_tip, index_tip)
        pinch_ratio = thumb_index_dist / palm_size
        avg_tip_dist = float(np.mean([
            euclidean(index_tip, palm_center),
            euclidean(middle_tip, palm_center),
            euclidean(ring_tip, palm_center),
            euclidean(pinky_tip, palm_center),
        ]))
        flat_palm_ratio = avg_tip_dist / palm_size

        flat_palm = (
            not fist
            and extended_count >= 3
            and flat_palm_ratio > FLAT_PALM_RATIO_THRESH
        )
        pinch = (
            not fist
            and thumb_index_dist < palm_size * PINCH_RATIO_THRESH
            and index_ext
            and not flat_palm
        )
        loose_grip = (
            not fist
            and not pinch
            and not flat_palm
            and thumb_index_dist < palm_size * LOOSE_GRIP_RATIO_THRESH
            and 1 <= extended_count <= 3
        )
        holding_object = pinch or loose_grip

        if pinch:
            hold_type = "pinch"
        elif flat_palm:
            hold_type = "flat_palm"
        elif loose_grip:
            hold_type = "loose_grip"
        else:
            hold_type = "none"

        # Mouth distance
        mouth_center = mouth_geom["center"]
        mouth_rect = mouth_geom["rect"]
        mouth_lower_rect = mouth_geom.get("lower_rect", mouth_rect)

        index_to_mouth = euclidean(index_tip, mouth_center)
        thumb_to_mouth = euclidean(thumb_tip, mouth_center)
        middle_to_mouth = euclidean(middle_tip, mouth_center)
        fingertip_to_mouth = min(index_to_mouth, thumb_to_mouth, middle_to_mouth)

        mouth_width = max(1.0, float(mouth_geom.get("width") or (mouth_rect[2] - mouth_rect[0])))
        hand_points = [
            wrist,
            thumb_tip,
            index_mcp,
            index_pip,
            index_tip,
            middle_mcp,
            middle_pip,
            middle_tip,
            ring_pip,
            ring_tip,
            pinky_mcp,
            pinky_pip,
            pinky_tip,
        ]
        xs = [pt[0] for pt in hand_points]
        ys = [pt[1] for pt in hand_points]
        hand_bbox = (min(xs), min(ys), max(xs), max(ys))
        hand_bbox_mouth_overlap_ratio = rect_overlap_ratio(hand_bbox, mouth_rect)
        palm_center_in_mouth_roi = self.point_in_rect(palm_center, mouth_rect)
        palm_center_in_lower_mouth_roi = self.point_in_rect(palm_center, mouth_lower_rect)
        lower_mouth_center = (
            int((mouth_lower_rect[0] + mouth_lower_rect[2]) / 2),
            int((mouth_lower_rect[1] + mouth_lower_rect[3]) / 2),
        )
        palm_to_mouth_dist = euclidean(palm_center, mouth_center)
        palm_to_mouth_norm = palm_to_mouth_dist / mouth_width
        palm_to_lower_mouth_dist = euclidean(palm_center, lower_mouth_center)
        palm_to_lower_mouth_norm = palm_to_lower_mouth_dist / mouth_width
        fingertip_to_mouth_norm = fingertip_to_mouth / mouth_width
        palm_vs_fingertip_mouth_delta = palm_to_mouth_norm - fingertip_to_mouth_norm
        hand_center_x_offset_from_mouth_norm = abs(palm_center[0] - mouth_center[0]) / mouth_width

        mouth_occlusion_score, occlusion_type = compute_mouth_occlusion_score(
            hand_bbox_mouth_overlap_ratio=hand_bbox_mouth_overlap_ratio,
            palm_center_in_mouth_roi=palm_center_in_mouth_roi,
            palm_to_mouth_norm=palm_to_mouth_norm,
            fingertip_to_mouth_norm=fingertip_to_mouth_norm,
            flat_palm=flat_palm,
        )
        mouth_visible_during_contact = mouth_occlusion_score < OCCLUSION_MODERATE_SCORE and not palm_center_in_mouth_roi

        in_mouth_zone = (
            self.point_in_rect(index_tip, mouth_lower_rect)
            or self.point_in_rect(thumb_tip, mouth_lower_rect)
            or self.point_in_rect(middle_tip, mouth_lower_rect)
        )

        # Pill proximity
        nearest_pill_dist = None
        if pill_detections:
            distances = [euclidean(index_tip, ((x1 + x2) / 2, (y1 + y2) / 2)) for x1, y1, x2, y2 in pill_detections]
            if distances:
                nearest_pill_dist = min(distances)

        return {
            "wrist": wrist,
            "thumb_tip": thumb_tip,
            "index_tip": index_tip,
            "middle_tip": middle_tip,
            "ring_tip": ring_tip,
            "pinky_tip": pinky_tip,
            "palm_center": palm_center,
            "palm_size": palm_size,
            "index_ext": index_ext,
            "middle_ext": middle_ext,
            "ring_ext": ring_ext,
            "pinky_ext": pinky_ext,
            "extended_count": extended_count,
            "fist": fist,
            "pinch": pinch,
            "loose_grip": loose_grip,
            "flat_palm": flat_palm,
            "holding_object": holding_object,
            "hold_type": hold_type,
            "pinch_ratio": pinch_ratio,
            "flat_palm_ratio": flat_palm_ratio,
            "fingertip_to_mouth": fingertip_to_mouth,
            "in_mouth_zone": in_mouth_zone,
            "mouth_open": mouth_geom.get("mouth_open", False),
            "mouth_open_ratio": mouth_geom.get("mouth_open_ratio", 0.0),
            "nearest_pill_dist": nearest_pill_dist,
            "hand_bbox_mouth_overlap_ratio": hand_bbox_mouth_overlap_ratio,
            "palm_center_in_mouth_roi": palm_center_in_mouth_roi,
            "palm_center_in_lower_mouth_roi": palm_center_in_lower_mouth_roi,
            "palm_to_mouth_dist": palm_to_mouth_dist,
            "palm_to_mouth_norm": palm_to_mouth_norm,
            "palm_to_lower_mouth_dist": palm_to_lower_mouth_dist,
            "palm_to_lower_mouth_norm": palm_to_lower_mouth_norm,
            "fingertip_to_mouth_norm": fingertip_to_mouth_norm,
            "hand_center_x_offset_from_mouth_norm": hand_center_x_offset_from_mouth_norm,
            "head_pitch_proxy": mouth_geom.get("head_pitch_proxy"),
            "head_face_height": mouth_geom.get("head_face_height"),
            "head_eye_width": mouth_geom.get("head_eye_width"),
            "palm_vs_fingertip_mouth_delta": palm_vs_fingertip_mouth_delta,
            "mouth_occlusion_score": mouth_occlusion_score,
            "mouth_visible_during_contact": mouth_visible_during_contact,
            "occlusion_type": occlusion_type,
        }

    def update_hand_state(
        self,
        hand_id: str,
        features: dict,
        current_time: float,
    ) -> None:
        state = self.hand_states.setdefault(hand_id, HandTrackState())
        state.last_seen_time = current_time

        curr_dist = features["fingertip_to_mouth"]
        curr_dist_norm = float(features.get("fingertip_to_mouth_norm", curr_dist / max(1.0, MOUTH_NEAR_DISTANCE_PX)))
        in_mouth_zone_now = features.get("in_mouth_zone", False)
        approach_speed_px_based = moving_toward(state.prev_mouth_dist, curr_dist)
        approach_speed_norm = moving_toward(state.prev_mouth_dist_norm, curr_dist_norm)
        approach_speed = approach_speed_norm

        self._buffer_push(state.recent_distances, curr_dist_norm)
        self._buffer_push(state.recent_approaches, approach_speed)
        self._buffer_push(state.recent_approaches_norm, approach_speed_norm)

        avg_approach = float(np.mean(state.recent_approaches)) if state.recent_approaches else 0.0
        approach_std = float(np.std(state.recent_approaches)) if state.recent_approaches else 0.0
        avg_approach_norm = float(np.mean(state.recent_approaches_norm)) if state.recent_approaches_norm else 0.0
        approach_std_norm = float(np.std(state.recent_approaches_norm)) if state.recent_approaches_norm else 0.0

        is_approaching = avg_approach > APPROACH_SPEED_THRESHOLD_NORM
        near_mouth_px_based = curr_dist < MOUTH_NEAR_DISTANCE_PX or in_mouth_zone_now
        near_mouth_norm_based = curr_dist_norm < MOUTH_NEAR_DISTANCE_NORM or in_mouth_zone_now
        near_mouth = near_mouth_norm_based
        mouth_contact_px_based = min(
            1.0,
            max(
                1.0 - curr_dist / max(1.0, MOUTH_NEAR_DISTANCE_PX * 1.2),
                1.0 if in_mouth_zone_now else 0.0,
            ),
        )
        mouth_contact_norm_based = min(
            1.0,
            max(
                1.0 - curr_dist_norm / max(0.01, MOUTH_NEAR_DISTANCE_NORM * 1.2),
                1.0 if in_mouth_zone_now else 0.0,
            ),
        )
        mouth_contact = mouth_contact_norm_based
        mouth_contact_delta_norm_minus_px = mouth_contact_norm_based - mouth_contact_px_based

        # Track if a pill has been detected for this hand with persistence
        has_near_pill = features.get("nearest_pill_dist") is not None and features["nearest_pill_dist"] < PILL_NEAR_HAND_DIST
        if has_near_pill:
            state.pill_seen_frames = min(state.pill_seen_frames + 1, PILL_PERSIST_FRAMES)
            state.pill_loss_frames = 0
            
            # Track pill center position for spatial consistency check
            index_tip = features["index_tip"]
            if state.pill_positions is None:
                state.pill_positions = []
            state.pill_positions.append(index_tip)
            if len(state.pill_positions) > 10:
                state.pill_positions.pop(0)
        else:
            state.pill_loss_frames = min(state.pill_loss_frames + 1, PILL_LOSS_FRAMES)
            state.pill_seen_frames = max(state.pill_seen_frames - 1, 0)

        if state.pill_seen_frames >= PILL_PERSIST_FRAMES:
            state.pill_detected = True

        if state.pill_loss_frames >= PILL_LOSS_FRAMES:
            state.pill_detected = False

        # Track mouth contact window
        if near_mouth:
            if not state.was_near_mouth:
                state.at_mouth_start_time = current_time
                state.last_contact_dist = curr_dist
                state.last_contact_dist_norm = curr_dist_norm
                state.peak_mouth_contact = 0.0
                state.in_mouth_zone_occurred = False
                state.mouth_open_occurred = False
                state.peak_mouth_open_ratio = 0.0
                state.peak_mouth_occlusion_score = 0.0
                state.mouth_occlusion_score_sum = 0.0
                state.mouth_occlusion_frame_count = 0
                state.palm_overlap_frame_count = 0
                state.mouth_visible_frame_count = 0
                state.flat_palm_overlap_frame_count = 0
                state.flat_palm_frame_count = 0
                state.pinch_frame_count = 0
                state.loose_grip_frame_count = 0
                state.holding_object_frame_count = 0
                state.min_fingertip_to_mouth_norm = None
                state.min_palm_to_mouth_norm = None
                state.min_palm_to_lower_mouth_norm = None
                state.partial_withdrawal_seen = False
                state.head_pitch_at_event_start = features.get("head_pitch_proxy")
                state.peak_head_pitch_delta = 0.0
                state.min_head_pitch_delta = 0.0
                state.head_tilt_back_detected = False
                state.head_tilt_back_frame_count = 0
                state.palm_lower_mouth_frame_count = 0
                state.flat_palm_lower_mouth_frame_count = 0
            state.peak_mouth_contact = max(state.peak_mouth_contact, mouth_contact)
            state.in_mouth_zone_occurred = state.in_mouth_zone_occurred or features.get("in_mouth_zone", False)
            state.mouth_open_occurred = state.mouth_open_occurred or features.get("mouth_open", False)
            state.peak_mouth_open_ratio = max(state.peak_mouth_open_ratio, features.get("mouth_open_ratio", 0.0))

            mouth_occlusion_score = float(features.get("mouth_occlusion_score", 0.0) or 0.0)
            state.peak_mouth_occlusion_score = max(state.peak_mouth_occlusion_score, mouth_occlusion_score)
            state.mouth_occlusion_score_sum += mouth_occlusion_score
            state.mouth_occlusion_frame_count += 1
            if features.get("occlusion_type") in {"palm_overlap", "heavy_occlusion"} or features.get("palm_center_in_mouth_roi", False):
                state.palm_overlap_frame_count += 1
            if features.get("mouth_visible_during_contact", True):
                state.mouth_visible_frame_count += 1
            if features.get("flat_palm", False) and mouth_occlusion_score >= OCCLUSION_MODERATE_SCORE:
                state.flat_palm_overlap_frame_count += 1
            if features.get("flat_palm", False):
                state.flat_palm_frame_count += 1
            if features.get("pinch", False):
                state.pinch_frame_count += 1
            if features.get("loose_grip", False):
                state.loose_grip_frame_count += 1
            if features.get("holding_object", False):
                state.holding_object_frame_count += 1
            if features.get("palm_center_in_lower_mouth_roi", False):
                state.palm_lower_mouth_frame_count += 1
            if features.get("flat_palm", False) and features.get("palm_center_in_lower_mouth_roi", False):
                state.flat_palm_lower_mouth_frame_count += 1

            current_pitch = features.get("head_pitch_proxy")
            if current_pitch is not None and state.head_pitch_at_event_start is not None:
                head_pitch_delta = float(current_pitch) - float(state.head_pitch_at_event_start)
                state.peak_head_pitch_delta = max(state.peak_head_pitch_delta, head_pitch_delta)
                state.min_head_pitch_delta = min(state.min_head_pitch_delta, head_pitch_delta)
                if abs(head_pitch_delta) >= HEAD_TILT_BACK_DELTA_THRESHOLD:
                    state.head_tilt_back_detected = True
                    state.head_tilt_back_frame_count += 1

            fingertip_norm = features.get("fingertip_to_mouth_norm")
            if fingertip_norm is not None:
                state.min_fingertip_to_mouth_norm = (
                    float(fingertip_norm)
                    if state.min_fingertip_to_mouth_norm is None
                    else min(state.min_fingertip_to_mouth_norm, float(fingertip_norm))
                )
            palm_norm = features.get("palm_to_mouth_norm")
            if palm_norm is not None:
                state.min_palm_to_mouth_norm = (
                    float(palm_norm)
                    if state.min_palm_to_mouth_norm is None
                    else min(state.min_palm_to_mouth_norm, float(palm_norm))
                )
            palm_lower_norm = features.get("palm_to_lower_mouth_norm")
            if palm_lower_norm is not None:
                state.min_palm_to_lower_mouth_norm = (
                    float(palm_lower_norm)
                    if state.min_palm_to_lower_mouth_norm is None
                    else min(state.min_palm_to_lower_mouth_norm, float(palm_lower_norm))
                )
            withdrawal_delta_norm = None
            if state.last_contact_dist_norm is not None:
                withdrawal_delta_norm = curr_dist_norm - state.last_contact_dist_norm
            if withdrawal_delta_norm is not None and withdrawal_delta_norm > (WITHDRAW_DISTANCE_DELTA_NORM * 0.5):
                state.partial_withdrawal_seen = True

            state.was_near_mouth = True
            self.last_status = "HAND_AT_MOUTH"
        else:
            self.last_status = "IDLE"

        event = None
        event_detected = False
        event_debug = None

        dwell_so_far = 0.0
        if state.was_near_mouth and state.at_mouth_start_time is not None:
            dwell_so_far = current_time - state.at_mouth_start_time

        # Evaluate only when hand leaves mouth area
        if state.was_near_mouth and not near_mouth:
            peak_mouth_contact = state.peak_mouth_contact
            in_mouth_zone_occurred = state.in_mouth_zone_occurred
            mouth_open_occurred = state.mouth_open_occurred
            peak_mouth_open_ratio = state.peak_mouth_open_ratio
            occlusion_frame_count = max(1, state.mouth_occlusion_frame_count)
            peak_mouth_occlusion_score = state.peak_mouth_occlusion_score
            avg_mouth_occlusion_score = state.mouth_occlusion_score_sum / occlusion_frame_count
            palm_overlap_frame_count = state.palm_overlap_frame_count
            palm_overlap_ratio_of_event = palm_overlap_frame_count / occlusion_frame_count
            mouth_visible_frame_ratio = state.mouth_visible_frame_count / occlusion_frame_count
            flat_palm_frame_ratio = state.flat_palm_frame_count / occlusion_frame_count
            pinch_frame_ratio = state.pinch_frame_count / occlusion_frame_count
            loose_grip_frame_ratio = state.loose_grip_frame_count / occlusion_frame_count
            holding_object_frame_ratio = state.holding_object_frame_count / occlusion_frame_count
            min_fingertip_to_mouth_norm = state.min_fingertip_to_mouth_norm
            min_palm_to_mouth_norm = state.min_palm_to_mouth_norm
            min_palm_to_lower_mouth_norm = state.min_palm_to_lower_mouth_norm
            partial_withdrawal_seen = state.partial_withdrawal_seen
            head_pitch_at_event_start = state.head_pitch_at_event_start
            peak_head_pitch_delta = state.peak_head_pitch_delta
            min_head_pitch_delta = state.min_head_pitch_delta
            head_tilt_back_detected = state.head_tilt_back_detected
            head_tilt_back_frame_count = state.head_tilt_back_frame_count
            palm_lower_mouth_frame_count = state.palm_lower_mouth_frame_count
            palm_lower_mouth_ratio = palm_lower_mouth_frame_count / occlusion_frame_count
            flat_palm_lower_mouth_ratio = state.flat_palm_lower_mouth_frame_count / occlusion_frame_count
            exit_palm_center_in_lower_mouth_roi = features.get("palm_center_in_lower_mouth_roi", False)
            exit_palm_to_lower_mouth_norm = features.get("palm_to_lower_mouth_norm")
            mouth_open_allowed = peak_mouth_contact > 0.05 or in_mouth_zone_occurred
            dwell = 0.0
            if state.at_mouth_start_time is not None:
                dwell = current_time - state.at_mouth_start_time

            withdrew_enough_px_based = False
            if state.last_contact_dist is not None:
                withdrew_enough_px_based = (curr_dist - state.last_contact_dist) > WITHDRAW_DISTANCE_DELTA
            withdrawal_delta_norm = None
            withdrew_enough_norm_based = False
            if state.last_contact_dist_norm is not None:
                withdrawal_delta_norm = curr_dist_norm - state.last_contact_dist_norm
                withdrew_enough_norm_based = withdrawal_delta_norm > WITHDRAW_DISTANCE_DELTA_NORM
            withdrew_enough = withdrew_enough_norm_based

            cooldown_ok = (current_time - self.last_event_time) > EVENT_COOLDOWN

            event_style_aggregate = EventStyleAggregate(
                dwell=dwell,
                withdrew_enough=withdrew_enough,
                partial_withdrawal_seen=partial_withdrawal_seen,
                peak_mouth_contact=peak_mouth_contact,
                palm_lower_mouth_ratio=palm_lower_mouth_ratio,
                min_palm_to_lower_mouth_norm=min_palm_to_lower_mouth_norm,
                flat_palm_frame_ratio=flat_palm_frame_ratio,
                pinch_frame_ratio=pinch_frame_ratio,
                loose_grip_frame_ratio=loose_grip_frame_ratio,
                holding_object_frame_ratio=holding_object_frame_ratio,
                mouth_visible_frame_ratio=mouth_visible_frame_ratio,
                peak_mouth_occlusion_score=peak_mouth_occlusion_score,
                palm_overlap_ratio_of_event=palm_overlap_ratio_of_event,
                peak_mouth_open_ratio=peak_mouth_open_ratio,
                occlusion_moderate_score=OCCLUSION_MODERATE_SCORE,
            )
            event_style_classification = classify_event_style(event_style_aggregate)
            flat_palm_dominant = event_style_classification.flat_palm_dominant
            low_pinched_delivery = event_style_classification.low_pinched_delivery
            brief_contact = event_style_classification.brief_contact
            clear_or_partial_withdrawal = event_style_classification.clear_or_partial_withdrawal
            palm_dump_brief_contact = event_style_classification.palm_dump_brief_contact
            palm_dump_valid_contact_duration = event_style_classification.palm_dump_valid_contact_duration
            palm_dump_approach_then_withdrawal = event_style_classification.palm_dump_approach_then_withdrawal
            palm_dump_has_lower_mouth_geometry = event_style_classification.palm_dump_has_lower_mouth_geometry
            palm_dump_temporal_order_valid = event_style_classification.palm_dump_temporal_order_valid
            delivery_like_occlusion = event_style_classification.delivery_like_occlusion
            cover_like_occlusion = event_style_classification.cover_like_occlusion
            cover_like_reason = event_style_classification.cover_like_reason
            mouth_mostly_visible = event_style_classification.mouth_mostly_visible
            weak_or_moderate_mouth_activity = event_style_classification.weak_or_moderate_mouth_activity
            possible_palm_dump_delivery = event_style_classification.possible_palm_dump_delivery
            likely_mouth_cover = event_style_classification.likely_mouth_cover
            event_style = event_style_classification.event_style

            confidence = 0.0
            reasons = []

            # Final confidence explanation:
            # 1. mouth_contact merges the old "close to mouth" and "in mouth ROI" signals into one score.
            #    This avoids double-counting the same behavior twice. If the hand is very near the mouth,
            #    mouth_contact rises smoothly. If any fingertip enters the lower mouth ROI, mouth_contact is
            #    forced to 1.0 because that is the strongest contact evidence in this system.
            # 2. mouth_open adds confidence because pill intake usually coincides with visible mouth opening.
            # 3. dwell adds confidence only if the hand stayed at the mouth long enough to look intentional,
            #    but still under one second so long face-touching does not look like pill intake.
            # 4. withdrawal_after_contact adds confidence only when the hand moves away after contact.
            # 5. near_detected_pill is currently disabled because YOLO pill detection is commented out.
            # 6. penalties are applied for very short contact, missing withdrawal, and highly erratic motion.
            # 7. the raw score is clamped to [0, 1], then stored as event_confidence.
            #
            # In short:
            # final_confidence =
            #   baseline
            # + merged_mouth_contact
            # + mouth_open
            # + dwell
            # + withdrawal
            # - short_contact_penalty
            # - no_withdrawal_penalty
            # - long_dwell_penalty
            # - erratic_motion_penalty
            #
            # The final percentage shown on screen is event_confidence * 100.

            baseline_contribution = 0.08
            mouth_activity_contribution = 0.0
            mouth_open_contribution = 0.0
            fingertip_delivery_contribution = 0.0
            trajectory_contribution = 0.0
            pill_contribution = 0.0
            partial_withdrawal_contribution = 0.0
            short_contact_penalty = 0.0
            no_withdrawal_penalty = 0.0
            long_dwell_penalty = 0.0
            erratic_movement_penalty = 0.0
            mouth_occlusion_penalty = 0.0
            mouth_activity_cap_penalty = 0.0
            flat_palm_cover_penalty = 0.0
            no_mouth_open_palm_dump_penalty = 0.0
            unknown_open_mouth_no_delivery_cap_penalty = 0.0
            pre_unknown_open_mouth_cap_score = None
            palm_dump_geometry_reward = 0.0
            weak_palm_dump_no_lower_mouth_cap_penalty = 0.0
            pre_weak_palm_dump_cap_score = None
            weak_palm_dump_cap_exception_applied = False
            supported_pinch_occlusion_suppression = False
            positive_reasons = []
            penalty_reasons = []

            confidence += baseline_contribution
            reasons.append("hand_visible")
            positive_reasons.append(f"hand_visible +{baseline_contribution:.2f}")

            mouth_contact_contribution = 0.20 * peak_mouth_contact
            confidence += mouth_contact_contribution
            reasons.append(f"peak_mouth_contact={peak_mouth_contact:.2f}")
            positive_reasons.append(f"peak_mouth_contact={peak_mouth_contact:.2f} +{mouth_contact_contribution:.2f}")

            raw_mouth_activity_contribution = mouth_activity_points(peak_mouth_open_ratio, mouth_open_occurred and mouth_open_allowed)
            mouth_activity_contribution = raw_mouth_activity_contribution
            if likely_mouth_cover and mouth_activity_contribution > 0.04:
                mouth_activity_cap_penalty = mouth_activity_contribution - 0.04
                mouth_activity_contribution = 0.04
                reasons.append("mouth_activity_capped_by_flat_palm")
                penalty_reasons.append("mouth_activity_capped_by_flat_palm")
            mouth_open_contribution = mouth_activity_contribution
            if mouth_activity_contribution > 0.0:
                confidence += mouth_activity_contribution
                reasons.append(f"mouth_activity={peak_mouth_open_ratio:.3f}")
                positive_reasons.append(f"mouth_activity={peak_mouth_open_ratio:.3f} +{mouth_activity_contribution:.2f}")
            elif mouth_open_occurred:
                reasons.append("mouth_open_ignored_no_contact")

            dwell_contribution = 0.0
            if AT_MOUTH_MIN_DURATION <= dwell <= AT_MOUTH_MAX_DURATION:
                dwell_contribution = 0.10
                confidence += dwell_contribution
                reasons.append(f"dwell={dwell:.2f}s")
                positive_reasons.append(f"dwell={dwell:.2f}s +{dwell_contribution:.2f}")

            # smooth/consistent trajectory measure
            if avg_approach > APPROACH_SPEED_THRESHOLD_NORM and approach_std < ERRATIC_APPROACH_STD_NORM:
                trajectory_contribution = 0.12
                confidence += trajectory_contribution
                reasons.append("consistent_trajectory")
                positive_reasons.append(f"consistent_trajectory +{trajectory_contribution:.2f}")

            if features.get("nearest_pill_dist") is not None and features["nearest_pill_dist"] < 50:
                pill_contribution = 0.25
                confidence += pill_contribution
                reasons.append("near_detected_pill")
                positive_reasons.append(f"near_detected_pill +{pill_contribution:.2f}")

            withdrawal_contribution = 0.0
            if withdrew_enough:
                withdrawal_contribution = 0.15
                confidence += withdrawal_contribution
                reasons.append("withdrawal_after_contact")
                positive_reasons.append(f"withdrawal_after_contact +{withdrawal_contribution:.2f}")
            elif partial_withdrawal_seen:
                partial_withdrawal_contribution = 0.05
                confidence += partial_withdrawal_contribution
                reasons.append("partial_withdrawal_after_contact")
                positive_reasons.append(f"partial_withdrawal_after_contact +{partial_withdrawal_contribution:.2f}")

            if (
                peak_mouth_contact >= 0.5
                and peak_mouth_occlusion_score < OCCLUSION_MODERATE_SCORE
                and min_fingertip_to_mouth_norm is not None
                and not likely_mouth_cover
                and not (
                    event_style == "palm_dump_delivery"
                    and flat_palm_frame_ratio >= 0.70
                    and palm_lower_mouth_ratio <= 0.0
                    and min_palm_to_lower_mouth_norm is not None
                    and min_palm_to_lower_mouth_norm > 0.90
                )
            ):
                if (
                    min_palm_to_mouth_norm is not None
                    and min_fingertip_to_mouth_norm <= 1.0
                    and min_palm_to_mouth_norm > min_fingertip_to_mouth_norm + 0.35
                ):
                    fingertip_delivery_contribution = 0.06
                elif min_fingertip_to_mouth_norm <= 1.25:
                    fingertip_delivery_contribution = 0.03
                if fingertip_delivery_contribution > 0.0:
                    confidence += fingertip_delivery_contribution
                    reasons.append("fingertip_delivery")
                    positive_reasons.append(f"fingertip_delivery +{fingertip_delivery_contribution:.2f}")

            # Level 4 (confirmation signals)


            if dwell < 0.1 and dwell > 0.0:
                short_contact_penalty = 0.08
                confidence -= short_contact_penalty
                reasons.append("short_contact_penalty")
                penalty_reasons.append(f"short_contact_penalty -{short_contact_penalty:.2f}")

            if not withdrew_enough:
                no_withdrawal_penalty = 0.08
                confidence -= no_withdrawal_penalty
                reasons.append("no_withdrawal_penalty")
                penalty_reasons.append(f"no_withdrawal_penalty -{no_withdrawal_penalty:.2f}")

            if dwell > LONG_DWELL_PENALTY_THRESHOLD:
                long_dwell_penalty = 0.10
                confidence -= long_dwell_penalty
                reasons.append("long_dwell_penalty")
                penalty_reasons.append(f"long_dwell_penalty -{long_dwell_penalty:.2f}")

            if approach_std > ERRATIC_APPROACH_STD_NORM:
                erratic_movement_penalty = 0.05
                confidence -= erratic_movement_penalty
                reasons.append("erratic_movement_penalty")
                penalty_reasons.append(f"erratic_movement_penalty -{erratic_movement_penalty:.2f}")

            if likely_mouth_cover:
                flat_palm_cover_penalty = 0.12
                confidence -= flat_palm_cover_penalty
                reasons.append("flat_palm_cover_penalty")
                penalty_reasons.append(f"flat_palm_cover_penalty -{flat_palm_cover_penalty:.2f}")

            no_mouth_open_palm_dump_contradiction = bool(
                event_style == "palm_dump_delivery"
                and not mouth_open_occurred
                and peak_mouth_open_ratio <= 0.18
                and not head_tilt_back_detected
                and palm_lower_mouth_ratio <= 0.0
                and min_palm_to_lower_mouth_norm is not None
                and min_palm_to_lower_mouth_norm > 0.80
            )
            if no_mouth_open_palm_dump_contradiction:
                no_mouth_open_palm_dump_penalty = 0.12
                confidence -= no_mouth_open_palm_dump_penalty
                reasons.append("no_mouth_open_palm_dump_penalty")
                penalty_reasons.append(f"no_mouth_open_palm_dump_penalty -{no_mouth_open_palm_dump_penalty:.2f}")

            strong_palm_dump_geometry = bool(
                event_style == "palm_dump_delivery"
                and palm_dump_temporal_order_valid
                and delivery_like_occlusion
                and palm_lower_mouth_ratio >= 0.25
                and min_palm_to_lower_mouth_norm is not None
                and min_palm_to_lower_mouth_norm <= 0.75
            )
            if strong_palm_dump_geometry:
                palm_dump_geometry_reward = PALM_DUMP_GEOMETRY_REWARD
                confidence += palm_dump_geometry_reward
                reasons.append("palm_dump_geometry_reward")
                positive_reasons.append(f"palm_dump_geometry_reward +{palm_dump_geometry_reward:.2f}")

            weak_palm_dump_no_lower_mouth_geometry = bool(
                event_style == "palm_dump_delivery"
                and flat_palm_frame_ratio >= 0.70
                and palm_lower_mouth_ratio <= 0.0
                and min_palm_to_lower_mouth_norm is not None
                and min_palm_to_lower_mouth_norm > 0.90
                and not strong_palm_dump_geometry
            )
            weak_palm_dump_cap_exception_applied = bool(
                weak_palm_dump_no_lower_mouth_geometry
                and head_tilt_back_detected
                and raw_mouth_activity_contribution >= 0.08
                and withdrew_enough
                and not delivery_like_occlusion
            )
            if (
                weak_palm_dump_no_lower_mouth_geometry
                and not weak_palm_dump_cap_exception_applied
                and confidence > WEAK_PALM_DUMP_NO_LOWER_MOUTH_CAP
            ):
                pre_weak_palm_dump_cap_score = confidence
                weak_palm_dump_no_lower_mouth_cap_penalty = confidence - WEAK_PALM_DUMP_NO_LOWER_MOUTH_CAP
                confidence = WEAK_PALM_DUMP_NO_LOWER_MOUTH_CAP
                reasons.append("weak_palm_dump_no_lower_mouth_geometry_cap")
                penalty_reasons.append(
                    f"weak_palm_dump_no_lower_mouth_geometry_cap -{weak_palm_dump_no_lower_mouth_cap_penalty:.2f}"
                )
            elif weak_palm_dump_cap_exception_applied:
                reasons.append("weak_palm_dump_cap_exception_head_tilt_mouth_activity_withdrawal")
                positive_reasons.append("weak_palm_dump_cap_exception_head_tilt_mouth_activity_withdrawal +0.00")

            occlusion_reasons = []
            if peak_mouth_occlusion_score >= 0.75 and palm_overlap_ratio_of_event >= 0.35:
                mouth_occlusion_penalty = 0.25
            elif peak_mouth_occlusion_score >= OCCLUSION_HEAVY_SCORE and palm_overlap_ratio_of_event >= 0.25:
                mouth_occlusion_penalty = 0.20
            elif peak_mouth_occlusion_score >= OCCLUSION_MODERATE_SCORE and palm_overlap_ratio_of_event >= 0.20:
                mouth_occlusion_penalty = 0.12
            supported_pinch_occlusion_suppression = bool(
                mouth_occlusion_penalty > 0.0
                and event_style == "pinch_delivery"
                and withdrew_enough
                and head_tilt_back_detected
                and palm_lower_mouth_ratio >= 0.50
            )
            if mouth_occlusion_penalty > 0.0 and possible_palm_dump_delivery:
                occlusion_reasons.append("suppressed_for_possible_palm_dump_delivery")
                mouth_occlusion_penalty = 0.0
            elif supported_pinch_occlusion_suppression:
                occlusion_reasons.append("suppressed_for_supported_pinch_delivery")
                reasons.append("mouth_occlusion_suppressed_for_supported_pinch_delivery")
                mouth_occlusion_penalty = 0.0
            if mouth_occlusion_penalty > 0.0:
                confidence -= mouth_occlusion_penalty
                reason = f"mouth_occlusion_penalty -{mouth_occlusion_penalty:.2f}"
                reasons.append("mouth_occlusion_penalty")
                penalty_reasons.append(reason)
                occlusion_reasons.append(
                    f"peak={peak_mouth_occlusion_score:.2f}, palm_overlap_ratio={palm_overlap_ratio_of_event:.2f}"
                )

            unknown_open_mouth_no_delivery_geometry = bool(
                event_style == "unknown"
                and mouth_open_occurred
                and peak_mouth_open_ratio >= 0.30
                and not palm_dump_temporal_order_valid
                and not delivery_like_occlusion
                and palm_lower_mouth_ratio <= 0.0
                and (
                    min_palm_to_lower_mouth_norm is None
                    or min_palm_to_lower_mouth_norm > 1.25
                )
                and not head_tilt_back_detected
            )
            if unknown_open_mouth_no_delivery_geometry and confidence > UNKNOWN_OPEN_MOUTH_NO_DELIVERY_CAP:
                pre_unknown_open_mouth_cap_score = confidence
                unknown_open_mouth_no_delivery_cap_penalty = confidence - UNKNOWN_OPEN_MOUTH_NO_DELIVERY_CAP
                confidence = UNKNOWN_OPEN_MOUTH_NO_DELIVERY_CAP
                reasons.append("unknown_open_mouth_no_delivery_geometry_cap")
                penalty_reasons.append(
                    f"unknown_open_mouth_no_delivery_geometry_cap -{unknown_open_mouth_no_delivery_cap_penalty:.2f}"
                )

            raw_event_score = confidence
            positive_points_total = (
                baseline_contribution
                + mouth_contact_contribution
                + mouth_activity_contribution
                + dwell_contribution
                + trajectory_contribution
                + pill_contribution
                + withdrawal_contribution
                + partial_withdrawal_contribution
                + fingertip_delivery_contribution
                + palm_dump_geometry_reward
            )
            penalty_points_total = (
                short_contact_penalty
                + no_withdrawal_penalty
                + long_dwell_penalty
                + erratic_movement_penalty
                + mouth_occlusion_penalty
                + flat_palm_cover_penalty
                + no_mouth_open_palm_dump_penalty
                + unknown_open_mouth_no_delivery_cap_penalty
                + weak_palm_dump_no_lower_mouth_cap_penalty
            )

            old_confidence = max(0.0, min(raw_event_score, 1.0))

            # Clamp 0-1
            confidence = max(0.0, min(raw_event_score, 1.0))

            if SHOW_DEBUG:
                debug_features = dict(features)
                debug_features["in_mouth_zone"] = in_mouth_zone_occurred
                debug_features["mouth_open"] = mouth_open_occurred
                debug_features["mouth_open_ratio"] = peak_mouth_open_ratio
                self._print_event_debug(
                    hand_id=hand_id,
                    features=debug_features,
                    curr_dist=curr_dist,
                    mouth_contact=peak_mouth_contact,
                    approach_std=approach_std,
                    dwell=dwell,
                    withdrew_enough=withdrew_enough,
                    mouth_contact_contribution=mouth_contact_contribution,
                    dwell_contribution=dwell_contribution,
                    withdrawal_contribution=withdrawal_contribution,
                    old_confidence=old_confidence,
                    new_confidence=confidence,
                    reasons=reasons,
                )

            # ONLY update event confidence when hand leaves mouth
            state.event_confidence = confidence
            state.event_confidence_time = current_time

            if state.event_confidence > self.highest_5s_confidence:
                self.highest_5s_confidence = state.event_confidence
                # print(f"[Info] New highest ingestion confidence: {self.highest_5s_confidence*100:.1f}%")

            if self.stop_on_full_confidence and state.event_confidence >= 1.0:
                self.should_stop = True
                # print("[Info] Stop condition reached: 100% confidence")

            # Track confidence percentage for strong/likely ingestion
            if (
                peak_mouth_contact >= 0.5
                and confidence >= 0.38
                and mouth_open_occurred
                and mouth_open_allowed
                and cooldown_ok
                and not unknown_open_mouth_no_delivery_geometry
                and not (
                    weak_palm_dump_no_lower_mouth_geometry
                    and not weak_palm_dump_cap_exception_applied
                )
            ):
                self.last_event_time = current_time
                self.last_status = "LIKELY_INGESTION"
                event_detected = True

                if self.stop_on_full_confidence and confidence >= 1.0:
                    self.should_stop = True

            event_debug = {
                "hand_id": hand_id,
                "event_detected": event_detected,
                "final_event_confidence": confidence,
                "final_frame_confidence": None,
                "fingertip_to_mouth": curr_dist,
                "mouth_contact": peak_mouth_contact,
                "peak_mouth_contact": peak_mouth_contact,
                "exit_mouth_contact": mouth_contact,
                "mouth_contact_px_based": mouth_contact_px_based,
                "mouth_contact_norm_based": mouth_contact_norm_based,
                "mouth_contact_delta_norm_minus_px": mouth_contact_delta_norm_minus_px,
                "near_mouth_px_based": near_mouth_px_based,
                "near_mouth_norm_based": near_mouth_norm_based,
                "mouth_open": mouth_open_occurred,
                "exit_mouth_open": features.get("mouth_open", False),
                "mouth_open_allowed": mouth_open_allowed,
                "mouth_open_ratio": peak_mouth_open_ratio,
                "peak_mouth_open_ratio": peak_mouth_open_ratio,
                "exit_mouth_open_ratio": features.get("mouth_open_ratio", 0.0),
                "in_mouth_zone": in_mouth_zone_occurred,
                "exit_in_mouth_zone": features.get("in_mouth_zone", False),
                "in_mouth_zone_occurred": in_mouth_zone_occurred,
                "dwell": dwell,
                "withdrew_enough": withdrew_enough,
                "withdrew_enough_norm_based": withdrew_enough_norm_based,
                "withdrew_enough_px_based": withdrew_enough_px_based,
                "withdrawal_delta_norm": withdrawal_delta_norm,
                "avg_approach": avg_approach,
                "approach_std": approach_std,
                "approach_speed_norm": approach_speed_norm,
                "avg_approach_norm": avg_approach_norm,
                "approach_std_norm": approach_std_norm,
                "nearest_pill_dist": features.get("nearest_pill_dist"),
                "pill_detected": state.pill_detected,
                "baseline_contribution": baseline_contribution,
                "mouth_contact_contribution": mouth_contact_contribution,
                "mouth_open_contribution": mouth_open_contribution,
                "dwell_contribution": dwell_contribution,
                "trajectory_contribution": trajectory_contribution,
                "pill_contribution": pill_contribution,
                "withdrawal_contribution": withdrawal_contribution,
                "mouth_activity_contribution": mouth_activity_contribution,
                "fingertip_delivery_contribution": fingertip_delivery_contribution,
                "partial_withdrawal_contribution": partial_withdrawal_contribution,
                "peak_mouth_occlusion_score": peak_mouth_occlusion_score,
                "avg_mouth_occlusion_score": avg_mouth_occlusion_score,
                "palm_overlap_frame_count": palm_overlap_frame_count,
                "palm_overlap_ratio_of_event": palm_overlap_ratio_of_event,
                "mouth_visible_frame_ratio": mouth_visible_frame_ratio,
                "flat_palm_frame_ratio": flat_palm_frame_ratio,
                "pinch_frame_ratio": pinch_frame_ratio,
                "loose_grip_frame_ratio": loose_grip_frame_ratio,
                "holding_object_frame_ratio": holding_object_frame_ratio,
                "possible_palm_dump_delivery": possible_palm_dump_delivery,
                "likely_mouth_cover": likely_mouth_cover,
                "event_style": event_style,
                "mouth_activity_cap_penalty": -mouth_activity_cap_penalty,
                "flat_palm_cover_penalty": -flat_palm_cover_penalty,
                "no_mouth_open_palm_dump_penalty": -no_mouth_open_palm_dump_penalty,
                "no_mouth_open_palm_dump_contradiction": no_mouth_open_palm_dump_contradiction,
                "unknown_open_mouth_no_delivery_geometry": unknown_open_mouth_no_delivery_geometry,
                "unknown_open_mouth_no_delivery_cap_penalty": -unknown_open_mouth_no_delivery_cap_penalty,
                "pre_unknown_open_mouth_cap_score": pre_unknown_open_mouth_cap_score,
                "strong_palm_dump_geometry": strong_palm_dump_geometry,
                "palm_dump_geometry_reward": palm_dump_geometry_reward,
                "weak_palm_dump_no_lower_mouth_geometry": weak_palm_dump_no_lower_mouth_geometry,
                "weak_palm_dump_cap_exception_applied": weak_palm_dump_cap_exception_applied,
                "weak_palm_dump_no_lower_mouth_cap_penalty": -weak_palm_dump_no_lower_mouth_cap_penalty,
                "pre_weak_palm_dump_cap_score": pre_weak_palm_dump_cap_score,
                "mouth_occlusion_penalty": -mouth_occlusion_penalty,
                "supported_pinch_occlusion_suppression": supported_pinch_occlusion_suppression,
                "occlusion_reasons": occlusion_reasons,
                "min_fingertip_to_mouth_norm": min_fingertip_to_mouth_norm,
                "min_palm_to_mouth_norm": min_palm_to_mouth_norm,
                "head_pitch_at_event_start": head_pitch_at_event_start,
                "peak_head_pitch_delta": peak_head_pitch_delta,
                "min_head_pitch_delta": min_head_pitch_delta,
                "head_tilt_back_detected": head_tilt_back_detected,
                "head_tilt_back_frame_count": head_tilt_back_frame_count,
                "palm_center_in_lower_mouth_roi": exit_palm_center_in_lower_mouth_roi,
                "palm_to_lower_mouth_norm": exit_palm_to_lower_mouth_norm,
                "min_palm_to_lower_mouth_norm": min_palm_to_lower_mouth_norm,
                "palm_lower_mouth_frame_count": palm_lower_mouth_frame_count,
                "palm_lower_mouth_ratio": palm_lower_mouth_ratio,
                "flat_palm_lower_mouth_ratio": flat_palm_lower_mouth_ratio,
                "palm_dump_brief_contact": palm_dump_brief_contact,
                "palm_dump_valid_contact_duration": palm_dump_valid_contact_duration,
                "palm_dump_approach_then_withdrawal": palm_dump_approach_then_withdrawal,
                "palm_dump_temporal_order_valid": palm_dump_temporal_order_valid,
                "delivery_like_occlusion": delivery_like_occlusion,
                "cover_like_occlusion": cover_like_occlusion,
                "cover_like_reason": cover_like_reason,
                "partial_withdrawal_seen": partial_withdrawal_seen,
                "positive_points_total": positive_points_total,
                "short_contact_penalty": -short_contact_penalty,
                "no_withdrawal_penalty": -no_withdrawal_penalty,
                "long_dwell_penalty": -long_dwell_penalty,
                "erratic_movement_penalty": -erratic_movement_penalty,
                "penalty_points_total": -penalty_points_total,
                "raw_event_score": raw_event_score,
                "positive_reasons": positive_reasons,
                "penalty_reasons": penalty_reasons,
                "reasons": reasons.copy(),
                "status": self.last_status,
            }

            state.at_mouth_start_time = None
            state.was_near_mouth = False
            state.last_contact_dist = None
            state.last_contact_dist_norm = None
            state.peak_mouth_contact = 0.0
            state.in_mouth_zone_occurred = False
            state.mouth_open_occurred = False
            state.peak_mouth_open_ratio = 0.0
            state.peak_mouth_occlusion_score = 0.0
            state.mouth_occlusion_score_sum = 0.0
            state.mouth_occlusion_frame_count = 0
            state.palm_overlap_frame_count = 0
            state.mouth_visible_frame_count = 0
            state.flat_palm_overlap_frame_count = 0
            state.flat_palm_frame_count = 0
            state.pinch_frame_count = 0
            state.loose_grip_frame_count = 0
            state.holding_object_frame_count = 0
            state.min_fingertip_to_mouth_norm = None
            state.min_palm_to_mouth_norm = None
            state.min_palm_to_lower_mouth_norm = None
            state.partial_withdrawal_seen = False
            state.head_pitch_at_event_start = None
            state.peak_head_pitch_delta = 0.0
            state.min_head_pitch_delta = 0.0
            state.head_tilt_back_detected = False
            state.head_tilt_back_frame_count = 0
            state.palm_lower_mouth_frame_count = 0
            state.flat_palm_lower_mouth_frame_count = 0

        # Frame-level confidence: conservative blend requiring actual behavior

        time_since_event = current_time - state.event_confidence_time
        event_decay = max(0.0, state.event_confidence * (1.0 - time_since_event * 0.3))  # Decay faster (over 3s)
        
        frame_confidence = event_decay * 0.8  # Even decayed event confidence is reduced

        # Basic presence signals
        if near_mouth:
            frame_confidence += 0.06
        mouth_open_frame_allowed = mouth_contact > 0.05 or features.get("in_mouth_zone", False) or state.in_mouth_zone_occurred
        if features.get("mouth_open", False) and mouth_open_frame_allowed:
            frame_confidence += 0.05

        # Stronger ingestion signals are now based on merged mouth contact rather than hold type.
        if mouth_contact >= 0.5 and features.get("mouth_open", False):
            frame_confidence += 0.12
        if features.get("nearest_pill_dist") is not None and features["nearest_pill_dist"] < 50:
            frame_confidence += 0.15

        # Pill detected flag bonus
        if state.pill_detected and features.get("in_mouth_zone", False):
            frame_confidence += 0.06

        # Spatial consistency boost: if pills detected in same area repeatedly, boost confidence
        # if state.pill_detected and state.pill_positions and len(state.pill_positions) >= 3:
        #     spatial_consistency = self.compute_pill_spatial_consistency(state.pill_positions)
        #     if spatial_consistency > 0.5:
        #         # stronger consistency boost
        #         frame_confidence += 0.35 * spatial_consistency
        #         # print(f"[Spatial] Consistency={spatial_consistency:.2f}, boost={0.35*spatial_consistency:.3f}")

        # at least keep confidence nonzero when pill is suspected
        if state.pill_detected:
            frame_confidence = max(frame_confidence, 0.30)
        
        # Keep a minimum confidence while pill is held in tracked hand
        if state.pill_detected:
            frame_confidence = max(frame_confidence, 0.70)

        # Clamp to 0-1 and assign
        state.frame_confidence = max(0.0, min(frame_confidence, 1.0))

        if self.print_frame_confidence:
            print(f"[{hand_id}] Frame confidence: {state.frame_confidence * 100:.1f}%")

        if event_detected:
            if self.print_frame_confidence:
                print(f"[{hand_id}] Event detected. Final frame confidence: {state.frame_confidence * 100:.1f}%")

        if event_debug is not None:
            event_debug["final_frame_confidence"] = state.frame_confidence

        frame_debug = {
            "hand_id": hand_id,
            "frame_confidence": state.frame_confidence,
            "event_confidence": state.event_confidence,
            "fingertip_to_mouth": curr_dist,
            "approach_speed": approach_speed,
            "approach_speed_px_based": approach_speed_px_based,
            "approach_speed_norm": approach_speed_norm,
            "avg_approach": avg_approach,
            "approach_std": approach_std,
            "avg_approach_norm": avg_approach_norm,
            "approach_std_norm": approach_std_norm,
            "is_approaching": is_approaching,
            "near_mouth": near_mouth,
            "near_mouth_px_based": near_mouth_px_based,
            "near_mouth_norm_based": near_mouth_norm_based,
            "mouth_contact": mouth_contact,
            "mouth_contact_px_based": mouth_contact_px_based,
            "mouth_contact_norm_based": mouth_contact_norm_based,
            "mouth_contact_delta_norm_minus_px": mouth_contact_delta_norm_minus_px,
            "peak_mouth_contact": state.peak_mouth_contact,
            "in_mouth_zone_occurred": state.in_mouth_zone_occurred,
            "mouth_open_occurred": state.mouth_open_occurred,
            "peak_mouth_open_ratio": state.peak_mouth_open_ratio,
            "in_mouth_zone": features.get("in_mouth_zone", False),
            "mouth_open": features.get("mouth_open", False),
            "mouth_open_allowed": mouth_open_frame_allowed,
            "mouth_open_ratio": features.get("mouth_open_ratio", 0.0),
            "nearest_pill_dist": features.get("nearest_pill_dist"),
            "pinch": features.get("pinch", False),
            "loose_grip": features.get("loose_grip", False),
            "flat_palm": features.get("flat_palm", False),
            "holding_object": features.get("holding_object", False),
            "hold_type": features.get("hold_type", "none"),
            "pinch_ratio": features.get("pinch_ratio"),
            "flat_palm_ratio": features.get("flat_palm_ratio"),
            "extended_count": features.get("extended_count"),
            "fist": features.get("fist", False),
            "hand_bbox_mouth_overlap_ratio": features.get("hand_bbox_mouth_overlap_ratio"),
            "palm_center_in_mouth_roi": features.get("palm_center_in_mouth_roi", False),
            "palm_to_mouth_dist": features.get("palm_to_mouth_dist"),
            "palm_to_mouth_norm": features.get("palm_to_mouth_norm"),
            "fingertip_to_mouth_norm": features.get("fingertip_to_mouth_norm"),
            "palm_vs_fingertip_mouth_delta": features.get("palm_vs_fingertip_mouth_delta"),
            "head_pitch_proxy": features.get("head_pitch_proxy"),
            "head_face_height": features.get("head_face_height"),
            "head_eye_width": features.get("head_eye_width"),
            "palm_center_in_lower_mouth_roi": features.get("palm_center_in_lower_mouth_roi", False),
            "palm_to_lower_mouth_dist": features.get("palm_to_lower_mouth_dist"),
            "palm_to_lower_mouth_norm": features.get("palm_to_lower_mouth_norm"),
            "hand_center_x_offset_from_mouth_norm": features.get("hand_center_x_offset_from_mouth_norm"),
            "side_face_linger_score": (features.get("hand_center_x_offset_from_mouth_norm") or 0.0) * dwell_so_far,
            "mouth_occlusion_score": features.get("mouth_occlusion_score", 0.0),
            "mouth_visible_during_contact": features.get("mouth_visible_during_contact", True),
            "occlusion_type": features.get("occlusion_type", "none"),
            "pill_detected": state.pill_detected,
            "was_near_mouth": state.was_near_mouth,
            "dwell_so_far": dwell_so_far,
            "event_detected": event_detected,
            "status": self.last_status,
        }

        if state.frame_confidence > self.highest_5s_confidence:
            self.highest_5s_confidence = state.frame_confidence
            # print(f"[Info] New highest ingestion confidence: {self.highest_5s_confidence*100:.1f}%")

        if self.stop_on_full_confidence and state.frame_confidence >= 1.0:
            self.should_stop = True
            # print("[Info] Stop condition reached: 100% confidence")

        state.prev_mouth_dist = curr_dist
        state.prev_mouth_dist_norm = curr_dist_norm
        state.prev_index_tip = features["index_tip"]

        return {
            "frame": frame_debug,
            "event": event_debug,
        }

    def cleanup_stale_tracks(self, current_time: float, max_age: float = 1.0):
        stale_keys = [
            k for k, v in self.hand_states.items()
            if current_time - v.last_seen_time > max_age
        ]
        for k in stale_keys:
            del self.hand_states[k]


# =========================================================
# Drawing
# =========================================================
def draw_mouth_geometry(frame, mouth_geom):
    x1, y1, x2, y2 = mouth_geom["rect"]
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

    lower_rect = mouth_geom.get("lower_rect")
    if lower_rect is not None:
        lx1, ly1, lx2, ly2 = lower_rect
        cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), (0, 165, 255), 2)

    cv2.circle(frame, mouth_geom["center"], 4, (0, 255, 255), -1)
    cv2.line(frame, mouth_geom["left"], mouth_geom["right"], (255, 255, 0), 2)
    cv2.line(frame, mouth_geom["upper"], mouth_geom["lower"], (255, 255, 0), 2)


def draw_hand_features(frame, hand_id, features, mouth_center):
    thumb_tip = features["thumb_tip"]
    index_tip = features["index_tip"]
    middle_tip = features["middle_tip"]
    palm_center = features["palm_center"]

    cv2.circle(frame, thumb_tip, 5, (255, 0, 255), -1)
    cv2.circle(frame, index_tip, 5, (0, 255, 0), -1)
    cv2.circle(frame, middle_tip, 5, (255, 120, 0), -1)
    cv2.circle(frame, palm_center, 5, (150, 255, 150), -1)
    cv2.line(frame, index_tip, mouth_center, (0, 200, 255), 2)

    label = hand_id
    cv2.putText(
        frame,
        label,
        (index_tip[0] + 8, index_tip[1] - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def draw_status(frame, detector: PillIngestionDetector, fps: float, pill_detections: List[Tuple[int, int, int, int]]):
    h, _ = frame.shape[:2]

    cv2.rectangle(frame, (10, 10), (520, 160), (0, 0, 0), -1)
    cv2.putText(
        frame,
        f"Status: {detector.last_status}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"YOLO pill detection: {'OFF' if not YOLO_PILL_DETECTION_ENABLED else f'ON ({len(pill_detections)})'}",
        (20, 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def draw_pill_detections(frame, pill_detections):
    for box in pill_detections:
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)
        cv2.putText(frame, "Pill", (center_x + 10, center_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)


# =========================================================
# Main runner
# =========================================================
def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera.")

    detector = PillIngestionDetector()
    prev_time = time.time()

    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh, mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=MAX_HANDS,
        model_complexity=1,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3,
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            face_results = face_mesh.process(rgb)
            hand_results = hands.process(rgb)

            current_time = time.time()
            fps = 1.0 / max(1e-6, current_time - prev_time)
            prev_time = current_time

            mouth_geom = None
            pill_detections = []

            # Face / mouth
            if face_results.multi_face_landmarks:
                face_landmarks = face_results.multi_face_landmarks[0]
                mouth_geom = detector.compute_mouth_geometry(face_landmarks, width, height)

                if DRAW_LANDMARKS:
                    mp_drawing.draw_landmarks(
                        frame,
                        face_landmarks,
                        mp_face_mesh.FACEMESH_LIPS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp.solutions.drawing_styles.get_default_face_mesh_tesselation_style()
                    )

                draw_mouth_geometry(frame, mouth_geom)

            # Hands / logic
            if mouth_geom is not None and hand_results.multi_hand_landmarks:
                for i, hand_landmarks in enumerate(hand_results.multi_hand_landmarks):
                    hand_id = hand_label_from_index(i)

                    features = detector.compute_hand_features(
                        hand_landmarks,
                        mouth_geom,
                        width,
                        height,
                        pill_detections,
                    )

                    # YOLO pill detection is commented out for the default runtime path because
                    # it adds significant cost and the current confidence design is behavior-first.
                    # Re-enable this block only if object verification becomes necessary.
                    #
                    # if YOLO_PILL_DETECTION_ENABLED and detector.model is not None:
                    #     x1, y1, x2, y2 = detector.compute_hand_roi(hand_landmarks, width, height, ROI_PAD)
                    #     roi = frame[y1:y2, x1:x2]
                    #     if roi.size > 0:
                    #         pill_results = detector.model.predict(
                    #             source=roi,
                    #             conf=PILL_CONFIDENCE_THRESHOLD,
                    #             verbose=False
                    #         )
                    #
                    #         for result in pill_results:
                    #             if result.boxes is not None:
                    #                 for box in result.boxes:
                    #                     box_conf = float(box.conf[0].cpu().numpy()) if hasattr(box, 'conf') else 1.0
                    #                     if box_conf < PILL_CONFIDENCE_THRESHOLD:
                    #                         continue
                    #
                    #                     bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy()
                    #                     width_box = bx2 - bx1
                    #                     height_box = by2 - by1
                    #                     box_area = width_box * height_box
                    #                     roi_area = max(1, roi.shape[0] * roi.shape[1])
                    #                     if box_area > 0.25 * roi_area or box_area < 20:
                    #                         continue
                    #
                    #                     fx1 = int(bx1 + x1)
                    #                     fy1 = int(by1 + y1)
                    #                     fx2 = int(bx2 + x1)
                    #                     fy2 = int(by2 + y1)
                    #                     pill_detections.append((fx1, fy1, fx2, fy2))

                    detector.update_hand_state(
                        hand_id=hand_id,
                        features=features,
                        current_time=current_time,
                    )

                    if DRAW_LANDMARKS:
                        mp_drawing.draw_landmarks(
                            frame,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS
                        )

                    state = detector.hand_states.get(hand_id)
                    draw_hand_features(frame, hand_id, features, mouth_geom["center"])

                    if SHOW_DEBUG:
                        debug_y = 190 + i * 100
                        cv2.putText(
                            frame,
                            f"{hand_id}: mouth_zone={features['in_mouth_zone']} mouth_open={features['mouth_open']}",
                            (20, debug_y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (255, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )
                        cv2.putText(
                            frame,
                            f"dist={features['fingertip_to_mouth']:.1f} pill_dist={features.get('nearest_pill_dist', 'N/A')}",
                            (20, debug_y + 24),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (255, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )
                        if state is not None:
                            cv2.putText(
                                frame,
                                f"Event confidence={state.event_confidence * 100:.1f}%",
                                (20, debug_y + 48),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (0, 255, 255),
                                2,
                                cv2.LINE_AA,
                            )
                            cv2.putText(
                                frame,
                                f"Frame confidence={state.frame_confidence * 100:.1f}% | Pill={state.pill_detected}",
                                (20, debug_y + 72),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (0, 200, 255),
                                2,
                                cv2.LINE_AA,
                            )


            detector.cleanup_stale_tracks(current_time)
            draw_status(frame, detector, fps, pill_detections)
            draw_pill_detections(frame, pill_detections)

            cv2.putText(
                frame,
                "Press Q to quit",
                (frame.shape[1] - 160, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Likely Pill Ingestion Detector v3", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

    print(f"\nconfidence: {detector.highest_5s_confidence*100:.1f}%")


if __name__ == "__main__":
    main()
