from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    from openpyxl import Workbook, load_workbook
except ModuleNotFoundError:
    Workbook = None
    load_workbook = None


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
EXPERIMENT_LABEL = "feature2e"
DEFAULT_OUTPUT = Path(f"{EXPERIMENT_LABEL}.xlsx")
DEFAULT_THRESHOLD = 0.50
FRAME_DEBUG_MIN_CONFIDENCE = 0.10
DECISION_RULE_TEXT = ">=60 TRUE; 50-59 uncertain leaning TRUE; 40-49 uncertain leaning FALSE; <40 FALSE"


def sheet_title(base_name: str) -> str:
    return f"{EXPERIMENT_LABEL} {base_name}"[:31]


SUMMARY_HEADERS = [
    "run_id",
    "processed_at",
    "video_name",
    "video_path",
    "actual",
    "predicted",
    "result",
    "final_accuracy",
    "prediction_threshold",
    "prediction_reason",
    "score_math",
    "best_event_confidence",
    "best_frame_confidence",
    "event_count",
    "detected_event_count",
    "completed_event_count",
    "event_timestamps",
    "duration_seconds",
    "total_frames",
    "fps",
    "output_band",
    "output_label",
    "is_uncertain",
    "decision_rule",
]


FEATURE_HEADERS = [
    "run_id",
    "video_name",
    "actual",
    "predicted",
    "result",
    "prediction_threshold",
    "prediction_reason",
    "best_event_confidence",
    "best_frame_confidence",
    "detected_event_count",
    "completed_event_count",
    "max_mouth_contact",
    "max_peak_mouth_contact",
    "avg_mouth_contact",
    "max_mouth_open_ratio",
    "max_dwell_so_far",
    "max_dwell_event",
    "min_fingertip_to_mouth",
    "max_approach_speed",
    "avg_approach_speed",
    "avg_approach_std",
    "withdrawal_detected",
    "frames_in_mouth_zone",
    "frames_near_mouth",
    "frames_mouth_open",
    "mouth_detected_frames",
    "hand_detected_frames",
    "analyzed_hand_frames",
    "total_frames",
    "output_band",
    "output_label",
    "is_uncertain",
    "decision_rule",
]


EVENT_HEADERS = [
    "run_id",
    "video_name",
    "actual",
    "predicted",
    "result",
    "event_time",
    "event_detected",
    "final_event_confidence",
    "final_frame_confidence",
    "raw_event_score",
    "positive_points_total",
    "penalty_points_total",
    "score_math",
    "positive_reasons",
    "penalty_reasons",
    "baseline_points",
    "mouth_contact_points",
    "mouth_open_points",
    "dwell_points",
    "trajectory_points",
    "pill_points",
    "withdrawal_points",
    "short_contact_penalty_points",
    "no_withdrawal_penalty_points",
    "long_dwell_penalty_points",
    "erratic_movement_penalty_points",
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
    "flat_palm_frame_ratio",
    "pinch_frame_ratio",
    "loose_grip_frame_ratio",
    "holding_object_frame_ratio",
    "possible_palm_dump_delivery",
    "likely_mouth_cover",
    "event_style",
    "mouth_activity_cap_points",
    "flat_palm_cover_penalty_points",
    "no_mouth_open_palm_dump_penalty_points",
    "no_mouth_open_palm_dump_contradiction",
    "unknown_open_mouth_no_delivery_geometry",
    "unknown_open_mouth_no_delivery_cap_points",
    "pre_unknown_open_mouth_cap_score",
    "strong_palm_dump_geometry",
    "palm_dump_geometry_reward_points",
    "weak_palm_dump_no_lower_mouth_geometry",
    "weak_palm_dump_no_lower_mouth_cap_points",
    "pre_weak_palm_dump_cap_score",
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
    "dwell",
    "mouth_contact",
    "peak_mouth_contact",
    "exit_mouth_contact",
    "mouth_open",
    "exit_mouth_open",
    "mouth_open_allowed",
    "mouth_open_ratio",
    "peak_mouth_open_ratio",
    "exit_mouth_open_ratio",
    "in_mouth_zone",
    "exit_in_mouth_zone",
    "in_mouth_zone_occurred",
    "withdrew_enough",
    "avg_approach",
    "approach_std",
    "fingertip_to_mouth",
    "nearest_pill_dist",
    "pill_detected",
    "mouth_contact_contribution",
    "dwell_contribution",
    "withdrawal_contribution",
    "reasons",
    "status",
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
    "output_band",
    "output_label",
    "is_uncertain",
    "decision_rule",
]


FRAME_HEADERS = [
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
    "pinch",
    "loose_grip",
    "flat_palm",
    "holding_object",
    "hold_type",
    "pinch_ratio",
    "flat_palm_ratio",
    "extended_count",
    "fist",
    "hand_bbox_mouth_overlap_ratio",
    "palm_center_in_mouth_roi",
    "palm_to_mouth_dist",
    "palm_to_mouth_norm",
    "fingertip_to_mouth_norm",
    "palm_vs_fingertip_mouth_delta",
    "mouth_occlusion_score",
    "mouth_visible_during_contact",
    "occlusion_type",
    "head_pitch_proxy",
    "head_face_height",
    "head_eye_width",
    "palm_center_in_lower_mouth_roi",
    "palm_to_lower_mouth_dist",
    "palm_to_lower_mouth_norm",
    "hand_center_x_offset_from_mouth_norm",
    "side_face_linger_score",
]


def classify_output_band(confidence: float) -> Dict[str, Any]:
    confidence = float(confidence or 0.0)
    if confidence >= 0.60:
        output_band = "likely_true"
        output_label = "TRUE"
        is_uncertain = False
    elif confidence >= 0.50:
        output_band = "uncertain_leaning_true"
        output_label = "UNCERTAIN_TRUE"
        is_uncertain = True
    elif confidence >= 0.40:
        output_band = "uncertain_leaning_false"
        output_label = "UNCERTAIN_FALSE"
        is_uncertain = True
    else:
        output_band = "not_detected"
        output_label = "FALSE"
        is_uncertain = False
    return {
        "output_band": output_band,
        "output_label": output_label,
        "is_uncertain": is_uncertain,
        "decision_rule": DECISION_RULE_TEXT,
    }


def pct(value: Optional[float]) -> float:
    if value is None:
        return 0.0
    return round(float(value) * 100.0, 1)


def rounded(value: Optional[float], digits: int = 3) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return round(float(value), digits)


def average(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return 0.0
    return sum(values) / len(values)


def format_timestamp(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    minutes = int(seconds // 60)
    remaining = seconds - minutes * 60
    return f"{minutes:02d}:{remaining:05.2f}"


def format_score_math(event_debug: Dict[str, Any]) -> str:
    positive_reasons = event_debug.get("positive_reasons") or []
    penalty_reasons = event_debug.get("penalty_reasons") or []
    parts = list(positive_reasons) + list(penalty_reasons)

    raw_score = pct(event_debug.get("raw_event_score", event_debug.get("final_event_confidence", 0.0)))
    final_score = pct(event_debug.get("final_event_confidence", 0.0))

    if not parts:
        return f"raw {raw_score:.1f}% -> final {final_score:.1f}%"

    return f"{'; '.join(parts)} = raw {raw_score:.1f}% -> final {final_score:.1f}%"


def list_videos(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )


def load_or_create_workbook(path: Path) -> Any:
    if Workbook is None or load_workbook is None:
        raise RuntimeError("openpyxl is not available in this Python environment.")
    if path.exists():
        return load_workbook(path)
    wb = Workbook()
    wb.active.title = sheet_title("Video Summary")
    return wb


def get_summary_sheet(wb: Any) -> Any:
    summary_title = sheet_title("Video Summary")
    if summary_title in wb.sheetnames:
        return wb[summary_title]

    for default_name in ("Sheet1", "Sheet"):
        if default_name in wb.sheetnames:
            ws = wb[default_name]
            has_data_rows = ws.max_row > 1
            if not has_data_rows:
                ws.title = summary_title
                return ws

    return wb.create_sheet(summary_title)


def prepare_sheet(ws: Any, headers: List[str]) -> None:
    existing_headers = [cell.value for cell in ws[1]]
    has_only_empty_default_row = ws.max_row == 1 and all(value is None for value in existing_headers)
    has_header_only = ws.max_row == 1

    if has_only_empty_default_row or has_header_only:
        ws.delete_rows(1)
        ws.append(headers)
        return

    existing_headers = [cell.value for cell in ws[1]]
    for header in headers:
        if header not in existing_headers:
            ws.cell(row=1, column=ws.max_column + 1, value=header)
            existing_headers.append(header)


def append_dict_rows(ws: Any, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    headers = [cell.value for cell in ws[1]]
    for row in rows:
        ws.append([row.get(header) for header in headers])


def style_sheet(ws: Any) -> None:
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for column_cells in ws.columns:
        header = str(column_cells[0].value or "")
        width = min(max(len(header) + 2, 12), 42)
        ws.column_dimensions[column_cells[0].column_letter].width = width


def result_label(actual: bool, predicted: bool) -> str:
    if actual and predicted:
        return "TP"
    if actual and not predicted:
        return "FN"
    if not actual and predicted:
        return "FP"
    return "TN"


def analyze_video(
    video_path: Path,
    actual: bool,
    run_id: str,
    processed_at: str,
    threshold: float,
    write_frame_debug: bool,
    flip_frames: bool,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    import cv2
    import mediapipe as mp
    import old

    old.SHOW_DEBUG = False
    detector = old.PillIngestionDetector(print_frame_confidence=False)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0.0 or math.isnan(fps):
        fps = 30.0

    total_frames = 0
    mouth_detected_frames = 0
    hand_detected_frames = 0
    analyzed_hand_frames = 0

    max_frame_confidence = 0.0
    max_event_confidence = 0.0
    max_mouth_contact = 0.0
    max_peak_mouth_contact = 0.0
    max_mouth_open_ratio = 0.0
    max_dwell_so_far = 0.0
    max_dwell_event = 0.0
    min_fingertip_to_mouth: Optional[float] = None
    max_approach_speed = 0.0
    withdrawal_detected = False

    mouth_contacts: List[float] = []
    approach_speeds: List[float] = []
    approach_stds: List[float] = []
    event_times: List[float] = []
    event_rows: List[Dict[str, Any]] = []
    frame_rows: List[Dict[str, Any]] = []

    frames_in_mouth_zone = 0
    frames_near_mouth = 0
    frames_mouth_open = 0

    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh, mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=old.MAX_HANDS,
        model_complexity=1,
        min_detection_confidence=0.3,
        min_tracking_confidence=0.3,
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if flip_frames:
                frame = cv2.flip(frame, 1)

            timestamp = total_frames / fps
            total_frames += 1

            height, width = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_results = face_mesh.process(rgb)
            hand_results = hands.process(rgb)

            mouth_geom = None
            if face_results.multi_face_landmarks:
                mouth_detected_frames += 1
                mouth_geom = detector.compute_mouth_geometry(
                    face_results.multi_face_landmarks[0],
                    width,
                    height,
                )

            if hand_results.multi_hand_landmarks:
                hand_detected_frames += 1

            if mouth_geom is not None and hand_results.multi_hand_landmarks:
                for hand_index, hand_landmarks in enumerate(hand_results.multi_hand_landmarks):
                    hand_id = old.hand_label_from_index(hand_index)
                    features = detector.compute_hand_features(
                        hand_landmarks,
                        mouth_geom,
                        width,
                        height,
                        pill_detections=[],
                    )
                    update = detector.update_hand_state(
                        hand_id=hand_id,
                        features=features,
                        current_time=timestamp,
                    )
                    if update is None:
                        continue

                    analyzed_hand_frames += 1
                    frame_debug = update["frame"]
                    frame_confidence = float(frame_debug["frame_confidence"])
                    max_frame_confidence = max(max_frame_confidence, frame_confidence)
                    max_mouth_contact = max(max_mouth_contact, float(frame_debug["mouth_contact"]))
                    max_peak_mouth_contact = max(max_peak_mouth_contact, float(frame_debug.get("peak_mouth_contact", 0.0)))
                    max_mouth_open_ratio = max(max_mouth_open_ratio, float(frame_debug["mouth_open_ratio"]))
                    max_dwell_so_far = max(max_dwell_so_far, float(frame_debug["dwell_so_far"]))
                    max_approach_speed = max(max_approach_speed, float(frame_debug["approach_speed"]))

                    fingertip_to_mouth = float(frame_debug["fingertip_to_mouth"])
                    if min_fingertip_to_mouth is None:
                        min_fingertip_to_mouth = fingertip_to_mouth
                    else:
                        min_fingertip_to_mouth = min(min_fingertip_to_mouth, fingertip_to_mouth)

                    mouth_contacts.append(float(frame_debug["mouth_contact"]))
                    approach_speeds.append(float(frame_debug["approach_speed"]))
                    approach_stds.append(float(frame_debug["approach_std"]))

                    if frame_debug["in_mouth_zone"]:
                        frames_in_mouth_zone += 1
                    if frame_debug["near_mouth"]:
                        frames_near_mouth += 1
                    if frame_debug["mouth_open"]:
                        frames_mouth_open += 1

                    is_interesting_frame = (
                        frame_confidence >= FRAME_DEBUG_MIN_CONFIDENCE
                        or frame_debug["near_mouth"]
                        or frame_debug["in_mouth_zone"]
                        or frame_debug["event_detected"]
                    )
                    if write_frame_debug and is_interesting_frame:
                        frame_rows.append(
                            {
                                "run_id": run_id,
                                "video_name": video_path.name,
                                "actual": "TRUE" if actual else "FALSE",
                                "frame_number": total_frames,
                                "timestamp": format_timestamp(timestamp),
                                "hand_id": frame_debug["hand_id"],
                                "frame_confidence": pct(frame_debug["frame_confidence"]),
                                "event_confidence": pct(frame_debug["event_confidence"]),
                                "fingertip_to_mouth": rounded(frame_debug["fingertip_to_mouth"]),
                                "approach_speed": rounded(frame_debug["approach_speed"]),
                                "avg_approach": rounded(frame_debug["avg_approach"]),
                                "approach_std": rounded(frame_debug["approach_std"]),
                                "is_approaching": frame_debug["is_approaching"],
                                "near_mouth": frame_debug["near_mouth"],
                                "mouth_contact": rounded(frame_debug["mouth_contact"]),
                                "peak_mouth_contact": rounded(frame_debug.get("peak_mouth_contact")),
                                "in_mouth_zone_occurred": frame_debug.get("in_mouth_zone_occurred"),
                                "mouth_open_occurred": frame_debug.get("mouth_open_occurred"),
                                "peak_mouth_open_ratio": rounded(frame_debug.get("peak_mouth_open_ratio")),
                                "in_mouth_zone": frame_debug["in_mouth_zone"],
                                "mouth_open": frame_debug["mouth_open"],
                                "mouth_open_allowed": frame_debug.get("mouth_open_allowed"),
                                "mouth_open_ratio": rounded(frame_debug["mouth_open_ratio"]),
                                "nearest_pill_dist": rounded(frame_debug["nearest_pill_dist"]),
                                "pinch": frame_debug.get("pinch", False),
                                "loose_grip": frame_debug.get("loose_grip", False),
                                "flat_palm": frame_debug.get("flat_palm", False),
                                "holding_object": frame_debug.get("holding_object", False),
                                "hold_type": frame_debug.get("hold_type", "none"),
                                "pinch_ratio": rounded(frame_debug.get("pinch_ratio")),
                                "flat_palm_ratio": rounded(frame_debug.get("flat_palm_ratio")),
                                "extended_count": frame_debug.get("extended_count"),
                                "fist": frame_debug.get("fist", False),
                                "hand_bbox_mouth_overlap_ratio": rounded(frame_debug.get("hand_bbox_mouth_overlap_ratio")),
                                "palm_center_in_mouth_roi": frame_debug.get("palm_center_in_mouth_roi", False),
                                "palm_to_mouth_dist": rounded(frame_debug.get("palm_to_mouth_dist")),
                                "palm_to_mouth_norm": rounded(frame_debug.get("palm_to_mouth_norm")),
                                "fingertip_to_mouth_norm": rounded(frame_debug.get("fingertip_to_mouth_norm")),
                                "palm_vs_fingertip_mouth_delta": rounded(frame_debug.get("palm_vs_fingertip_mouth_delta")),
                                "mouth_occlusion_score": rounded(frame_debug.get("mouth_occlusion_score")),
                                "mouth_visible_during_contact": frame_debug.get("mouth_visible_during_contact", True),
                                "occlusion_type": frame_debug.get("occlusion_type", "none"),
                                "head_pitch_proxy": rounded(frame_debug.get("head_pitch_proxy")),
                                "head_face_height": rounded(frame_debug.get("head_face_height")),
                                "head_eye_width": rounded(frame_debug.get("head_eye_width")),
                                "palm_center_in_lower_mouth_roi": frame_debug.get("palm_center_in_lower_mouth_roi", False),
                                "palm_to_lower_mouth_dist": rounded(frame_debug.get("palm_to_lower_mouth_dist")),
                                "palm_to_lower_mouth_norm": rounded(frame_debug.get("palm_to_lower_mouth_norm")),
                                "hand_center_x_offset_from_mouth_norm": rounded(frame_debug.get("hand_center_x_offset_from_mouth_norm")),
                                "side_face_linger_score": rounded(frame_debug.get("side_face_linger_score")),
                                "pill_detected": frame_debug["pill_detected"],
                                "was_near_mouth": frame_debug["was_near_mouth"],
                                "dwell_so_far": rounded(frame_debug["dwell_so_far"]),
                                "event_detected": frame_debug["event_detected"],
                                "status": frame_debug["status"],
                                "mouth_contact_px_based": rounded(frame_debug.get("mouth_contact_px_based")),
                                "mouth_contact_norm_based": rounded(frame_debug.get("mouth_contact_norm_based")),
                                "mouth_contact_delta_norm_minus_px": rounded(frame_debug.get("mouth_contact_delta_norm_minus_px")),
                                "near_mouth_px_based": frame_debug.get("near_mouth_px_based"),
                                "near_mouth_norm_based": frame_debug.get("near_mouth_norm_based"),
                                "approach_speed_norm": rounded(frame_debug.get("approach_speed_norm")),
                                "avg_approach_norm": rounded(frame_debug.get("avg_approach_norm")),
                                "approach_std_norm": rounded(frame_debug.get("approach_std_norm")),
                                "withdrawal_delta_norm": None,
                                "withdrew_enough_norm_based": None,
                                "withdrew_enough_px_based": None,
                            }
                        )

                    event_debug = update["event"]
                    if event_debug is not None:
                        max_event_confidence = max(
                            max_event_confidence,
                            float(event_debug["final_event_confidence"]),
                        )
                        max_dwell_event = max(max_dwell_event, float(event_debug["dwell"]))
                        withdrawal_detected = withdrawal_detected or bool(event_debug["withdrew_enough"])
                        if event_debug["event_detected"]:
                            event_times.append(timestamp)

                        event_rows.append(
                            {
                                "run_id": run_id,
                                "video_name": video_path.name,
                                "actual": "TRUE" if actual else "FALSE",
                                "predicted": None,
                                "result": None,
                                "event_time": format_timestamp(timestamp),
                                "event_detected": event_debug["event_detected"],
                                "final_event_confidence": pct(event_debug["final_event_confidence"]),
                                "final_frame_confidence": pct(event_debug["final_frame_confidence"]),
                                "raw_event_score": pct(event_debug.get("raw_event_score", event_debug["final_event_confidence"])),
                                "positive_points_total": pct(event_debug.get("positive_points_total", 0.0)),
                                "penalty_points_total": pct(event_debug.get("penalty_points_total", 0.0)),
                                "score_math": format_score_math(event_debug),
                                "positive_reasons": ", ".join(event_debug.get("positive_reasons", [])),
                                "penalty_reasons": ", ".join(event_debug.get("penalty_reasons", [])),
                                "baseline_points": pct(event_debug.get("baseline_contribution", 0.0)),
                                "mouth_contact_points": pct(event_debug.get("mouth_contact_contribution", 0.0)),
                                "mouth_open_points": pct(event_debug.get("mouth_open_contribution", 0.0)),
                                "dwell_points": pct(event_debug.get("dwell_contribution", 0.0)),
                                "trajectory_points": pct(event_debug.get("trajectory_contribution", 0.0)),
                                "pill_points": pct(event_debug.get("pill_contribution", 0.0)),
                                "withdrawal_points": pct(event_debug.get("withdrawal_contribution", 0.0)),
                                "short_contact_penalty_points": pct(event_debug.get("short_contact_penalty", 0.0)),
                                "no_withdrawal_penalty_points": pct(event_debug.get("no_withdrawal_penalty", 0.0)),
                                "long_dwell_penalty_points": pct(event_debug.get("long_dwell_penalty", 0.0)),
                                "erratic_movement_penalty_points": pct(event_debug.get("erratic_movement_penalty", 0.0)),
                                "peak_mouth_occlusion_score": rounded(event_debug.get("peak_mouth_occlusion_score")),
                                "avg_mouth_occlusion_score": rounded(event_debug.get("avg_mouth_occlusion_score")),
                                "palm_overlap_frame_count": event_debug.get("palm_overlap_frame_count"),
                                "palm_overlap_ratio_of_event": rounded(event_debug.get("palm_overlap_ratio_of_event")),
                                "mouth_visible_frame_ratio": rounded(event_debug.get("mouth_visible_frame_ratio")),
                                "mouth_activity_points": pct(event_debug.get("mouth_activity_contribution", 0.0)),
                                "fingertip_delivery_points": pct(event_debug.get("fingertip_delivery_contribution", 0.0)),
                                "mouth_occlusion_penalty_points": pct(event_debug.get("mouth_occlusion_penalty", 0.0)),
                                "partial_withdrawal_points": pct(event_debug.get("partial_withdrawal_contribution", 0.0)),
                                "occlusion_reasons": ", ".join(event_debug.get("occlusion_reasons", [])),
                                "flat_palm_frame_ratio": rounded(event_debug.get("flat_palm_frame_ratio")),
                                "pinch_frame_ratio": rounded(event_debug.get("pinch_frame_ratio")),
                                "loose_grip_frame_ratio": rounded(event_debug.get("loose_grip_frame_ratio")),
                                "holding_object_frame_ratio": rounded(event_debug.get("holding_object_frame_ratio")),
                                "possible_palm_dump_delivery": event_debug.get("possible_palm_dump_delivery"),
                                "likely_mouth_cover": event_debug.get("likely_mouth_cover"),
                                "event_style": event_debug.get("event_style"),
                                "mouth_activity_cap_points": pct(event_debug.get("mouth_activity_cap_penalty", 0.0)),
                                "flat_palm_cover_penalty_points": pct(event_debug.get("flat_palm_cover_penalty", 0.0)),
                                "no_mouth_open_palm_dump_penalty_points": pct(event_debug.get("no_mouth_open_palm_dump_penalty", 0.0)),
                                "no_mouth_open_palm_dump_contradiction": event_debug.get("no_mouth_open_palm_dump_contradiction"),
                                "unknown_open_mouth_no_delivery_geometry": event_debug.get("unknown_open_mouth_no_delivery_geometry"),
                                "unknown_open_mouth_no_delivery_cap_points": pct(event_debug.get("unknown_open_mouth_no_delivery_cap_penalty", 0.0)),
                                "pre_unknown_open_mouth_cap_score": pct(event_debug.get("pre_unknown_open_mouth_cap_score")),
                                "strong_palm_dump_geometry": event_debug.get("strong_palm_dump_geometry"),
                                "palm_dump_geometry_reward_points": pct(event_debug.get("palm_dump_geometry_reward", 0.0)),
                                "weak_palm_dump_no_lower_mouth_geometry": event_debug.get("weak_palm_dump_no_lower_mouth_geometry"),
                                "weak_palm_dump_no_lower_mouth_cap_points": pct(event_debug.get("weak_palm_dump_no_lower_mouth_cap_penalty", 0.0)),
                                "pre_weak_palm_dump_cap_score": pct(event_debug.get("pre_weak_palm_dump_cap_score")),
                                "head_pitch_at_event_start": rounded(event_debug.get("head_pitch_at_event_start")),
                                "peak_head_pitch_delta": rounded(event_debug.get("peak_head_pitch_delta")),
                                "min_head_pitch_delta": rounded(event_debug.get("min_head_pitch_delta")),
                                "head_tilt_back_detected": event_debug.get("head_tilt_back_detected"),
                                "head_tilt_back_frame_count": event_debug.get("head_tilt_back_frame_count"),
                                "palm_center_in_lower_mouth_roi": event_debug.get("palm_center_in_lower_mouth_roi"),
                                "palm_to_lower_mouth_norm": rounded(event_debug.get("palm_to_lower_mouth_norm")),
                                "min_palm_to_lower_mouth_norm": rounded(event_debug.get("min_palm_to_lower_mouth_norm")),
                                "palm_lower_mouth_frame_count": event_debug.get("palm_lower_mouth_frame_count"),
                                "palm_lower_mouth_ratio": rounded(event_debug.get("palm_lower_mouth_ratio")),
                                "flat_palm_lower_mouth_ratio": rounded(event_debug.get("flat_palm_lower_mouth_ratio")),
                                "palm_dump_brief_contact": event_debug.get("palm_dump_brief_contact"),
                                "palm_dump_valid_contact_duration": event_debug.get("palm_dump_valid_contact_duration"),
                                "palm_dump_approach_then_withdrawal": event_debug.get("palm_dump_approach_then_withdrawal"),
                                "palm_dump_temporal_order_valid": event_debug.get("palm_dump_temporal_order_valid"),
                                "delivery_like_occlusion": event_debug.get("delivery_like_occlusion"),
                                "cover_like_occlusion": event_debug.get("cover_like_occlusion"),
                                "cover_like_reason": event_debug.get("cover_like_reason"),
                                "dwell": rounded(event_debug["dwell"]),
                                "mouth_contact": rounded(event_debug["mouth_contact"]),
                                "peak_mouth_contact": rounded(event_debug.get("peak_mouth_contact")),
                                "exit_mouth_contact": rounded(event_debug.get("exit_mouth_contact")),
                                "mouth_open": event_debug["mouth_open"],
                                "exit_mouth_open": event_debug.get("exit_mouth_open"),
                                "mouth_open_allowed": event_debug.get("mouth_open_allowed"),
                                "mouth_open_ratio": rounded(event_debug["mouth_open_ratio"]),
                                "peak_mouth_open_ratio": rounded(event_debug.get("peak_mouth_open_ratio")),
                                "exit_mouth_open_ratio": rounded(event_debug.get("exit_mouth_open_ratio")),
                                "in_mouth_zone": event_debug["in_mouth_zone"],
                                "exit_in_mouth_zone": event_debug.get("exit_in_mouth_zone"),
                                "in_mouth_zone_occurred": event_debug.get("in_mouth_zone_occurred"),
                                "withdrew_enough": event_debug["withdrew_enough"],
                                "avg_approach": rounded(event_debug["avg_approach"]),
                                "approach_std": rounded(event_debug["approach_std"]),
                                "fingertip_to_mouth": rounded(event_debug["fingertip_to_mouth"]),
                                "nearest_pill_dist": rounded(event_debug["nearest_pill_dist"]),
                                "pill_detected": event_debug["pill_detected"],
                                "mouth_contact_contribution": rounded(event_debug["mouth_contact_contribution"]),
                                "dwell_contribution": rounded(event_debug["dwell_contribution"]),
                                "withdrawal_contribution": rounded(event_debug["withdrawal_contribution"]),
                                "reasons": ", ".join(event_debug["reasons"]),
                                "status": event_debug["status"],
                                "mouth_contact_px_based": rounded(event_debug.get("mouth_contact_px_based")),
                                "mouth_contact_norm_based": rounded(event_debug.get("mouth_contact_norm_based")),
                                "mouth_contact_delta_norm_minus_px": rounded(event_debug.get("mouth_contact_delta_norm_minus_px")),
                                "near_mouth_px_based": event_debug.get("near_mouth_px_based"),
                                "near_mouth_norm_based": event_debug.get("near_mouth_norm_based"),
                                "approach_speed_norm": rounded(event_debug.get("approach_speed_norm")),
                                "avg_approach_norm": rounded(event_debug.get("avg_approach_norm")),
                                "approach_std_norm": rounded(event_debug.get("approach_std_norm")),
                                "withdrawal_delta_norm": rounded(event_debug.get("withdrawal_delta_norm")),
                                "withdrew_enough_norm_based": event_debug.get("withdrew_enough_norm_based"),
                                "withdrew_enough_px_based": event_debug.get("withdrew_enough_px_based"),
                            }
                        )

            detector.cleanup_stale_tracks(timestamp)

    cap.release()

    detected_event_count = len(event_times)
    completed_event_count = len(event_rows)
    best_event_row = None
    if event_rows:
        best_event_row = max(event_rows, key=lambda row: row.get("final_event_confidence") or 0.0)
    threshold_hit = max_event_confidence >= threshold
    predicted = bool(detected_event_count) or threshold_hit
    output_decision = classify_output_band(max_event_confidence)
    result = result_label(actual, predicted)
    final_accuracy = 100.0 if result in ("TP", "TN") else 0.0
    duration_seconds = total_frames / fps if fps else 0.0
    if detected_event_count:
        prediction_reason = "detected_event"
    elif threshold_hit:
        prediction_reason = f"best_event_confidence >= {pct(threshold)}%"
    else:
        prediction_reason = f"best_event_confidence < {pct(threshold)}%"

    for row in event_rows:
        row["predicted"] = "TRUE" if predicted else "FALSE"
        row["result"] = result
        row.update(output_decision)

    summary_row = {
        "run_id": run_id,
        "processed_at": processed_at,
        "video_name": video_path.name,
        "video_path": str(video_path),
        "actual": "TRUE" if actual else "FALSE",
        "predicted": "TRUE" if predicted else "FALSE",
        "result": result,
        "final_accuracy": final_accuracy,
        "prediction_threshold": pct(threshold),
        "prediction_reason": prediction_reason,
        "score_math": best_event_row.get("score_math") if best_event_row else "no completed event",
        "best_event_confidence": pct(max_event_confidence),
        "best_frame_confidence": pct(max_frame_confidence),
        "event_count": detected_event_count,
        "detected_event_count": detected_event_count,
        "completed_event_count": completed_event_count,
        "event_timestamps": ", ".join(format_timestamp(value) for value in event_times),
        "duration_seconds": rounded(duration_seconds, 2),
        "total_frames": total_frames,
        "fps": rounded(fps, 3),
        **output_decision,
    }

    feature_row = {
        "run_id": run_id,
        "video_name": video_path.name,
        "actual": "TRUE" if actual else "FALSE",
        "predicted": "TRUE" if predicted else "FALSE",
        "result": result,
        "prediction_threshold": pct(threshold),
        "prediction_reason": prediction_reason,
        "best_event_confidence": pct(max_event_confidence),
        "best_frame_confidence": pct(max_frame_confidence),
        "detected_event_count": detected_event_count,
        "completed_event_count": completed_event_count,
        "max_mouth_contact": rounded(max_mouth_contact),
        "max_peak_mouth_contact": rounded(max_peak_mouth_contact),
        "avg_mouth_contact": rounded(average(mouth_contacts)),
        "max_mouth_open_ratio": rounded(max_mouth_open_ratio),
        "max_dwell_so_far": rounded(max_dwell_so_far),
        "max_dwell_event": rounded(max_dwell_event),
        "min_fingertip_to_mouth": rounded(min_fingertip_to_mouth),
        "max_approach_speed": rounded(max_approach_speed),
        "avg_approach_speed": rounded(average(approach_speeds)),
        "avg_approach_std": rounded(average(approach_stds)),
        "withdrawal_detected": withdrawal_detected,
        "frames_in_mouth_zone": frames_in_mouth_zone,
        "frames_near_mouth": frames_near_mouth,
        "frames_mouth_open": frames_mouth_open,
        "mouth_detected_frames": mouth_detected_frames,
        "hand_detected_frames": hand_detected_frames,
        "analyzed_hand_frames": analyzed_hand_frames,
        "total_frames": total_frames,
        **output_decision,
    }

    return summary_row, feature_row, event_rows, frame_rows


def write_workbook(
    output_path: Path,
    summary_rows: List[Dict[str, Any]],
    feature_rows: List[Dict[str, Any]],
    event_rows: List[Dict[str, Any]],
    frame_rows: List[Dict[str, Any]],
) -> None:
    if Workbook is None or load_workbook is None:
        write_workbook_via_helper(output_path, summary_rows, feature_rows, event_rows, frame_rows)
        return

    wb = load_or_create_workbook(output_path)

    summary_ws = get_summary_sheet(wb)
    prepare_sheet(summary_ws, SUMMARY_HEADERS)
    append_dict_rows(summary_ws, summary_rows)

    feature_title = sheet_title("Prediction Features")
    feature_ws = wb[feature_title] if feature_title in wb.sheetnames else wb.create_sheet(feature_title)
    prepare_sheet(feature_ws, FEATURE_HEADERS)
    
    append_dict_rows(feature_ws, feature_rows)

    events_title = sheet_title("Events")
    events_ws = wb[events_title] if events_title in wb.sheetnames else wb.create_sheet(events_title)
    prepare_sheet(events_ws, EVENT_HEADERS)
    append_dict_rows(events_ws, event_rows)

    frames_title = sheet_title("Frame Debug")
    frames_ws = wb[frames_title] if frames_title in wb.sheetnames else wb.create_sheet(frames_title)
    prepare_sheet(frames_ws, FRAME_HEADERS)
    append_dict_rows(frames_ws, frame_rows)

    for ws in (summary_ws, feature_ws, events_ws, frames_ws):
        style_sheet(ws)

    try:
        wb.save(output_path)
    except PermissionError as exc:
        raise RuntimeError(f"Could not save {output_path}. Close the workbook if it is open in Excel, then rerun.") from exc


def find_python_with_openpyxl() -> Path:
    candidates = []

    env_python = Path(sys.executable)
    if env_python.exists():
        candidates.append(env_python)

    if "envs" in env_python.parts:
        envs_index = env_python.parts.index("envs")
        base_python = Path(*env_python.parts[:envs_index]) / "python.exe"
        candidates.append(base_python)

    candidates.append(Path.home() / "anaconda3" / "python.exe")

    seen = set()
    for candidate in candidates:
        if candidate in seen or not candidate.exists():
            continue
        seen.add(candidate)
        try:
            subprocess.run(
                [str(candidate), "-c", "import openpyxl"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
            return candidate
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            continue

    raise RuntimeError("Could not find a Python interpreter with openpyxl installed.")


def python_can_import(candidate: Path, import_statement: str) -> bool:
    if not candidate.exists():
        return False
    try:
        subprocess.run(
            [str(candidate), "-c", import_statement],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
        )
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return False


def current_python_has_video_dependencies() -> bool:
    try:
        import cv2  # noqa: F401
        import mediapipe  # noqa: F401
        import ultralytics  # noqa: F401
    except ModuleNotFoundError:
        return False
    return True


def find_python_with_video_dependencies() -> Path:
    import_statement = "import cv2, mediapipe, ultralytics"
    candidates = [Path(sys.executable)]

    conda_root = Path.home() / "anaconda3"
    candidates.append(conda_root / "envs" / "pill" / "python.exe")
    candidates.append(conda_root / "envs" / "frame" / "python.exe")

    envs_dir = conda_root / "envs"
    if envs_dir.exists():
        candidates.extend(path / "python.exe" for path in envs_dir.iterdir() if path.is_dir())

    seen = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if python_can_import(candidate, import_statement):
            return candidate

    raise RuntimeError("Could not find a Python interpreter with cv2, mediapipe, and ultralytics installed.")


def rerun_with_video_python_if_needed() -> bool:
    if current_python_has_video_dependencies():
        return False
    if os.environ.get("ANALYZE_VIDEOS_REEXECED") == "1":
        return False

    video_python = find_python_with_video_dependencies()
    if video_python == Path(sys.executable):
        return False

    env = dict(os.environ)
    env["ANALYZE_VIDEOS_REEXECED"] = "1"
    subprocess.run(
        [str(video_python), str(Path(__file__).resolve()), *sys.argv[1:]],
        check=True,
        env=env,
    )
    return True


def write_workbook_via_helper(
    output_path: Path,
    summary_rows: List[Dict[str, Any]],
    feature_rows: List[Dict[str, Any]],
    event_rows: List[Dict[str, Any]],
    frame_rows: List[Dict[str, Any]],
) -> None:
    payload = {
        "summary_rows": summary_rows,
        "feature_rows": feature_rows,
        "event_rows": event_rows,
        "frame_rows": frame_rows,
    }

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, dir=Path.cwd(), encoding="utf-8") as handle:
        json.dump(payload, handle)
        payload_path = Path(handle.name)

    helper_python = find_python_with_openpyxl()
    try:
        subprocess.run(
            [
                str(helper_python),
                str(Path(__file__).resolve()),
                "--write-workbook-payload",
                str(payload_path),
                "--output",
                str(output_path),
            ],
            check=True,
        )
    finally:
        payload_path.unlink(missing_ok=True)


def write_workbook_payload(payload_path: Path, output_path: Path) -> None:
    with payload_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    write_workbook(
        output_path=output_path,
        summary_rows=payload["summary_rows"],
        feature_rows=payload["feature_rows"],
        event_rows=payload["event_rows"],
        frame_rows=payload["frame_rows"],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run old.py detector on labeled true/false videos and append Excel results.")
    parser.add_argument("--true-dir", default="EatTrue", help="Folder containing actual TRUE eating videos.")
    parser.add_argument("--false-dir", default="EatFalse", help="Folder containing actual FALSE videos.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Excel workbook to append to.")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Prediction threshold for best event confidence.")
    parser.add_argument("--frame-debug", action=argparse.BooleanOptionalAction, default=True, help="Append filtered frame-by-frame debug rows.")
    parser.add_argument("--flip-frames", action=argparse.BooleanOptionalAction, default=True, help="Flip videos horizontally to match old.py live camera mode.")
    parser.add_argument("--write-workbook-payload", default=None, help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path.cwd()
    if args.write_workbook_payload:
        write_workbook_payload(Path(args.write_workbook_payload), root / args.output)
        return
    if rerun_with_video_python_if_needed():
        return

    true_dir = root / args.true_dir
    false_dir = root / args.false_dir
    output_path = root / args.output

    videos: List[Tuple[Path, bool]] = []
    videos.extend((path, True) for path in list_videos(true_dir))
    videos.extend((path, False) for path in list_videos(false_dir))

    if not videos:
        raise RuntimeError(f"No videos found in {true_dir} or {false_dir}")

    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    processed_at = dt.datetime.now().isoformat(timespec="seconds")

    summary_rows: List[Dict[str, Any]] = []
    feature_rows: List[Dict[str, Any]] = []
    event_rows: List[Dict[str, Any]] = []
    frame_rows: List[Dict[str, Any]] = []

    print(f"Run ID: {run_id}")
    print(f"Found {len(videos)} videos")

    for index, (video_path, actual) in enumerate(videos, start=1):
        label = "TRUE" if actual else "FALSE"
        print(f"[{index}/{len(videos)}] {video_path.name} actual={label}")
        summary, features, events, frames = analyze_video(
            video_path=video_path,
            actual=actual,
            run_id=run_id,
            processed_at=processed_at,
            threshold=args.threshold,
            write_frame_debug=args.frame_debug,
            flip_frames=args.flip_frames,
        )
        summary_rows.append(summary)
        feature_rows.append(features)
        event_rows.extend(events)
        frame_rows.extend(frames)
        print(
            f"  predicted={summary['predicted']} result={summary['result']} "
            f"reason={summary['prediction_reason']} "
            f"best_event={summary['best_event_confidence']}% "
            f"best_frame={summary['best_frame_confidence']}% "
            f"detected_events={summary['detected_event_count']} "
            f"completed_events={summary['completed_event_count']}"
        )

    write_workbook(output_path, summary_rows, feature_rows, event_rows, frame_rows)

    results = {"TP": 0, "FN": 0, "FP": 0, "TN": 0}
    for row in summary_rows:
        results[row["result"]] += 1

    print(f"\nAppended results to: {output_path}")
    print(f"TP={results['TP']} FN={results['FN']} FP={results['FP']} TN={results['TN']}")
    print(f"Rows appended: summary={len(summary_rows)}, features={len(feature_rows)}, events={len(event_rows)}, frame_debug={len(frame_rows)}")


if __name__ == "__main__":
    main()
