"""How much of the mouth rules' gain is fitted to these clips: leave-one-gesture-out over the threshold choice.

A gesture is one original clip with its dark and bright copies (3 clips). For each gesture, the two thresholds
(pre_approach_open_max, covered_mouth_occlusion) are chosen on the other 32 gestures (the best binary accuracy over a
grid, ties to the values closest to the shipped ones), then that gesture's 3 clips are scored with them.

It replays a run's candidates offline: every completed event and every rule rejection the harness recorded (the
`events` and `rejections` of run_intake_eval.py, with grip, mouth-open fraction before the approach, peak mouth
occlusion and peak mouth-open ratio). Under thresholds (t_open, t_occ) a candidate alerts when the mouth was seen open
(peak ratio > 0.35) or was hidden (occlusion >= t_occ), and not (no grip and open-before >= t_open). A clip alerts
when any of its candidates does. This ignores that a different verdict can change what the detector does next (a
latch, a re-arm), so it is an estimate.

Usage: python loocv_thresholds.py results/<run with rejections>
"""

import json
import sys
from pathlib import Path

OPEN_GRID = [round(0.20 + 0.025 * i, 3) for i in range(25)]     # 0.20 .. 0.80
OCC_GRID = [0.80, 0.85, 0.90, 0.95, 1.0, 1.01]                   # 1.01: the exemption off
SHIPPED = (0.35, 0.95)
MOUTH_OPEN_RATIO = 0.35


def candidates(row: dict) -> list[dict]:
    """Whether the mouth was seen open comes from what the run decided: a closed-mouth rejection was not; an event
    or a mouth-before rejection passed the mouth check, by being seen open unless it passed only as hidden (peak
    occlusion at the run's 0.95 or more and a low mouth-open ratio)."""
    def passed_open(item):
        hidden_only = (float(item.get("peak_mouth_occlusion") or 0.0) >= SHIPPED[1]
                       and float(item.get("peak_mouth_open_ratio") or 0.0) <= MOUTH_OPEN_RATIO)
        return not hidden_only

    out = []
    for e in row.get("events", []):
        out.append({"grip": bool(e.get("delivery_evidence")), "pre": e.get("pre_approach_open_ratio"),
                    "occ": float(e.get("peak_mouth_occlusion") or 0.0), "seen_open": passed_open(e)})
    for r in row.get("rejections", []):
        closed = r.get("decision_reason") == "closed_mouth_sequence_rejected"
        out.append({"grip": bool(r.get("delivery_evidence")), "pre": r.get("pre_approach_open_ratio"),
                    "occ": float(r.get("peak_mouth_occlusion") or 0.0),
                    "seen_open": False if closed else passed_open(r)})
    return out


def alerts(cands: list[dict], t_open: float, t_occ: float) -> bool:
    for c in cands:
        mouth_ok = c["seen_open"] or c["occ"] >= t_occ
        open_before = c["pre"] is not None and c["pre"] >= t_open and not c["grip"]
        if mouth_ok and not open_before:
            return True
    return False


def accuracy(clips: list[tuple[bool, list[dict]]], t_open: float, t_occ: float) -> float:
    return sum(alerts(c, t_open, t_occ) == took for took, c in clips) / len(clips)


def gesture_of(video: str) -> str:
    return video.split("/", 2)[2] if video.startswith("lighting/") else video


def main():
    rows = [r for r in json.loads((Path(sys.argv[1]) / "summary.json").read_text())
            if r.get("label") in ("took", "not_taken") and "error" not in r]
    clips = {r["video"]: (r["label"] == "took", candidates(r)) for r in rows}
    gestures = sorted({gesture_of(v) for v in clips})
    replay = accuracy(list(clips.values()), *SHIPPED)
    actual = sum((r["verdict"] != "none") == (r["label"] == "took") for r in rows) / len(rows)
    print(f"replay at the shipped thresholds {SHIPPED}: {replay:.3f} (the run itself: {actual:.3f})")
    grid = [(o, c) for o in OPEN_GRID for c in OCC_GRID]
    right = total = 0
    chosen = []
    for held in gestures:
        train = [v for k, v in clips.items() if gesture_of(k) != held]
        test = [v for k, v in clips.items() if gesture_of(k) == held]
        best = max(grid, key=lambda t: (accuracy(train, *t), -abs(t[0] - SHIPPED[0]) - abs(t[1] - SHIPPED[1])))
        chosen.append(best)
        right += sum(alerts(c, *best) == took for took, c in test)
        total += len(test)
    print(f"leave-one-gesture-out accuracy: {right}/{total} = {right / total:.3f}")
    print("thresholds chosen per fold:", {t: chosen.count(t) for t in sorted(set(chosen))})
    off = accuracy(list(clips.values()), 1.01, 1.01)
    print(f"replay with both rules off: {off:.3f}")


if __name__ == "__main__":
    main()
