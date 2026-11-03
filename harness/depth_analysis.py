"""What the depth model read during each clip's hand-at-mouth frames, by label.

For every clip of a depth run (per-clip JSON with traces), takes the owned hand's depth readings on the frames
where the detector had the hand in the contact zone (stage AT_MOUTH / OCCLUDED / WITHDRAWING, or
hand_near_mouth), and prints, per clip, the number of readings and the median / 10th / 90th percentile of
`front` under several normalisations computed from the raw readings:

  front  = (tip - ref) / ref           the packet's number (ref: median of the uncovered face box)
  lip    = (tip - lip) / lip           against the lips themselves, when no hand covered them
  far    = (tip - ref) / (ref - far)   with the scene's far background as the model's zero
  spread = (tip - ref) / spread        in units of the face's own depth spread (p90 - p10)

Then a separation table: for each normalisation and candidate threshold, how many took / not-taken clips with an
event would be flagged "no contact" by the detector's rule (median of contact readings at or above the threshold).

Usage: python harness/depth_analysis.py results/G_depth364
"""
import json
import statistics
import sys
from pathlib import Path

CONTACT_STAGES = {"AT_MOUTH", "OCCLUDED", "WITHDRAWING"}


def readings(trace):
    out = {"front": [], "lip": [], "far": [], "spread": []}
    for row in trace:
        if not row.get("hd"):
            continue
        if row.get("stage") not in CONTACT_STAGES and not row.get("hand_near_mouth"):
            continue
        for hand in row["hd"]:
            if not hand:
                continue
            tip, ref = hand["tip"], hand["ref"]
            out["front"].append(hand["front"])
            if hand.get("lip") is not None and hand["lip"] > 1e-3:
                out["lip"].append((tip - hand["lip"]) / hand["lip"])
            if ref - hand["far"] > 1e-3:
                out["far"].append((tip - ref) / (ref - hand["far"]))
            if hand["spread"] > 1e-3:
                out["spread"].append((tip - ref) / hand["spread"])
    return out


def pct(values, q):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def main(run_dir):
    rows = []
    for path in sorted(Path(run_dir).glob("*.mp4.json")):
        clip = json.loads(path.read_text())
        if "error" in clip:
            continue
        reads = readings(clip.get("trace", []))
        events = clip.get("events", [])
        rows.append({"video": clip["video"], "label": clip["label"], "verdict": clip["verdict"],
                     "events": [(e["decision"], e.get("depth_samples"), e.get("depth_front_median")) for e in events],
                     "reads": reads})
    print(f"{'clip':<16}{'label':<10}{'verdict':<10}{'n':>4}  "
          + "".join(f"{name:>22}" for name in ("front p10/50/90", "lip p10/50/90", "far p10/50/90", "spread p10/50/90"))
          + "   events (decision, depth samples, median front)")
    for r in sorted(rows, key=lambda r: (r["label"], r["video"])):
        cells = []
        for name in ("front", "lip", "far", "spread"):
            v = r["reads"][name]
            cells.append(f"{pct(v, .1):.2f}/{pct(v, .5):.2f}/{pct(v, .9):.2f}" if v else "-")
        print(f"{r['video']:<16}{r['label']:<10}{r['verdict']:<10}{len(r['reads']['front']):>4}  "
              + "".join(f"{c:>22}" for c in cells) + "   " + str(r["events"]))

    print("\nSeparation by the detector's rule (median of contact readings >= threshold => no contact), clips with events:")
    for name in ("front", "lip", "far", "spread"):
        pos = [statistics.median(r["reads"][name]) for r in rows if r["label"] == "took" and r["events"] and r["reads"][name]]
        neg = [statistics.median(r["reads"][name]) for r in rows if r["label"] == "not_taken" and r["events"] and r["reads"][name]]
        print(f"  {name:<7} took medians: {sorted(round(v, 2) for v in pos)}")
        print(f"  {name:<7} not-taken medians: {sorted(round(v, 2) for v in neg)}")
        for thr in (0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0):
            print(f"    thr {thr:<4} flags took {sum(v >= thr for v in pos)}/{len(pos)}  not-taken {sum(v >= thr for v in neg)}/{len(neg)}")


if __name__ == "__main__":
    main(sys.argv[1])
