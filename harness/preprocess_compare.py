"""Score the preprocessing runs against the baseline, including the adaptive crop, which needs no run of its own.

Adaptive crop: crop only the clips whose patient face the face model found in fewer than ADAPTIVE_FACE_SHARE of the
first seconds' samples (results/patient_boxes.json), and leave the rest as they are. A clip with no crop window gets
exactly the baseline's frames in preprocess_eval.py (checked here: their traces must match), so the adaptive result
is the crop run's verdict for the cropped clips and the baseline's for the others. ADAPTIVE_FACE_SHARE was chosen
after the crop run; any value above 0.476 and up to 0.667 picks the same clips on this set.

The DAViD-mask runs W2 and W3 cover the 33 normal-light clips only (a matte per frame costs about 1 s); compare them
with the baseline's 'normal' row. W4 (crop, then mask the crop) covers only the 19 clips the adaptive crop crops.

Usage: python harness/preprocess_compare.py  (from C:/pilldetector; reads results/W0..W4)
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "results"
RANK = {"none": 0, "uncertain": 1, "confirmed": 2}
ADAPTIVE_FACE_SHARE = 0.5
SUBSETS = {
    "all": lambda v: True,
    "normal": lambda v: not v.startswith("lighting/"),
    "dark": lambda v: "/dark/" in v,
    "bright": lambda v: "/bright/" in v,
    "real": lambda v: "real/" in v,
    "stock": lambda v: "real/" not in v,
}


def load(run, video):
    path = R / run / f"{video.replace('/', '__')}.json"
    return json.loads(path.read_text()) if path.exists() else None


def score(verdicts):
    """verdicts: {video: (label, verdict)} -> per subset (clips, TP, FN, FP, TN, accuracy, false auto-logs)."""
    out = {}
    for name, keep in SUBSETS.items():
        rows = [(lab, ver) for v, (lab, ver) in verdicts.items() if keep(v)]
        if not rows:
            continue
        tp = sum(lab == "took" and RANK[ver] >= 1 for lab, ver in rows)
        fn = sum(lab == "took" and RANK[ver] == 0 for lab, ver in rows)
        fp = sum(lab == "not_taken" and RANK[ver] >= 1 for lab, ver in rows)
        tn = sum(lab == "not_taken" and RANK[ver] == 0 for lab, ver in rows)
        fa = sum(lab == "not_taken" and ver == "confirmed" for lab, ver in rows)
        out[name] = (len(rows), tp, fn, fp, tn, round((tp + tn) / len(rows), 3), fa)
    return out


def verdicts_of(run, videos):
    """Verdicts of a FINISHED run (summary.json written); {} for a run still in progress or never run."""
    if not (R / run / "summary.json").exists():
        return {}
    out = {}
    for v in videos:
        r = load(run, v)
        if r is not None and "verdict" in r:
            out[v] = (r["label"], r["verdict"])
    return out


def main():
    boxes = json.loads((R / "patient_boxes.json").read_text())
    videos = sorted(boxes)
    base = verdicts_of("W0_baseline99", videos)

    # the no-crop clips must be the baseline, frame for frame
    mismatched = [v for v, b in boxes.items() if b["box"] is None and load("W1_crop99", v) and
                  [(x["stage"], x["decision"], x["owned_hands"]) for x in load("W0_baseline99", v)["trace"]] !=
                  [(x["stage"], x["decision"], x["owned_hands"]) for x in load("W1_crop99", v)["trace"]]]
    print(f"clips without a crop window: {sum(b['box'] is None for b in boxes.values())}, "
          f"traces differing from the baseline: {len(mismatched)} {mismatched}")

    crop = verdicts_of("W1_crop99", videos)
    adaptive_set = {v for v, b in boxes.items() if b["box"] is not None and b["face_samples"] < ADAPTIVE_FACE_SHARE * b["samples"]}
    adaptive = {v: (crop if v in adaptive_set else base)[v] for v in videos if v in base and v in crop}
    shares = sorted(round(b["face_samples"] / b["samples"], 3) for b in boxes.values())
    print(f"adaptive crop: {len(adaptive_set)} clips cropped; face-found shares just below / above the cut: "
          f"{max(s for s in shares if s < ADAPTIVE_FACE_SHARE)} / {min(s for s in shares if s >= ADAPTIVE_FACE_SHARE)}")

    runs = [("W0 baseline", base), ("W1 crop, every clip", crop), ("adaptive crop", adaptive)]
    # crop + mask on the adaptive clips only (W4_cropmask_adaptive19), the baseline elsewhere
    cropmask = verdicts_of("W4_cropmask_adaptive19", sorted(adaptive_set))
    if cropmask:
        runs.append(("adaptive crop + DAViD mask (W4)", {v: cropmask.get(v, base[v]) if v in adaptive_set else base[v]
                                                          for v in videos if v in base}))
    for label, run in (("W5 patient only: pose-model mask", "W5_patientmask99"),
                       ("W6 patient only: DAViD matte in pose mask", "W6_patientmatte99")):
        got = verdicts_of(run, videos)
        if got:
            runs.append((label, got))
    normal = [v for v in videos if SUBSETS["normal"](v)]
    for label, run in (("W2 DAViD mask, fresh every frame", "W2_mask33"),
                       ("W3 DAViD mask, every 27 frames (1.8 s)", "W3_mask_every27_33")):
        got = verdicts_of(run, normal)
        if got:
            runs.append((label, got))
        elif (R / run).is_dir():   # stopped before the end: score its finished clips against the baseline's same clips
            done = {}
            for v in normal:
                r = load(run, v)
                if r is not None and "verdict" in r:
                    done[v] = (r["label"], r["verdict"])
            failed = [v for v in normal if load(run, v) is not None and "verdict" not in load(run, v)]
            if done:
                print(f"\n{run} did not finish: {len(done)} of {len(normal)} clips scored, failed: {failed}")
                runs.append((f"  baseline, same {len(done)} clips", {v: base[v] for v in done}))
                runs.append((f"{label} (PARTIAL)", done))
    print(f"\n{'run':<40} {'subset':<7} {'clips':>5} {'TP':>3} {'FN':>3} {'FP':>3} {'TN':>3} {'acc':>6} {'falseAuto':>9}")
    for label, verdicts in runs:
        for name, s in score(verdicts).items():
            print(f"{label:<40} {name:<7} {s[0]:>5} {s[1]:>3} {s[2]:>3} {s[3]:>3} {s[4]:>3} {s[5]:>6.3f} {s[6]:>9}")
        changed = sorted(v for v in verdicts if v in base and verdicts[v][1] != base[v][1])
        if changed and label != "W0 baseline":
            print("   changed vs baseline: " + "; ".join(f"{v} {base[v][1]}->{verdicts[v][1]} ({base[v][0]})" for v in changed))


if __name__ == "__main__":
    main()
