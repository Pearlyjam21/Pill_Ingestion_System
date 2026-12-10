"""How to read a preprocessing run against the baseline without being fooled by churn (checks asked for by the
design review of 17 Nov 2026):

1. Three counts, not one accuracy: intakes alerted, false prompts, and false auto-logs (a not-taken clip recorded
   as taken, which outweighs any gain).
2. Every flipped clip with how much of it was actually masked (preprocess.patient_masked / frames) and why it
   flipped: "ownership" when whose-hand evidence changed (owned-hand or carried frames moved by more than 20 %, or
   the deciding policy reason is an ownership gap), else "threshold" (same ownership; a borderline statistic such as
   the mouth-open-before ratio, cut at 0.35, or the hidden-mouth share, cut at 0.95, crossed its line).
3. Per gesture, not per clip: the 99 clips are 33 gestures x 3 synthetic lightings. A change is robust only if it
   holds in at least 2 of a gesture's 3 lightings, and the gestures that changed are put to a two-sided sign test.

Usage: python harness/mask_flip_analysis.py results/W5_patientmask99 [baseline=results/W0_baseline99]
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

RANK = {"none": 0, "uncertain": 1, "confirmed": 2}


def load_run(run: Path) -> dict:
    out = {}
    for f in run.glob("*.json"):
        if f.name in ("summary.json", "confusion.json"):
            continue
        r = json.loads(f.read_text())
        if "verdict" in r:
            out[r["video"]] = r
    return out


def gesture_of(video: str) -> tuple:
    parts = video.split("/")
    if parts[0] == "lighting":
        return "/".join(parts[2:]), parts[1]
    return video, "normal"


def correct(r):
    return (r["label"] == "took") == (RANK[r["verdict"]] >= 1)


def deciding(r):
    """The policy reason and borderline statistics of the clip's strongest event, else of its last rejection."""
    if r["events"]:
        e = max(r["events"], key=lambda e: RANK.get(e["decision"], 0))
        return {"why": e.get("policy_reason") or e.get("detector_reason"), "open_before": e.get("pre_approach_open_ratio"),
                "hidden_mouth": e.get("peak_mouth_occlusion")}
    if r.get("rejections"):
        j = r["rejections"][-1]
        return {"why": j.get("decision_reason"), "open_before": j.get("pre_approach_open_ratio"),
                "hidden_mouth": j.get("peak_mouth_occlusion")}
    return {"why": "no event", "open_before": None, "hidden_mouth": None}


def sign_test(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    run = Path(sys.argv[1])
    base = Path(sys.argv[2]) if len(sys.argv) > 2 else run.parent / "W0_baseline99"
    A, B = load_run(base), load_run(run)
    videos = sorted(set(A) & set(B))
    for name, R in ((base.name, A), (run.name, B)):
        rows = [R[v] for v in videos]
        caught = sum(r["label"] == "took" and RANK[r["verdict"]] >= 1 for r in rows)
        auto_ok = sum(r["label"] == "took" and r["verdict"] == "confirmed" for r in rows)
        false_prompt = sum(r["label"] == "not_taken" and r["verdict"] == "uncertain" for r in rows)
        false_auto = sum(r["label"] == "not_taken" and r["verdict"] == "confirmed" for r in rows)
        took = sum(r["label"] == "took" for r in rows)
        print(f"{name:<22} clips {len(rows)}: intakes alerted {caught}/{took} (auto-logged {auto_ok}), "
              f"false prompts {false_prompt}, FALSE AUTO-LOGS {false_auto}, accuracy {sum(map(correct, rows)) / len(rows):.3f}")

    print("\nflipped clips (any change of band):")
    strata = defaultdict(list)
    for v in videos:
        a, b = A[v], B[v]
        if a["verdict"] == b["verdict"]:
            continue
        p = b.get("preprocess") or {}
        frames = (p.get("patient_masked") or 0) + (p.get("no_patient_mask") or 0)
        share = (p.get("patient_masked") or 0) / frames if frames else None
        ca, cb = a["counters"], b["counters"]
        oa, ob = ca.get("owned_hand", 0), cb.get("owned_hand", 0)
        ka, kb = ca.get("owned_hand_carried", 0), cb.get("owned_hand_carried", 0)
        da, db = deciding(a), deciding(b)
        moved = lambda x, y: abs(x - y) > 0.2 * max(x, y, 5)  # noqa: E731
        ownership = moved(oa, ob) or moved(ka, kb) or "ownership" in str(da["why"]) + str(db["why"])
        kind = "ownership" if ownership else "threshold"
        effect = ("better" if correct(b) and not correct(a) else "worse" if correct(a) and not correct(b) else
                  "band only")
        if a["label"] == "not_taken" and b["verdict"] == "confirmed":
            effect = "FALSE AUTO-LOG"
        stratum = ("n/a" if share is None else "0 %" if share == 0 else "<50 %" if share < 0.5 else
                   "50-95 %" if share <= 0.95 else ">95 %")
        strata[stratum].append(effect)
        print(f"  {v:<32} {a['label']:<9} {a['verdict']:>9} -> {b['verdict']:<9} {effect:<14} {kind:<9} "
              f"masked {'-' if share is None else f'{share:.0%}':>4}  owned {oa}->{ob} carried {ka}->{kb}  "
              f"why {da['why']} -> {db['why']}  open-before {da['open_before']} -> {db['open_before']}  "
              f"hidden-mouth {da['hidden_mouth']} -> {db['hidden_mouth']}")
    print("\nflips by masked share: " + "; ".join(f"{k}: {len(v)} ({', '.join(sorted(set(v)))})" for k, v in sorted(strata.items())))

    print("\nper gesture (correct verdicts out of its lightings):")
    by_gesture = defaultdict(dict)
    for v in videos:
        g, light = gesture_of(v)
        by_gesture[g][light] = (correct(A[v]), correct(B[v]))
    wins = losses = 0
    for g, lights in sorted(by_gesture.items()):
        before = sum(x[0] for x in lights.values())
        after = sum(x[1] for x in lights.values())
        if before == after:
            continue
        better = sum(1 for x in lights.values() if x[1] and not x[0])
        worse = sum(1 for x in lights.values() if x[0] and not x[1])
        robust = "ROBUST" if max(better, worse) >= 2 and min(better, worse) == 0 else "one lighting / mixed"
        wins += after > before
        losses += after < before
        print(f"  {g:<22} {before}/{len(lights)} -> {after}/{len(lights)}  ({robust})")
    print(f"gestures better {wins}, worse {losses}; two-sided sign test p = {sign_test(wins, losses):.2f}")


if __name__ == "__main__":
    main()
