"""Confusion matrices for a run of run_intake_eval.py over the clips and their lighting copies.

Binary matrix (the accuracy goal): predicted "took" = any alert (auto-logged `confirmed` or a prompt `uncertain`),
predicted "not taken" = no event. Every false prompt is an error here, so this is the strict count (the reports'
"any-alert accuracy"). A 3-column table (auto-logged / prompt / nothing) keeps the safety line visible: a not-taken
clip that is auto-logged is a false record.

Subsets: lighting (normal = the original clips, dark, bright: lighting/<kind>/...), and source (real = the phone
recordings under real/, stock = the Canva and Google clips).

Usage: python confusion.py results/<run> [results/<run2> ...]  -> prints, and writes <run>/confusion.json
"""

import json
import sys
from pathlib import Path

RANK = {"none": 0, "uncertain": 1, "confirmed": 2}


def lighting_of(video: str) -> str:
    parts = video.split("/")
    return parts[1] if parts[0] == "lighting" and len(parts) > 2 else "normal"


def source_of(video: str) -> str:
    rest = video.split("/", 2)[2] if video.startswith("lighting/") else video
    return "real" if rest.startswith("real/") else "stock"


def matrix(rows: list[dict]) -> dict:
    pos = [r for r in rows if r["label"] == "took"]
    neg = [r for r in rows if r["label"] == "not_taken"]
    tp = sum(RANK[r["verdict"]] >= 1 for r in pos)
    fp = sum(RANK[r["verdict"]] >= 1 for r in neg)
    n = len(pos) + len(neg)
    three = {lab: {v: sum(r["verdict"] == v for r in grp) for v in ("confirmed", "uncertain", "none")}
             for lab, grp in (("took", pos), ("not_taken", neg))}
    return {"clips": n, "tp": tp, "fn": len(pos) - tp, "fp": fp, "tn": len(neg) - fp,
            "accuracy": round((tp + len(neg) - fp) / n, 3) if n else None,
            "recall": round(tp / len(pos), 3) if pos else None,
            "specificity": round((len(neg) - fp) / len(neg), 3) if neg else None,
            "precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "false_auto_logs": three["not_taken"]["confirmed"], "three_way": three}


def score(run: Path) -> dict:
    rows = [r for r in json.loads((run / "summary.json").read_text()) if r.get("label") in ("took", "not_taken")]
    errors = [r["video"] for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    out = {"run": run.name, "errors": errors, "all": matrix(rows)}
    for kind in ("normal", "dark", "bright"):
        sub = [r for r in rows if lighting_of(r["video"]) == kind]
        if sub:
            out[kind] = matrix(sub)
    for src in ("real", "stock"):
        out[src] = matrix([r for r in rows if source_of(r["video"]) == src])
    out["verdicts"] = {r["video"]: r["verdict"] for r in rows}
    (run / "confusion.json").write_text(json.dumps(out, indent=1))
    return out


def show(s: dict) -> None:
    print(f"\n== {s['run']}  errors={len(s['errors'])}")
    print(f"{'subset':<8} {'clips':>5} {'TP':>4} {'FN':>4} {'FP':>4} {'TN':>4} {'acc':>6} {'recall':>7} {'spec':>6} "
          f"{'falseAuto':>9}")
    for key in ("all", "normal", "dark", "bright", "real", "stock"):
        if key in s:
            m = s[key]
            print(f"{key:<8} {m['clips']:>5} {m['tp']:>4} {m['fn']:>4} {m['fp']:>4} {m['tn']:>4} {m['accuracy']:>6} "
                  f"{m['recall']:>7} {m['specificity']:>6} {m['false_auto_logs']:>9}")


if __name__ == "__main__":
    runs = [score(Path(p)) for p in sys.argv[1:]]
    for s in runs:
        show(s)
    if len(runs) > 1:
        videos = sorted(runs[0]["verdicts"])
        print("\n" + f"{'clip':<34}" + "".join(f"{s['run'][:13]:>14}" for s in runs))
        for v in videos:
            marks = [s["verdicts"].get(v, "-") for s in runs]
            if len(set(marks)) > 1:
                print(f"{v:<34}" + "".join(f"{m:>14}" for m in marks))
