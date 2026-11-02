"""Score run directories: per-clip verdicts and confusion counts at two operating points.

auto-log  = the system logs the dose by itself (policy band 'confirmed')
any-alert = confirmed OR uncertain (uncertain = a one-tap "did you take it?" prompt)
"""
import json
import sys
from pathlib import Path

RANK = {"none": 0, "uncertain": 1, "confirmed": 2}


def score(run_dir: Path) -> dict:
    rows = json.loads((run_dir / "summary.json").read_text())
    out = {"run": run_dir.name, "clips": len(rows), "errors": [r["video"] for r in rows if "error" in r]}
    for subset, keep in (("all", lambda r: True), ("real", lambda r: r["video"].startswith("real/")),
                         ("synthetic", lambda r: not r["video"].startswith("real/"))):
        rs = [r for r in rows if keep(r) and "error" not in r]
        pos = [r for r in rs if r["label"] == "took"]
        neg = [r for r in rs if r["label"] == "not_taken"]
        res = {"pos": len(pos), "neg": len(neg)}
        for name, floor in (("auto", 2), ("any", 1)):
            tp = sum(RANK[r["verdict"]] >= floor for r in pos)
            fp = sum(RANK[r["verdict"]] >= floor for r in neg)
            res[name] = {"tp": tp, "fn": len(pos) - tp, "fp": fp, "tn": len(neg) - fp,
                         "recall": round(tp / len(pos), 3) if pos else None,
                         "specificity": round((len(neg) - fp) / len(neg), 3) if neg else None,
                         "accuracy": round((tp + len(neg) - fp) / len(rs), 3) if rs else None}
        out[subset] = res
    out["verdicts"] = {r["video"]: r.get("verdict", "ERROR") for r in rows}
    return out


if __name__ == "__main__":
    runs = [score(Path(p)) for p in sys.argv[1:]]
    for s in runs:
        a = s["all"]
        print(f"{s['run']:<12} errors={len(s['errors'])}  "
              + "  ".join(f"[{sub}] auto: TP {s[sub]['auto']['tp']}/{s[sub]['pos']} FP {s[sub]['auto']['fp']}/{s[sub]['neg']}"
                          f" | any: TP {s[sub]['any']['tp']}/{s[sub]['pos']} FP {s[sub]['any']['fp']}/{s[sub]['neg']}"
                          for sub in ("all", "real", "synthetic")))
    videos = sorted(runs[0]["verdicts"])
    print("\n" + f"{'clip':<16}" + "".join(f"{s['run'][:11]:>12}" for s in runs))
    for v in videos:
        print(f"{v:<16}" + "".join(f"{s['verdicts'].get(v, '-'):>12}" for s in runs))
    Path(sys.argv[1]).parent.joinpath("scores.json").write_text(json.dumps(runs, indent=1))
