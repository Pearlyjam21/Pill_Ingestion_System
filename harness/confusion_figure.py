"""Draw the binary confusion matrices (any alert = predicted "took") for a before run and an after run, overall and
per lighting, from the confusion.json that confusion.py writes.

Usage: python confusion_figure.py results/<before> results/<after> out.png ["Before label" "After label"]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# One sequential hue (the reference palette's blue ramp, step 100 to 600), shading by the row's share
BLUE = LinearSegmentedColormap.from_list("blue", ["#f4f8fe", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95"])
INK, MUTED, SURFACE = "#1f2328", "#59636e", "#ffffff"
SUBSETS = (("all", "All 99 clips"), ("normal", "Normal light (33)"), ("dark", "Dark (33)"), ("bright", "Bright (33)"))


def cells(m: dict) -> list[list[int]]:
    return [[m["tp"], m["fn"]], [m["fp"], m["tn"]]]


def draw(ax, m: dict, title: str) -> None:
    grid = cells(m)
    shares = [[v / max(sum(row), 1) for v in row] for row in grid]
    ax.imshow(shares, cmap=BLUE, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            share = shares[i][j]
            color = SURFACE if share >= 0.72 else INK   # white only where it out-contrasts the ink
            ax.text(j, i - 0.08, f"{grid[i][j]}", ha="center", va="center", fontsize=17, fontweight="bold",
                    color=color)
            ax.text(j, i + 0.22, f"{share:.0%} of row", ha="center", va="center", fontsize=8.5, color=color)
    ax.set_xticks([0, 1], ["Alerted", "No event"], fontsize=9, color=INK)
    ax.set_yticks([0, 1], ["Took", "Not taken"], fontsize=9, color=INK)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([0.5], minor=True)
    ax.set_yticks([0.5], minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=3)
    ax.set_title(f"{title}\naccuracy {m['accuracy']:.1%}", fontsize=10, color=INK, pad=8)


def main():
    before, after, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    labels = sys.argv[4:6] if len(sys.argv) >= 6 else ("Before", "After")
    runs = [json.loads((run / "confusion.json").read_text()) for run in (before, after)]
    fig, axes = plt.subplots(2, 4, figsize=(13, 7.2), facecolor=SURFACE)
    for row, (run, label) in enumerate(zip(runs, labels)):
        for col, (key, name) in enumerate(SUBSETS):
            draw(axes[row][col], run[key], name)
        axes[row][0].set_ylabel(f"{label}\n\nactual", fontsize=10, color=INK)
    for col in range(4):
        axes[1][col].set_xlabel("predicted", fontsize=9, color=MUTED)
    fig.suptitle("Pill-intake detector: confusion matrices (alerted = auto-logged or prompted)", fontsize=13,
                 color=INK, x=0.01, ha="left")
    note = (f"False auto-logs (a dose recorded that was not taken): {runs[0]['all']['false_auto_logs']} before, "
            f"{runs[1]['all']['false_auto_logs']} after. Shading = share of the actual row.")
    fig.text(0.01, 0.01, note, fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
