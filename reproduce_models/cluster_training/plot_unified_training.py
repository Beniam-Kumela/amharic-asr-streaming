import os
import json
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(os.environ["W2V_WORK"])
src = root / "unified_stream_v1/runs/unified_dynamic"
out = root / "consolidated_results/unified_training"
out.mkdir(parents=True, exist_ok=True)

history = sorted(
    [json.loads(p.read_text())
     for p in src.glob("val_*.json")],
    key=lambda r: r["step"]
)

assert history, "No validation snapshots found"

best = min(history, key=lambda r: r["score"])
last = history[-1]

print("Validation snapshots:", len(history))
print("Best step:", best["step"])
print("Best score:", best["score"])
print("Final step:", last["step"])
print("Final score:", last["score"])

configs = [
    ("(0, -1)", "Offline", "#222222"),
    ("(16, 200)", "320 ms", "#C65B46"),
    ("(32, 200)", "640 ms", "#DA9A42"),
    ("(64, 200)", "1280 ms", "#4679A8"),
    ("(128, 200)", "2560 ms", "#28785C"),
]

metrics = [
    ("normalized_wer", "Normalized WER (%)"),
    ("normalized_cer", "Normalized CER (%)"),
    ("wer", "Raw WER (%)"),
    ("cer", "Raw CER (%)"),
]

plt.rcParams.update({
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

def save(fig, name):
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(
            out / f"{name}.{ext}",
            dpi=300,
            bbox_inches="tight"
        )
    plt.close(fig)

steps = [r["step"] for r in history]

# Export complete training history
with (out / "training_history.csv").open("w") as f:
    fields = ["step", "score", "configuration",
              "chunk_frames", "left_frames",
              "frontend"] + [k for k, _ in metrics]

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for r in history:
        for key, label, _ in configs:
            m = r["metrics"][key]
            writer.writerow({
                "step": r["step"],
                "score": r["score"],
                "configuration": label,
                "chunk_frames": m["chunk_frames"],
                "left_frames": m["left_frames"],
                "frontend": m["frontend"],
                **{k: m[k] for k, _ in metrics}
            })

# Recognition accuracy convergence
for metric, ylabel in metrics:
    fig, ax = plt.subplots(figsize=(8, 4.8))

    for key, label, color in configs:
        values = [
            r["metrics"][key][metric]
            for r in history
        ]

        ax.plot(
            steps, values,
            color=color,
            linewidth=2,
            label=label,
            linestyle="--" if label == "Offline" else "-"
        )

    ax.axvline(
        best["step"],
        color="gray",
        linestyle=":",
        label="Best validation score"
    )

    ax.set_xlabel("Training step")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, ncol=2)
    ax.grid(alpha=0.15)
    save(fig, f"convergence_{metric}")

# Checkpoint selection score
fig, ax = plt.subplots(figsize=(7, 4.5))

ax.plot(
    steps,
    [r["score"] for r in history],
    color="#28785C", linewidth=2
)

ax.scatter(
    best["step"], best["score"],
    color="#C65B46", zorder=5
)

ax.annotate(
    f'Best: {best["step"]:,}',
    (best["step"], best["score"]),
    xytext=(-10, 25),
    textcoords="offset points",
    ha="right"
)

ax.set_xlabel("Training step")
ax.set_ylabel("Validation selection score")
ax.grid(alpha=0.15)
save(fig, "checkpoint_selection")

# Save the best and final validation records
(out / "best_validation.json").write_text(
    json.dumps(best, indent=2)
)

(out / "final_validation.json").write_text(
    json.dumps(last, indent=2)
)

print("\nConfiguration | Best WER | Final WER")

for key, label, _ in configs:
    b = best["metrics"][key]["normalized_wer"]
    e = last["metrics"][key]["normalized_wer"]
    print(f"{label:12s} | {b:8.2f} | {e:9.2f}")

print("\nSaved figures to:", out)
