"""Render the offline diagnostic from aggregate data alone."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1] / "results"
probe = json.loads((root / "transfer_probe.json").read_text(encoding="utf-8"))["probe"]
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2), sharey=True)
labels = ["Battery loss", "Cruise lift increment", "Lift + span coverage"]
for ax, layout, name in zip(axes, ["wingtip", "leading_edge_distributed"],
                            ["Wingtip", "Distributed leading edge"]):
    ax.axvline(1, color="#374957", lw=1, linestyle="--")
    for y, metric in enumerate(["loss_Wh", "cruise_delta_CL", "cruise_delta_CL_with_coverage"]):
        item = probe[f"{layout}/{metric}"]
        avg = item["mean_fold_mae"]
        for offset, key, color, label in [(.12, "pooled", "#ad4927", "Pooled GP"),
                                          (-.12, "linear_target", "#006b75", "Target-only linear")]:
            ratio = avg[key]/avg["independent"]
            folds = [s["mae"][key]/s["mae"]["independent"] for s in item["folds"]]
            ax.hlines(y+offset, min(folds), max(folds), color=color, lw=1.5, alpha=.5)
            ax.scatter(ratio, y+offset, color=color, s=40, label=label if y == 0 else None)
            ax.annotate(f"{ratio:.2f}", (ratio, y+offset), xytext=(0, 9 if offset > 0 else -15),
                        textcoords="offset points", ha="center", color=color, fontsize=9)
    ax.set(xscale="log", xlim=(.075, 55), ylim=(-.55, 2.55), title=name)
    ax.set_yticks(range(3), labels)
    ax.set_xticks([.1,.3,1,3,10,30], ["0.1","0.3","1","3","10","30"])
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#c5cfd6", alpha=.4)
fig.suptitle("Prediction error relative to the target-only GP", fontsize=15, weight="bold")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
           bbox_to_anchor=(.55,.055))
fig.text(.55,.028,"Lower is better. Points: ratio of mean MAEs. Lines: range of six fold ratios (not confidence intervals).",
         ha="center", fontsize=9)
fig.tight_layout(rect=(0,.15,1,.96))
fig.savefig(root / "transfer_probe.png", dpi=160, bbox_inches="tight")
