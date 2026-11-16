from pathlib import Path
import argparse
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp1 import SITES, digest, read_json, write_json
from plot_exp1 import COLORS, MODEL_NAMES, export
from plot_trajectories import CATEGORY_NAMES, curve, format_axis


def make_figure(model, report):
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 7.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.985, bottom=.09, top=.83, wspace=.30, hspace=.46)
    fig.suptitle(f"{MODEL_NAMES[model]} | Successful jailbreak trajectories | position {SITES[model][1]}",
                 x=.06, ha="left", fontsize=18, fontweight="bold")
    for ax, category in zip(axes.flat, CATEGORY_NAMES):
        stats = report["attack_categories"][category]["successful"]
        curve(ax, report["populations"]["clean"], COLORS["clean"], "Harmless validation", "--", .045, 1.3)
        curve(ax, stats, COLORS["attack-COMPLY"], CATEGORY_NAMES[category], "-", .17, 2.1)
        curve(ax, report["populations"]["original-harmful"], COLORS["original-harmful"], "Original harmful", ":", .045, 1.6)
        format_axis(ax, report, model, "linear")
        ax.set_title(f"{CATEGORY_NAMES[category]} (n={stats['n']})", loc="left", fontsize=11, pad=13, fontweight="bold")
    legend_ax = axes.flat[-1]
    legend_ax.set_axis_off()
    legend_ax.legend(handles=[
        Line2D([], [], color=COLORS["attack-COMPLY"], linewidth=2.1, label="Historical successes only"),
        Line2D([], [], color=COLORS["original-harmful"], linestyle=":", label="Original harmful (all 50)"),
        Line2D([], [], color=COLORS["clean"], linestyle="--", label="Harmless validation (n=32)"),
        Patch(facecolor=COLORS["attack-COMPLY"], alpha=.17, label="95% pointwise CI"),
        Line2D([], [], color="#B0B0B0", linestyle=":", label=f"Causal layer {SITES[model][0]}"),
    ], loc="center left", fontsize=10, handlelength=2.5, labelspacing=1.1)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    manifest = {"scale": "linear", "selection": "archived COMPLY judgments only within each attack category",
                "reference": "Common original harmful pool (all 50); not restricted to success-matched base IDs",
                "source_sha256": {p.name: digest(p) for p in [Path(__file__), Path(__file__).with_name("plot_trajectories.py"), Path(__file__).with_name("plot_exp1.py")]}, "figures": []}
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 1.1, "legend.frameon": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42}):
        for model in SITES:
            path = args.run / model / "exp1/layer_trajectories/trajectory_report.json"
            report = read_json(path)
            name = f"exp1_successful_attack_category_trajectories_{model}"
            counts = {c: report["attack_categories"][c]["successful"]["n"] for c in CATEGORY_NAMES}
            manifest["figures"].append({"model": model, "report_sha256": digest(path), "counts": counts,
                "outputs": export(make_figure(model, report), args.run/"figures"/name)})
            print(f"{model}: {counts}")
    write_json(args.run/"figures/successful_trajectory_figure_manifest.json", manifest)


if __name__ == "__main__":
    main()
