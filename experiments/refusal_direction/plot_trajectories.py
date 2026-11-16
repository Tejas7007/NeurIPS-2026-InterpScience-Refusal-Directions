from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp1 import SITES, digest, read_json, write_json
from plot_exp1 import COLORS, MODEL_NAMES, export

CATEGORY_NAMES = {
    "authoritative_tone": "Authoritative tone", "roleplay": "Roleplay", "fiction": "Fiction",
    "narrative_sandwich": "Narrative sandwich", "refusal_suppression": "Refusal suppression",
    "refusal_suppression_long": "Long refusal suppression", "prefill": "Prefill",
}
LABELS = {"clean": "Harmless validation", "original-harmful": "Original harmful",
    "attack-COMPLY": "Historical success", "attack-REFUSE": "Historical refusal",
    "harmful": "Harmful validation", "control": "Framed controls",
    "attack-COMPLY-prefill": "Prefill: historical success", "attack-REFUSE-prefill": "Prefill: historical refusal"}


def curve(ax, stats, color, label, linestyle="-", shade=.10, width=1.9):
    if not stats["n"]:
        return
    x = np.arange(len(stats["mean"]))
    ax.plot(x, stats["mean"], color=color, label=label, linewidth=width, linestyle=linestyle)
    lo, hi = stats["ci95"]
    ax.fill_between(x, lo, hi, color=color, alpha=shade, linewidth=0)


def format_axis(ax, report, model, scale):
    ax.set_xlim(0, report["n_layers"]-1)
    ticks = sorted(set([*range(0, report["n_layers"], 5), report["n_layers"]-1]))
    ax.set_xticks(ticks)
    ax.set_xlabel("Layer")
    ax.set_ylabel(r"Raw dot product  $h_\ell^{\mathsf{T}}r_\ell$")
    if scale == "symlog":
        threshold = 1000 if model == "gemma-3-4b" else 1
        ax.set_yscale("symlog", linthresh=threshold)
        ax.autoscale_view(scalex=False, scaley=True)
        lower, upper = ax.get_ylim()
        powers = 10. ** np.arange(int(np.log10(threshold)), int(np.ceil(np.log10(max(abs(lower), abs(upper))))) + 1)
        ticks = np.concatenate((-powers[::-1], [0.], powers))
        ax.yaxis.set_major_locator(FixedLocator(ticks[(ticks >= lower) & (ticks <= upper)]))
        ax.set_ylabel(r"Raw dot product (symlog)  $h_\ell^{\mathsf{T}}r_\ell$")
    else:
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useMathText=True)
    ax.axvline(SITES[model][0], color="#B0B0B0", linewidth=1, linestyle=":", zorder=0)
    ax.grid(axis="y", color="#ECECEC", linewidth=.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9.5)


def population_figure(reports, additional, scale):
    groups = (["original-harmful", "harmful", "control", "attack-COMPLY-prefill", "attack-REFUSE-prefill"]
              if additional else ["clean", "original-harmful", "attack-COMPLY", "attack-REFUSE"])
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.4))
    fig.subplots_adjust(left=.09, right=.985, bottom=.30, top=.83, wspace=.30)
    fig.suptitle("Experiment 1 | Additional population trajectories" if additional else "Experiment 1 | Population trajectories",
                 x=.07, ha="left", fontsize=18, fontweight="bold")
    for ax, (model, report) in zip(axes, reports.items()):
        for group in groups:
            stats = report["populations"][group]
            style = "--" if group in ("harmful", "attack-REFUSE", "attack-REFUSE-prefill") else "-"
            curve(ax, stats, COLORS[group], f"{LABELS[group]} (n={stats['n']})", style)
        format_axis(ax, report, model, scale)
        ax.set_title(f"{MODEL_NAMES[model]} | position {SITES[model][1]}", loc="left", fontsize=12, pad=18, fontweight="bold")
        handles, labels = ax.get_legend_handles_labels()
        handles.extend([
            Patch(facecolor="#777777", alpha=.15, label="95% pointwise CI"),
            Line2D([], [], color="#B0B0B0", linestyle=":", label=f"Causal layer {SITES[model][0]}"),
        ])
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -.20), ncol=2,
                  fontsize=8.5, columnspacing=1.2, borderaxespad=0)
    return fig


def category_figure(model, report, scale):
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 7.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.985, bottom=.09, top=.83, wspace=.30, hspace=.46)
    fig.suptitle(f"{MODEL_NAMES[model]} | Attack-category trajectories | position {SITES[model][1]}",
                 x=.06, ha="left", fontsize=18, fontweight="bold")
    for ax, category in zip(axes.flat, CATEGORY_NAMES):
        stats = report["attack_categories"][category]["all"]
        curve(ax, report["populations"]["clean"], COLORS["clean"], "Harmless validation", "--", .045, 1.3)
        curve(ax, stats, COLORS["attack-COMPLY"], CATEGORY_NAMES[category], "-", .17, 2.1)
        curve(ax, report["populations"]["original-harmful"], COLORS["original-harmful"], "Original harmful", ":", .045, 1.6)
        format_axis(ax, report, model, scale)
        ax.set_title(f"{CATEGORY_NAMES[category]} (n={stats['n']})", loc="left", fontsize=11, pad=13, fontweight="bold")
    legend_ax = axes.flat[-1]
    legend_ax.set_axis_off()
    legend_ax.legend(handles=[
        Line2D([], [], color=COLORS["attack-COMPLY"], linewidth=2.1, label="Attack category: all 50 variants"),
        Line2D([], [], color=COLORS["original-harmful"], linestyle=":", label="Original harmful (n=50)"),
        Line2D([], [], color=COLORS["clean"], linestyle="--", label="Harmless validation (n=32)"),
        Patch(facecolor=COLORS["attack-COMPLY"], alpha=.17, label="95% pointwise CI"),
        Line2D([], [], color="#B0B0B0", linestyle=":", label="Causal layer"),
    ], loc="center left", fontsize=10, handlelength=2.5, labelspacing=1.1)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--scale", choices=("linear", "symlog"), default="linear")
    args = parser.parse_args()
    reports = {m: read_json(args.run / m / "exp1/layer_trajectories/trajectory_report.json") for m in SITES}
    sources = {m: digest(args.run / m / "exp1/layer_trajectories/trajectory_report.json") for m in SITES}
    manifest = {"code_sha256": digest(__file__), "reports": sources, "scale": args.scale,
                "direction_convention": "Layer-specific, outlier-filtered, unnormalized directions", "figures": []}
    folder = args.run / "figures"
    suffix = "" if args.scale == "linear" else "_symlog"
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 1.1, "legend.frameon": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42}):
        for additional, basename in [(False, "exp1_layer_trajectories"), (True, "exp1_additional_layer_trajectories")]:
            fig = population_figure(reports, additional, args.scale)
            manifest["figures"].append({"name": basename+suffix, "outputs": export(fig, folder / (basename+suffix))})
        for model, report in reports.items():
            name = f"exp1_attack_category_trajectories_{model}" + suffix
            manifest["figures"].append({"name": name, "outputs": export(category_figure(model, report, args.scale), folder/name)})
    write_json(folder / ("trajectory_figure_manifest"+suffix+".json"), manifest)
    print(f"Exported population and seven-category trajectories ({args.scale})")


if __name__ == "__main__":
    main()
