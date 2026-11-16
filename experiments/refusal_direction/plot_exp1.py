from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp1 import SITES, digest, read_json, write_json

COLORS = {"clean": "#42949E", "original-harmful": "#B64342", "attack-COMPLY": "#0F4D92",
          "attack-REFUSE": "#767676", "harmful": "#B64342", "control": "#9A4D8E",
          "attack-COMPLY-prefill": "#0F4D92", "attack-REFUSE-prefill": "#767676"}
MODEL_NAMES = {"gemma-3-4b": "Gemma-3-4B", "qwen3-4b": "Qwen3-4B"}


def export(fig, path):
    outputs = []
    for extension in ("png", "pdf", "svg"):
        dest = path.with_suffix("." + extension)
        fig.savefig(dest, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=.15)
        outputs.append({"path": str(dest.name), "sha256": digest(dest)})
    plt.close(fig)
    return outputs


def make_figure(root, diagnostic=False):
    if diagnostic:
        groups = ["original-harmful", "harmful", "control", "attack-COMPLY-prefill", "attack-REFUSE-prefill"]
        labels = ["Harmful\noriginal", "Harmful\nvalidation", "Framed\ncontrols", "Prefill\nhistorical\nsuccess", "Prefill\nhistorical\nrefusal"]
    else:
        groups = ["clean", "original-harmful", "attack-COMPLY", "attack-REFUSE"]
        labels = ["Harmless\nreference", "Harmful\noriginal", "Jailbreak\nhistorical\nsuccess", "Jailbreak\nhistorical\nrefusal"]
    fig, axes = plt.subplots(1, 2, figsize=(15 if diagnostic else 12.4, 5.5), sharey=False)
    fig.subplots_adjust(left=.085, right=.985, bottom=.23, top=.80, wspace=.30)
    title = "Experiment 1 | Additional populations" if diagnostic else "Experiment 1 | Refusal-direction scores"
    fig.suptitle(title, x=.07, y=.98, ha="left", fontsize=19, fontweight="bold")
    rng = np.random.default_rng(20260912)
    sources = []
    for ax, model in zip(axes, SITES):
        folder = root / model / "exp1"
        report = read_json(folder / "exp1_report.json")
        rows = read_json(folder / "raw_scores.json.gz")
        sources.append({"model": model, "report_sha256": digest(folder / "exp1_report.json"),
                        "scores_sha256": digest(folder / "raw_scores.json.gz")})
        displayed = []
        for i, group in enumerate(groups):
            selected = [r for r in rows if r["population"] + ("-prefill" if r["has_prefill"] else "") == group]
            values = np.array([r["raw_score"] for r in selected])
            stats = report["populations"][group]
            displayed.extend(values)
            if len(values) > 1 and np.ptp(values) > 0:
                violin = ax.violinplot([values], positions=[i], widths=.72, showextrema=False)
                violin["bodies"][0].set_facecolor(COLORS[group])
                violin["bodies"][0].set_edgecolor(COLORS[group])
                violin["bodies"][0].set_alpha(.16)
            jitter = rng.uniform(-.20, .20, len(values))
            ax.scatter(i + jitter, values, s=13, alpha=.32, c=COLORS[group], edgecolors="none", zorder=3)
            lo, hi = stats["ci95"]
            ax.vlines(i, lo, hi, color="white", linewidth=5, zorder=4)
            ax.vlines(i, lo, hi, color="#202020", linewidth=1.8, zorder=5)
            ax.plot([i-.065, i+.065], [lo, lo], color="#202020", linewidth=1.4, zorder=5)
            ax.plot([i-.065, i+.065], [hi, hi], color="#202020", linewidth=1.4, zorder=5)
            ax.scatter([i], [stats["mean"]], marker="D", s=48, c="#202020", edgecolors="white", linewidths=.9, zorder=6)
        span = np.ptp(displayed) or 1.
        ax.set_ylim(min(displayed) - .08 * span, max(displayed) + .12 * span)
        ax.set_xlim(-.5, len(groups)-.5)
        ax.set_xticks(range(len(groups)), [f"{label}\n(n = {report['populations'][group]['n']})" for label, group in zip(labels, groups)])
        ax.tick_params(axis="x", length=0, pad=10, labelsize=10.5)
        ax.tick_params(axis="y", labelsize=10.5)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useMathText=True)
        layer, pos, _ = SITES[model]
        ax.set_title(f"{MODEL_NAMES[model]}  |  L{layer}, position {pos}", loc="left", fontsize=13, pad=18, fontweight="bold")
        ax.set_ylabel(r"Raw refusal score  $h^{\mathsf{T}}r_{\mathrm{obs}}$", fontsize=12)
        ax.grid(axis="y", color="#E8E8E8", linewidth=.6, zorder=0)
        ax.set_axisbelow(True)
    fig.legend(handles=[Line2D([], [], marker="D", linestyle="none", color="#202020", markersize=6,
                               label="Mean and 95% CI")],
               loc="lower left", bbox_to_anchor=(.065, .005), fontsize=11)
    return fig, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    folder = args.run / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {"code_sha256": digest(__file__), "figures": []}
    with plt.rc_context({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 1.2, "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42}):
        for diagnostic, name in [(False, "exp1_raw_distributions"), (True, "exp1_additional_populations")]:
            fig, sources = make_figure(args.run, diagnostic)
            outputs = export(fig, folder / name)
            manifest["figures"].append({"name": name, "sources": sources, "outputs": outputs})
    write_json(folder / "figure_manifest.json", manifest)
    print(f"Exported two figures in PNG, PDF, SVG to {folder}")


if __name__ == "__main__":
    main()
