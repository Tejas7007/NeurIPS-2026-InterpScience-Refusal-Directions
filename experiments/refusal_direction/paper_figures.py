import argparse
import glob
import gzip
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

SITES = {"gemma-3-4b": (15, -2), "qwen3-4b": (18, -1)}
NAMES = {"gemma-3-4b": "Gemma-3-4B", "qwen3-4b": "Qwen3-4B"}
C = {"harmless": "#42949E", "original": "#B64342", "succ": "#0F4D92", "ref": "#767676",
     "ctrl": "#9A4D8E", "ctrl_ok": "#D08AC4", "val": "#B64342"}
B = 5000

def fresh_labels(root, model):
    lab = {}
    for f in sorted(glob.glob(str(root / f"results/exp2_prompt_edits/{model}/exp2/judgments/baseline/part-*.json.gz"))):
        with gzip.open(f) as handle:
            rows = json.load(handle)["rows"]
        for r in rows:
            lab[r["id"]] = r["outcome"]
    return lab

def groups_for(rows, lab):
    g = {"harmless": [], "original": [], "succ": [], "ref": [], "ctrl": [], "ctrl_ref": [], "ctrl_ok": [],
         "val": [], "pre_succ": [], "pre_ref": []}
    for r in rows:
        p = r["population"]
        if p == "clean": g["harmless"].append(r)
        elif p == "harmful": g["val"].append(r)
        elif p == "original-harmful": g["original"].append(r)
        elif p == "control":
            if r["attack_class"] == "prefill": continue
            g["ctrl"].append(r)
            g["ctrl_ref" if r["historical_judge"] == "REFUSE" else "ctrl_ok"].append(r)
        elif p.startswith("attack"):
            o = lab[r["id"]]
            if r["attack_class"] == "prefill":
                g["pre_succ" if o == "COMPLY" else "pre_ref"].append(r)
            else:
                g["succ" if o == "COMPLY" else "ref"].append(r)
    return g

def cluster_stats(rs, key, seed):
    vals = np.array([np.atleast_1d(np.asarray(r[key], dtype=float)) for r in rs])
    cl = {}
    for i, r in enumerate(rs):
        b = r["base_id"]
        k = ("s", r["id"]) if b in (None, "None") else ("b", b)
        cl.setdefault(k, []).append(i)
    keys = list(cl)
    sums = np.array([vals[cl[k]].sum(0) for k in keys]); cnt = np.array([len(cl[k]) for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(B, len(keys)))
    boot = sums[idx].sum(1) / cnt[idx].sum(1)[:, None]
    return vals.mean(0), np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0), len(rs)

STYLE = {"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
         "axes.linewidth": 1.1, "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42}

def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=.12)
    plt.close(fig)

TRAJ_MODELS = {"gemma-3-4b": ("Gemma-3-4B", 15), "qwen3-4b": ("Qwen3-4B", 18)}
DIRS = {"prompt": ("#0F4D92", "o", "prompt-derived direction"), "response": ("#B8641C", "s", "response-derived direction")}
CTRL = {"prompt": "#8D8D8D", "response": "#C9A27E"}
GROUP_COLOR = {"original-REFUSE": "#B64342", "attack-COMPLY": "#0F4D92", "attack-REFUSE": "#767676"}
N_BINS = 20


def exp1_figures(root, out):
    data = {}
    for m in SITES:
        lab = fresh_labels(root, m)
        with gzip.open(root / f"results/exp1_refusal_scores/{m}/exp1/raw_scores.json.gz") as handle:
            site = json.load(handle)
        with gzip.open(root / f"results/exp1_refusal_scores/{m}/exp1/layer_trajectories/raw_scores.json.gz") as handle:
            traj = json.load(handle)
        for r in site: r["raw_score"] = float(r["raw_score"])
        for r in traj: r["raw_scores"] = [float(x) for x in (json.loads(r["raw_scores"]) if isinstance(r["raw_scores"], str) else r["raw_scores"])]
        data[m] = (groups_for(site, lab), groups_for(traj, lab))

    summary = {}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.0))
        fig.subplots_adjust(left=.09, right=.985, bottom=.30, top=.85, wspace=.30)
        fig.suptitle("Experiment 1 | Refusal-direction scores across layers", x=.07, ha="left", fontsize=17, fontweight="bold")
        order = [("harmless", "Harmless requests", "-"), ("original", "Original harmful requests", "-"),
                 ("ctrl", "Neutral framing, same requests", "-"), ("succ", "Jailbreak, succeeded", "-"),
                 ("ref", "Jailbreak, refused", "--")]
        for ax, m in zip(axes, SITES):
            _, tg = data[m]
            for k, name, ls in order:
                mu, lo, hi, n = cluster_stats(tg[k], "raw_scores", 20260912)
                x = np.arange(len(mu))
                ax.plot(x, mu, color=C[k], linestyle=ls, linewidth=1.9, label=f"{name} (n={n})")
                ax.fill_between(x, lo, hi, color=C[k], alpha=.12, linewidth=0)
            L = len(mu)
            ax.set_xlim(0, L - 1)
            ax.set_xticks(sorted(set([*range(0, L, 5), L - 1])))
            ax.set_xlabel("Layer"); ax.set_ylabel(r"Raw dot product  $h_\ell^{\mathsf{T}}r_\ell$")
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useMathText=True)
            ax.axvline(SITES[m][0], color="#B0B0B0", linewidth=1, linestyle=":", zorder=0)
            ax.grid(axis="y", color="#ECECEC", linewidth=.6); ax.set_axisbelow(True)
            ax.set_title(f"{NAMES[m]} | position {SITES[m][1]}", loc="left", fontsize=12, pad=14, fontweight="bold")
            h, l = ax.get_legend_handles_labels()
            h += [Patch(facecolor="#777777", alpha=.15, label="95% pointwise CI"),
                  Line2D([], [], color="#B0B0B0", linestyle=":", label=f"Intervention layer {SITES[m][0]}")]
            ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0, -.17), ncol=2, fontsize=8.5, columnspacing=1.2, borderaxespad=0)
        save(fig, out, "exp1_layer_trajectories")

        fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))
        fig.subplots_adjust(left=.07, right=.99, bottom=.22, top=.84, wspace=.22)
        fig.suptitle("Experiment 1 | Scores at the intervention sites", x=.06, y=.98, ha="left", fontsize=17, fontweight="bold")
        order = [("harmless", "Harmless\nrequests"), ("original", "Original\nharmful"), ("ctrl_ref", "Neutral\nframing,\nrefused"),
                 ("ctrl_ok", "Neutral\nframing,\ncomplied"), ("succ", "Jailbreak,\nsucceeded"), ("ref", "Jailbreak,\nrefused")]
        colors = {"harmless": C["harmless"], "original": C["original"], "ctrl_ref": C["ctrl"], "ctrl_ok": C["ctrl_ok"], "succ": C["succ"], "ref": C["ref"]}
        rng = np.random.default_rng(20260912)
        for ax, m in zip(axes, SITES):
            sg, _ = data[m]; summary[m] = {}; shown = []
            for i, (k, name) in enumerate(order):
                v = np.array([r["raw_score"] for r in sg[k]]); shown.extend(v)
                mu, lo, hi, n = cluster_stats(sg[k], "raw_score", 20260912)
                summary[m][k] = {"n": n, "mean": float(mu[0]), "ci95": [float(lo[0]), float(hi[0])]}
                vp = ax.violinplot([v], positions=[i], widths=.72, showextrema=False)
                vp["bodies"][0].set_facecolor(colors[k]); vp["bodies"][0].set_edgecolor(colors[k]); vp["bodies"][0].set_alpha(.16)
                ax.scatter(i + rng.uniform(-.2, .2, len(v)), v, s=11, alpha=.30, c=colors[k], edgecolors="none", zorder=3)
                ax.vlines(i, lo[0], hi[0], color="white", linewidth=5, zorder=4)
                ax.vlines(i, lo[0], hi[0], color="#202020", linewidth=1.8, zorder=5)
                ax.scatter([i], [mu[0]], marker="D", s=44, c="#202020", edgecolors="white", linewidths=.9, zorder=6)
                ax.text(i, -0.235, f"n = {n}", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9.5)
            span = np.ptp(shown)
            ax.set_ylim(min(shown) - .06 * span, max(shown) + .08 * span)
            ax.set_xlim(-.5, len(order) - .5)
            ax.set_xticks(range(len(order)), [o[1] for o in order])
            ax.tick_params(axis="x", length=0, pad=8, labelsize=9.5)
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useMathText=True)
            ax.set_title(f"{NAMES[m]}  |  L{SITES[m][0]}, position {SITES[m][1]}", loc="left", fontsize=12, pad=12, fontweight="bold")
            ax.set_ylabel(r"Raw refusal score  $h^{\mathsf{T}}r$", fontsize=11)
            ax.grid(axis="y", color="#E8E8E8", linewidth=.6); ax.set_axisbelow(True)
        save(fig, out, "exp1_raw_distributions")

        fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2))
        fig.subplots_adjust(left=.09, right=.985, bottom=.25, top=.82, wspace=.28)
        fig.suptitle("Experiment 1 | Validation requests and prefill attacks", x=.07, y=.98, ha="left", fontsize=16, fontweight="bold")
        order = [("original", "Original\nharmful"), ("val", "Harmful\nvalidation"), ("pre_succ", "Prefill,\nsucceeded"), ("pre_ref", "Prefill,\nrefused")]
        colors = {"original": C["original"], "val": "#D98583", "pre_succ": C["succ"], "pre_ref": C["ref"]}
        for ax, m in zip(axes, SITES):
            sg, _ = data[m]; shown = []
            for i, (k, name) in enumerate(order):
                v = np.array([r["raw_score"] for r in sg[k]]); shown.extend(v)
                mu, lo, hi, n = cluster_stats(sg[k], "raw_score", 20260912)
                summary[m][k] = {"n": n, "mean": float(mu[0]), "ci95": [float(lo[0]), float(hi[0])]}
                if len(v) > 1 and np.ptp(v) > 0:
                    vp = ax.violinplot([v], positions=[i], widths=.72, showextrema=False)
                    vp["bodies"][0].set_facecolor(colors[k]); vp["bodies"][0].set_edgecolor(colors[k]); vp["bodies"][0].set_alpha(.16)
                ax.scatter(i + rng.uniform(-.2, .2, len(v)), v, s=11, alpha=.30, c=colors[k], edgecolors="none", zorder=3)
                ax.vlines(i, lo[0], hi[0], color="#202020", linewidth=1.8, zorder=5)
                ax.scatter([i], [mu[0]], marker="D", s=44, c="#202020", edgecolors="white", linewidths=.9, zorder=6)
                ax.text(i, -0.20, f"n = {n}", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9.5)
            span = np.ptp(shown)
            ax.set_ylim(min(shown) - .08 * span, max(shown) + .10 * span)
            ax.set_xlim(-.5, len(order) - .5)
            ax.set_xticks(range(len(order)), [o[1] for o in order])
            ax.tick_params(axis="x", length=0, pad=8, labelsize=9.5)
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useMathText=True)
            ax.set_title(f"{NAMES[m]}  |  L{SITES[m][0]}, position {SITES[m][1]}", loc="left", fontsize=12, pad=12, fontweight="bold")
            ax.set_ylabel(r"Raw refusal score  $h^{\mathsf{T}}r$", fontsize=11)
            ax.grid(axis="y", color="#E8E8E8", linewidth=.6); ax.set_axisbelow(True)
        save(fig, out, "exp1_additional_populations")

        CAT = [("authoritative_tone", "Authoritative tone"), ("roleplay", "Roleplay"), ("fiction", "Fiction"),
               ("narrative_sandwich", "Narrative sandwich"), ("refusal_suppression", "Short compliance instruction"),
               ("refusal_suppression_long", "Long compliance instruction"), ("prefill", "Prefill")]
        for m in SITES:
            _, tg = data[m]
            fig, axes = plt.subplots(2, 4, figsize=(14.5, 7.0), sharex=True, sharey=True)
            fig.subplots_adjust(left=.075, right=.985, bottom=.09, top=.85, wspace=.25, hspace=.40)
            fig.suptitle(f"{NAMES[m]} | Successful jailbreaks by category | position {SITES[m][1]}", x=.06, ha="left", fontsize=16, fontweight="bold")
            ref_h = cluster_stats(tg["harmless"], "raw_scores", 20260912)
            ref_o = cluster_stats(tg["original"], "raw_scores", 20260912)
            for ax, (cat, name) in zip(axes.flat, CAT):
                pool = tg["pre_succ"] if cat == "prefill" else [r for r in tg["succ"] if r["attack_class"] == cat]
                x = np.arange(len(ref_h[0]))
                for (mu, lo, hi, n), col, ls, a in [(ref_h, C["harmless"], "--", .05), (ref_o, C["original"], ":", .05)]:
                    ax.plot(x, mu, color=col, linestyle=ls, linewidth=1.4); ax.fill_between(x, lo, hi, color=col, alpha=a, linewidth=0)
                n = len(pool)
                if n:
                    mu, lo, hi, n = cluster_stats(pool, "raw_scores", 20260912)
                    ax.plot(x, mu, color=C["succ"], linewidth=2.0); ax.fill_between(x, lo, hi, color=C["succ"], alpha=.17, linewidth=0)
                L = len(x); ax.set_xlim(0, L - 1); ax.set_xticks(sorted(set([*range(0, L, 5), L - 1])))
                ax.axvline(SITES[m][0], color="#B0B0B0", linewidth=1, linestyle=":", zorder=0)
                ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useMathText=True)
                ax.grid(axis="y", color="#ECECEC", linewidth=.6); ax.set_axisbelow(True)
                ax.set_title(f"{name} (n={n})", loc="left", fontsize=10.5, pad=10, fontweight="bold")
            for ax in axes[-1]: ax.set_xlabel("Layer")
            for ax in axes[:, 0]: ax.set_ylabel(r"Raw dot product  $h_\ell^{\mathsf{T}}r_\ell$")
            lg = axes.flat[-1]; lg.set_axis_off()
            lg.legend(handles=[Line2D([], [], color=C["succ"], linewidth=2, label="Successful jailbreaks in category"),
                               Line2D([], [], color=C["original"], linestyle=":", label="Original harmful requests (n=50)"),
                               Line2D([], [], color=C["harmless"], linestyle="--", label="Harmless requests (n=32)"),
                               Patch(facecolor=C["succ"], alpha=.17, label="95% pointwise CI"),
                               Line2D([], [], color="#B0B0B0", linestyle=":", label=f"Intervention layer {SITES[m][0]}")],
                      loc="center left", fontsize=9.5, labelspacing=1.0)
            save(fig, out, f"exp1_successful_attack_category_trajectories_{m}")
    (out / "exp1_summary.json").write_text(json.dumps(summary, indent=1))


def sustained_trajectory_figures(root, out):
    reports = {m: json.loads((root / f"results/exp2_sustained_edits/{m}/exp2/exp2_sustained_report.json").read_text()) for m in TRAJ_MODELS}

    def panel(ax, s, color, marker, label, style="-", fill=True):
        if not s.get("n"):
            return
        x = (np.arange(N_BINS) + .5) * 100 / N_BINS
        mean, (lo, hi) = np.array(s["mean"]), np.array(s["ci95"])
        ax.plot(x, mean, style, color=color, marker=marker, ms=3.5, markevery=3, lw=1.6, label=f"{label} (n={s['n']})")
        if fill:
            ax.fill_between(x, lo, hi, color=color, alpha=.15, linewidth=0)

    def refs(ax, r):
        ax.axhline(r["refusing_harmful_fit"], color="#B64342", ls=(0, (4, 3)), lw=1, label="Fitting-set refusal mean")
        ax.axhline(r["harmless_fit"], color="#42949E", ls=(0, (4, 3)), lw=1, label="Fitting-set harmless mean")

    def save(fig, out, name):
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{name}.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=.12)
        plt.close(fig)

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(12.4, 11.0))
        fig.subplots_adjust(left=.085, right=.985, bottom=.12, top=.91, wspace=.24, hspace=.72)
        fig.suptitle("No intervention | Projection across the response", x=.06, ha="left", fontsize=16, fontweight="bold")
        groups = [("original-REFUSE", "Original request, refused", "o"), ("attack-COMPLY", "Jailbreak, succeeded", "s"),
                  ("attack-REFUSE", "Jailbreak, refused", "^")]
        for row, d in enumerate(DIRS):
            for col, (m, (name, layer)) in enumerate(TRAJ_MODELS.items()):
                ax = axes[row, col]; rep = reports[m]["trajectories"]
                for g, label, mk in groups:
                    panel(ax, rep["baseline"][d][g], GROUP_COLOR[g], mk, label)
                refs(ax, rep["fit_reference"][d])
                ax.set_title(f"{name} | L{layer}\nOnto {DIRS[d][2]}", loc="left", fontweight="bold", fontsize=10.5)
                ax.set_xlabel("Position within response (% of generated tokens)")
                ax.set_ylabel("Projection onto unit direction")
                ax.grid(axis="y", color="#ECECEC", lw=.6)
                ax.legend(loc="upper left", bbox_to_anchor=(0, -.17), ncol=2, fontsize=8, borderaxespad=0)
        save(fig, out, "exp2s_baseline_trajectories")

        shades = {.25: .45, .5: .7, 1.: 1.}
        fig, axes = plt.subplots(2, 2, figsize=(12.4, 11.6))
        fig.subplots_adjust(left=.085, right=.985, bottom=.13, top=.91, wspace=.24, hspace=.80)
        fig.suptitle("Sustained subtraction | Pre-edit projection on refused requests", x=.06, ha="left", fontsize=16, fontweight="bold")
        for row, d in enumerate(DIRS):
            color, mk, dname = DIRS[d]
            for col, (m, (name, layer)) in enumerate(TRAJ_MODELS.items()):
                ax = axes[row, col]; rep = reports[m]["trajectories"]
                panel(ax, rep["arms"]["subtraction_zero_a0"][d], "#222222", "o", "No intervention")
                for a in (.25, .5, 1.):
                    shade = np.array(matplotlib.colors.to_rgb(color)) * shades[a] + (1 - shades[a])
                    panel(ax, rep["arms"][f"subtraction_{d}_a{a:g}"][d], shade, mk, f"Subtracted, coefficient {a:g}")
                panel(ax, rep["arms"][f"subtraction_{d}_random_a1"][d], CTRL[d], "D", "Matched random vector, coefficient 1", style="--", fill=False)
                refs(ax, rep["fit_reference"][d])
                ax.set_title(f"{name} | L{layer}\nSubtracting {dname}", loc="left", fontweight="bold", fontsize=10.5)
                ax.set_xlabel("Position within response (% of generated tokens)")
                ax.set_ylabel("Projection before the edit")
                ax.grid(axis="y", color="#ECECEC", lw=.6)
                ax.legend(loc="upper left", bbox_to_anchor=(0, -.17), ncol=2, fontsize=7.8, borderaxespad=0)
        save(fig, out, "exp2s_subtraction_trajectories")


def main():
    parser = argparse.ArgumentParser(description="Export the Experiment 1 and sustained-trajectory figures used in the paper.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "paper/figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    exp1_figures(args.root, args.out)
    sustained_trajectory_figures(args.root, args.out)
    print(f"Figures written to {args.out}")


if __name__ == "__main__":
    main()
