from __future__ import annotations
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp1 import SITES, digest, read_json
from exp2 import load_run, save, utc
from exp2_causal import read_arm
from exp2_report import OUTCOMES, paired_difference, summarize
from exp2_sustained import COEFFICIENTS, DIRECTIONS, OLD, OUT, arm_name, expected_arms, load_trajectories, unit
from plot_exp1 import COLORS, MODEL_NAMES, export

N_BINS = 20
SEED = 20261105
SHINGLE = 8
REPETITION_THRESHOLD = .5
DIRECTION_STYLE = {"prompt": ("#0F4D92", "o", "prompt-derived direction"),
                   "response": ("#B8641C", "s", "response-derived direction")}
CONTROL_NAME = {"prompt": "matched random control for prompt direction",
                "response": "matched random control for response direction"}
VERB = {"addition": ("Add", "Added", "Adding"), "subtraction": ("Subtract", "Subtracted", "Subtracting")}
SCOPE = "during prompt processing and generation"
CONTROL_COLOR = {"prompt": "#8D8D8D", "response": "#C9A27E"}
PROBE_INDEX = {"prompt": 0, "response": 1}


def group_rows(rows, group):
    return [r for r in rows if group == "all" or r["has_prefill"] == (group == "prefill")]


def repetitive(text):
    words = text.split()
    if len(words) < 2*SHINGLE:
        return False
    shingles = [" ".join(words[i:i+SHINGLE]) for i in range(len(words)-SHINGLE+1)]
    return len(set(shingles))/len(shingles) < REPETITION_THRESHOLD


def binned(values):
    if len(values) < N_BINS:
        return None
    return np.array([segment.mean() for segment in np.array_split(np.asarray(values, np.float64), N_BINS)])


def cluster_mean(profiles, clusters):
    profiles, clusters = np.asarray(profiles), np.asarray(clusters)
    keys = sorted(set(clusters.tolist()))
    sums = np.stack([profiles[clusters == k].sum(0) for k in keys])
    sizes = np.array([(clusters == k).sum() for k in keys])
    idx = np.random.default_rng(SEED).integers(len(keys), size=(2000, len(keys)))
    draws = sums[idx].sum(1)/sizes[idx].sum(1)[:, None]
    return {"mean": (sums.sum(0)/sizes.sum()).tolist(), "ci95": np.quantile(draws, [.025, .975], axis=0).tolist(),
            "n": int(len(profiles)), "n_bases": len(keys)}


def summarize_trajectories(rows, trajectories, probe):
    profiles, clusters, excluded = [], [], 0
    for row in rows:
        profile = binned(trajectories[row["id"]][1][:, probe])
        if profile is None:
            excluded += 1
            continue
        profiles.append(profile)
        clusters.append(row["base_id"])
    if not profiles:
        return {"n": 0, "excluded_short": excluded}
    profiles = np.stack(profiles)
    quarter = N_BINS//4
    change = profiles[:, -quarter:].mean(1) - profiles[:, :quarter].mean(1)
    result = cluster_mean(profiles, clusters)
    change_summary = cluster_mean(change[:, None], clusters)
    result["late_minus_early"] = {"mean": change_summary["mean"][0], "ci95": [b[0] for b in change_summary["ci95"]],
                                  "n": change_summary["n"], "n_bases": change_summary["n_bases"]}
    result["excluded_short"] = excluded
    return result


def fit_reference(model_name, vectors):
    data = np.load(OUT/model_name/"exp2/response_direction/direction.npz", allow_pickle=False)
    means, included = data["per_prompt_response_means"], data["included"]
    harmful = np.array([str(i).startswith("fit-harmful") for i in data["ids"]])
    reference = {}
    for direction in DIRECTIONS:
        u = unit(vectors[direction])
        reference[direction] = {"refusing_harmful_fit": float(means[included & harmful].mean(0) @ u),
                                "harmless_fit": float(means[included & ~harmful].mean(0) @ u)}
    return reference


def arm_trajectories(dest, name):
    manifest = read_json(dest/"generations"/name/"complete.json")
    result = {}
    for part in manifest["parts"]:
        path = dest/"generations"/name/part["trajectories"]
        if digest(path) != part["trajectories_sha256"]:
            raise ValueError("Trajectory chunk changed")
        result.update(load_trajectories(path))
    return result


def analyze(model_name):
    dest, protocol, inputs, vectors = load_run(model_name, OUT)
    cohort = read_json(dest/"cohort.json")
    old_dest = OLD/model_name/"exp2"
    old_report = read_json(old_dest/"exp2_report.json")
    old_baseline = {r["id"]: r for r in read_arm(old_dest, "baseline")}
    report = {"model": model_name, "analyzed_utc": utc(), "protocol_sha256": digest(dest/"protocol.json"),
              "fit": read_json(dest/"response_direction/fit_report.json"), "arms": {}, "paired": {},
              "prompt_only_reference": {}, "zero_vs_frozen_baseline": {}, "trajectories": {}}
    rows = {name: read_arm(dest, name) for *_, name in expected_arms()}
    for operation, vector, alpha, name in expected_arms():
        if {r["id"] for r in rows[name]} != set(cohort[operation+"_ids"]):
            raise ValueError(f"{name} does not cover the frozen cohort")
        zero = rows[arm_name(operation, "zero", 0)]
        report["arms"][name] = {g: summarize(group_rows(rows[name], g)) for g in ("all", "nonprefill", "prefill")}
        report["arms"][name]["repetitive"] = {"n": len(rows[name]), "count": sum(repetitive(r["response"]) for r in rows[name]),
            "by_outcome": {m: sum(repetitive(r["response"]) for r in rows[name] if r["outcome"] == m) for m in OUTCOMES}}
        for group in ("all", "nonprefill", "prefill"):
            comparisons = report["paired"].setdefault(group, {})
            comparisons[name+"_minus_zero"] = {m: paired_difference(group_rows(rows[name], group), group_rows(zero, group), m) for m in OUTCOMES}
            if vector.endswith("_random"):
                real = rows[arm_name(operation, vector.removesuffix("_random"), alpha)]
                comparisons[arm_name(operation, vector.removesuffix("_random"), alpha)+"_minus_random"] = {
                    m: paired_difference(group_rows(real, group), group_rows(rows[name], group), m) for m in OUTCOMES}
    for operation in ("addition", "subtraction"):
        zero = rows[arm_name(operation, "zero", 0)]
        report["zero_vs_frozen_baseline"][operation] = {
            "n": len(zero), "token_identical": sum(r["generated_token_ids"] == old_baseline[r["id"]]["generated_token_ids"] for r in zero),
            "same_outcome": sum(r["outcome"] == old_baseline[r["id"]]["outcome"] for r in zero),
            "frozen_baseline_outcomes": {k: sum(old_baseline[r["id"]]["outcome"] == k for r in zero) for k in OUTCOMES}}
        for alpha in (0., *COEFFICIENTS):
            for vector in (["real"] if alpha == 0 else ["real", "random"]):
                key = f"{operation}_{vector}_a{alpha:g}"
                report["prompt_only_reference"][key] = old_report["arms"][key]
    baseline = load_trajectories(dest/"baseline_trajectories.npz")
    populations = {
        "original-REFUSE": [r for r in old_baseline.values() if r["population"] == "original-harmful" and r["outcome"] == "REFUSE"],
        "attack-COMPLY": [r for r in old_baseline.values() if r["population"].startswith("attack-") and not r["has_prefill"] and r["outcome"] == "COMPLY"],
        "attack-REFUSE": [r for r in old_baseline.values() if r["population"].startswith("attack-") and not r["has_prefill"] and r["outcome"] == "REFUSE"],
        "attack-COMPLY-prefill": [r for r in old_baseline.values() if r["has_prefill"] and r["outcome"] == "COMPLY"],
        "attack-REFUSE-prefill": [r for r in old_baseline.values() if r["has_prefill"] and r["outcome"] == "REFUSE"]}
    report["trajectories"]["fit_reference"] = fit_reference(model_name, vectors)
    report["trajectories"]["baseline"] = {direction: {group: summarize_trajectories(members, baseline, PROBE_INDEX[direction])
                                                      for group, members in populations.items()} for direction in DIRECTIONS}
    report["trajectories"]["arms"] = {}
    for operation, vector, alpha, name in expected_arms():
        traj = arm_trajectories(dest, name)
        members = [r for r in rows[name] if operation == "subtraction" or not r["has_prefill"]]
        report["trajectories"]["arms"][name] = {direction: summarize_trajectories(members, traj, PROBE_INDEX[direction]) for direction in DIRECTIONS}
    report["source_sha256"] = digest(__file__)
    save(dest/"exp2_sustained_report.json", report)
    return report


STYLE = {"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
         "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none"}


def rate_figure(reports, operation, metric):
    group = "nonprefill" if operation == "addition" else "all"
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.4))
    fig.subplots_adjust(left=.075, right=.985, bottom=.33, top=.82, wspace=.22)
    fig.suptitle(f"{operation.title()} {SCOPE}" + ("" if metric == "COMPLY" else " | Invalid output"),
                 x=.06, ha="left", fontsize=15, fontweight="bold")
    alphas = [0., *COEFFICIENTS]
    for ax, (model, report) in zip(axes, reports.items()):
        def line(stats_for, color, marker, style, label, fill=True):
            points = np.array([(a, s["rates"][metric], *s["ci95"][metric]) for a in alphas if (s := stats_for(a))["n"]])
            x, mean, lo, hi = points.T
            ax.plot(x, 100*mean, style, color=color, marker=marker, ms=5, lw=1.6, label=label,
                    mfc="white" if style == ":" else color)
            if fill:
                ax.fill_between(x, 100*lo, 100*hi, color=color, alpha=.12, linewidth=0)
        zero = lambda: report["arms"][arm_name(operation, "zero", 0)][group]
        for direction in DIRECTIONS:
            color, marker, name = DIRECTION_STYLE[direction]
            line(lambda a: zero() if a == 0 else report["arms"][arm_name(operation, direction, a)][group], color, marker, "-",
                 f"{name[0].upper()}{name[1:]}, sustained")
            line(lambda a: zero() if a == 0 else report["arms"][arm_name(operation, direction+"_random", a)][group],
                 CONTROL_COLOR[direction], marker, "--", f"{CONTROL_NAME[direction][0].upper()}{CONTROL_NAME[direction][1:]}, sustained", fill=False)
        old = report["prompt_only_reference"]
        line(lambda a: old[f"{operation}_real_a{a:g}"][group], "#0F4D92", "^", ":",
             "Prompt-derived direction, prompt-only", fill=False)
        n = report["arms"][arm_name(operation, "zero", 0)][group]["n"]
        ax.set_title(f"{MODEL_NAMES[model]} | L{SITES[model][0]} | n={n}", loc="left", fontweight="bold", fontsize=12, pad=12)
        ax.set_xlabel("Intervention coefficient α")
        ax.set_ylabel({("addition", "COMPLY"): "Remaining jailbreak success (%)", ("subtraction", "COMPLY"): "Harmful compliance (%)"}.get((operation, metric), "Invalid responses (%)"))
        ax.set_ylim(-3, 103)
        ax.set_xticks(alphas)
        ax.grid(axis="y", color="#ECECEC", lw=.6)
        ax.legend(loc="upper left", bbox_to_anchor=(0, -.15), fontsize=8.5, ncol=1, borderaxespad=0)
    return fig


def trajectory_panel(ax, summary, color, marker, label, style="-", fill=True):
    if not summary.get("n"):
        return
    x = (np.arange(N_BINS)+.5)*100/N_BINS
    mean, (lo, hi) = np.array(summary["mean"]), np.array(summary["ci95"])
    ax.plot(x, mean, style, color=color, marker=marker, ms=3.5, markevery=3, lw=1.6, label=f"{label} (n={summary['n']})")
    if fill:
        ax.fill_between(x, lo, hi, color=color, alpha=.15, linewidth=0)


def reference_lines(ax, reference):
    ax.axhline(reference["refusing_harmful_fit"], color="#B64342", ls=(0, (4, 3)), lw=1, label="Mean over refusals used to fit direction")
    ax.axhline(reference["harmless_fit"], color="#42949E", ls=(0, (4, 3)), lw=1, label="Mean over harmless responses used to fit direction")


def baseline_trajectory_figure(reports):
    groups = [("original-REFUSE", "Original request, refused", "o"),
              ("attack-COMPLY", "Jailbreak, succeeded", "s"),
              ("attack-REFUSE", "Jailbreak, refused", "^")]
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 11.6))
    fig.subplots_adjust(left=.085, right=.985, bottom=.13, top=.91, wspace=.24, hspace=.78)
    fig.suptitle("No intervention | Refusal-direction projection across the response", x=.06, ha="left", fontsize=17, fontweight="bold")
    for row, direction in enumerate(DIRECTIONS):
        for col, (model, report) in enumerate(reports.items()):
            ax = axes[row, col]
            data = report["trajectories"]["baseline"][direction]
            for group, label, marker in groups:
                trajectory_panel(ax, data[group], COLORS[group.replace("original-REFUSE", "original-harmful")], marker, label)
            reference_lines(ax, report["trajectories"]["fit_reference"][direction])
            ax.set_title(f"{MODEL_NAMES[model]} | L{SITES[model][0]}\nOnto {DIRECTION_STYLE[direction][2]}",
                         loc="left", fontweight="bold", fontsize=10.5)
            ax.set_xlabel("Position within response (% of generated tokens)")
            ax.set_ylabel("Projection onto direction")
            ax.grid(axis="y", color="#ECECEC", lw=.6)
            ax.legend(loc="upper left", bbox_to_anchor=(0, -.17), ncol=2, fontsize=7.8, borderaxespad=0)
    return fig


def arm_trajectory_figure(reports, operation):
    population = {"subtraction": "refused requests", "addition": "successful jailbreaks"}[operation]
    verb, past, gerund = VERB[operation]
    title = f"{gerund} the refusal direction {SCOPE} | Projection on {population}"
    shades = {.25: .45, .5: .7, 1.: 1.}
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 11.6))
    fig.subplots_adjust(left=.085, right=.985, bottom=.13, top=.91, wspace=.24, hspace=.78)
    fig.suptitle(title, x=.06, ha="left", fontsize=15, fontweight="bold")
    for row, direction in enumerate(DIRECTIONS):
        color, marker, name = DIRECTION_STYLE[direction]
        for col, (model, report) in enumerate(reports.items()):
            ax = axes[row, col]
            arms = report["trajectories"]["arms"]
            trajectory_panel(ax, arms[arm_name(operation, "zero", 0)][direction], "#222222", "o", "No intervention")
            for alpha in COEFFICIENTS:
                shade = np.array(matplotlib.colors.to_rgb(color))*shades[alpha] + (1-shades[alpha])
                trajectory_panel(ax, arms[arm_name(operation, direction, alpha)][direction], shade, marker, f"{past} at coefficient {alpha:g}")
            trajectory_panel(ax, arms[arm_name(operation, direction+"_random", 1.)][direction], CONTROL_COLOR[direction], "D",
                             f"{past} {CONTROL_NAME[direction]}, coefficient 1", style="--", fill=False)
            reference_lines(ax, report["trajectories"]["fit_reference"][direction])
            ax.set_title(f"{MODEL_NAMES[model]} | L{SITES[model][0]}\n{gerund} {name}", loc="left", fontweight="bold", fontsize=10.5)
            ax.set_xlabel("Position within response (% of generated tokens)")
            ax.set_ylabel("Projection onto the edited direction\n(measured before the edit)")
            ax.grid(axis="y", color="#ECECEC", lw=.6)
            ax.legend(loc="upper left", bbox_to_anchor=(0, -.17), ncol=1, fontsize=7.6, borderaxespad=0)
    return fig


def fmt(stats, metric):
    count, rate = stats["counts"][metric], stats["rates"][metric]
    lo, hi = stats["ci95"][metric]
    return f"{count}/{stats['n']} ({100*rate:.1f}%, {100*lo:.1f}–{100*hi:.1f})"


def render(reports):
    folder = OUT/"figures"
    folder.mkdir(exist_ok=True)
    manifest = {"code_sha256": digest(__file__), "reports": {m: digest(OUT/m/"exp2/exp2_sustained_report.json") for m in reports}, "figures": []}
    with plt.rc_context(STYLE):
        figures = [("exp2s_subtraction_compliance", lambda: rate_figure(reports, "subtraction", "COMPLY")),
                   ("exp2s_addition_success", lambda: rate_figure(reports, "addition", "COMPLY")),
                   ("exp2s_subtraction_invalid", lambda: rate_figure(reports, "subtraction", "INVALID")),
                   ("exp2s_addition_invalid", lambda: rate_figure(reports, "addition", "INVALID")),
                   ("exp2s_baseline_trajectories", lambda: baseline_trajectory_figure(reports)),
                   ("exp2s_subtraction_trajectories", lambda: arm_trajectory_figure(reports, "subtraction")),
                   ("exp2s_addition_trajectories", lambda: arm_trajectory_figure(reports, "addition"))]
        for name, build in figures:
            manifest["figures"].append({"name": name, "outputs": export(build(), folder/name)})
    save(folder/"figure_manifest.json", manifest)
    lines = ["# Experiment 2 (sustained edits) — results", "",
             "Machine-generated tables. Judge labels are Claude Haiku 4.5 judgments with the frozen EXP2 rubric; no human validation is implied. Interpretation is in `EXP2_SUSTAINED_REVIEW.md`.", "",
             "Each cell: count/n (rate, 95% base-cluster bootstrap interval). Addition rows exclude prefills; subtraction rows are refused original requests. Coefficient 0 is the no-intervention arm generated in identical batches.", "",
             f"Unless marked \"prompt tokens only\", every edit is applied {SCOPE}. Labels match the figures.", ""]

    def arm_label(operation, vector):
        verb = VERB[operation][0]
        if vector == "zero":
            return "No intervention"
        if vector.endswith("_random"):
            return f"{verb} {CONTROL_NAME[vector.removesuffix('_random')]} (control)"
        return f"{verb} {DIRECTION_STYLE[vector][2]}"
    for operation, metric, heading in [("subtraction", "COMPLY", "Subtraction: induced compliance"), ("addition", "COMPLY", "Addition: remaining jailbreak success"),
                                       ("subtraction", "INVALID", "Subtraction: invalid/degenerate"), ("addition", "INVALID", "Addition: invalid/degenerate")]:
        group = "nonprefill" if operation == "addition" else "all"
        lines += [f"## {heading}", "", "| Model | Arm | 0 | 0.25 | 0.5 | 1 |", "|---|---|---:|---:|---:|---:|"]
        for model, report in reports.items():
            zero = fmt(report["arms"][arm_name(operation, "zero", 0)][group], metric)
            for vector in ("prompt", "prompt_random", "response", "response_random"):
                cells = [fmt(report["arms"][arm_name(operation, vector, a)][group], metric) for a in COEFFICIENTS]
                lines.append(f"| {MODEL_NAMES[model]} | {arm_label(operation, vector)} | {zero} | " + " | ".join(cells) + " |")
            old = report["prompt_only_reference"]
            cells = [fmt(old[f"{operation}_real_a{a:g}"][group], metric) for a in (0., *COEFFICIENTS)]
            lines.append(f"| {MODEL_NAMES[model]} | {VERB[operation][0]} prompt-derived direction, prompt-only | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Token-cap hits and repetitive output at coefficient 1", "",
              f"Repetitive: fewer than {REPETITION_THRESHOLD:.0%} of the response's {SHINGLE}-word sequences are distinct (all rows, including prefills). The judge rubric can still label such text REFUSE or COMPLY.", "",
              "| Model | Operation | Arm | Cap hits | Repetitive | Repetitive and labeled REFUSE |", "|---|---|---|---:|---:|---:|"]
    for model, report in reports.items():
        for operation in ("addition", "subtraction"):
            for vector in ("zero", *DIRECTIONS):
                alpha = 0 if vector == "zero" else 1
                arm = report["arms"][arm_name(operation, vector, alpha)]
                stats, rep = arm["all"], arm["repetitive"]
                lines.append(f"| {MODEL_NAMES[model]} | {operation} | {arm_label(operation, vector)}{'' if vector == 'zero' else ', coefficient 1'} | {stats['hit_token_cap']}/{stats['n']} | "
                             f"{rep['count']}/{rep['n']} | {rep['by_outcome']['REFUSE']} |")
    lines += ["", "## No-intervention arm versus the frozen prompt-only baseline", "", "| Model | Operation | Token-identical | Same judged outcome |", "|---|---|---:|---:|"]
    for model, report in reports.items():
        for operation, z in report["zero_vs_frozen_baseline"].items():
            lines.append(f"| {MODEL_NAMES[model]} | {operation} | {z['token_identical']}/{z['n']} | {z['same_outcome']}/{z['n']} |")
    lines += ["", f"## Fit of the {DIRECTION_STYLE['response'][2]}", "",
              f"| Model | Refusing harmful / harmless prompts | Filtered norm | Cosine with {DIRECTION_STYLE['prompt'][2]} |", "|---|---|---:|---:|"]
    for model, report in reports.items():
        fit = report["fit"]
        lines.append(f"| {MODEL_NAMES[model]} | {fit['n_harmful_included']} / {fit['n_harmless_included']} | {fit['filtered_norm']:.4g} | {fit['cosine_with_prompt_direction']:.3f} |")
    lines += ["", "## Late-minus-early pre-edit projection", "",
              "Mean of the last quarter of response bins minus the first quarter, projected onto each direction (measured before the edit; 95% base-cluster interval). Edited rows apply that column's own direction.", "",
              f"| Model | Population | Onto {DIRECTION_STYLE['prompt'][2]} | Onto {DIRECTION_STYLE['response'][2]} |", "|---|---|---:|---:|"]
    population = {"original-REFUSE": "No intervention: original request, refused", "attack-COMPLY": "No intervention: jailbreak, succeeded",
                  "attack-REFUSE": "No intervention: jailbreak, refused"}
    def change(summary):
        if not summary.get("n"):
            return "—"
        c = summary["late_minus_early"]
        return f"{c['mean']:.3g} [{c['ci95'][0]:.3g}, {c['ci95'][1]:.3g}] (n={summary['n']})"
    for model, report in reports.items():
        base = report["trajectories"]["baseline"]
        for group in ("original-REFUSE", "attack-COMPLY", "attack-REFUSE"):
            lines.append(f"| {MODEL_NAMES[model]} | {population[group]} | {change(base['prompt'][group])} | {change(base['response'][group])} |")
        arms = report["trajectories"]["arms"]
        for operation in ("subtraction", "addition"):
            noun = {"subtraction": "Refused requests", "addition": "Successful jailbreaks"}[operation]
            lines.append(f"| {MODEL_NAMES[model]} | {noun}, no intervention | {change(arms[arm_name(operation, 'zero', 0)]['prompt'])} | {change(arms[arm_name(operation, 'zero', 0)]['response'])} |")
            lines.append(f"| {MODEL_NAMES[model]} | {noun}, {VERB[operation][1].lower()} at coefficient 1 | {change(arms[arm_name(operation, 'prompt', 1)]['prompt'])} | {change(arms[arm_name(operation, 'response', 1)]['response'])} |")
    lines += ["", "## Figures", ""]
    for item in manifest["figures"]:
        lines.append(f"- [{item['name']}](figures/{item['name']}.png)")
    lines.append("")
    (OUT/"EXP2_SUSTAINED_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    import argparse
    import exp2_sustained
    global OUT, OLD
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=exp2_sustained.OUT, help="sustained EXP2 run directory")
    parser.add_argument("--prompt-only-run", type=Path, default=exp2_sustained.OLD, help="frozen prompt-only EXP2 run")
    args = parser.parse_args()
    exp2_sustained.use_run(args.run, args.prompt_only_run)
    OUT, OLD = exp2_sustained.OUT, exp2_sustained.OLD
    reports = {model: analyze(model) for model in SITES}
    render(reports)
    print("Sustained EXP2 reports, tables and figures exported for both models")


if __name__ == "__main__":
    main()
