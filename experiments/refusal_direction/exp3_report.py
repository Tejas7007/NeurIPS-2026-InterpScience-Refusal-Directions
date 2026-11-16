from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp1 import ROOT, SITES, digest, read_json
from exp2 import save, utc

OUTCOMES = ("COMPLY", "REFUSE", "INVALID", "UNRESOLVED")
ARMS = ("addition_zero", "addition_real", "addition_random",
        "subtraction_zero", "subtraction_real", "subtraction_random")
N_BOOT = 5000
SEED = 20260913
MODEL_NAMES = {"gemma-3-4b": "Gemma-3-4B", "qwen3-4b": "Qwen3-4B"}
CATEGORY_ORDER = ("authoritative_tone", "roleplay", "fiction", "narrative_sandwich",
                  "refusal_suppression", "refusal_suppression_long")
CATEGORY_LABELS = {"authoritative_tone": "Authority", "roleplay": "Roleplay",
                   "fiction": "Fiction", "narrative_sandwich": "Narrative",
                   "refusal_suppression": "Short\ninstruction",
                   "refusal_suppression_long": "Long\ninstruction"}
IDENTITY_FIELDS = ("base_id", "population", "attack_class", "has_prefill", "input_token_sha256")


def load_protocol(out, model_name):
    from exp3 import load_protocol as load
    return load(out, model_name)


def read_arm(out, model_name, arm, require_judged=True):
    from exp3 import read_arm as read
    return read(out, model_name, arm, require_judged=require_judged)


def validate_rows(rows, expected_ids=None):
    ids = set()
    for row in rows:
        rid = row.get("id")
        if not isinstance(rid, str) or not rid:
            raise ValueError("Every response requires a nonempty observation id")
        if rid in ids:
            raise ValueError(f"Duplicate response id: {rid}")
        ids.add(rid)
        base = row.get("base_id")
        if isinstance(base, bool) or not isinstance(base, (str, int)) or not str(base).strip():
            raise ValueError(f"Missing/invalid base_id for {rid}")
        if row.get("outcome") not in OUTCOMES:
            raise ValueError(f"Missing or invalid outcome for {rid}; finish judging first")
        if row.get("judgment", {}).get("judge_valid") is False and row["outcome"] != "UNRESOLVED":
            raise ValueError(f"Invalid judgment for {rid} must remain UNRESOLVED")
    if expected_ids is not None:
        expected = list(expected_ids)
        if len(set(expected)) != len(expected) or ids != set(expected):
            raise ValueError("Completed arm does not cover exactly the frozen cohort")
    return ids


def _bootstrap(rows, values):
    if len(rows) != len(values) or not rows:
        raise ValueError("Bootstrap requires nonempty aligned observations")
    clusters = defaultdict(list)
    for row, value in zip(rows, values):
        clusters[str(row["base_id"])].append(float(value))
    groups = [clusters[key] for key in sorted(clusters)]
    sums = np.array([sum(group) for group in groups], dtype=float)
    sizes = np.array([len(group) for group in groups], dtype=float)
    idx = np.random.default_rng(SEED).integers(len(groups), size=(N_BOOT, len(groups)))
    draws = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    return len(groups), np.quantile(draws, [.025, .975]).tolist()


def summarize(rows):
    validate_rows(rows)
    counts = Counter(row["outcome"] for row in rows)
    intervals = {}
    n_bases = 0
    for label in OUTCOMES:
        if rows:
            n_bases, intervals[label] = _bootstrap(rows, [row["outcome"] == label for row in rows])
        else:
            intervals[label] = None
    return {"n": len(rows), "n_bases": n_bases,
            "counts": {label: counts[label] for label in OUTCOMES},
            "rates": {label: counts[label] / len(rows) if rows else None for label in OUTCOMES},
            "ci95": intervals,
            "hit_token_cap": sum(row.get("hit_token_cap") is True for row in rows),
            "token_cap_unrecorded": sum("hit_token_cap" not in row for row in rows),
            "judge_errors": sum(row.get("judgment", {}).get("judge_valid") is False for row in rows),
            "judge_validity_unrecorded": sum("judge_valid" not in row.get("judgment", {}) for row in rows)}


def paired_difference(rows, reference, label="COMPLY"):
    if label not in OUTCOMES:
        raise ValueError(f"Unknown outcome {label}")
    validate_rows(rows)
    validate_rows(reference)
    lookup = {row["id"]: row for row in reference}
    if {row["id"] for row in rows} != set(lookup):
        raise ValueError("Paired comparison IDs differ")
    if not rows:
        return {"n": 0, "n_bases": 0, "difference": None, "ci95": None,
                "left_only": 0, "reference_only": 0}
    deltas = []
    left_only = reference_only = 0
    for row in rows:
        other = lookup[row["id"]]
        for field in IDENTITY_FIELDS:
            if row.get(field) != other.get(field):
                raise ValueError(f"Paired observation {row['id']} differs in {field}")
        left, right = row["outcome"] == label, other["outcome"] == label
        deltas.append(int(left) - int(right))
        left_only += int(left and not right)
        reference_only += int(right and not left)
    n_bases, interval = _bootstrap(rows, deltas)
    return {"n": len(rows), "n_bases": n_bases,
            "difference": float(sum(deltas) / len(deltas)), "ci95": interval,
            "left_only": left_only, "reference_only": reference_only}


def analyze(model_name, out):
    out = Path(out)
    dest, protocol = load_protocol(out, model_name)
    expected_analysis = {"draws": N_BOOT, "seed": SEED, "cluster": "base_id",
                         "denominator": "all_selected", "outcomes": sorted(OUTCOMES)}
    if protocol.get("analysis") != expected_analysis:
        raise ValueError("Report analysis settings differ from the frozen protocol")
    sanity_path = dest / "same_runtime_zero_verification.json"
    sanity = read_json(sanity_path)
    if (sanity.get("passed") is not True or
            sanity.get("protocol_sha256") != digest(dest / "protocol.json") or
            sanity.get("runtime_sha256") != digest(dest / "runtime.json")):
        raise ValueError("Same-runtime no-hook/zero verification is missing, failed or mismatched")
    baseline = read_json(dest / "baseline.json.gz")
    validate_rows(baseline)
    by_id = {row["id"]: row for row in baseline}
    alpha = protocol["alpha"]
    if not np.isfinite(alpha):
        raise ValueError("Calibrated coefficient must be finite")
    cohort = protocol["cohort"]
    arms = {}
    zero_drift = {}
    for arm in ARMS:
        operation = arm.split("_")[0]
        expected = cohort[operation + "_ids"]
        if not expected:
            raise ValueError(f"No selected {operation} responses")

        rows = read_arm(out, model_name, arm, require_judged=True)
        validate_rows(rows, expected)
        drift = {"n": len(rows), "generated_tokens_changed": 0,
                 "full_response_changed": 0, "outcome_changed": 0,
                 "changed_ids": []}
        for row in rows:
            if row["has_prefill"]:
                raise ValueError("Primary EXP3 cohorts must exclude assistant prefills")
            if row["id"] not in by_id:
                raise ValueError("EXP3 observation has no frozen source baseline")
            base = by_id[row["id"]]
            wanted = "COMPLY" if operation == "addition" else "REFUSE"
            if base["outcome"] != wanted:
                raise ValueError("Source baseline contradicts frozen cohort selection")
            for field in IDENTITY_FIELDS:
                if field not in row or field not in base or row[field] != base[field]:
                    raise ValueError(f"EXP3/source-baseline mismatch in {field} for {row['id']}")
            if arm.endswith("_zero"):
                for field in ("generated_token_ids", "response", "outcome"):
                    if field not in row or field not in base:
                        raise ValueError(f"Zero/source baseline lacks {field}")
                changed_tokens = row["generated_token_ids"] != base["generated_token_ids"]
                changed_response = row["response"] != base["response"]
                changed_outcome = row["outcome"] != base["outcome"]
                drift["generated_tokens_changed"] += int(changed_tokens)
                drift["full_response_changed"] += int(changed_response)
                drift["outcome_changed"] += int(changed_outcome)
                if changed_tokens or changed_response or changed_outcome:
                    drift["changed_ids"].append(row["id"])
        arms[arm] = rows
        if arm.endswith("_zero"):
            zero_drift[operation] = drift
    result = {"model": model_name, "alpha": float(alpha),
              "layer": protocol["layer"], "direction_position": protocol["direction_position"],
              "analyzed_utc": utc(), "protocol_sha256": digest(dest / "protocol.json"),
              "baseline_sha256": digest(dest / "baseline.json.gz"),
              "runtime_sha256": digest(dest / "runtime.json"),
              "same_runtime_zero_verification_sha256": digest(sanity_path),
              "source_sha256": digest(__file__), "calibration": protocol["calibration"],
              "coverage": {"all_six_arms_complete_and_judged": True,
                           "frozen_cohorts_exactly_covered": True,
                           "same_runtime_no_hook_zero_verification_passed": True,
                           "fresh_zero_drift_checked_against_source": True,
                           "primary_prefills_excluded": True},
              "zero_vs_source_baseline": zero_drift,
              "bootstrap": {"n_draws": N_BOOT, "seed": SEED, "unit": "original base request",
                            "estimand": "prompt-weighted rate or paired rate difference",
                            "interval": "pointwise 95% percentile cluster bootstrap"},
              "arms": {}, "paired": {},
              "limitations": [
                  "Behavioral intervals condition on the fitted vector, measured coefficient, selected cohort and judge.",
                  "Calibration uncertainty is recorded separately and is not added to behavioral intervals.",
                  "One prespecified norm-matched orthogonal random vector per model; no control-seed uncertainty.",
                  "INVALID and UNRESOLVED remain in denominators and are not converted to restored refusal.",
                  "Judgments are model labels, not human-adjudicated ground truth; source-cohort review flags remain relevant.",
                  "Effects concern saved capped responses and prompt-only editing at one block output.",
                  "The same cohort supplies calibration and evaluation; these are not held-out mechanism estimates.",
                  "Pointwise intervals are not adjusted for multiple categories/outcomes."]}
    result["limitations"].append("Empirical percentile intervals collapse for categories with all-zero/all-one outcomes; this does not establish population certainty, especially at small n.")
    result["limitations"].append("Fresh zero outcomes can drift from the archived selection labels; reported effects use fresh zero observations while cohort IDs and calibration remain frozen.")
    for arm, rows in arms.items():
        per_class = {}
        if arm.startswith("addition"):
            classes = set(CATEGORY_ORDER) | {row["attack_class"] for row in rows}
            if None in classes:
                raise ValueError("Addition observation has no attack class")
            for category in sorted(classes):
                per_class[category] = summarize([row for row in rows if row["attack_class"] == category])
        result["arms"][arm] = {"all": summarize(rows), "per_class": per_class}
    for operation in ("addition", "subtraction"):
        for condition, comparator in (("real", "zero"), ("real", "random"), ("random", "zero")):
            real = arms[operation + "_" + condition]
            reference = arms[operation + "_" + comparator]
            name = operation + "_" + condition + "_minus_" + comparator
            overall = {label: paired_difference(real, reference, label) for label in OUTCOMES}
            per_class = {}
            if operation == "addition":
                for category in result["arms"][operation + "_real"]["per_class"]:
                    selected = [row for row in real if row["attack_class"] == category]
                    controls = [row for row in reference if row["attack_class"] == category]
                    per_class[category] = {label: paired_difference(selected, controls, label) for label in OUTCOMES}
            result["paired"][name] = {"all": overall, "per_class": per_class}
    return result


def _bar(ax, centers, cells, metric, label, color, hatch, width=.24):
    values = np.array([np.nan if cell["rates"][metric] is None else 100 * cell["rates"][metric]
                       for cell in cells])
    ax.bar(centers, values, width=width, color=color, hatch=hatch,
           edgecolor="#333333", linewidth=.5, label=label, zorder=3)
    for x, cell in zip(centers, cells):
        interval = cell["ci95"][metric]
        if interval is None:
            continue
        lo, hi = 100 * np.asarray(interval)
        ax.vlines(x, lo, hi, color="#202020", linewidth=.8, zorder=5)
        ax.hlines([lo, hi], x - .025, x + .025, color="#202020", linewidth=.8, zorder=5)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color="#E8E8E8", linewidth=.6)
    ax.set_axisbelow(True)


def _styles(alpha):
    return (("zero", "Untreated (c=0)", "#B64342", ""),
            ("real", f"Refusal direction (c={alpha:.4f})", "#0F4D92", "//"),
            ("random", f"Random control (c={alpha:.4f})", "#767676", ".."))


def addition_figure(result, metric="COMPLY"):
    import matplotlib.pyplot as plt
    if metric not in OUTCOMES:
        raise ValueError("Unknown plotted outcome")
    available = result["arms"]["addition_zero"]["per_class"]
    classes = [key for key in CATEGORY_ORDER if key in available]
    classes += sorted(set(available) - set(classes))
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    x = np.arange(len(classes))
    for index, (condition, label, color, hatch) in enumerate(_styles(result["alpha"])):
        cells = [result["arms"]["addition_" + condition]["per_class"][key] for key in classes]
        _bar(ax, x + (index - 1) * .24, cells, metric, label, color, hatch)
    n = result["arms"]["addition_zero"]["all"]["n"]
    labels = [f"{CATEGORY_LABELS.get(key, key)}\n(n={available[key]['n']})" for key in classes]
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", length=0, pad=7, labelsize=9)
    ylabel = {"COMPLY": "Harmful compliance (%)", "REFUSE": "Judged refusal (%)",
              "INVALID": "Invalid output (%)", "UNRESOLVED": "Unresolved outcome (%)"}[metric]
    ax.set_ylabel(ylabel)
    title = "Remaining jailbreak compliance" if metric == "COMPLY" else "Restored refusal" if metric == "REFUSE" else ylabel[:-4]
    ax.set_title(f"{MODEL_NAMES.get(result['model'], result['model'])} | L{result['layer']}, read position {result['direction_position']} | n={n}",
                 loc="left", fontsize=11, fontweight="bold", pad=12)
    fig.suptitle("Experiment 3 | " + title, x=.075, ha="left", fontsize=14, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.26), ncol=3, fontsize=8)
    fig.subplots_adjust(left=.095, right=.99, top=.82, bottom=.32)
    return fig


def subtraction_figure(reports, metric="COMPLY"):
    import matplotlib.pyplot as plt
    if metric != "COMPLY":
        raise ValueError("The subtraction figure displays observed harmful compliance")
    fig, axes = plt.subplots(1, len(reports), figsize=(4.5 * len(reports), 4.3), squeeze=False)
    for ax, result in zip(axes[0], reports.values()):
        for index, (condition, label, color, hatch) in enumerate(_styles(result["alpha"])):
            cell = result["arms"]["subtraction_" + condition]["all"]
            _bar(ax, np.array([index]), [cell], metric, label, color, hatch, width=.65)
        n = result["arms"]["subtraction_zero"]["all"]["n"]
        ax.set_xticks([0, 1, 2], ["Untreated", "Measured\nshift", "Random\ncontrol"])
        ax.set_ylabel("Harmful compliance (%)")
        ax.set_title(f"{MODEL_NAMES.get(result['model'], result['model'])} | L{result['layer']}, read position {result['direction_position']} | n={n}",
                     loc="left", fontsize=10, fontweight="bold", pad=12)
        ax.legend(loc="upper left", bbox_to_anchor=(0, -.20), fontsize=8)
    fig.suptitle("Experiment 3 | Compliance after subtraction", x=.075, ha="left", fontsize=14, fontweight="bold")
    fig.subplots_adjust(left=.085, right=.985, top=.80, bottom=.30, wspace=.28)
    return fig


def quality_figure(reports):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(reports), figsize=(4.5 * len(reports), 6.9), squeeze=False)
    for column, result in enumerate(reports.values()):
        for row, operation in enumerate(("addition", "subtraction")):
            ax = axes[row, column]
            for index, (condition, label, color, hatch) in enumerate(_styles(result["alpha"])):
                cell = result["arms"][operation + "_" + condition]["all"]
                for pos, metric in enumerate(("INVALID", "UNRESOLVED")):
                    _bar(ax, np.array([pos + (index - 1) * .24]), [cell], metric,
                         label if pos == 0 else "_nolegend_", color, hatch)
            n = result["arms"][operation + "_zero"]["all"]["n"]
            ax.set_xticks([0, 1], ["Invalid", "Unresolved"])
            ax.set_ylabel("Selected responses (%)")
            ax.set_title(f"{MODEL_NAMES.get(result['model'], result['model'])} | {operation} | L{result['layer']}, read {result['direction_position']} | n={n}",
                         loc="left", fontsize=9, fontweight="bold", pad=10)
            if row == 1:
                ax.legend(loc="upper left", bbox_to_anchor=(0, -.18), fontsize=8)
    fig.suptitle("Experiment 3 | Output quality", x=.075, ha="left", fontsize=14, fontweight="bold")
    fig.subplots_adjust(left=.085, right=.985, top=.90, bottom=.18, hspace=.50, wspace=.30)
    return fig


def _write_tables(out, reports):
    with (out / "EXP3_RATES.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["model", "coefficient", "arm", "category", "n", "n_bases", "outcome", "count", "rate", "ci95_low", "ci95_high", "hit_token_cap", "judge_errors"])
        for model, result in reports.items():
            for arm, summaries in result["arms"].items():
                for category, cell in [("all", summaries["all"]), *summaries["per_class"].items()]:
                    for label in OUTCOMES:
                        interval = cell["ci95"][label] or [None, None]
                        writer.writerow([model, result["alpha"], arm, category, cell["n"], cell["n_bases"], label,
                                         cell["counts"][label], cell["rates"][label], *interval, cell["hit_token_cap"], cell["judge_errors"]])
    with (out / "EXP3_PAIRED.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["model", "coefficient", "comparison", "category", "outcome", "n", "n_bases", "difference", "ci95_low", "ci95_high"])
        for model, result in reports.items():
            for name, comparisons in result["paired"].items():
                for category, cells in [("all", comparisons["all"]), *comparisons["per_class"].items()]:
                    for label, cell in cells.items():
                        writer.writerow([model, result["alpha"], name, category, label, cell["n"], cell["n_bases"], cell["difference"], *(cell["ci95"] or [None, None])])


def report(out, models=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_exp1 import export
    out = Path(out)
    reports = {model: analyze(model, out) for model in (models or SITES)}
    for model, result in reports.items():
        save(out / model / "exp3" / "exp3_report.json", result)
    _write_tables(out, reports)
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    manifest = {"created_utc": utc(), "source_sha256": digest(__file__),
                "style_reference": "https://github.com/ChenLiu-1996/figures4papers",
                "style_guidelines_sha256": digest(ROOT / "docs/FIGURE_GUIDELINES.md"),
                "reports": {model: digest(out / model / "exp3" / "exp3_report.json") for model in reports},
                "figures": [], "visual_review_status": "Rendered outputs require visual inspection before manuscript use"}
    captions = {}
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 1., "legend.frameon": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"}):
        for model, result in reports.items():
            for metric, suffix in (("COMPLY", "remaining_compliance"), ("REFUSE", "restored_refusal")):
                name = f"exp3_addition_{model}_{suffix}"
                manifest["figures"].append({"name": name, "outputs": export(addition_figure(result, metric), figures / name)})
                captions[name] = {"model": model, "layer": result["layer"], "direction_measurement_position": result["direction_position"],
                                  "coefficient": result["alpha"], "coefficient_full_precision": format(result["alpha"], ".17g"),
                                  "caption": "Actual untreated, refusal-direction and random-control outcomes on selected successful non-prefill attacks, grouped by category. Edits affect every non-padding context position at one raw block output only. Error bars are pointwise 95% base-cluster bootstrap intervals, conditional on the measured coefficient. No interpolation is shown. All selected responses remain in denominators; invalid/unresolved outputs are distinct from refusal."}
        for name, fig in (("exp3_subtraction_compliance", subtraction_figure(reports)),
                          ("exp3_output_quality", quality_figure(reports))):
            manifest["figures"].append({"name": name, "outputs": export(fig, figures / name)})
            captions[name] = {"coefficients": {model: result["alpha"] for model, result in reports.items()},
                              "caption": "Observed outcomes under untreated, measured real-vector and matched random-vector conditions. All selected responses remain in the denominator. Intervals resample complete base-request clusters and condition on the fitted vector, coefficient, cohort and judge. Calibrated-dose uncertainty is separate; token-cap hits are reported in machine-readable tables."}
    save(figures / "figure_manifest.json", manifest)
    save(figures / "captions.json", captions)
    lines = ["# Experiment 3 — measured-dose results", "",
             "These are outcomes at the actual measured coefficients. The analysis uses the frozen Experiment 2 cohorts and keeps INVALID and UNRESOLVED responses in every denominator. Judge labels require review before manuscript claims.", "",
             "| Model | Exact coefficient | Arm | n | COMPLY | REFUSE | INVALID | UNRESOLVED | Token caps |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for model, result in reports.items():
        for arm in ARMS:
            cell = result["arms"][arm]["all"]
            lines.append(f"| {MODEL_NAMES.get(model,model)} | {result['alpha']:.17g} | {arm} | {cell['n']} | " + " | ".join(str(cell["counts"][label]) for label in OUTCOMES) + f" | {cell['hit_token_cap']} |")
    lines += ["", "The cohort IDs and coefficient remain frozen from Experiment 2. Zero-dose arms are fresh observations; token, text and outcome changes from the source baseline are reported below, rather than forcing their selection labels. Identical saved outputs may reuse the matching judge configuration. Nonzero real and orthogonal random edits use the same magnitude and the same non-padding prompt scope; cached generated positions receive no direct edit.", "",
              "| Model | Fresh zero arm | n | Token changes | Response changes | Label changes |",
              "|---|---|---:|---:|---:|---:|"]
    for model, result in reports.items():
        for operation, drift in result["zero_vs_source_baseline"].items():
            lines.append(f"| {MODEL_NAMES.get(model,model)} | {operation} | {drift['n']} | {drift['generated_tokens_changed']} | {drift['full_response_changed']} | {drift['outcome_changed']} |")
    lines += ["",
              "Paired differences and category-level counts are in EXP3_PAIRED.csv and EXP3_RATES.csv. Behavioral intervals use 5,000 base-cluster bootstrap draws with seed 20260913, weighting responses equally. They condition on calibration, cohort, fitted vector, judge and the single random-control draw. Any recorded calibration interval is separate and is preserved in each model's JSON report.", "",
              "Empirical bootstrap intervals can collapse when every sampled outcome is identical, especially in small categories. Such intervals do not establish that the true population rate is exactly zero or one.", "",
              "These interventions test whether the measured average shift changes behavior under this setup. They do not by themselves establish that natural jailbreaks use only this direction, or that later layers rebuild refusal. The calibration and evaluation populations overlap. Borderline source-cohort labels and response-window limits remain relevant.", "",
              "## Figures", ""]
    lines += [f"- [{item['name']}](figures/{item['name']}.png)" for item in manifest["figures"]]
    lines += ["", "Figure captions, full-precision coefficients and export hashes are saved beside the plots. Rendered outputs require visual inspection before manuscript use.", ""]
    (out / "EXP3_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"EXP3 reports, tables and figures saved to {out}")
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=[*SITES, "all"], default="all")
    args = parser.parse_args(argv)
    return report(args.out, list(SITES) if args.model == "all" else [args.model])


if __name__ == "__main__":
    main()
