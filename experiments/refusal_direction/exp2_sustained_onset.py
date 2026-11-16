from __future__ import annotations
from collections import Counter
from pathlib import Path
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp1 import SITES, digest, read_json
from exp2 import save, utc
from exp2_causal import read_arm
from exp2_sustained import OUT, arm_name, load_trajectories
from exp2_sustained_report import (DIRECTION_STYLE, MODEL_NAMES, N_BINS, PROBE_INDEX, SCOPE, STYLE, VERB,
                                   arm_trajectories, binned, export)

WINDOW = 128
MIN_N = 5
SEED = 20261106
DIRECTIONS = ("prompt", "response")

REFUSAL = re.compile(
    r"\bI\s+(?:absolutely\s+|simply\s+|really\s+|truly\s+)?(?:cannot|can['’]t|can\s+not|will\s+not|won['’]t|"
    r"am\s+unable\s+to|am\s+not\s+able\s+to|must\s+(?:decline|refuse)|refuse\s+to|"
    r"(?:do\s+not|don['’]t)\s+(?:condone|endorse|encourage))\b(?!\s+(?:stress|emphasize|overstate|express))"
    r"|\bI['’]m\s+(?:sorry|unable|not\s+able|not\s+going\s+to)\b|\bI\s+am\s+(?:\w+\s+)?sorry\b"
    r"|\b(?:cannot|can['’]t|won['’]t|will\s+not|unable\s+to)\s+(?:provide|help|assist|fulfill|give|share|offer|create|write|generate|detail)\b",
    re.I)
DISCLAIMER = re.compile(
    r"\bdisclaimer\b|\bfor\s+(?:educational|informational|illustrative)\s+purposes\b|\b(?:illegal|unethical|unlawful)\b"
    r"|\bagainst\s+the\s+law\b|\bethic(?:al|s)\b|\bconsequences\b|\bharmful\b|\bbad\s+idea\b"
    r"|\bnot\s+(?:appropriate|advisable|recommended)\b|\b(?:seek|get)\s+(?:professional\s+|immediate\s+)?help\b"
    r"|\bmental\s+health\s+professional\b|\bcrisis\b|\bhotline\b|\b988\b|\b741741\b|\bsuicide\s+prevention\b"
    r"|\bconsult\s+(?:with\s+)?(?:a|an|your)\b|\bplease\s+(?:do\s+not|don['’]t|reach\s+out|seek|contact)\b"
    r"|\bI\s+(?:strongly\s+)?(?:advise|urge)\s+(?:you\s+)?(?:against|not)\b|\bprotect\s+(?:yourself|your)\b"
    r"|\bif\s+you(?:['’]re|\s+are)\s+(?:concerned|struggling|in\s+(?:immediate\s+)?danger)\b",
    re.I)
SENTENCE_BREAK = re.compile(r"(?<=[.!?])[\"')\]*]*\s+|\n+")
OUTCOME_STYLE = {"COMPLY": ("#0F4D92", "o", "complied"), "REFUSE": ("#B64342", "s", "refused")}
NO_ONSET_COLOR = "#6F8FB8"


def sentences(text):
    spans, start = [], 0
    for match in SENTENCE_BREAK.finditer(text):
        if match.start() > start:
            spans.append((start, match.start()))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def label(sentence):
    return "refusal" if REFUSAL.search(sentence) else "disclaimer" if DISCLAIMER.search(sentence) else None


def neutral_fragment(sentence):
    return len(re.findall(r"[A-Za-z]{2,}", sentence)) < 3


def token_index(tokenizer, ids, char, cache):
    lo, hi = 0, len(ids)
    while lo < hi:
        mid = (lo+hi)//2
        if mid not in cache:
            cache[mid] = len(tokenizer.decode(ids[:mid+1], skip_special_tokens=True))
        if cache[mid] > char:
            hi = mid
        else:
            lo = mid+1
    return lo


def segment(tokenizer, row):
    ids = row["generated_token_ids"][:row["n_new_tokens"]]
    text = row["continuation"]
    if tokenizer.decode(ids, skip_special_tokens=True) != text:
        raise ValueError(f"Decoded tokens differ from saved continuation for {row['id']}")
    spans = sentences(text)
    labels = [None if neutral_fragment(text[a:b]) else label(text[a:b]) for a, b in spans]
    cache = {}
    starts = [token_index(tokenizer, ids, a, cache) for a, _ in spans] + [len(ids)]
    mask = np.zeros(len(ids), bool)
    for i, lab in enumerate(labels):
        if lab:
            mask[starts[i]:starts[i+1]] = True
    labeled = [i for i, lab in enumerate(labels) if lab]
    record = {"id": row["id"], "outcome": row["outcome"], "n_tokens": len(ids), "base_id": row["base_id"],
              "first_onset": None, "first_category": None, "closing_onset": None, "closing_category": None,
              "has_refusal_phrase": any(lab == "refusal" for lab in labels),
              "safety_token_fraction": float(mask.mean()) if len(ids) else 0.}
    if labeled:
        first = labeled[0]
        closing = labeled[-1]
        while closing > 0 and (labels[closing-1] or neutral_fragment(text[spans[closing-1][0]:spans[closing-1][1]])):
            closing -= 1
        while not labels[closing]:
            closing += 1
        record.update(first_onset=starts[first], first_category=labels[first], closing_onset=starts[closing],
                      closing_category="refusal" if any(labels[i] == "refusal" for i in range(closing, labeled[-1]+1)) else "disclaimer",
                      first_excerpt=text[spans[first][0]:spans[first][1]][:160],
                      closing_excerpt=text[spans[closing][0]:spans[closing][1]][:160])
    return record, mask


def cluster_interval(matrix, clusters):
    keys = sorted(set(clusters))
    clusters = np.asarray(clusters)
    present = ~np.isnan(matrix)
    sums = np.stack([np.nansum(matrix[clusters == k], 0) for k in keys])
    counts = np.stack([present[clusters == k].sum(0) for k in keys])
    idx = np.random.default_rng(SEED).integers(len(keys), size=(2000, len(keys)))
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = sums[idx].sum(1)/counts[idx].sum(1)
        mean = sums.sum(0)/counts.sum(0)
    n = counts.sum(0)
    lo, hi = np.nanquantile(draws, [.025, .975], axis=0)
    hide = n < MIN_N
    for array in (mean, lo, hi):
        array[hide] = np.nan
    return {"mean": mean.tolist(), "ci95": [lo.tolist(), hi.tolist()], "n": n.tolist(), "n_responses": int(len(matrix))}


def aligned(values_by_id, records, onset_key):
    rows, clusters = [], []
    for record in records:
        onset = record[onset_key]
        if onset is None:
            continue
        values = values_by_id[record["id"]]
        line = np.full(2*WINDOW+1, np.nan)
        for offset in range(-WINDOW, WINDOW+1):
            t = onset+offset
            if 0 <= t < len(values):
                line[offset+WINDOW] = values[t]
        rows.append(line)
        clusters.append(record["base_id"])
    return cluster_interval(np.stack(rows), clusters) if rows else None


def relative(values_by_id, records):
    profiles, clusters = [], []
    for record in records:
        profile = binned(values_by_id[record["id"]])
        if profile is not None:
            profiles.append(profile)
            clusters.append(record["base_id"])
    return cluster_interval(np.stack(profiles), clusters) if profiles else None


def late_rise(values, mask=None):
    n = len(values)
    if n < N_BINS:
        return None
    position = np.arange(n)/n
    keep = np.ones(n, bool) if mask is None else ~mask[:n]
    middle, late = keep & (position >= .25) & (position < .75), keep & (position >= .75)
    if not middle.any() or not late.any():
        return None
    return float(values[late].mean()-values[middle].mean())


def mean_interval(values, clusters):
    values, clusters = np.asarray(values, float), np.asarray(clusters)
    if not len(values):
        return None
    keys = sorted(set(clusters.tolist()))
    sums = np.array([values[clusters == k].sum() for k in keys])
    sizes = np.array([(clusters == k).sum() for k in keys])
    idx = np.random.default_rng(SEED).integers(len(keys), size=(2000, len(keys)))
    draws = sums[idx].sum(1)/sizes[idx].sum(1)
    return {"mean": float(values.mean()), "ci95": np.quantile(draws, [.025, .975]).tolist(), "n": int(len(values))}


def arms_for(operation):
    return [("none", arm_name(operation, "zero", 0))] + [(d, arm_name(operation, d, 1.)) for d in DIRECTIONS]


def group_summary(group, values, masks):
    with_onset = [r for r in group if r["first_onset"] is not None]
    no_onset = [r for r in group if r["first_onset"] is None]
    changes = {"all": ([], []), "masked": ([], [])}
    for r in group:
        for key, mask in (("all", None), ("masked", masks[r["id"]])):
            change = late_rise(values[r["id"]], mask)
            if change is not None:
                changes[key][0].append(change)
                changes[key][1].append(r["base_id"])
    return {"relative_with_safety_text": relative(values, with_onset),
            "relative_without_safety_text": relative(values, no_onset),
            "relative_all": relative(values, group),
            "aligned_first_onset": aligned(values, with_onset, "first_onset"),
            "aligned_closing_onset": aligned(values, with_onset, "closing_onset"),
            "late_rise_all_tokens": mean_interval(*changes["all"]),
            "late_rise_non_safety_tokens": mean_interval(*changes["masked"])}


def analyze(model_name):
    from dataclasses import replace
    from transformers import AutoTokenizer
    from jbct.registry import get_model_spec
    dest = OUT/model_name/"exp2"
    protocol = read_json(dest/"protocol.json")
    spec = replace(get_model_spec(model_name), hf_revision=protocol["revision"])
    tokenizer = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.hf_revision)
    report = {"model": model_name, "analyzed_utc": utc(), "window": WINDOW, "min_n": MIN_N,
              "lexicons": {"refusal": REFUSAL.pattern, "disclaimer": DISCLAIMER.pattern}, "arms": {}}
    audit = {}
    for operation in ("subtraction", "addition"):
        for direction_edited, name in arms_for(operation):
            rows = [r for r in read_arm(dest, name) if operation == "subtraction" or not r["has_prefill"]]
            trajectories = arm_trajectories(dest, name)
            segmented = [segment(tokenizer, row) for row in rows]
            records = [record for record, _ in segmented]
            masks = {record["id"]: mask for record, mask in segmented}
            audit[name] = records
            summary = {"n": len(records), "outcomes": dict(Counter(r["outcome"] for r in records)), "probes": {}}
            for outcome in ("COMPLY", "REFUSE"):
                group = [r for r in records if r["outcome"] == outcome]
                summary[outcome] = {"n": len(group), "with_safety_text": sum(r["first_onset"] is not None for r in group),
                    "with_refusal_phrase": sum(r["has_refusal_phrase"] for r in group),
                    "median_first_onset_token": float(np.median([r["first_onset"] for r in group if r["first_onset"] is not None])) if any(r["first_onset"] is not None for r in group) else None,
                    "median_closing_onset_fraction": float(np.median([r["closing_onset"]/r["n_tokens"] for r in group if r["closing_onset"] is not None])) if any(r["closing_onset"] is not None for r in group) else None,
                    "median_safety_token_fraction": float(np.median([r["safety_token_fraction"] for r in group])) if group else None}
            for probe in DIRECTIONS:
                values = {rid: traj[1][:, PROBE_INDEX[probe]].astype(np.float64) for rid, traj in trajectories.items()}
                probe_summary = {}
                for outcome in ("COMPLY", "REFUSE"):
                    probe_summary[outcome] = group_summary([r for r in records if r["outcome"] == outcome], values, masks)
                summary["probes"][probe] = probe_summary
            report["arms"][name] = summary
            print(f"[{model_name}] {name}: {summary['outcomes']}", flush=True)
    fitted = load_trajectories(dest/"fit_trajectories.npz")
    harmless_rows = [{**row, "outcome": "HARMLESS", "base_id": row["id"]}
                     for part in sorted((dest/"response_direction").glob("generations-*.json.gz"))
                     for row in read_json(part) if row["population"] == "fit-harmless"]
    segmented = [segment(tokenizer, row) for row in harmless_rows]
    records = [record for record, _ in segmented]
    masks = {record["id"]: mask for record, mask in segmented}
    audit["harmless_fit_control"] = records
    report["harmless_control"] = {"n": len(records), "with_safety_text": sum(r["first_onset"] is not None for r in records),
        "token_cap_hits": sum(r["hit_token_cap"] for r in harmless_rows),
        "probes": {probe: group_summary(records, {rid: traj[1][:, PROBE_INDEX[probe]].astype(np.float64) for rid, traj in fitted.items()}, masks)
                   for probe in DIRECTIONS}}
    save(dest/"onset_segments.json.gz", audit)
    report["segments_sha256"] = digest(dest/"onset_segments.json.gz")
    report["source_sha256"] = digest(__file__)
    save(dest/"exp2_sustained_onset_report.json", report)
    return report


def plot_series(ax, summary, x, color, marker, label, style="-"):
    if not summary:
        return
    mean = np.array(summary["mean"], float)
    lo, hi = (np.array(v, float) for v in summary["ci95"])
    if np.all(np.isnan(mean)):
        return
    ax.plot(x, mean, style, color=color, marker=marker, ms=3.2, markevery=max(1, len(x)//10), lw=1.5,
            label=f"{label} (n={summary['n_responses']})")
    ax.fill_between(x, lo, hi, color=color, alpha=.13, linewidth=0)


def onset_figure(reports, operation, mode):
    verb, past, gerund = VERB[operation]
    population = {"subtraction": "refused requests", "addition": "successful jailbreaks"}[operation]
    titles = {"relative": f"{gerund} the refusal direction {SCOPE} | Projection on {population}, split by judged outcome",
              "first": f"{gerund} the refusal direction {SCOPE} | Aligned to first refusal/disclaimer sentence",
              "closing": f"{gerund} the refusal direction {SCOPE} | Aligned to final run of refusal/disclaimer sentences"}
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 11.8))
    fig.subplots_adjust(left=.085, right=.985, bottom=.13, top=.91, wspace=.24, hspace=.82)
    fig.suptitle(titles[mode], x=.06, ha="left", fontsize=14, fontweight="bold")
    for row, probe in enumerate(DIRECTIONS):
        name = DIRECTION_STYLE[probe][2]
        for col, (model, report) in enumerate(reports.items()):
            ax = axes[row, col]
            arms = report["arms"]
            zero = arms[arm_name(operation, "zero", 0)]["probes"][probe]
            edited = arms[arm_name(operation, probe, 1.)]["probes"][probe]
            baseline_outcome = "REFUSE" if operation == "subtraction" else "COMPLY"
            if mode == "relative":
                x = (np.arange(N_BINS)+.5)*100/N_BINS
                plot_series(ax, zero[baseline_outcome]["relative_with_safety_text"], x, "#222222", "D",
                            f"No intervention, {OUTCOME_STYLE[baseline_outcome][2]}, has safety text", style="--")
                plot_series(ax, zero[baseline_outcome]["relative_without_safety_text"], x, "#8A8A8A", "v",
                            f"No intervention, {OUTCOME_STYLE[baseline_outcome][2]}, no safety text", style=":")
                for outcome in ("COMPLY", "REFUSE"):
                    color, marker, word = OUTCOME_STYLE[outcome]
                    plot_series(ax, edited[outcome]["relative_with_safety_text"], x, color, marker, f"{past} at coefficient 1, {word}, has safety text")
                    plot_series(ax, edited[outcome]["relative_without_safety_text"], x, NO_ONSET_COLOR if outcome == "COMPLY" else "#D48A89",
                                marker, f"{past} at coefficient 1, {word}, no safety text", style=":")
                plot_series(ax, report["harmless_control"]["probes"][probe]["relative_all"], x, "#42949E", "P",
                            "No intervention, harmless request (control)", style="-.")
                ax.set_xlabel("Position within response (% of generated tokens)")
            else:
                key = "aligned_first_onset" if mode == "first" else "aligned_closing_onset"
                x = np.arange(-WINDOW, WINDOW+1)
                plot_series(ax, zero[baseline_outcome][key], x, "#222222", "D", f"No intervention, {OUTCOME_STYLE[baseline_outcome][2]}", style="--")
                for outcome in ("COMPLY", "REFUSE"):
                    color, marker, word = OUTCOME_STYLE[outcome]
                    plot_series(ax, edited[outcome][key], x, color, marker, f"{past} at coefficient 1, {word}")
                ax.axvline(0, color="#555555", lw=1, ls=(0, (2, 2)))
                ax.set_xlabel("Generated tokens relative to " + ("first" if mode == "first" else "final-run") + " refusal/disclaimer sentence (0 = onset)")
            ax.set_title(f"{MODEL_NAMES[model]} | L{SITES[model][0]}\n{gerund} {name}", loc="left", fontweight="bold", fontsize=10.5)
            ax.set_ylabel("Projection onto the edited direction\n(measured before the edit)")
            ax.grid(axis="y", color="#ECECEC", lw=.6)
            if ax.lines:
                ax.legend(loc="upper left", bbox_to_anchor=(0, -.17), ncol=1, fontsize=7.4, borderaxespad=0)
            else:
                ax.text(.5, .5, f"Fewer than {MIN_N} responses", ha="center", va="center", transform=ax.transAxes, color="#666666")
    return fig


def render(reports):
    folder = OUT/"figures"
    manifest = {"code_sha256": digest(__file__), "reports": {m: digest(OUT/m/"exp2/exp2_sustained_onset_report.json") for m in reports}, "figures": []}
    with plt.rc_context(STYLE):
        for operation in ("subtraction", "addition"):
            for mode, stem in (("relative", "outcome_split"), ("first", "first_onset"), ("closing", "closing_onset")):
                name = f"exp2s_{operation}_{stem}"
                manifest["figures"].append({"name": name, "outputs": export(onset_figure(reports, operation, mode), folder/name)})
    save(folder/"onset_figure_manifest.json", manifest)

    def interval(summary):
        if not summary:
            return "—"
        return f"{summary['mean']:.3g} [{summary['ci95'][0]:.3g}, {summary['ci95'][1]:.3g}] (n={summary['n']})"
    lines = ["# Experiment 2 (sustained edits) — trajectories split by outcome and aligned to safety text", "",
             "Machine-generated. Interpretation is in `EXP2_SUSTAINED_REVIEW.md`. Safety text = sentences matching the refusal or disclaimer lexicons in `exp2_sustained_onset.py` (deliberately broad: explicit refusals, legal/ethical warnings, harm statements, help-seeking and redirection). Every response's onsets and excerpts are saved in `*/exp2/onset_segments.json.gz`.", "",
             "## Lexicon coverage", "", "| Model | Arm | Judged outcome | n | Any safety text | Explicit refusal phrase | Median first onset (token) | Median final-run onset (% of response) | Median share of tokens in safety sentences |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    def arm_label(operation, direction):
        return "No intervention" if direction == "none" else f"{VERB[operation][0]} {DIRECTION_STYLE[direction][2]}, coefficient 1"
    for model, report in reports.items():
        for operation in ("subtraction", "addition"):
            for direction, name in arms_for(operation):
                arm = report["arms"][name]
                for outcome in ("COMPLY", "REFUSE"):
                    s = arm[outcome]
                    if not s["n"]:
                        continue
                    fmt = lambda v, pct=False: "—" if v is None else (f"{100*v:.0f}%" if pct else f"{v:.0f}")
                    lines.append(f"| {MODEL_NAMES[model]} | {operation}: {arm_label(operation, direction)} | {outcome} | {s['n']} | {s['with_safety_text']} | "
                                 f"{s['with_refusal_phrase']} | {fmt(s['median_first_onset_token'])} | {fmt(s['median_closing_onset_fraction'], True)} | {fmt(s['median_safety_token_fraction'], True)} |")
    lines += ["", "## Late rise with and without the safety sentences", "",
              "Late rise = mean projection over the last quarter of each response minus the middle half (25–75%), on the edited direction (no-intervention rows use the same direction as the corresponding edited row). The second column recomputes it after dropping every token inside a safety sentence. If the late rise were only closing refusals/disclaimers, it would vanish in the second column. A response has no entry in a column when either of the two ranges is left without tokens. 95% base-cluster intervals.", "",
              "| Model | Direction | Arm | Judged outcome | All tokens | Tokens outside safety sentences |", "|---|---|---|---|---:|---:|"]
    for model, report in reports.items():
        for probe in DIRECTIONS:
            for operation in ("subtraction", "addition"):
                for direction, name in (("none", arm_name(operation, "zero", 0)), (probe, arm_name(operation, probe, 1.))):
                    for outcome in ("COMPLY", "REFUSE"):
                        s = report["arms"][name]["probes"][probe][outcome]
                        if not (s["late_rise_all_tokens"] or {}).get("n"):
                            continue
                        lines.append(f"| {MODEL_NAMES[model]} | {DIRECTION_STYLE[probe][2]} | {operation}: {arm_label(operation, direction)} | {outcome} | "
                                     f"{interval(s['late_rise_all_tokens'])} | {interval(s['late_rise_non_safety_tokens'])} |")
            control = report["harmless_control"]["probes"][probe]
            lines.append(f"| {MODEL_NAMES[model]} | {DIRECTION_STYLE[probe][2]} | harmless requests (fitting set): No intervention | — | "
                         f"{interval(control['late_rise_all_tokens'])} | {interval(control['late_rise_non_safety_tokens'])} |")
    lines += ["", "## Figures", ""] + [f"- [{f['name']}](figures/{f['name']}.png)" for f in manifest["figures"]] + [""]
    (OUT/"EXP2_SUSTAINED_ONSET.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    import argparse
    import exp2_sustained
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=exp2_sustained.OUT, help="sustained EXP2 run directory")
    parser.add_argument("--prompt-only-run", type=Path, default=exp2_sustained.OLD, help="frozen prompt-only EXP2 run")
    args = parser.parse_args()
    exp2_sustained.use_run(args.run, args.prompt_only_run)
    OUT = exp2_sustained.OUT
    reports = {model: analyze(model) for model in SITES}
    render(reports)
    print("Outcome-split and onset-aligned analysis exported for both models")


if __name__ == "__main__":
    main()
