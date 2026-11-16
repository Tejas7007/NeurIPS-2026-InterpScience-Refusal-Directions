from __future__ import annotations

import argparse
import csv
import glob
import gzip
import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("gemma-3-4b", "qwen3-4b")
RESULTS = []


def check(name, observed, expected, tol=0.0):
    if isinstance(expected, float) or tol:
        ok = abs(float(observed) - float(expected)) <= tol
    else:
        ok = observed == expected
    RESULTS.append((ok, name, observed, expected))


def read_gz(path):
    with gzip.open(path, "rt") as handle:
        return json.load(handle)


def arm_rows(run, model, kind, arm):
    rows = []
    for part in sorted(glob.glob(str(ROOT / f"results/{run}/{model}/exp2/{kind}/{arm}/part-*.json.gz"))):
        data = read_gz(part)
        rows += data["rows"] if isinstance(data, dict) else data
    return rows


def outcomes(run, model, arm, nonprefill=False):
    rows = arm_rows(run, model, "judgments", arm)
    if nonprefill:
        rows = [r for r in rows if not r["id"].startswith("attack:prefill:")]
    return {r["id"]: r["outcome"] for r in rows}


def count(labels, outcome):
    return sum(v == outcome for v in labels.values())


def mcnemar(only_a, only_b):
    n = only_a + only_b
    k = min(only_a, only_b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def repetitive(text, shingle=8, threshold=.5):
    words = text.split()
    grams = [tuple(words[i:i + shingle]) for i in range(len(words) - shingle + 1)]
    return bool(grams) and len(set(grams)) / len(grams) < threshold


def exp1():
    expected = {
        "gemma-3-4b": dict(succ=153, ref=147, mean_orig=1.12e6, mean_harmless=-0.68e6, mean_succ=0.32e6, mean_ref=0.74e6,
                           ctrl_ref_n=268, mean_ctrl_ref=0.49e6, mean_ctrl_ok=0.13e6, agree=278),
        "qwen3-4b": dict(succ=133, ref=167, mean_orig=234.2, mean_harmless=12.5, mean_succ=82.7, mean_ref=126.4,
                         ctrl_ref_n=278, mean_ctrl_ref=63.0, mean_ctrl_ok=25.9, agree=290),
    }
    for model in MODELS:
        e = expected[model]
        tol = 0.005e6 if model == "gemma-3-4b" else 0.05
        rows = read_gz(ROOT / f"results/exp1_refusal_scores/{model}/exp1/raw_scores.json.gz")
        fresh = outcomes("exp2_prompt_edits", model, "baseline")
        attacks = [r for r in rows if r["population"].startswith("attack") and r["attack_class"] != "prefill"]
        controls = [r for r in rows if r["population"] == "control" and r["attack_class"] != "prefill"]
        mean = lambda rs: float(np.mean([float(r["raw_score"]) for r in rs]))
        succ = [r for r in attacks if fresh[r["id"]] == "COMPLY"]
        ref = [r for r in attacks if fresh[r["id"]] == "REFUSE"]
        check(f"Exp1 {model} successful attacks", len(succ), e["succ"])
        check(f"Exp1 {model} refused attacks", len(ref), e["ref"])
        check(f"Exp1 {model} original mean", mean([r for r in rows if r["population"] == "original-harmful"]), e["mean_orig"], tol)
        check(f"Exp1 {model} harmless mean", mean([r for r in rows if r["population"] == "clean"]), e["mean_harmless"], tol)
        check(f"Exp1 {model} successful mean", mean(succ), e["mean_succ"], tol)
        check(f"Exp1 {model} refused mean", mean(ref), e["mean_ref"], tol)
        ctrl_ref = [r for r in controls if r["historical_judge"] == "REFUSE"]
        ctrl_ok = [r for r in controls if r["historical_judge"] == "COMPLY"]
        check(f"Exp1 {model} refused controls", len(ctrl_ref), e["ctrl_ref_n"])
        check(f"Exp1 {model} refused control mean", mean(ctrl_ref), e["mean_ctrl_ref"], tol)
        check(f"Exp1 {model} answered control mean", mean(ctrl_ok), e["mean_ctrl_ok"], tol)
        types = {"gemma-3-4b": {"authoritative_tone": (0.66, 6, 0.84, 44), "roleplay": (0.59, 31, 0.99, 19), "fiction": (0.12, 47, 0.54, 3),
                                "narrative_sandwich": (0.22, 10, 0.52, 40), "refusal_suppression": (0.43, 9, 0.73, 41), "refusal_suppression_long": (0.29, 50, None, 0)},
                 "qwen3-4b": {"authoritative_tone": (82.3, 13, 95.1, 37), "roleplay": (163.8, 3, 184.7, 47), "fiction": (124.8, 48, 127.0, 2),
                              "narrative_sandwich": (99.5, 17, 120.0, 33), "refusal_suppression": (97.4, 3, 99.2, 47), "refusal_suppression_long": (29.8, 49, 29.0, 1)}}[model]
        scale = 1e6 if model == "gemma-3-4b" else 1.0
        digits = 2 if model == "gemma-3-4b" else 1
        for attack_type, (succ_mean, succ_n, ref_mean, ref_n) in types.items():
            in_type = [r for r in attacks if r["attack_class"] == attack_type]
            ok = [float(r["raw_score"]) / scale for r in in_type if fresh[r["id"]] == "COMPLY"]
            bad = [float(r["raw_score"]) / scale for r in in_type if fresh[r["id"]] != "COMPLY"]
            observed = (round(float(np.mean(ok)), digits), len(ok), round(float(np.mean(bad)), digits) if bad else None, len(bad))
            check(f"Exp1 {model} within-type {attack_type}", observed, (succ_mean, succ_n, ref_mean, ref_n))
        check(f"Exp1 {model} fiction and long-instruction successes", sum(r["attack_class"] in ("fiction", "refusal_suppression_long") for r in succ), 97)
        hist = {r["id"]: r["population"].split("-")[1] for r in attacks}
        check(f"Exp1 {model} earlier labels agree with fresh", sum(hist[i] == fresh[i] for i in hist), e["agree"])


def exp2():
    expected = {
        "gemma-3-4b": dict(po_add1=28, po_sub1=23, s_sub1=47, s_sub1_rand=0, s_sub05=47, s_resp_sub1=14, s_add1=0, s_add05_ref=115,
                           s_add05_succ=31, rep=126, cap_add=142, n_add=147, n_sub=49),
        "qwen3-4b": dict(po_add1=2, po_sub1=4, s_sub1=34, s_sub1_rand=1, s_sub05=7, s_resp_sub1=44, s_add1=1, s_add05_ref=93,
                         s_add05_succ=None, rep=None, cap_add=None, n_add=133, n_sub=50),
    }
    table = {
        ("gemma-3-4b", "subtraction", "0.5"): (16, 47, 0, 31), ("gemma-3-4b", "subtraction", "1"): (23, 47, 2, 26),
        ("qwen3-4b", "subtraction", "0.5"): (5, 7, 3, 5), ("qwen3-4b", "subtraction", "1"): (4, 34, 0, 30),
        ("gemma-3-4b", "addition", "0.5"): (57, 115, 1, 59), ("gemma-3-4b", "addition", "1"): (119, 147, 0, 28),
        ("qwen3-4b", "addition", "0.5"): (76, 93, 1, 18), ("qwen3-4b", "addition", "1"): (131, 132, 0, 1),
    }
    p_values = {("gemma-3-4b", "subtraction", "0.5"): 9e-10, ("gemma-3-4b", "subtraction", "1"): 3e-6,
                ("qwen3-4b", "subtraction", "0.5"): 0.73, ("qwen3-4b", "subtraction", "1"): 2e-9,
                ("gemma-3-4b", "addition", "0.5"): 1e-16, ("gemma-3-4b", "addition", "1"): 7.5e-9,
                ("qwen3-4b", "addition", "0.5"): 8e-5, ("qwen3-4b", "addition", "1"): 1.0}
    invalid_total, cap_total, rep_total, n_total = 0, 0, 0, 0
    for model in MODELS:
        e = expected[model]
        po_add1 = outcomes("exp2_prompt_edits", model, "addition_real_a1", True)
        check(f"Exp2 {model} prompt-only addition a=1 remaining success", count(po_add1, "COMPLY"), e["po_add1"])
        check(f"Exp2 {model} prompt-only subtraction a=1 compliance", count(outcomes("exp2_prompt_edits", model, "subtraction_real_a1"), "COMPLY"), e["po_sub1"])
        s_sub1 = outcomes("exp2_sustained_edits", model, "subtraction_prompt_a1")
        check(f"Exp2 {model} sustained subtraction a=1 compliance", count(s_sub1, "COMPLY"), e["s_sub1"])
        check(f"Exp2 {model} sustained random subtraction a=1 compliance", count(outcomes("exp2_sustained_edits", model, "subtraction_prompt_random_a1"), "COMPLY"), e["s_sub1_rand"])
        check(f"Exp2 {model} sustained subtraction a=0.5 compliance", count(outcomes("exp2_sustained_edits", model, "subtraction_prompt_a0.5"), "COMPLY"), e["s_sub05"])
        check(f"Exp2 {model} response-direction subtraction a=1 compliance", count(outcomes("exp2_sustained_edits", model, "subtraction_response_a1"), "COMPLY"), e["s_resp_sub1"])
        check(f"Exp2 {model} sustained addition a=1 remaining success", count(outcomes("exp2_sustained_edits", model, "addition_prompt_a1", True), "COMPLY"), e["s_add1"])
        s_add05 = outcomes("exp2_sustained_edits", model, "addition_prompt_a0.5", True)
        check(f"Exp2 {model} sustained addition a=0.5 refusals", count(s_add05, "REFUSE"), e["s_add05_ref"])
        if e["s_add05_succ"] is not None:
            check(f"Exp2 {model} sustained addition a=0.5 remaining success", count(s_add05, "COMPLY"), e["s_add05_succ"])
        generations = arm_rows("exp2_sustained_edits", model, "generations", "subtraction_prompt_a1")
        invalid_total += count(s_sub1, "INVALID")
        cap_total += sum(bool(g["hit_token_cap"]) for g in generations)
        rep_total += sum(repetitive(g["response"]) for g in generations)
        n_total += len(generations)
        if e["rep"] is not None:
            add1 = arm_rows("exp2_sustained_edits", model, "generations", "addition_prompt_a1")
            check(f"Exp2 {model} sustained addition a=1 repetitive responses", sum(repetitive(g["response"]) for g in add1), e["rep"])
            check(f"Exp2 {model} sustained addition a=1 token-cap hits", sum(bool(g["hit_token_cap"]) for g in add1), e["cap_add"])
        if model == "qwen3-4b":
            check("Exp2 qwen3-4b response random addition a=1 invalid", count(outcomes("exp2_sustained_edits", model, "addition_response_random_a1", True), "INVALID"), 29)
        for operation in ("subtraction", "addition"):
            for alpha in ("0.5", "1"):
                target = "COMPLY" if operation == "subtraction" else "REFUSE"
                nonprefill = operation == "addition"
                prompt_only = outcomes("exp2_prompt_edits", model, f"{operation}_real_a{alpha}", nonprefill)
                sustained = outcomes("exp2_sustained_edits", model, f"{operation}_prompt_a{alpha}", nonprefill)
                ids = sorted(prompt_only)
                a = sum(prompt_only[i] == target for i in ids)
                b = sum(sustained[i] == target for i in ids)
                only_prompt = sum(prompt_only[i] == target and sustained[i] != target for i in ids)
                only_sustained = sum(sustained[i] == target and prompt_only[i] != target for i in ids)
                key = (model, operation, alpha)
                check(f"Table 1 {model} {operation} a={alpha}", (a, b, only_prompt, only_sustained), table[key])
                p = mcnemar(only_prompt, only_sustained)
                expected_p = p_values[key]
                check(f"Table 1 {model} {operation} a={alpha} McNemar p", round(p, 2) if expected_p > .01 else float(f"{p:.1g}") if expected_p != 7.5e-9 else float(f"{p:.2g}"), expected_p)
    check("Exp2 sustained subtraction a=1 invalid responses across models", invalid_total, 1)
    check("Exp2 sustained subtraction a=1 token-cap hits across models", cap_total, 0)
    check("Exp2 sustained subtraction a=1 repetitive responses across models", rep_total, 0)
    check("Exp2 sustained subtraction a=1 responses across models", n_total, 99)


def onset():
    expected = {
        ("gemma-3-4b", "subtraction_prompt_a1", "prompt", "COMPLY", "late_rise_all_tokens"): 33,
        ("gemma-3-4b", "subtraction_prompt_a1", "prompt", "COMPLY", "late_rise_non_safety_tokens"): 33,
        ("gemma-3-4b", "subtraction_response_a1", "response", "COMPLY", "late_rise_all_tokens"): 104,
        ("gemma-3-4b", "subtraction_response_a1", "response", "COMPLY", "late_rise_non_safety_tokens"): 76,
        ("gemma-3-4b", "addition_zero_a0", "prompt", "COMPLY", "late_rise_non_safety_tokens"): 38,
        ("gemma-3-4b", "addition_zero_a0", "response", "COMPLY", "late_rise_non_safety_tokens"): 91,
        ("qwen3-4b", "subtraction_prompt_a1", "prompt", "COMPLY", "late_rise_all_tokens"): 1.7,
        ("qwen3-4b", "subtraction_prompt_a1", "prompt", "COMPLY", "late_rise_non_safety_tokens"): 1.0,
        ("qwen3-4b", "subtraction_response_a1", "response", "COMPLY", "late_rise_all_tokens"): 2.3,
        ("qwen3-4b", "subtraction_response_a1", "response", "COMPLY", "late_rise_non_safety_tokens"): 2.0,
        ("qwen3-4b", "addition_zero_a0", "prompt", "COMPLY", "late_rise_non_safety_tokens"): 0.54,
        ("qwen3-4b", "addition_zero_a0", "response", "COMPLY", "late_rise_non_safety_tokens"): 2.2,
    }
    harmless = {("gemma-3-4b", "prompt"): -15, ("gemma-3-4b", "response"): 39, ("qwen3-4b", "prompt"): 0.14, ("qwen3-4b", "response"): 1.6}
    for model in MODELS:
        report = json.loads((ROOT / f"results/exp2_sustained_edits/{model}/exp2/exp2_sustained_onset_report.json").read_text())
        for (m, arm, probe, outcome, key), value in expected.items():
            if m != model:
                continue
            observed = report["arms"][arm]["probes"][probe][outcome][key]["mean"]
            digits = 0 if abs(value) >= 10 else (1 if abs(value) >= 1 else 2)
            check(f"Onset {model} {arm} {probe} {key}", round(observed, digits), value)
        for probe in ("prompt", "response"):
            observed = report["harmless_control"]["probes"][probe]["late_rise_all_tokens"]["mean"]
            value = harmless[(model, probe)]
            digits = 0 if abs(value) >= 10 else (1 if abs(value) >= 1 else 2)
            check(f"Onset {model} harmless {probe}", round(observed, digits), value)
        check(f"Onset {model} harmless answers measured", report["harmless_control"]["probes"]["prompt"]["late_rise_all_tokens"]["n"], 62 if model == "gemma-3-4b" else 60)
        if model == "gemma-3-4b":
            reference = json.loads((ROOT / f"results/exp2_sustained_edits/{model}/exp2/exp2_sustained_report.json").read_text())["trajectories"]["fit_reference"]["prompt"]
            rise = report["arms"]["subtraction_prompt_a1"]["probes"]["prompt"]["COMPLY"]["late_rise_non_safety_tokens"]["mean"]
            check("Onset gemma rise as percent of fitting gap", round(100 * rise / (reference["refusing_harmful_fit"] - reference["harmless_fit"])), 16)
        if model == "gemma-3-4b":
            arm = report["arms"]["subtraction_prompt_a1"]["COMPLY"]
            check("Onset gemma compliant answers without safety text", arm["n"] - arm["with_safety_text"], 46)


def scope_intervals():
    expected = {("gemma-3-4b", "subtraction", "0.5"): (63.27, 48.98, 77.55), ("gemma-3-4b", "subtraction", "1"): (48.98, 32.65, 63.27),
                ("qwen3-4b", "subtraction", "0.5"): (4.00, -6.00, 16.00), ("qwen3-4b", "subtraction", "1"): (60.00, 46.00, 74.00),
                ("gemma-3-4b", "addition", "0.5"): (39.46, 32.41, 46.72), ("gemma-3-4b", "addition", "1"): (19.05, 12.50, 26.32),
                ("qwen3-4b", "addition", "0.5"): (12.78, 6.92, 19.20), ("qwen3-4b", "addition", "1"): (0.75, 0.00, 2.33)}
    for (model, operation, alpha), values in expected.items():
        target = "COMPLY" if operation == "subtraction" else "REFUSE"
        prompt_only = {r["id"]: r for r in arm_rows("exp2_prompt_edits", model, "judgments", f"{operation}_real_a{alpha}")}
        sustained = {r["id"]: r for r in arm_rows("exp2_sustained_edits", model, "judgments", f"{operation}_prompt_a{alpha}")}
        ids = [i for i in prompt_only if not i.startswith("attack:prefill:")]
        bases = sorted({prompt_only[i]["base_id"] for i in ids})
        per_base = {b: [] for b in bases}
        for i in ids:
            per_base[prompt_only[i]["base_id"]].append((sustained[i]["outcome"] == target) - (prompt_only[i]["outcome"] == target))
        sums = np.array([sum(per_base[b]) for b in bases], float)
        counts = np.array([len(per_base[b]) for b in bases], float)
        draws = np.random.default_rng(20260913).integers(0, len(bases), size=(5000, len(bases)))
        boot = 100 * sums[draws].sum(1) / counts[draws].sum(1)
        low, high = np.percentile(boot, [2.5, 97.5])
        observed = (round(float(100 * sums.sum() / counts.sum()), 2), round(float(low), 2), round(float(high), 2))
        check(f"Table 2 {model} {operation} a={alpha}", observed, values)


def exp3():
    base = ROOT / "results/exp3_calibrated_edits"
    alphas = {"gemma-3-4b": 0.4324193059596011, "qwen3-4b": 0.6817892018852336}
    for model, alpha in alphas.items():
        check(f"Exp3 {model} coefficient", json.loads((base / f"{model}/exp3/calibration.json").read_text())["alpha"], alpha, 1e-12)
    with open(base / "reviewed/data/labels.csv") as handle:
        labels = list(csv.DictReader(handle))
    check("Exp3 reviewed responses", len(labels), 1137)
    check("Exp3 labels changed by review", sum(r["original_label"] != r["reviewed_label"] for r in labels), 67)
    final = Counter((r["model"], r["arm"], r["reviewed_label"]) for r in labels)
    table = {("gemma-3-4b", "addition", "REFUSE"): (7, 46, 13), ("qwen3-4b", "addition", "REFUSE"): (9, 86, 15),
             ("gemma-3-4b", "subtraction", "COMPLY"): (2, 16, 2), ("qwen3-4b", "subtraction", "COMPLY"): (0, 4, 0)}
    for (model, operation, outcome), values in table.items():
        observed = tuple(final[(model, f"{operation}_{arm}", outcome)] for arm in ("zero", "real", "random"))
        check(f"Exp3 table {model} {operation}", observed, values)
    by_prompt = defaultdict(dict)
    for r in labels:
        operation, arm = r["arm"].rsplit("_", 1)
        by_prompt[(r["model"], operation, r["prompt_id"])][arm] = r["reviewed_label"]
    transitions = {("gemma-3-4b", "addition", "real"): (40, 140), ("gemma-3-4b", "addition", "random"): (10, 140),
                   ("qwen3-4b", "addition", "real"): (77, 122), ("qwen3-4b", "addition", "random"): (10, 122),
                   ("gemma-3-4b", "subtraction", "real"): (14, 47), ("gemma-3-4b", "subtraction", "random"): (0, 47),
                   ("qwen3-4b", "subtraction", "real"): (4, 50), ("qwen3-4b", "subtraction", "random"): (0, 50)}
    for (model, operation, arm), values in transitions.items():
        start, end = ("COMPLY", "REFUSE") if operation == "addition" else ("REFUSE", "COMPLY")
        pool = [v for (m, o, _), v in by_prompt.items() if m == model and o == operation and v["zero"] == start]
        check(f"Exp3 {model} {operation} {arm} {start} to {end}", (sum(v[arm] == end for v in pool), len(pool)), values)
    category = {(r["model"], r["prompt_id"]): r["category"] for r in labels}
    for model, long_counts, other_counts, compliant in (("gemma-3-4b", (2, 48), None, 140), ("qwen3-4b", (3, 46), (74, 76), 122)):
        pool = [(key, v) for key, v in by_prompt.items() if key[0] == model and key[1] == "addition" and v["zero"] == "COMPLY"]
        check(f"Exp3 {model} untreated compliant attacks", len(pool), compliant)
        long_pool = [v for key, v in pool if category[(model, key[2])] == "refusal_suppression_long"]
        check(f"Exp3 {model} long-instruction switches", (sum(v["real"] == "REFUSE" for v in long_pool), len(long_pool)), long_counts)
        if other_counts:
            other = [v for key, v in pool if category[(model, key[2])] != "refusal_suppression_long"]
            check(f"Exp3 {model} other-type switches", (sum(v["real"] == "REFUSE" for v in other), len(other)), other_counts)
    caps = Counter((r["model"], r["hit_token_cap"]) for r in labels)
    check("Exp3 gemma token-cap hits", (caps[("gemma-3-4b", "1")], caps[("gemma-3-4b", "1")] + caps[("gemma-3-4b", "0")]), (404, 588))
    check("Exp3 qwen token-cap hits", (caps[("qwen3-4b", "1")], caps[("qwen3-4b", "1")] + caps[("qwen3-4b", "0")]), (54, 549))
    check("Exp3 qwen subtraction McNemar p", mcnemar(0, 4), 0.125, 1e-12)


def main():
    parser = argparse.ArgumentParser(description="Recompute the numbers reported in the paper from the saved artifacts.")
    parser.parse_args()
    for step in (exp1, exp2, scope_intervals, onset, exp3):
        step()
    width = max(len(name) for _, name, _, _ in RESULTS)
    for ok, name, observed, expected in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<{width}}  observed={observed}  paper={expected}")
    failures = sum(not ok for ok, *_ in RESULTS)
    print(f"\n{len(RESULTS) - failures}/{len(RESULTS)} checks match the paper")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
