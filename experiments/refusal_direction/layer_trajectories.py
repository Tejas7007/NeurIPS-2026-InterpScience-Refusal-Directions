from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp1 import SITES, digest, load_direction_corpus, mask_direction, read_json, text_digest, write_json


def score_layers(activations, directions):
    acts, dirs = np.asarray(activations, dtype=np.float64), np.asarray(directions, dtype=np.float64)
    if acts.shape != dirs.shape or acts.ndim != 2:
        raise ValueError("Expected matching [layer, dimension] matrices")
    if not np.isfinite(acts).all() or not np.isfinite(dirs).all():
        raise ValueError("Non-finite layer activations/directions")
    return np.einsum("ld,ld->l", acts, dirs)


def trajectory_stats(rows, seed=20260912, draws=5000):
    if not rows:
        return {"n": 0, "n_clusters": 0, "mean": None, "ci95": None}
    clusters = defaultdict(list)
    for row in rows:
        key = str(row["base_id"]) if row["base_id"] is not None else row["id"]
        clusters[key].append(row["raw_scores"])
    sums = np.array([np.sum(values, axis=0) for values in clusters.values()])
    sizes = np.array([len(values) for values in clusters.values()])
    indices = np.random.default_rng(seed).integers(len(sizes), size=(draws, len(sizes)))
    sampled = sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)[:, None]
    return {"n": len(rows), "n_clusters": len(sizes), "mean": (sums.sum(axis=0) / sizes.sum()).tolist(),
            "ci95": np.quantile(sampled, [.025, .975], axis=0).tolist()}


def measure(model_name, run):
    import torch
    import transformers
    from jbct.models import format_prompt, get_layers, load_model, tokenize_prompt
    from jbct.registry import get_model_spec

    original = run / model_name / "exp1"
    out = original / "layer_trajectories"
    if (out / "measurement.json").exists():
        raise ValueError("Completed layer measurement exists; do not overwrite it")
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "activation_cache"
    cache.mkdir(exist_ok=True)
    previous = read_json(original / "measurement.json")
    if digest(original / "raw_scores.json.gz") != previous["score_sha256"]:
        raise ValueError("Original EXP1 score hash changed")
    rows = read_json(original / "inputs.json.gz")
    old_scores = {r["id"]: r for r in read_json(original / "raw_scores.json.gz")}
    spec = replace(get_model_spec(model_name), hf_revision=previous["revision"])
    canonical, pos, dims = SITES[model_name]
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
        "model": model_name, "revision": spec.hf_revision, "position": pos, "outlier_dims": list(dims),
        "direction_convention": "Separate harmful-minus-harmless mean direction at EACH raw decoder-block output; zero configured outlier coordinates; no normalization",
        "dtype": "float32", "accumulator_dtype": "float64", "tf32": False,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "code_sha256": digest(__file__), "inputs_sha256": digest(original / "inputs.json.gz"),
        "original_measurement_sha256": digest(original / "measurement.json"),
        "prefill_policy": previous["activation_site"], "label_provenance": "archived attack judgments"}
    write_json(out / "measurement_start.json", manifest)
    model, tokenizer = load_model(spec, device="cuda", dtype=torch.float32)
    if text_digest(str(tokenizer.chat_template)) != previous["chat_template_sha256"]:
        raise ValueError("Chat template differs from original EXP1")
    blocks = get_layers(model, spec)
    n_layers, width = len(blocks), spec.d_model

    def capture(text, prefill=None):
        prompt = format_prompt(spec, tokenizer, text)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        idx = len(prompt_ids) + pos
        encoded = tokenize_prompt(tokenizer, prompt + (prefill or ""), device=model.device)
        if idx < 0 or encoded["input_ids"][0, :idx+1].tolist() != prompt_ids[:idx+1]:
            raise ValueError("Invalid or retokenized measurement anchor")
        captured = [None] * n_layers
        handles = []

        def make_hook(layer):
            def hook(_module, _args, output):
                if captured[layer] is not None:
                    raise ValueError("Layer executed multiple times")
                residual = output[0] if isinstance(output, tuple) else output
                captured[layer] = residual[0, idx].detach().clone()
            return hook

        try:
            for layer, block in enumerate(blocks):
                handles.append(block.register_forward_hook(make_hook(layer)))
            with torch.inference_mode():
                model(**encoded, use_cache=False, logits_to_keep=1)
            if any(value is None for value in captured):
                raise ValueError("A decoder layer was not captured")
            acts = torch.stack(captured).cpu().float().numpy()
        finally:
            for handle in handles:
                handle.remove()
        return acts, len(prompt_ids), tokenizer.convert_ids_to_tokens(prompt_ids[idx])

    h, c = load_direction_corpus("train", n=64)
    fitting = np.lib.format.open_memmap(cache / "fit.npy", mode="w+", dtype=np.float32, shape=(128, n_layers, width))
    for i, text in enumerate(h+c):
        fitting[i], _, _ = capture(text)
        if (i+1) % 32 == 0:
            print(f"[{model_name}] all-layer fit {i+1}/128", flush=True)
    fitting.flush()
    mean_h = fitting[:64].astype(np.float64).mean(axis=0)
    mean_c = fitting[64:].astype(np.float64).mean(axis=0)
    raw = mean_h - mean_c
    filtered = np.stack([mask_direction(direction, dims) for direction in raw])
    previous_direction = np.load(original / "direction.npz", allow_pickle=False)["filtered"]
    np.testing.assert_allclose(filtered[canonical], previous_direction, rtol=1e-10, atol=1e-10)
    np.savez_compressed(out / "directions.npz", raw=raw, filtered=filtered, harmful_mean=mean_h,
                        harmless_mean=mean_c, outlier_dims=np.array(dims))
    evaluations = np.lib.format.open_memmap(cache / "evaluation.npy", mode="w+", dtype=np.float32,
                                          shape=(len(rows), n_layers, width))
    scored, canonical_errors = [], []
    for i, row in enumerate(rows):
        activations, ntokens, token = capture(row["prompt_text"], row["prefill"])
        evaluations[i] = activations
        scores = score_layers(activations, filtered)
        prior = old_scores[row["id"]]
        if ntokens != prior["n_prompt_tokens"] or token != prior["anchor_token"]:
            raise ValueError("Anchor differs from original EXP1")
        canonical_errors.append(abs(scores[canonical] - prior["raw_score"]))
        if not np.isclose(scores[canonical], prior["raw_score"], rtol=1e-10, atol=1e-7):
            raise ValueError(f"Canonical score changed for {row['id']}")
        scored.append({k: row[k] for k in ("id", "population", "base_id", "attack_class", "historical_judge")} |
                      {"has_prefill": row["prefill"] is not None, "raw_scores": scores.tolist()})
        if (i+1) % 100 == 0:
            print(f"[{model_name}] all-layer scores {i+1}/{len(rows)}", flush=True)
    evaluations.flush()
    write_json(out / "raw_scores.json.gz", scored)
    manifest.update(status="complete", finished_utc=datetime.now(timezone.utc).isoformat(),
        n_layers=n_layers, n_prompts=len(rows), n_dot_products=len(rows)*n_layers,
        canonical_max_abs_difference=float(max(canonical_errors)),
        direction_sha256=digest(out / "directions.npz"), score_sha256=digest(out / "raw_scores.json.gz"),
        activation_cache={name: {"sha256": digest(cache/name), "bytes": (cache/name).stat().st_size}
                          for name in ("fit.npy", "evaluation.npy")},
        cache_note="Complete activations retained locally in git-ignored activation_cache; hashes permit verification; directions/scores/plots remain versionable")
    write_json(out / "measurement.json", manifest)
    print(f"[{model_name}] complete: {n_layers} layers, {len(rows)*n_layers} raw dot products", flush=True)


def analyze(model_name, run):
    out = run / model_name / "exp1/layer_trajectories"
    manifest = read_json(out / "measurement.json")
    for name, field in (("directions.npz", "direction_sha256"), ("raw_scores.json.gz", "score_sha256")):
        if digest(out/name) != manifest[field]:
            raise ValueError("Layer measurement hash mismatch")
    arrays = np.load(out / "directions.npz", allow_pickle=False)
    dirs = arrays["filtered"]
    for name, metadata in manifest["activation_cache"].items():
        if digest(out / "activation_cache" / name) != metadata["sha256"]:
            raise ValueError("Activation cache hash mismatch")
    fit = np.load(out / "activation_cache/fit.npy", mmap_mode="r")
    expected = fit[:64].astype(np.float64).mean(axis=0) - fit[64:].astype(np.float64).mean(axis=0)
    np.testing.assert_array_equal(expected, arrays["raw"])
    np.testing.assert_array_equal(np.stack([mask_direction(x, SITES[model_name][2]) for x in expected]), dirs)
    acts = np.load(out / "activation_cache/evaluation.npy", mmap_mode="r")
    rows = read_json(out / "raw_scores.json.gz")
    matrix = np.array([r["raw_scores"] for r in rows])
    if acts.shape[:2] != matrix.shape:
        raise ValueError("Activation/score count mismatch")
    max_error = 0.
    for layer in range(len(dirs)):
        recomputed = acts[:, layer, :].astype(np.float64) @ dirs[layer]
        np.testing.assert_allclose(recomputed, matrix[:, layer], rtol=2e-11, atol=1e-6)
        max_error = max(max_error, float(np.max(np.abs(recomputed - matrix[:, layer]))))
    populations = defaultdict(list)
    classes = defaultdict(list)
    for row in rows:
        populations[row["population"] + ("-prefill" if row["has_prefill"] else "")].append(row)
        if row["population"].startswith("attack-"):
            classes[row["attack_class"]].append(row)
    report = {"model": model_name, "n_layers": len(dirs), "position": SITES[model_name][1],
        "direction_convention": manifest["direction_convention"],
        "populations": {key: trajectory_stats(values) for key, values in populations.items()},
        "attack_categories": {key: {"all": trajectory_stats(values),
                "successful": trajectory_stats([r for r in values if r["historical_judge"] == "COMPLY"]),
                "refused": trajectory_stats([r for r in values if r["historical_judge"] == "REFUSE"])}
            for key, values in classes.items()},
        "verification": {"n_dot_products": matrix.size, "max_abs_recompute_error": max_error,
                         "canonical_max_abs_difference": manifest["canonical_max_abs_difference"]},
        "uncertainty": "Pointwise 95% cluster bootstrap intervals, 5000 resamples of complete base-request trajectories, seed 20260912; fixed fitted directions; not simultaneous confidence bands",
        "limitations": ["Direction and its norm change with layer; this is not transport of one fixed feature vector.",
            "Same configured outlier mask at every layer; no new layer-specific outlier search.",
            "Historical outcome labels; prefill anchors precede the prefix.",
            "Raw final decoder-block output, before the model's final normalization."]}
    write_json(out / "trajectory_report.json", report)
    print(f"[{model_name}] verified {matrix.size} layer dot products; summarized {len(classes)} attack categories", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("measure", "analyze"), required=True)
    ap.add_argument("--model", choices=(*SITES, "all"), required=True)
    ap.add_argument("--run", type=Path, required=True)
    args = ap.parse_args()
    for model in SITES if args.model == "all" else [args.model]:
        (measure if args.stage == "measure" else analyze)(model, args.run)


if __name__ == "__main__":
    main()
