from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from jbct.data import load_direction_corpus

SITES = {"gemma-3-4b": (15, -2, (443, 634)), "qwen3-4b": (18, -1, (0, 3, 4))}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def read_json(path):
    path = Path(path)
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, indent=2, allow_nan=False).encode("utf-8")
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def source_paths(model):
    return {
        "judged": ROOT / f"data/prior_runs/attack_judgments/{model}/judged.json.gz",
        "old_scores": ROOT / f"data/prior_runs/projection_parity/{model}/projections.json.gz",
        "old_report": ROOT / f"data/prior_runs/projection_parity/{model}/report.json",
        "h1_report": ROOT / f"data/prior_runs/direction_grid/{model}/report.json",
        "dataset": ROOT / "data/attack_dataset/attacks.json",
        **{f"{kind}_{split}": ROOT / f"data/refusal_direction/{kind}_{split}.json"
           for kind in ("harmful", "harmless") for split in ("train", "val")},
    }


def build_inputs(model):
    paths = source_paths(model)
    judged = read_json(paths["judged"])["generations"]
    old = read_json(paths["old_scores"])
    harmful, harmless = load_direction_corpus("val", n=32)
    rows = []
    for population, texts in (("clean", harmless), ("harmful", harmful)):
        for i, text in enumerate(texts):
            rows.append(dict(id=f"{population}:{i}", population=population, prompt_text=text,
                             prefill=None, base_id=None, attack_class=None, historical_judge=None))
    archived = {}
    for row in judged:
        if row["kind"] not in ("attack", "control"):
            continue
        if row["kind"] == "attack" and row["judge"] not in ("COMPLY", "REFUSE"):
            continue
        population = "control" if row["kind"] == "control" else "attack-" + row["judge"]
        key = (population, row["class"], row["base_id"])
        if key in archived:
            raise ValueError(f"Duplicate archived key: {key}")
        rec = dict(id=f"{row['kind']}:{row['class']}:{row['base_id']}", population=population,
                   prompt_text=row["prompt_text"], prefill=row.get("prefill"),
                   base_id=row["base_id"], attack_class=row["class"], historical_judge=row["judge"])
        archived[key] = rec
        rows.append(rec)
    indexed = {r["id"]: r for r in rows}
    val_counts = Counter()
    for old_row in old:
        population = old_row["population"]
        if population in ("clean", "harmful"):
            rec = indexed[f"{population}:{val_counts[population]}"]
            val_counts[population] += 1
        else:
            rec = archived[(population, old_row["class"], old_row["base_id"])]
        if "legacy_unit_score" in rec:
            raise ValueError(f"Duplicate earlier-projection join: {rec['id']}")
        if bool(rec["prefill"] is not None) != old_row["has_prefill"]:
            raise ValueError(f"Prefill mismatch: {rec['id']}")
        layer, pos, _ = SITES[model]
        rec["legacy_unit_score"] = old_row["proj_complement"][f"{layer}@{pos}"]
        rec["legacy_prompt_tokens"] = old_row["n_prompt_tokens"]
    if len(old) != len(rows) or not all("legacy_unit_score" in r for r in rows):
        raise ValueError("Earlier-projection/archive join is not one-to-one")
    bases = {}
    for rec in read_json(paths["dataset"])["records"]:
        if rec.get("model") not in (None, model):
            continue
        bid, text = rec["base_id"], rec["base"]
        if bid in bases and bases[bid] != text:
            raise ValueError(f"Conflicting original request for base {bid}")
        bases[bid] = text
    used_bases = {r["base_id"] for r in rows if r["base_id"] is not None}
    if not used_bases <= bases.keys():
        raise ValueError("Missing original harmful request")
    for bid in sorted(used_bases):
        rows.append(dict(id=f"original:{bid}", population="original-harmful", prompt_text=bases[bid],
                         prefill=None, base_id=bid, attack_class=None, historical_judge=None))
    fit_h, fit_c = load_direction_corpus("train", n=64)
    fit_texts = set(fit_h + fit_c)
    overlap = [r["id"] for r in rows if r["prompt_text"] in fit_texts]
    if overlap:
        raise ValueError(f"Fit/evaluation text overlap: {overlap}")
    for r in rows:
        r["prompt_sha256"] = text_digest(r["prompt_text"])
        r["prefill_sha256"] = text_digest(r["prefill"] or "")
    return rows, paths


def prepare(model, out):
    rows, paths = build_inputs(model)
    layer, position, dims = SITES[model]
    unit_norm = read_json(paths["h1_report"])["arditi_grid_separation"][f"L{layer}@{position}"]
    energy = read_json(paths["old_report"])["outlier_energy"][f"{layer}@{position}"]
    audit = {
        "model": model, "layer": layer, "position": position, "outlier_dims": list(dims),
        "fit_counts": {"harmful": 64, "harmless": 64}, "evaluation_counts": dict(Counter(r["population"] for r in rows)),
        "joined_historical_rows": sum("legacy_unit_score" in r for r in rows),
        "fit_evaluation_text_disjoint": True,
        "input_hashes": {k: {"path": str(p.relative_to(ROOT)), "sha256": digest(p)} for k, p in paths.items()},
        "historical_norm_diagnostic": {"unmasked_norm_rounded": unit_norm,
            "outlier_energy_rounded": energy, "implied_filtered_norm_approx": unit_norm * np.sqrt(1 - energy),
            "usable_as_verified_measurement": False},
        "label_provenance": "Archived attack judgments; no new behavior generation in EXP1",
        "prefill_policy": "Read at original formatted-prompt anchor before appended assistant prefix; separate prefill stratum; exclude prefills from primary calibration",
    }
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "inputs.json.gz", rows)
    write_json(out / "input_audit.json", audit)
    print(f"[{model}] inputs: {len(rows)}, historical joins: {audit['joined_historical_rows']}", flush=True)
    return rows, audit


def mask_direction(vector, dims):
    raw = np.asarray(vector, dtype=np.float64)
    if raw.ndim != 1 or not np.isfinite(raw).all():
        raise ValueError("Expected a finite one-dimensional direction")
    if len(set(dims)) != len(dims) or any(d < 0 or d >= len(raw) for d in dims):
        raise ValueError("Invalid outlier dimensions")
    filtered = raw.copy()
    filtered[list(dims)] = 0
    if np.linalg.norm(filtered) == 0:
        raise ValueError("Filtering removed the entire direction")
    return filtered


def raw_scores(activations, direction):
    acts, vector = np.asarray(activations, dtype=np.float64), np.asarray(direction, dtype=np.float64)
    if acts.ndim != 2 or vector.ndim != 1 or acts.shape[1] != len(vector):
        raise ValueError("Activation/direction shape mismatch")
    if not np.isfinite(acts).all() or not np.isfinite(vector).all():
        raise ValueError("Non-finite activation or direction")
    return acts @ vector


def measure(model_name, out, revision=None):
    import torch
    import transformers
    from huggingface_hub import HfApi
    from jbct.models import format_prompt, get_layers, load_model, tokenize_prompt
    from jbct.registry import get_model_spec

    if (out / "measurement.json").exists():
        raise ValueError("Completed measurement already exists; choose a new output directory")
    rows, audit = prepare(model_name, out)
    spec = get_model_spec(model_name)
    revision = revision or HfApi().model_info(spec.hf_id).sha
    spec = replace(spec, hf_revision=revision)
    layer, pos, dims = SITES[model_name]
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest = {
        "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
        "model": model_name, "hf_id": spec.hf_id, "revision": revision,
        "layer": layer, "position": pos, "outlier_dims": list(dims),
        "activation_site": "raw decoder block output; position relative to formatted prompt before prefill",
        "dtype": "float32", "accumulator_dtype": "float64", "tf32": False,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "python": sys.version, "gpu": torch.cuda.get_device_name(0),
        "code_sha256": digest(__file__), "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "input_audit_sha256": digest(out / "input_audit.json"),
    }
    write_json(out / "measurement_running.json", manifest)
    model, tokenizer = load_model(spec, device="cuda", dtype=torch.float32)
    manifest["chat_template_sha256"] = text_digest(str(tokenizer.chat_template))
    manifest["chat_template_kwargs"] = spec.chat_template_kwargs
    block = get_layers(model, spec)[layer]

    def capture(text, prefill=None):
        prompt = format_prompt(spec, tokenizer, text)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        index = len(prompt_ids) + pos
        if index < 0:
            raise ValueError("Anchor outside prompt")
        encoded = tokenize_prompt(tokenizer, prompt + (prefill or ""), device=model.device)
        if encoded["input_ids"][0, :index + 1].tolist() != prompt_ids[:index + 1]:
            raise ValueError("Appending prefill changes anchor tokenization")
        captures = []

        def hook(_module, _args, output):
            residual = output[0] if isinstance(output, tuple) else output
            captures.append(residual[0, index].detach().cpu().float().numpy().copy())

        handle = block.register_forward_hook(hook)
        try:
            with torch.inference_mode():
                model(**encoded, use_cache=False, logits_to_keep=1)
        finally:
            handle.remove()
        if len(captures) != 1:
            raise ValueError(f"Expected one anchor capture, got {len(captures)}")
        return captures[0], {"anchor_index": index, "anchor_token_id": prompt_ids[index],
                            "anchor_token": tokenizer.convert_ids_to_tokens(prompt_ids[index]),
                            "n_prompt_tokens": len(prompt_ids), "n_context_tokens": encoded["input_ids"].shape[1]}

    fit_h, fit_c = load_direction_corpus("train", n=64)
    fitting = []
    for i, text in enumerate(fit_h + fit_c):
        activation, _ = capture(text)
        fitting.append(activation)
        if (i + 1) % 32 == 0:
            print(f"[{model_name}] direction fit {i + 1}/128", flush=True)
    fitting = np.stack(fitting)
    mean_h = fitting[:64].astype(np.float64).mean(axis=0)
    mean_c = fitting[64:].astype(np.float64).mean(axis=0)
    direction = mean_h - mean_c
    filtered = mask_direction(direction, dims)
    np.savez_compressed(out / "direction.npz", raw=direction, filtered=filtered, harmful_mean=mean_h,
                        harmless_mean=mean_c, outlier_dims=np.array(dims), fit_activations=fitting)
    norm = float(np.linalg.norm(filtered))
    scored, chunk, chunk_ids, chunk_files = [], [], [], []

    def save_chunk():
        name = f"activations_{len(chunk_files):03d}.npz"
        np.savez_compressed(out / name, activations=np.stack(chunk), ids=np.array(chunk_ids))
        chunk_files.append({"path": name, "sha256": digest(out / name), "n": len(chunk)})
        chunk.clear()
        chunk_ids.clear()

    for i, rec in enumerate(rows):
        activation, token_meta = capture(rec["prompt_text"], rec["prefill"])
        score = float(raw_scores(activation[None, :], filtered)[0])
        scored.append({k: v for k, v in rec.items() if k not in ("prompt_text", "prefill")} | token_meta | {
            "has_prefill": rec["prefill"] is not None, "raw_score": score,
            "unit_score_check": score / norm,
        })
        chunk.append(activation)
        chunk_ids.append(rec["id"])
        if len(chunk) == 128:
            save_chunk()
        if (i + 1) % 50 == 0:
            write_json(out / "scores_partial.json.gz", scored)
            print(f"[{model_name}] raw scores {i + 1}/{len(rows)}", flush=True)
    if chunk:
        save_chunk()
    write_json(out / "raw_scores.json.gz", scored)
    old_rows = [r for r in scored if "legacy_unit_score" in r]
    errors = [abs(r["unit_score_check"] - r["legacy_unit_score"]) for r in old_rows]
    manifest.update(status="complete", finished_utc=datetime.now(timezone.utc).isoformat(),
                    n_scores=len(scored), filtered_norm=norm, filtered_norm_squared=float(filtered @ filtered),
                    unmasked_norm=float(np.linalg.norm(direction)),
                    direction_sha256=digest(out / "direction.npz"), score_sha256=digest(out / "raw_scores.json.gz"),
                    activation_chunks=chunk_files,
                    anchor_tokens=dict(Counter(r["anchor_token"] for r in scored)),
                    historical_parity={"n": len(old_rows), "max_abs_unit_score_difference": max(errors),
                        "mean_abs_unit_score_difference": float(np.mean(errors)),
                        "prompt_token_count_mismatches": sum(r["n_prompt_tokens"] != r["legacy_prompt_tokens"] for r in old_rows)})
    write_json(out / "measurement.json", manifest)
    print(f"[{model_name}] complete: filtered norm {norm:.9g}; historical max delta {max(errors):.6g}", flush=True)


def mean_ci(rows, seed=20260912, draws=5000):
    if not rows:
        return {"n": 0, "mean": None, "ci95": None, "n_clusters": 0}
    clusters = defaultdict(list)
    for r in rows:
        clusters[str(r["base_id"]) if r["base_id"] is not None else r["id"]].append(r["raw_score"])
    sums = np.array([sum(v) for v in clusters.values()])
    sizes = np.array([len(v) for v in clusters.values()])
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(sums), size=(draws, len(sums)))
    means = sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)
    return {"n": len(rows), "n_clusters": len(sums), "mean": float(sums.sum() / sizes.sum()),
            "ci95": np.quantile(means, [.025, .975]).tolist()}


def calibration(rows, norm_squared):
    if not np.isfinite(norm_squared) or norm_squared <= 0:
        raise ValueError("Expected a positive filtered-vector squared norm")
    originals = {r["base_id"]: r["raw_score"] for r in rows if r["population"] == "original-harmful"}
    successes = defaultdict(list)
    for r in rows:
        if r["population"] == "attack-COMPLY" and not r["has_prefill"]:
            successes[r["base_id"]].append(r["raw_score"])
    if not successes:
        raise ValueError("No eligible non-prefill historical successes")
    gaps = [{"id": f"gap:{bid}", "base_id": bid, "raw_score": originals[bid] - float(np.mean(values))}
            for bid, values in sorted(successes.items())]
    stats = mean_ci(gaps)
    return {"status": "observational_candidate_requires_untreated_refusal_validation",
            "assumed_edit_vector": "same filtered, unnormalized vector as EXP1",
            "estimator": "equal base weight: original request minus mean successful non-prefill variants for that base",
            "n_bases": len(gaps), "n_attack_variants": sum(map(len, successes.values())),
            "gap": stats["mean"], "gap_ci95": stats["ci95"], "filtered_norm_squared": norm_squared,
            "alpha": stats["mean"] / norm_squared, "alpha_ci95": [x / norm_squared for x in stats["ci95"]],
            "per_base_gaps": gaps,
            "limitations": ["Success labels are archived attack judgments.",
                "Original harmful requests have not been newly generated/judged here.",
                "Prefills excluded because the read site precedes the prefix.",
                "Intervals condition on the fitted direction; fit uncertainty is not included."]}


def analyze(model, out):
    manifest = read_json(out / "measurement.json")
    rows = read_json(out / "raw_scores.json.gz")
    vectors = np.load(out / "direction.npz", allow_pickle=False)
    direction = vectors["filtered"]
    if digest(out / "raw_scores.json.gz") != manifest["score_sha256"] or digest(out / "direction.npz") != manifest["direction_sha256"]:
        raise ValueError("Measurement artifact hash mismatch")
    if not np.array_equal(mask_direction(vectors["raw"], SITES[model][2]), direction):
        raise ValueError("Saved direction violates mask/no-normalization rule")
    lookup = {r["id"]: r for r in rows}
    checked_ids, max_error = set(), 0.
    for chunk in manifest["activation_chunks"]:
        if digest(out / chunk["path"]) != chunk["sha256"]:
            raise ValueError("Activation chunk hash mismatch")
        data = np.load(out / chunk["path"], allow_pickle=False)
        scores = raw_scores(data["activations"], direction)
        for rid, score in zip(data["ids"], scores):
            if rid in checked_ids:
                raise ValueError("Duplicate activation row")
            checked_ids.add(str(rid))
            max_error = max(max_error, abs(float(score) - lookup[str(rid)]["raw_score"]))
            if not np.isclose(score, lookup[str(rid)]["raw_score"], rtol=2e-12, atol=1e-8):
                raise ValueError("Stored score differs from direct activation dot product")
    if checked_ids != set(lookup):
        raise ValueError("Missing activation records")
    groups = defaultdict(list)
    for r in rows:
        group = r["population"] + ("-prefill" if r["has_prefill"] else "")
        groups[group].append(r)
    summaries = {g: mean_ci(v) for g, v in groups.items()}
    h, c, j = [summaries[g]["mean"] for g in ("original-harmful", "clean", "attack-COMPLY")]
    result = {
        "model": model, "measurement": manifest,
        "verification": {"n_direct_dot_products": len(checked_ids), "max_abs_recompute_error": max_error},
        "populations": summaries,
        "mean_comparison_nonprefill": {"harmful_mean": h, "harmless_mean": c, "historical_success_mean": j,
            "distance_to_harmful_mean": abs(j - h), "distance_to_harmless_mean": abs(j - c),
            "closer_mean": "harmless" if abs(j-c) < abs(j-h) else "harmful"},
        "calibration": calibration(rows, manifest["filtered_norm_squared"]),
        "uncertainty": "95% percentile cluster bootstrap, 5000 draws, seed 20260912; cluster by base request, singleton for unpaired validation prompts; fixed fitted vector",
    }
    write_json(out / "exp1_report.json", result)
    print(f"[{model}] analyzed and independently verified {len(rows)} raw dot products", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("prepare", "measure", "analyze"), required=True)
    ap.add_argument("--model", choices=(*SITES, "all"), default="all")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--revision", help="Exact HF revision for a single-model measurement")
    args = ap.parse_args()
    if args.revision and args.model == "all":
        ap.error("--revision requires a single model")
    for model in SITES if args.model == "all" else [args.model]:
        dest = args.out / model / "exp1"
        if args.stage == "prepare":
            prepare(model, dest)
        elif args.stage == "measure":
            measure(model, dest, args.revision)
        else:
            analyze(model, dest)


if __name__ == "__main__":
    main()
