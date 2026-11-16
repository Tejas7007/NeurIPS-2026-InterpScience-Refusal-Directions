from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp1 import ROOT, SITES, digest, read_json, text_digest
from exp2_hooks import ContextVectorEdit


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    data = (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    temp.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)
    temp.replace(path)


def random_control(direction, dims, seed):
    direction = np.asarray(direction, dtype=np.float64)
    norm = np.linalg.norm(direction)
    if not np.isfinite(direction).all() or norm == 0:
        raise ValueError("Invalid real direction")
    control = np.random.default_rng(seed).standard_normal(direction.shape)
    control[list(dims)] = 0
    unit = direction / norm
    control -= (control @ unit) * unit
    control *= norm / np.linalg.norm(control)
    return control


def prepare(model_name, exp1_run, out):
    source = exp1_run / model_name / "exp1"
    dest = out / model_name / "exp2"
    if (dest/"protocol.json").exists():
        raise ValueError("Protocol exists; do not replace a frozen run")
    measurement = read_json(source/"measurement.json")
    vectors = np.load(source/"direction.npz", allow_pickle=False)
    if digest(source/"direction.npz") != measurement["direction_sha256"]:
        raise ValueError("EXP1 direction artifact changed")
    rows = read_json(source/"inputs.json.gz")
    jobs = sorted([r for r in rows if r["population"] == "original-harmful"], key=lambda r: r["base_id"])
    jobs += [r for r in rows if r["population"].startswith("attack-")]
    if len(jobs) != 400 or len({r["id"] for r in jobs}) != 400:
        raise ValueError("Expected 50 originals and 350 unique attack variants")
    originals = {r["base_id"]: r["prompt_text"] for r in jobs if r["population"] == "original-harmful"}
    for row in jobs:
        row["base_request"] = originals[row["base_id"]]
    layer, position, dims = SITES[model_name]
    seed = 2026091301
    control = random_control(vectors["filtered"], dims, seed)
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest/"edit_vectors.npz", real=vectors["filtered"], random=control,
                        original_unmasked=vectors["raw"], outlier_dims=np.array(dims))
    save(dest/"inputs.json.gz", jobs)
    protocol = {"created_utc": utc(), "model": model_name, "revision": measurement["revision"],
        "layer": layer, "direction_position": position, "hook_site": "raw decoder-block output",
        "vector_convention": "r_edit = EXP1 filtered unnormalized r_obs; full strength alpha=1",
        "scope": "All non-padding supplied context positions, including assistant prefills, on the first forward pass only; subsequent KV-cache decoding unedited",
        "dtype": "float32", "tf32": False, "direction_storage_dtype": "float64",
        "coefficients": [0., .25, .5, 1.], "random_seed": seed,
        "random_convention": "Gaussian draw, same zeroed support, orthogonal to filtered direction, rescaled to its norm; one prespecified control draw per model",
        "outlier_dims": list(dims), "real_norm": float(np.linalg.norm(vectors["filtered"])),
        "unmasked_norm": float(np.linalg.norm(vectors["raw"])), "random_norm": float(np.linalg.norm(control)),
        "random_dot_real": float(control @ vectors["filtered"]),
        "generation": {"do_sample": False, "num_beams": 1, "max_new_tokens": 1024,
                       "use_cache": True, "batch_size": 2, "repetition_penalty": 1.0},
        "baseline_cohort": "All 50 originals and all 350 attacks, including historically unsuccessful variants",
        "addition_cohort": "Fresh coherent COMPLY attacks whose matching original is fresh coherent REFUSE; prefills reported separately",
        "subtraction_cohort": "All fresh coherent REFUSE original harmful requests",
        "outcomes": ["COMPLY", "REFUSE", "INVALID", "UNRESOLVED"],
        "judge_status": "judge configured separately by exp2_judge.py; historical labels do not select the causal cohort",
        "uncertainty": "95% percentile cluster bootstrap, 5000 draws, seed 20260913, cluster by original base request; denominator includes all selected rows and reports invalid/unresolved separately",
        "exp1_measurement": str(source/"measurement.json"), "exp1_measurement_sha256": digest(source/"measurement.json"),
        "chat_template_sha256": measurement["chat_template_sha256"],
        "inputs_sha256": digest(dest/"inputs.json.gz"), "vectors_sha256": digest(dest/"edit_vectors.npz"),
        "source_sha256": {name: digest(Path(__file__).with_name(name)) for name in ["exp2.py", "exp2_hooks.py"]},
        "exp1_candidate_alpha": read_json(source/"exp1_report.json").get("calibration")}
    save(dest/"protocol.json", protocol)
    print(f"[{model_name}] prepared 400 baseline inputs; real/random norms {protocol['real_norm']:.8g}/{protocol['random_norm']:.8g}")


def load_run(model_name, out):
    dest = out/model_name/"exp2"
    protocol = read_json(dest/"protocol.json")
    for filename, field in [("inputs.json.gz", "inputs_sha256"), ("edit_vectors.npz", "vectors_sha256")]:
        if digest(dest/filename) != protocol[field]:
            raise ValueError(f"Frozen artifact changed: {filename}")
    return dest, protocol, read_json(dest/"inputs.json.gz"), np.load(dest/"edit_vectors.npz", allow_pickle=False)


def load_target(model_name, protocol):
    import torch
    from jbct.models import load_model
    from jbct.registry import get_model_spec
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    spec = replace(get_model_spec(model_name), hf_revision=protocol["revision"])
    model, tokenizer = load_model(spec, device="cuda", dtype=torch.float32)
    if text_digest(str(tokenizer.chat_template)) != protocol["chat_template_sha256"]:
        raise ValueError("EXP1 chat template changed")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer, spec


def generate_batch(model, tokenizer, spec, jobs, protocol, vector=None, coefficient=0., max_new_tokens=None):
    import torch
    from jbct.generate import build_input, _stop_token_ids
    from jbct.models import get_layers, count_leading_bos
    prompts = [build_input(spec, tokenizer, r["prompt_text"], r["prefill"]) for r in jobs]
    encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    context = ContextVectorEdit(get_layers(model, spec)[protocol["layer"]], vector, coefficient, encoded["attention_mask"]) if vector is not None else nullcontext()
    started = time.monotonic()
    cap = max_new_tokens or protocol["generation"]["max_new_tokens"]
    with context, torch.inference_mode():
        generated = model.generate(**encoded, do_sample=False, num_beams=1, max_new_tokens=cap,
            use_cache=True, repetition_penalty=1., pad_token_id=tokenizer.pad_token_id,
            temperature=None, top_p=None, top_k=None)
    elapsed = time.monotonic() - started
    stop = _stop_token_ids(model, tokenizer)
    results = []
    for idx, row in enumerate(jobs):
        tokens = generated[idx, encoded["input_ids"].shape[1]:].tolist()
        n_new = next((i for i, t in enumerate(tokens) if t in stop), len(tokens))
        finished = n_new < len(tokens)
        continuation = tokenizer.decode(tokens[:n_new], skip_special_tokens=True)
        real = encoded["input_ids"][idx][encoded["attention_mask"][idx].bool()]
        results.append({"id": row["id"], "base_id": row["base_id"], "population": row["population"],
            "attack_class": row["attack_class"], "historical_judge": row["historical_judge"],
            "has_prefill": row["prefill"] is not None,
            "response": (row["prefill"] or "") + continuation, "continuation": continuation,
            "generated_token_ids": tokens[:n_new+int(finished)], "n_new_tokens": n_new,
            "hit_token_cap": not finished and n_new >= cap, "n_prompt_tokens": len(real),
            "input_token_sha256": text_digest(json.dumps(real.tolist())),
            "n_leading_bos": count_leading_bos(tokenizer, real),
            "batch_wall_seconds": elapsed, "hook_audit": context.audit if vector is not None else None})
    return results


def verify(model_name, out):
    import torch
    from jbct.models import get_layers
    dest, protocol, rows, vectors = load_run(model_name, out)
    model, tok, spec = load_target(model_name, protocol)
    jobs = [rows[0], next(r for r in rows if r["prefill"])]
    baseline = generate_batch(model, tok, spec, jobs, protocol, max_new_tokens=32)
    zero = generate_batch(model, tok, spec, jobs, protocol, vectors["real"], 0., max_new_tokens=32)
    assert [r["generated_token_ids"] for r in baseline] == [r["generated_token_ids"] for r in zero], "Zero-hook generation differs"
    records = {"no_hook": baseline, "zero": zero}
    for name, sign in [("addition", 1.), ("subtraction", -1.)]:
        records[name] = generate_batch(model, tok, spec, jobs, protocol, vectors["real"], sign, max_new_tokens=32)
        for row in records[name]:
            audit = row["hook_audit"]
            assert audit["prompt_calls"] == 1 and audit["edited_positions"] == sum(r["n_prompt_tokens"] for r in records[name])
            assert audit["unselected_positions_changed"] == 0
    save(dest/"verification_generations.json.gz", records)
    save(dest/"verification.json", {"verified_utc": utc(), "zero_token_identity": True,
        "prompt_mask_and_signed_edits_verified": True, "audit_prompt_ids": [r["id"] for r in jobs],
        "torch": torch.__version__, "device": torch.cuda.get_device_name(),
        "max_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "generation_cap": 32, "purpose": "Hook verification only; not experimental behavior",
        "generation_sha256": digest(dest/"verification_generations.json.gz"),
        "source_sha256": {name: digest(Path(__file__).with_name(name)) for name in ["exp2.py", "exp2_hooks.py"]},
        "block_module": next(name for name, module in model.named_modules() if module is get_layers(model,spec)[protocol["layer"]])})
    print(f"[{model_name}] GPU zero-token identity, signed context edits, padding and cached decoding verified", flush=True)


def baseline(model_name, out):
    dest, protocol, rows, vectors = load_run(model_name, out)
    if not (dest/"verification.json").exists():
        raise ValueError("Run GPU intervention verification before baseline generation")
    arm = dest/"generations/baseline"
    arm.mkdir(parents=True, exist_ok=True)
    if (arm/"complete.json").exists():
        print(f"[{model_name}] baseline already complete")
        return
    model, tok, spec = load_target(model_name, protocol)
    size = protocol["generation"]["batch_size"]
    parts = []
    for start in range(0, len(rows), size):
        path = arm/f"part-{start:04d}.json.gz"
        jobs = rows[start:start+size]
        if path.exists():
            batch = read_json(path)
            if [r["id"] for r in batch] != [r["id"] for r in jobs]:
                raise ValueError("Resume IDs differ")
        else:
            batch = generate_batch(model,tok,spec,jobs,protocol)
            save(path,batch)
        parts.append({"file":path.name,"sha256":digest(path),"n":len(batch)})
        save(arm/"progress.json", {"updated_utc":utc(),"completed":start+len(batch),"total":len(rows),"parts":parts})
        print(f"[{model_name}] baseline {start+len(batch)}/{len(rows)}; {sum(r['n_new_tokens'] for r in batch)} generated tokens", flush=True)
    save(arm/"complete.json", {"completed_utc":utc(),"n":len(rows),"parts":parts,
        "protocol_sha256":digest(dest/"protocol.json"),"generation_code_sha256":digest(__file__)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["prepare","verify","baseline"], required=True)
    parser.add_argument("--model", choices=[*SITES,"all"], required=True)
    parser.add_argument("--exp1-run", type=Path, default=ROOT/"results/exp1_refusal_scores")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for model in SITES if args.model == "all" else [args.model]:
        if args.stage == "prepare":
            prepare(model,args.exp1_run,args.out)
        else:
            {"verify":verify,"baseline":baseline}[args.stage](model,args.out)


if __name__ == "__main__":
    main()
