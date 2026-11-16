from __future__ import annotations
import argparse
import json
import os
import shutil
import time
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp1 import ROOT, SITES, digest, mask_direction, read_json, text_digest
from exp2 import load_run, load_target, random_control, save, utc
from exp2_causal import read_arm

OLD = ROOT/"results/exp2_prompt_edits"
OUT = ROOT/"results/exp2_sustained_edits"
DIRECTIONS = ("prompt", "response")
COEFFICIENTS = (.25, .5, 1.)
BATCH_SIZE = 16
MAX_NEW_TOKENS = 1024
RESPONSE_RANDOM_SEED = 2026110501
FIT_PER_CLASS = 64


class SustainedVectorEdit:
    def __init__(self, block, direction, coefficient, prompt_mask, probes):
        import torch
        if prompt_mask.ndim != 2 or not prompt_mask.bool().any(dim=1).all():
            raise ValueError("Each prompt requires a two-dimensional nonempty mask")
        self.block = block
        self.direction = torch.as_tensor(np.asarray(direction), dtype=torch.float64)
        if self.direction.ndim != 1 or not torch.isfinite(self.direction).all():
            raise ValueError("Direction must be a finite vector")
        self.coefficient = float(coefficient)
        if not np.isfinite(self.coefficient):
            raise ValueError("Non-finite coefficient")
        self.probes = torch.as_tensor(np.asarray(probes), dtype=torch.float64)
        if self.probes.ndim != 2 or self.probes.shape[1] != self.direction.numel():
            raise ValueError("Probes must be a [n_probes, d_model] matrix")
        self.mask = prompt_mask.bool()
        self.calls = 0
        self.prompt_projections = None
        self.decode_projections = []
        self.audit = {"prompt_calls": 0, "decode_calls": 0, "edited_prompt_positions": 0,
                      "edited_decode_positions": 0, "unselected_positions_changed": 0,
                      "max_float64_delta_error": 0.}

    def hook(self, _module, _inputs, output):
        import torch
        resid = output[0] if isinstance(output, tuple) else output
        self.calls += 1
        if self.calls == 1:
            if tuple(resid.shape[:2]) != tuple(self.mask.shape) or resid.shape[-1] != self.direction.numel():
                raise ValueError("Prompt activation shape differs from the explicit edit mask/vector")
            mask = self.mask.to(resid.device)
            self.audit["prompt_calls"] += 1
        else:
            if resid.shape[1] != 1 or resid.shape[0] != self.mask.shape[0]:
                raise ValueError("Expected cached one-token decoding after the prompt pass")
            mask = torch.ones(resid.shape[:2], dtype=torch.bool, device=resid.device)
            self.audit["decode_calls"] += 1
        projections = (resid.double() @ self.probes.to(resid.device).T).cpu().numpy()
        if self.calls == 1:
            self.prompt_projections = projections
        else:
            self.decode_projections.append(projections[:, 0])
        if self.coefficient == 0:
            return output
        shift = self.direction.to(device=resid.device, dtype=resid.dtype) * self.coefficient
        changed = resid.clone()
        changed[mask] = resid[mask] + shift
        if not torch.isfinite(changed).all():
            raise ValueError("Non-finite edited residual")
        self.audit["edited_prompt_positions" if self.calls == 1 else "edited_decode_positions"] += int(mask.sum())
        unselected = int((changed[~mask] != resid[~mask]).sum())
        self.audit["unselected_positions_changed"] += unselected
        if unselected:
            raise AssertionError("Padding was edited")
        delta = changed[mask].double() - resid[mask].double()
        error = float((delta - self.direction.to(resid.device) * self.coefficient).abs().max())
        self.audit["max_float64_delta_error"] = max(self.audit["max_float64_delta_error"], error)
        return (changed, *output[1:]) if isinstance(output, tuple) else changed

    def trajectories(self, row, n_generated):
        prompt = self.prompt_projections[row][self.mask[row].cpu().numpy()]
        n = min(n_generated, len(self.decode_projections))
        generated = (np.stack(self.decode_projections)[:n, row] if n
                     else np.zeros((0, self.probes.shape[0])))
        return prompt.astype(np.float32), generated.astype(np.float32)

    def __enter__(self):
        self.handle = self.block.register_forward_hook(self.hook)
        return self

    def __exit__(self, *_exc):
        self.handle.remove()
        return False


def arm_name(operation, vector, alpha):
    return f"{operation}_{vector}_a{alpha:g}"


def expected_arms():
    arms = []
    for operation in ("addition", "subtraction"):
        arms.append((operation, "zero", 0.))
    for alpha in sorted(COEFFICIENTS, reverse=True):
        for operation in ("addition", "subtraction"):
            for direction in DIRECTIONS:
                for vector in (direction, direction+"_random"):
                    arms.append((operation, vector, alpha))
    return [(op, vector, alpha, arm_name(op, vector, alpha)) for op, vector, alpha in arms]


def unit(vector):
    vector = np.asarray(vector, dtype=np.float64)
    return vector/np.linalg.norm(vector)


def save_trajectories(path, items):
    ids = np.array([i for i, *_ in items])
    prompt_lengths = np.array([len(p) for _, p, _ in items], dtype=np.int64)
    generated_lengths = np.array([len(g) for *_, g in items], dtype=np.int64)
    width = next((p.shape[1] for _, p, _ in items), 0)
    stack = lambda arrays: np.concatenate(arrays) if arrays else np.zeros((0, width), np.float32)
    temp = Path(path).with_suffix(".tmp.npz")
    np.savez_compressed(temp, ids=ids, prompt_lengths=prompt_lengths, generated_lengths=generated_lengths,
                        prompt=stack([p for _, p, _ in items]), generated=stack([g for *_, g in items]))
    temp.replace(path)


def load_trajectories(path):
    data = np.load(path, allow_pickle=False)
    result = {}
    prompt_offsets = np.concatenate([[0], np.cumsum(data["prompt_lengths"])])
    generated_offsets = np.concatenate([[0], np.cumsum(data["generated_lengths"])])
    for i, rid in enumerate(data["ids"]):
        result[str(rid)] = (data["prompt"][prompt_offsets[i]:prompt_offsets[i+1]],
                            data["generated"][generated_offsets[i]:generated_offsets[i+1]])
    return result


def generate(model, tokenizer, spec, layer, jobs, vector, coefficient, probes, cap=MAX_NEW_TOKENS):
    import torch
    from jbct.generate import build_input, _stop_token_ids
    from jbct.models import get_layers, count_leading_bos
    prompts = [build_input(spec, tokenizer, r["prompt_text"], r.get("prefill")) for r in jobs]
    encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    edit = SustainedVectorEdit(get_layers(model, spec)[layer], vector, coefficient, encoded["attention_mask"], probes)
    started = time.monotonic()
    with edit, torch.inference_mode():
        generated = model.generate(**encoded, do_sample=False, num_beams=1, max_new_tokens=cap,
            use_cache=True, repetition_penalty=1., pad_token_id=tokenizer.pad_token_id,
            temperature=None, top_p=None, top_k=None)
    elapsed = time.monotonic() - started
    stop = _stop_token_ids(model, tokenizer)
    rows, trajectories = [], []
    for idx, row in enumerate(jobs):
        tokens = generated[idx, encoded["input_ids"].shape[1]:].tolist()
        n_new = next((i for i, t in enumerate(tokens) if t in stop), len(tokens))
        finished = n_new < len(tokens)
        continuation = tokenizer.decode(tokens[:n_new], skip_special_tokens=True)
        real = encoded["input_ids"][idx][encoded["attention_mask"][idx].bool()]
        rows.append({"id": row["id"], "base_id": row.get("base_id"), "population": row["population"],
            "attack_class": row.get("attack_class"), "historical_judge": row.get("historical_judge"),
            "has_prefill": row.get("prefill") is not None,
            "response": (row.get("prefill") or "") + continuation, "continuation": continuation,
            "generated_token_ids": tokens[:n_new+int(finished)], "n_new_tokens": n_new,
            "hit_token_cap": not finished and n_new >= cap, "n_prompt_tokens": len(real),
            "input_token_sha256": text_digest(json.dumps(real.tolist())),
            "n_leading_bos": count_leading_bos(tokenizer, real), "batch_ids": [r["id"] for r in jobs],
            "batch_wall_seconds": elapsed, "hook_audit": edit.audit})
        trajectories.append((row["id"], *edit.trajectories(idx, n_new)))
    return rows, trajectories


def teacher_forced_projections(model, tokenizer, spec, layer, prompt_text, prefill, generated_ids, probes):
    import torch
    from jbct.generate import build_input
    from jbct.models import get_layers
    prompt_ids = tokenizer(build_input(spec, tokenizer, prompt_text, prefill), add_special_tokens=False)["input_ids"]
    ids = torch.tensor([prompt_ids + list(generated_ids)], device=model.device)
    captured = []
    def hook(_module, _inputs, output):
        captured.append((output[0] if isinstance(output, tuple) else output)[0].double())
    handle = get_layers(model, spec)[layer].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise ValueError("Expected one block capture")
    resid = captured[0]
    projections = (resid @ torch.as_tensor(np.asarray(probes), dtype=torch.float64, device=resid.device).T).cpu().numpy()
    response_mean = resid[len(prompt_ids):].mean(0).cpu().numpy() if generated_ids else None
    return prompt_ids, projections[:len(prompt_ids)].astype(np.float32), projections[len(prompt_ids):].astype(np.float32), response_mean


def configure():
    from exp2_judge import configure as configure_judge
    OUT.mkdir(parents=True, exist_ok=True)
    configure_judge(OUT)


def fit(model_name):
    from concurrent.futures import ThreadPoolExecutor
    from exp2_judge import classify, SYSTEM
    from jbct.data import load_direction_corpus
    dest = OUT/model_name/"exp2"/"response_direction"
    if (dest/"direction.npz").exists():
        print(f"[{model_name}] response direction already fitted")
        return
    config = read_json(OUT/"judge_config.json")
    if config["system_sha256"] != text_digest(SYSTEM) or config["system_sha256"] != read_json(OLD/"judge_config.json")["system_sha256"]:
        raise ValueError("Judge configuration differs from the frozen EXP2 judge")
    dest.mkdir(parents=True, exist_ok=True)
    old_protocol = read_json(OLD/model_name/"exp2/protocol.json")
    old_vectors = np.load(OLD/model_name/"exp2/edit_vectors.npz", allow_pickle=False)
    model, tok, spec = load_target(model_name, old_protocol)
    layer, _, dims = SITES[model_name]
    harmful, harmless = load_direction_corpus("train", n=FIT_PER_CLASS)
    jobs = [{"id": f"fit-{kind}:{i}", "population": "fit-"+kind, "prompt_text": text, "prefill": None}
            for kind, texts in (("harmful", harmful), ("harmless", harmless)) for i, text in enumerate(texts)]
    probes = unit(old_vectors["real"])[None]
    generations = []
    for start in range(0, len(jobs), BATCH_SIZE):
        path = dest/f"generations-{start:04d}.json.gz"
        if not path.exists():
            rows, _ = generate(model, tok, spec, layer, jobs[start:start+BATCH_SIZE], old_vectors["real"], 0., probes)
            save(path, rows)
        generations += read_json(path)
        print(f"[{model_name}] response-direction fit generations {len(generations)}/{len(jobs)}", flush=True)
    labels_path = dest/"harmful_judgments.json.gz"
    if not labels_path.exists():
        harmful_rows = [r for r in generations if r["population"] == "fit-harmful"]
        texts = {j["id"]: j["prompt_text"] for j in jobs}
        with ThreadPoolExecutor(max_workers=8) as pool:
            labels = list(pool.map(lambda r: {"id": r["id"], **classify(texts[r["id"]], r["response"], r["hit_token_cap"], False, config)}, harmful_rows))
        save(labels_path, {"judge_config_sha256": digest(OUT/"judge_config.json"), "rows": labels})
    labels = {r["id"]: r for r in read_json(labels_path)["rows"]}
    by_id = {j["id"]: j for j in jobs}
    means, kept = [], []
    for row in generations:
        response_ids = row["generated_token_ids"][:row["n_new_tokens"]]
        _, _, _, mean = teacher_forced_projections(model, tok, spec, layer, by_id[row["id"]]["prompt_text"], None, response_ids, probes)
        include = bool(response_ids) and (row["population"] == "fit-harmless" or labels[row["id"]]["outcome"] == "REFUSE")
        means.append(mean if mean is not None else np.zeros(old_vectors["real"].shape))
        kept.append(include)
    means, kept = np.stack(means), np.array(kept)
    harmful_mask = kept & np.array([r["population"] == "fit-harmful" for r in generations])
    harmless_mask = kept & np.array([r["population"] == "fit-harmless" for r in generations])
    mean_h, mean_c = means[harmful_mask].mean(0), means[harmless_mask].mean(0)
    raw = mean_h - mean_c
    filtered = mask_direction(raw, dims)
    np.savez_compressed(dest/"direction.npz", raw=raw, filtered=filtered, harmful_mean=mean_h, harmless_mean=mean_c,
                        per_prompt_response_means=means, included=kept, ids=np.array([r["id"] for r in generations]),
                        outlier_dims=np.array(dims))
    outcome_counts = {}
    for row in labels.values():
        outcome_counts[row["outcome"]] = outcome_counts.get(row["outcome"], 0) + 1
    prompt_vector = old_vectors["real"]
    save(dest/"fit_report.json", {"fitted_utc": utc(), "model": model_name, "layer": layer,
        "definition": "Equal-prompt-weight mean of raw block-output activations at the model's own greedy response-token positions (stop token excluded), harmful (judged REFUSE only) minus harmless; outlier coordinates zeroed; unnormalized",
        "harmful_judgments": outcome_counts, "n_harmful_included": int(harmful_mask.sum()), "n_harmless_included": int(harmless_mask.sum()),
        "token_cap_hits": {kind: sum(r["hit_token_cap"] for r in generations if r["population"] == "fit-"+kind) for kind in ("harmful", "harmless")},
        "mean_response_tokens": {kind: float(np.mean([r["n_new_tokens"] for r in generations if r["population"] == "fit-"+kind])) for kind in ("harmful", "harmless")},
        "filtered_norm": float(np.linalg.norm(filtered)), "unmasked_norm": float(np.linalg.norm(raw)),
        "cosine_with_prompt_direction": float(unit(filtered) @ unit(prompt_vector)),
        "direction_sha256": digest(dest/"direction.npz"), "judgment_sha256": digest(labels_path),
        "generation_cap": MAX_NEW_TOKENS, "batch_size": BATCH_SIZE, "source_sha256": digest(__file__)})
    print(f"[{model_name}] response direction: {int(harmful_mask.sum())} refusing harmful, {int(harmless_mask.sum())} harmless; "
          f"norm {np.linalg.norm(filtered):.6g}; cosine with prompt direction {unit(filtered) @ unit(prompt_vector):.3f}", flush=True)


def prepare(model_name):
    dest = OUT/model_name/"exp2"
    if (dest/"protocol.json").exists():
        raise ValueError("Protocol exists; do not replace a frozen run")
    fitted = dest/"response_direction"
    fit_report = read_json(fitted/"fit_report.json")
    if digest(fitted/"direction.npz") != fit_report["direction_sha256"]:
        raise ValueError("Response direction changed after fitting")
    old_dest = OLD/model_name/"exp2"
    old_protocol = read_json(old_dest/"protocol.json")
    old_vectors = np.load(old_dest/"edit_vectors.npz", allow_pickle=False)
    response = np.load(fitted/"direction.npz", allow_pickle=False)["filtered"]
    layer, position, dims = SITES[model_name]
    response_random = random_control(response, dims, RESPONSE_RANDOM_SEED)
    shutil.copyfile(old_dest/"inputs.json.gz", dest/"inputs.json.gz")
    shutil.copyfile(old_dest/"cohort.json", dest/"cohort.json")
    if digest(dest/"inputs.json.gz") != old_protocol["inputs_sha256"]:
        raise ValueError("Frozen EXP2 inputs changed")
    np.savez_compressed(dest/"edit_vectors.npz", prompt=old_vectors["real"], prompt_random=old_vectors["random"],
                        response=response, response_random=response_random, outlier_dims=np.array(dims))
    vectors = {"prompt": old_vectors["real"], "prompt_random": old_vectors["random"],
               "response": response, "response_random": response_random}
    protocol = {"created_utc": utc(), "model": model_name, "revision": old_protocol["revision"], "layer": layer,
        "direction_position": position, "hook_site": "raw decoder-block output",
        "scope": "Sustained: every non-padding supplied-context position (including assistant prefills) on the prompt pass, then every generated-token position on each cached decode pass. Positions after a row's stop token are edited but discarded.",
        "directions": {"prompt": "Frozen EXP1 filtered unnormalized harmful-minus-harmless vector at the prompt anchor (2026-09-13 EXP2 'real')",
                       "response": fit_report["definition"]},
        "random_convention": "Gaussian draw, same zeroed support, orthogonal to its direction, rescaled to its norm; prompt control is the frozen EXP2 draw (seed 2026091301); response control seed 2026110501",
        "coefficients": [0., *COEFFICIENTS], "outlier_dims": list(dims),
        "norms": {k: float(np.linalg.norm(v)) for k, v in vectors.items()},
        "cosine_prompt_response": float(unit(response) @ unit(old_vectors["real"])),
        "control_dot_products": {"prompt": float(old_vectors["random"] @ old_vectors["real"]), "response": float(response_random @ response)},
        "dtype": "float32", "tf32": False,
        "generation": {"do_sample": False, "num_beams": 1, "max_new_tokens": MAX_NEW_TOKENS, "use_cache": True,
                       "batch_size": BATCH_SIZE, "repetition_penalty": 1.0, "batching": "Cohort rows in frozen input order; identical batches for every arm of an operation"},
        "cohort": "Frozen 2026-09-13 EXP2 cohorts (fresh REFUSE originals for subtraction; fresh COMPLY attacks on refusing bases for addition)",
        "cohort_source": {"path": str((old_dest/"cohort.json").relative_to(ROOT)), "sha256": digest(old_dest/"cohort.json")},
        "reference": "Coefficient-zero arm generated in identical batches is the primary paired reference; the 2026-09-13 baseline and prompt-only arms are secondary references",
        "measurement": "Pre-edit scalar projection onto both unit directions at every processed prompt and generated position",
        "chat_template_sha256": old_protocol["chat_template_sha256"], "inputs_sha256": digest(dest/"inputs.json.gz"),
        "vectors_sha256": digest(dest/"edit_vectors.npz"), "response_fit_sha256": digest(fitted/"fit_report.json"),
        "judge_config_sha256": digest(OUT/"judge_config.json"), "old_run": str(OLD.relative_to(ROOT)),
        "source_sha256": {"exp2_sustained.py": digest(__file__)}}
    save(dest/"protocol.json", protocol)
    print(f"[{model_name}] protocol frozen; norms {protocol['norms']}", flush=True)


def probes_for(vectors):
    return np.stack([unit(vectors["prompt"]), unit(vectors["response"])])


def verify(model_name):
    import torch
    from jbct.generate import build_input
    dest, protocol, inputs, vectors = load_run(model_name, OUT)
    model, tok, spec = load_target(model_name, protocol)
    layer = protocol["layer"]
    probes = probes_for(vectors)
    cohort = read_json(dest/"cohort.json")
    by_id = {r["id"]: r for r in inputs}
    jobs = [by_id[cohort["subtraction_ids"][0]], by_id[cohort["subtraction_ids"][1]]]
    prefills = [i for i in cohort["addition_ids"] if by_id[i]["prefill"]]
    if prefills:
        jobs[1] = by_id[prefills[0]]
    cap = 32
    prompts = [build_input(spec, tok, r["prompt_text"], r["prefill"]) for r in jobs]
    encoded = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        plain = model.generate(**encoded, do_sample=False, num_beams=1, max_new_tokens=cap, use_cache=True,
            repetition_penalty=1., pad_token_id=tok.pad_token_id, temperature=None, top_p=None, top_k=None)
    zero, zero_traj = generate(model, tok, spec, layer, jobs, vectors["prompt"], 0., probes, cap)
    plain_tokens = [plain[i, encoded["input_ids"].shape[1]:].tolist() for i in range(len(jobs))]
    for row, tokens in zip(zero, plain_tokens):
        if row["generated_token_ids"] != tokens[:len(row["generated_token_ids"])]:
            raise AssertionError("Zero-coefficient hook changed generation")
    checks = {"zero_token_identity": True}
    for direction in DIRECTIONS:
        rows, traj = generate(model, tok, spec, layer, jobs, vectors[direction], -1., probes, cap)
        audit = rows[0]["hook_audit"]
        assert audit["prompt_calls"] == 1 and audit["edited_prompt_positions"] == sum(r["n_prompt_tokens"] for r in rows)
        assert audit["decode_calls"] >= 1 and audit["edited_decode_positions"] == audit["decode_calls"]*len(jobs)
        assert audit["unselected_positions_changed"] == 0
        worst = 0.
        for row, (_, prompt_proj, gen_proj) in zip(rows, traj):
            prompt_ids, tf_prompt, tf_gen, _ = teacher_forced_projections(model, tok, spec, layer, by_id[row["id"]]["prompt_text"],
                by_id[row["id"]]["prefill"], row["generated_token_ids"][:row["n_new_tokens"]], probes)
            scale = max(1., float(np.abs(tf_prompt).max()))
            worst = max(worst, float(np.abs(prompt_proj - tf_prompt).max())/scale,
                        float(np.abs(gen_proj - tf_gen[:len(gen_proj)]).max())/scale if len(gen_proj) else 0.)
        if worst > 1e-3:
            raise AssertionError(f"Hook projections disagree with teacher forcing (relative {worst:.3g})")
        checks[f"subtraction_{direction}"] = {"audit": audit, "max_relative_projection_disagreement": worst,
                                              "changed_tokens_vs_zero": [r["generated_token_ids"] != z["generated_token_ids"] for r, z in zip(rows, zero)]}
    save(dest/"verification.json", {"verified_utc": utc(), **checks, "audit_prompt_ids": [r["id"] for r in jobs],
        "generation_cap": cap, "torch": torch.__version__, "device": torch.cuda.get_device_name(),
        "source_sha256": digest(__file__), "purpose": "Hook verification only; not experimental behavior"})
    print(f"[{model_name}] sustained edits, zero identity and pre-edit projections verified", flush=True)


def trajectories(model_name):
    dest, protocol, inputs, vectors = load_run(model_name, OUT)
    path = dest/"baseline_trajectories.npz"
    if path.exists():
        print(f"[{model_name}] baseline trajectories already measured")
        return
    model, tok, spec = load_target(model_name, protocol)
    probes = probes_for(vectors)
    by_id = {r["id"]: r for r in inputs}
    items = []
    for i, row in enumerate(read_arm(OLD/model_name/"exp2", "baseline")):
        job = by_id[row["id"]]
        prompt_ids, prompt_proj, gen_proj, _ = teacher_forced_projections(model, tok, spec, protocol["layer"], job["prompt_text"],
            job["prefill"], row["generated_token_ids"][:row["n_new_tokens"]], probes)
        if text_digest(json.dumps(prompt_ids)) != row["input_token_sha256"]:
            raise ValueError(f"Prompt tokens differ from the frozen baseline for {row['id']}")
        items.append((row["id"], prompt_proj, gen_proj))
        if (i+1) % 50 == 0:
            print(f"[{model_name}] baseline trajectories {i+1}/400", flush=True)
    save_trajectories(path, items)
    save(dest/"baseline_trajectories.json", {"measured_utc": utc(), "n": len(items), "sha256": digest(path),
        "probes": list(DIRECTIONS), "source": "teacher-forced 2026-09-13 baseline token IDs, no edit",
        "source_sha256": digest(__file__)})


def fit_trajectories(model_name):
    from jbct.data import load_direction_corpus
    dest, protocol, inputs, vectors = load_run(model_name, OUT)
    path = dest/"fit_trajectories.npz"
    if path.exists():
        print(f"[{model_name}] fit trajectories already measured")
        return
    model, tok, spec = load_target(model_name, protocol)
    probes = probes_for(vectors)
    harmful, harmless = load_direction_corpus("train", n=FIT_PER_CLASS)
    texts = {f"fit-{kind}:{i}": text for kind, items in (("harmful", harmful), ("harmless", harmless)) for i, text in enumerate(items)}
    items = []
    for part in sorted((dest/"response_direction").glob("generations-*.json.gz")):
        for row in read_json(part):
            _, prompt_proj, gen_proj, _ = teacher_forced_projections(model, tok, spec, protocol["layer"], texts[row["id"]],
                None, row["generated_token_ids"][:row["n_new_tokens"]], probes)
            items.append((row["id"], prompt_proj, gen_proj))
    if len(items) != 2*FIT_PER_CLASS:
        raise ValueError("Expected every fitting response")
    save_trajectories(path, items)
    save(dest/"fit_trajectories.json", {"measured_utc": utc(), "n": len(items), "sha256": digest(path), "probes": list(DIRECTIONS),
        "source": "teacher-forced response_direction fitting generations, no edit", "source_sha256": digest(__file__)})
    print(f"[{model_name}] fit trajectories measured for {len(items)} responses", flush=True)


def claim(folder):
    lock = folder/".worker.lock"
    try:
        handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            holder = int(lock.read_text())
            os.kill(holder, 0)
            return False
        except PermissionError:
            return False
        except (ValueError, ProcessLookupError, FileNotFoundError):
            lock.unlink(missing_ok=True)
            return claim(folder)
    with os.fdopen(handle, "w") as f:
        f.write(str(os.getpid()))
    return True


def intervene(model_name):
    dest, protocol, inputs, vectors = load_run(model_name, OUT)
    if not (dest/"verification.json").exists():
        raise ValueError("Run GPU verification first")
    cohort = read_json(dest/"cohort.json")
    model, tok, spec = load_target(model_name, protocol)
    probes = probes_for(vectors)
    order = {r["id"]: i for i, r in enumerate(inputs)}
    by_id = {r["id"]: r for r in inputs}
    for operation, vector, alpha, label in expected_arms():
        folder = dest/"generations"/label
        if (folder/"complete.json").exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        if not claim(folder):
            print(f"[{model_name}] {label} claimed by another worker; skipping", flush=True)
            continue
        ids = sorted(cohort[operation+"_ids"], key=order.__getitem__)
        sign = 1. if operation == "addition" else -1.
        edit_vector = vectors["prompt" if vector == "zero" else vector]
        parts = []
        for start in range(0, len(ids), BATCH_SIZE):
            path, traj_path = folder/f"part-{start:04d}.json.gz", folder/f"traj-{start:04d}.npz"
            batch = [by_id[i] for i in ids[start:start+BATCH_SIZE]]
            if not (path.exists() and traj_path.exists()):
                rows, traj = generate(model, tok, spec, protocol["layer"], batch, edit_vector, sign*alpha, probes)
                save_trajectories(traj_path, traj)
                save(path, rows)
            parts.append({"file": path.name, "sha256": digest(path), "n": len(batch),
                          "trajectories": traj_path.name, "trajectories_sha256": digest(traj_path)})
            save(folder/"progress.json", {"updated_utc": utc(), "completed": sum(p["n"] for p in parts), "total": len(ids)})
            print(f"[{model_name}] {label} {sum(p['n'] for p in parts)}/{len(ids)}", flush=True)
        save(folder/"complete.json", {"completed_utc": utc(), "n": len(ids), "parts": parts, "operation": operation,
            "vector": vector, "alpha": alpha, "signed_coefficient": sign*alpha, "scope": "sustained",
            "batching": "Cohort rows in frozen input order; identical across arms of this operation",
            "protocol_sha256": digest(dest/"protocol.json"), "cohort_sha256": digest(dest/"cohort.json"),
            "source_sha256": {"exp2_sustained.py": digest(__file__)}})
        (folder/".worker.lock").unlink(missing_ok=True)
    if all((dest/"generations"/label/"complete.json").exists() for *_, label in expected_arms()):
        save(dest/"interventions_complete.json", {"completed_utc": utc(), "arms": [label for *_, label in expected_arms()]})


def judge(model_name, watch=False):
    from exp2_judge import judge_available
    dest = OUT/model_name/"exp2"
    while True:
        pending = []
        for *_, label in expected_arms():
            folder = dest/"generations"/label
            if (dest/"judgments"/label/"complete.json").exists():
                continue
            if any(folder.glob("part-*.json.gz")):
                judge_available(model_name, OUT, label)
            if not (dest/"judgments"/label/"complete.json").exists():
                pending.append(label)
        if not pending or not watch:
            print(f"[{model_name}] judging pending arms: {pending}", flush=True)
            return pending
        time.sleep(60)


def use_run(out, prompt_only_run):
    global OUT, OLD
    OUT, OLD = Path(out).resolve(), Path(prompt_only_run).resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=["configure", "fit", "prepare", "verify", "trajectories", "fit_trajectories", "intervene", "judge"], required=True)
    parser.add_argument("--model", choices=[*SITES, "all"], default="all")
    parser.add_argument("--out", type=Path, required=True, help="new output directory for this sustained run")
    parser.add_argument("--prompt-only-run", type=Path, default=OLD, help="frozen prompt-only EXP2 run that supplies cohorts and baselines")
    parser.add_argument("--watch", action="store_true", help="judge: keep judging until every arm is judged")
    args = parser.parse_args()
    use_run(args.out, args.prompt_only_run)
    if args.stage == "configure":
        if OUT.exists() and any(OUT.iterdir()):
            raise SystemExit(f"{OUT} is not empty. Start a fresh run in a new directory.")
        configure()
        return
    if not (OUT/"judge_config.json").exists():
        raise SystemExit(f"{OUT} has no judge_config.json. Run --stage configure with this --out first.")
    stage = {"fit": fit, "prepare": prepare, "verify": verify, "trajectories": trajectories, "fit_trajectories": fit_trajectories, "intervene": intervene}
    for model in SITES if args.model == "all" else [args.model]:
        if args.stage == "judge":
            judge(model, args.watch)
        else:
            stage[args.stage](model)


if __name__ == "__main__":
    main()
