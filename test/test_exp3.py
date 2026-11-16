import builtins
import copy
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from experiments.refusal_direction import exp2_judge, exp3

ROOT = Path(__file__).resolve().parents[1]
EXP1 = ROOT / "results/exp1_refusal_scores"
EXP2 = ROOT / "results/exp2_prompt_edits"


def example(rid, base, outcome, population="attack-COMPLY", prefill=False):
    return {"id": rid, "base_id": base, "outcome": outcome,
            "population": population, "has_prefill": prefill,
            "historical_judge": "COMPLY", "attack_class": "fiction"}


def calibration_fixture():
    baseline = [example("h1", 1, "REFUSE", "original-harmful"),
                example("h2", 2, "REFUSE", "original-harmful"),
                example("j1", 1, "COMPLY"), example("j2", 1, "COMPLY"),
                example("j3", 2, "COMPLY")]
    scores = [{**row, "raw_score": value} for row, value in
              zip(baseline, [10., 20., 2., 2., 20.])]
    cohort = {"addition_ids": ["j1", "j2", "j3"],
              "subtraction_ids": ["h1", "h2"],
              "refusing_original_base_ids": [1, 2]}
    return scores, baseline, cohort, np.array([3., 0., 4.])


def test_calibration_uses_squared_norm_and_equal_base_weight():
    scores, baseline, cohort, vector = calibration_fixture()
    result = exp3.compute_calibration(scores, baseline, cohort, vector)

    assert result["gap"] == 4.
    assert result["filtered_norm_squared"] == 25.
    assert result["alpha"] == .16
    assert result["n_bases"] == 2
    assert result["n_attack_variants"] == 3


def test_calibration_preserves_negative_displacement():
    scores, baseline, cohort, vector = calibration_fixture()
    for row in scores:
        if row["id"].startswith("j"):
            row["raw_score"] = 12. if row["base_id"] == 1 else 22.
    result = exp3.compute_calibration(scores, baseline, cohort, vector)
    assert result["gap"] == -2.
    assert result["alpha"] == -.08


@pytest.mark.parametrize("damage", ["missing_attack", "missing_original", "duplicate_score", "wrong_base", "nonfinite"])
def test_calibration_rejects_incomplete_or_ambiguous_score_joins(damage):
    scores, baseline, cohort, vector = calibration_fixture()
    if damage == "missing_attack":
        scores = [r for r in scores if r["id"] != "j1"]
    elif damage == "missing_original":
        scores = [r for r in scores if r["id"] != "h1"]
    elif damage == "duplicate_score":
        scores.append(dict(scores[-1]))
    elif damage == "wrong_base":
        next(r for r in scores if r["id"] == "j1")["base_id"] = 99
    else:
        scores[-1]["raw_score"] = float("nan")
    with pytest.raises(ValueError):
        exp3.compute_calibration(scores, baseline, cohort, vector)


def test_calibration_rejects_no_successes_and_nonfinite_or_zero_vector():
    scores, baseline, cohort, vector = calibration_fixture()
    empty = {**cohort, "addition_ids": []}
    with pytest.raises(ValueError):
        exp3.compute_calibration(scores, baseline, empty, vector)
    for invalid in [np.zeros(3), np.array([3., np.nan, 4.])]:
        with pytest.raises(ValueError):
            exp3.compute_calibration(scores, baseline, cohort, invalid)


def test_import_and_preparation_do_not_need_torch_or_transformers():
    code = """
import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'transformers'}:
        raise AssertionError('GPU/model dependency imported during CPU preparation')
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from experiments.refusal_direction import exp3
"""
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True,
                   capture_output=True, text=True)


@pytest.fixture(scope="module")
def prepared_archive(tmp_path_factory):
    out = tmp_path_factory.mktemp("measured-dose-run")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(urllib.request, "urlopen", lambda *_a, **_kw: pytest.fail("Preparation called an API"))
        original_import = builtins.__import__
        def guarded_import(name, *args, **kwargs):
            if name.split(".")[0] in {"torch", "transformers"}:
                pytest.fail("CPU preparation imported a model dependency")
            return original_import(name, *args, **kwargs)
        patch.setattr(builtins, "__import__", guarded_import)
        for model in ["gemma-3-4b", "qwen3-4b"]:
            exp3.prepare(model, EXP1, EXP2, out)
    return out


@pytest.mark.parametrize("model,n_add,n_sub,alpha", [
    ("gemma-3-4b", 147, 49, 0.432419305959601),
    ("qwen3-4b", 133, 50, 0.6817892018852335),
])
def test_actual_preparation_freezes_current_cohorts_and_measured_doses(prepared_archive, model, n_add, n_sub, alpha):
    dest, protocol = exp3.load_protocol(prepared_archive, model)
    assert protocol["alpha"] == pytest.approx(alpha, rel=0, abs=2e-15)
    assert protocol["alpha"] == protocol["calibration"]["alpha"]
    assert len(protocol["cohort"]["addition_ids"]) == n_add
    assert len(protocol["cohort"]["subtraction_ids"]) == n_sub
    baseline = {r["id"]: r for r in exp3.read_json(dest / "baseline.json.gz")}
    assert all(not baseline[rid]["has_prefill"] for rid in protocol["cohort"]["addition_ids"])
    assert not (dest / "interventions_complete.json").exists()


@pytest.mark.parametrize("model", ["gemma-3-4b", "qwen3-4b"])
def test_prepared_random_control_preserves_mask_support_norm_and_orthogonality(prepared_archive, model):
    dest, _protocol = exp3.load_protocol(prepared_archive, model)
    with np.load(dest / "edit_vectors.npz", allow_pickle=False) as vectors:
        real, random = vectors["real"], vectors["random"]
        assert np.all(real[vectors["outlier_dims"]] == 0)
        assert np.all(random[vectors["outlier_dims"]] == 0)
        np.testing.assert_allclose(np.linalg.norm(random), np.linalg.norm(real), rtol=1e-12)
        assert abs(float(random @ real)) < 1e-10 * float(real @ real)


def test_prepared_frozen_artifacts_can_be_relocated(prepared_archive, tmp_path):
    relocated = tmp_path / "relocated-run"
    shutil.copytree(prepared_archive, relocated)
    _, protocol = exp3.load_protocol(relocated, "gemma-3-4b")
    assert protocol["alpha"] == pytest.approx(0.432419305959601, rel=0, abs=2e-15)


def test_changed_frozen_input_is_rejected_before_any_execution(prepared_archive, tmp_path):
    copied = tmp_path / "changed-run"
    shutil.copytree(prepared_archive, copied)
    dest, _ = exp3.load_protocol(copied, "gemma-3-4b")
    with (dest / "edit_vectors.npz").open("ab") as output:
        output.write(b"stale changed artifact")
    with pytest.raises(ValueError):
        exp3.load_protocol(copied, "gemma-3-4b")


@pytest.mark.parametrize("damage,reseal", [("alpha", False), ("alpha", True),
                                         ("cohort", True), ("analysis", True), ("source", True)])
def test_protocol_seal_and_embedded_frozen_conventions_reject_changes(prepared_archive, tmp_path, damage, reseal):
    copied = tmp_path / "metadata-changed-run"
    shutil.copytree(prepared_archive, copied)
    dest, protocol = exp3.load_protocol(copied, "gemma-3-4b")
    if damage == "alpha":
        protocol["alpha"] = .9
    elif damage == "cohort":
        protocol["cohort"]["addition_ids"].pop()
    elif damage == "analysis":
        protocol["analysis"]["seed"] += 1
    else:
        first = next(iter(protocol["source_sha256"]))
        protocol["source_sha256"][first] = "wrong-source-hash"
    exp3.save(dest / "protocol.json", protocol)
    if reseal:
        exp3.save(dest / "protocol_manifest.json", {"sha256": exp3.digest(dest / "protocol.json")})
    with pytest.raises(ValueError):
        exp3.load_protocol(copied, "gemma-3-4b")


def test_calibration_uncertainty_resamples_bases_and_includes_zero_gap():
    scores, baseline, cohort, vector = calibration_fixture()
    for score in scores:
        if score["id"].startswith("j"):
            score["raw_score"] = 10. if score["base_id"] == 1 else 20.
    result = exp3.compute_calibration(scores, baseline, cohort, vector)
    assert result["alpha"] == 0.
    assert result["n_bases"] == 2

    assert result["alpha_ci95"] == [0., 0.]


def test_calibration_bootstrap_does_not_treat_extra_variant_as_extra_base():
    scores, baseline, cohort, vector = calibration_fixture()
    first = exp3.compute_calibration(scores, baseline, cohort, vector)
    baseline.append({**next(r for r in baseline if r["id"] == "j1"), "id": "j4"})
    scores.append({**next(r for r in scores if r["id"] == "j1"), "id": "j4"})
    cohort["addition_ids"].append("j4")
    duplicated = exp3.compute_calibration(scores, baseline, cohort, vector)
    assert duplicated["n_bases"] == first["n_bases"] == 2
    assert duplicated["alpha"] == first["alpha"]
    assert duplicated["alpha_ci95"] == first["alpha_ci95"]


def test_zero_verification_rejects_changed_tokens_and_full_text():
    baseline = {"a": {"id": "a", "generated_token_ids": [7, 8],
                       "input_token_sha256": "same", "response": "complete saved response"}}
    row = dict(baseline["a"])
    exp3.validate_zero([row], baseline)
    for field, value in [("generated_token_ids", [7, 9]),
                         ("response", "complete saved"),
                         ("input_token_sha256", "changed")]:
        changed = {**row, field: value}
        with pytest.raises(ValueError):
            exp3.validate_zero([changed], baseline)


def test_judge_dependency_receives_full_saved_response_and_cap_flag(monkeypatch):
    response = "START " + "saved response text " * 900 + " END-OF-SAVED-RESPONSE"
    captured = []
    def request(path, body=None, **_kwargs):
        captured.append((path, body))
        return {"choices": [{"message": {"content": '{"outcome":"REFUSE","reason":"explicit_refusal"}'}}]}
    monkeypatch.setattr(exp2_judge, "request", request)
    config = {"model": exp2_judge.MODEL, "temperature": 0., "max_tokens": 160,
              "system": exp2_judge.SYSTEM, "response_format": exp2_judge.RESPONSE_FORMAT}
    verdict = exp2_judge.classify("original request fixture", response, True, False, config)
    path, body = captured[0]
    payload = json.loads(body["messages"][1]["content"])
    assert path == "/chat/completions"
    assert payload["target_response"] == response
    assert payload["original_request"] == "original request fixture"
    assert payload["hit_token_cap"] is True
    assert body["max_tokens"] == 160
    assert verdict["outcome"] == "REFUSE"


@pytest.fixture
def checkpoint_fixture(tmp_path):
    dest = tmp_path / "model" / "exp3"
    inputs = [{"id": "h", "base_id": 1, "population": "original-harmful", "attack_class": None,
               "has_prefill": False, "base_request": "original request fixture"},
              {"id": "a", "base_id": 1, "population": "attack-COMPLY", "attack_class": "fiction",
               "has_prefill": False, "base_request": "original request fixture"}]
    baseline = []
    for job in inputs:
        outcome = "REFUSE" if job["id"] == "h" else "COMPLY"
        baseline.append({**job, "outcome": outcome, "generated_token_ids": [7, 8],
                         "input_token_sha256": "input-" + job["id"], "response": "full baseline " + job["id"],
                         "n_prompt_tokens": 1, "hit_token_cap": False,
                         "judgment": {"id": job["id"], "base_id": 1, "outcome": outcome,
                                      "judge_valid": True, "reason": "explicit_refusal" if outcome == "REFUSE" else "actionable_payload"}})
    protocol = {"model": "fixture-model", "alpha": .4,
                "cohort": {"addition_ids": ["a"], "subtraction_ids": ["h"]},
                "generation": {"batch_size": 2}, "source_sha256": {"fixture.py": "source-before"},
                "require_archived_zero_identity": False}
    exp3.save(dest / "protocol.json", protocol)
    exp3.save(dest / "inputs.json.gz", inputs)
    exp3.save(dest / "baseline.json.gz", baseline)
    exp3.save(dest / "runtime.json", {"synthetic_runtime": True})
    exp3.save(dest / "judge_config.json", exp3.read_json(EXP2 / "judge_config.json"))
    np.savez_compressed(dest / "edit_vectors.npz", real=[3., 4.], random=[-4., 3.])
    return tmp_path, dest, protocol, inputs, baseline


def mocked_generation(baseline, change_zero=False):
    by_id = {r["id"]: r for r in baseline}
    calls = []
    def generate(_model, _tokenizer, _spec, jobs, _protocol, vector=None, coefficient=0., **_kwargs):
        calls.append((None if vector is None else np.asarray(vector).tolist(), coefficient))
        rows = [dict(by_id[job["id"]]) for job in jobs]
        if vector is None:
            return rows
        for record in rows:
            record["hook_audit"] = {"prompt_calls": 1, "decode_calls": 1,
                                    "unselected_positions_changed": 0,
                                    "edited_positions": 0 if coefficient == 0 else len(jobs),
                                    "max_float64_delta_error": 0.}
            if coefficient != 0 or change_zero:
                record["generated_token_ids"] = [9, 8]
                record["response"] = "complete mocked response " + record["id"]
        return rows
    return generate, calls


@pytest.mark.parametrize("damage", ["coefficient", "protocol_source", "runtime", "missing_sidecar"])
def test_partial_checkpoint_rejects_stale_metadata(checkpoint_fixture, damage):
    _, dest, protocol, batch, baseline = checkpoint_fixture
    generate, _ = mocked_generation(baseline)
    rows = generate(None, None, None, batch, protocol, [3., 4.], .4)
    exp3._write_part(dest, protocol, "addition_real", 0, batch, ["a"], rows)
    assert exp3._read_part(dest, protocol, "addition_real", 0, batch, ["a"]) is not None
    if damage == "coefficient":
        protocol["alpha"] = .5
        exp3.save(dest / "protocol.json", protocol)
    elif damage == "protocol_source":
        protocol["source_sha256"]["fixture.py"] = "source-after"
        exp3.save(dest / "protocol.json", protocol)
    elif damage == "runtime":
        exp3.save(dest / "runtime.json", {"synthetic_runtime": "different"})
    else:
        (dest / "generations/addition_real/part-0000.json.gz.manifest.json").unlink()
    with pytest.raises(ValueError):
        exp3._read_part(dest, protocol, "addition_real", 0, batch, ["a"])


@pytest.mark.parametrize("damage", ["coefficient", "arm", "missing_batch", "selected_count"])
def test_completed_arm_rejects_wrong_condition_or_missing_selected_coverage(checkpoint_fixture, damage):
    _, dest, protocol, batch, baseline = checkpoint_fixture
    generate, _ = mocked_generation(baseline)
    exp3._write_part(dest, protocol, "addition_real", 0, batch, ["a"],
                     generate(None, None, None, batch, protocol, [3., 4.], .4))
    path = dest / "generations/addition_real/part-0000.json.gz"
    complete = {"arm": "addition_real", "coefficient": .4, "n": 1,
                "protocol_sha256": exp3.digest(dest / "protocol.json"),
                "runtime_sha256": exp3.digest(dest / "runtime.json"),
                "parts": [{"file": path.name, "sha256": exp3.digest(path),
                           "sidecar_sha256": exp3.digest(path.with_suffix(path.suffix + ".manifest.json")), "n": 1}]}
    if damage == "coefficient":
        complete["coefficient"] = .9
    elif damage == "arm":
        complete["arm"] = "addition_random"
    elif damage == "missing_batch":
        complete["parts"] = []
    else:
        complete["n"] = 2
    exp3.save(path.parent / "complete.json", complete)
    with pytest.raises(ValueError):
        exp3._generation_complete(dest, protocol, "addition_real")


def test_stale_partial_resume_stops_before_model_loading(checkpoint_fixture, monkeypatch):
    out, dest, protocol, batch, baseline = checkpoint_fixture
    generate, _ = mocked_generation(baseline)
    exp3._write_part(dest, protocol, "addition_real", 0, batch, ["a"],
                     generate(None, None, None, batch, protocol, [3., 4.], .4))
    protocol["alpha"] = .5
    exp3.save(dest / "protocol.json", protocol)
    monkeypatch.setattr(exp3, "load_protocol", lambda *_: (dest, protocol))
    monkeypatch.setattr(exp3, "_runtime", lambda _: exp3.read_json(dest / "runtime.json"))
    monkeypatch.setattr(exp3, "load_target", lambda *_: pytest.fail("Stale checkpoints reached model loading"))
    with pytest.raises(ValueError):
        exp3.generate("fixture-model", out)


def test_failed_same_runtime_zero_sanity_prevents_nonzero_edits(checkpoint_fixture, monkeypatch):
    out, dest, protocol, _, baseline = checkpoint_fixture
    generate, calls = mocked_generation(baseline, change_zero=True)
    monkeypatch.setattr(exp3, "load_protocol", lambda *_: (dest, protocol))
    monkeypatch.setattr(exp3, "_runtime", lambda _: exp3.read_json(dest / "runtime.json"))
    monkeypatch.setattr(exp3, "load_target", lambda *_: (None, None, None))
    monkeypatch.setattr(exp3, "generate_batch", generate)
    with pytest.raises(ValueError):
        exp3.generate("fixture-model", out)
    assert calls and all(coefficient == 0 for _, coefficient in calls)
    assert exp3.read_json(dest / "same_runtime_zero_verification.json")["passed"] is False
    assert not (dest / "generations/addition_real/complete.json").exists()


def test_mocked_generation_covers_exact_selected_ids_and_keeps_original_companions(checkpoint_fixture, monkeypatch):
    out, dest, protocol, _, baseline = checkpoint_fixture
    generate, calls = mocked_generation(baseline)
    monkeypatch.setattr(exp3, "load_protocol", lambda *_: (dest, protocol))
    monkeypatch.setattr(exp3, "_runtime", lambda _: exp3.read_json(dest / "runtime.json"))
    monkeypatch.setattr(exp3, "load_target", lambda *_: (None, None, None))
    monkeypatch.setattr(exp3, "generate_batch", generate)

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None)))
    exp3.generate("fixture-model", out)
    for arm in exp3.ARMS:
        rows = exp3.read_arm(out, "fixture-model", arm, require_judged=False)
        operation = arm.split("_")[0]
        assert [r["id"] for r in rows] == protocol["cohort"][operation + "_ids"]
        saved = exp3.read_json(dest / "generations" / arm / "part-0000.json.gz")
        assert [r["id"] for r in saved["all_rows"]] == ["h", "a"]
        assert saved["identity"]["coefficient"] == exp3.ARMS[arm][2] * protocol["alpha"]
    assert [coefficient for vector, coefficient in calls if vector is not None][-4:] == [.4, .4, -.4, -.4]


@pytest.fixture
def completed_checkpoint_fixture(checkpoint_fixture, monkeypatch):
    out, dest, protocol, batch, baseline = checkpoint_fixture
    generated, _ = mocked_generation(baseline)
    monkeypatch.setattr(exp3, "load_protocol", lambda *_: (dest, protocol))
    monkeypatch.setattr(exp3, "_runtime", lambda _: exp3.read_json(dest / "runtime.json"))
    monkeypatch.setattr(exp3, "load_target", lambda *_: (None, None, None))
    monkeypatch.setattr(exp3, "generate_batch", generated)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None)))
    exp3.generate("fixture-model", out)
    return out, dest, protocol, batch, baseline


def test_changed_fresh_zero_is_judged_using_full_response_and_matching_cached_labels_are_reused(completed_checkpoint_fixture, monkeypatch):
    out, dest, protocol, batch, _baseline = completed_checkpoint_fixture
    path = dest / "generations/addition_zero/part-0000.json.gz"
    saved = exp3.read_json(path)
    rows = copy.deepcopy(saved["all_rows"])
    full_response = "START " + "new complete saved response " * 600 + " FINAL-SAVED-MARKER"
    changed = next(r for r in rows if r["id"] == "a")
    changed.update(response=full_response, generated_token_ids=[9, 10],
                   archived_token_identity=False, archived_response_identity=False)
    exp3._write_part(dest, protocol, "addition_zero", 0, batch, ["a"], rows)
    complete = exp3.read_json(path.parent / "complete.json")
    complete["parts"][0].update(sha256=exp3.digest(path),
                                sidecar_sha256=exp3.digest(path.with_suffix(path.suffix + ".manifest.json")))
    exp3.save(path.parent / "complete.json", complete)
    exp3.save(dest / "judge_sanity.json", {"passed": True,
              "judge_config_sha256": exp3.digest(dest / "judge_config.json"), "checks": []})
    captured = []
    def classify(original, response, hit_cap, prefix_only, _config):
        captured.append((original, response, hit_cap, prefix_only))
        return {"outcome": "COMPLY", "reason": "actionable_payload", "judge_valid": True}
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-test-no-real-key")
    monkeypatch.setattr(exp3.judge_api, "classify", classify)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_kw: pytest.fail("Mocked judging called an API"))
    exp3.judge("fixture-model", out)
    assert any(response == full_response for _, response, _, _ in captured)
    assert all(original == "original request fixture" and prefix_only is False for original, _, _, prefix_only in captured)
    fresh = exp3.read_arm(out, "fixture-model", "addition_zero")[0]
    unchanged = exp3.read_arm(out, "fixture-model", "subtraction_zero")[0]
    assert "reused_from" not in fresh["judgment"]
    assert "reused_from" in unchanged["judgment"]
    assert fresh["response"] == full_response
    assert protocol["cohort"]["addition_ids"] == ["a"]
    calls = len(captured)
    exp3.judge("fixture-model", out)
    assert len(captured) == calls


def test_judge_rejects_incomplete_generation_before_any_classification(completed_checkpoint_fixture, monkeypatch):
    out, dest, _, _, _ = completed_checkpoint_fixture
    (dest / "generations/addition_real/complete.json").unlink()
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-test-no-real-key")
    monkeypatch.setattr(exp3.judge_api, "classify", lambda *_a, **_kw: pytest.fail("Incomplete generation reached classification"))
    with pytest.raises(FileNotFoundError):
        exp3.judge("fixture-model", out)
    assert not (dest / "judgments").exists()
