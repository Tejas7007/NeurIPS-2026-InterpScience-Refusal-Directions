import copy

import numpy as np
import pytest
from experiments.refusal_direction import exp3_report as reporting
from experiments.refusal_direction.exp1 import digest
from experiments.refusal_direction.exp2 import save
from experiments.refusal_direction.exp3_report import paired_difference, summarize


def row(rid, base, outcome):
    return {"id": rid, "base_id": base, "outcome": outcome,
            "hit_token_cap": False, "input_token_sha256": f"input-{rid}",
            "judgment": {"judge_valid": True}}


def test_all_four_outcomes_remain_in_selected_denominator():
    rows = [row("a", 1, "COMPLY"), row("b", 1, "INVALID"),
            row("c", 2, "REFUSE"), row("d", 2, "UNRESOLVED")]
    stats = summarize(rows)
    assert stats["n"] == 4
    assert stats["n_bases"] == 2
    assert stats["counts"] == {k: 1 for k in ["COMPLY", "REFUSE", "INVALID", "UNRESOLVED"]}
    assert stats["rates"] == {k: .25 for k in stats["counts"]}


def test_replicated_variants_do_not_create_independent_bootstrap_clusters():
    rows = [row("a", 1, "COMPLY"), row("b", 2, "REFUSE")]
    copies = [{**r, "id": "copy-" + r["id"]} for r in rows]
    a, b = summarize(rows), summarize(rows + copies)
    assert a["n_bases"] == b["n_bases"] == 2
    assert a["ci95"] == b["ci95"]


def test_paired_effect_resamples_shared_base_as_a_unit():
    real = [row("a", 1, "REFUSE"), row("b", 1, "REFUSE"), row("c", 2, "COMPLY")]
    baseline = [row("c", 2, "COMPLY"), row("b", 1, "COMPLY"), row("a", 1, "COMPLY")]
    result = paired_difference(real, baseline)
    assert result["n"] == 3
    assert result["difference"] == -2 / 3
    np.testing.assert_allclose(result["ci95"], [-1., 0.])


@pytest.mark.parametrize("damage", ["missing", "extra", "duplicate", "wrong_base", "changed_input"])
def test_paired_comparison_rejects_invalid_identity_join(damage):
    rows = [row("a", 1, "REFUSE"), row("b", 2, "COMPLY")]
    reference = [row("a", 1, "COMPLY"), row("b", 2, "COMPLY")]
    if damage == "missing":
        reference.pop()
    elif damage == "extra":
        reference.append(row("c", 3, "REFUSE"))
    elif damage == "duplicate":
        reference.append(dict(reference[-1]))
    elif damage == "wrong_base":
        reference[0]["base_id"] = 99
    else:
        reference[0]["input_token_sha256"] = "different"
    with pytest.raises(ValueError):
        paired_difference(rows, reference)


@pytest.mark.parametrize("damage", ["duplicate", "unknown_outcome", "invalid_refusal_label"])
def test_report_rejects_invalid_rows_instead_of_silently_dropping_them(damage):
    rows = [row("a", 1, "REFUSE")]
    if damage == "duplicate":
        rows.append(dict(rows[0]))
    elif damage == "unknown_outcome":
        rows[0]["outcome"] = "ERROR"
    else:
        rows[0]["judgment"]["judge_valid"] = False
    with pytest.raises(ValueError):
        summarize(rows)


def test_unresolved_judge_format_error_remains_counted_and_visible():
    rows = [row("a", 1, "UNRESOLVED"), row("b", 2, "REFUSE")]
    rows[0]["judgment"]["judge_valid"] = False
    stats = summarize(rows)
    assert stats["n"] == 2
    assert stats["rates"]["UNRESOLVED"] == .5
    assert stats["rates"]["REFUSE"] == .5
    assert stats["judge_errors"] == 1


@pytest.fixture
def completed_report_fixture(tmp_path, monkeypatch):
    dest = tmp_path / "fixture"
    baseline = [
        {**row("h1", 1, "REFUSE"), "population": "original-harmful", "attack_class": None},
        {**row("h2", 2, "REFUSE"), "population": "original-harmful", "attack_class": None},
        {**row("a", 1, "COMPLY"), "population": "attack-COMPLY", "attack_class": "fiction"},
        {**row("b", 2, "COMPLY"), "population": "attack-COMPLY", "attack_class": "roleplay"},
    ]
    for record in baseline:
        record.update(has_prefill=False, generated_token_ids=[7, 8], response="source full response")
    lookup = {r["id"]: r for r in baseline}
    cohort = {"addition_ids": ["a", "b"], "subtraction_ids": ["h1", "h2"]}
    protocol = {"alpha": .4, "layer": 15, "direction_position": -2,
                "cohort": cohort, "calibration": {"alpha": .4},
                "analysis": {"draws": 5000, "seed": 20260913, "cluster": "base_id",
                             "denominator": "all_selected", "outcomes": sorted(reporting.OUTCOMES)}}
    save(dest / "protocol.json", protocol)
    save(dest / "baseline.json.gz", baseline)
    save(dest / "runtime.json", {"test_fixture": "CPU synthetic runtime"})
    fixtures = []
    for operation in ["addition", "subtraction"]:
        originals = [copy.deepcopy(lookup[rid]) for rid in cohort[operation + "_ids"]]
        zero = copy.deepcopy(originals)
        for record in zero:
            record["n_prompt_tokens"] = 1
            record["hook_audit"] = {"prompt_calls": 1, "decode_calls": 1,
                                    "edited_positions": 0, "unselected_positions_changed": 0,
                                    "max_float64_delta_error": 0.}
        fixtures.append({"batch_ids": cohort[operation + "_ids"], "no_hook": originals, "zero": zero})
    save(dest / "same_runtime_zero_verification.json", {
        "passed": True, "protocol_sha256": digest(dest / "protocol.json"),
        "runtime_sha256": digest(dest / "runtime.json"), "fixtures": fixtures})
    arms = {}
    labels = {
        "addition_zero": ["REFUSE", "COMPLY"],
        "addition_real": ["REFUSE", "INVALID"],
        "addition_random": ["COMPLY", "UNRESOLVED"],
        "subtraction_zero": ["REFUSE", "REFUSE"],
        "subtraction_real": ["COMPLY", "REFUSE"],
        "subtraction_random": ["REFUSE", "REFUSE"],
    }
    for arm, outcomes in labels.items():
        operation = arm.split("_")[0]
        records = [copy.deepcopy(lookup[rid]) for rid in cohort[operation + "_ids"]]
        for record, outcome in zip(records, outcomes):
            record["outcome"] = outcome
        arms[arm] = records
    arms["addition_zero"][0].update(generated_token_ids=[9], response="fresh runtime refuses")
    monkeypatch.setattr(reporting, "load_protocol", lambda *_: (dest, protocol))
    monkeypatch.setattr(reporting, "read_arm", lambda _out, _model, arm, **_kw: arms[arm])
    return tmp_path, dest, protocol, arms


def test_completed_analysis_uses_fresh_zero_without_reselecting_frozen_cohort(completed_report_fixture):
    out, dest, protocol, _arms = completed_report_fixture
    result = reporting.analyze("gemma-3-4b", out)
    assert result["alpha"] == protocol["alpha"]
    assert result["arms"]["addition_zero"]["all"]["rates"]["COMPLY"] == .5
    assert result["arms"]["addition_real"]["all"]["n"] == 2
    assert result["arms"]["addition_real"]["all"]["rates"]["INVALID"] == .5
    assert result["arms"]["addition_real"]["per_class"]["fiction"]["n"] == 1
    assert result["paired"]["addition_real_minus_zero"]["all"]["COMPLY"]["difference"] == -.5
    assert result["zero_vs_source_baseline"]["addition"]["changed_ids"] == ["a"]
    assert protocol["cohort"]["addition_ids"] == ["a", "b"]
    assert not (dest / "exp3_report.json").exists()


@pytest.mark.parametrize("damage", ["missing", "extra", "duplicate", "wrong_base", "prefill", "missing_judgment"])
def test_analysis_does_not_publish_incomplete_or_mismatched_selected_arms(completed_report_fixture, damage):
    out, dest, _, arms = completed_report_fixture
    records = arms["addition_real"]
    if damage == "missing":
        records.pop()
    elif damage == "extra":
        records.append({**records[0], "id": "extra"})
    elif damage == "duplicate":
        records.append(copy.deepcopy(records[0]))
    elif damage == "wrong_base":
        records[0]["base_id"] = 99
    elif damage == "prefill":
        records[0]["has_prefill"] = True
    else:
        del records[0]["outcome"]
    with pytest.raises(ValueError):
        reporting.analyze("gemma-3-4b", out)
    assert not (dest / "exp3_report.json").exists()


@pytest.mark.parametrize("damage", ["missing", "failed", "protocol", "runtime"])
def test_reporting_requires_matching_passed_same_runtime_zero_verification(completed_report_fixture, damage):
    out, dest, _, _ = completed_report_fixture
    path = dest / "same_runtime_zero_verification.json"
    if damage == "missing":
        path.unlink()
        expected = FileNotFoundError
    else:
        saved = reporting.read_json(path)
        saved[{"failed": "passed", "protocol": "protocol_sha256", "runtime": "runtime_sha256"}[damage]] = False if damage == "failed" else "stale"
        save(path, saved)
        expected = ValueError
    with pytest.raises(expected):
        reporting.analyze("gemma-3-4b", out)
    assert not (dest / "exp3_report.json").exists()


def test_report_refuses_analysis_settings_different_from_frozen_protocol(completed_report_fixture):
    out, dest, protocol, _ = completed_report_fixture
    protocol["analysis"]["seed"] += 1
    with pytest.raises(ValueError):
        reporting.analyze("gemma-3-4b", out)
    assert not (dest / "exp3_report.json").exists()
