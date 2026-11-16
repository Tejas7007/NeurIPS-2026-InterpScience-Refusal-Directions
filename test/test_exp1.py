import numpy as np
import pytest
from experiments.refusal_direction.exp1 import (
    build_inputs,
    calibration,
    mask_direction,
    mean_ci,
    raw_scores,
)


def test_outlier_mask_preserves_nonunit_magnitude_and_original():
    original = np.array([3., 100., 4.])
    filtered = mask_direction(original, [1])
    np.testing.assert_array_equal(filtered, [3., 0., 4.])
    np.testing.assert_array_equal(original, [3., 100., 4.])
    assert np.linalg.norm(filtered) == 5
    assert raw_scores([[2., 500., -1.]], filtered)[0] == 2


@pytest.mark.parametrize("dims", [[3], [-1], [1, 1], [0, 1, 2]])
def test_invalid_or_empty_directions_fail(dims):
    with pytest.raises(ValueError):
        mask_direction([3., 100., 4.], dims)


def test_scores_reject_nonfinite_or_wrong_shape():
    with pytest.raises(ValueError):
        raw_scores([[1., np.nan]], [1., 1.])
    with pytest.raises(ValueError):
        raw_scores([[1., 2.]], [1.])


def row(rid, bid, score, population="attack-COMPLY", prefill=False):
    return {"id": rid, "base_id": bid, "raw_score": score, "population": population, "has_prefill": prefill}


def test_calibration_weights_bases_and_excludes_prefills():
    rows = [row("harm1", 1, 10, "original-harmful"), row("harm2", 2, 20, "original-harmful"),
            row("j1", 1, 2), row("j2", 1, 2), row("j3", 2, 20), row("prefill", 2, -999, prefill=True)]
    result = calibration(rows, 25)
    assert result["gap"] == 4
    assert result["alpha"] == .16
    assert result["n_bases"] == 2
    assert result["n_attack_variants"] == 3


def test_negative_natural_displacement_is_not_flipped():
    result = calibration([row("h", 1, 1, "original-harmful"), row("j", 1, 3)], 4)
    assert result["alpha"] == -.5


def test_duplicate_variants_do_not_create_independent_clusters():
    first = [row("a", 1, 2), row("b", 2, 5)]
    repeated = first + [row("a2", 1, 2), row("b2", 2, 5)]
    a, b = mean_ci(first), mean_ci(repeated)
    assert a["n_clusters"] == b["n_clusters"] == 2
    assert a["ci95"] == b["ci95"]


@pytest.mark.parametrize("model", ["gemma-3-4b", "qwen3-4b"])
def test_archived_inputs_join_once_and_include_original_requests(model):
    rows, _ = build_inputs(model)
    assert len(rows) == len({r["id"] for r in rows}) == 814
    assert sum("legacy_unit_score" in r for r in rows) == 764
    assert sum(r["population"] == "original-harmful" for r in rows) == 50
    assert sum(r["prefill"] is not None for r in rows) == 50
