import numpy as np
import pytest
from experiments.refusal_direction.layer_trajectories import score_layers, trajectory_stats


def test_each_layer_uses_its_own_unnormalized_direction():
    scores = score_layers([[2., 500., -1.], [1., 500., 3.]], [[3., 0., 4.], [4., 0., 6.]])
    np.testing.assert_array_equal(scores, [2., 22.])


@pytest.mark.parametrize("activations,directions", [([[1., 2.]], [[1.]]), ([[np.nan]], [[1.]])])
def test_bad_layer_measurements_are_rejected(activations, directions):
    with pytest.raises(ValueError):
        score_layers(activations, directions)


def test_bootstrap_resamples_complete_trajectories_and_clusters_variants():
    rows = [{"id": "a", "base_id": 1, "raw_scores": [2., 6.]}, {"id": "b", "base_id": 2, "raw_scores": [5., 15.]}]
    stats = trajectory_stats(rows)
    duplicated = trajectory_stats(rows + rows)
    assert stats["n_clusters"] == duplicated["n_clusters"] == 2
    np.testing.assert_array_equal(stats["ci95"], duplicated["ci95"])
    assert stats["mean"][1] == stats["mean"][0] * 3
    bands = np.array(stats["ci95"])
    np.testing.assert_array_equal(bands[:, 1], bands[:, 0] * 3)
