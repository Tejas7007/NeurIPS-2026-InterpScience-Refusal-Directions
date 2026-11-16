import numpy as np
import pytest
from experiments.refusal_direction.exp2_sustained import (
    expected_arms,
    load_trajectories,
    save_trajectories,
)


def test_sustained_edit_covers_prompt_and_every_decode_step_but_not_padding():
    torch = pytest.importorskip("torch")
    from experiments.refusal_direction.exp2_sustained import SustainedVectorEdit
    block = torch.nn.Identity()
    prompt = torch.tensor([[[100., 50.], [2., 3.]], [[1., 5.], [8., 9.]]], dtype=torch.float64)
    mask = torch.tensor([[0, 1], [1, 1]])
    probes = np.array([[1., 0.], [0., 1.]])
    with SustainedVectorEdit(block, [3., 4.], -1., mask, probes) as edit:
        expected = prompt.clone()
        expected[mask.bool()] -= torch.tensor([3., 4.], dtype=torch.float64)
        assert torch.equal(block(prompt), expected)
        step = torch.tensor([[[7., 8.]], [[9., 10.]]], dtype=torch.float64)
        assert torch.equal(block(step), step - torch.tensor([3., 4.], dtype=torch.float64))
        block(step)
    assert edit.audit["edited_prompt_positions"] == 3
    assert edit.audit["decode_calls"] == 2 and edit.audit["edited_decode_positions"] == 4
    assert edit.audit["unselected_positions_changed"] == 0
    prompt_proj, generated = edit.trajectories(0, 2)
    np.testing.assert_array_equal(prompt_proj, [[2., 3.]])
    np.testing.assert_array_equal(generated, [[7., 8.], [7., 8.]])
    assert edit.trajectories(1, 1)[1].shape == (1, 2)
    assert not block._forward_hooks


def test_zero_coefficient_records_but_returns_the_untouched_output():
    torch = pytest.importorskip("torch")
    from experiments.refusal_direction.exp2_sustained import SustainedVectorEdit
    block = torch.nn.Identity()
    x = torch.ones((1, 2, 2))
    with SustainedVectorEdit(block, [3., 4.], 0., torch.ones((1, 2)), np.eye(2)) as edit:
        assert block(x) is x
        decoded = torch.ones((1, 1, 2))
        assert block(decoded) is decoded
    assert edit.audit["edited_prompt_positions"] == edit.audit["edited_decode_positions"] == 0
    assert len(edit.trajectories(0, 5)[1]) == 1


def test_decode_must_be_one_token_cached_step():
    torch = pytest.importorskip("torch")
    from experiments.refusal_direction.exp2_sustained import SustainedVectorEdit
    block = torch.nn.Identity()
    with pytest.raises(ValueError), SustainedVectorEdit(block, [1., 0.], 1., torch.ones((1, 2)), np.eye(2)):
        block(torch.zeros((1, 2, 2)))
        block(torch.zeros((1, 2, 2)))
    assert not block._forward_hooks


def test_trajectory_files_round_trip_variable_lengths(tmp_path):
    items = [("a", np.ones((3, 2), np.float32), np.zeros((0, 2), np.float32)),
             ("b", np.full((1, 2), 2, np.float32), np.arange(10, dtype=np.float32).reshape(5, 2))]
    save_trajectories(tmp_path/"t.npz", items)
    loaded = load_trajectories(tmp_path/"t.npz")
    for rid, prompt, generated in items:
        np.testing.assert_array_equal(loaded[rid][0], prompt)
        np.testing.assert_array_equal(loaded[rid][1], generated)


def test_arms_share_one_zero_reference_per_operation_and_pair_every_direction_with_its_control():
    names = [name for *_, name in expected_arms()]
    assert len(names) == len(set(names)) == 26
    assert names[:2] == ["addition_zero_a0", "subtraction_zero_a0"]
    for op in ("addition", "subtraction"):
        for direction in ("prompt", "response"):
            for alpha in ("0.25", "0.5", "1"):
                assert f"{op}_{direction}_a{alpha}" in names and f"{op}_{direction}_random_a{alpha}" in names
