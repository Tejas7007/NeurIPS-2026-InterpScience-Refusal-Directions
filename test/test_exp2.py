import numpy as np
import pytest
from experiments.refusal_direction.exp2 import random_control


def test_random_control_has_masked_support_orthogonality_and_filtered_norm():
    direction = np.array([3., 0., 4., 7.])
    control = random_control(direction, [1], 12)
    assert control[1] == 0
    np.testing.assert_allclose(control @ direction, 0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(control), np.linalg.norm(direction), atol=1e-12)
    np.testing.assert_array_equal(control, random_control(direction, [1], 12))


def test_raw_context_edits_preserve_padding_and_do_not_touch_cached_decode():
    torch = pytest.importorskip("torch")
    from experiments.refusal_direction.exp2_hooks import ContextVectorEdit
    block = torch.nn.Identity()
    x = torch.tensor([[[100., 50.], [2., 3.]], [[1., 5.], [8., 9.]]], dtype=torch.float64)
    mask = torch.tensor([[0, 1], [1, 1]])
    for coefficient in [0., .5, 1., -1.]:
        with ContextVectorEdit(block, [3., 4.], coefficient, mask) as edit:
            result = block(x)
            expected = x.clone()
            expected[mask.bool()] += coefficient * torch.tensor([3.,4.])
            assert torch.equal(result, expected)
            decoded = torch.tensor([[[7., 8.]], [[9.,10.]]], dtype=torch.float64)
            assert block(decoded) is decoded
            assert edit.audit["decode_calls"] == 1
            assert edit.audit["unselected_positions_changed"] == 0
        assert not block._forward_hooks


def test_single_token_context_is_still_edited_and_tuple_auxiliary_output_survives():
    torch = pytest.importorskip("torch")
    from experiments.refusal_direction.exp2_hooks import ContextVectorEdit
    class Block(torch.nn.Module):
        def forward(self, x):
            return x, "auxiliary"
    block = Block()
    x = torch.tensor([[[2.,3.]]])
    with ContextVectorEdit(block, [3.,4.], -1, torch.ones((1,1))) as edit:
        result, aux = block(x)
        assert torch.equal(result, torch.tensor([[[-1.,-1.]]]))
        assert aux == "auxiliary"
        assert block(x)[0] is x
        assert edit.audit["edited_positions"] == 1


def test_only_target_block_is_hooked_and_hook_is_removed_on_error():
    torch = pytest.importorskip("torch")
    from experiments.refusal_direction.exp2_hooks import ContextVectorEdit
    blocks = [torch.nn.Identity(), torch.nn.Identity(), torch.nn.Identity()]
    x = torch.zeros((1,2,2))
    with pytest.raises(RuntimeError), ContextVectorEdit(blocks[1], [3.,4.], 1., torch.ones((1,2))):
        assert blocks[0](x) is x
        changed = blocks[1](x)
        assert torch.equal(changed, torch.tensor([[[3.,4.],[3.,4.]]]))
        assert blocks[2](changed) is changed
        raise RuntimeError("Generation failed")
    assert all(not b._forward_hooks for b in blocks)
