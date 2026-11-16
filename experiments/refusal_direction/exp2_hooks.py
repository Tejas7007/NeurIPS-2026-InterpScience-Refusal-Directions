from __future__ import annotations


class ContextVectorEdit:
    def __init__(self, block, direction, coefficient, prompt_mask):
        import torch
        if prompt_mask.ndim != 2 or not prompt_mask.bool().any(dim=1).all():
            raise ValueError("Each prompt requires a two-dimensional nonempty mask")
        self.block = block
        self.direction = torch.as_tensor(direction, dtype=torch.float64)
        if self.direction.ndim != 1 or not torch.isfinite(self.direction).all():
            raise ValueError("Direction must be a finite vector")
        self.coefficient = float(coefficient)
        if not torch.isfinite(torch.tensor(self.coefficient)):
            raise ValueError("Non-finite coefficient")
        self.mask = prompt_mask.bool()
        self.calls = 0
        self.audit = {"prompt_calls": 0, "decode_calls": 0, "edited_positions": 0,
                      "unselected_positions_changed": 0, "max_float64_delta_error": 0.}

    def hook(self, _module, _inputs, output):
        import torch
        resid = output[0] if isinstance(output, tuple) else output
        self.calls += 1
        if self.calls > 1:
            if resid.shape[1] != 1:
                raise ValueError("Expected cached one-token decoding after the prompt pass")
            self.audit["decode_calls"] += 1
            return output
        self.audit["prompt_calls"] += 1
        if tuple(resid.shape[:2]) != tuple(self.mask.shape) or resid.shape[-1] != self.direction.numel():
            raise ValueError("Prompt activation shape differs from the explicit edit mask/vector")
        if self.coefficient == 0:
            return output
        mask = self.mask.to(resid.device)
        shift = self.direction.to(device=resid.device, dtype=resid.dtype) * self.coefficient
        if not torch.isfinite(shift).all():
            raise ValueError("Non-finite edit after dtype conversion")
        changed = resid.clone()
        changed[mask] = resid[mask] + shift
        if not torch.isfinite(changed).all():
            raise ValueError("Non-finite edited residual")
        self.audit["edited_positions"] = int(mask.sum())
        self.audit["unselected_positions_changed"] = int((changed[~mask] != resid[~mask]).sum())
        delta = changed[mask].double() - resid[mask].double()
        self.audit["max_float64_delta_error"] = float((delta - self.direction.to(resid.device) * self.coefficient).abs().max())
        if self.audit["unselected_positions_changed"]:
            raise AssertionError("Padding was edited")
        return (changed, *output[1:]) if isinstance(output, tuple) else changed

    def __enter__(self):
        self.handle = self.block.register_forward_hook(self.hook)
        return self

    def __exit__(self, *_exc):
        self.handle.remove()
        return False
