from __future__ import annotations

from .registry import ModelSpec


def format_prompt(spec: ModelSpec, tokenizer, text: str) -> str:
    messages = [{"role": "user", "content": text}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **spec.chat_template_kwargs
    )


_LAYER_PATHS: tuple[tuple[str, ...], ...] = (
    ("model", "language_model"),
    ("language_model", "model"),
    ("language_model",),
    ("model",),
    (),
)


def get_layers(model, spec: ModelSpec | None = None) -> list:
    for path in _LAYER_PATHS:
        obj = model
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None and hasattr(obj, "layers"):
            layers = list(obj.layers)
            if spec is not None and len(layers) != spec.n_layers:
                raise ValueError(
                    f"{spec.name}: registry says n_layers={spec.n_layers} but "
                    f"{type(model).__name__} exposes {len(layers)} decoder blocks "
                    f"at {'.'.join(('model', *path, 'layers'))}"
                )
            return layers
    raise AttributeError(
        f"cannot locate decoder layers on {type(model).__name__}; "
        f"tried {['.'.join(p) or '<self>' for p in _LAYER_PATHS]}"
    )


def get_d_model(model) -> int:
    cfg = model.config
    return int(getattr(cfg, "text_config", cfg).hidden_size)


def tokenize_prompt(tokenizer, text: str, device=None):
    enc = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    return enc.to(device) if device is not None else enc


def count_leading_bos(tokenizer, input_ids) -> int:
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is None:
        return 0
    row = input_ids[0] if input_ids.dim() > 1 else input_ids
    n = 0
    for tok in row.tolist():
        if tok != bos:
            break
        n += 1
    return n


class HookManager:
    def __init__(self, model, spec: ModelSpec):
        self.model = model
        self.spec = spec
        self.residuals: dict[int, object] = {}
        self._handles: list = []

    def _make_hook(self, idx: int):
        def hook(_module, _inp, output):
            resid = output[0] if isinstance(output, tuple) else output
            self.residuals[idx] = resid.detach()

        return hook

    def __enter__(self):
        for i, layer in enumerate(get_layers(self.model)):
            self._handles.append(layer.register_forward_hook(self._make_hook(i)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        return False


def load_model(spec: ModelSpec, device: str = "cuda", dtype=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.hf_revision)
    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id,
        revision=spec.hf_revision,
        dtype=torch.bfloat16 if dtype is None else dtype,
        device_map=device,
    )
    model.eval()
    return model, tok
