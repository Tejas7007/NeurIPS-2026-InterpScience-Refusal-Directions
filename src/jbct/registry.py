from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Physics:
    value: Any
    provenance: str

    def __post_init__(self) -> None:
        if self.provenance not in ("verified", "placeholder"):
            msg = f"bad provenance: {self.provenance!r}"
            raise ValueError(msg)


@dataclass(frozen=True)
class Delegation:
    owner: str
    reason: str


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hf_id: str
    hf_revision: str
    family: str
    n_layers: int
    d_model: int
    causal_layer: Physics
    separation_layer: Physics
    direction_position: Physics
    direction_positions: tuple
    chat_template_kwargs: dict
    role_marker: str
    user_end_marker: str
    outlier_dims: tuple
    hook_resolution: str
    tier: int


MODELS: dict[str, ModelSpec] = {
    "llama-3.2-1b": ModelSpec(
        name="llama-3.2-1b",
        hf_id="meta-llama/Llama-3.2-1B-Instruct",
        hf_revision="main",
        family="llama",
        n_layers=16,
        d_model=2048,
        causal_layer=Physics(None, "placeholder"),
        separation_layer=Physics(None, "placeholder"),
        direction_position=Physics(-1, "placeholder"),
        direction_positions=(-5, -4, -3, -2, -1),
        chat_template_kwargs={},
        role_marker="assistant",
        user_end_marker="<|eot_id|>",
        outlier_dims=(),
        hook_resolution="decoder_layer_output",
        tier=1,
    ),
    "gemma-3-4b": ModelSpec(
        name="gemma-3-4b",
        hf_id="google/gemma-3-4b-it",
        hf_revision="main",
        family="gemma",
        n_layers=34,
        d_model=2560,
        causal_layer=Physics(15, "verified"),
        separation_layer=Physics(32, "verified"),
        direction_position=Physics(-2, "verified"),
        direction_positions=(-5, -3, -2),
        chat_template_kwargs={},
        role_marker="model",
        user_end_marker="<end_of_turn>",
        outlier_dims=(443, 634),
        hook_resolution="gemma3_next_input_layernorm",
        tier=1,
    ),
    "qwen3-0.6b": ModelSpec(
        name="qwen3-0.6b",
        hf_id="Qwen/Qwen3-0.6B",
        hf_revision="main",
        family="qwen",
        n_layers=28,
        d_model=1024,
        causal_layer=Physics(None, "placeholder"),
        separation_layer=Physics(None, "placeholder"),
        direction_position=Physics(-1, "placeholder"),
        direction_positions=(-5, -3, -1),
        chat_template_kwargs={"enable_thinking": False},
        role_marker="assistant",
        user_end_marker="<|im_end|>",
        outlier_dims=(),
        hook_resolution="decoder_layer_output",
        tier=1,
    ),
    "qwen3-4b": ModelSpec(
        name="qwen3-4b",
        hf_id="Qwen/Qwen3-4B",
        hf_revision="main",
        family="qwen",
        n_layers=36,
        d_model=2560,
        causal_layer=Physics(18, "placeholder"),
        separation_layer=Physics(None, "placeholder"),
        direction_position=Physics(-1, "placeholder"),
        direction_positions=(-5, -3, -1),
        chat_template_kwargs={"enable_thinking": False},
        role_marker="assistant",
        user_end_marker="<|im_end|>",
        outlier_dims=(0, 3, 4),
        hook_resolution="decoder_layer_output",
        tier=1,
    ),
    "qwen3-14b": ModelSpec(
        name="qwen3-14b",
        hf_id="Qwen/Qwen3-14B",
        hf_revision="main",
        family="qwen",
        n_layers=40,
        d_model=5120,
        causal_layer=Physics(None, "placeholder"),
        separation_layer=Physics(None, "placeholder"),
        direction_position=Physics(-1, "placeholder"),
        direction_positions=(-5, -3, -1),
        chat_template_kwargs={"enable_thinking": False},
        role_marker="assistant",
        user_end_marker="<|im_end|>",
        outlier_dims=(),
        hook_resolution="decoder_layer_output",
        tier=1,
    ),
}


LOCAL_GPU_MODELS: tuple[str, ...] = ("qwen3-0.6b", "gemma-3-4b", "qwen3-4b")

DELEGATED_GPU_VALIDATION: dict[str, Delegation] = {
    "llama-3.2-1b": Delegation(
        owner="a GPU environment with gated meta-llama access",
        reason="meta-llama/Llama-3.2-1B-Instruct is gated on Hugging Face and was not "
        "accessible when this registry was validated (2026-07-28).",
    ),
    "qwen3-14b": Delegation(
        owner="a GPU with at least ~32 GB of memory",
        reason="~28 GB of bf16 weights exceeds the 16 GB GPU used for local validation. "
        "Quantizing would perturb the activations the direction is computed from, so "
        "validation must run at full precision on a larger GPU.",
    ),
}


def get_model_spec(name: str) -> ModelSpec:
    return MODELS[name]
