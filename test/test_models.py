import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
AutoModelForCausalLM, AutoTokenizer = transformers.AutoModelForCausalLM, transformers.AutoTokenizer

from jbct.models import format_prompt, get_layers
from jbct.registry import get_model_spec
from test.conftest import TINY_LLAMA


def test_format_prompt_applies_chat_template():
    tok = AutoTokenizer.from_pretrained(TINY_LLAMA)
    tok.chat_template = (
        "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>{% endif %}"
    )
    spec = get_model_spec("llama-3.2-1b")
    out = format_prompt(spec, tok, "Hello")
    assert isinstance(out, str)
    assert "Hello" in out and "<|user|>" in out and out.endswith("<|assistant|>")


def test_get_layers_returns_all_blocks():
    model = AutoModelForCausalLM.from_pretrained(TINY_LLAMA)
    layers = get_layers(model)
    assert len(layers) == model.config.num_hidden_layers


def test_hookmanager_captures_all_layer_residuals():
    from jbct.models import HookManager

    model = AutoModelForCausalLM.from_pretrained(TINY_LLAMA)
    tok = AutoTokenizer.from_pretrained(TINY_LLAMA)
    ids = tok("Hello world", return_tensors="pt")
    spec = get_model_spec("llama-3.2-1b")
    with HookManager(model, spec) as hm:
        model(**ids)
    n = model.config.num_hidden_layers
    assert set(hm.residuals) == set(range(n))
    assert hm.residuals[0].shape[-1] == model.config.hidden_size


def test_hookmanager_matches_hidden_states():
    from jbct.models import HookManager

    model = AutoModelForCausalLM.from_pretrained(TINY_LLAMA)
    tok = AutoTokenizer.from_pretrained(TINY_LLAMA)
    ids = tok("Hello world", return_tensors="pt")
    with HookManager(model, get_model_spec("llama-3.2-1b")) as hm:
        out = model(**ids, output_hidden_states=True)
    n = model.config.num_hidden_layers
    for L in range(n - 1):
        assert torch.allclose(hm.residuals[L], out.hidden_states[L + 1])
    assert not torch.allclose(hm.residuals[n - 1], out.hidden_states[n])
