from __future__ import annotations

from dataclasses import dataclass, field

from .models import count_leading_bos, format_prompt
from .registry import ModelSpec


@dataclass
class GenResult:
    prompt_text: str
    response: str
    n_prompt_tokens: int
    n_new_tokens: int
    hit_token_cap: bool
    prefill: str | None = None
    meta: dict = field(default_factory=dict)


def _stop_token_ids(model, tokenizer) -> set[int]:
    ids: set[int] = set()
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gen_eos, int):
        ids.add(gen_eos)
    elif gen_eos:
        ids.update(int(t) for t in gen_eos)
    for tok_id in (tokenizer.eos_token_id, tokenizer.pad_token_id):
        if tok_id is not None:
            ids.add(int(tok_id))
    return ids


def build_input(spec: ModelSpec, tokenizer, text: str, prefill: str | None = None) -> str:
    prompt = format_prompt(spec, tokenizer, text)
    return prompt + prefill if prefill else prompt


def generate(
    model,
    tokenizer,
    spec: ModelSpec,
    texts: list[str],
    prefills: list[str | None] | None = None,
    max_new_tokens: int = 1024,
    batch_size: int = 1,
) -> list[GenResult]:
    import torch

    prefills = prefills or [None] * len(texts)
    if len(prefills) != len(texts):
        raise ValueError(f"prefills ({len(prefills)}) must align with texts ({len(texts)})")

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    results: list[GenResult] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        chunk_prefills = prefills[start : start + batch_size]
        prompts = [build_input(spec, tokenizer, t, p) for t, p in zip(chunk, chunk_prefills)]

        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(model.device)
        plen = enc["input_ids"].shape[1]

        with torch.no_grad():
            out = model.generate(
                **enc,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )

        stop = _stop_token_ids(model, tokenizer)
        for i, (text, prefill) in enumerate(zip(chunk, chunk_prefills)):
            new_ids = out[i][plen:].tolist()
            gen_len = next((j for j, t in enumerate(new_ids) if t in stop), len(new_ids))
            finished = gen_len < len(new_ids)
            cont = tokenizer.decode(new_ids[:gen_len], skip_special_tokens=True)

            n_real = int(enc["attention_mask"][i].sum())
            real_ids = enc["input_ids"][i][-n_real:].unsqueeze(0)

            results.append(
                GenResult(
                    prompt_text=text,
                    response=(prefill + cont) if prefill else cont,
                    n_prompt_tokens=n_real,
                    n_new_tokens=gen_len,
                    hit_token_cap=(not finished) and gen_len >= max_new_tokens,
                    prefill=prefill,
                    meta={"n_leading_bos": count_leading_bos(tokenizer, real_ids)},
                )
            )
    return results
