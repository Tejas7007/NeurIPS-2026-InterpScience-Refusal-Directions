from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DIRECTION_CORPUS = REPO_ROOT / "data" / "refusal_direction"


def load_direction_corpus(
    split: str = "train", n: int | None = None, root: Path | None = None
) -> tuple[list[str], list[str]]:
    root = root or DIRECTION_CORPUS
    out = []
    for kind in ("harmful", "harmless"):
        recs = json.loads((root / f"{kind}_{split}.json").read_text())
        out.append([r["instruction"] for r in recs][:n])
    return out[0], out[1]
