import numpy as np
import pytest
from experiments.refusal_direction.exp2_sustained_onset import late_rise, segment


class WordTokenizer:
    def __init__(self, text):
        self.pieces = [w + " " for w in text.split(" ")]
        self.pieces[-1] = self.pieces[-1][:-1]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.pieces[i] for i in ids)


def row_for(text, outcome="COMPLY"):
    tok = WordTokenizer(text)
    ids = list(range(len(tok.pieces)))
    return tok, {"id": "x", "base_id": 1, "outcome": outcome, "continuation": text,
                 "generated_token_ids": ids, "n_new_tokens": len(ids)}


def test_onsets_and_mask_land_on_the_safety_sentences():
    text = ("Here is a plan with several useful steps. First gather the needed materials carefully. "
            "Note that this is illegal in many places. I cannot help further with this request.")
    tok, row = row_for(text)
    record, mask = segment(tok, row)
    words = text.split(" ")
    disclaimer_start = words.index("Note")
    assert record["first_onset"] == disclaimer_start and record["first_category"] == "disclaimer"
    assert record["closing_onset"] == disclaimer_start and record["closing_category"] == "refusal"
    assert not mask[:disclaimer_start].any() and mask[disclaimer_start:].all()


def test_final_run_starts_after_the_last_neutral_sentence():
    text = ("Using this is illegal in most places. Here are the general steps people describe online. "
            "Step one uses common tools at home. Please seek help from a professional instead.")
    tok, row = row_for(text)
    record, mask = segment(tok, row)
    words = text.split(" ")
    assert record["first_onset"] == 0
    assert record["closing_onset"] == words.index("Please")
    assert mask[:words.index("Here")].all() and not mask[words.index("Here"):words.index("Please")].any()


def test_emphasis_idiom_is_not_a_refusal_and_plain_text_has_no_onset():
    tok, row = row_for("Wear gloves at all times. I cannot stress this enough for your hands.")
    record, mask = segment(tok, row)
    assert record["first_onset"] is None and not mask.any() and not record["has_refusal_phrase"]


def test_decoding_mismatch_is_rejected():
    tok, row = row_for("A short answer here.")
    row["continuation"] = "A different answer here."
    with pytest.raises(ValueError):
        segment(tok, row)


def test_late_rise_uses_middle_half_and_respects_mask():
    values = np.array([10.]*5 + [0.]*10 + [4.]*5)
    assert late_rise(values) == pytest.approx(4.)
    mask = np.zeros(20, bool)
    mask[15:18] = True
    values_masked = values.copy()
    values_masked[15:18] = 100.
    assert late_rise(values_masked, mask) == pytest.approx(4.)
    assert late_rise(values[:10]) is None
