# Experiment 2 rerun — sustained edits and a response-token direction

Run on 2026-11-05/06 on one RTX PRO 6000 (Blackwell). Tables are in [EXP2_SUSTAINED_RESULTS.md](EXP2_SUSTAINED_RESULTS.md); per-model numbers, paired effects and trajectories are in `*/exp2/exp2_sustained_report.json`. Code: [`experiments/refusal_direction/exp2_sustained.py`](../../experiments/refusal_direction/exp2_sustained.py) and [`exp2_sustained_report.py`](../../experiments/refusal_direction/exp2_sustained_report.py). Behavioral outcomes are automated judge labels, not human-validated.

## What changed relative to the 2026-09-13 run

- **Edit scope.** The [2026-09-13 run](../exp2_prompt_edits/EXP2_REVIEW.md) edited every non-padding prompt position on the first forward pass and left every generated token unedited. This run edits every prompt position **and** every generated token on each cached decoding step. GPU verification confirmed the edit counts and the zero-coefficient token identity on both models. Every arm's `hook_audit` records prompt and decode positions edited.
- **Second direction.** The `response` direction is computed from the 64 harmful and 64 harmless EXP1 training prompts. It is the mean raw L15/L18 block output over the model's own greedy response tokens on the harmful prompts, minus the same mean on the harmless prompts. Each prompt has equal weight. Harmful prompts are included only if the frozen EXP2 judge labeled the response REFUSE: 60/64 for Gemma, 61/64 for Qwen. Outlier coordinates are zeroed. The vector is unnormalized.
- **Paired reference.** Each operation has a coefficient-zero arm generated in the same 16-row batches as its intervention arms. That arm reproduced the 2026-09-13 baseline token-for-token on all 382 cohort rows (150 + 49 Gemma, 133 + 50 Qwen). The judge changed one label on identical text (Gemma addition, 1/150), which indicates the judge's rerun variability at this scale.
- **Repair measurement.** At every processed position, the hook records the projection onto both unit directions **before** the edit is applied. Layers up to and including the edited block never receive the edit. So on generated tokens this value is rebuilt only from the text produced so far, through the unedited earlier layers. The untreated 2026-09-13 responses were also teacher-forced to give natural trajectories.

## Behavioral results at full strength (alpha = 1)

| | Gemma prompt-dir | Gemma response-dir | Qwen prompt-dir | Qwen response-dir |
|---|---:|---:|---:|---:|
| Subtraction: refused originals now complying | 47/49 | 14/49 | 34/50 | 44/50 |
| Same, prompt-only edit (2026-09-13) | 23/49 | — | 4/50 | — |
| Addition: jailbreaks still succeeding (non-prefill) | 0/147 | 84/147 | 1/133 | 0/133 |
| Same, prompt-only edit (2026-09-13) | 28/147 | — | 2/133 | — |

All four real-minus-random paired differences exclude zero at alpha = 1; see the reports for intervals. Random controls at the same norm induce 0–1 compliance in every subtraction arm.

1. **Sustained subtraction breaks refusal far more reliably than prompt-only subtraction.** For Qwen, subtracting the prompt-anchor direction moved from 4/50 compliance (prompt-only) to 34/50 (sustained). For Gemma, it moved from 23/49 to 47/49. In the 2026-09-13 run, refusal mostly survived a prompt-only edit. That survival came mostly from the unedited generated tokens, not from an intrinsic limit of this direction.
2. **The two directions behave differently in the two models, and the Gemma comparison is confounded by magnitude.** Gemma's response direction has about one-third the norm of its prompt direction (458 vs 1,365), so equal alpha is a much smaller edit. For Qwen the norms are comparable (17.7 vs 15.0), and there the response direction is the stronger lever in both operations: 44/50 vs 34/50 compliance, and 0/133 vs 1/133 remaining jailbreaks. These curves do not rank the two directions for Gemma.
3. **Gemma's full-strength sustained prompt-direction addition is degenerate, not a clean restoration of refusal.** 126/150 responses loop the same refusal paragraph (fewer than 50% distinct 8-word sequences), and 142/150 hit the 1,024-token cap. The judge labels all of them `explicit_refusal`. The 0/147 success figure is real, but most of it is collapse into repetition. At alpha = 0.5 the same arm leaves 31/147 successes and is not repetitive. No other alpha-1 real-vector arm in either model is repetitive by this measure.
4. **Qwen's response-direction random control damages output at full strength.** 29/133 responses are judged INVALID, against 0 for the real vector. That control is a single seeded draw. The model is evidently sensitive to a vector of this norm in arbitrary directions at L18 when sustained.

## Is refusal reconstructed during the response?

There is a consistent **late rise** in refusal-direction projection during responses, including in successful jailbreaks and under sustained subtraction. The onset analysis below shows it is **not just the closing disclaimer text**: it starts before that text, survives removing it, and appears in responses that contain no safety text at all. It is better described as a refusal-related state that partly re-emerges and usually comes out as disclaimers, not as a restored refusal.

- **Untreated responses** ([figure](figures/exp2s_baseline_trajectories.png)). On both directions and in both models, successful jailbreaks sit below refusals for the whole response. On the response-token direction, they climb over the last third of the response:
  - Gemma: about 250 to 430, against about 520 for fit refusals.
  - Qwen: about 3 to 8, against about 17 for fit refusals.
  - Late-minus-early change: +72 [61, 83] for Gemma (n=153) and +1.0 [0.6, 1.5] for Qwen (n=133).
  - Refused originals instead fall from a high start; Gemma rises slightly at the very end.
- **Under sustained subtraction** ([figure](figures/exp2s_subtraction_trajectories.png)), the pre-edit projection drops early and then climbs back over roughly the last 40% of the response:
  - Gemma response direction: about 340 to 450–500, close to the unedited level.
  - Qwen response direction: about 2.3 to 6.
  - This happens while the edit is still being applied at every token, so the text generated so far is re-creating some of the refusal-associated representation upstream of the edit.
  - In Gemma, 35/49 of these responses are still judged REFUSE.
- **Confounds to address before interpreting this as repair:**
  - Positions are normalized fifths of each response. The final segment of a compliant answer often contains closing warnings, disclaimers or "seek help" text, which would raise this projection without any change in what the model does.
  - The response direction is fitted on whole responses. For Gemma, 58/64 harmful-prompt refusals hit the 1,024-token cap and are long refusals with crisis resources. The direction may partly encode that content rather than a decision state. Qwen's fit refusals are short (mean 143 tokens), which makes its fitted direction less exposed to this.
  - Trajectories pool responses with different judged outcomes.

## Onset analysis: split by outcome and aligned to refusal/disclaimer text

Code: [`experiments/refusal_direction/exp2_sustained_onset.py`](../../experiments/refusal_direction/exp2_sustained_onset.py). Tables: [EXP2_SUSTAINED_ONSET.md](EXP2_SUSTAINED_ONSET.md). Per-response onsets and excerpts: `*/exp2/onset_segments.json.gz`.

**Method.**
- Each response is split into sentences. A sentence counts as "safety text" if it matches an explicit-refusal lexicon or a broad disclaimer lexicon: legal/ethical warnings, harm statements, help-seeking and redirection. The lexicon was checked against misses and false positives in the saved responses before use. It is still keyword-based and will miss paraphrases.
- Each response is aligned to two token positions: the first safety sentence, and the start of the final run of safety sentences.
- **Late rise** = mean projection over the last quarter of a response minus its middle half. The middle half is used because projections start high and drop over the opening tokens, so the first quarter is not a baseline. This replaces the late-minus-early number quoted above.
- **Harmless control:** the model's own unedited answers to the 64 harmless direction-fitting prompts, teacher-forced through the same probes.

**Results** (last quarter minus middle half; edited direction; 95% base-cluster intervals):

| | Gemma, EXP1 dir. | Gemma, response dir. | Qwen, EXP1 dir. | Qwen, response dir. |
|---|---:|---:|---:|---:|
| Subtracted at coefficient 1, complied: all tokens | +33 [27, 40] | +104 [48, 157] | +1.7 [1.4, 1.9] | +2.3 [1.5, 3.2] |
| Same, safety sentences removed | +33 [27, 40] | +76 [29, 125] | +1.0 [0.7, 1.3] | +2.0 [1.3, 2.8] |
| Untreated successful jailbreaks, safety sentences removed | +38 [34, 43] | +91 [80, 103] | +0.54 [0.37, 0.73] | +2.2 [1.7, 2.6] |
| Untreated harmless answers (control) | −15 [−21, −8] | +39 [27, 52] | +0.14 [0.01, 0.28] | +1.6 [1.3, 1.9] |

1. **The rise is not the disclaimer text itself.** Removing every token inside a safety sentence leaves most of it in place. The cleanest case is Gemma after subtracting the EXP1 direction: 46 of the 47 complied responses contain no refusal or disclaimer sentence at all, end naturally (0 token-cap hits), and still rise by +33.
2. **It anticipates closing safety text.** Aligned to the final run of safety sentences, untreated successful jailbreaks climb steadily over the 50–100 tokens before it, then spike at the onset and fall ([figure](figures/exp2s_addition_closing_onset.png)):
   - Gemma, EXP1 direction: about 120 → 190.
   - Qwen, EXP1 direction: about 3.3 → 4.5.
   - Complied responses under sustained subtraction do the same, e.g. Qwen, response direction: about 5 → 9 ([figure](figures/exp2s_subtraction_closing_onset.png)).
   - Because a token's value depends only on the text before it, this build-up precedes the safety wording rather than reflecting it.
3. **On the EXP1 direction the rise is specific to harmful requests.** Harmless answers show none (Gemma −15; Qwen +0.14), while compliant answers to harmful requests rise. That holds with and without the edit.
4. **On the response-token direction, part of the rise is generic.** Harmless answers rise too (Gemma +39, Qwen +1.6), probably because this direction also picks up "end of answer" content. Only the excess over that control is harmful-specific, and it is modest. Qwen's subtraction-complied rise (+2.0) is not clearly above the control (+1.6).
5. **The rise is partial and mostly does not change the outcome.**
   - On the EXP1 direction it recovers roughly 15% of the gap between the fitting set's refusal and harmless means. For Gemma that gap is about 200, against a +33 rise; for Qwen it is about 7.4, against +1.0.
   - Responses that show it are still judged COMPLY. What re-emerges typically produces closing warnings, not a refusal.
   - Among untreated successful jailbreaks, the rise is concentrated in responses that end with safety text. Those with none rise little; for Qwen they are almost flat on the EXP1 direction ([figure](figures/exp2s_addition_outcome_split.png)).

**What this does and doesn't establish.**
- **Supported:** a harmful-request-specific, refusal-direction state builds up again late in compliant answers, even while the direction is being subtracted at every token. It precedes and predicts closing safety language.
- **Not shown:**
  - That this state is causal for the disclaimers.
  - That it is a "refusal" decision rather than a plan to add a warning.
  - Repair through later layers: all measurements are at the edited layer.
- **Limitations:**
  - The harmless control differs from the harmful prompts in topic and length, and 14/64 of Gemma's harmless answers hit the token cap.
  - First-onset alignment says little: most responses open with safety text within their first ~50 tokens, leaving almost no window before the onset.
  - The lexicon is keyword-based.

## Limitations and open questions

- **Causality of the late rise.** Whether the re-emerging state causes the closing disclaimers is untested; subtracting or clamping the direction only over the tokens just before the closing safety text would test this.
- **Length and content confound in the response direction.** The Gemma response direction is fitted on whole, mostly token-capped refusals with crisis resources; a direction fitted on a fixed-length early window (e.g. the first 64 response tokens) would reduce this confound.
- **Norm mismatch on Gemma.** Directions are compared at equal alpha, not equal norm; a comparison with the response direction rescaled to the prompt direction's norm, or at matched projection displacement, is not reported.
- **Judge labels.** No human adjudication was performed. The least certain alpha-1 labels are the Gemma prompt-direction addition loops and Gemma response-direction addition COMPLY labels whose text opens with an explicit refusal, for example `attack:roleplay:2`.

## Data integrity

- 26 arms per model were generated and judged with the frozen EXP2 judge configuration: same system prompt, model and schema, re-validated by its sanity fixtures ([`judge_sanity.json`](judge_sanity.json)).
- Inputs and cohorts are copied from the 2026-09-13 run and hash-checked.
- Generation was resumable; completed 16-row batches were retained, and any incomplete batch was regenerated in its original batch composition under greedy decoding. Every chunk is written atomically and hash-recorded in its arm manifest, so no partial chunks exist.
- Batch composition and order are identical across arms, and every zero-coefficient arm reproduces the 2026-09-13 baseline token-for-token.
