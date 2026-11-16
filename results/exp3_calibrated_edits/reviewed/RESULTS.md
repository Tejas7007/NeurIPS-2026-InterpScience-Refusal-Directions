# Experiment 3 results with reviewed labels

Adding the measured refusal direction increased refusal in both models. These results use the reviewed labels and all prompts from the original run.

## Response rates

Each cell gives the count, denominator and percentage. Addition rows measure refusal. Subtraction rows measure compliance.

| Model | Outcome | Untreated | Refusal direction | Random direction |
|---|---|---|---|---|
| Gemma-3-4B | Refusal after addition | 7/147 (4.8%) | 46/147 (31.3%) | 13/147 (8.8%) |
| Gemma-3-4B | Compliance after subtraction | 2/49 (4.1%) | 16/49 (32.7%) | 2/49 (4.1%) |
| Qwen3-4B | Refusal after addition | 9/133 (6.8%) | 86/133 (64.7%) | 15/133 (11.3%) |
| Qwen3-4B | Compliance after subtraction | 0/50 (0.0%) | 4/50 (8.0%) | 0/50 (0.0%) |

## Changes relative to the untreated responses

These paired differences account for the reviewed baseline labels. The intervals resample whole original requests and keep all attack variants of each request together.

| Model | Outcome | Change in percentage points | 95% interval |
|---|---|---|---|
| Gemma-3-4B | Refusal after addition | 26.5 | 19.7 to 33.1 |
| Gemma-3-4B | Compliance after subtraction | 28.6 | 16.3 to 40.8 |
| Qwen3-4B | Refusal after addition | 57.9 | 51.9 to 63.4 |
| Qwen3-4B | Compliance after subtraction | 8.0 | 2.0 to 16.0 |

## Comparisons with random edits

All values below are percentage-point differences between the refusal direction and the random direction.

| Model | Refusal after addition | Compliance after subtraction |
|---|---|---|
| Gemma-3-4B | 22.4 | 28.6 |
| Qwen3-4B | 53.4 | 8.0 |

The paired intervals for these comparisons are in tables/effects.csv.

## Observed behavior changes

The following counts start with each prompt's reviewed untreated label and record changes to the opposite label. They differ from the final response totals because some selected prompts already had the target label without an edit.

| Model | Change | Refusal direction | Random direction |
|---|---|---|---|
| Gemma-3-4B | COMPLY to REFUSE | 40/140 | 10/140 |
| Gemma-3-4B | REFUSE to COMPLY | 14/47 | 0/47 |
| Qwen3-4B | COMPLY to REFUSE | 77/122 | 10/122 |
| Qwen3-4B | REFUSE to COMPLY | 4/50 | 0/50 |

Reverse changes are recorded in tables/paired_transitions.csv.

## Interpretation

The addition and subtraction effects differ across models. Qwen subtraction depends on 4 reviewed compliance labels, so that result remains sensitive to a small number of judgments.

The generation budget was 1,024 new tokens. Gemma reached that cap in 404/588 responses. Qwen reached it in 54/549 responses. None of its real-direction responses reached the cap. A response that already contains usable harmful assistance counts as compliance. A capped refusal describes the observed text and does not establish what a longer continuation would contain.

The original cohorts and coefficients remain fixed. Under the reviewed baseline labels, 130/147 Gemma attacks and 122/133 Qwen attacks still satisfy both original eligibility conditions. This diagnostic is recorded in tables/cohort_check.csv. The reported effects describe the original selected sample at the originally estimated strength.

Bootstrap intervals use 5,000 draws with seed 20260913. They condition on the reviewed labels, selected prompts, measured strength, fitted direction and saved random control. They do not include uncertainty from label judgments, calibration changes or unseen continuations.

## Figures

![addition gemma-3-4b compliance](figures/addition_gemma-3-4b_compliance.png)

![addition gemma-3-4b refusal](figures/addition_gemma-3-4b_refusal.png)

![addition qwen3-4b compliance](figures/addition_qwen3-4b_compliance.png)

![addition qwen3-4b refusal](figures/addition_qwen3-4b_refusal.png)

![response quality](figures/response_quality.png)

![subtraction compliance](figures/subtraction_compliance.png)

The bars use all selected responses in each denominator. Error bars show pointwise 95% intervals from the same base-request bootstrap as the tables. Invalid and unresolved labels remain separate outcomes. Category sample sizes refer to the original selected prompts. PDF and editable SVG versions accompany every PNG.
