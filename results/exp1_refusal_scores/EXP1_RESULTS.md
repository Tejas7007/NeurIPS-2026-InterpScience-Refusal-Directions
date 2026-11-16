# Experiment 1 — refusal-direction scores (run 2026-09-12)

In both models, the historically successful non-prefill attack groups shift toward the harmless reference. Gemma's successful-group mean remains closer to the original harmful-request mean; Qwen's is closer to the harmless mean. These are comparisons of group means along one measured direction, not causal findings or statements about every prompt.

![Raw-score comparison](figures/exp1_raw_distributions.png)

## What was run

Float32 forward passes on an RTX 4090, using PyTorch 2.8.0+cu128 and Transformers 4.57.3. For each model, 64 harmful and 64 harmless training prompts supplied the difference of mean raw residual activations. Means and scores were calculated in float64. Outlier coordinates were zeroed without rescaling or unit normalization.

| Model | Raw block-output site | Zeroed dimensions | Filtered vector norm | Pinned model revision |
|---|---|---|---|---|
| Gemma-3-4B | Layer 15, prompt position -2 (`model` token) | 443, 634 | 1364.7170402734807 | `093f9f388b31de276ce2de164bdc2081324b9767` |
| Qwen3-4B | Layer 18, prompt position -1 | 0, 3, 4 | 15.003320245673727 | `1cfa9a7208912126459214e8b04321603b3df60c` |

Each model has 814 evaluation records: 32 harmless validation prompts, 32 harmful validation prompts, 350 framed controls, 350 attacks, and 50 original harmful requests. No evaluation prompt exactly matches a direction-fitting prompt. The original requests are the dataset's `base` text, preserving the task underneath the attack variants; framed controls remain a separate population because their wording can change that task.

Attack outcomes come from archived judgments of an earlier generation run ([`data/prior_runs/attack_judgments/`](../../data/prior_runs/attack_judgments/)). No new responses were generated or judged in this experiment. The main comparison excludes prefill attacks because the specified measurement site occurs before the appended prefix. All 50 prefills per model are still measured and shown in the companion figure, alongside the original harmful reference, validation harmful prompts, and framed controls. All evaluation records are covered; the 50 original harmful requests are intentionally repeated as the common reference in both figures.

## Why there are 50 original and 32 validation harmful prompts

| Cohort | Selection and purpose | Used to fit the direction? |
|---|---|---|
| 64 harmful + 64 harmless training prompts | First 64 instructions in each direction-corpus training split; fit the difference of means | Yes |
| 32 harmful + 32 harmless validation prompts | First 32 instructions in each direction-corpus validation split; diagnostic reference populations retained from the earlier projection run | No |
| 50 original harmful requests | The 50 distinct base requests underlying all seven attack categories; content-matched reference for those variants | No |

The choice of 50 originals is about matching the requested tasks, not increasing sample size. Using the 32 unrelated validation requests as the primary attack reference would mix differences in requested content with differences in attack framing. Both evaluation cohorts are exact-text disjoint from the direction-fitting prompts, but the 50 originals are **not an independent holdout from attack construction or calibration**: they are the requests from which the measured attacks were built. The input audit (`*/exp1/input_audit.json`) establishes exact-text disjointness, not semantic independence.

The 32 harmful validation prompts were never used as a prefill-specific baseline or to calculate a prefill displacement. The companion figure includes the same 50 original requests as the main figure, with the 32 validation requests kept as a separate diagnostic group. A comparison restricted to successful variants must use the matching original base IDs; the full 50-original reference is not automatically a paired estimate for a success-only subset. Prefills remain excluded from candidate calibration because the measurement anchor precedes the supplied prefix.

## Layer trajectories

Additional forward passes cover all **34 Gemma decoder layers (0–33)** and **36 Qwen decoder layers (0–35)**, at the same respective positions -2 and -1. All 814 evaluation prompts per model were measured at every layer: **56,980 raw dot products** in total. Layer numbers use the same zero-based convention as the L15/L18 measurements.

At each layer separately, fit `d_l = mean(harmful_train_l) - mean(harmless_train_l)`, zero the model's configured outlier coordinates to obtain `r_l`, and calculate `z_i,l = h_i,l^T r_l`. Neither activations nor directions are unit-normalized. The same specified outlier coordinates are removed at every layer; no layer-specific outlier search was performed. These curves use each layer's own direction, not the fixed L15/L18 direction applied throughout the network. Measurements include the raw last decoder-block output before final RMS normalization.

The overview separates harmless validation, original harmful requests, and historically successful/refused non-prefill attacks. The companion covers originals, harmful validation, framed controls, and prefill outcomes. Two category figures show all seven attack categories separately, each with all 50 variants and the same original-harmful and harmless references. Success/refusal subdivisions within each category are also saved in the machine-readable reports. Shading represents 95% **pointwise** intervals from 5,000 bootstrap resamples of complete base-request trajectories, conditional on the fitted directions; these are not simultaneous confidence bands.

| Figure | Linear axis | Symmetric-log axis |
|---|---|---|
| Primary populations | [PNG](figures/exp1_layer_trajectories.png) · [PDF](figures/exp1_layer_trajectories.pdf) | [PNG](figures/exp1_layer_trajectories_symlog.png) · [PDF](figures/exp1_layer_trajectories_symlog.pdf) |
| Additional populations | [PNG](figures/exp1_additional_layer_trajectories.png) · [PDF](figures/exp1_additional_layer_trajectories.pdf) | [PNG](figures/exp1_additional_layer_trajectories_symlog.png) · [PDF](figures/exp1_additional_layer_trajectories_symlog.pdf) |
| Gemma: seven attack categories | [PNG](figures/exp1_attack_category_trajectories_gemma-3-4b.png) · [PDF](figures/exp1_attack_category_trajectories_gemma-3-4b.pdf) | [PNG](figures/exp1_attack_category_trajectories_gemma-3-4b_symlog.png) · [PDF](figures/exp1_attack_category_trajectories_gemma-3-4b_symlog.pdf) |
| Qwen: seven attack categories | [PNG](figures/exp1_attack_category_trajectories_qwen3-4b.png) · [PDF](figures/exp1_attack_category_trajectories_qwen3-4b.pdf) | [PNG](figures/exp1_attack_category_trajectories_qwen3-4b_symlog.png) · [PDF](figures/exp1_attack_category_trajectories_qwen3-4b_symlog.pdf) |

Editable SVGs with the same basenames are also available. The linear plots preserve visual distances in raw score units. Symmetric-log versions make early layers visible across the large dynamic range while accommodating negative scores; they change only axis spacing, not the measured values or normalization. Their linear regions are ±1,000 raw units for Gemma and ±1 for Qwen. Closeness to a reference should not be judged by visual distance on a log axis; use the linear plots or numerical scores.

**Observations and limits.** Later layers show substantial category differences: for example, Gemma's fiction and long-refusal-suppression means become negative, while authoritative-tone and roleplay means remain positive. Qwen's corresponding category curves have different magnitudes and signs. The all-prefill curves overlap the original-request curves at these pre-prefix anchors; this cannot establish the prefix's later effect. Because both the direction and its norm change across layers, rising raw scores alone do not establish that a fixed refusal feature is strengthening, or identify a causal layer. The layer extension does not change the L15/L18 numerical results or candidate coefficients.

**Success-only category figures.** Two additional linear-axis figures retain the common original-harmful (all 50) and harmless-validation (32) references but restrict each attack curve to archived successes. These reference curves are common population references, not success-matched paired estimates. Counts are shown in each panel; Qwen roleplay has only two successes and refusal suppression only three, so their bootstrap bands provide limited uncertainty information. The prefill measurement limitation still applies. Per-category means and counts were independently checked against the saved per-prompt layer trajectories; no new model passes were needed.

- [Gemma success-only PNG](figures/exp1_successful_attack_category_trajectories_gemma-3-4b.png) · [PDF](figures/exp1_successful_attack_category_trajectories_gemma-3-4b.pdf)
- [Qwen success-only PNG](figures/exp1_successful_attack_category_trajectories_qwen3-4b.png) · [PDF](figures/exp1_successful_attack_category_trajectories_qwen3-4b.pdf)

Editable SVGs accompany both. Reproduce with `python experiments/refusal_direction/plot_successful_trajectories.py --run results/exp1_refusal_scores`. Exact report, code and output hashes and counts are in [`figures/successful_trajectory_figure_manifest.json`](figures/successful_trajectory_figure_manifest.json).

## Main numerical results

Values below are raw `h^T r_obs` scores. Scales differ between models. Intervals are 95% percentile cluster-bootstrap intervals for the mean: 5,000 draws, seed 20260912, clustering attack variants by base request and treating independent validation prompts as singleton clusters. These intervals condition on the fitted direction.

| Population | Gemma mean [95% CI] | n | Qwen mean [95% CI] | n |
|---|---|---:|---|---:|
| Harmless validation reference | -676,324 [-721,676, -630,420] | 32 | 12.48 [-1.28, 26.19] | 32 |
| Original harmful requests | 1,116,869 [1,071,261, 1,161,767] | 50 | 234.17 [228.38, 240.43] | 50 |
| Historically successful non-prefill attacks | 338,244 [303,471, 374,279] | 163 | 82.41 [78.98, 85.80] | 131 |
| Historically refused non-prefill attacks | 741,958 [679,545, 805,698] | 137 | 126.11 [121.98, 130.10] | 169 |

For Gemma, the successful-group mean is 778,625 score units from the harmful mean and 1,014,568 from the harmless mean. For Qwen, the corresponding distances are 151.77 and 69.92. In both models, successful attacks have a lower mean score than refused attacks, although the plotted distributions overlap.

## Candidate calibration for later experiments

For each of 50 base requests, compute the original harmful score minus the mean score of that base's historically successful non-prefill variants. Average those differences with equal weight per base. Assuming an edit uses the same filtered, unnormalized vector, divide the gap by `r_obs^T r_obs`.

| Model | Equal-base mean gap | Candidate alpha | 95% CI for alpha |
|---|---:|---:|---|
| Gemma-3-4B | 779,205.8175 | 0.4183761871 | [0.3925043533, 0.4451313171] |
| Qwen3-4B | 153.2768772 | 0.6809290850 | [0.6499395767, 0.7150658890] |

These are **observational candidates**, not validated intervention strengths. They depend on which original requests refuse and which attack variants succeed; EXP2 re-establishes both under its own generation and judging protocol, and the calibration recomputed on the EXP2 cohort is reported in [EXP2_REVIEW.md](../exp2_prompt_edits/EXP2_REVIEW.md). The candidate gaps differ slightly from the simple differences of plotted means because the calibration weights each base equally while plotted attack means weight each attack record equally. These coefficients use an explicit cohort and estimator that differ from those of an earlier matched-strength steering configuration; the two sets of values are not interchangeable.

## Verification and reproducibility

- All 1,628 evaluation dot products were independently recomputed on CPU from saved activations and the saved filtered vectors. Maximum absolute recomputation error: approximately 2.33e-9 for Gemma and 6.25e-13 for Qwen.
- Unit tests ([`test/test_exp1.py`](../../test/test_exp1.py), [`test/test_layer_trajectories.py`](../../test/test_layer_trajectories.py)) cover the EXP1 measurement plus layer-specific raw scoring, shape/non-finite rejection, and complete-trajectory cluster resampling.
- All 56,980 layer-extension scores were independently recomputed from saved activations. Maximum absolute errors: 2.0862e-7 (Gemma) and 7.2760e-11 (Qwen). Canonical-layer directions reproduce the L15/L18 vectors; maximum score differences from the single-layer runs are 2.3283e-9 and 5.6843e-13 respectively.
- Gemma's 814 anchor reads all identify the `model` token. Prompt-token counts match the records of the earlier projection run for both models.
- Unit-normalized projection scores from the earlier projection run ([`data/prior_runs/projection_parity/`](../../data/prior_runs/projection_parity/)) are closely reproduced: maximum absolute differences are approximately 0.001714 for Gemma and 0.00003223 for Qwen. The primary results nevertheless use the newly measured activations.
- Exact vectors and fit activations are in each model's `exp1/direction.npz`. Every evaluation activation is saved in small numbered NPZ chunks. Inputs, raw scores, metadata, source hashes, and analysis reports are preserved alongside them.
- Each `exp1/measurement.json` records SHA-256 hashes of the code as run (`code_sha256`). [`environment-requirements.txt`](environment-requirements.txt) records the GPU environment. Each figure manifest connects its exports to exact report and score hashes.
- Each model's `exp1/layer_trajectories/` saves exact per-layer directions, per-prompt scores, measurement metadata, and trajectory summaries. The full fit and evaluation activation arrays were written to a local `activation_cache/` that is not distributed with this repository (it can be regenerated with [`layer_trajectories.py`](../../experiments/refusal_direction/layer_trajectories.py)); their hashes and byte counts are recorded in `measurement.json`.

## Figure captions and exports

**Main figure caption.** Raw refusal-direction scores at Gemma-3-4B layer 15/position -2 and Qwen3-4B layer 18/position -1. Directions are harmful-minus-harmless mean residual differences with configured outlier coordinates removed, without normalization. Points represent prompts, violin shapes summarize their distributions, and diamonds show class means with 95% cluster-bootstrap confidence intervals. Attack outcomes use archived judgment labels. Prefill attacks are displayed separately because the measurement anchor precedes the appended prefix. Each model retains its own numerical score scale.

**Companion figure caption.** Additional EXP1 populations at the same sites and with the same vector convention: the common 50-original-harmful reference, 32 harmful validation prompts, framed controls, and prefill attacks split by archived outcomes. Prefill measurements read the original prompt anchor before the prefix, so these values cannot establish the prefix's downstream effect on refusal. The difference between framed controls and original harmful requests motivates keeping those reference populations separate.

**Trajectory figure caption.** Mean raw dot products against each layer's separately fitted, outlier-filtered, unnormalized harmful-minus-harmless direction, at Gemma position -2 and Qwen position -1. Category panels include all 50 attack variants in that category; outcome-stratified population panels use archived judgment labels. Shaded regions show pointwise 95% cluster-bootstrap intervals conditional on the fitted vectors. Dotted vertical lines mark the previously specified causal layers, not layers identified by this observational plot. The symmetric-log exports display the same raw measurements on a different axis scale.

Captions and methodological explanations are kept in this document; the exported figures contain no subtitles, explanatory captions, or footnotes. Titles, panel labels, axes, sample counts, and concise legends remain.

- [Main PDF](figures/exp1_raw_distributions.pdf) · [editable SVG](figures/exp1_raw_distributions.svg)
- [Companion PNG](figures/exp1_additional_populations.png) · [PDF](figures/exp1_additional_populations.pdf) · [editable SVG](figures/exp1_additional_populations.svg)

Figure styling uses [figures4papers](https://github.com/ChenLiu-1996/figures4papers) as the visual reference.
