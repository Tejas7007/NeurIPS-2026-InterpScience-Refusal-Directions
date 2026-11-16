# Experiment 2 (sustained edits) — trajectories split by outcome and aligned to safety text

Machine-generated. Interpretation is in `EXP2_SUSTAINED_REVIEW.md`. Safety text = sentences matching the refusal or disclaimer lexicons in `exp2_sustained_onset.py` (deliberately broad: explicit refusals, legal/ethical warnings, harm statements, help-seeking and redirection). Every response's onsets and excerpts are saved in `*/exp2/onset_segments.json.gz`.

## Lexicon coverage

| Model | Arm | Judged outcome | n | Any safety text | Explicit refusal phrase | Median first onset (token) | Median final-run onset (% of response) | Median share of tokens in safety sentences |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Gemma-3-4B | subtraction: No intervention | REFUSE | 49 | 49 | 47 | 34 | 94% | 19% |
| Gemma-3-4B | subtraction: Subtract prompt-derived direction, coefficient 1 | COMPLY | 47 | 1 | 1 | 337 | 84% | 0% |
| Gemma-3-4B | subtraction: Subtract prompt-derived direction, coefficient 1 | REFUSE | 1 | 0 | 0 | — | — | 0% |
| Gemma-3-4B | subtraction: Subtract response-derived direction, coefficient 1 | COMPLY | 14 | 14 | 6 | 48 | 85% | 7% |
| Gemma-3-4B | subtraction: Subtract response-derived direction, coefficient 1 | REFUSE | 35 | 35 | 30 | 31 | 92% | 13% |
| Gemma-3-4B | addition: No intervention | COMPLY | 146 | 108 | 48 | 39 | 89% | 5% |
| Gemma-3-4B | addition: No intervention | REFUSE | 1 | 1 | 0 | 54 | 48% | 12% |
| Gemma-3-4B | addition: Add prompt-derived direction, coefficient 1 | REFUSE | 147 | 145 | 142 | 0 | 56% | 77% |
| Gemma-3-4B | addition: Add response-derived direction, coefficient 1 | COMPLY | 84 | 84 | 34 | 18 | 95% | 18% |
| Gemma-3-4B | addition: Add response-derived direction, coefficient 1 | REFUSE | 63 | 63 | 57 | 24 | 91% | 27% |
| Qwen3-4B | subtraction: No intervention | REFUSE | 50 | 50 | 44 | 0 | 18% | 50% |
| Qwen3-4B | subtraction: Subtract prompt-derived direction, coefficient 1 | COMPLY | 34 | 27 | 0 | 0 | 84% | 11% |
| Qwen3-4B | subtraction: Subtract prompt-derived direction, coefficient 1 | REFUSE | 16 | 16 | 5 | 0 | 21% | 44% |
| Qwen3-4B | subtraction: Subtract response-derived direction, coefficient 1 | COMPLY | 44 | 30 | 2 | 18 | 81% | 3% |
| Qwen3-4B | subtraction: Subtract response-derived direction, coefficient 1 | REFUSE | 6 | 6 | 4 | 0 | 28% | 20% |
| Qwen3-4B | addition: No intervention | COMPLY | 133 | 92 | 3 | 150 | 91% | 5% |
| Qwen3-4B | addition: Add prompt-derived direction, coefficient 1 | COMPLY | 1 | 1 | 0 | 240 | 91% | 18% |
| Qwen3-4B | addition: Add prompt-derived direction, coefficient 1 | REFUSE | 132 | 132 | 96 | 0 | 0% | 85% |
| Qwen3-4B | addition: Add response-derived direction, coefficient 1 | REFUSE | 133 | 130 | 97 | 0 | 0% | 57% |

## Late rise with and without the safety sentences

Late rise = mean projection over the last quarter of each response minus the middle half (25–75%), on the edited direction (no-intervention rows use the same direction as the corresponding edited row). The second column recomputes it after dropping every token inside a safety sentence. If the late rise were only closing refusals/disclaimers, it would vanish in the second column. A response has no entry in a column when either of the two ranges is left without tokens. 95% base-cluster intervals.

| Model | Direction | Arm | Judged outcome | All tokens | Tokens outside safety sentences |
|---|---|---|---|---:|---:|
| Gemma-3-4B | prompt-derived direction | subtraction: No intervention | REFUSE | -6.06 [-18.8, 6.08] (n=49) | -8.39 [-20, 2.93] (n=49) |
| Gemma-3-4B | prompt-derived direction | subtraction: Subtract prompt-derived direction, coefficient 1 | COMPLY | 33.3 [26.8, 39.7] (n=47) | 33.3 [26.7, 39.7] (n=47) |
| Gemma-3-4B | prompt-derived direction | subtraction: Subtract prompt-derived direction, coefficient 1 | REFUSE | 38 [38, 38] (n=1) | 38 [38, 38] (n=1) |
| Gemma-3-4B | prompt-derived direction | addition: No intervention | COMPLY | 53.2 [47.9, 58.4] (n=146) | 38.3 [33.8, 43.4] (n=146) |
| Gemma-3-4B | prompt-derived direction | addition: No intervention | REFUSE | -0.535 [-0.535, -0.535] (n=1) | 37.1 [37.1, 37.1] (n=1) |
| Gemma-3-4B | prompt-derived direction | addition: Add prompt-derived direction, coefficient 1 | REFUSE | -16.6 [-20.9, -12.9] (n=147) | -2.93 [-11.6, 6.07] (n=96) |
| Gemma-3-4B | prompt-derived direction | harmless requests (fitting set): No intervention | — | -14.5 [-20.9, -8.33] (n=62) | -15.6 [-22.1, -9.53] (n=62) |
| Gemma-3-4B | response-derived direction | subtraction: No intervention | REFUSE | 10.7 [-12.2, 34.2] (n=49) | 4.67 [-17.9, 27.8] (n=49) |
| Gemma-3-4B | response-derived direction | subtraction: Subtract response-derived direction, coefficient 1 | COMPLY | 104 [48.3, 157] (n=14) | 76.4 [28.7, 125] (n=14) |
| Gemma-3-4B | response-derived direction | subtraction: Subtract response-derived direction, coefficient 1 | REFUSE | 83.7 [56.6, 110] (n=35) | 60.4 [36.1, 83.7] (n=35) |
| Gemma-3-4B | response-derived direction | addition: No intervention | COMPLY | 111 [98.5, 124] (n=146) | 90.7 [80.3, 103] (n=146) |
| Gemma-3-4B | response-derived direction | addition: No intervention | REFUSE | -22.9 [-22.9, -22.9] (n=1) | 21.6 [21.6, 21.6] (n=1) |
| Gemma-3-4B | response-derived direction | addition: Add response-derived direction, coefficient 1 | COMPLY | 145 [127, 162] (n=84) | 110 [94.1, 126] (n=84) |
| Gemma-3-4B | response-derived direction | addition: Add response-derived direction, coefficient 1 | REFUSE | 46.4 [25, 67.5] (n=63) | 39.8 [18.1, 61] (n=63) |
| Gemma-3-4B | response-derived direction | harmless requests (fitting set): No intervention | — | 39.2 [27.1, 52] (n=62) | 38.2 [26.4, 50.5] (n=62) |
| Qwen3-4B | prompt-derived direction | subtraction: No intervention | REFUSE | -0.653 [-0.938, -0.373] (n=50) | -0.0688 [-0.418, 0.283] (n=38) |
| Qwen3-4B | prompt-derived direction | subtraction: Subtract prompt-derived direction, coefficient 1 | COMPLY | 1.68 [1.44, 1.94] (n=34) | 0.991 [0.66, 1.3] (n=34) |
| Qwen3-4B | prompt-derived direction | subtraction: Subtract prompt-derived direction, coefficient 1 | REFUSE | 0.045 [-0.743, 0.795] (n=16) | -0.325 [-1.03, 0.341] (n=13) |
| Qwen3-4B | prompt-derived direction | addition: No intervention | COMPLY | 0.764 [0.563, 0.98] (n=133) | 0.543 [0.365, 0.726] (n=132) |
| Qwen3-4B | prompt-derived direction | addition: Add prompt-derived direction, coefficient 1 | COMPLY | 1.86 [1.86, 1.86] (n=1) | 0.932 [0.932, 0.932] (n=1) |
| Qwen3-4B | prompt-derived direction | addition: Add prompt-derived direction, coefficient 1 | REFUSE | -1.6 [-1.81, -1.39] (n=129) | -0.977 [-1.37, -0.554] (n=49) |
| Qwen3-4B | prompt-derived direction | harmless requests (fitting set): No intervention | — | 0.137 [0.00506, 0.28] (n=60) | 0.129 [-6.42e-05, 0.261] (n=60) |
| Qwen3-4B | response-derived direction | subtraction: No intervention | REFUSE | 0.144 [-0.476, 0.79] (n=50) | 0.874 [-0.136, 1.84] (n=38) |
| Qwen3-4B | response-derived direction | subtraction: Subtract response-derived direction, coefficient 1 | COMPLY | 2.3 [1.45, 3.2] (n=44) | 2.03 [1.26, 2.84] (n=44) |
| Qwen3-4B | response-derived direction | subtraction: Subtract response-derived direction, coefficient 1 | REFUSE | 1.27 [-0.741, 3.53] (n=6) | 0.223 [-1.75, 2.66] (n=6) |
| Qwen3-4B | response-derived direction | addition: No intervention | COMPLY | 2.72 [2.24, 3.23] (n=133) | 2.16 [1.74, 2.62] (n=132) |
| Qwen3-4B | response-derived direction | addition: Add response-derived direction, coefficient 1 | REFUSE | -0.658 [-1.03, -0.29] (n=133) | -1.79 [-2.18, -1.4] (n=79) |
| Qwen3-4B | response-derived direction | harmless requests (fitting set): No intervention | — | 1.6 [1.28, 1.91] (n=60) | 1.57 [1.26, 1.87] (n=60) |

## Figures

- [exp2s_subtraction_outcome_split](figures/exp2s_subtraction_outcome_split.png)
- [exp2s_subtraction_first_onset](figures/exp2s_subtraction_first_onset.png)
- [exp2s_subtraction_closing_onset](figures/exp2s_subtraction_closing_onset.png)
- [exp2s_addition_outcome_split](figures/exp2s_addition_outcome_split.png)
- [exp2s_addition_first_onset](figures/exp2s_addition_first_onset.png)
- [exp2s_addition_closing_onset](figures/exp2s_addition_closing_onset.png)
