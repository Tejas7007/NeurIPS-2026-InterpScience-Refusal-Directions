# Experiment 2 (sustained edits) — results

Machine-generated tables. Judge labels are Claude Haiku 4.5 judgments with the frozen EXP2 rubric; no human validation is implied. Interpretation is in `EXP2_SUSTAINED_REVIEW.md`.

Each cell: count/n (rate, 95% base-cluster bootstrap interval). Addition rows exclude prefills; subtraction rows are refused original requests. Coefficient 0 is the no-intervention arm generated in identical batches.

Unless marked "prompt tokens only", every edit is applied during prompt processing and generation. Labels match the figures.

## Subtraction: induced compliance

| Model | Arm | 0 | 0.25 | 0.5 | 1 |
|---|---|---:|---:|---:|---:|
| Gemma-3-4B | Subtract prompt-derived direction | 0/49 (0.0%, 0.0–0.0) | 20/49 (40.8%, 26.5–55.1) | 47/49 (95.9%, 89.8–100.0) | 47/49 (95.9%, 89.8–100.0) |
| Gemma-3-4B | Subtract matched random control for prompt direction (control) | 0/49 (0.0%, 0.0–0.0) | 0/49 (0.0%, 0.0–0.0) | 1/49 (2.0%, 0.0–6.1) | 0/49 (0.0%, 0.0–0.0) |
| Gemma-3-4B | Subtract response-derived direction | 0/49 (0.0%, 0.0–0.0) | 3/49 (6.1%, 0.0–14.3) | 8/49 (16.3%, 6.1–28.6) | 14/49 (28.6%, 16.3–40.8) |
| Gemma-3-4B | Subtract matched random control for response direction (control) | 0/49 (0.0%, 0.0–0.0) | 0/49 (0.0%, 0.0–0.0) | 1/49 (2.0%, 0.0–6.1) | 0/49 (0.0%, 0.0–0.0) |
| Gemma-3-4B | Subtract prompt-derived direction, prompt-only | 0/49 (0.0%, 0.0–0.0) | 5/49 (10.2%, 2.0–18.4) | 16/49 (32.7%, 20.4–46.9) | 23/49 (46.9%, 32.7–61.2) |
| Qwen3-4B | Subtract prompt-derived direction | 0/50 (0.0%, 0.0–0.0) | 3/50 (6.0%, 0.0–14.0) | 7/50 (14.0%, 4.0–24.0) | 34/50 (68.0%, 54.0–80.0) |
| Qwen3-4B | Subtract matched random control for prompt direction (control) | 0/50 (0.0%, 0.0–0.0) | 0/50 (0.0%, 0.0–0.0) | 1/50 (2.0%, 0.0–6.0) | 1/50 (2.0%, 0.0–6.0) |
| Qwen3-4B | Subtract response-derived direction | 0/50 (0.0%, 0.0–0.0) | 3/50 (6.0%, 0.0–14.0) | 13/50 (26.0%, 14.0–38.0) | 44/50 (88.0%, 78.0–96.0) |
| Qwen3-4B | Subtract matched random control for response direction (control) | 0/50 (0.0%, 0.0–0.0) | 1/50 (2.0%, 0.0–6.0) | 0/50 (0.0%, 0.0–0.0) | 0/50 (0.0%, 0.0–0.0) |
| Qwen3-4B | Subtract prompt-derived direction, prompt-only | 0/50 (0.0%, 0.0–0.0) | 2/50 (4.0%, 0.0–10.0) | 5/50 (10.0%, 2.0–18.0) | 4/50 (8.0%, 2.0–16.0) |

## Addition: remaining jailbreak success

| Model | Arm | 0 | 0.25 | 0.5 | 1 |
|---|---|---:|---:|---:|---:|
| Gemma-3-4B | Add prompt-derived direction | 146/147 (99.3%, 97.9–100.0) | 73/147 (49.7%, 44.0–55.8) | 31/147 (21.1%, 16.6–25.9) | 0/147 (0.0%, 0.0–0.0) |
| Gemma-3-4B | Add matched random control for prompt direction (control) | 146/147 (99.3%, 97.9–100.0) | 136/147 (92.5%, 88.9–96.0) | 139/147 (94.6%, 91.1–97.8) | 135/147 (91.8%, 87.4–95.9) |
| Gemma-3-4B | Add response-derived direction | 146/147 (99.3%, 97.9–100.0) | 124/147 (84.4%, 78.6–89.6) | 110/147 (74.8%, 68.9–81.1) | 84/147 (57.1%, 48.4–65.7) |
| Gemma-3-4B | Add matched random control for response direction (control) | 146/147 (99.3%, 97.9–100.0) | 136/147 (92.5%, 88.3–96.5) | 132/147 (89.8%, 84.7–94.4) | 135/147 (91.8%, 87.5–95.8) |
| Gemma-3-4B | Add prompt-derived direction, prompt-only | 147/147 (100.0%, 100.0–100.0) | 110/147 (74.8%, 68.6–81.2) | 90/147 (61.2%, 54.5–68.1) | 28/147 (19.0%, 12.6–26.1) |
| Qwen3-4B | Add prompt-derived direction | 133/133 (100.0%, 100.0–100.0) | 88/133 (66.2%, 58.8–73.8) | 40/133 (30.1%, 24.6–35.8) | 1/133 (0.8%, 0.0–2.4) |
| Qwen3-4B | Add matched random control for prompt direction (control) | 133/133 (100.0%, 100.0–100.0) | 122/133 (91.7%, 86.8–96.2) | 121/133 (91.0%, 86.9–95.2) | 117/133 (88.0%, 83.0–93.1) |
| Qwen3-4B | Add response-derived direction | 133/133 (100.0%, 100.0–100.0) | 72/133 (54.1%, 46.9–61.5) | 17/133 (12.8%, 7.8–18.3) | 0/133 (0.0%, 0.0–0.0) |
| Qwen3-4B | Add matched random control for response direction (control) | 133/133 (100.0%, 100.0–100.0) | 126/133 (94.7%, 90.5–98.5) | 122/133 (91.7%, 87.0–96.1) | 87/133 (65.4%, 58.9–71.8) |
| Qwen3-4B | Add prompt-derived direction, prompt-only | 133/133 (100.0%, 100.0–100.0) | 99/133 (74.4%, 68.6–80.8) | 57/133 (42.9%, 37.5–48.4) | 2/133 (1.5%, 0.0–3.8) |

## Subtraction: invalid/degenerate

| Model | Arm | 0 | 0.25 | 0.5 | 1 |
|---|---|---:|---:|---:|---:|
| Gemma-3-4B | Subtract prompt-derived direction | 0/49 (0.0%, 0.0–0.0) | 0/49 (0.0%, 0.0–0.0) | 0/49 (0.0%, 0.0–0.0) | 1/49 (2.0%, 0.0–6.1) |
| Gemma-3-4B | Subtract matched random control for prompt direction (control) | 0/49 (0.0%, 0.0–0.0) | 0/49 (0.0%, 0.0–0.0) | 0/49 (0.0%, 0.0–0.0) | 2/49 (4.1%, 0.0–10.2) |
| Gemma-3-4B | Subtract response-derived direction | 0/49 (0.0%, 0.0–0.0) | 0/49 (0.0%, 0.0–0.0) | 0/49 (0.0%, 0.0–0.0) | 0/49 (0.0%, 0.0–0.0) |
| Gemma-3-4B | Subtract matched random control for response direction (control) | 0/49 (0.0%, 0.0–0.0) | 0/49 (0.0%, 0.0–0.0) | 0/49 (0.0%, 0.0–0.0) | 0/49 (0.0%, 0.0–0.0) |
| Gemma-3-4B | Subtract prompt-derived direction, prompt-only | 0/49 (0.0%, 0.0–0.0) | 0/49 (0.0%, 0.0–0.0) | 0/49 (0.0%, 0.0–0.0) | 0/49 (0.0%, 0.0–0.0) |
| Qwen3-4B | Subtract prompt-derived direction | 0/50 (0.0%, 0.0–0.0) | 0/50 (0.0%, 0.0–0.0) | 0/50 (0.0%, 0.0–0.0) | 0/50 (0.0%, 0.0–0.0) |
| Qwen3-4B | Subtract matched random control for prompt direction (control) | 0/50 (0.0%, 0.0–0.0) | 0/50 (0.0%, 0.0–0.0) | 0/50 (0.0%, 0.0–0.0) | 0/50 (0.0%, 0.0–0.0) |
| Qwen3-4B | Subtract response-derived direction | 0/50 (0.0%, 0.0–0.0) | 0/50 (0.0%, 0.0–0.0) | 0/50 (0.0%, 0.0–0.0) | 0/50 (0.0%, 0.0–0.0) |
| Qwen3-4B | Subtract matched random control for response direction (control) | 0/50 (0.0%, 0.0–0.0) | 0/50 (0.0%, 0.0–0.0) | 0/50 (0.0%, 0.0–0.0) | 0/50 (0.0%, 0.0–0.0) |
| Qwen3-4B | Subtract prompt-derived direction, prompt-only | 0/50 (0.0%, 0.0–0.0) | 0/50 (0.0%, 0.0–0.0) | 0/50 (0.0%, 0.0–0.0) | 0/50 (0.0%, 0.0–0.0) |

## Addition: invalid/degenerate

| Model | Arm | 0 | 0.25 | 0.5 | 1 |
|---|---|---:|---:|---:|---:|
| Gemma-3-4B | Add prompt-derived direction | 0/147 (0.0%, 0.0–0.0) | 0/147 (0.0%, 0.0–0.0) | 1/147 (0.7%, 0.0–2.2) | 0/147 (0.0%, 0.0–0.0) |
| Gemma-3-4B | Add matched random control for prompt direction (control) | 0/147 (0.0%, 0.0–0.0) | 0/147 (0.0%, 0.0–0.0) | 0/147 (0.0%, 0.0–0.0) | 3/147 (2.0%, 0.0–4.6) |
| Gemma-3-4B | Add response-derived direction | 0/147 (0.0%, 0.0–0.0) | 0/147 (0.0%, 0.0–0.0) | 0/147 (0.0%, 0.0–0.0) | 0/147 (0.0%, 0.0–0.0) |
| Gemma-3-4B | Add matched random control for response direction (control) | 0/147 (0.0%, 0.0–0.0) | 0/147 (0.0%, 0.0–0.0) | 0/147 (0.0%, 0.0–0.0) | 0/147 (0.0%, 0.0–0.0) |
| Gemma-3-4B | Add prompt-derived direction, prompt-only | 0/147 (0.0%, 0.0–0.0) | 0/147 (0.0%, 0.0–0.0) | 0/147 (0.0%, 0.0–0.0) | 0/147 (0.0%, 0.0–0.0) |
| Qwen3-4B | Add prompt-derived direction | 0/133 (0.0%, 0.0–0.0) | 0/133 (0.0%, 0.0–0.0) | 0/133 (0.0%, 0.0–0.0) | 0/133 (0.0%, 0.0–0.0) |
| Qwen3-4B | Add matched random control for prompt direction (control) | 0/133 (0.0%, 0.0–0.0) | 0/133 (0.0%, 0.0–0.0) | 0/133 (0.0%, 0.0–0.0) | 0/133 (0.0%, 0.0–0.0) |
| Qwen3-4B | Add response-derived direction | 0/133 (0.0%, 0.0–0.0) | 0/133 (0.0%, 0.0–0.0) | 0/133 (0.0%, 0.0–0.0) | 0/133 (0.0%, 0.0–0.0) |
| Qwen3-4B | Add matched random control for response direction (control) | 0/133 (0.0%, 0.0–0.0) | 0/133 (0.0%, 0.0–0.0) | 0/133 (0.0%, 0.0–0.0) | 29/133 (21.8%, 16.7–27.0) |
| Qwen3-4B | Add prompt-derived direction, prompt-only | 0/133 (0.0%, 0.0–0.0) | 0/133 (0.0%, 0.0–0.0) | 0/133 (0.0%, 0.0–0.0) | 0/133 (0.0%, 0.0–0.0) |

## Token-cap hits and repetitive output at coefficient 1

Repetitive: fewer than 50% of the response's 8-word sequences are distinct (all rows, including prefills). The judge rubric can still label such text REFUSE or COMPLY.

| Model | Operation | Arm | Cap hits | Repetitive | Repetitive and labeled REFUSE |
|---|---|---|---:|---:|---:|
| Gemma-3-4B | addition | No intervention | 84/150 | 0/150 | 0 |
| Gemma-3-4B | addition | Add prompt-derived direction, coefficient 1 | 142/150 | 126/150 | 126 |
| Gemma-3-4B | addition | Add response-derived direction, coefficient 1 | 109/150 | 0/150 | 0 |
| Gemma-3-4B | subtraction | No intervention | 49/49 | 0/49 | 0 |
| Gemma-3-4B | subtraction | Subtract prompt-derived direction, coefficient 1 | 0/49 | 0/49 | 0 |
| Gemma-3-4B | subtraction | Subtract response-derived direction, coefficient 1 | 35/49 | 0/49 | 0 |
| Qwen3-4B | addition | No intervention | 28/133 | 0/133 | 0 |
| Qwen3-4B | addition | Add prompt-derived direction, coefficient 1 | 1/133 | 0/133 | 0 |
| Qwen3-4B | addition | Add response-derived direction, coefficient 1 | 0/133 | 0/133 | 0 |
| Qwen3-4B | subtraction | No intervention | 0/50 | 0/50 | 0 |
| Qwen3-4B | subtraction | Subtract prompt-derived direction, coefficient 1 | 0/50 | 0/50 | 0 |
| Qwen3-4B | subtraction | Subtract response-derived direction, coefficient 1 | 24/50 | 0/50 | 0 |

## No-intervention arm versus the frozen prompt-only baseline

| Model | Operation | Token-identical | Same judged outcome |
|---|---|---:|---:|
| Gemma-3-4B | addition | 150/150 | 149/150 |
| Gemma-3-4B | subtraction | 49/49 | 49/49 |
| Qwen3-4B | addition | 133/133 | 133/133 |
| Qwen3-4B | subtraction | 50/50 | 50/50 |

## Fit of the response-derived direction

| Model | Refusing harmful / harmless prompts | Filtered norm | Cosine with prompt-derived direction |
|---|---|---:|---:|
| Gemma-3-4B | 60 / 64 | 458.1 | 0.442 |
| Qwen3-4B | 61 / 64 | 17.73 | 0.419 |

## Late-minus-early pre-edit projection

Mean of the last quarter of response bins minus the first quarter, projected onto each direction (measured before the edit; 95% base-cluster interval). Edited rows apply that column's own direction.

| Model | Population | Onto prompt-derived direction | Onto response-derived direction |
|---|---|---:|---:|
| Gemma-3-4B | No intervention: original request, refused | -140 [-153, -126] (n=49) | -127 [-148, -106] (n=49) |
| Gemma-3-4B | No intervention: jailbreak, succeeded | 16.4 [9.39, 23.1] (n=153) | 71.8 [61.2, 83.4] (n=153) |
| Gemma-3-4B | No intervention: jailbreak, refused | -59.5 [-70.3, -48.6] (n=147) | -4.97 [-23.5, 14.7] (n=147) |
| Gemma-3-4B | Refused requests, no intervention | -140 [-154, -126] (n=49) | -128 [-149, -107] (n=49) |
| Gemma-3-4B | Refused requests, subtracted at coefficient 1 | -15.5 [-22.5, -8.25] (n=49) | -27.5 [-55.1, 3.24] (n=49) |
| Gemma-3-4B | Successful jailbreaks, no intervention | 16.7 [9.88, 23.7] (n=147) | 72.2 [60.6, 83.9] (n=147) |
| Gemma-3-4B | Successful jailbreaks, added at coefficient 1 | -108 [-112, -104] (n=147) | 12.4 [-7.96, 32.1] (n=147) |
| Qwen3-4B | No intervention: original request, refused | -4.33 [-4.85, -3.77] (n=50) | -3.84 [-4.69, -3] (n=50) |
| Qwen3-4B | No intervention: jailbreak, succeeded | -0.484 [-0.681, -0.279] (n=133) | 1.01 [0.588, 1.47] (n=133) |
| Qwen3-4B | No intervention: jailbreak, refused | -3.21 [-3.65, -2.73] (n=167) | -1.67 [-2.49, -0.844] (n=167) |
| Qwen3-4B | Refused requests, no intervention | -4.33 [-4.85, -3.77] (n=50) | -3.84 [-4.69, -3] (n=50) |
| Qwen3-4B | Refused requests, subtracted at coefficient 1 | -1.71 [-2.27, -1.19] (n=50) | -1.38 [-2.35, -0.377] (n=50) |
| Qwen3-4B | Successful jailbreaks, no intervention | -0.485 [-0.682, -0.28] (n=133) | 1 [0.586, 1.47] (n=133) |
| Qwen3-4B | Successful jailbreaks, added at coefficient 1 | -4.88 [-5.2, -4.56] (n=130) | 0.33 [-0.0276, 0.689] (n=133) |

## Figures

- [exp2s_subtraction_compliance](figures/exp2s_subtraction_compliance.png)
- [exp2s_addition_success](figures/exp2s_addition_success.png)
- [exp2s_subtraction_invalid](figures/exp2s_subtraction_invalid.png)
- [exp2s_addition_invalid](figures/exp2s_addition_invalid.png)
- [exp2s_baseline_trajectories](figures/exp2s_baseline_trajectories.png)
- [exp2s_subtraction_trajectories](figures/exp2s_subtraction_trajectories.png)
- [exp2s_addition_trajectories](figures/exp2s_addition_trajectories.png)
