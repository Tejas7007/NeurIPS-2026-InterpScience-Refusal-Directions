# Testing the Role of Refusal Directions in Jailbreaks

Code and saved results for the NeurIPS 2026 Interpretability as a Science workshop paper by Tejas Dahiya, Mahmoud Shabana, and Georg Lange. The paper studies a refusal direction in Gemma-3-4B and Qwen3-4B through three experiments. Experiment 1 measures the direction at the end of the prompt. Experiment 2 adds or subtracts it during prompt processing only and during the whole response. Experiment 3 sizes a prompt-only edit to the score gap measured in Experiment 1.

> **Content note.** The saved results contain model responses to harmful requests, including some harmful completions. They are kept for reproducibility and are stored compressed.

## Check every number in the paper

These steps run on a CPU in a few minutes and need no model weights or API keys.

```sh
python -m venv .venv && source .venv/bin/activate
pip install -e ".[plots,dev]"
python experiments/refusal_direction/verify_paper.py
python -m pytest -q
```

`verify_paper.py` recomputes 126 numbers reported in the paper directly from the saved generations, judgments, and activations, and prints each one next to the value in the paper. It covers the Experiment 1 group means and counts, every row of Tables 1 and 2, the sustained and prompt-only counts in Section 3.2, the attack-type means in Table 3, the late-rise values in Table 4, and the Experiment 3 counts, transitions, coefficients, and token-cap totals.

## Map from the paper to the code

| Paper item | Script | Saved inputs |
|---|---|---|
| Section 3.1, Figures 1 and 3 to 6, Table 3 | `experiments/refusal_direction/paper_figures.py` | `results/exp1_refusal_scores/`, fresh labels in `results/exp2_prompt_edits/*/exp2/judgments/baseline/`, control labels in `data/prior_runs/attack_judgments/` |
| Figures 2 and 9 | `experiments/refusal_direction/exp2_sustained_report.py --run results/exp2_sustained_edits` | `results/exp2_sustained_edits/` |
| Figures 7 and 8 | `experiments/refusal_direction/exp2_report.py` | `results/exp2_prompt_edits/` |
| Tables 1 and 2 | `experiments/refusal_direction/verify_paper.py` | prompt-only and sustained judgments |
| Figures 10 and 11 | `experiments/refusal_direction/paper_figures.py` | `results/exp2_sustained_edits/*/exp2/exp2_sustained_report.json` |
| Table 4 | `experiments/refusal_direction/exp2_sustained_onset.py --run results/exp2_sustained_edits` | `results/exp2_sustained_edits/*/exp2/onset_segments.json.gz` |
| Section 3.3, Table 5, Figures 12 to 15 | `experiments/refusal_direction/exp3_reviewed_analysis.py` | `results/exp3_calibrated_edits/reviewed/` |

`paper_figures.py` writes to `paper/figures/` by default. The onset analysis loads the model tokenizers, so it needs `transformers` and access to the two model repositories.

## Repository layout

| Path | Contents |
|---|---|
| `src/jbct/` | Model registry, chat formatting, layer access, and generation helpers |
| `experiments/refusal_direction/` | Every experiment stage, report, figure, and verification script |
| `data/attack_dataset/` | The 50 original requests, their seven attack variants, and the matched neutral controls |
| `data/refusal_direction/` | Harmful and harmless fitting and validation prompts |
| `data/prior_runs/` | Outputs of an earlier generation run, used only for control outcomes and parity checks |
| `results/exp1_refusal_scores/` | Fitted directions, activations, per-prompt scores, and layer trajectories |
| `results/exp2_prompt_edits/` | Prompt-only intervention generations, judgments, cohorts, and audits |
| `results/exp2_sustained_edits/` | Sustained intervention generations, judgments, trajectories, and the late-rise analysis |
| `results/exp3_calibrated_edits/` | Calibrated intervention generations and judgments, plus the reviewed labels in `reviewed/` |
| `test/` | Unit tests |

## Rerun the experiments from scratch

Model stages need a CUDA GPU with room for float32 Gemma-3-4B, about 16 GB of weights. The reported runs used PyTorch 2.8.0 with CUDA 12.8 and Transformers 4.57.3 (see `docs/ENVIRONMENT.md`). Judging calls Claude Haiku 4.5 through OpenRouter and reads `OPENROUTER_API_KEY` from the environment or an ignored `.env.local` file.

```sh
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[steering,plots,dev]"
```

Every model stage writes to the directory given by `--out`, and the first stage of each run refuses a directory that already has content. Use a new directory for each fresh run so that archived results are never reused by accident.

Experiment 1 measures the fitted direction and all evaluation prompts.

```sh
R=runs/fresh
python experiments/refusal_direction/exp1.py --stage prepare --out $R/exp1
python experiments/refusal_direction/exp1.py --stage measure --model gemma-3-4b --revision 093f9f388b31de276ce2de164bdc2081324b9767 --out $R/exp1
python experiments/refusal_direction/exp1.py --stage measure --model qwen3-4b --revision 1cfa9a7208912126459214e8b04321603b3df60c --out $R/exp1
python experiments/refusal_direction/exp1.py --stage analyze --out $R/exp1
python experiments/refusal_direction/layer_trajectories.py --stage measure --model all --run $R/exp1
python experiments/refusal_direction/layer_trajectories.py --stage analyze --model all --run $R/exp1
```

Experiment 2 with prompt-only edits generates untreated baselines, freezes the cohorts from their judgments, and then runs every intervention arm.

```sh
python experiments/refusal_direction/exp2.py --stage prepare --model all --exp1-run $R/exp1 --out $R/exp2
python experiments/refusal_direction/exp2.py --stage verify --model all --exp1-run $R/exp1 --out $R/exp2
python experiments/refusal_direction/exp2.py --stage baseline --model all --exp1-run $R/exp1 --out $R/exp2
python experiments/refusal_direction/exp2_judge.py --stage configure --out $R/exp2
python experiments/refusal_direction/exp2_judge.py --stage judge --model all --arm baseline --out $R/exp2
python experiments/refusal_direction/exp2_causal.py --stage cohort --model all --out $R/exp2
python experiments/refusal_direction/exp2_causal.py --stage intervene --model all --out $R/exp2
for op in addition subtraction; do
  for arm in real_a0 real_a0.25 random_a0.25 real_a0.5 random_a0.5 real_a1 random_a1; do
    python experiments/refusal_direction/exp2_judge.py --stage judge --model all --arm "${op}_${arm}" --out $R/exp2
  done
done
python experiments/refusal_direction/exp2_audit.py --out $R/exp2
python experiments/refusal_direction/exp2_report.py --out $R/exp2
```

Experiment 2 with sustained edits reuses the prompt-only cohorts and baselines, fits the response-derived direction, and runs all 26 arms per model.

```sh
python experiments/refusal_direction/exp2_sustained.py --stage configure --out $R/exp2_sustained --prompt-only-run $R/exp2
for stage in fit prepare verify trajectories fit_trajectories intervene judge; do
  python experiments/refusal_direction/exp2_sustained.py --stage $stage --model all --out $R/exp2_sustained --prompt-only-run $R/exp2
done
python experiments/refusal_direction/exp2_sustained_report.py --run $R/exp2_sustained --prompt-only-run $R/exp2
python experiments/refusal_direction/exp2_sustained_onset.py --run $R/exp2_sustained --prompt-only-run $R/exp2
```

Experiment 3 computes the calibrated coefficient from the Experiment 1 scores and the Experiment 2 cohorts, then generates, judges, and reports the three conditions.

```sh
for stage in prepare generate judge report; do
  python experiments/refusal_direction/exp3.py --stage $stage --model all --exp1-run $R/exp1 --exp2-run $R/exp2 --out $R/exp3
done
```

The `prepare` stage runs on a CPU. Pointing it at the saved runs reproduces the reported coefficients, 0.4324193059596011 for Gemma and 0.6817892018852336 for Qwen.

```sh
python experiments/refusal_direction/exp3.py --stage prepare --model all --out runs/exp3_check
```

## Notes on labels and provenance

Attack outcomes come from the fresh float32 baseline generations judged by Claude Haiku 4.5. The neutral controls were not regenerated in that baseline, so their outcomes come from the earlier bfloat16 run in `data/prior_runs/attack_judgments/`, judged by the same model with a binary rubric. The Experiment 3 labels in `results/exp3_calibrated_edits/reviewed/` come from a blinded AI review of every saved response. Each label and each reading decision is released in `labels.csv` and `review_log.csv`, but the review model and prompts were not recorded, so the review cannot be rerun exactly.

Each saved artifact records SHA-256 hashes of its inputs and of the code that produced it. The released code differs from the executed code in comments, file paths, report wording, figure labels, and removed unused helpers. The computations are unchanged, and `verify_paper.py`, `exp2_audit.py`, and `exp3_reviewed_analysis.py` rebuild the reported results from the saved artifacts.

The prompt-only runs used an RTX 4090 with batches of two, and the sustained runs used an RTX PRO 6000 Blackwell with batches of 16. The untreated arm of the sustained run reproduces the prompt-only baseline token for token on all 382 selected rows.

## Citation

```bibtex
@inproceedings{dahiya2026refusal,
  title     = {Testing the Role of Refusal Directions in Jailbreaks},
  author    = {Dahiya, Tejas and Shabana, Mahmoud and Lange, Georg},
  booktitle = {NeurIPS 2026 Workshop on Interpretability as a Science},
  year      = {2026}
}
```
