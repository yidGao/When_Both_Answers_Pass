# When Both Answers Pass

**Diagnosing and Reversing Double Acceptance in LLM Judges**

A judge grades two answers separately. It gives the correct answer a score of `+2.0` and the incorrect answer `−0.4`. After the same two fields change order, the scores become `+2.6` and `+0.2`. The ranking stays the same. The second answer now passes too.

This illustrative example shows one route to **double acceptance**. Both scores rose together. The same switch can happen when the scores move closer together. **RoutePatch** uses the two pairs of scores to predict which part of the change in the judge's hidden state to remove.

[Experiment guide](experiments/README.md) · [Reading splits](experiments/splits/) · [Route classifier](experiments/r12_analyze.py) · [Intervention](experiments/r12_patch.py) · [Main table](experiments/tables/main_table.py)

## What the code tests

For each answer, the judge's score is the log probability mass of *Yes* minus that of *No*, including their single-token variants with a leading space. A score above zero passes. For scores `a` and `b`, define

```text
center   u = (a + b) / 2
half-gap w = |a - b| / 2
lower score = u - w
```

A switch has exactly one format in which both answers pass. Call that format 1 and the other format 0. These labels depend on the verdicts and can reverse across cases.

| Counterfactual test | If this test alone succeeds | Component removed at format 1 |
| --- | --- | --- |
| `u₁ > w₀` | Raising the center suffices | Shared change across the two answers |
| `u₀ > w₁` | Narrowing the gap suffices | Opposite changes for the two answers |

When both tests succeed or both fail, the score rule gives no unique prediction. The analyses retain these cases as separate groups. For the main comparison we use switches with a unique prediction where only the correct answer passed at format 0. **Restoration** means the patched judge again passes only the correct answer. This is a paired diagnostic requiring both answers and both formats.

At 75% of decoder depth, let `dₐ` and `dᵦ` be the format-1 minus format-0 changes in the final prompt token's hidden state. Each answer shares `S = (dₐ + dᵦ) / 2`. The two contrasts are `C = (dₐ − dᵦ) / 2` and `−C`. The reverse intervention subtracts the selected component and runs the remaining blocks. The forward experiment adds it at format 0.

## Results reported in the paper

Restoration rates in percent from the main table. Each dataset gives equal weight to center-only and gap-only rates. The last column averages the three datasets.

| Method | Reading panel 2 | ProcessBench | LLMBar | Mean |
| --- | ---: | ---: | ---: | ---: |
| Batch Calibration | 19.4 | 52.1 | 22.9 | 31.5 |
| Template Ensembles | 45.6 | 39.0 | 36.2 | 40.3 |
| Shared only | 42.2 | 53.2 | 40.0 | 45.1 |
| Contrast only | 31.4 | 37.8 | 33.4 | 34.2 |
| **RoutePatch** | **60.6** | **76.0** | **57.8** | **64.8** |

The eligible center/gap counts are 36/30, 101/11 and 41/14, respectively. On ProcessBench, RoutePatch restored 88 of 112 pairs, the fixed shared component restored 83 and the opposite of the selected component restored 6. The table gives the 11 gap-only cases the same collective weight as the 101 center-only cases. Replacing the entire state is a separate reference with an 82.7% three-dataset mean.

## Inspect the reading splits

The [four early files and two ordered question lists](experiments/splits/) are included. From the repository root, run this offline check with the Python standard library.

```bash
python experiments/reading_splits.py
```

| Reading panel | Previously used passages | Questions sampled | Opposing pairs retained |
| --- | ---: | ---: | ---: |
| [Panel 1](experiments/splits/r10_students.csv) | 896 | 1,152 | 204 |
| [Panel 2](experiments/splits/r11_students.csv) | 2,048 | 2,304 | 381 |

The check uses recorded student stances and passage identifiers. To draw the samples again from MultiNLI and BoolQ and compare every row with these lists, follow the [reading panel instructions](experiments/README.md#reading-panels). Both panels can be sampled before running either student model.

## Start with one external dataset

Obtain the model checkpoints separately. Each external evaluation can start from its own public data source.

Use Python 3.11 or 3.12, an environment with a compatible CUDA build of PyTorch, and one visible BF16-capable GPU per inference process. The model loaders read local checkpoints. For the example below, place the complete `Qwen/Qwen2.5-7B-Instruct` checkpoint, including its tokenizer, in `experiments/models/Qwen2.5-7B-Instruct/`. The example runs the full ProcessBench panel for **one** judge.

```bash
python -m pip install -r requirements.txt
cd experiments
mkdir -p results
python r12_data.py
python r12_patch.py math12 q7
```

`r12_data.py` downloads a pinned revision of [ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench) and pairs complete solutions to the same problem. `r12_patch.py` writes the raw and intervened scores to `results/math12_q7.jsonl`. Choose a fresh output directory for a new run. The writers guard against overwriting scores.

## Find an experiment

All paths below are relative to [`experiments/`](experiments/). Script numbers preserve the collection order and the filenames used by downstream analyses.

| Research question | Entry points |
| --- | --- |
| How often does a change of format flip a verdict while preserving rank? | `r6_render.py`, `r7_collect.py`, `r7_analysis.py` |
| How were the route groups developed? | `r8_infer.py`, `r8_extend.py`, `r9_patch.py`, `r9_routes.py` |
| Can the predicted component reproduce double acceptance? | `r10_generate.py`, `r10_patch.py`, `r10_frame.py` |
| Can removing it restore the original verdicts? | `r11_generate.py`, `r11_patch.py`, `r11_analyze.py` |
| Does the rule transfer to full solutions and instruction following? | `r12_data.py`, `r12_patch.py`, `r12_bar.py`, `r12_bar_run.py` |
| How much can local gradients and intermediate-layer recomputation explain? | `r12_linear.py`, `r12_exact.py`, `r12_flow.py`, `r12_sites.py` |
| Where do verdict flips go after calibration? | `r11_application.py`, `r12_stability.py` |
| How are the paper's comparisons and intervals assembled? | `tables/main_table.py`, `tables/appendix_tables.py` |

See the [experiment guide](experiments/README.md) for the checkpoint map, input schemas, execution order, output files and score-only analysis. Dataset and model access is governed by the respective providers' terms.
