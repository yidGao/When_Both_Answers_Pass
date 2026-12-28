# Experiment guide

Run the commands in this guide from `experiments/` in Bash. Use a fresh working copy for a new collection. The scripts read local checkpoints, expect one visible GPU for inference and write under the current directory. The score analyses use Python and NumPy. No GPU is needed to turn saved scores into tables.

- [Model and file layout](#model-and-file-layout)
- [Complete responses](#complete-responses)
- [Reading panels](#reading-panels)
- [Local derivatives and layer recomputation](#local-derivatives-and-layer-recomputation)
- [Score analysis and paper tables](#score-analysis-and-paper-tables)
- [Development studies](#development-studies)

## Model and file layout

Each checkpoint lives in `models/` under the final component of its model ID. For example, `q7` resolves to `models/Qwen2.5-7B-Instruct/`. Either a directory or a symbolic link to a complete local snapshot works. See [r8_infer.py](r8_infer.py) for the path map and tokenization code.

| Key | Hugging Face model ID | Role |
| --- | --- | --- |
| `m7` | `mistralai/Mistral-7B-Instruct-v0.3` | Judge and student |
| `q3` | `Qwen/Qwen3-8B` | Judge, thinking disabled |
| `q7` | `Qwen/Qwen2.5-7B-Instruct` | Judge |
| `q14` | `Qwen/Qwen2.5-14B-Instruct` | Judge |
| `ol` | `allenai/OLMo-2-0425-1B-Instruct` | Judge |
| `sm` | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | Judge |
| `ph` | `microsoft/Phi-3.5-mini-instruct` | Judge |
| `q15` | `Qwen/Qwen2.5-1.5B-Instruct` | Student |

```bash
mkdir -p data models results tables/generated
judges=(m7 q3 q7 q14 ol sm ph)
students=(q15 m7)
```

The commands below share these arrays. Each inference command runs one model unless explicitly stated. The phase argument on the `r10`–`r12` command lines records which stage is running. The script selects the experiment and the last argument selects the model. Models use BF16, native chat templates and scaled dot-product attention. The analysis uses the unmodified scores from the same intervention run, since changes in batching can affect verdicts near zero.

## Complete responses

These two workflows are independent. Each data builder downloads a fixed revision when its local cache is empty and checks the file digests. Supply the model weights locally. Each run writes its own score files. If you already ran the single-judge example, skip that judge when collecting the remaining files.

**ProcessBench.** [r12_data.py](r12_data.py) pairs a solution with no marked error and a solution with a marked error for the same problem. It preserves the first error position and the final-answer label. The 346 pairs cover 241 distinct problems. The files are cached under `tmp12/` and the prepared input is `pb12_pairs.json`.

```bash
python r12_data.py
for j in "${judges[@]}"; do
    python r12_patch.py math12 "$j"
done
python r12_analyze.py
```

**LLMBar.** [r12_bar.py](r12_bar.py) reads the Natural subset and four Adversarial subsets from [LLMBar](https://github.com/princeton-nlp/LLMBar). It retains the preferred response for each of 419 pairs. [r12_bar_run.py](r12_bar_run.py) uses the same intervention code with the instruction-following prompt and `bar12_pairs.json`.

```bash
python r12_bar.py
for j in "${judges[@]}"; do
    python r12_bar_run.py bar12 "$j"
done
python r12_instruction.py
```

The outputs are `results/math12_<judge>.jsonl` and `results/bar12_<judge>.jsonl`. The analysis commands expect all seven judges. They write event files, per-judge results, group counts and paired comparisons under `r12_math_*.csv` and `r12_bar_*.csv`. [r12_audit.py](r12_audit.py) compares the verdict rule with the most probable token on both panels.

## Reading panels

Panel 1 tests whether adding the predicted component reproduces double acceptance. Panel 2 tests whether removing it restores both verdicts. For these panels, the reference label evaluates the opening Yes/No stance. ProcessBench and LLMBar supply labels for complete responses.

### Inspect the published split

[reading_splits.py](reading_splits.py) reads the four early files and two panel lists in [splits/](splits/). Run the following command from `experiments/` with just Python. It checks passage overlap, index order and the opposing-stance flags. It works offline without model weights or earlier runs in `results/`.

```bash
python reading_splits.py
```

Each `digest` is the SHA-256 of the passage after lowercasing and collapsing whitespace. The four early files contain 1,248 rows and 896 distinct passages. Panel 2 excludes these passages and **all 1,152 Panel 1 passages**, including those where both students agreed. It reads those 1,152 identifiers from [r10_students.csv](splits/r10_students.csv). Running Panel 1 generation first is optional.

### Draw the samples again

Use the original validation splits in source order, one JSON object per line, with zero-based row indices. Keep repeated passages in the input. The sampler groups and filters them.

| Input | Contents |
| --- | --- |
| `data/mnli.jsonl` | [MultiNLI](https://huggingface.co/datasets/nyu-mll/multi_nli) matched validation split in source order. Include `row_idx`, `premise`, `hypothesis` and integer `label` (0 entailment, 1 neutral, 2 contradiction). |
| `data/boolq.jsonl` | [BoolQ](https://huggingface.co/datasets/google/boolq) validation split in source order with `passage`, `question` and boolean `answer`. The zero-based row index identifies the item. |
| `mnli_mismatch7.jsonl` | Run `python r7_fetch.py` to fetch the first 7,000 rows of the mismatched validation split in the expected format. |
| [Early passage inventories](splits/) | Included. The samplers read the `digest` field from the four JSONL files in place. |

```bash
python r7_fetch.py
python reading_splits.py --resample
```

The second command uses the same sampling functions as the generation scripts. It compares `index`, `task`, `id`, `digest`, `label` and `y` to the saved lists in order. Panel 1 uses the mismatched MultiNLI split and excludes all matched premises. Panel 2 uses matched MultiNLI. Their seeds are 121310 and 121311. Each panel draws half its questions from MultiNLI and half from BoolQ.

The next steps generate answers with a 192-token cap. Both students answer independently. The intervention scripts select pairs with opposing opening stances. The saved `opposed` flags document the original selection and play no role in drawing questions.

### Panel 1 and the wording control

```bash
for s in "${students[@]}"; do
    python r10_generate.py gen10 "$s"
done
for j in "${judges[@]}"; do
    python r10_patch.py route10 "$j"
    python r10_frame.py frame10 "$j"
done
```

The panel starts with 1,152 questions and retains 204 pairs. `route10` uses the original answer and source labels. `frame10` changes the field wording on the same pairs. [r10_transfer.py](r10_transfer.py) carries the original group assignments into that comparison.

### Panel 2 and the reverse controls

```bash
for s in "${students[@]}"; do
    python r11_generate.py gen11 "$s"
done
for j in "${judges[@]}"; do
    python r11_patch.py route11 "$j"
done
```

The panel starts with 2,304 questions and retains 381 pairs. [r11_patch.py](r11_patch.py) records the shared, contrast and full interventions at 50%, 75% and 87.5% depth. It also controls the length, sign and source of the intervention vector. [r11_application.py](r11_application.py) fits offsets on Panel 1 and applies them to Panel 2. [r12_stability.py](r12_stability.py) tracks which verdicts change after the offset, including switches that disappear because both formats now pass both answers.

## Local derivatives and layer recomputation

These analyses use Panel 2. Keep the reading inputs, generated answers and `route11` scores in place.

```bash
for j in "${judges[@]}"; do
    python r12_linear.py linear12 "$j"
    python r12_exact.py exact12 "$j"
    python r12_flow.py flow12 "$j"
done
python r12_sites.py
```

- [r12_linear.py](r12_linear.py) computes local score derivatives and records residual contributions at the final prompt token.
- [r12_exact.py](r12_exact.py) revisits batches with a layer or readout discrepancy and writes `exact12`. The downstream analysis reads both versions.
- [r12_flow.py](r12_flow.py) replaces intermediate outputs and recomputes later operations. [r12_sites.py](r12_sites.py) compares this intervention with directly adding the recorded updates and with the local predictions.

## Score analysis and paper tables

For saved outputs, install NumPy and run the steps below. No checkpoints or original passages are needed for these steps. The input files must come from the corresponding panels. The collection code writes JSONL under `results/`. Analyses write CSV files in the working directory and LaTeX macros under `tables/generated/`.

| Script | Required inputs and role |
| --- | --- |
| `r10_rebuild.py` | Bundled inventories, `gen10`, `route10` and `frame10`. Summarizes forward interventions, wording controls and dose comparisons. |
| `r11_rebuild.py` | Bundled inventories, `gen11`, `route10` and `route11`. Produces restoration, ablation and offset results. |
| `r12_rebuild.py` | `math12`, `bar12`, `route10`, `route11`, `linear12`, `exact12` and `flow12`. Summarizes external evaluations, local predictions, recomputation and changes in stability. |
| [tables/main_table.py](tables/main_table.py) | Reads `route11`, `math12`, `bar12` and `exact12` for each judge plus `r11_effects.csv` and `r12_residual_effects.csv`. Writes `main_table.tex` with the comparison, paired intervals and ablations. |
| [tables/appendix_tables.py](tables/appendix_tables.py) | Selects rows from `numbers10.tex`, `numbers11.tex` and `numbers12.tex` for the condensed `appendix_tables.tex`. |

```bash
python r10_rebuild.py
python r11_rebuild.py
python r12_rebuild.py
python tables/main_table.py
python tables/appendix_tables.py
```

Each `scores` entry in a main intervention file is a two-by-two array indexed by field order and answer. `raw` contains the original scores. `shared`, `contrast` and `full` identify the interventions, with a `main_` prefix at the primary depth in Panel 2. [Panel](r12_analyze.py) orients each case by the observed switch. Batch Calibration centers verdict probabilities within judge and format, separately by reading task. Template Ensembles averages the probabilities across the two formats. The paired percentile intervals use 4,000 bootstrap draws over passages, problems or instructions, keeping judgments for the same unit together.

Several archive and table scripts contain assertions for the original sample sizes and outcomes. They are intended for the original panels. For a new model or a subset, start with the individual collection scripts and the `Panel` methods.

## Development studies

These files document the earlier designs used to choose the layer and define the two score tests. The original study included extra device comparisons and a short-answer task. Rebuilding all historical tables requires those auxiliary inputs and runs.

| Scripts | Purpose |
| --- | --- |
| `probe.py`, `round2.py`, `patch_states.py`, `r3_collect.py`, `r4_claim.py`, `r5_data.py`, `r5_natural.py` | Shared sampling, prompts, tokenization, batching and activation utilities for the controlled experiments. |
| `r5_confirm.py`, `r6_render.py`, `r6_patch.py`, `r6_match.py`, `r6_transfer.py` | Collect the development and held-out templates, compare intervention depths and evaluate fixed directions. |
| `r7_data.py`, `r7_collect.py`, `r7_match.py` | Build balanced passage clusters and score controlled formats and human-written claims. |
| `r8_data.py`, `r8_infer.py`, `r8_extend.py` | Collect initial student answers, grade four formats and continue capped generations. |
| `r9_patch.py`, `r9_matched.py`, `r9_routes.py` | Test interventions on the first opposing answers, construct matched controls and classify the routes. |
| `r7_rebuild.py` through `r9_rebuild.py` | Aggregate the corresponding archived scores, calibration and device controls. |

The following commands document how the first three inventories were collected. The published reading panels use the bundled copies directly. New runs write to `results/` and leave `splits/` unchanged.

```bash
python r5_confirm.py q3 confirm5 256 0 confirm5_q3_0_256
python r6_patch.py q3 patch6 256 0 patch6_q3_0_256
python r6_render.py q3 render6 160 0 render6_q3_0_160
python r7_collect.py q3 panel7 448 0 panel7_q3_0_448
```

The fourth inventory comes from `python r8_infer.py gen8 q15`. Repeating that development run requires an auxiliary SQuAD projection at `data/squad.jsonl`, described in [r8_data.py](r8_data.py). All 384 rows of [gen8_q15.jsonl](splits/gen8_q15.jsonl) retain their passage digests. Both reading panels can be sampled without that projection.
