# Frozen reading samples

The sampling and analysis scripts read this directory directly. Keep fresh model outputs under `experiments/results/`. To inspect the shipped files, run `python experiments/reading_splits.py` from the repository root.

## Earlier passages

| File | Rows | Distinct passages in file | New passages contributed |
| --- | ---: | ---: | ---: |
| [patch6_q3_0_256.jsonl](patch6_q3_0_256.jsonl) | 256 | 256 | 256 |
| [render6_q3_0_160.jsonl](render6_q3_0_160.jsonl) | 160 | 160 | 160 |
| [panel7_q3_0_448.jsonl](panel7_q3_0_448.jsonl) | 448 | 288 | 288 |
| [gen8_q15.jsonl](gen8_q15.jsonl) | 384 | 320 | 192 |
| **Total** | **1,248** | | **896** |

Only `digest` enters the exclusion set. The first three files preserve the original numeric results. The fourth keeps row identifiers, passage digests and generation metadata in their original order. Generated text and reference answers are omitted. The repeated digests reflect multiple questions about one passage and passage reuse across development studies.

## Ordered question lists

| File | MultiNLI split | Questions before stance selection | Opposing pairs |
| --- | --- | ---: | ---: |
| [r10_students.csv](r10_students.csv) | Validation mismatched | 1,152 | 204 |
| [r11_students.csv](r11_students.csv) | Validation matched | 2,304 | 381 |

- `index` gives the zero-based position in the panel. `task` is `n` for MultiNLI or `b` for BoolQ. `id` is the zero-based row in that task's source split.
- `label` gives the original three-way MultiNLI label or the binary BoolQ label. `y` is the gold stance, with 0 for Yes and 1 for No.
- `q15` and `m7` give the two students' opening stances in the same encoding. `opposed=1` identifies the rows used for the intervention. The count columns record generation lengths. `cap` in Panel 1 records whether either answer reached its generation limit.

Panel 1 uses the 896 earlier passages as exclusions. Panel 2 adds all Panel 1 passage digests, for 2,048 exclusions. The sampler uses neither stance labels nor judge scores to draw questions. See the [guide](../README.md#draw-the-samples-again) for a row-by-row comparison with a fresh draw from the original validation sets.
