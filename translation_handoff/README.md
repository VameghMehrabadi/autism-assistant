# MentalChat16K Persian Translation — Handoff Package

This folder is self-contained. It lets another developer run the project's
Ollama translation pipeline and produce the final Persian dataset without the
original repository or the donor computer.

Prepared: 2026-12-11
Source project: `VameghMehrabadi/autism-assistant`
Pipeline source: branch `feature/ollama-translator-docs`, commit `715ffdd`
(PR #43), based on `release/main` `5349b80`.

## The three components

| Component | Location | Version / size |
|---|---|---|
| 1. Project translation contract (schema, loaders, validators, prompt) | `translation_schema/project_schema/` and `translation_schema/validation_rules/` | `release/main` `5349b80` + PR #43 `715ffdd` |
| 2. Persian dataset translated on the donor machine | `input/manually_translated/mentalchat16k_fa.jsonl` | 1,702 records, idx 0–1742 |
| 3. Ollama translation pipeline | `ollama_pipeline/scripts/translate_mentalchat16k_ollama.py` | commit `715ffdd`, prompt version 1, model `translategemma:4b` |

The English source is in `input/original_dataset/`: 16,005 records, idx 0–16083.

## Quick start

Run these commands from this folder.

```bash
# 1. Install the only Python dependency
py -3 -m pip install -r ollama_pipeline/requirements.txt

# 2. Make sure Ollama runs and the model is present
ollama serve
ollama pull translategemma:4b

# 3. Small pilot (2 records)
py -3 ollama_pipeline/scripts/translate_mentalchat16k_ollama.py \
  --input input/original_dataset/mentalchat16k_en_for_translation.jsonl \
  --output output/mentalchat16k_fa.jsonl \
  --model translategemma:4b --limit 2

# 4. Validate the partial output
py -3 translation_schema/validation_rules/validate_output.py \
  --source input/original_dataset/mentalchat16k_en_for_translation.jsonl \
  --target output/mentalchat16k_fa.jsonl --allow-partial

# 5. Full run (resume with the same command after an interruption)
py -3 ollama_pipeline/scripts/translate_mentalchat16k_ollama.py \
  --input input/original_dataset/mentalchat16k_en_for_translation.jsonl \
  --output output/mentalchat16k_fa.jsonl \
  --model translategemma:4b
```

Full details: `documentation/EXECUTION_GUIDE.md`.
Design and behavior: `documentation/PIPELINE_OVERVIEW.md`.
Problems: `documentation/TROUBLESHOOTING.md`.
File list and checksums: `documentation/FILE_MANIFEST.md`.
Test evidence: `verification/VERIFICATION_REPORT.md`.

## Current translation status

The Persian dataset is **incomplete**. The 1,702 translated records cover
10.63% of the 16,005 English records. The remaining 14,303 records need a full
pipeline run. Do not call the dataset fully translated before the validator
reports 100% coverage with no structural error.

## Important warnings

- The packaged 1,702-record file uses an **older schema**: `idx` plus the
  Persian fields `instruction`, `input`, `output`, `text`. It has no `*_en`
  keys, no `status`, and no `model`.
- The pipeline writes the **new project schema** with `*_en`, `status`, and
  `model`. Do not append old-schema records to a new-schema file without a
  conversion step. The pipeline skips records whose `idx` is already in the
  output, so the old file cannot be used directly as a resume base.
- The pipeline does not modify the original datasets. It only appends to
  `output/`.
- No secrets are in this package. Ollama runs locally and needs no API key.
- Model weights are not included. Download them with `ollama pull`.
