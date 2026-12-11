# Pipeline overview

## Data flow

```text
ShenLab/MentalChat16K (English, Hugging Face)
        |
        |  export_for_translation.py (project, run by the donor)
        v
input/original_dataset/mentalchat16k_en_for_translation.jsonl   16,005 records
        |
        |  ollama_pipeline/scripts/translate_mentalchat16k_ollama.py
        |    - reads one record
        |    - cache lookup by sha256(prompt_version, model, text)
        |    - Ollama /api/chat, temperature 0.1
        |    - appends the project-schema record
        v
output/mentalchat16k_fa.jsonl  (+ .cache.sqlite3)
        |
        |  translation_schema/validation_rules/validate_output.py
        v
validated Persian dataset -> copy to <project>/data/mentalchat16k_fa.jsonl
```

## Why a separate JSONL and cache

- The JSONL is append-only. A crash loses at most the record being written.
- The cache stores each unique source string once. `text` and `input` are
  identical in this dataset, so the cache removes duplicate model calls.
- The cache key includes the model and the prompt version, so a model change
  cannot silently mix translations from two models.
- The output record stores `status` and `model` for audit.

## The record contract

The script's `build_output_record()` copies the contract from
`translate_dataset.build_output_record()`:

- Persian text in `instruction`, `input`, `output`, `text`.
- English originals in `instruction_en`, `input_en`, `output_en`, `text_en`.
- Other source keys in `<key>_en`.
- `status: "translated"` and `model: "<tag>"`.
- `idx` is copied unchanged.

`data_loader.load_samples_fa()` reads the file without changes, and
`translation_alignment.verify_translation_alignment()` accepts it.

## Resume and repair

Resume has three parts:

1. The output is scanned for completed IDs (`idx:<n>`, or `line:<n>` when the
   source has no `idx`).
2. Records already present are skipped.
3. The cache supplies strings translated in an earlier run.

Repair runs before resume. It keeps valid records, removes unreadable lines,
and saves the old file as `<output>.corrupt-<timestamp>.bak`. Removed records
are translated again; complete records are not duplicated.

## Prompt and model

- Prompt: the `SYSTEM_PROMPT` string in the script, version `1`.
- Default model: `translategemma:4b`.
- Endpoint: `http://localhost:11434`.
- Temperature: 0.1.
- One request per non-empty text field. The 4B model runs locally; speed
  depends on CPU/GPU and text length.

## Scope and limits

- The pipeline translates. It does not judge semantic quality.
  `translation_qa.py` and human review are still required.
- The included 1,702-record Persian file is a partial, old-schema result.
  The pipeline produces a complete, new-schema result only after a full run.
- The package does not include model weights, the Hugging Face dataset cache,
  or the original Git repository.
- Dataset content is sensitive (mental-health conversations). Do not commit
  the JSONL, cache, or backup files to Git, and check the dataset license
  before redistribution.
