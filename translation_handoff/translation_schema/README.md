# Translation schema

## `project_schema/`

Authoritative project files from `release/main` (`5349b80`) and PR #43
(`715ffdd`):

| File | Purpose |
|---|---|
| `translate_dataset.py` | Defines `build_output_record()`, `SOURCE_FIELDS`, statuses, and the hosted-provider translator. The output contract comes from here. |
| `data_loader.py` | Loads the Persian JSONL. `_field_map` reads `instruction`/`input`/`output`; it falls back to `text`. |
| `translation_qa.py` | Project QA for structure, duplicates, empty fields, script, and length ratios. Reference only: it imports the full project (`config`, `license_guard`, `data_validation`, `storage_security`). |
| `config.py` | Project paths and defaults (`PERSIAN_DATASET_PATH`, dataset fields). |
| `export_for_translation.py` | Builds the English export used as pipeline input. |

## Exact Persian output schema

One JSON object per line:

```json
{
  "idx": 0,
  "instruction": "<Persian>",
  "input": "<Persian>",
  "output": "<Persian>",
  "text": "<Persian>",
  "instruction_en": "<English original>",
  "input_en": "<English original>",
  "output_en": "<English original>",
  "text_en": "<English original>",
  "status": "translated",
  "model": "translategemma:4b"
}
```

Rules, from `translate_dataset.build_output_record()` and
`data_loader.load_samples_fa()`:

1. `idx` keeps the source record ID.
2. `instruction`, `input`, `output`, and `text` hold Persian text.
3. `instruction_en`, `input_en`, `output_en`, and `text_en` hold the exact
   English source strings.
4. Any other source key is stored as `<key>_en`. The current source has no
   other keys.
5. `status` is `"translated"` for accepted records. The project also defines
   `flagged` and `empty_source` for its hosted engine; this pipeline writes
   only `translated`.
6. `model` is the exact Ollama model tag.
7. The loader skips records whose `status` is not `"translated"`; keep the
   value exact.
8. UTF-8 without BOM, one object per line, final newline.

## `validation_rules/`

| File | Purpose |
|---|---|
| `validate_output.py` | Portable, read-only schema and coverage check. It needs only Python. Run it on any partial or full output. |
| `translation_alignment.py` | Project source-to-Persian alignment check (Issue #6). Its core function `verify_translation_alignment()` is self-contained. |
| `test_ollama_translator.reference.py` | The pipeline's unit tests from PR #43. They use a fake translator and need `pytest`. They are reference evidence, not part of the run. |

### Run the validator

```bash
py -3 translation_schema/validation_rules/validate_output.py \
  --source input/original_dataset/mentalchat16k_en_for_translation.jsonl \
  --target output/mentalchat16k_fa.jsonl \
  --allow-partial
```

- Exit 0: no structural error. Warnings may still be present.
- Exit 2: structural error (bad JSON, missing keys, wrong `*_en`, empty
  translation, duplicate or unexpected ID, bad `status`/`model`).
- Without `--allow-partial`, missing source IDs are an error.
- `--json-report report.json` writes the same aggregate report to a file.
- The report never prints conversation text.

The validator checks the 27 source records with an empty `input` correctly: an
empty source field may have an empty Persian field.
