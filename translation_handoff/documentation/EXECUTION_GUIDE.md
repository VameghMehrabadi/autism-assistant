# Execution guide

All commands start in the `translation_handoff/` folder.

## 1. Requirements

| Item | Value |
|---|---|
| Python | 3.10 or newer (tested with 3.13.15) |
| Python package | `requests>=2.31.0` |
| Ollama | Installed and running on `http://localhost:11434` |
| Model | `translategemma:4b` (or another exact tag from `ollama list`) |
| Disk | English source 56.9 MB, manual file 7.3 MB. Reserve several hundred MB for the full output and cache. |
| Network | Only for the one-time `ollama pull` and pip install. Translation itself is local. |

No API key, password, or token is needed.

## 2. Install

```bash
py -3 -m pip install -r ollama_pipeline/requirements.txt
```

If `py -3` is not available, use `python` or `python3`.

## 3. Install and start Ollama

Install Ollama from <https://ollama.com/download>, then:

```bash
ollama serve
```

Keep that terminal open, or use the Ollama desktop app. In a second terminal:

```bash
ollama pull translategemma:4b
ollama list
```

`ollama list` must show the exact tag you pass to `--model`.

Check the server:

```bash
curl http://localhost:11434/api/tags
```

## 4. Pilot run (2 records)

```bash
py -3 ollama_pipeline/scripts/translate_mentalchat16k_ollama.py \
  --input input/original_dataset/mentalchat16k_en_for_translation.jsonl \
  --output output/mentalchat16k_fa.jsonl \
  --model translategemma:4b \
  --limit 2
```

Expected output:

- `Records: 16005; this run targets: 2`
- one line per field being translated
- `Finished this run. New records: 2`

Windows Command Prompt: use
`ollama_pipeline\config\run_from_handoff_root.bat 2` instead.

## 5. Validate the pilot

```bash
py -3 translation_schema/validation_rules/validate_output.py \
  --source input/original_dataset/mentalchat16k_en_for_translation.jsonl \
  --target output/mentalchat16k_fa.jsonl \
  --allow-partial
```

Exit code 0 and `"structural_ok": true` mean the schema is correct.
`"complete": false` is expected for a partial run.

## 6. Full run

Same command without `--limit` (or with `--limit 0`):

```bash
py -3 ollama_pipeline/scripts/translate_mentalchat16k_ollama.py \
  --input input/original_dataset/mentalchat16k_en_for_translation.jsonl \
  --output output/mentalchat16k_fa.jsonl \
  --model translategemma:4b
```

Or:

```bash
bash ollama_pipeline/config/run_from_handoff_root.sh 0
ollama_pipeline\config\run_from_handoff_root.bat 0
```

The run prints progress every 10 records. It can take many hours on a CPU.
Keep the computer awake and the Ollama server running.

## 7. Resume after a stop

Run the **same full command** again. Do not delete the output or the cache.

- Complete records are skipped.
- Cached strings are reused.
- A truncated last line is repaired automatically, with a `.bak` backup.

To start from zero, move the output and cache out of the folder first. Do not
delete the inputs.

## 8. Validate the full output

```bash
py -3 translation_schema/validation_rules/validate_output.py \
  --source input/original_dataset/mentalchat16k_en_for_translation.jsonl \
  --target output/mentalchat16k_fa.jsonl \
  --json-report output/validation_report.json
```

Requirements for acceptance:

- exit code 0
- `"structural_ok": true`
- `"coverage_pct": 100.0`
- `"complete": true`
- `"structural_errors": 0`

Warnings (`records_with_unchanged_english`, `records_without_persian_script`)
need human review. They do not all mean failure: names and short labels may
stay in English.

## 9. Use the result in the project

Copy the validated file into the project:

```bash
cp output/mentalchat16k_fa.jsonl <project>/data/mentalchat16k_fa.jsonl
```

`config.PERSIAN_DATASET_PATH` already points to `data/mentalchat16k_fa.jsonl`.
Then, in the project folder:

```bash
py -3 translation_qa.py --file data/mentalchat16k_fa.jsonl
py -3 translation_alignment.py \
  --source data/mentalchat16k_en_for_translation.jsonl \
  --target data/mentalchat16k_fa.jsonl
```

`translation_qa.py` needs the full project (its other modules and config).

## 10. What not to include in Git

Never commit:

- `output/*.jsonl`
- `output/*.cache.sqlite3`
- `output/*.corrupt-*.bak`
- copied datasets in `data/`

These files contain mental-health conversation text.
