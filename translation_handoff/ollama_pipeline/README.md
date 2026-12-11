# Ollama pipeline

## `scripts/translate_mentalchat16k_ollama.py`

This is the project's local translator from branch
`feature/ollama-translator-docs`, commit `715ffdd` (PR #43). It is unchanged.

What it does:

1. Reads the English JSONL from `--input`.
2. Repairs a broken output file first (see below).
3. Opens a SQLite cache next to the output: `<output>.cache.sqlite3`.
4. Skips records whose `idx` (or input line, when `idx` is absent) is already
   in the output.
5. For each of `instruction`, `input`, `output`, `text`, looks up the cache,
   then calls Ollama `POST /api/chat` with temperature 0.1.
6. Writes one record in the project schema and flushes it.
7. Appends, so an interrupted run continues from the last complete record.

Cache key: SHA-256 of `(PROMPT_VERSION, model, source_text)`. A translation
from another model or an older prompt is not reused. Pre-PR caches are renamed
to `translations_legacy_v1`.

Resume metadata: records without `idx` get a namespaced
`__ollama_translator_meta__` object with `{"tag": "ollama-translator/1",
"input_line": N}`. A source field with that name is never overwritten.

Repair: if a killed run left a truncated line, the script copies the old file
to `<output>.corrupt-<timestamp>.bak`, removes only unreadable lines, then
continues. Complete records are not repeated.

Exit behavior: a failed text is retried (`--retries`, default 5) with
exponential backoff. After the last attempt the run stops with an error; the
cache keeps every completed string, so the next run continues.

## `prompts/`

- `translation_prompt.txt` is the exact `SYSTEM_PROMPT` string from the
  script (622 bytes). Change it only together with `PROMPT_VERSION`.
- `semantic_persian_translation.txt` is the project's original semantic
  translation prompt, used by the hosted `translate_dataset.py` path. It is
  included for the project record; this pipeline does not read it.

## `config/`

- `config.example.env` lists the settings.
- `run_from_handoff_root.sh` and `run_from_handoff_root.bat` call the script
  with handoff-relative paths.

The script itself has defaults `data/...` from the original project. Always
pass `--input` and `--output` from this package, as the helpers do.

## `requirements.txt`

```
requests>=2.31.0
```

The translator needs no other third-party package. Python 3.10 or newer.

## Model

Default: `translategemma:4b`. It is a 4B translation model distributed through
Ollama. Model weights are **not** in this package. Get them with:

```bash
ollama pull translategemma:4b
```

You may use another Ollama model with `--model <tag>`. Use the exact tag from
`ollama list`. A different tag uses a separate cache key, so no old
translation is reused.
