# Troubleshooting

## `Connection refused` or `Failed to connect to Ollama`

The script calls `http://localhost:11434`. Start the server:

```bash
ollama serve
```

Then test:

```bash
curl http://localhost:11434/api/tags
```

If Ollama uses another port, pass `--url http://localhost:<port>`.

## `model "..." not found`

The tag is wrong or the model is not downloaded.

```bash
ollama list
ollama pull translategemma:4b
```

Pass the exact tag shown by `ollama list`, including the version suffix if
present.

## `Input file not found`

Run the command from `translation_handoff/`, or use an absolute path. Confirm:

```bash
ls input/original_dataset/mentalchat16k_en_for_translation.jsonl
```

## The run stops with `Translation failed after N attempts`

Ollama returned an error or an empty translation. The cache keeps all
completed strings.

1. Check that Ollama still runs and the model is loaded.
2. Check free RAM/VRAM. A 4B model needs several GB.
3. Rerun the same command. It resumes.
4. If one text always fails, raise `--timeout` (for example `--timeout 1200`)
   or lower `--retries` to fail faster.

## Output has a broken last line

The script repairs it on the next start:

- saves `<output>.corrupt-<timestamp>.bak`
- keeps every valid record
- removes only unreadable lines
- translates the removed records again

Do not edit the JSONL by hand.

## The output has fewer records than expected

A text failed after all retries, or the run was stopped. Run the same command
again. The log shows `skipped`/failed counts. Check
`Finished this run. New records: ...; cache hits: ...`.

## The cache is large or from another model

The cache is safe to keep. Entries from another model are not reused because
the model tag is part of the key. To rebuild it, move the `.cache.sqlite3`
file out of the folder; the next run translates again.

## `UnicodeDecodeError` or strange characters

All files must be UTF-8. Do not open and save the JSONL in an editor that
changes the encoding. Check the output preview with:

```bash
py -3 -c "print(open('output/mentalchat16k_fa.jsonl', encoding='utf-8').readline()[:200])"
```

## `Permission denied` on Windows

Close editors that hold the output or cache file. The script needs write
access to `output/`.

## The validator reports missing IDs

That is normal for a partial run. Use `--allow-partial`. For a full run,
finish the translation and validate again.

## The validator reports `records_missing_required_keys`

The file is not in the project schema. The included 1,702-record manual file
is old-schema and will fail this check. The pipeline output must pass it.

## `records_with_unchanged_english`

Some source strings are names, labels, or codes and stay unchanged. Review the
sample IDs in the report. Replace a translation only through the normal
pipeline, not with a text editor.

## Slow translation

- Use a GPU if available; Ollama uses it automatically.
- Keep `--timeout` high enough for long records.
- Do not run many parallel jobs against one Ollama server.
- `translategemma:4b` is a compromise between speed and quality. A larger
  model is slower but may translate better. A different tag starts a separate
  cache namespace.

## Out of disk space

The full output and cache can take hundreds of MB. Keep at least 2 GB free.
Delete old `.bak` files only after you confirm the repaired output is valid.
