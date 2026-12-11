# Verification report

Prepared: 2026-12-11
Package: `translation_handoff/`
Verified on the donor computer (Windows, Git Bash, Python 3.13.15).

## 1. Result summary

| Check | Result |
|---|---|
| Three essential components located | Yes |
| Package complete and portable | Yes, with the limits in section 8 |
| Python files compile | Yes (4 files: translator, validator, alignment, `translate_dataset.py`) |
| Real Ollama pilot (2 records) | **Passed**; 2 records written, 5 model calls, 3 cache hits |
| Pilot schema validation | **Passed**; exit 0, `structural_ok: true`, 0 structural errors |
| Resume test | **Passed**; second run wrote 0 records and made 0 new calls |
| Corrupt-line repair test | **Passed**; 1 broken line removed, backup created, 2 valid records kept |
| Shell helper from handoff root | **Passed**; ran to a no-op resume |
| Validator on the old-schema manual file | Exit 2, as expected; 1,702 records lack the new keys |
| Full dataset translation | **Not run** (explicit restriction) |
| Windows `.bat` helper | **Not executed**; content reviewed only |
| Model quality / semantic QA | **Not measured** |

## 2. Component versions

| Component | Version | Evidence |
|---|---|---|
| Project schema | `release/main` `5349b80` + PR #43 `715ffdd` | `git show feature/ollama-translator-docs:<file>` matches every packaged project file byte for byte |
| Ollama pipeline | commit `715ffdd`, prompt version `1` | Packaged script SHA-256 equals `git show feature/ollama-translator-docs:scripts/translate_mentalchat16k_ollama.py` |
| Manual Persian dataset | donor file `Desktop/mental/mentalchat16k_fa.jsonl`, 5 Dec 2025 05:40 | Copy SHA-256 equals the donor file |

No file on the donor machine is explicitly named "manual". The 1,702-record
file is the largest complete Persian dataset and was selected. Other
candidates are listed in `input/README.md`; the 985-record file and its splits
are older and smaller.

## 3. Dataset counts

| Dataset | Records | Unique `idx` | Range | Malformed JSONL | Notes |
|---|---:|---:|---|---:|---|
| English source | 16,005 | 16,005 | 0–16,083 | 0 | 27 records have empty `input`; all other text fields non-empty |
| Manual Persian | 1,702 | 1,702 | 0–1,742 | 0 | 14,303 source IDs missing; all fields non-empty; `text == input` in all records |
| Coverage | 10.63% | | | | Not a complete dataset |

The English export metadata records 16,084 source rows, 79 duplicates removed,
16,005 exported, `complete: false`.

## 4. SHA-256 checksums

| File | SHA-256 |
|---|---|
| `input/original_dataset/mentalchat16k_en_for_translation.jsonl` | `7b25ef312c00ca69ce560bdbd873df17b1244797130968f56a50b9ad01e8c54c` |
| `input/manually_translated/mentalchat16k_fa.jsonl` | `6a41da8b1cef0ed4053dacad569033ac337d0c1256ed73d2fa583334b32c8140` |
| `ollama_pipeline/scripts/translate_mentalchat16k_ollama.py` | `3b8706da6b87f7f0cd9677c7961cff3a4bc25f391b6a3fd5e42ce787a8d19cb3` |

Every packaged file has a checksum in `verification/checksums.sha256` and in
`documentation/FILE_MANIFEST.md`. The two dataset copies were compared with
their originals after copying: the hashes match, so the copies are identical.

## 5. Dependencies and model

| Item | Value |
|---|---|
| Python | 3.13.15 (tested); 3.10 or newer required |
| Python package | `requests` 2.34.2 installed; requirement `requests>=2.31.0` |
| Ollama | Installed; server responded on `http://localhost:11434` |
| Model | `translategemma:4b`, 4.3B parameters, Q4_K_M, 2,931,315,178 bytes |
| Model download | `ollama pull translategemma:4b` (weights not included) |
| API key | None |

## 6. Independent execution evidence

Commands ran from `translation_handoff/`.

1. **Compile:** `py -3 -m py_compile` on the translator, validator, alignment
   module, and `translate_dataset.py`. Exit 0.

2. **Real pilot:** 
   `py -3 ollama_pipeline/scripts/translate_mentalchat16k_ollama.py --input input/original_dataset/mentalchat16k_en_for_translation.jsonl --output output/mentalchat16k_fa.jsonl --model translategemma:4b --limit 2`
   Exit 0. Log: `verification/pilot_run.log`. Result: 2 new records, 5 model
   calls, 3 cache hits. The output had the exact keys
   `idx, instruction, instruction_en, input, input_en, output, output_en, text,
   text_en, status, model`, with `status: translated` and
   `model: translategemma:4b`. Persian text was present in all four fields.

3. **Pilot validation:** `validate_output.py --allow-partial`.
   Exit 0; `structural_ok: true`, `structural_errors: 0`,
   `target_malformed_lines: 0`, `coverage_pct: 0.01`, `complete: false`.
   Report: `verification/pilot_validation.json`.

4. **Resume:** ran the same command again. Result:
   `New records: 0; cache hits: 0`. No duplicate record was written.

5. **Repair:** appended a truncated JSON line to the pilot output, then reran.
   The script printed `removed 1 unreadable line(s)`, created
   `mentalchat16k_fa.jsonl.corrupt-20261211T183556.bak`, kept the 2 valid
   records, and wrote 0 new records. The backup and the pilot output were
   deleted after the test; the shipped `output/` contains only `.gitkeep`.

6. **Validator on the manual file:** exit 2. It reported 1,702 records, 0
   malformed lines, 0 duplicate/unknown IDs, 14,303 missing IDs, and
   `records_missing_required_keys` for the old schema. This is expected and
   confirms the schema difference. Report:
   `verification/manual_file_validation.json`.

7. **Shell helper:** `bash ollama_pipeline/config/run_from_handoff_root.sh 2`
   ran from the handoff root and resumed with 0 new records. All paths resolved
   from the package folder.

The Windows `.bat` helper was not executed. Its commands mirror the tested
shell helper.

## 7. Portability checks

- No absolute donor path in any script, config, or documentation file. A
  search for `C:\Users` and `/c/Users` found no match.
- The translator imports only the standard library and `requests`.
- The validator imports only the standard library.
- `translation_alignment.py` is self-contained for its core function.
- `translation_qa.py` is included as project reference. It imports the full
  project (`config`, `license_guard`, `data_validation`, `storage_security`),
  so it is not runnable inside the handoff folder alone.
- The pipeline script is the project file unchanged. Paths are supplied by
  command-line flags and the two helper scripts.
- `input/original_dataset/...export_meta.json` contains the donor file path as
  provenance metadata. No script reads it.

## 8. Known limitations and missing items

1. **The Persian dataset is incomplete.** 14,303 of 16,005 records are not
   translated. The receiving developer must run the full pipeline.
2. **The manual file uses the old schema.** It lacks `*_en`, `status`, and
   `model`. Do not use it directly as a resume base for new-schema output.
3. **No human-labelled "manual" file was found.** The selected file is the
   most complete one, but its provenance is a local Ollama run (a cache file
   exists next to it). If the sender has a different human-translated file, it
   must replace this one.
4. **Semantic quality is not verified.** Structural validation passes for the
   2-record pilot. It does not prove translation accuracy. Review samples and
   run the project QA on the final file.
5. **No full-run timing measurement.** Time depends on CPU/GPU and record
   length. A 4.3B model on CPU can take many hours for 16,005 records.
6. **Model weights are not included.** Download them with Ollama.
7. **Sensitive content.** The package contains mental-health conversation
   data. Do not commit it to Git, and check the dataset license before
   redistribution.

## 9. Exact commands for the receiving developer

```bash
cd translation_handoff
py -3 -m pip install -r ollama_pipeline/requirements.txt
ollama serve
ollama pull translategemma:4b

# pilot
py -3 ollama_pipeline/scripts/translate_mentalchat16k_ollama.py \
  --input input/original_dataset/mentalchat16k_en_for_translation.jsonl \
  --output output/mentalchat16k_fa.jsonl \
  --model translategemma:4b --limit 2

# validate partial
py -3 translation_schema/validation_rules/validate_output.py \
  --source input/original_dataset/mentalchat16k_en_for_translation.jsonl \
  --target output/mentalchat16k_fa.jsonl --allow-partial

# full run; repeat the same command to resume
py -3 ollama_pipeline/scripts/translate_mentalchat16k_ollama.py \
  --input input/original_dataset/mentalchat16k_en_for_translation.jsonl \
  --output output/mentalchat16k_fa.jsonl \
  --model translategemma:4b

# final validation; require 100% coverage and structural_ok=true
py -3 translation_schema/validation_rules/validate_output.py \
  --source input/original_dataset/mentalchat16k_en_for_translation.jsonl \
  --target output/mentalchat16k_fa.jsonl \
  --json-report output/validation_report.json
```

Then copy `output/mentalchat16k_fa.jsonl` to the project's
`data/mentalchat16k_fa.jsonl` and run the project QA.
