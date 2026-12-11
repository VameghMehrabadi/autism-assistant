# Input datasets

## `original_dataset/mentalchat16k_en_for_translation.jsonl`

- Source: `ShenLab/MentalChat16K` (Hugging Face), `train` split.
- Exported by the project's `export_for_translation.py`.
- Records: 16,005 (unique `idx`, 0–16083).
- Fields: `idx`, `text`, `instruction`, `input`, `output`.
- Encoding: UTF-8, one JSON object per line.
- 27 records have an empty `input`; all other text fields are non-empty.
- `mentalchat16k_en_for_translation.export_meta.json` records the donor export:
  16,084 source rows, 79 duplicates removed, 16,005 exported, `complete: false`.
- This copy must stay unchanged. Its SHA-256 is in
  `../documentation/FILE_MANIFEST.md`.

## `manually_translated/mentalchat16k_fa.jsonl`

- Donor filename: `C:\Users\sina\Desktop\mental\mentalchat16k_fa.jsonl`.
- Records: 1,702 (unique `idx`, 0–1742). All source IDs exist in the English
  export; 14,303 English IDs are not translated.
- Fields: `idx`, `instruction`, `input`, `output`, `text` (all Persian).
- Encoding: UTF-8, no BOM, CRLF line endings, final newline present.
- All four text fields are non-empty in all 1,702 records.
- `text` equals `input` in all 1,702 records.
- Every record ID is in ascending order; no duplicate or unknown IDs.
- It uses the **old schema**. It has no `*_en`, `status`, or `model` fields.

### Why this file was chosen

The donor machine has no file explicitly marked "manual". These Persian
candidates were found:

| File | Records | Status |
|---|---:|---|
| `Desktop/mental/mentalchat16k_fa.jsonl` | 1,702 | **Chosen: largest complete file** |
| `Desktop/autism-assistant/translation/mentalchat16k_fa.jsonl` | 985 | Earlier partial file (idx 0–1007) |
| `Desktop/mental/second/*.jsonl` | 977 + 8 flagged | Splits derived from the 985-record file, `messages` format |
| `Desktop/mental/mentalchat16k_fa_full.jsonl` | 10 | Test output |
| `Desktop/mental/mentalchat16k_fa_test.jsonl` | 1 | Test output |
| `Desktop/mental/mentalchat16k_fa_1000.jsonl` | 0 | Empty |
| `Desktop/autism-assistant-main/data/mentalchat16k_fa.mock_sample.jsonl` | 250 | Mock data, not a real translation |

The 1,702-record file is the most complete version. A `.cache.sqlite3` file
next to it shows it came from a local Ollama translation run, not from a
commercial API. Keep the file exactly as received: do not rewrite it.
