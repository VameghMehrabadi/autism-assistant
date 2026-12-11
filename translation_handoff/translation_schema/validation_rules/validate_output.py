#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate a Persian translation file against the project schema.

Portable: it needs only the English source export and the Persian output file.
It is read-only and prints aggregate counts, never record text.

Schema checked (same contract as ``translate_dataset.build_output_record``):

    {"idx": <int>,
     "instruction": <FA>, "input": <FA>, "output": <FA>, "text": <FA>,
     "instruction_en": <EN>, "input_en": <EN>, "output_en": <EN>,
     "text_en": <EN>,
     "status": "translated", "model": "<model id>"}

Exit codes: 0 = no structural error, 2 = structural error, 1 = bad arguments.
Use ``--allow-partial`` when the output is a partial run (missing source IDs).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TEXT_FIELDS = ("instruction", "input", "output", "text")
REQUIRED_KEYS = ("idx", *TEXT_FIELDS, *(f + "_en" for f in TEXT_FIELDS),
                 "status", "model")
PERSIAN_RANGES = (
    ("\u0600", "\u06ff"),  # Arabic
    ("\u0750", "\u077f"),  # Arabic Supplement
    ("\u08a0", "\u08ff"),  # Arabic Extended-A
    ("\ufb50", "\ufdff"),  # Arabic Presentation Forms-A
    ("\ufe70", "\ufeff"),  # Arabic Presentation Forms-B
)


def has_persian(text: str) -> bool:
    return any(
        start <= char <= end
        for char in text
        for start, end in PERSIAN_RANGES
    )


def read_jsonl(path: Path) -> tuple[list[dict], int, int]:
    """Return (records, malformed_line_count, blank_line_count)."""
    records: list[dict] = []
    malformed = 0
    blank = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                blank += 1
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if not isinstance(record, dict):
                malformed += 1
                continue
            records.append(record)
    return records, malformed, blank


def as_text(value: object) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def validate(source_path: Path, target_path: Path,
             allow_partial: bool = False) -> dict:
    source_rows, source_malformed, _ = read_jsonl(source_path)
    target_rows, target_malformed, _ = read_jsonl(target_path)

    source_by_id = {
        row["idx"]: row for row in source_rows
        if isinstance(row.get("idx"), int)
    }
    target_ids = [
        row.get("idx") for row in target_rows
        if isinstance(row.get("idx"), int)
    ]
    target_set = set(target_ids)
    duplicate_ids = sorted({i for i in target_ids if target_ids.count(i) > 1})
    unexpected_ids = sorted(target_set - set(source_by_id))
    missing_ids = sorted(set(source_by_id) - target_set)

    missing_keys: list[int] = []
    wrong_original: list[int] = []
    empty_translation: list[int] = []
    unchanged_text: list[int] = []
    no_persian: list[int] = []
    bad_status: list[int] = []
    missing_model: list[int] = []
    bad_idx: list[int] = []

    for position, row in enumerate(target_rows, start=1):
        idx = row.get("idx")
        if not isinstance(idx, int):
            bad_idx.append(position)
            continue
        if idx not in source_by_id:
            continue
        source = source_by_id[idx]

        if any(key not in row for key in REQUIRED_KEYS):
            missing_keys.append(idx)
            continue
        if row.get("status") != "translated":
            bad_status.append(idx)
        if not as_text(row.get("model")).strip():
            missing_model.append(idx)

        for field in TEXT_FIELDS:
            original = as_text(source.get(field))
            translated = as_text(row.get(field))
            kept = as_text(row.get(field + "_en"))
            if kept != original:
                wrong_original.append(idx)
                break
            if original.strip() and not translated.strip():
                empty_translation.append(idx)
                break
            if original.strip() and translated.strip() and translated.strip() == original.strip():
                unchanged_text.append(idx)
            if translated.strip() and not has_persian(translated):
                no_persian.append(idx)

    structural_errors = (
        source_malformed + target_malformed + len(duplicate_ids)
        + len(unexpected_ids) + len(missing_keys) + len(wrong_original)
        + len(empty_translation) + len(bad_idx) + len(bad_status)
        + len(missing_model)
    )
    if missing_ids and not allow_partial:
        structural_errors += len(missing_ids)

    source_count = len(source_by_id)
    report = {
        "source_file": str(source_path),
        "target_file": str(target_path),
        "source_records": source_count,
        "target_records": len(target_rows),
        "target_unique_ids": len(target_set),
        "coverage_pct": round(len(target_set) / source_count * 100, 2)
        if source_count else 0.0,
        "complete": not missing_ids and not unexpected_ids,
        "source_malformed_lines": source_malformed,
        "target_malformed_lines": target_malformed,
        "duplicate_ids": duplicate_ids[:20],
        "unexpected_ids_count": len(unexpected_ids),
        "unexpected_ids_sample": unexpected_ids[:20],
        "missing_ids_count": len(missing_ids),
        "missing_ids_sample": missing_ids[:20],
        "records_missing_required_keys": missing_keys[:20],
        "records_with_wrong_original": wrong_original[:20],
        "records_with_empty_translation": empty_translation[:20],
        "records_without_persian_script": no_persian[:20],
        "records_with_unchanged_english": unchanged_text[:20],
        "records_with_bad_status": bad_status[:20],
        "records_without_model": missing_model[:20],
        "records_with_bad_idx": bad_idx[:20],
        "structural_errors": structural_errors,
        "structural_ok": structural_errors == 0,
        "partial_allowed": allow_partial,
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a Persian translation file against the project schema."
    )
    parser.add_argument("--source", required=True,
                        help="English JSONL export (mentalchat16k_en_for_translation.jsonl)")
    parser.add_argument("--target", required=True,
                        help="Persian JSONL output (mentalchat16k_fa.jsonl)")
    parser.add_argument("--allow-partial", action="store_true",
                        help="do not treat missing source IDs as an error")
    parser.add_argument("--json-report", default=None,
                        help="also write the aggregate report to this JSON file")
    args = parser.parse_args(argv)

    source = Path(args.source)
    target = Path(args.target)
    if not source.is_file():
        print(f"ERROR: source file not found: {source}", file=sys.stderr)
        return 1
    if not target.is_file():
        print(f"ERROR: target file not found: {target}", file=sys.stderr)
        return 1

    report = validate(source, target, allow_partial=args.allow_partial)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.json_report:
        Path(args.json_report).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0 if report["structural_ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
