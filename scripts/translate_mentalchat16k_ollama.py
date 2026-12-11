#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Translate MentalChat16K JSONL to Persian with a local Ollama model.
Run this on the same computer where Ollama is running.

The output follows the Persian dataset contract already used by the project
(``translate_dataset.build_output_record`` / ``data_loader.load_samples_fa``):

    {"idx": <original id>,
     "instruction": <FA>, "input": <FA>, "output": <FA>, "text": <FA>,
     "instruction_en": <EN>, "input_en": <EN>, "output_en": <EN>,
     "text_en": <EN>,
     "<other source key>_en": <original value>,
     "status": "translated",
     "model": <Ollama model id>}
"""
import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import time
from pathlib import Path

import requests

SYSTEM_PROMPT = """You are an expert English-to-Persian (Farsi) translator.
Translate the supplied text faithfully into natural, clear Persian.
Rules:
- Preserve the complete meaning; do not summarize, omit, add, or interpret.
- Preserve paragraph breaks, lists, quotations, punctuation, and formatting where possible.
- Preserve names, numbers, dates, URLs, and placeholders.
- Use accurate, consistent mental-health and counseling terminology.
- Use respectful, non-stigmatizing language.
- Do not add a diagnosis, advice, warning, or explanation that is not in the source.
- Output ONLY the Persian translation. No preface or commentary.
"""

# Bump this whenever SYSTEM_PROMPT or the request payload changes. Old cache
# entries then stop matching, so a different instruction never reuses them.
PROMPT_VERSION = "1"

# Contract shared with translate_dataset.py / data_loader.py.
SOURCE_FIELDS = ("instruction", "input", "output")
# ``text`` is translated too: the English export carries it, and the Persian
# contract keeps the English copy under ``text_en``.
TEXT_FIELDS = SOURCE_FIELDS + ("text",)
# Recomputed by data_loader at load time; never treated as source content.
DERIVED_META_KEYS = frozenset({"record_hash", "lang", "source"})
STATUS_TRANSLATED = "translated"

CACHE_TABLE = "translations"

# Resume metadata is namespaced so a source record that already has its own
# `_line` (or any other field) is never overwritten.
META_KEY = "__ollama_translator_meta__"
META_TAG = "ollama-translator/1"

# Same locations the rest of the project uses (see export_for_translation.py).
DEFAULT_INPUT = "data/mentalchat16k_en_for_translation.jsonl"
DEFAULT_OUTPUT = "data/mentalchat16k_fa.jsonl"


def cache_key(source, model, prompt_version=None):
    """Key a cached translation by prompt version, model, and source text."""
    version = PROMPT_VERSION if prompt_version is None else prompt_version
    digest = hashlib.sha256()
    for part in (version, model, source):
        digest.update(part.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def open_cache(db_path):
    """Open the SQLite cache, replacing a pre-v2 schema without losing the run.

    Older builds keyed entries on the source text alone, so a new model reused
    a translation made by another model. That table is renamed instead of
    dropped: the file stays readable, and the run starts a clean cache.
    """
    db = sqlite3.connect(str(db_path))
    columns = [row[1] for row in db.execute(f"PRAGMA table_info({CACHE_TABLE})").fetchall()]
    if columns and "cache_key" not in columns:
        db.execute(f"ALTER TABLE {CACHE_TABLE} RENAME TO {CACHE_TABLE}_legacy_v1")
        db.commit()
        print(f"Old cache format found: kept as {CACHE_TABLE}_legacy_v1, "
              "started a new cache", file=sys.stderr)
    db.execute(
        f"CREATE TABLE IF NOT EXISTS {CACHE_TABLE} ("
        "cache_key TEXT PRIMARY KEY, "
        "source TEXT NOT NULL, "
        "model TEXT NOT NULL, "
        "prompt_version TEXT NOT NULL, "
        "target TEXT NOT NULL)"
    )
    db.commit()
    return db


def _free_meta_key(row):
    """Pick a metadata key the output record does not already use."""
    name = META_KEY
    suffix = 1
    while name in row:
        suffix += 1
        name = f"{META_KEY}_{suffix}"
    return name


def attach_line_meta(row, line_no):
    """Store the 1-based input line without touching any original field."""
    row[_free_meta_key(row)] = {"tag": META_TAG, "input_line": line_no}
    return row


def extract_input_line(row):
    """Read our input-line metadata back, ignoring unrelated source data.

    Only keys that start with META_KEY and hold our exact tag count. If a
    source row brought its own copy, the last one written (ours) wins.
    """
    found = None
    for key, value in row.items():
        if not isinstance(key, str) or not key.startswith(META_KEY):
            continue
        if isinstance(value, dict) and value.get("tag") == META_TAG:
            line = value.get("input_line")
            if isinstance(line, int) and not isinstance(line, bool) and line > 0:
                found = line
    return found


def record_id(row, line_no=None):
    """Identify a record the same way when writing and when resuming.

    Records that carry ``idx`` use it. Records without ``idx`` use their
    1-based input line number, stored as namespaced metadata in the output.
    """
    idx = row.get("idx")
    if idx is not None:
        return f"idx:{idx}"
    if line_no is None:
        line_no = extract_input_line(row)
    if line_no is None:
        return None
    return f"line:{line_no}"


def completed_ids(out_path):
    """Read the ids already present in the output file."""
    done = set()
    if not out_path.exists():
        return done
    with out_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if not isinstance(row, dict):
                continue
            rid = record_id(row)
            if rid is not None:
                done.add(rid)
    return done


def build_output_record(row, translations, model):
    """Build one Persian record with the project's existing schema.

    Mirrors ``translate_dataset.build_output_record``: Persian text under the
    plain keys, English originals under ``*_en``, other source keys under
    ``<key>_en``, plus ``status`` and ``model``.
    """
    out = {}
    if row.get("idx") is not None:
        out["idx"] = row["idx"]
    for field in TEXT_FIELDS:
        original = row.get(field)
        out[field] = translations.get(field, "")
        out[field + "_en"] = "" if original is None else original
    for key, value in row.items():
        if key == "idx" or key in TEXT_FIELDS or key in DERIVED_META_KEYS:
            continue
        if key == "status" or key == "model":
            # Never let source data overwrite the contract fields.
            out[key + "_en"] = value
            continue
        out[f"{key}_en"] = value
    out["status"] = STATUS_TRANSLATED
    out["model"] = model
    return out


def repair_output(out_path):
    """Drop unreadable lines from the output, keeping a backup first.

    A run killed mid-write can leave a truncated line and records missing from
    the file. Valid records are kept, broken lines are removed, and the run
    continues. Returns the number of removed lines (0 = nothing to repair).
    """
    if not out_path.exists() or not out_path.stat().st_size:
        return 0
    good: list[str] = []
    broken = 0
    with out_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except Exception:
                broken += 1
                continue
            if not isinstance(row, dict) or record_id(row) is None:
                broken += 1
                continue
            good.append(json.dumps(row, ensure_ascii=False))
    if not broken:
        return 0

    stamp = time.strftime("%Y%m%dT%H%M%S")
    backup = out_path.with_name(f"{out_path.name}.corrupt-{stamp}.bak")
    shutil.copy2(out_path, backup)
    tmp = out_path.with_name(f"{out_path.name}.repair.tmp")
    tmp.write_text(
        "\n".join(good) + ("\n" if good else ""),
        encoding="utf-8",
    )
    os.replace(tmp, out_path)
    print(f"[repair] removed {broken} unreadable line(s); "
          f"original kept at {backup}", file=sys.stderr)
    return broken


def translate(session, base_url, model, source, timeout, retries):
    if not source:
        return source
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Translate this text into Persian:\n\n" + source},
        ],
        "options": {"temperature": 0.1},
    }
    last_error = None
    for attempt in range(retries):
        try:
            r = session.post(
                base_url.rstrip("/") + "/api/chat",
                json=payload,
                timeout=timeout,
            )
            r.raise_for_status()
            data = r.json()
            result = data.get("message", {}).get("content", "").strip()
            if not result:
                raise ValueError("Ollama returned an empty translation")
            return result
        except Exception as exc:
            last_error = exc
            wait = min(60, 2 ** attempt)
            print(f"  Request failed ({attempt + 1}/{retries}): {exc}; retry in {wait}s",
                  file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"Translation failed after {retries} attempts: {last_error}")


def _int_at_least(minimum, label, extra=""):
    def parse(text):
        try:
            value = int(text)
        except (TypeError, ValueError):
            raise argparse.ArgumentTypeError(
                f"{label} must be a whole number, got {text!r}")
        if value < minimum:
            raise argparse.ArgumentTypeError(
                f"{label} must be {minimum} or more{extra}, got {value}")
        return value
    return parse


def main(argv=None):
    ap = argparse.ArgumentParser(description="Translate MentalChat16K JSONL to Persian via Ollama")
    ap.add_argument("--input", default=DEFAULT_INPUT,
                    help=f"Exported English JSONL (default: {DEFAULT_INPUT})")
    ap.add_argument("--output", default=DEFAULT_OUTPUT,
                    help=f"Persian JSONL to append to (default: {DEFAULT_OUTPUT})")
    ap.add_argument("--model", default="translategemma:4b",
                    help="Use the exact model tag shown by `ollama list`")
    ap.add_argument("--url", default="http://localhost:11434")
    ap.add_argument("--timeout", type=_int_at_least(1, "--timeout", " seconds"),
                    default=600,
                    help="Seconds to wait for one request (default: 600)")
    ap.add_argument("--retries", type=_int_at_least(1, "--retries"), default=5,
                    help="Attempts per text before the run stops (default: 5)")
    ap.add_argument("--limit", type=_int_at_least(0, "--limit", " (0 = all records)"),
                    default=0,
                    help="Translate only the first N records (0 = all); useful for a pilot")
    args = ap.parse_args(argv)

    src = Path(args.input)
    out = Path(args.output)
    if not src.is_file():
        raise SystemExit(f"Input file not found: {src.resolve()}")

    # SQLite cache avoids translating repeated strings again and supports resume.
    db_path = Path(str(out) + ".cache.sqlite3")
    out.parent.mkdir(parents=True, exist_ok=True)
    repaired = repair_output(out)
    db = open_cache(db_path)

    session = requests.Session()
    done = completed_ids(out)

    total = sum(1 for _ in src.open("r", encoding="utf-8"))
    target_total = min(total, args.limit) if args.limit else total
    print(f"Records: {total}; this run targets: {target_total}")
    if repaired:
        print(f"Repaired output: {repaired} broken line(s) removed")
    print(f"Model: {args.model} | Ollama: {args.url} | prompt v{PROMPT_VERSION}")
    print("Fields translated: instruction, input, output, text")

    written = 0
    cache_hits = 0
    with src.open("r", encoding="utf-8") as fin, out.open("a", encoding="utf-8") as fout:
        for line_no, line in enumerate(fin, start=1):
            if args.limit and line_no > args.limit:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            rid = record_id(row, line_no)
            if rid in done:
                continue

            translations = {}
            for field in TEXT_FIELDS:
                value = row.get(field)
                if not isinstance(value, str) or not value.strip():
                    translations[field] = ""
                    continue
                key = cache_key(value, args.model)
                cached = db.execute(
                    f"SELECT target FROM {CACHE_TABLE} WHERE cache_key = ?", (key,)
                ).fetchone()
                if cached:
                    cache_hits += 1
                    translations[field] = cached[0]
                else:
                    print(f"  {rid}: translating {field} ({len(value)} chars)")
                    target = translate(session, args.url, args.model, value,
                                       args.timeout, args.retries)
                    db.execute(
                        f"INSERT OR REPLACE INTO {CACHE_TABLE}"
                        "(cache_key, source, model, prompt_version, target)"
                        " VALUES (?, ?, ?, ?, ?)",
                        (key, value, args.model, PROMPT_VERSION, target),
                    )
                    db.commit()
                    translations[field] = target

            translated = build_output_record(row, translations, args.model)
            if row.get("idx") is None:
                # Stable fallback id for resume, tied to the input line number.
                attach_line_meta(translated, line_no)

            fout.write(json.dumps(translated, ensure_ascii=False) + "\n")
            fout.flush()
            written += 1
            if written % 10 == 0:
                print(f"Progress: {len(done) + written}/{target_total} records written")

    db.close()
    print(f"Finished this run. New records: {written}; cache hits: {cache_hits}")
    print(f"Output: {out.resolve()}")
    print("Check the output before using it for research or model training.")


if __name__ == "__main__":
    main()
