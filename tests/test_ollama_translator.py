"""Tests for scripts/translate_mentalchat16k_ollama.py.

Every provider call is replaced by a fake, so no Ollama request is made and no
dataset text is translated. Source rows are synthetic.
"""
import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "translate_mentalchat16k_ollama.py"
_spec = importlib.util.spec_from_file_location("ollama_translator", SCRIPT)
ott = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ott)


class FakeTranslator:
    """Stand-in for ott.translate that records every call."""

    def __init__(self):
        self.calls = []

    def __call__(self, session, base_url, model, source, timeout, retries):
        self.calls.append((model, source))
        return f"[{model}] {source}"


def _write_src(path, rows):
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def _run(monkeypatch, fake, src, out, model="model-a", extra=()):
    monkeypatch.setattr(ott, "translate", fake)
    monkeypatch.setattr("sys.argv", [
        "translate_mentalchat16k_ollama.py",
        "--input", str(src),
        "--output", str(out),
        "--model", model,
        *extra,
    ])
    ott.main()


def _lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _valid_lines(path):
    """Parse the readable rows only; broken lines are expected in repair tests."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


FULL_ROW = {
    "idx": 0,
    "instruction": "counselor prompt",
    "input": "patient message",
    "output": "counselor response",
    "text": "patient message",
}


# --------------------------------------------------------------- cache ------


def test_cache_key_depends_on_model_and_prompt_version():
    assert ott.cache_key("text", "model-a") != ott.cache_key("text", "model-b")
    assert ott.cache_key("text", "model-a") != ott.cache_key("text", "model-a", "2")
    assert ott.cache_key("text", "model-a") == ott.cache_key("text", "model-a", "1")


def test_second_run_with_same_model_uses_cache(tmp_path, monkeypatch):
    src = _write_src(tmp_path / "en.jsonl", [{"idx": 0, "text": "hello"}])
    out = tmp_path / "fa.jsonl"
    fake = FakeTranslator()

    _run(monkeypatch, fake, src, out, model="model-a")
    assert len(fake.calls) == 1

    out.unlink()  # force the cache lookup path instead of the resume path
    _run(monkeypatch, fake, src, out, model="model-a")
    assert len(fake.calls) == 1, "same model and prompt must reuse the cache"
    assert _lines(out)[0]["text"] == "[model-a] hello"


def test_different_model_does_not_reuse_previous_cache(tmp_path, monkeypatch):
    src = _write_src(tmp_path / "en.jsonl", [{"idx": 0, "text": "hello"}])
    out = tmp_path / "fa.jsonl"
    fake = FakeTranslator()

    _run(monkeypatch, fake, src, out, model="model-a")
    out.unlink()
    _run(monkeypatch, fake, src, out, model="model-b")

    assert [call[0] for call in fake.calls] == ["model-a", "model-b"]
    assert _lines(out)[0]["text"] == "[model-b] hello"


def test_prompt_version_change_invalidates_cache(tmp_path, monkeypatch):
    src = _write_src(tmp_path / "en.jsonl", [{"idx": 0, "text": "hello"}])
    out = tmp_path / "fa.jsonl"
    fake = FakeTranslator()

    _run(monkeypatch, fake, src, out, model="model-a")
    out.unlink()
    monkeypatch.setattr(ott, "PROMPT_VERSION", "2")
    _run(monkeypatch, fake, src, out, model="model-a")

    assert len(fake.calls) == 2, "a new prompt version must not reuse old entries"


def test_old_cache_schema_is_replaced_without_crashing(tmp_path, monkeypatch):
    src = _write_src(tmp_path / "en.jsonl", [{"idx": 0, "text": "hello"}])
    out = tmp_path / "fa.jsonl"
    db_path = Path(str(out) + ".cache.sqlite3")
    old = sqlite3.connect(str(db_path))
    old.execute("CREATE TABLE translations (source TEXT PRIMARY KEY, target TEXT NOT NULL)")
    old.execute("INSERT INTO translations VALUES (?, ?)", ("hello", "سلام"))
    old.commit()
    old.close()

    fake = FakeTranslator()
    _run(monkeypatch, fake, src, out)

    assert len(fake.calls) == 1, "an entry keyed only by source must not be reused"
    with sqlite3.connect(str(db_path)) as db:
        columns = [row[1] for row in db.execute("PRAGMA table_info(translations)")]
        legacy = db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='translations_legacy_v1'"
        ).fetchone()
    assert "cache_key" in columns
    assert legacy is not None


# -------------------------------------------------------------- schema ------


def test_output_uses_the_project_persian_schema(tmp_path, monkeypatch):
    src = _write_src(tmp_path / "en.jsonl", [dict(FULL_ROW)])
    out = tmp_path / "fa.jsonl"
    fake = FakeTranslator()

    _run(monkeypatch, fake, src, out, model="translategemma:4b")
    row = _lines(out)[0]

    assert row["idx"] == 0
    for field in ("instruction", "input", "output", "text"):
        assert row[field] == f"[translategemma:4b] {FULL_ROW[field]}"
        assert row[field + "_en"] == FULL_ROW[field]
    assert row["status"] == "translated"
    assert row["model"] == "translategemma:4b"
    # an export row's `text` equals its input, so it is translated from cache
    assert [call[1] for call in fake.calls].count("patient message") == 1


def test_other_source_metadata_is_preserved(tmp_path, monkeypatch):
    src = _write_src(tmp_path / "en.jsonl", [{
        "idx": 7, "input": "hi", "source_file": "batch.jsonl", "record_hash": "abc",
    }])
    out = tmp_path / "fa.jsonl"
    _run(monkeypatch, FakeTranslator(), src, out)

    row = _lines(out)[0]
    assert row["source_file_en"] == "batch.jsonl"
    # recomputed by data_loader, so it is not copied as source content
    assert "record_hash_en" not in row
    assert row["status"] == "translated"


def test_output_is_accepted_by_translation_alignment(tmp_path, monkeypatch):
    import translation_alignment

    rows = [dict(FULL_ROW), dict(FULL_ROW, idx=1, input="second message",
                                 text="second message")]
    src = _write_src(tmp_path / "mentalchat16k_en_for_translation.jsonl", rows)
    out = tmp_path / "mentalchat16k_fa.jsonl"

    _run(monkeypatch, FakeTranslator(), src, out)
    report = translation_alignment.verify_translation_alignment(src, out)

    assert report["structurally_valid"] is True
    assert report["complete"] is True
    assert report["coverage_pct"] == 100.0
    assert report["status_distribution"] == {"translated": 2}
    assert report["empty_translated_records"] == []


def test_output_is_readable_by_data_loader(tmp_path, monkeypatch):
    import data_loader

    src = _write_src(tmp_path / "en.jsonl", [dict(FULL_ROW)])
    out = tmp_path / "fa.jsonl"

    _run(monkeypatch, FakeTranslator(), src, out)
    row = _lines(out)[0]

    assert data_loader.extract_label_text(row) == "[model-a] patient message"
    fields = data_loader._field_map(row)
    assert fields["input"] == "[model-a] patient message"
    assert fields["output"] == "[model-a] counselor response"


# -------------------------------------------------------------- resume ------


def test_record_with_idx_is_not_translated_again(tmp_path, monkeypatch):
    src = _write_src(tmp_path / "en.jsonl", [
        {"idx": 0, "text": "first"},
        {"idx": 1, "text": "second"},
    ])
    out = tmp_path / "fa.jsonl"
    fake = FakeTranslator()

    _run(monkeypatch, fake, src, out)
    _run(monkeypatch, fake, src, out)

    assert len(fake.calls) == 2
    assert len(_lines(out)) == 2


def test_record_without_idx_is_not_translated_again(tmp_path, monkeypatch):
    src = _write_src(tmp_path / "en.jsonl", [{"text": "no id here"}])
    out = tmp_path / "fa.jsonl"
    fake = FakeTranslator()

    _run(monkeypatch, fake, src, out)
    rows = _lines(out)
    assert len(rows) == 1
    assert rows[0][ott.META_KEY]["input_line"] == 1

    _run(monkeypatch, fake, src, out)
    assert len(fake.calls) == 1, "a record without idx must resume by input line"
    assert len(_lines(out)) == 1


def test_new_record_is_processed_on_next_run(tmp_path, monkeypatch):
    src = _write_src(tmp_path / "en.jsonl", [
        {"idx": 0, "text": "first"},
        {"text": "second without idx"},
    ])
    out = tmp_path / "fa.jsonl"
    fake = FakeTranslator()

    _run(monkeypatch, fake, src, out)
    assert len(fake.calls) == 2

    _write_src(tmp_path / "en.jsonl", [
        {"idx": 0, "text": "first"},
        {"text": "second without idx"},
        {"idx": 2, "text": "third"},
    ])
    _run(monkeypatch, fake, src, out)

    assert len(fake.calls) == 3
    assert len(_lines(out)) == 3
    assert _lines(out)[-1]["text"] == "[model-a] third"


def test_existing_line_field_survives_and_resume_still_works(tmp_path, monkeypatch):
    src = _write_src(tmp_path / "en.jsonl", [{"text": "keep me", "_line": "source value"}])
    out = tmp_path / "fa.jsonl"
    fake = FakeTranslator()

    _run(monkeypatch, fake, src, out)
    first = _lines(out)[0]
    assert first["_line_en"] == "source value", "an original _line must not be lost"
    assert "_line" not in first
    assert first["text"] == "[model-a] keep me"
    meta = first[ott.META_KEY]
    assert meta["tag"] == ott.META_TAG and meta["input_line"] == 1

    _run(monkeypatch, fake, src, out)
    assert len(fake.calls) == 1, "resume must still work for records without idx"
    assert len(_lines(out)) == 1


def test_metadata_key_collision_uses_a_free_name(tmp_path, monkeypatch):
    src = _write_src(tmp_path / "en.jsonl", [{
        "text": "collision",
        ott.META_KEY: {"tag": "someone-elses-data", "input_line": 99},
    }])
    out = tmp_path / "fa.jsonl"
    fake = FakeTranslator()

    _run(monkeypatch, fake, src, out)
    row = _lines(out)[0]
    # the source value is preserved under the project's *_en convention
    assert row[ott.META_KEY + "_en"] == {"tag": "someone-elses-data", "input_line": 99}
    ours = row[ott.META_KEY]
    assert ours["tag"] == ott.META_TAG and ours["input_line"] == 1

    _run(monkeypatch, fake, src, out)
    assert len(fake.calls) == 1
    assert len(_lines(out)) == 1


# --------------------------------------------------------------- repair -----


def test_broken_output_is_repaired_and_backed_up(tmp_path, monkeypatch, capsys):
    src = _write_src(tmp_path / "en.jsonl", [
        {"idx": 0, "input": "first"},
        {"idx": 1, "input": "second"},
        {"idx": 2, "input": "third"},
    ])
    out = tmp_path / "fa.jsonl"
    done_row = {
        "idx": 0, "instruction": "", "input": "[model-a] first",
        "output": "", "text": "", "instruction_en": "", "input_en": "first",
        "output_en": "", "text_en": "", "status": "translated", "model": "model-a",
    }
    with out.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(done_row, ensure_ascii=False) + "\n")
        fh.write("[1, 2, 3]\n")                       # valid JSON, not an object
        fh.write('{"idx": 1, "input": "unfinished')   # truncated, no newline

    fake = FakeTranslator()
    _run(monkeypatch, fake, src, out)

    backups = sorted(tmp_path.glob("fa.jsonl.corrupt-*.bak"))
    assert len(backups) == 1, "a backup of the damaged file must be kept"
    backup_text = backups[0].read_text(encoding="utf-8")
    assert "unfinished" in backup_text and "[1, 2, 3]" in backup_text

    rows = _lines(out)  # every remaining line must be valid JSON
    assert [row["idx"] for row in rows] == [0, 1, 2]
    assert rows[0]["input"] == "[model-a] first", "a complete record is kept"
    assert [call[1] for call in fake.calls] == ["second", "third"]
    assert "removed 2 unreadable line(s)" in capsys.readouterr().err


def test_repair_keeps_cache_and_does_not_duplicate_records(tmp_path, monkeypatch):
    src = _write_src(tmp_path / "en.jsonl", [{"idx": 0, "input": "hello"}])
    out = tmp_path / "fa.jsonl"
    fake = FakeTranslator()

    _run(monkeypatch, fake, src, out)
    with out.open("a", encoding="utf-8") as fh:
        fh.write('{"idx": 9, "input": "brok')   # later crash damage

    _run(monkeypatch, fake, src, out)
    assert len(fake.calls) == 1, "the cached translation is reused after repair"
    assert [row["idx"] for row in _lines(out)] == [0]


# ---------------------------------------------------------------- args ------


@pytest.mark.parametrize("flag,value", [
    ("--limit", "-1"),
    ("--retries", "0"),
    ("--retries", "-2"),
    ("--timeout", "0"),
    ("--timeout", "-5"),
])
def test_invalid_arguments_are_rejected(tmp_path, capsys, flag, value):
    src = _write_src(tmp_path / "en.jsonl", [{"idx": 0, "text": "hello"}])
    argv = ["translate_mentalchat16k_ollama.py", "--input", str(src),
            "--output", str(tmp_path / "fa.jsonl"), flag, value]
    with pytest.raises(SystemExit) as excinfo:
        ott.main(argv)
    assert excinfo.value.code == 2
    assert flag in capsys.readouterr().err
