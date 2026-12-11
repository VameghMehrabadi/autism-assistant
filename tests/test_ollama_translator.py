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
    """Parse the readable rows only; a half-written line is expected here."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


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
    assert first["_line"] == "source value", "an original _line must not be overwritten"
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
    assert row[ott.META_KEY] == {"tag": "someone-elses-data", "input_line": 99}
    ours = row[ott.META_KEY + "_2"]
    assert ours["tag"] == ott.META_TAG and ours["input_line"] == 1

    _run(monkeypatch, fake, src, out)
    assert len(fake.calls) == 1
    assert len(_lines(out)) == 1


def test_non_object_or_truncated_output_lines_are_ignored(tmp_path, monkeypatch):
    src = _write_src(tmp_path / "en.jsonl", [
        {"text": "first"},
        {"text": "second"},
        {"text": "third"},
    ])
    out = tmp_path / "fa.jsonl"
    fake = FakeTranslator()

    with out.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({"idx": 0, "text": "ignored anyway"}) + "\n")
        fh.write("[1, 2, 3]\n")                       # valid JSON, not an object
        fh.write('{"text": "unfinished')              # truncated, no newline

    _run(monkeypatch, fake, src, out)

    assert len(fake.calls) == 3
    translated = [row["text"] for row in _valid_lines(out)
                  if isinstance(row, dict) and str(row.get("text", "")).startswith("[model-a]")]
    assert translated == ["[model-a] first", "[model-a] second", "[model-a] third"]


def test_malformed_output_line_does_not_stop_resume(tmp_path, monkeypatch):
    src = _write_src(tmp_path / "en.jsonl", [
        {"idx": 0, "text": "first"},
        {"idx": 1, "text": "second"},
    ])
    out = tmp_path / "fa.jsonl"
    fake = FakeTranslator()

    with out.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({"idx": 0, "text": "done"}) + "\n")
        fh.write('{"idx": 1, "text": "cut off\n')

    _run(monkeypatch, fake, src, out)

    assert len(fake.calls) == 1, "only the unfinished record is translated"
    rows = _valid_lines(out)
    assert [row["idx"] for row in rows if "idx" in row] == [0, 1]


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
