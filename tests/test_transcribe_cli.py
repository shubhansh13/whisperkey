"""--transcribe: one JSON line per file on stdout, status text on stderr."""

import json
import sys
from types import SimpleNamespace

from whisperkey import __main__ as cli
from whisperkey import engine as engine_mod
from whisperkey.config import Config


class FakeEngine:
    def __init__(self, cfg):
        print("[whisperkey] model ready: fake")

    def transcribe(self, audio, language=None):
        return SimpleNamespace(text=f"said {audio}", language=language or "en")

    def close(self):
        print("[whisperkey] model released")


def _run(monkeypatch, capsys, argv):
    monkeypatch.setattr(engine_mod, "Engine", FakeEngine)

    def load(path, rate):
        if path == "missing.wav":
            raise OSError("cannot open")
        return path

    monkeypatch.setattr(cli, "_load_mono", load)
    code = cli.main(argv)
    out, err = capsys.readouterr()
    return code, out, err


def test_stdout_is_only_json_lines(monkeypatch, capsys):
    code, out, err = _run(monkeypatch, capsys,
                          ["--transcribe", "--language", "tr", "a.wav", "missing.wav", "b.wav"])
    lines = [json.loads(line) for line in out.splitlines()]
    assert code == 0
    assert lines == [
        {"file": "a.wav", "text": "said a.wav", "language": "tr"},
        {"file": "missing.wav", "error": "cannot open"},
        {"file": "b.wav", "text": "said b.wav", "language": "tr"},
    ]
    assert "model ready" in err and "model released" in err
    assert sys.stdout is not sys.stderr


def test_all_failed_is_nonzero(monkeypatch, capsys):
    code, out, _ = _run(monkeypatch, capsys, ["--transcribe", "missing.wav"])
    assert code == 1
    assert json.loads(out)["error"] == "cannot open"


def test_usage_without_files(monkeypatch, capsys):
    code, _, _ = _run(monkeypatch, capsys, ["--transcribe", "--language", "tr"])
    assert code == 2


class OutroEngine(FakeEngine):
    def transcribe(self, audio, language=None):
        return SimpleNamespace(text="Hello. Thanks for watching!", language="en")


def _run_outro(monkeypatch, capsys, argv, cfg=None):
    monkeypatch.setattr(cli.Config, "load", classmethod(lambda c: cfg or Config()))
    monkeypatch.setattr(engine_mod, "Engine", OutroEngine)
    monkeypatch.setattr(cli, "_load_mono", lambda path, rate: path)
    code = cli.main(argv)
    out, _ = capsys.readouterr()
    return code, json.loads(out)


def test_text_is_cleaned_like_dictation(monkeypatch, capsys):
    code, line = _run_outro(monkeypatch, capsys, ["--transcribe", "a.wav"])
    assert code == 0
    assert line["text"] == "Hello."


def test_raw_keeps_the_engine_text(monkeypatch, capsys):
    code, line = _run_outro(monkeypatch, capsys, ["--transcribe", "--raw", "a.wav"])
    assert code == 0
    assert line == {"file": "a.wav", "text": "Hello. Thanks for watching!", "language": "en"}


def test_replacements_from_the_config_are_applied(monkeypatch, capsys):
    cfg = Config(replacements={"hello": "Hi"})
    _, line = _run_outro(monkeypatch, capsys, ["--transcribe", "a.wav"], cfg)
    assert line["text"] == "Hi."
