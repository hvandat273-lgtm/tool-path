from __future__ import annotations

import json
import sys
from pathlib import Path

import engine_entry


def test_direct_exe_launch_generates_shared_desktop_token(tmp_path: Path, monkeypatch) -> None:
    calls: list[dict] = []
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.delenv("AUTO_PATH_TOKEN", raising=False)
    monkeypatch.setattr(sys, "argv", ["AI-Auto-Path-Engine.exe"])
    monkeypatch.setattr(engine_entry.uvicorn, "run", lambda *args, **kwargs: calls.append({"args": args, **kwargs}))

    engine_entry.main()

    settings = json.loads((tmp_path / "AI Auto Path" / "desktop.json").read_text(encoding="utf-8"))
    assert len(settings["token"]) >= 32
    assert settings["serviceUrl"] == "http://127.0.0.1:8766"
    assert calls == [{"args": ("app.main:app",), "host": "127.0.0.1", "port": 8766, "log_level": "info"}]


def test_direct_exe_launch_reuses_desktop_port_and_token(tmp_path: Path, monkeypatch) -> None:
    settings_path = tmp_path / "AI Auto Path" / "desktop.json"
    settings_path.parent.mkdir(parents=True)
    settings_path.write_text(json.dumps({"serviceUrl": "http://127.0.0.1:8899", "token": "shared-token"}), encoding="utf-8")
    calls: list[dict] = []
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.delenv("AUTO_PATH_TOKEN", raising=False)
    monkeypatch.setattr(sys, "argv", ["AI-Auto-Path-Engine.exe"])
    monkeypatch.setattr(engine_entry.uvicorn, "run", lambda *args, **kwargs: calls.append(kwargs))

    engine_entry.main()

    assert calls[0]["port"] == 8899
    assert engine_entry.os.environ["AUTO_PATH_TOKEN"] == "shared-token"
