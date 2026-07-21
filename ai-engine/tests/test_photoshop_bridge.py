from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.photoshop_bridge import PhotoshopBridgeError, apply_path_result


def result() -> dict:
    return {
        "width": 20,
        "height": 10,
        "paths": [{"points": [{}, {}]}],
        "quality": {"anchorCount": 2},
    }


def test_standalone_import_passes_resolved_source_image_to_bridge(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source image.png"
    source.write_bytes(b"fixture")
    observed: dict = {}

    class Completed:
        returncode = 0
        stdout = json.dumps({"Document": source.name}).encode()

    def fake_run(command, **kwargs):
        observed["command"] = command
        observed["json_path"] = Path(command[command.index("-PathJson") + 1])
        assert observed["json_path"].is_file()
        return Completed()

    monkeypatch.setattr("app.photoshop_bridge.subprocess.run", fake_run)

    response = apply_path_result(result(), str(source))

    assert response["status"] == "applied"
    assert observed["command"][observed["command"].index("-ImagePath") + 1] == str(source.resolve())
    assert not observed["json_path"].exists()


def test_standalone_import_rejects_missing_source_before_starting_photoshop(tmp_path: Path, monkeypatch) -> None:
    called = False

    def fake_run(*_args, **_kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr("app.photoshop_bridge.subprocess.run", fake_run)

    with pytest.raises(PhotoshopBridgeError, match="does not exist"):
        apply_path_result(result(), str(tmp_path / "missing.png"))

    assert called is False
