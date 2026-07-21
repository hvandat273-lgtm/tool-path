from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path


class PhotoshopBridgeError(RuntimeError):
    pass


def apply_path_result(result: dict, image_path: str | None = None) -> dict:
    """Write a completed engine result into the active Photoshop 2022 document."""
    project_root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
    script = project_root / "scripts" / "apply-path-to-photoshop.ps1"
    if not script.is_file():
        raise PhotoshopBridgeError(f"Photoshop bridge script is missing: {script}")

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".json",
            prefix="auto-path-",
            encoding="utf-8",
            delete=False,
        ) as handle:
            json.dump(result, handle, ensure_ascii=True)
            temporary_path = Path(handle.name)

        command = [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(script),
                "-PathJson",
                str(temporary_path),
                "-AsJson",
            ]
        if image_path:
            source = Path(image_path).expanduser().resolve()
            if not source.is_file():
                raise PhotoshopBridgeError(f"Source image does not exist: {source}")
            command.extend(["-ImagePath", str(source)])

        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=30,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        output = completed.stdout.decode(errors="replace").strip()
        if completed.returncode != 0:
            raise PhotoshopBridgeError(output or f"Photoshop bridge exited with code {completed.returncode}")
        return {
            "status": "applied",
            "pathName": "AI Auto Path",
            "subPathCount": len(result.get("paths", [])),
            "anchorCount": result.get("quality", {}).get("anchorCount", 0),
        }
    except subprocess.TimeoutExpired as error:
        raise PhotoshopBridgeError("Photoshop did not respond within 30 seconds") from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
