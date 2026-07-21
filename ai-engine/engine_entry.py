"""PyInstaller-friendly entry point for the local AI Auto Path HTTP engine."""
from __future__ import annotations

import argparse
import json
import os
import secrets
from pathlib import Path
from urllib.parse import urlparse

import uvicorn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Auto Path local engine")
    parser.add_argument("--port", type=int)
    parser.add_argument("--token")
    return parser.parse_args()


def settings_path() -> Path:
    return Path(os.environ.get("APPDATA", Path.home())) / "AI Auto Path" / "desktop.json"


def load_desktop_settings() -> dict:
    try:
        value = json.loads(settings_path().read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def save_desktop_settings(settings: dict) -> None:
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")


def configured_port(settings: dict) -> int:
    try:
        parsed = urlparse(str(settings.get("serviceUrl", "")))
        if parsed.scheme == "http" and parsed.hostname == "127.0.0.1" and parsed.port:
            return parsed.port
    except ValueError:
        pass
    return 8766


def main() -> None:
    args = parse_args()
    settings = load_desktop_settings()
    port = args.port if args.port is not None else configured_port(settings)
    if not 1 <= port <= 65535:
        raise SystemExit("--port must be between 1 and 65535")
    token = str(args.token or os.environ.get("AUTO_PATH_TOKEN") or settings.get("token") or "").strip()
    generated = not token
    if generated:
        token = secrets.token_urlsafe(32)
        settings["token"] = token
        settings.setdefault("serviceUrl", f"http://127.0.0.1:{port}")
        save_desktop_settings(settings)

    os.environ["AUTO_PATH_TOKEN"] = token
    print(f"AI Auto Path Engine: http://127.0.0.1:{port}", flush=True)
    if generated:
        print("A local token was generated and saved for AI-Auto-Path.exe.", flush=True)
    print("Keep this window open while processing images. Press Ctrl+C to stop.", flush=True)
    uvicorn.run("app.main:app", host="127.0.0.1", port=port, log_level="info")


if __name__ == "__main__":
    main()
