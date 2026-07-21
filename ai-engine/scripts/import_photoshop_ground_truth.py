from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ground_truth.photoshop_path import write_ground_truth


def safe_stem(value: str) -> str:
    return re.sub(r"[^\w.-]+", "_", value, flags=re.UNICODE).strip("_") or "sample"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Import embedded Photoshop clipping paths from JPEG files")
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    summaries = []
    for source in arguments.sources:
        destination = arguments.output / f"{safe_stem(source.stem)}.path.json"
        result = write_ground_truth(source, destination)
        summaries.append({
            "source": str(source.resolve()),
            "output": str(destination.resolve()),
            **result["statistics"],
        })
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
