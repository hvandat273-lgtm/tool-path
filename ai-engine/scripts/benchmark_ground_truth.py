from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ground_truth.evaluate import (
    compare_alpha,
    rasterize_auto_result,
    rasterize_ground_truth,
    save_alpha,
)
from app.schemas import Bounds, ImagePayload, VectorizeRequest
from app.vectorize.vectorize import vectorize_mask


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Benchmark Bezier fitting against an embedded manual path")
    parser.add_argument("ground_truth", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-edge", type=int, default=1536)
    parser.add_argument("--profile", choices=("compact", "jp-client-exact"), default="jp-client-exact")
    parser.add_argument(
        "--include-inactive",
        action="store_true",
        help="Rasterize inactive subpaths too (full drawn geometry, e.g. alphadorn's 370-anchor outline)",
    )
    arguments = parser.parse_args()

    ground_truth = json.loads(arguments.ground_truth.read_text(encoding="utf-8"))
    original_width = int(ground_truth["source"]["width"])
    original_height = int(ground_truth["source"]["height"])
    scale = min(1.0, arguments.max_edge / max(original_width, original_height))
    width = max(1, int(round(original_width * scale)))
    height = max(1, int(round(original_height * scale)))
    reference_alpha = rasterize_ground_truth(
        ground_truth,
        width=width,
        height=height,
        include_inactive=arguments.include_inactive,
    )
    mask = np.where(reference_alpha >= 0.5, 255, 0).astype(np.uint8)
    payload = ImagePayload(
        width=width,
        height=height,
        originalWidth=original_width,
        originalHeight=original_height,
        sourceBounds=Bounds(left=0, top=0, width=original_width, height=original_height),
        pyramidLevel=0,
        channels=3,
        componentSize=8,
        encoding="base64-raw-chunky",
        data="AA==",
    )
    options = VectorizeRequest(
        offsetPx=0,
        anchorDensity="normal",
        accuracy="maximum",
        keepHoles=True,
        minComponentArea=1,
        pathProfile=arguments.profile,
    )
    started = time.perf_counter()
    result = vectorize_mask(
        mask,
        payload,
        options,
        ground_truth["source"]["sha256"],
        source_image=None,
        model_name="ground-truth-oracle",
        segmentation_confidence=1.0,
        alpha=reference_alpha,
    )
    elapsed = time.perf_counter() - started
    candidate_alpha = rasterize_auto_result(result, width=width, height=height)
    comparison = compare_alpha(reference_alpha, candidate_alpha)
    arguments.output.mkdir(parents=True, exist_ok=True)
    save_alpha(arguments.output / "ground-truth-alpha.png", reference_alpha)
    save_alpha(arguments.output / "auto-alpha.png", candidate_alpha)
    cv2.imwrite(str(arguments.output / "ground-truth-mask.png"), mask)
    (arguments.output / "auto-path.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {
        "schemaVersion": "jp-client-oracle-benchmark-v1",
        "source": ground_truth["source"],
        "analysis": {"width": width, "height": height, "scale": scale},
        "profile": arguments.profile,
        "includeInactive": arguments.include_inactive,
        "manual": ground_truth["statistics"],
        "automatic": {
            "subpaths": len(result["paths"]),
            "anchors": result["quality"]["anchorCount"],
            "quality": result["quality"],
        },
        "comparisonAtAnalysisResolution": comparison,
        "elapsedSeconds": round(elapsed, 3),
    }
    (arguments.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
