"""Hand-style quality report across the 4 JP client ground-truth cases.

Runs, for every ``*.path.json`` in ``datasets/ground-truth/jp-client-samples``:

1. Pen-Tool style statistics of the hand path itself (``analyze_path_style``),
2. the oracle benchmark (rasterize the hand path -> ``vectorize_mask`` ->
   compare back against the hand path), including inactive subpaths so the
   full drawn geometry is measured (PLAN_HAND_STYLE_QUALITY.md Phase 0),
3. fingerprint acceptance gates from the plan's spec section 2.

Usage:
    python scripts/hand_style_report.py [--max-edge 0] [--skip-oracle]
        [--cases alphadorn,image7753] [--output datasets/reports]

``--max-edge 0`` (default) analyses at native resolution as jp-client-exact
requires; pass e.g. ``--max-edge 2500`` for a faster smoke run with the
``compact`` profile (jp-client-exact refuses downsampled analysis).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyze_path_style import analyze  # noqa: E402  (sibling script import)
from app.ground_truth.evaluate import (  # noqa: E402
    compare_alpha,
    rasterize_auto_result,
    rasterize_ground_truth,
)
from app.schemas import Bounds, ImagePayload, VectorizeRequest  # noqa: E402
from app.vectorize.vectorize import VectorizationError, vectorize_mask  # noqa: E402

SAMPLES = Path(__file__).resolve().parents[2] / "datasets" / "ground-truth" / "jp-client-samples"

# PLAN_HAND_STYLE_QUALITY.md section 2.1 fingerprint spec.
FINGERPRINT_GATES = {
    "sTwistFraction": lambda s: s["sTwistFraction"] <= 0.02,
    "tinyGapSegments": lambda s: s["tinyGapSegments"] == 0,
    "zeroHandleSideFraction": lambda s: 0.18 <= s["zeroHandleSideFraction"] <= 0.36,
    "handleLengthOverChordMedian": lambda s: 0.34 <= s["handleLengthOverChord"]["median"] <= 0.49,
}


def fingerprint(stats: dict[str, Any]) -> dict[str, Any]:
    gates = {name: bool(gate(stats)) for name, gate in FINGERPRINT_GATES.items()}
    return {
        "gates": gates,
        "passed": sum(gates.values()),
        "total": len(gates),
        "values": {
            "sTwistFraction": stats["sTwistFraction"],
            "tinyGapSegments": stats["tinyGapSegments"],
            "zeroHandleSideFraction": stats["zeroHandleSideFraction"],
            "handleLengthOverChordMedian": stats["handleLengthOverChord"]["median"],
            "anchors": stats["anchors"],
            "subpaths": stats["subpaths"],
            "chordPxMedian": stats["chordPx"]["median"],
        },
    }


def run_oracle(
    ground_truth: dict[str, Any],
    *,
    max_edge: int,
    profile: str,
    include_inactive: bool,
) -> dict[str, Any]:
    original_width = int(ground_truth["source"]["width"])
    original_height = int(ground_truth["source"]["height"])
    scale = 1.0 if max_edge <= 0 else min(1.0, max_edge / max(original_width, original_height))
    width = max(1, int(round(original_width * scale)))
    height = max(1, int(round(original_height * scale)))
    reference_alpha = rasterize_ground_truth(
        ground_truth, width=width, height=height, include_inactive=include_inactive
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
        pathProfile=profile,
    )
    started = time.perf_counter()
    try:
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
    except VectorizationError as error:
        return {
            "ok": False,
            "error": str(error),
            "elapsedSeconds": round(time.perf_counter() - started, 3),
            "analysis": {"width": width, "height": height, "scale": scale},
        }
    elapsed = time.perf_counter() - started
    candidate_alpha = rasterize_auto_result(result, width=width, height=height)
    comparison = compare_alpha(reference_alpha, candidate_alpha)
    return {
        "ok": True,
        "elapsedSeconds": round(elapsed, 3),
        "analysis": {"width": width, "height": height, "scale": scale},
        "autoQuality": result["quality"],
        "autoStyle": fingerprint(analyze(result)),
        "comparisonVsHand": comparison,
        "result": result,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-edge", type=int, default=0, help="0 = native resolution")
    parser.add_argument("--profile", choices=("compact", "jp-client-exact"), default="jp-client-exact")
    parser.add_argument("--skip-oracle", action="store_true", help="style stats only, no vectorize")
    parser.add_argument("--active-only", action="store_true", help="exclude inactive subpaths")
    parser.add_argument("--cases", default="", help="comma-separated substring filters")
    parser.add_argument("--output", type=Path, default=SAMPLES.parents[1] / "reports")
    arguments = parser.parse_args()

    stamp = _dt.date.today().isoformat()
    out_dir = arguments.output / f"hand-style-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    filters = [item.strip() for item in arguments.cases.split(",") if item.strip()]

    cases = []
    for gt_file in sorted(SAMPLES.glob("*.path.json")):
        if filters and not any(needle in gt_file.name for needle in filters):
            continue
        ground_truth = json.loads(gt_file.read_text(encoding="utf-8"))
        hand_stats = analyze(ground_truth)
        entry: dict[str, Any] = {
            "case": gt_file.stem.replace(".path", ""),
            "file": gt_file.name,
            "source": {
                "width": ground_truth["source"]["width"],
                "height": ground_truth["source"]["height"],
            },
            "manualStatistics": ground_truth["statistics"],
            "handStyle": fingerprint(hand_stats),
        }
        if not arguments.skip_oracle:
            oracle = run_oracle(
                ground_truth,
                max_edge=arguments.max_edge,
                profile=arguments.profile,
                include_inactive=not arguments.active_only,
            )
            result = oracle.pop("result", None)
            if result is not None:
                case_dir = out_dir / entry["case"]
                case_dir.mkdir(parents=True, exist_ok=True)
                (case_dir / "auto-path.json").write_text(
                    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            entry["oracle"] = oracle
            if oracle["ok"]:
                hand_anchors = hand_stats["anchors"]
                auto_anchors = oracle["autoQuality"]["anchorCount"]
                entry["anchorBudget"] = {
                    "hand": hand_anchors,
                    "auto": auto_anchors,
                    "ratio": round(auto_anchors / max(1, hand_anchors), 3),
                    "withinBudget": auto_anchors <= 1.3 * hand_anchors,
                }
        cases.append(entry)
        print(f"[{entry['case']}] hand fingerprint {entry['handStyle']['passed']}/{entry['handStyle']['total']}", flush=True)
        if "oracle" in entry:
            if entry["oracle"]["ok"]:
                print(
                    f"  oracle ok: anchors={entry['oracle']['autoQuality']['anchorCount']}"
                    f" P95={entry['oracle']['autoQuality']['boundaryErrorP95']}"
                    f" style {entry['oracle']['autoStyle']['passed']}/{entry['oracle']['autoStyle']['total']}"
                    f" iouVsHand={entry['oracle']['comparisonVsHand']['iou']:.4f}"
                    f" ({entry['oracle']['elapsedSeconds']}s)",
                    flush=True,
                )
            else:
                print(f"  oracle FAILED: {entry['oracle']['error']}", flush=True)

    report = {
        "schemaVersion": "hand-style-report-v1",
        "date": stamp,
        "profile": arguments.profile,
        "maxEdge": arguments.max_edge,
        "includeInactive": not arguments.active_only,
        "cases": cases,
    }
    (out_dir / "hand-style-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"report -> {out_dir / 'hand-style-report.json'}")


if __name__ == "__main__":
    main()
