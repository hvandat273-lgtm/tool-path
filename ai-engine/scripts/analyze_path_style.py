"""Quantify Pen-Tool style properties of a Photoshop path JSON.

Works on both:
- ground-truth files (datasets/ground-truth/jp-client-samples/*.path.json)
- auto results (benchmark output auto-path.json with result["paths"][n]["points"])

Usage:
    python analyze_path_style.py <file.json> [--json-out out.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


def _subpaths(document: dict) -> list[list[dict]]:
    """Return list of point-lists from either schema."""
    subpaths: list[list[dict]] = []
    if "paths" in document and document.get("schemaVersion", "").startswith("photoshop-clipping-path-ground-truth"):
        for path in document["paths"]:
            for subpath in path.get("subpaths", []):
                if not subpath.get("active", True):
                    continue
                points = subpath.get("points", [])
                if len(points) >= 2:
                    subpaths.append(points)
    elif "paths" in document:  # auto result
        for path in document["paths"]:
            points = path.get("points", [])
            if len(points) >= 2:
                subpaths.append(points)
    return subpaths


def _as_np(pair) -> np.ndarray:
    return np.asarray(pair, dtype=np.float64)


def _cubic_forward_progress_min(controls: np.ndarray) -> float:
    """Min of d/dt projection of cubic onto endpoint chord (normalized)."""
    chord = controls[3] - controls[0]
    chord_sq = float(np.dot(chord, chord))
    if chord_sq <= 1e-12:
        return 0.0
    d0 = float(np.dot(controls[1] - controls[0], chord)) / chord_sq
    d1 = float(np.dot(controls[2] - controls[1], chord)) / chord_sq
    d2 = float(np.dot(controls[3] - controls[2], chord)) / chord_sq
    values = [d0, d2]
    quad = d0 - 2.0 * d1 + d2
    lin = 2.0 * (d1 - d0)
    if abs(quad) > 1e-12:
        t = -lin / (2.0 * quad)
        if 0.0 < t < 1.0:
            inv = 1.0 - t
            values.append(d0 * inv * inv + 2.0 * d1 * inv * t + d2 * t * t)
    return min(values)


def analyze(document: dict) -> dict:
    subpaths = _subpaths(document)
    n_anchors = 0
    kinds = {"smooth": 0, "corner": 0, "other": 0}
    record_types = {}
    zero_side = 0
    live_side = 0
    seg_count = 0
    straight_segments = 0
    s_twist_segments = 0
    backtrack_segments = 0
    overlap_segments = 0
    handle_ratio: list[float] = []
    handle_angle_deg: list[float] = []
    chords: list[float] = []
    tiny_gaps = 0  # consecutive anchors < 1.5 px
    per_subpath_anchor_counts: list[int] = []
    twist_examples: list[dict] = []

    for points in subpaths:
        count = len(points)
        per_subpath_anchor_counts.append(count)
        n_anchors += count
        for index, point in enumerate(points):
            kind = point.get("kind", "other")
            kinds[kind if kind in kinds else "other"] += 1
            rt = point.get("recordType")
            if rt is not None:
                record_types[rt] = record_types.get(rt, 0) + 1
            anchor = _as_np(point["anchor"])
            for side in ("left", "right"):
                handle = _as_np(point[side])
                if float(np.linalg.norm(handle - anchor)) <= 1e-4:
                    zero_side += 1
                else:
                    live_side += 1

        for index in range(count):
            current = points[index]
            following = points[(index + 1) % count]
            p0 = _as_np(current["anchor"])
            p1 = _as_np(current["right"])
            p2 = _as_np(following["left"])
            p3 = _as_np(following["anchor"])
            chord_vec = p3 - p0
            chord = float(np.linalg.norm(chord_vec))
            if chord <= 1e-9:
                continue
            seg_count += 1
            chords.append(chord)
            if chord < 1.5:
                tiny_gaps += 1
            direction = chord_vec / chord
            normal = np.asarray([-direction[1], direction[0]])
            d1 = float(np.dot(p1 - p0, normal))
            d2 = float(np.dot(p2 - p0, normal))
            h_out = float(np.linalg.norm(p1 - p0))
            h_in = float(np.linalg.norm(p2 - p3))
            # straight segment: both controls on chord line (or collapsed)
            tol = max(0.05, chord * 0.002)
            if abs(d1) <= tol and abs(d2) <= tol:
                straight_segments += 1
            # S-twist: controls on opposite sides, both significantly off chord
            significance = max(0.15, chord * 0.02)
            if d1 * d2 < 0 and abs(d1) > significance and abs(d2) > significance:
                s_twist_segments += 1
                if len(twist_examples) < 12:
                    twist_examples.append({
                        "anchor": [round(float(p0[0]), 2), round(float(p0[1]), 2)],
                        "next": [round(float(p3[0]), 2), round(float(p3[1]), 2)],
                        "d1": round(d1, 3),
                        "d2": round(d2, 3),
                        "chord": round(chord, 2),
                    })
            controls = np.asarray([p0, p1, p2, p3])
            if _cubic_forward_progress_min(controls) < -1e-9:
                backtrack_segments += 1
            chord_sq = chord * chord
            prog = (
                float(np.dot(p1 - p0, chord_vec)) / chord_sq
                + float(np.dot(p3 - p2, chord_vec)) / chord_sq
            )
            if prog > 1.0 + 1e-9:
                overlap_segments += 1
            for handle_vec, length in (((p1 - p0), h_out), ((p3 - p2), h_in)):
                if length > 1e-4:
                    handle_ratio.append(length / chord)
                    cosine = float(np.dot(handle_vec / length, direction))
                    handle_angle_deg.append(math.degrees(math.acos(max(-1.0, min(1.0, cosine)))))

    def dist(values: list[float]) -> dict:
        if not values:
            return {}
        arr = np.asarray(values)
        return {
            "min": round(float(arr.min()), 3),
            "p10": round(float(np.percentile(arr, 10)), 3),
            "median": round(float(np.percentile(arr, 50)), 3),
            "p90": round(float(np.percentile(arr, 90)), 3),
            "max": round(float(arr.max()), 3),
        }

    total_sides = zero_side + live_side
    return {
        "subpaths": len(subpaths),
        "anchors": n_anchors,
        "anchorsPerSubpath": dist([float(v) for v in per_subpath_anchor_counts]),
        "kinds": kinds,
        "recordTypes": record_types,
        "zeroHandleSideFraction": round(zero_side / total_sides, 4) if total_sides else None,
        "segments": seg_count,
        "straightSegmentFraction": round(straight_segments / seg_count, 4) if seg_count else None,
        "sTwistSegments": s_twist_segments,
        "sTwistFraction": round(s_twist_segments / seg_count, 5) if seg_count else None,
        "backtrackSegments": backtrack_segments,
        "handleOverlapSegments": overlap_segments,
        "chordPx": dist(chords),
        "tinyGapSegments": tiny_gaps,
        "handleLengthOverChord": dist(handle_ratio),
        "handleAngleToChordDeg": dist(handle_angle_deg),
        "twistExamples": twist_examples,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--json-out", type=Path, default=None)
    arguments = parser.parse_args()
    document = json.loads(arguments.file.read_text(encoding="utf-8"))
    stats = analyze(document)
    output = json.dumps({"file": arguments.file.name, **stats}, ensure_ascii=False, indent=2)
    if arguments.json_out:
        arguments.json_out.write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
