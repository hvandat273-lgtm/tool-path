from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.vectorize.validate import flatten_cubic_path


def active_subpaths(
    ground_truth: dict[str, Any],
    *,
    include_inactive: bool = False,
) -> list[dict[str, Any]]:
    """Return the drawn closed subpaths of a ground-truth document.

    Production client files mark some drawn subpaths with state ``(-1, 0)``
    instead of the active ``(0, 1)`` (alphadorn: 15 subpaths / 552 anchors,
    including the 370-anchor main outline). They are part of the visible hand
    path, so quality baselines must be able to include them.
    """
    return [
        subpath
        for path in ground_truth["paths"]
        for subpath in path["subpaths"]
        if (include_inactive or subpath.get("active", True))
        and subpath.get("closed", True)
        and len(subpath["points"]) >= 2
    ]


def _scaled_points(points: list[dict[str, Any]], scale_x: float, scale_y: float) -> list[dict[str, Any]]:
    def pair(values: list[float]) -> list[float]:
        return [float(values[0]) * scale_x, float(values[1]) * scale_y]

    return [
        {
            **point,
            "anchor": pair(point["anchor"]),
            "left": pair(point["left"]),
            "right": pair(point["right"]),
        }
        for point in points
    ]


def _parity_fill(alpha: np.ndarray, polygon: np.ndarray) -> None:
    if len(polygon) < 3:
        return
    height, width = alpha.shape
    minimum = np.floor(np.min(polygon, axis=0) - 2.0).astype(int)
    maximum = np.ceil(np.max(polygon, axis=0) + 2.0).astype(int)
    left = max(0, int(minimum[0]))
    top = max(0, int(minimum[1]))
    right = min(width, int(maximum[0]) + 1)
    bottom = min(height, int(maximum[1]) + 1)
    if right <= left or bottom <= top:
        return
    local_width = right - left
    local_height = bottom - top
    # OpenCV's direct LINE_AA polygon fill paints a roughly one-pixel outline
    # outside the mathematical curve. That bias is large enough to make an
    # oracle benchmark report a hand-authored Photoshop path as 1-2 px away
    # from its own boundary. Render a hard polygon on a local supersampled
    # canvas and area-downsample it instead. The adaptive cap keeps large
    # production paths from allocating an unbounded temporary image.
    local_pixels = max(1, local_width * local_height)
    supersample = max(2, min(8, int(np.sqrt(32_000_000 / local_pixels))))
    high = np.zeros(
        (local_height * supersample, local_width * supersample),
        dtype=np.uint8,
    )
    origin = np.asarray([left, top], dtype=np.float64)
    fixed = np.rint((polygon - origin) * supersample * 256.0).astype(np.int32)
    cv2.fillPoly(high, [fixed], 255, lineType=cv2.LINE_8, shift=8)
    coverage = cv2.resize(
        high,
        (local_width, local_height),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32) / np.float32(255.0)
    region = alpha[top:bottom, left:right]
    # Continuous version of XOR/even-odd fill. It is binary away from the
    # antialiased edge and remains stable for nested two-knot cubic loops.
    region[:] = region + coverage - np.float32(2.0) * region * coverage


def rasterize_ground_truth(
    ground_truth: dict[str, Any],
    *,
    width: int | None = None,
    height: int | None = None,
    flatness_px: float = 0.12,
    include_inactive: bool = False,
) -> np.ndarray:
    """Render active Photoshop subpaths with the saved even-odd fill rule."""
    source_width = int(ground_truth["source"]["width"])
    source_height = int(ground_truth["source"]["height"])
    output_width = int(width or source_width)
    output_height = int(height or source_height)
    if output_width <= 0 or output_height <= 0:
        raise ValueError("Raster dimensions must be positive")
    scale_x = output_width / source_width
    scale_y = output_height / source_height
    initial_fill = any(
        bool(path.get("initialFill", False))
        for path in ground_truth["paths"]
    )
    alpha = np.full(
        (output_height, output_width),
        1.0 if initial_fill else 0.0,
        dtype=np.float32,
    )
    for subpath in active_subpaths(ground_truth, include_inactive=include_inactive):
        scaled = _scaled_points(subpath["points"], scale_x, scale_y)
        polygon = np.asarray(
            flatten_cubic_path(scaled, flatness_px=flatness_px),
            dtype=np.float64,
        )
        _parity_fill(alpha, polygon)
    np.clip(alpha, 0.0, 1.0, out=alpha)
    return alpha


def rasterize_auto_result(
    result: dict[str, Any],
    *,
    width: int | None = None,
    height: int | None = None,
    flatness_px: float = 0.12,
) -> np.ndarray:
    source_width = int(result["width"])
    source_height = int(result["height"])
    output_width = int(width or source_width)
    output_height = int(height or source_height)
    scale_x = output_width / source_width
    scale_y = output_height / source_height
    alpha = np.zeros((output_height, output_width), dtype=np.float32)
    for path in result["paths"]:
        if not path.get("closed", True) or len(path["points"]) < 2:
            continue
        scaled = _scaled_points(path["points"], scale_x, scale_y)
        polygon = np.asarray(flatten_cubic_path(scaled, flatness_px=flatness_px), dtype=np.float64)
        layer = np.zeros_like(alpha)
        _parity_fill(layer, polygon)
        operation = path.get("operation", "add")
        if operation == "subtract":
            alpha *= np.float32(1.0) - layer
        elif operation == "intersect":
            alpha *= layer
        elif operation == "xor":
            alpha[:] = alpha + layer - np.float32(2.0) * alpha * layer
        else:
            np.maximum(alpha, layer, out=alpha)
    np.clip(alpha, 0.0, 1.0, out=alpha)
    return alpha


def compare_alpha(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    if reference.shape != candidate.shape:
        raise ValueError("Reference and candidate alpha shapes differ")
    reference_binary = np.asarray(reference) >= 0.5
    candidate_binary = np.asarray(candidate) >= 0.5
    intersection = int(np.count_nonzero(reference_binary & candidate_binary))
    union = int(np.count_nonzero(reference_binary | candidate_binary))
    candidate_count = int(np.count_nonzero(candidate_binary))
    reference_count = int(np.count_nonzero(reference_binary))
    precision = intersection / candidate_count if candidate_count else 0.0
    recall = intersection / reference_count if reference_count else 0.0

    reference_edge = cv2.Canny(reference_binary.astype(np.uint8) * 255, 40, 120) > 0
    candidate_edge = cv2.Canny(candidate_binary.astype(np.uint8) * 255, 40, 120) > 0
    if reference_edge.any() and candidate_edge.any():
        to_reference = cv2.distanceTransform((~reference_edge).astype(np.uint8), cv2.DIST_L2, 5)
        to_candidate = cv2.distanceTransform((~candidate_edge).astype(np.uint8), cv2.DIST_L2, 5)
        distances = np.concatenate((to_reference[candidate_edge], to_candidate[reference_edge]))
        p95 = float(np.percentile(distances, 95))
        p99 = float(np.percentile(distances, 99))
        hausdorff = float(np.max(distances))
    else:
        p95 = p99 = hausdorff = float("inf")
    return {
        "iou": intersection / union if union else 1.0,
        "precision": precision,
        "recall": recall,
        "boundaryP95": p95,
        "boundaryP99": p99,
        "boundaryHausdorff": hausdorff,
    }


def save_alpha(path: str | Path, alpha: np.ndarray) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoded = np.rint(np.clip(alpha, 0.0, 1.0) * 65535.0).astype(np.uint16)
    if not cv2.imwrite(str(destination), encoded):
        raise OSError(f"Could not write alpha image: {destination}")
