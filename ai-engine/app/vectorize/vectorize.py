from __future__ import annotations

import heapq
import os
from dataclasses import dataclass

import cv2
import numpy as np

from app.boundary import low_confidence_boundary_boxes, refine_mask_to_image_edges
from app.schemas import ImagePayload, VectorizeRequest
from app.vectorize.bezier_fit import (
    _cubic_is_chordal,
    fit_closed_cubics,
    fit_closed_cubics_free,
    fit_open_cubic_segments,
    has_cubic_backtracking,
    has_cubic_handle_overlap,
    has_cubic_lateral_twist,
    suppress_hard_lateral_twists_in_points,
)
from app.vectorize.contours import (
    find_hierarchical_contours,
    hierarchy_depth,
    remove_contour_spurs,
    simplify_contour,
)
from app.vectorize.offset import offset_mask
from app.vectorize.validate import (
    flatten_cubic_path,
    has_cubic_self_intersection,
    has_self_intersection,
    sample_cubic_path,
    signed_area,
)


@dataclass
class PathCandidate:
    operation: str
    sampled_preview: np.ndarray
    points: list[dict]
    reference_preview: np.ndarray | None = None
    warning: str | None = None
    # Gate multiplier granted by the contour's own fuzz (see
    # _idealize_fuzzy_contour); 1.0 on clean edges.
    tolerance_scale: float = 1.0


@dataclass
class CubicFitCandidate:
    points: list[dict]
    sampled: np.ndarray
    handle_factor: float
    raster_p95: float
    continuous_p95: float
    continuous_p99: float
    hausdorff: float
    segment_p95: float
    segment_hausdorff: float

    @property
    def anchor_count(self) -> int:
        return len(self.points)


class VectorizationError(ValueError):
    pass


def _is_jp_client_exact(options: VectorizeRequest) -> bool:
    return options.path_profile == "jp-client-exact"


def _adaptive_path_samples(points: list[dict], flatness_px: float = 0.05) -> np.ndarray:
    """Sample a cubic path finely enough to expose short hooks and bulges."""
    try:
        return np.asarray(
            flatten_cubic_path(points, flatness_px=flatness_px),
            dtype=np.float64,
        )
    except ValueError as error:
        raise VectorizationError(f"Cubic path could not be flattened safely: {error}") from error


def _document_scale(image: ImagePayload) -> float:
    level_scale = 2 ** image.pyramid_level
    scale_x = image.source_bounds.width / image.width * level_scale
    scale_y = image.source_bounds.height / image.height * level_scale
    return (scale_x + scale_y) * 0.5


def _target_boundary_error_document(options: VectorizeRequest) -> float:
    if options.accuracy == "maximum":
        # Hard-edge production target in original-document pixels.  This is a
        # QA gate, not a promise that a blurred JPEG contains that information.
        return {"sparse": 0.65, "normal": 0.35, "dense": 0.25}[options.anchor_density]
    density = {"sparse": 2.0, "normal": 1.25, "dense": 0.8}[options.anchor_density]
    accuracy = {"fast": 1.35, "balanced": 1.0}[options.accuracy]
    return density * accuracy


def _fit_error_preview(options: VectorizeRequest, image: ImagePayload) -> float:
    # Fit error is defined in original document pixels, then mapped to the
    # analysis raster. This keeps the option stable across zoom/cache levels.
    # Binary masks cannot encode less than one source pixel; fitting far below
    # half a pixel follows staircase noise and creates dozens of useless anchors.
    return max(0.55, _target_boundary_error_document(options) / _document_scale(image) * 0.75)


def _jp_accuracy_limits(image: ImagePayload) -> tuple[float, float, float, float, float]:
    """Return global/local JP Exact limits in analysis pixels.

    No analysis-pixel floor is used: a downsampled raster must not silently
    weaken a document-pixel promise. If the requested precision is unavailable
    at the current scale, the strict candidate set remains empty and the
    result is reported for review instead of being called exact.
    """
    document_scale = _document_scale(image)
    return (
        0.30 / document_scale,
        0.45 / document_scale,
        0.60 / document_scale,
        0.30 / document_scale,
        0.45 / document_scale,
    )


def _ensure_operation_winding(points: np.ndarray, operation: str) -> np.ndarray:
    # In screen coordinates (+Y down), positive signed area is clockwise.
    desired_clockwise = operation == "add"
    clockwise = signed_area([tuple(point) for point in points]) > 0
    return points if clockwise == desired_clockwise else points[::-1].copy()


def _to_document_coordinate(value: float, preview_extent: int, source_start: float, source_extent: float, level_scale: float) -> float:
    return (source_start + (value / preview_extent) * source_extent) * level_scale


def _to_document_points(points: list[dict], image: ImagePayload) -> list[dict]:
    scale = 2 ** image.pyramid_level

    def transform(pair: list[float]) -> list[float]:
        return [
            _to_document_coordinate(pair[0], image.width, image.source_bounds.left, image.source_bounds.width, scale),
            _to_document_coordinate(pair[1], image.height, image.source_bounds.top, image.source_bounds.height, scale),
        ]

    return [{
        **point,
        "anchor": transform(point["anchor"]),
        "left": transform(point["left"]),
        "right": transform(point["right"]),
    } for point in points]


def _box_to_document(box: tuple[int, int, int, int], image: ImagePayload) -> dict:
    x, y, width, height = box
    scale = 2 ** image.pyramid_level
    left = _to_document_coordinate(x, image.width, image.source_bounds.left, image.source_bounds.width, scale)
    top = _to_document_coordinate(y, image.height, image.source_bounds.top, image.source_bounds.height, scale)
    right = _to_document_coordinate(x + width, image.width, image.source_bounds.left, image.source_bounds.width, scale)
    bottom = _to_document_coordinate(y + height, image.height, image.source_bounds.top, image.source_bounds.height, scale)
    return {"x": left, "y": top, "width": right - left, "height": bottom - top}


def _rasterize(candidates: list[PathCandidate], shape: tuple[int, int]) -> np.ndarray:
    raster = np.zeros(shape, dtype=np.uint8)
    for candidate in (item for item in candidates if item.operation == "add"):
        cv2.fillPoly(raster, [candidate.sampled_preview.astype(np.int32)], 255)
    for candidate in (item for item in candidates if item.operation == "subtract"):
        cv2.fillPoly(raster, [candidate.sampled_preview.astype(np.int32)], 0)
    return raster


def _rasterize_references(candidates: list[PathCandidate], shape: tuple[int, int]) -> np.ndarray:
    raster = np.zeros(shape, dtype=np.uint8)
    for candidate in (item for item in candidates if item.operation == "add" and item.reference_preview is not None):
        cv2.fillPoly(raster, [np.rint(candidate.reference_preview).astype(np.int32)], 255)
    for candidate in (item for item in candidates if item.operation == "subtract" and item.reference_preview is not None):
        cv2.fillPoly(raster, [np.rint(candidate.reference_preview).astype(np.int32)], 0)
    return raster


def _boundary_p95(reference: np.ndarray, candidate: np.ndarray) -> float:
    reference_edge = cv2.Canny(reference, 40, 120) > 0
    candidate_edge = cv2.Canny(candidate, 40, 120) > 0
    if not reference_edge.any() or not candidate_edge.any():
        return float("inf")
    distance_to_reference = cv2.distanceTransform((~reference_edge).astype(np.uint8), cv2.DIST_L2, 5)
    distance_to_candidate = cv2.distanceTransform((~candidate_edge).astype(np.uint8), cv2.DIST_L2, 5)
    distances = np.concatenate((distance_to_reference[candidate_edge], distance_to_candidate[reference_edge]))
    return float(np.percentile(distances, 95))


def _open_polyline(points: np.ndarray) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(values) > 1 and np.linalg.norm(values[0] - values[-1]) <= 1e-7:
        values = values[:-1]
    return values


def _polyline_vertex_weights(points: np.ndarray) -> np.ndarray:
    """Assign each closed-polyline sample its represented arc length.

    Adaptive cubic flattening deliberately emits more vertices around tight
    bends.  Counting those vertices equally would make P95/P99 depend on the
    sampler rather than the visible length of the boundary.  The half-length
    of the incoming and outgoing edges is the trapezoidal arc-length weight
    represented by a vertex and is invariant to subdividing a straight edge.
    """
    values = _open_polyline(points)
    if len(values) < 2:
        return np.zeros(len(values), dtype=np.float64)
    outgoing = np.linalg.norm(np.roll(values, -1, axis=0) - values, axis=1)
    incoming = np.roll(outgoing, 1)
    return (incoming + outgoing) * 0.5


def _weighted_percentile(values: np.ndarray, weights: np.ndarray, percentile: float) -> float:
    finite = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(finite):
        return float("inf")
    selected_values = np.asarray(values[finite], dtype=np.float64)
    selected_weights = np.asarray(weights[finite], dtype=np.float64)
    order = np.argsort(selected_values, kind="stable")
    selected_values = selected_values[order]
    selected_weights = selected_weights[order]
    cumulative = np.cumsum(selected_weights)
    target = float(np.clip(percentile, 0.0, 100.0)) * 0.01 * float(cumulative[-1])
    index = min(int(np.searchsorted(cumulative, target, side="left")), len(selected_values) - 1)
    return float(selected_values[index])


def _directed_polyline_distances(
    query: np.ndarray,
    target: np.ndarray,
    *,
    query_chunk: int = 50000,
    representative_step: float = 1.0,
    closed: bool = True,
) -> np.ndarray:
    """Near-exact point-to-segment distances using a bounded FLANN index.

    Segment representatives are at most 0.5 px from every point on a target
    segment; FLANN finds nearby segment ids, then the reported distance is
    evaluated analytically against those segments (not against the samples).
    This changes full-resolution QA from quadratic minutes to seconds.
    """
    query_points = _open_polyline(query)
    target_points = _open_polyline(target)
    if len(query_points) == 0 or len(target_points) < 2:
        return np.full(len(query_points), np.inf, dtype=np.float64)
    starts = target_points if closed else target_points[:-1]
    ends = np.roll(target_points, -1, axis=0) if closed else target_points[1:]
    vectors = ends - starts
    lengths_squared = np.einsum("ij,ij->i", vectors, vectors)
    lengths = np.sqrt(lengths_squared)

    # Local ordered-arc QA normally has only a handful of target segments.
    # Exact vectorized projection is both faster and more reliable there than
    # constructing thousands of tiny FLANN indices. Keep the indexed route for
    # long production contours where the quadratic matrix would be excessive.
    if len(starts) <= 2048:
        output = np.full(len(query_points), np.inf, dtype=np.float64)
        direct_chunk = min(query_chunk, max(32, 2_000_000 // max(1, len(starts))))
        for query_start in range(0, len(query_points), direct_chunk):
            selected = query_points[query_start:query_start + direct_chunk]
            difference = selected[:, None, :] - starts[None, :, :]
            projection = np.einsum("qsi,si->qs", difference, vectors)
            projection = np.divide(
                projection,
                lengths_squared[None, :],
                out=np.zeros_like(projection),
                where=lengths_squared[None, :] > 1e-15,
            )
            projection = np.clip(projection, 0.0, 1.0)
            residual = difference - projection[:, :, None] * vectors[None, :, :]
            distances_squared = np.einsum("qsi,qsi->qs", residual, residual)
            output[query_start:query_start + len(selected)] = np.sqrt(
                np.min(distances_squared, axis=1)
            )
        return output

    representatives: list[np.ndarray] = []
    representative_segments: list[np.ndarray] = []
    for index, length in enumerate(lengths):
        count = max(1, int(np.ceil(length / representative_step)))
        fractions = (np.arange(count, dtype=np.float64) + 0.5) / count
        representatives.append(starts[index] + fractions[:, None] * vectors[index])
        representative_segments.append(np.full(count, index, dtype=np.int32))
    representative_points = np.vstack(representatives).astype(np.float32)
    segment_lookup = np.concatenate(representative_segments)
    neighbour_count = min(32, len(representative_points))
    if neighbour_count == 0:
        return np.full(len(query_points), np.inf, dtype=np.float64)
    index = cv2.flann_Index(representative_points, {"algorithm": 1, "trees": 4})

    output = np.full(len(query_points), np.inf, dtype=np.float64)
    for query_start in range(0, len(query_points), query_chunk):
        selected = query_points[query_start:query_start + query_chunk]
        nearest, _ = index.knnSearch(
            selected.astype(np.float32),
            neighbour_count,
            params={"checks": 256},
        )
        segment_ids = segment_lookup[nearest]
        a = starts[segment_ids]
        v = vectors[segment_ids]
        denominator = lengths_squared[segment_ids]
        difference = selected[:, None, :] - a
        projection = np.einsum("qki,qki->qk", difference, v)
        projection = np.divide(
            projection,
            denominator,
            out=np.zeros_like(projection),
            where=denominator > 1e-15,
        )
        projection = np.clip(projection, 0.0, 1.0)
        closest_difference = difference - projection[:, :, None] * v
        distances_squared = np.einsum("qki,qki->qk", closest_difference, closest_difference)
        output[query_start:query_start + len(selected)] = np.sqrt(np.min(distances_squared, axis=1))
    return output


def _continuous_pair_metrics(reference: np.ndarray, sampled: np.ndarray) -> tuple[float, float, float]:
    """Arc-length-weighted symmetric P95/P99/Hausdorff for one contour."""
    reference = _open_polyline(reference)
    sampled = _open_polyline(sampled)
    if len(reference) < 2 or len(sampled) < 2:
        return float("inf"), float("inf"), float("inf")
    combined = np.concatenate((
        _directed_polyline_distances(reference, sampled),
        _directed_polyline_distances(sampled, reference),
    ))
    weights = np.concatenate((
        _polyline_vertex_weights(reference),
        _polyline_vertex_weights(sampled),
    ))
    finite = np.isfinite(combined) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(finite):
        return float("inf"), float("inf"), float("inf")
    return (
        _weighted_percentile(combined, weights, 95.0),
        _weighted_percentile(combined, weights, 99.0),
        float(np.max(combined[finite])),
    )


def _ordered_reference_anchor_indices(
    points: list[dict],
    reference: np.ndarray,
) -> list[int] | None:
    """Map fitted anchors to one ordered lap of their source contour.

    A global nearest-boundary metric can accept a cubic that cuts across a
    narrow concavity because the wrong cubic is still close to *another* part
    of the same contour.  The manual Photoshop paths instead preserve the
    source arc between consecutive anchors.  This ordered mapping lets the QA
    compare every cubic only with the arc it is intended to represent.
    """
    source = _open_polyline(reference)
    anchors = np.asarray([point["anchor"] for point in points], dtype=np.float64)
    if len(source) < 2 or len(anchors) < 2:
        return None

    neighbour_count = min(16, len(source))
    # Fitted seams normally are literal source samples. Resolve those through
    # a quantized coordinate table first; use an exact brute-force matcher only
    # for the few corner-apex points moved by consolidation. Approximate FLANN
    # is intentionally avoided here because different neighbour results made
    # local gates and anchor counts vary between identical production runs.
    coordinate_indices: dict[tuple[float, float], list[int]] = {}
    for source_position, source_point in enumerate(source):
        key = (round(float(source_point[0]), 5), round(float(source_point[1]), 5))
        coordinate_indices.setdefault(key, []).append(source_position)
    neighbours: list[list[tuple[int, float]] | None] = []
    missing_positions: list[int] = []
    for anchor_position, anchor in enumerate(anchors):
        key = (round(float(anchor[0]), 5), round(float(anchor[1]), 5))
        exact_indices = coordinate_indices.get(key, [])
        if exact_indices:
            neighbours.append([
                (int(source_position), 0.0)
                for source_position in exact_indices
            ])
        else:
            neighbours.append(None)
            missing_positions.append(anchor_position)
    if missing_positions:
        exact_matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        brute_matches = exact_matcher.knnMatch(
            anchors[missing_positions].astype(np.float32),
            source.astype(np.float32),
            k=neighbour_count,
        )
        for anchor_position, matches in zip(
            missing_positions,
            brute_matches,
            strict=True,
        ):
            neighbours[anchor_position] = [
                (int(match.trainIdx), float(match.distance) ** 2)
                for match in matches
            ]
    if any(values is None or not values for values in neighbours):
        return None
    resolved_neighbours = [values for values in neighbours if values is not None]
    source_count = len(source)
    best: tuple[float, list[int]] | None = None

    # A contour may pass close to itself. Try each nearby source index for the
    # first anchor, then keep only mappings that advance exactly one cyclic lap.
    for seed_position in range(len(resolved_neighbours[0])):
        seed, seed_distance = resolved_neighbours[0][seed_position]
        mapped = [seed]
        cost = seed_distance
        valid = True
        for anchor_index in range(1, len(anchors)):
            choices: list[tuple[float, int]] = []
            for raw_index, squared_distance in resolved_neighbours[anchor_index]:
                unwrapped = raw_index
                if unwrapped <= mapped[-1]:
                    unwrapped += ((mapped[-1] - unwrapped) // source_count + 1) * source_count
                if unwrapped < seed + source_count:
                    choices.append((
                        squared_distance,
                        unwrapped,
                    ))
            if not choices:
                valid = False
                break
            distance, selected = min(choices, key=lambda item: (item[0], item[1]))
            mapped.append(selected)
            cost += distance
        if valid and mapped[-1] < seed + source_count:
            candidate = (cost, mapped)
            if best is None or candidate[0] < best[0]:
                best = candidate
    return None if best is None else best[1]


def _sample_single_cubic(current: dict, following: dict, step_px: float = 0.2) -> np.ndarray:
    """Densely sample one cubic, including both endpoints."""
    controls = np.asarray((
        current["anchor"],
        current["right"],
        following["left"],
        following["anchor"],
    ), dtype=np.float64)
    control_length = float(np.sum(np.linalg.norm(np.diff(controls, axis=0), axis=1)))
    count = int(np.clip(np.ceil(control_length / max(step_px, 0.05)) + 1, 17, 4097))
    parameter = np.linspace(0.0, 1.0, count, dtype=np.float64)
    inverse = 1.0 - parameter
    return (
        inverse[:, None] ** 3 * controls[0]
        + 3.0 * inverse[:, None] ** 2 * parameter[:, None] * controls[1]
        + 3.0 * inverse[:, None] * parameter[:, None] ** 2 * controls[2]
        + parameter[:, None] ** 3 * controls[3]
    )


def _resample_open_polyline(points: np.ndarray, count: int) -> np.ndarray:
    """Return equally spaced arc-length samples from an open polyline."""
    values = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(values) == 0:
        return values
    if len(values) == 1:
        return np.repeat(values, count, axis=0)
    lengths = np.linalg.norm(np.diff(values, axis=0), axis=1)
    cumulative = np.concatenate((np.asarray([0.0]), np.cumsum(lengths)))
    total = float(cumulative[-1])
    if total <= 1e-12:
        return np.repeat(values[:1], count, axis=0)
    targets = np.linspace(0.0, total, count, dtype=np.float64)
    segment = np.searchsorted(cumulative, targets, side="right") - 1
    segment = np.clip(segment, 0, len(lengths) - 1)
    denominator = lengths[segment]
    fraction = np.divide(
        targets - cumulative[segment],
        denominator,
        out=np.zeros_like(targets),
        where=denominator > 1e-12,
    )
    return values[segment] + (values[segment + 1] - values[segment]) * fraction[:, None]


def _segment_correspondence_metrics(
    points: list[dict],
    reference: np.ndarray,
) -> tuple[float, float]:
    """Return worst per-cubic P95/max error against its ordered source arc.

    Both curves are reparameterized by physical arc length before comparison.
    This catches the long straight chords and wrong-side concavity shortcuts
    that a whole-contour nearest-distance/Hausdorff score can hide.
    """
    errors = _segment_correspondence_errors(points, reference)
    if errors is None or not errors:
        return float("inf"), float("inf")
    return (
        max(item[0] for item in errors),
        max(item[1] for item in errors),
    )


def _segment_reference_arcs(
    points: list[dict],
    reference: np.ndarray,
) -> list[np.ndarray] | None:
    source = _open_polyline(reference)
    mapped = _ordered_reference_anchor_indices(points, source)
    if mapped is None:
        return None
    source_count = len(source)
    arcs: list[np.ndarray] = []
    for index in range(len(points)):
        start = mapped[index]
        end = mapped[index + 1] if index + 1 < len(mapped) else mapped[0] + source_count
        indices = np.arange(start, end + 1, dtype=np.int64) % source_count
        arc = source[indices].copy()
        # Fitters may consolidate a one-pixel corner shoulder. Preserve the
        # candidate's exact seam while retaining the ordered source interior.
        arc[0] = np.asarray(points[index]["anchor"], dtype=np.float64)
        arc[-1] = np.asarray(points[(index + 1) % len(points)]["anchor"], dtype=np.float64)
        arcs.append(arc)
    return arcs


def _open_correspondence_metrics(
    source_arc: np.ndarray,
    curve_samples: np.ndarray,
) -> tuple[float, float]:
    source_length = float(np.sum(np.linalg.norm(np.diff(source_arc, axis=0), axis=1)))
    curve_length = float(np.sum(np.linalg.norm(np.diff(curve_samples, axis=0), axis=1)))
    sample_count = int(np.clip(
        np.ceil(max(source_length, curve_length) / 0.35) + 1,
        9,
        2049,
    ))
    aligned_source = _resample_open_polyline(source_arc, sample_count)
    aligned_curve = _resample_open_polyline(curve_samples, sample_count)
    distances = np.linalg.norm(aligned_source - aligned_curve, axis=1)
    # Arc-length correspondence catches a shortcut that happens to be near the
    # wrong side of a narrow contour. Symmetric open point-to-segment distance
    # closes the complementary gap: a long span must not hide a bulge between
    # the capped correspondence samples. Taking both makes the local maximum a
    # true guard for the final whole-contour Hausdorff metric.
    directed = np.concatenate((
        _directed_polyline_distances(source_arc, curve_samples, closed=False),
        _directed_polyline_distances(curve_samples, source_arc, closed=False),
    ))
    finite_directed = directed[np.isfinite(directed)]
    directed_p95 = (
        float(np.percentile(finite_directed, 95))
        if len(finite_directed)
        else float("inf")
    )
    directed_maximum = (
        float(np.max(finite_directed))
        if len(finite_directed)
        else float("inf")
    )
    return (
        max(float(np.percentile(distances, 95)), directed_p95),
        max(float(np.max(distances)), directed_maximum),
    )


def _segment_correspondence_errors(
    points: list[dict],
    reference: np.ndarray,
) -> list[tuple[float, float]] | None:
    arcs = _segment_reference_arcs(points, reference)
    if arcs is None:
        return None
    return [
        _open_correspondence_metrics(
            arc,
            _sample_single_cubic(points[index], points[(index + 1) % len(points)]),
        )
        for index, arc in enumerate(arcs)
    ]


def _sample_cubic_segments(curves: list[np.ndarray]) -> np.ndarray:
    sampled: list[np.ndarray] = []
    for curve in curves:
        current = {
            "anchor": curve[0].tolist(),
            "right": curve[1].tolist(),
        }
        following = {
            "left": curve[2].tolist(),
            "anchor": curve[3].tolist(),
        }
        values = _sample_single_cubic(current, following)
        sampled.append(values if not sampled else values[1:])
    return np.vstack(sampled)


def _cubic_segments_to_points(curves: list[np.ndarray]) -> list[dict]:
    chordal = [_cubic_is_chordal(curve) for curve in curves]
    points: list[dict] = []
    for index, curve in enumerate(curves):
        previous = curves[index - 1]
        anchor = np.asarray(curve[0], dtype=np.float64)
        # Straight-segment sides read as hand-drawn only with retracted
        # handles; the traced geometry of a chordal cubic is unchanged.
        left = anchor if chordal[index - 1] else np.asarray(previous[2], dtype=np.float64)
        right = anchor if chordal[index] else np.asarray(curve[1], dtype=np.float64)
        incoming = anchor - left
        outgoing = right - anchor
        denominator = float(np.linalg.norm(incoming) * np.linalg.norm(outgoing))
        if denominator <= 1e-12:
            kind = "corner"
        else:
            cosine = np.clip(float(np.dot(incoming, outgoing) / denominator), -1.0, 1.0)
            kind = "smooth" if np.degrees(np.arccos(cosine)) <= 5.0 else "corner"
        points.append({
            "anchor": anchor.tolist(),
            "left": np.asarray(left, dtype=np.float64).tolist(),
            "right": np.asarray(right, dtype=np.float64).tolist(),
            "kind": kind,
        })
    return points


def _curve_replacement_signature(curves: list[np.ndarray]) -> tuple[float, ...]:
    """Stable tie-breaker for geometrically identical local-fit scores."""
    if not curves:
        return ()
    controls = np.concatenate([
        np.asarray(curve, dtype=np.float64).reshape(-1)
        for curve in curves
    ])
    return tuple(np.round(controls, 12).tolist())


def _select_topology_safe_replacements(
    choices_by_span: list[list[tuple[int, float, float, list[np.ndarray]]]],
    *,
    segment_p95_limit: float,
    segment_hausdorff_limit: float,
    max_curves: int = 1000,
    max_states: int = 4096,
) -> list[np.ndarray] | None:
    """Choose the most accurate topology-safe combination of local fits.

    Local fits are not independent: two individually excellent cubics can bow
    into each other after neighbouring spans are replaced. Enumerate their
    Cartesian product in deterministic order and backtrack whenever the
    assembled closed path intersects. Every offered choice already satisfies
    the ordered-arc hard gates, so — like a retoucher — the sparser span wins
    first and normalized-minimax accuracy settles ties; the host cap stays a
    hard constraint.
    """
    if not choices_by_span or any(not choices for choices in choices_by_span):
        return None
    p95_scale = max(float(segment_p95_limit), 1e-12)
    hausdorff_scale = max(float(segment_hausdorff_limit), 1e-12)

    def quality_key(
        choice: tuple[int, float, float, list[np.ndarray]],
    ) -> tuple[int, float, float, float, float]:
        curve_count, p95, maximum, _ = choice
        p95_ratio = float(p95) / p95_scale
        maximum_ratio = float(maximum) / hausdorff_scale
        return (
            int(curve_count),
            max(p95_ratio, maximum_ratio),
            p95_ratio + maximum_ratio,
            float(maximum),
            float(p95),
        )

    def local_key(
        choice: tuple[int, float, float, list[np.ndarray]],
    ) -> tuple[float, float, float, float, int, tuple[float, ...]]:
        return (*quality_key(choice), _curve_replacement_signature(choice[3]))

    ordered_choices: list[list[tuple[int, float, float, list[np.ndarray]]]] = []
    for choices in choices_by_span:
        unique: dict[tuple[float, ...], tuple[int, float, float, list[np.ndarray]]] = {}
        for choice in choices:
            signature = _curve_replacement_signature(choice[3])
            previous = unique.get(signature)
            if previous is None or local_key(choice) < local_key(previous):
                unique[signature] = choice
        ordered_choices.append(sorted(unique.values(), key=local_key))
    quality_keys = [
        [quality_key(choice) for choice in choices]
        for choices in ordered_choices
    ]

    def combination_key(state: tuple[int, ...]) -> tuple:
        keys = [
            quality_keys[span][choice]
            for span, choice in enumerate(state)
        ]
        # Pair each worst score with its sum. Advancing a span to its next
        # local option cannot improve this tuple, making best-first search
        # deterministic and truly accuracy-first.
        return (
            max(key[0] for key in keys),
            sum(key[0] for key in keys),
            max(key[1] for key in keys),
            sum(key[1] for key in keys),
            max(key[2] for key in keys),
            sum(key[2] for key in keys),
            max(key[3] for key in keys),
            sum(key[3] for key in keys),
            sum(
                ordered_choices[span][choice][0]
                for span, choice in enumerate(state)
            ),
            state,
        )

    initial = tuple(0 for _ in ordered_choices)
    queue: list[tuple[tuple, tuple[int, ...]]] = [(combination_key(initial), initial)]
    queued = {initial}
    examined = 0
    while queue and examined < max_states:
        _, state = heapq.heappop(queue)
        examined += 1
        selected = [
            ordered_choices[span][choice]
            for span, choice in enumerate(state)
        ]
        curve_count = sum(choice[0] for choice in selected)
        if curve_count <= max_curves:
            curves = [curve for choice in selected for curve in choice[3]]
            points = _cubic_segments_to_points(curves)
            try:
                intersects = has_cubic_self_intersection(points, flatness_px=0.08)
            except ValueError:
                intersects = True
            if (
                not intersects
                and not has_cubic_backtracking(points)
                and not has_cubic_handle_overlap(points)
                and not has_cubic_lateral_twist(points)
            ):
                return curves

        for span, choice_index in enumerate(state):
            next_index = choice_index + 1
            if next_index >= len(ordered_choices[span]):
                continue
            neighbour = state[:span] + (next_index,) + state[span + 1:]
            if neighbour in queued:
                continue
            queued.add(neighbour)
            heapq.heappush(queue, (combination_key(neighbour), neighbour))
    return None


def _locally_refine_cubic_candidate(
    candidate: CubicFitCandidate,
    reference: np.ndarray,
    *,
    segment_p95_limit: float,
    segment_hausdorff_limit: float,
    base_error: float,
) -> CubicFitCandidate | None:
    """Split only coarse cubics that violate the hand-path local arc gates."""
    arcs = _segment_reference_arcs(candidate.points, reference)
    errors = _segment_correspondence_errors(candidate.points, reference)
    if arcs is None or errors is None:
        return None
    if all(
        p95 <= segment_p95_limit and maximum <= segment_hausdorff_limit
        for p95, maximum in errors
    ):
        return candidate

    choices_by_span: list[list[tuple[int, float, float, list[np.ndarray]]]] = []
    changed = False
    for index, (source_arc, error) in enumerate(zip(arcs, errors, strict=True)):
        following_index = (index + 1) % len(candidate.points)
        current = candidate.points[index]
        following = candidate.points[following_index]
        original_curve = np.asarray((
            current["anchor"],
            current["right"],
            following["left"],
            following["anchor"],
        ), dtype=np.float64)
        if error[0] <= segment_p95_limit and error[1] <= segment_hausdorff_limit:
            choices_by_span.append([(1, error[0], error[1], [original_curve])])
            continue

        # Keep the original seams so neighbouring accepted cubics are not
        # moved. Interior recursive splits land directly on the source arc.
        source_arc = np.asarray(source_arc, dtype=np.float64).copy()
        source_arc[0] = original_curve[0]
        source_arc[-1] = original_curve[3]
        replacements: list[tuple[int, float, float, list[np.ndarray]]] = []
        tolerances = (
            # Coarsest first: the selector prefers a sparser span whenever it
            # still passes the ordered-arc gates, matching hand cadence.
            max(0.10, min(0.6, base_error * 5.0)),
            max(0.08, min(0.45, base_error * 3.0)),
            max(0.06, min(0.3, base_error * 2.0)),
            max(0.04, min(0.2, base_error * 1.25)),
        )
        for tolerance in dict.fromkeys(tolerances):
            for free_handles in (True, False):
                try:
                    curves = fit_open_cubic_segments(
                        source_arc,
                        tolerance,
                        free_handles=free_handles,
                    )
                except ValueError:
                    continue
                curve_samples = _sample_cubic_segments(curves)
                p95, maximum = _open_correspondence_metrics(source_arc, curve_samples)
                if p95 <= segment_p95_limit and maximum <= segment_hausdorff_limit:
                    replacements.append((len(curves), p95, maximum, curves))
        if not replacements:
            return None
        choices_by_span.append(replacements)
        changed = True

    if not changed:
        return candidate
    output_curves = _select_topology_safe_replacements(
        choices_by_span,
        segment_p95_limit=segment_p95_limit,
        segment_hausdorff_limit=segment_hausdorff_limit,
        max_curves=1000,
    )
    if output_curves is None:
        return None
    points = _cubic_segments_to_points(output_curves)
    sampled = _adaptive_path_samples(points)
    continuous_p95, continuous_p99, hausdorff = _continuous_pair_metrics(reference, sampled)
    segment_p95, segment_hausdorff = _segment_correspondence_metrics(points, reference)
    if (
        segment_p95 > segment_p95_limit
        or segment_hausdorff > segment_hausdorff_limit
    ):
        return None
    return CubicFitCandidate(
        points=points,
        sampled=sampled,
        handle_factor=candidate.handle_factor,
        raster_p95=candidate.raster_p95,
        continuous_p95=continuous_p95,
        continuous_p99=continuous_p99,
        hausdorff=hausdorff,
        segment_p95=segment_p95,
        segment_hausdorff=segment_hausdorff,
    )


def _merge_short_cubic_spans(
    candidate: CubicFitCandidate,
    reference: np.ndarray,
    *,
    segment_p95_limit: float,
    segment_hausdorff_limit: float,
    min_chord_px: float = 2.0,
) -> CubicFitCandidate:
    """Remove anchors placed closer than a retoucher would ever click.

    The supplied manual paths contain no adjacent anchors under ~1.5 px except
    on deliberate micro-loops. Each removal refits one free cubic across the
    union of the two source arcs and is accepted only when the ordered-arc
    gates, the whole-path topology guards and the twist guard all still hold,
    so this pass can trade anchors for nothing but representation economy.
    """
    points = [dict(point) for point in candidate.points]
    if len(points) <= 4:
        return candidate
    # Never regress beyond both the absolute gates and the candidate's own
    # current quality: this lets the pass also help fallback candidates that
    # already sit outside the gates without making them any worse.
    segment_p95_limit = max(float(segment_p95_limit), float(candidate.segment_p95))
    segment_hausdorff_limit = max(
        float(segment_hausdorff_limit),
        float(candidate.segment_hausdorff),
    )
    def _single_curve_replacement(arc: np.ndarray) -> np.ndarray | None:
        for tolerance in dict.fromkeys((
            max(0.05, segment_p95_limit),
            max(0.04, segment_p95_limit * 0.6),
            max(0.03, segment_p95_limit * 0.35),
        )):
            try:
                curves = fit_open_cubic_segments(arc, tolerance, free_handles=True)
            except ValueError:
                continue
            if len(curves) != 1:
                continue
            p95, maximum = _open_correspondence_metrics(arc, _sample_cubic_segments(curves))
            if p95 <= segment_p95_limit and maximum <= segment_hausdorff_limit:
                return curves[0]
        return None

    def _path_is_safe(proposal: list[dict]) -> bool:
        try:
            if has_cubic_self_intersection(proposal, flatness_px=0.08):
                return False
        except ValueError:
            return False
        return not (
            has_cubic_backtracking(proposal)
            or has_cubic_handle_overlap(proposal)
            or has_cubic_lateral_twist(proposal)
        )

    def _apply(merges: list[tuple[int, np.ndarray]], count: int) -> list[dict]:
        proposal = [dict(point) for point in points]
        for index, curve in merges:
            proposal[(index - 1) % count]["right"] = [float(curve[1][0]), float(curve[1][1])]
            proposal[(index + 1) % count]["left"] = [float(curve[2][0]), float(curve[2][1])]
        for index in sorted((index for index, _ in merges), reverse=True):
            del proposal[index]
        return proposal

    changed = False
    for _ in range(24):
        if len(points) <= 4:
            break
        arcs = _segment_reference_arcs(points, reference)
        if arcs is None:
            break
        count = len(points)
        anchors = np.asarray([point["anchor"] for point in points], dtype=np.float64)
        chords = np.linalg.norm(np.roll(anchors, -1, axis=0) - anchors, axis=1)
        removable = sorted(
            (
                (min(chords[index - 1], chords[index]), index)
                for index in range(count)
                if min(chords[index - 1], chords[index]) < min_chord_px
            ),
        )
        # Batch independent removals per pass: keep removed anchors and their
        # direct neighbours mutually exclusive so all handle edits commute,
        # then run the expensive whole-path safety checks once.
        blocked: set[int] = set()
        merges: list[tuple[int, np.ndarray]] = []
        for _, index in removable:
            if index in blocked or len(points) - len(merges) <= 4:
                continue
            arc = np.vstack((arcs[index - 1], arcs[index][1:]))
            replacement = _single_curve_replacement(arc)
            if replacement is None:
                continue
            merges.append((index, replacement))
            blocked.update({(index - 1) % count, index, (index + 1) % count})
        if not merges:
            break
        proposal = _apply(merges, count)
        if not _path_is_safe(proposal):
            # Rare interaction between batched merges: fall back to the first
            # individually safe merge this pass.
            proposal = None
            for merge in merges:
                single = _apply([merge], count)
                if _path_is_safe(single):
                    proposal = single
                    break
            if proposal is None:
                break
        points = proposal
        changed = True
    if not changed:
        return candidate
    segment_p95, segment_hausdorff = _segment_correspondence_metrics(points, reference)
    if segment_p95 > segment_p95_limit or segment_hausdorff > segment_hausdorff_limit:
        return candidate
    sampled = _adaptive_path_samples(points)
    continuous_p95, continuous_p99, hausdorff = _continuous_pair_metrics(reference, sampled)
    return CubicFitCandidate(
        points=points,
        sampled=sampled,
        handle_factor=candidate.handle_factor,
        raster_p95=candidate.raster_p95,
        continuous_p95=continuous_p95,
        continuous_p99=continuous_p99,
        hausdorff=hausdorff,
        segment_p95=segment_p95,
        segment_hausdorff=segment_hausdorff,
    )


def _continuous_boundary_metrics(candidates: list[PathCandidate]) -> tuple[float, float, float]:
    """Return symmetric P95, P99 and Hausdorff distances in preview pixels."""
    distances: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    for candidate in candidates:
        if candidate.reference_preview is None:
            continue
        reference = _open_polyline(candidate.reference_preview)
        sampled = _open_polyline(candidate.sampled_preview)
        if len(reference) < 2 or len(sampled) < 2:
            continue
        distances.append(_directed_polyline_distances(reference, sampled))
        weights.append(_polyline_vertex_weights(reference))
        distances.append(_directed_polyline_distances(sampled, reference))
        weights.append(_polyline_vertex_weights(sampled))
    if not distances:
        return float("inf"), float("inf"), float("inf")
    combined = np.concatenate(distances)
    combined_weights = np.concatenate(weights)
    finite = np.isfinite(combined) & np.isfinite(combined_weights) & (combined_weights > 0.0)
    if not np.any(finite):
        return float("inf"), float("inf"), float("inf")
    return (
        _weighted_percentile(combined, combined_weights, 95.0),
        _weighted_percentile(combined, combined_weights, 99.0),
        float(np.max(combined[finite])),
    )


def _topology_signature(mask: np.ndarray) -> dict[str, int]:
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    component_count, _ = cv2.connectedComponents(binary, connectivity=8)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    hole_count = 0
    if hierarchy is not None:
        links = hierarchy[0]
        for index in range(len(contours)):
            depth = 0
            parent = int(links[index, 3])
            while parent >= 0:
                depth += 1
                parent = int(links[parent, 3])
            if depth % 2 == 1:
                hole_count += 1
    components = max(0, int(component_count) - 1)
    return {"components": components, "holes": hole_count, "euler": components - hole_count}


def _repair_compound_topology(
    candidates: list[PathCandidate],
    shape: tuple[int, int],
) -> tuple[list[PathCandidate], float]:
    """Repair touching compound details while preserving the main silhouette."""
    reference_signature = _topology_signature(_rasterize_references(candidates, shape))
    if _topology_signature(_rasterize(candidates, shape)) == reference_signature:
        return candidates, 1.0

    factors = (0.94, 0.88, 0.8, 0.7, 0.58, 0.45, 0.32)
    add_indices = [index for index, candidate in enumerate(candidates) if candidate.operation == "add"]
    main_index = max(
        add_indices,
        key=lambda index: abs(cv2.contourArea(
            np.asarray(candidates[index].reference_preview, dtype=np.float32)
        )),
    )

    def build(factors_by_index: dict[int, float]) -> list[PathCandidate]:
        repaired: list[PathCandidate] = []
        for index, candidate in enumerate(candidates):
            factor = factors_by_index.get(index, 1.0)
            points = _clamp_path_to_canvas(
                candidate.points if factor >= 0.999 else _scale_cubic_handles(candidate.points, factor),
                shape,
            )
            sampled = np.asarray(sample_cubic_path(points, samples_per_segment=32), dtype=np.float64)
            repaired.append(PathCandidate(
                operation=candidate.operation,
                sampled_preview=sampled,
                points=points,
                reference_preview=candidate.reference_preview,
                warning=candidate.warning,
                tolerance_scale=candidate.tolerance_scale,
            ))
        return repaired

    # Internal holes are the common source of compound merges. Repair them
    # first, leaving both the principal clipping silhouette and any separate
    # foreground component untouched.
    subtract_indices = {
        index for index, candidate in enumerate(candidates)
        if candidate.operation == "subtract"
    }
    repair_groups = [
        subtract_indices,
        {index for index in range(len(candidates)) if index != main_index},
    ]
    for group in repair_groups:
        if not group:
            continue
        for factor in factors:
            repaired = build({index: factor for index in group})
            if _topology_signature(_rasterize(repaired, shape)) == reference_signature:
                return repaired, factor

    # Last resort: details stay at their safest geometry. On the main path,
    # first relax only anchors whose adjacent cubics run close to a detail
    # boundary. This localizes repair to a touching spoke/hole instead of
    # flattening an unrelated product edge such as the handlebar grip.
    detail_factors = {
        index: factors[-1]
        for index in range(len(candidates))
        if index != main_index
    }
    main_candidate = candidates[main_index]
    main_count = len(main_candidate.points)
    main_sampled = np.asarray(main_candidate.sampled_preview, dtype=np.float64)
    if len(main_sampled) != main_count * 32:
        main_sampled = np.asarray(
            sample_cubic_path(main_candidate.points, samples_per_segment=32),
            dtype=np.float64,
        )

    detail_edges = np.zeros(shape, dtype=np.uint8)
    for index, candidate in enumerate(candidates):
        if index == main_index or candidate.reference_preview is None:
            continue
        reference = np.rint(candidate.reference_preview).astype(np.int32).reshape(-1, 1, 2)
        if len(reference) >= 2:
            cv2.polylines(detail_edges, [reference], True, 255, 1)
    distance_to_detail = cv2.distanceTransform(
        np.where(detail_edges > 0, 0, 1).astype(np.uint8),
        cv2.DIST_L2,
        5,
    )
    sample_x = np.clip(np.rint(main_sampled[:, 0]).astype(np.intp), 0, shape[1] - 1)
    sample_y = np.clip(np.rint(main_sampled[:, 1]).astype(np.intp), 0, shape[0] - 1)
    proximity = distance_to_detail[sample_y, sample_x].reshape(main_count, 32).min(axis=1)

    def build_local_main(radius: float, factor: float) -> list[PathCandidate]:
        risky_segments = np.flatnonzero(proximity <= radius)
        selected = {
            anchor_index
            for segment_index in risky_segments
            for anchor_index in (int(segment_index), (int(segment_index) + 1) % main_count)
        }
        locally_scaled: list[dict] = []
        for point_index, point in enumerate(main_candidate.points):
            if point_index not in selected:
                locally_scaled.append({
                    **point,
                    "anchor": list(point["anchor"]),
                    "left": list(point["left"]),
                    "right": list(point["right"]),
                })
                continue
            anchor = np.asarray(point["anchor"], dtype=np.float64)
            left = anchor + (np.asarray(point["left"], dtype=np.float64) - anchor) * factor
            right = anchor + (np.asarray(point["right"], dtype=np.float64) - anchor) * factor
            locally_scaled.append({
                **point,
                "left": [float(left[0]), float(left[1])],
                "right": [float(right[0]), float(right[1])],
            })
        repaired = build(detail_factors)
        local_points = _clamp_path_to_canvas(locally_scaled, shape)
        repaired[main_index] = PathCandidate(
            operation=main_candidate.operation,
            sampled_preview=np.asarray(
                sample_cubic_path(local_points, samples_per_segment=32),
                dtype=np.float64,
            ),
            points=local_points,
            reference_preview=main_candidate.reference_preview,
            warning=main_candidate.warning,
            tolerance_scale=main_candidate.tolerance_scale,
        )
        return repaired

    matching_radius: float | None = None
    for radius in (1.5, 3.0, 6.0, 12.0, 24.0):
        repaired = build_local_main(radius, factors[-1])
        if _topology_signature(_rasterize(repaired, shape)) == reference_signature:
            matching_radius = radius
            break
    if matching_radius is not None:
        for factor in factors:
            repaired = build_local_main(matching_radius, factor)
            if _topology_signature(_rasterize(repaired, shape)) == reference_signature:
                return repaired, factor

    # Guaranteed compatibility fallback. It is reached only when the mismatch
    # is not spatially associated with any compound detail.
    for main_factor in (1.0, *factors):
        repaired = build({**detail_factors, main_index: main_factor})
        if _topology_signature(_rasterize(repaired, shape)) == reference_signature:
            return repaired, min(main_factor, factors[-1])
    return candidates, 1.0


def _scale_cubic_handles(points: list[dict], factor: float) -> list[dict]:
    """Shorten handles around their anchors without moving the anchors."""
    scaled: list[dict] = []
    for point in points:
        anchor = np.asarray(point["anchor"], dtype=np.float64)
        left = anchor + (np.asarray(point["left"], dtype=np.float64) - anchor) * factor
        right = anchor + (np.asarray(point["right"], dtype=np.float64) - anchor) * factor
        scaled.append({
            **point,
            "left": [float(left[0]), float(left[1])],
            "right": [float(right[0]), float(right[1])],
            "kind": point["kind"] if factor > 0 else "corner",
        })
    return scaled


def _clamp_path_to_canvas(points: list[dict], shape: tuple[int, int]) -> list[dict]:
    """Prevent cubic handles from overshooting a subject clipped by the canvas."""
    height, width = shape
    bounded: list[dict] = []
    maximum = np.asarray([float(width), float(height)], dtype=np.float64)
    for point in points:
        bounded.append({
            **point,
            "anchor": np.clip(np.asarray(point["anchor"], dtype=np.float64), 0.0, maximum).tolist(),
            "left": np.clip(np.asarray(point["left"], dtype=np.float64), 0.0, maximum).tolist(),
            "right": np.clip(np.asarray(point["right"], dtype=np.float64), 0.0, maximum).tolist(),
        })
    # If both endpoints lie on the same clipped image edge, both handles must
    # remain on that edge as well.  Merely clamping an overshooting handle can
    # make the cubic bow several pixels back into the canvas between anchors.
    tolerance = 0.75
    edges = ((0, 0.0), (0, float(width)), (1, 0.0), (1, float(height)))
    for index, current in enumerate(bounded):
        following = bounded[(index + 1) % len(bounded)]
        for axis, edge in edges:
            if (
                abs(float(current["anchor"][axis]) - edge) <= tolerance
                and abs(float(following["anchor"][axis]) - edge) <= tolerance
            ):
                current["right"][axis] = edge
                following["left"][axis] = edge
    return bounded


def _repair_cubic_progress_controls(
    points: list[dict],
    progress_budget: float = 0.95,
) -> list[dict] | None:
    """Repair candidate controls after canvas clamping changes projections.

    The fitter already enforces forward progress, but clamping a contour that
    exits the document can move only one coordinate of a control.  On a path
    cropped by the canvas this can create a microscopic negative projection
    (typically a few ten-thousandths of a chord).  Uniform handle scaling can
    never change that sign, so every otherwise valid smooth candidate used to
    be rejected.  Collapse only a backwards endpoint handle, then couple the
    two projected handle lengths to the normal Photoshop editing budget.

    Geometry and topology are re-measured by the caller, so a material repair
    cannot silently pass merely because its controls are now ordered.
    """
    if len(points) < 2:
        return None
    repaired = [
        {
            **point,
            "anchor": [float(value) for value in point["anchor"]],
            "left": [float(value) for value in point["left"]],
            "right": [float(value) for value in point["right"]],
        }
        for point in points
    ]
    for index, current in enumerate(repaired):
        following = repaired[(index + 1) % len(repaired)]
        start = np.asarray(current["anchor"], dtype=np.float64)
        end = np.asarray(following["anchor"], dtype=np.float64)
        chord = end - start
        chord_squared = float(np.dot(chord, chord))
        if chord_squared <= 1e-12:
            return None

        start_handle = np.asarray(current["right"], dtype=np.float64) - start
        end_handle = np.asarray(following["left"], dtype=np.float64) - end
        start_progress = float(np.dot(start_handle, chord) / chord_squared)
        end_progress = float(np.dot(-end_handle, chord) / chord_squared)
        if start_progress < 0.0:
            start_handle = np.zeros(2, dtype=np.float64)
            start_progress = 0.0
        if end_progress < 0.0:
            end_handle = np.zeros(2, dtype=np.float64)
            end_progress = 0.0

        total_progress = start_progress + end_progress
        if total_progress > progress_budget:
            factor = max(0.0, float(progress_budget)) / total_progress
            start_handle *= factor
            end_handle *= factor
        current["right"] = [float(value) for value in start + start_handle]
        following["left"] = [float(value) for value in end + end_handle]
    return repaired


def _topology_safe_fit(points: list[dict]) -> tuple[list[dict], float] | None:
    """
    Preserve the fitted anchors and repair a local cubic overshoot by reducing
    handle lengths. Maximum-quality cubic candidates are never collapsed to a
    zero-handle polygon here; lower-quality polygon fallback is explicit below.
    """
    progress_repaired = _repair_cubic_progress_controls(points)
    if progress_repaired is None:
        return None
    for factor in (1.0, 0.88, 0.76, 0.64, 0.52, 0.4, 0.28, 0.16):
        candidate = (
            progress_repaired
            if factor == 1.0
            else _scale_cubic_handles(progress_repaired, factor)
        )
        if has_cubic_lateral_twist(candidate):
            # Repair, never reject: on furry boundaries every candidate can
            # carry one twisted segment, and dropping them all would leave no
            # path at all. Downstream QA re-measures the repaired geometry.
            candidate = suppress_hard_lateral_twists_in_points(candidate)
        if (
            has_cubic_backtracking(candidate)
            or has_cubic_handle_overlap(candidate)
            or has_cubic_lateral_twist(candidate)
        ):
            continue
        try:
            intersects = has_cubic_self_intersection(candidate, flatness_px=0.08)
        except ValueError:
            continue
        if not intersects:
            return candidate, factor
    return None


def _tighten_local_hausdorff_outlier(
    anchors: np.ndarray,
    reference: np.ndarray,
    fitted: list[dict],
    sampled: np.ndarray,
    shape: tuple[int, int],
    base_error: float,
    maximum_limit: float = 1.05,
) -> tuple[list[dict], np.ndarray, bool]:
    """Refit only a contour whose isolated maximum error remains visible."""

    def maximum_distance(candidate_sampled: np.ndarray) -> float:
        return max(
            float(np.max(_directed_polyline_distances(reference, candidate_sampled))),
            float(np.max(_directed_polyline_distances(candidate_sampled, reference))),
        )

    best_points = fitted
    best_sampled = sampled
    best_maximum = maximum_distance(sampled)
    # Avoid buying thousands of extra anchors for harmless sub-pixel tails.
    if best_maximum <= maximum_limit:
        return best_points, best_sampled, False
    for factor in (0.7, 0.5, 0.32):
        candidate_points = fit_closed_cubics(
            anchors,
            corner_threshold_degrees=96.0,
            max_error_px=max(0.035, base_error * factor),
        )
        candidate_points = _clamp_path_to_canvas(candidate_points, shape)
        repaired = _topology_safe_fit(candidate_points)
        if repaired is None:
            continue
        candidate_points, _ = repaired
        candidate_sampled = _adaptive_path_samples(candidate_points)
        candidate_maximum = maximum_distance(candidate_sampled)
        if candidate_maximum + 1e-4 < best_maximum:
            best_points = candidate_points
            best_sampled = candidate_sampled
            best_maximum = candidate_maximum
        if best_maximum <= maximum_limit:
            break
    return best_points, best_sampled, best_points is not fitted


def _enforce_photoshop_2022_anchor_limit(
    anchors: np.ndarray,
    fitted: list[dict],
    sampled: np.ndarray,
    shape: tuple[int, int],
    base_error: float,
    limit: int | None = None,
    *,
    allow_global_refit: bool = True,
) -> tuple[list[dict], np.ndarray, bool]:
    """Photoshop 23 accepts 1000, but rejects ~1500 points in one subpath."""
    if limit is None:
        limit = int(os.environ.get("AUTO_PATH_MAX_ANCHORS_PER_SUBPATH", "1000"))
    if limit <= 0:
        return fitted, sampled, False
    if len(fitted) <= limit:
        return fitted, sampled, False
    if not allow_global_refit:
        raise VectorizationError(
            f"QA-approved contour exceeds Photoshop 2022's {limit}-anchor subpath limit"
        )
    # Increase the Schneider tolerance only for the oversized contour.  The
    # first candidate under the host limit is the densest/most accurate one.
    for factor in (1.35, 1.6, 2.0, 2.5, 3.2, 4.2, 5.5, 7.0, 8.5, 9.0):
        candidate_points = fit_closed_cubics(
            anchors,
            corner_threshold_degrees=96.0,
            max_error_px=max(base_error * factor, 0.12),
        )
        candidate_points = _clamp_path_to_canvas(candidate_points, shape)
        repaired = _topology_safe_fit(candidate_points)
        if repaired is None:
            continue
        candidate_points, _ = repaired
        if len(candidate_points) > limit:
            continue
        candidate_sampled = _adaptive_path_samples(candidate_points)
        return candidate_points, candidate_sampled, True
    raise VectorizationError(
        f"Contour requires more than Photoshop 2022's {limit}-anchor subpath limit"
    )


def _candidate_geometry(item: CubicFitCandidate) -> tuple[float, float, float, float, float]:
    return (
        item.continuous_p95,
        item.continuous_p99,
        item.hausdorff,
        item.segment_p95,
        item.segment_hausdorff,
    )


def _accuracy_key(
    item: CubicFitCandidate,
    limits: tuple[float, float, float, float, float],
) -> tuple:
    ratios = tuple(
        metric / max(limit, 1e-12)
        for metric, limit in zip(_candidate_geometry(item), limits, strict=True)
    )
    # Minimax prevents one excellent average from hiding a conspicuous tail.
    # Anchor count is deliberately after every geometric measurement.
    return (
        max(ratios),
        sum(ratios),
        item.segment_hausdorff,
        item.hausdorff,
        item.segment_p95,
        item.continuous_p99,
        item.continuous_p95,
        item.anchor_count,
        -item.handle_factor,
    )


def _geometry_accuracy_frontier(
    items: list[CubicFitCandidate],
    limits: tuple[float, float, float, float, float],
) -> list[CubicFitCandidate]:
    """Keep candidates not dominated on any measured geometry dimension.

    Anchor count is not part of this frontier. A denser fit with better P99,
    Hausdorff or ordered-arc tails must remain available for local repair even
    when another candidate has similar P95 and fewer points.
    """
    frontier: list[CubicFitCandidate] = []
    for index, item in enumerate(items):
        metrics = _candidate_geometry(item)
        dominated = False
        for other_index, other in enumerate(items):
            if other_index == index:
                continue
            other_metrics = _candidate_geometry(other)
            if (
                all(other_value <= value + 1e-12 for other_value, value in zip(other_metrics, metrics, strict=True))
                and any(other_value < value - 1e-12 for other_value, value in zip(other_metrics, metrics, strict=True))
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(item)
    return sorted(frontier, key=lambda item: _accuracy_key(item, limits))


def _select_accuracy_first(
    candidates: list[CubicFitCandidate],
    limits: tuple[float, float, float, float, float],
) -> CubicFitCandidate:
    """Choose the least-wrong cubic when nothing satisfied the hard gates.

    A global nearest-boundary score can hide one conspicuous shortcut in a
    concavity. The worst ordered-arc error therefore leads the ordering,
    followed by whole-contour tail metrics. Anchor count is deliberately last:
    it may settle a geometry tie, but it can never purchase visible error.
    """
    return min(candidates, key=lambda item: _accuracy_key(item, limits))


def _select_hand_style_first(
    candidates: list[CubicFitCandidate],
    limits: tuple[float, float, float, float, float],
) -> CubicFitCandidate:
    """Choose among candidates that ALL satisfy the hard accuracy gates.

    The supplied manual production paths show that once the geometry promise
    is met, a retoucher prefers the sparser editable representation: alphadorn
    is drawn with 122 anchors where accuracy-first selection spent 438 for a
    boundary difference far below what is visible at 300% zoom. Anchor economy
    therefore leads; the normalized-minimax accuracy key settles ties so equal
    anchor counts still pick the more faithful curve.
    """
    return min(
        candidates,
        key=lambda item: (item.anchor_count, _accuracy_key(item, limits)),
    )


def _continuous_quality_band(
    candidates: list[CubicFitCandidate],
    practical_limit: float,
) -> list[CubicFitCandidate]:
    """Keep candidates jointly close to the best P95, P99 and Hausdorff.

    The independent best values can belong to different candidates. Their
    narrow bands then have an empty intersection even though every candidate
    is valid. In that case retain the candidate(s) with the smallest worst
    normalized violation so compound-path generation cannot abort on
    ``min([])``.
    """
    if not candidates:
        return []
    best_boundary = min(item.continuous_p95 for item in candidates)
    best_p99 = min(item.continuous_p99 for item in candidates)
    best_hausdorff = min(item.hausdorff for item in candidates)
    band_limit = min(
        practical_limit,
        max(best_boundary + 0.08, best_boundary * 1.12),
    )
    p99_limit = max(best_p99 + 0.08, best_p99 * 1.15)
    hausdorff_limit = max(best_hausdorff + 0.12, best_hausdorff * 1.20)
    band = [
        item
        for item in candidates
        if item.continuous_p95 <= band_limit
        and item.continuous_p99 <= p99_limit
        and item.hausdorff <= hausdorff_limit
    ]
    if band:
        return band

    epsilon = 1e-12

    def joint_violation(item: CubicFitCandidate) -> float:
        return max(
            item.continuous_p95 / max(band_limit, epsilon),
            item.continuous_p99 / max(p99_limit, epsilon),
            item.hausdorff / max(hausdorff_limit, epsilon),
        )

    best_violation = min(joint_violation(item) for item in candidates)
    return [
        item
        for item in candidates
        if joint_violation(item) <= best_violation + 1e-12
    ]


def _circular_gaussian_smooth(values: np.ndarray, sigma_vertices: float) -> np.ndarray:
    """Gaussian-smooth per-vertex 2D samples of a closed polyline."""
    radius = int(min(max(3, round(3.0 * sigma_vertices)), len(values) // 2))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma_vertices) ** 2)
    kernel /= kernel.sum()
    padded = np.concatenate((values[-radius:], values, values[:radius]))
    return np.stack(
        [np.convolve(padded[:, axis], kernel, mode="valid") for axis in range(2)],
        axis=1,
    )


def _circular_rolling_max(values: np.ndarray, radius: int) -> np.ndarray:
    """Per-vertex max over a symmetric circular window."""
    if radius <= 0:
        return values
    padded = np.concatenate((values[-radius:], values, values[:radius]))
    window = 2 * radius + 1
    stacked = np.lib.stride_tricks.sliding_window_view(padded, window)
    return stacked.max(axis=1)


def _curvature_magnitude(curve: np.ndarray, spacing: float) -> np.ndarray:
    """Unsigned curvature of a closed polyline sampled ~uniformly."""
    step = max(spacing, 1e-9)
    first = (np.roll(curve, -1, axis=0) - np.roll(curve, 1, axis=0)) / (2.0 * step)
    second = (np.roll(curve, -1, axis=0) - 2.0 * curve + np.roll(curve, 1, axis=0)) / (step * step)
    numerator = np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
    denominator = np.maximum((first[:, 0] ** 2 + first[:, 1] ** 2) ** 1.5, 1e-9)
    return numerator / denominator


def _texture_amplitude(
    points: np.ndarray,
    sigma_vertices: float,
    mean_spacing: float,
    zone_radius: int,
    fuzzy_cap: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-vertex texture amplitude with the curvature shrink removed.

    Gaussian smoothing pulls a *smooth but curved* boundary inward by about
    kappa * sigma^2 / 2 (curve-shortening flow); measuring raw deviation would
    misread a clean circle as organic texture. Subtracting that systematic
    term leaves only genuine boundary texture (yarn scallops, fur, leaf
    serration). Returns ``(smooth, allowed)``.
    """
    smooth = _circular_gaussian_smooth(points, sigma_vertices)
    deviation = np.linalg.norm(points - smooth, axis=1)
    sigma_px = sigma_vertices * mean_spacing
    curvature_shift = _curvature_magnitude(smooth, mean_spacing) * (sigma_px * sigma_px) * 0.5
    texture = np.maximum(deviation - curvature_shift, 0.0)
    allowed = np.clip(_circular_rolling_max(texture, zone_radius), 0.0, fuzzy_cap)
    return smooth, allowed


def _idealize_fuzzy_contour(
    contour: np.ndarray,
    document_scale: float,
    *,
    hard_band_document_px: float = 1.0,
    fuzzy_cap_document_px: float = 12.0,
    smoothing_sigma_document_px: float = 6.0,
) -> tuple[np.ndarray, float]:
    """Trace fuzzy boundary spans the way a retoucher would: through the fuzz.

    The hand-drawn JP client paths deviate from the raster boundary by the
    local fuzz amplitude (keychain yarn fringes, knit-hat fur: median 1.4px
    but 3-12px inside fuzzy zones) while staying within ~1 document pixel on
    clean edges. Instead of loosening the fit gates, this idealizes the
    *reference* contour that all gates measure against: every vertex may move
    toward an arc-smoothed version of the contour by at most its own measured
    roughness, capped at the plan's fuzzy band. On smooth/hard contours the
    measured roughness stays below the hard band and the contour is returned
    unchanged, so existing gate semantics and regression behaviour hold.

    Returns ``(contour, tolerance_scale)``. The scale is how many hard bands
    of tolerance this contour's typical fuzz grants: the hand-drawn samples
    hold ~1.4px on clean edges but 2-4px on organic/fuzzy spans, so every
    accuracy gate for this contour is multiplied by that factor. Clean
    contours always report 1.0.
    """
    points = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    count = len(points)
    if count < 24 or document_scale <= 0.0:
        return points, 1.0
    closing_segments = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    mean_spacing = float(np.mean(closing_segments))
    if mean_spacing <= 1e-9:
        return points, 1.0
    sigma_vertices = (smoothing_sigma_document_px / document_scale) / mean_spacing
    if sigma_vertices < 0.75:
        return points, 1.0
    hard_band = hard_band_document_px / document_scale
    fuzzy_cap = fuzzy_cap_document_px / document_scale

    original = points
    tolerance_scale = 1.0
    for attempt in range(3):
        # A vertex in the valley between two fuzz spikes is itself close to
        # the smoothed curve; widen each spike's amplitude across its zone so
        # the whole fuzzy span earns the same allowance.
        zone_radius = int(min(max(1, round(2.0 * sigma_vertices)), count // 2))
        smooth, allowed = _texture_amplitude(
            original, sigma_vertices, mean_spacing, zone_radius, fuzzy_cap
        )
        if attempt == 0:
            # Texture amplitude must be measured at the texture's own scale:
            # crochet scallops (20-40px wavelength) barely deviate from a 6px
            # smoothing yet a retoucher treats them as organic material with a
            # 2-4px band (measured across the 4 hand-drawn GT files). Combine
            # the fine scale with a coarser one, then map the amplitude onto
            # the plan's tolerance bands instead of scaling linearly.
            _, coarse_allowed = _texture_amplitude(
                original, sigma_vertices * 2.67, mean_spacing, zone_radius, fuzzy_cap
            )
            amplitude_document = float(
                np.percentile(np.maximum(allowed, coarse_allowed), 75.0)
            ) * document_scale
            if amplitude_document <= hard_band_document_px:
                tolerance_scale = 1.0  # clean edge: keep the exact gates
            else:
                # PLAN_HAND_STYLE_QUALITY section 2.3: organic band 2-4px;
                # the fuzzy band up to 12px is granted through the
                # idealization movement itself, so the residual fit band
                # tops out at 4px.
                band_document = min(4.0, max(2.0, 1.2 * amplitude_document))
                tolerance_scale = band_document / 0.30
        if float(np.max(allowed)) <= hard_band:
            return points, tolerance_scale  # geometry already smooth at fine scale
        # 0 below the hard band, saturating to 1 at twice the hard band.
        weight = np.clip((allowed - hard_band) / max(hard_band, 1e-9), 0.0, 1.0)
        movement = (smooth - original) * weight[:, None]
        norms = np.linalg.norm(movement, axis=1)
        overshoot = norms > allowed
        if np.any(overshoot):
            movement[overshoot] *= (allowed[overshoot] / norms[overshoot])[:, None]
        idealized = original + movement

        raw_area = abs(signed_area([tuple(point) for point in original]))
        ideal_area = abs(signed_area([tuple(point) for point in idealized]))
        area_ok = abs(ideal_area - raw_area) <= max(0.08 * raw_area, 64.0)
        if area_ok and not has_self_intersection([tuple(map(float, point)) for point in idealized]):
            return idealized, tolerance_scale
        sigma_vertices *= 0.5
        if sigma_vertices < 0.75:
            break
    return points, tolerance_scale


def _fit_human_style_path(
    contour: np.ndarray,
    operation: str,
    shape: tuple[int, int],
    options: VectorizeRequest,
    image: ImagePayload,
    *,
    idealize_fuzz: bool = True,
) -> PathCandidate:
    base_error = _fit_error_preview(options, image)
    # Classify the source BEFORE any cleanup: spur removal returns float64
    # coordinates even for an integer pixel contour.
    subpixel_source = np.issubdtype(np.asarray(contour).dtype, np.floating)
    # Zero-area retraced spurs (one-pixel appendages) make every sub-pixel
    # simplification self-intersect; they carry no fillable geometry.
    contour = remove_contour_spurs(contour)
    if len(np.asarray(contour).reshape(-1, 2)) >= 3:
        # Orient the source itself. The ordered-arc QA walks fitted anchors
        # one cyclic lap along this reference; a binary-repair contour whose
        # traversal direction differs from the operation winding would make
        # that mapping impossible even though the geometry is correct.
        contour = _ensure_operation_winding(
            np.asarray(contour, dtype=np.float64).reshape(-1, 2),
            operation,
        )
    fuzz_tolerance_scale = 1.0
    if _is_jp_client_exact(options) and idealize_fuzz:
        # PLAN_HAND_STYLE_QUALITY Phase 1.3/1.4: every accuracy gate below
        # measures against the retoucher's idealized boundary instead of the
        # raster fuzz, and the contour's own fuzz amplitude widens its gates
        # the same way a retoucher relaxes on organic material (hand samples:
        # ~1.4px on clean edges, 2-4px on yarn/leaves). Clean contours keep
        # scale 1.0 and are byte-identical to the previous behaviour.
        contour, fuzz_tolerance_scale = _idealize_fuzzy_contour(
            np.asarray(contour, dtype=np.float64).reshape(-1, 2),
            _document_scale(image),
        )
    pre_fit_warning: str | None = None
    if options.accuracy == "maximum" and subpixel_source:
        base_error = max(
            0.1,
            _target_boundary_error_document(options) / _document_scale(image) * 0.3,
        ) * fuzz_tolerance_scale
    # Only discard sub-pixel jitter before Schneider fitting. Perimeter-relative
    # epsilon over-simplifies large documents and rounds product corners.
    anchors = None
    # Pixel contours can contain tiny retraced/collinear runs that the strict
    # topology validator correctly flags as overlap. JP Exact stays within a
    # document-pixel simplification envelope; a 0.18 analysis-pixel floor was
    # already large enough to erase details visible in the supplied paths.
    if subpixel_source and options.accuracy == "maximum" and _is_jp_client_exact(options):
        document_scale = _document_scale(image)
        # The tight envelope keeps clean edges exact. The escalating tail is a
        # topology rescue for thin structures (flower stamen/filament isocurves
        # that self-intersect under a tight RDP): a coarser simplification of
        # THAT one contour is preferable to failing the whole document, and it
        # surfaces as a review item downstream.
        simplification_epsilons = tuple(
            value * fuzz_tolerance_scale / document_scale
            for value in (0.05, 0.075, 0.10, 0.15, 0.20, 0.35, 0.6, 1.0, 1.8, 3.0, 5.0)
        )
    else:
        simplification_epsilons = (
            max(0.18, base_error * 0.35),
            max(0.5, base_error * 0.8),
            max(0.75, base_error * 1.2),
            max(1.0, base_error * 1.8),
            max(1.5, base_error * 2.7),
            max(2.0, base_error * 3.6),
            max(3.0, base_error * 5.2),
            max(4.5, base_error * 7.5),
            max(6.0, base_error * 10.0),
        )
    for epsilon in simplification_epsilons:
        candidate = simplify_contour(contour, epsilon)
        if len(candidate) < 3:
            continue
        candidate = _ensure_operation_winding(candidate, operation)
        if not has_self_intersection([tuple(map(float, point)) for point in candidate]):
            anchors = candidate
            break
    if anchors is None:
        # A sub-pixel marching loop can retrace itself over a fraction of one
        # pixel (tea fragments, chain highlights, and thin flower stamens /
        # filaments whose alpha isocurve is a near-zero-area sliver). Preserve
        # the component with a local convex envelope instead of aborting the
        # whole Photoshop document because one microscopic loop cannot survive
        # RDP. In JP Exact this rescue is allowed ONLY for a small sliver: a
        # large silhouette that cannot be simplified is a real failure and
        # must still raise rather than be convexified into a blob.
        raw_points = np.asarray(contour, dtype=np.float32).reshape(-1, 2)
        sliver_area = abs(cv2.contourArea(raw_points.reshape(-1, 1, 2)))
        image_area = float(max(1, shape[0] * shape[1]))
        is_small_sliver = sliver_area <= max(256.0, 0.0008 * image_area)
        if subpixel_source and _is_jp_client_exact(options) and not is_small_sliver:
            raise VectorizationError(
                "JP Client Exact could not simplify a sub-pixel contour without changing its topology"
            )
        hull = cv2.convexHull(raw_points.reshape(-1, 1, 2)).reshape(-1, 2).astype(np.float64)
        if len(hull) < 3 or abs(cv2.contourArea(hull.astype(np.float32))) <= 1e-8:
            raise VectorizationError("Topology check could not produce a valid simplified contour")
        anchors = _ensure_operation_winding(hull, operation)
        pre_fit_warning = "A degenerate sub-pixel loop was preserved with a local convex envelope."

    # Raster QC is local to this contour. Allocating and distance-transforming
    # the full 4096px canvas for every hole made spoke-heavy compound paths
    # hundreds of times slower without changing the measured boundary error.
    contour_points = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    contour_x, contour_y, contour_width, contour_height = cv2.boundingRect(
        contour_points.astype(np.float32).reshape(-1, 1, 2)
    )
    padding = 10
    crop_left = max(0, contour_x - padding)
    crop_top = max(0, contour_y - padding)
    crop_right = min(shape[1], contour_x + contour_width + padding)
    crop_bottom = min(shape[0], contour_y + contour_height + padding)
    local_shape = (crop_bottom - crop_top, crop_right - crop_left)
    crop_offset = np.asarray([crop_left, crop_top], dtype=np.float64)
    local_contour = contour.astype(np.float64) - crop_offset
    reference = np.zeros(local_shape, dtype=np.uint8)
    cv2.fillPoly(reference, [np.rint(local_contour).astype(np.int32)], 255)
    if subpixel_source and options.accuracy == "maximum":
        target_floor = 0.22
    elif options.accuracy == "maximum":
        # Integer masks contain a one-pixel staircase; demanding sub-pixel
        # raster agreement merely turns that quantisation into extra anchors.
        target_floor = 0.8
    else:
        target_floor = 0.45
    target_preview = max(target_floor, _target_boundary_error_document(options) / _document_scale(image)) * fuzz_tolerance_scale
    # Try progressively looser fits and keep the fewest anchors that still meet
    # the pixel boundary target—similar to how a skilled Pen Tool operator works.
    # If aggressively locking corners creates an invalid curve on a smooth,
    # anti-aliased boundary, relax the corner threshold before rejecting it.
    valid: list[CubicFitCandidate] = []
    all_fallback: list[CubicFitCandidate] = []
    # Evaluate every corner sensitivity before choosing. Returning from the
    # first threshold biased the result toward hundreds of false raster corners.
    # The fitter already performs multi-scale corner detection.  Repeating
    # three corner thresholds multiplied work by 3 without adding candidates
    # on spoke-heavy alpha mattes (100+ compound holes).
    corner_thresholds = (
        (96.0,)
        if options.accuracy == "maximum" and subpixel_source
        else (150.0, 122.0, 96.0)
    )
    if options.accuracy == "maximum" and subpixel_source and _is_jp_client_exact(options):
        # Include long-span fits: the supplied manual paths describe rings and
        # small metal loops with 2-4 cubics, while still using hundreds of
        # anchors on truly rough tea/fibre outlines. Every candidate remains
        # subject to continuous P95/P99/Hausdorff gates below.
        fit_multipliers = (0.75, 1.5, 3.0, 6.0, 10.0, 16.0, 24.0, 32.0)
    elif options.accuracy == "maximum" and subpixel_source:
        fit_multipliers = (0.9, 1.6, 2.8, 4.6)
    elif options.accuracy == "maximum":
        fit_multipliers = (0.9, 1.6, 2.8, 4.6, 7.0)
    else:
        fit_multipliers = (0.9, 1.25, 1.75, 2.5, 3.6, 5.2)
    fit_functions = (
        (fit_closed_cubics_free, fit_closed_cubics)
        if options.accuracy == "maximum" and subpixel_source and _is_jp_client_exact(options)
        else (fit_closed_cubics,)
    )
    for corner_threshold in corner_thresholds:
        for multiplier in fit_multipliers:
            for fit_function in fit_functions:
                fitted = fit_function(
                    anchors,
                    corner_threshold_degrees=corner_threshold,
                    max_error_px=base_error * multiplier,
                )
                fitted = _clamp_path_to_canvas(fitted, shape)
                repaired = _topology_safe_fit(fitted)
                if repaired is None:
                    continue
                fitted, handle_factor = repaired
                sampled = _adaptive_path_samples(fitted)
                candidate_raster = np.zeros(local_shape, dtype=np.uint8)
                cv2.fillPoly(candidate_raster, [np.rint(sampled - crop_offset).astype(np.int32)], 255)
                raster_error = _boundary_p95(reference, candidate_raster)
                if options.accuracy == "maximum" and subpixel_source:
                    continuous_p95, continuous_p99, hausdorff = _continuous_pair_metrics(
                        contour_points,
                        sampled,
                    )
                else:
                    continuous_p95 = continuous_p99 = hausdorff = raster_error
                if (
                    options.accuracy == "maximum"
                    and subpixel_source
                    and _is_jp_client_exact(options)
                ):
                    segment_p95, segment_hausdorff = _segment_correspondence_metrics(
                        fitted,
                        contour_points,
                    )
                else:
                    segment_p95 = continuous_p95
                    segment_hausdorff = hausdorff
                candidate = CubicFitCandidate(
                    points=fitted,
                    sampled=sampled,
                    handle_factor=handle_factor,
                    raster_p95=raster_error,
                    continuous_p95=continuous_p95,
                    continuous_p99=continuous_p99,
                    hausdorff=hausdorff,
                    segment_p95=segment_p95,
                    segment_hausdorff=segment_hausdorff,
                )
                all_fallback.append(candidate)
                if options.accuracy == "maximum" and subpixel_source:
                    p99_target = max(target_preview * 1.8, 0.4)
                    hausdorff_target = max(target_preview * 4.0, 0.85)
                    meets_target = (
                        continuous_p95 <= target_preview
                        and continuous_p99 <= p99_target
                        and hausdorff <= hausdorff_target
                    )
                    if _is_jp_client_exact(options):
                        document_scale = _document_scale(image)
                        segment_p95_target = max(
                            target_preview * 1.4,
                            0.45,
                            0.8 / document_scale,
                        )
                        segment_hausdorff_target = max(
                            target_preview * 3.0,
                            0.7,
                            1.25 / document_scale,
                        )
                        meets_target = (
                            meets_target
                            and segment_p95 <= segment_p95_target
                            and segment_hausdorff <= segment_hausdorff_target
                        )
                else:
                    meets_target = raster_error <= target_preview
                if meets_target:
                    valid.append(candidate)
    if options.accuracy == "maximum" and subpixel_source and _is_jp_client_exact(options):
        document_scale = _document_scale(image)
        # At 300% zoom, the old 1.25 px local gate allowed a visible 3.75 px
        # screen miss. The supplied production paths support a substantially
        # tighter envelope. Express it in document pixels, then map it back to
        # the analysis raster with only a small numerical floor.
        jp_accuracy_limits = tuple(
            limit * fuzz_tolerance_scale for limit in _jp_accuracy_limits(image)
        )
        (
            global_p95_limit,
            global_p99_limit,
            global_hausdorff_limit,
            segment_p95_limit,
            segment_hausdorff_limit,
        ) = jp_accuracy_limits
        # A production path is rarely uniformly difficult. Start from several
        # global candidates spanning cheap-to-detailed and recursively split
        # only their wrong cubics. This mirrors a retoucher correcting local
        # Pen-Tool spans and avoids turning one bad petal notch into 990
        # anchors everywhere. Keep the five-metric geometry frontier: P95 alone
        # can hide a bad P99/Hausdorff or an ordered-arc shortcut, so every
        # non-dominated geometric starting point is offered to local repair.
        coarse_pool = [
            item
            for item in all_fallback
            if item.anchor_count <= 950
            and item.continuous_p95 <= max(target_preview, 1.0 / document_scale)
            and item.continuous_p99 <= max(0.5, 2.0 / document_scale)
            and item.hausdorff <= max(1.0, 6.5 / document_scale)
        ]
        coarse_candidates = _geometry_accuracy_frontier(coarse_pool, jp_accuracy_limits)
        hybrid_candidates: list[CubicFitCandidate] = []
        for coarse in coarse_candidates:
            refined = _locally_refine_cubic_candidate(
                coarse,
                contour_points,
                segment_p95_limit=segment_p95_limit,
                segment_hausdorff_limit=segment_hausdorff_limit,
                base_error=base_error,
            )
            if refined is not None and refined.anchor_count <= 1000:
                hybrid_candidates.append(refined)
        all_fallback.extend(hybrid_candidates)
        manual_style_candidates = [
            item
            for item in all_fallback
            if item.continuous_p95 <= global_p95_limit
            and item.continuous_p99 <= global_p99_limit
            and item.hausdorff <= global_hausdorff_limit
            and item.segment_p95 <= segment_p95_limit
            and item.segment_hausdorff <= segment_hausdorff_limit
        ]
        # Do not silently fall back to the earlier loose gate in the exact
        # profile. If no candidate passes, the accuracy-first fallback below
        # still returns the least-wrong topology-safe curve with a warning.
        valid = manual_style_candidates
    def _reclaim_jp_anchors(
        candidate: CubicFitCandidate,
        *,
        gate_verified: bool = False,
    ) -> CubicFitCandidate:
        """Merge anchor clusters; escalate toward the hand chord budget.

        Every merge is verified against the ordered-arc gates (or the
        candidate's own current quality if it is a fallback), so escalation
        can trade anchors for nothing except representation economy. For a
        candidate that PASSED the hard gates the escalation runs all the way
        to the hand-drawn ~30 document px chord budget (PLAN_HAND_STYLE
        section 1.1) — spans whose merge would break a gate keep their
        anchors. A least-wrong fallback candidate has no gate margin to
        spend, so it only escalates to satisfy the Photoshop host cap as
        before.
        """
        candidate = _merge_short_cubic_spans(
            candidate,
            contour_points,
            segment_p95_limit=segment_p95_limit,
            segment_hausdorff_limit=segment_hausdorff_limit,
        )
        baseline = candidate
        baseline_metrics: tuple[float, float] | None = None
        if not gate_verified:
            # A least-wrong fallback has no gate margin to spend: measure its
            # worst ordered-arc error now and revert the whole escalation if
            # merging makes that worse (the per-span acceptance can shift the
            # global maximum, which is what tripped the final QA before).
            baseline_metrics = _segment_correspondence_metrics(
                baseline.points, contour_points
            )
        spacing = 3.0
        chord_budget = max(24.0, 30.0 / max(_document_scale(image), 1e-6))
        while spacing <= chord_budget:
            merged = _merge_short_cubic_spans(
                candidate,
                contour_points,
                segment_p95_limit=segment_p95_limit,
                segment_hausdorff_limit=segment_hausdorff_limit,
                min_chord_px=spacing,
            )
            if merged.anchor_count == candidate.anchor_count:
                spacing *= 1.6
            candidate = merged
        if baseline_metrics is not None and candidate is not baseline:
            merged_metrics = _segment_correspondence_metrics(candidate.points, contour_points)
            if (
                merged_metrics[0] > baseline_metrics[0] + 1e-6
                or merged_metrics[1] > baseline_metrics[1] + 1e-6
            ):
                return baseline
        return candidate

    if valid:
        if options.accuracy == "maximum" and subpixel_source and _is_jp_client_exact(options):
            # Every candidate here satisfied the absolute JP gates; pick the
            # hand-style (sparsest) one, then reclaim anchors the recursive
            # splitter placed closer than a retoucher would.
            selected = _select_hand_style_first(valid, jp_accuracy_limits)
            selected = _reclaim_jp_anchors(selected, gate_verified=True)
        elif options.accuracy == "maximum" and subpixel_source:
            # Every item here already satisfies absolute P95/P99/Hausdorff
            # gates. Prefer the smallest editable Pen-Tool representation;
            # raster ties must not buy dozens of AA-noise anchors.
            selected = min(
                valid,
                key=lambda item: (
                    item.anchor_count,
                    item.continuous_p95 + item.continuous_p99 * 0.25 + item.hausdorff * 0.1,
                    -item.handle_factor,
                ),
            )
        else:
            selected = min(
                valid,
                key=lambda item: (item.anchor_count, item.raster_p95, -item.handle_factor),
            )
        fitted = selected.points
        sampled = selected.sampled
        handle_factor = selected.handle_factor
        tightened = False
        if (
            subpixel_source
            and options.accuracy == "maximum"
            and not _is_jp_client_exact(options)
        ):
            maximum_limit = 1.05
            fitted, sampled, tightened = _tighten_local_hausdorff_outlier(
                anchors,
                contour_points,
                fitted,
                sampled,
                shape,
                base_error,
                maximum_limit,
            )
        fitted, sampled, photoshop_capped = _enforce_photoshop_2022_anchor_limit(
            anchors,
            fitted,
            sampled,
            shape,
            base_error,
            allow_global_refit=not _is_jp_client_exact(options),
        )
        warning = pre_fit_warning
        if tightened:
            tighten_warning = "A localized high-Hausdorff segment was refit at a tighter cubic tolerance."
            warning = f"{warning} {tighten_warning}" if warning else tighten_warning
        if photoshop_capped:
            cap_warning = "Subpath was adaptively refit to Photoshop 2022's 1000-anchor host limit."
            warning = f"{warning} {cap_warning}" if warning else cap_warning
        if handle_factor < 0.999:
            handle_warning = f"Cubic handles were shortened to {handle_factor:.0%} to preserve path topology."
            warning = f"{warning} {handle_warning}" if warning else handle_warning
        return PathCandidate(
            operation=operation,
            sampled_preview=sampled,
            points=fitted,
            reference_preview=contour_points,
            warning=warning,
            tolerance_scale=fuzz_tolerance_scale,
        )
    if not all_fallback:
        if options.accuracy == "maximum":
            raise VectorizationError(
                "Maximum mode rejected every smooth cubic fit; refusing a zero-handle polygon fallback"
            )
        # Highly textured or furry masks can make every smooth cubic candidate
        # self-intersect even though the source contour itself is valid. Keep a
        # topology-safe, raster-checked polygon in that case instead of
        # dropping the whole foreground component.
        polygon_candidates: list[tuple[int, float, np.ndarray]] = []
        for multiplier in (0.8, 1.2, 1.8, 2.8, 4.0, 6.0, 9.0, 13.0):
            pruned = simplify_contour(contour, max(0.5, base_error * multiplier))
            if len(pruned) < 3:
                continue
            pruned = _ensure_operation_winding(pruned, operation)
            if has_self_intersection([tuple(map(float, point)) for point in pruned]):
                continue
            polygon_raster = np.zeros(local_shape, dtype=np.uint8)
            cv2.fillPoly(polygon_raster, [np.rint(pruned - crop_offset).astype(np.int32)], 255)
            polygon_error = _boundary_p95(reference, polygon_raster)
            polygon_candidates.append((len(pruned), polygon_error, pruned))
        if not polygon_candidates:
            raise VectorizationError("Contour could not be represented without self-intersection")
        acceptable = [item for item in polygon_candidates if item[1] <= max(_target_boundary_error_document(options) / _document_scale(image), 1.5)]
        _, _, anchors = min(acceptable or polygon_candidates, key=lambda item: (item[0], item[1]))
        polygon = [{
            "anchor": [float(anchor[0]), float(anchor[1])],
            "left": [float(anchor[0]), float(anchor[1])],
            "right": [float(anchor[0]), float(anchor[1])],
            "kind": "corner",
        } for anchor in anchors]
        return PathCandidate(
            operation=operation,
            sampled_preview=anchors,
            points=polygon,
            reference_preview=contour_points,
            warning="Smooth cubic fit was rejected by topology checks; retained a raster-validated polygon for review.",
            tolerance_scale=fuzz_tolerance_scale,
        )
    # If the binary raster cannot attain the sub-pixel target, choose the knee
    # of the error/anchor Pareto curve. Hundreds of extra anchors that improve
    # a quantized edge by only a fraction of a pixel reproduce antialias noise,
    # not a path a retoucher would draw. The small anchor penalty is expressed
    # in preview pixels, while the hard practical limit still prevents visible
    # corner cutting.
    practical_limit = max(target_preview * 2.35, 2.0)
    use_continuous = options.accuracy == "maximum" and subpixel_source

    def boundary_error(candidate: CubicFitCandidate) -> float:
        return candidate.continuous_p95 if use_continuous else candidate.raster_p95

    practical = [item for item in all_fallback if boundary_error(item) <= practical_limit]
    if practical and use_continuous and _is_jp_client_exact(options):
        selected = _select_accuracy_first(practical, jp_accuracy_limits)
        selected = _reclaim_jp_anchors(selected)
    elif practical and use_continuous:
        # Establish a narrow Pareto band around the most accurate curve, then
        # choose the one a retoucher would rather edit. Tail metrics prevent a
        # compact candidate with one conspicuous flat spot or hook from hiding
        # behind a good P95.
        pareto_band = _continuous_quality_band(practical, practical_limit)
        selected = min(
            pareto_band,
            key=lambda item: (
                item.anchor_count,
                item.continuous_p95 + item.continuous_p99 * 0.25 + item.hausdorff * 0.1,
                -item.handle_factor,
            ),
        )
    elif practical:
        # Same band-then-sparse rule as the continuous branch: a binary mask
        # cannot encode sub-half-pixel boundary truth, so within half a pixel
        # of the best achievable raster error a retoucher always keeps the
        # sparser editable path.
        best_raster = min(item.raster_p95 for item in practical)
        raster_band = max(best_raster + 0.5, best_raster * 1.5)
        selected = min(
            (item for item in practical if item.raster_p95 <= raster_band),
            key=lambda item: (
                item.anchor_count,
                item.raster_p95,
                -item.handle_factor,
            ),
        )
    else:
        selected = min(
            all_fallback,
            key=lambda item: (boundary_error(item), item.anchor_count, -item.handle_factor),
        )
    error = boundary_error(selected)
    fitted = selected.points
    sampled = selected.sampled
    handle_factor = selected.handle_factor
    # A Pen Tool-quality path must never prefer a pretty but visibly incorrect
    # curve. Keep a corner-safe polyline when no cubic candidate is within a
    # practical raster tolerance; its anchors remain editable and can be pruned
    # manually rather than silently cutting through the object.
    if error > practical_limit and options.accuracy != "maximum":
        polygon_candidates: list[tuple[int, float, np.ndarray]] = []
        # Douglas–Peucker pruning is safe here because every candidate is
        # raster-checked against the original contour. It turns staircase mask
        # samples into a small, manually editable corner path.
        for multiplier in (1.0, 1.5, 2.2, 3.2, 4.8, 7.0, 10.0):
            pruned = simplify_contour(contour, max(0.5, base_error * multiplier))
            if len(pruned) < 3:
                continue
            pruned = _ensure_operation_winding(pruned, operation)
            if has_self_intersection([tuple(map(float, point)) for point in pruned]):
                continue
            polygon_raster = np.zeros(local_shape, dtype=np.uint8)
            cv2.fillPoly(polygon_raster, [np.rint(pruned - crop_offset).astype(np.int32)], 255)
            polygon_error = _boundary_p95(reference, polygon_raster)
            if polygon_error <= max(target_preview, 1.5):
                polygon_candidates.append((len(pruned), polygon_error, pruned))
        if polygon_candidates:
            _, _, anchors = min(polygon_candidates, key=lambda item: (item[0], item[1]))
        polygon = [{
            "anchor": [float(anchor[0]), float(anchor[1])],
            "left": [float(anchor[0]), float(anchor[1])],
            "right": [float(anchor[0]), float(anchor[1])],
            "kind": "corner",
        } for anchor in anchors]
        return PathCandidate(
            operation=operation,
            sampled_preview=anchors,
            points=polygon,
            reference_preview=contour_points,
            warning="Cubic fit exceeded the pixel-error guard; retained a corner-safe path for review.",
            tolerance_scale=fuzz_tolerance_scale,
        )
    warning = pre_fit_warning
    tightened = False
    if (
        subpixel_source
        and options.accuracy == "maximum"
        and not _is_jp_client_exact(options)
    ):
        maximum_limit = 1.05
        fitted, sampled, tightened = _tighten_local_hausdorff_outlier(
            anchors,
            contour_points,
            fitted,
            sampled,
            shape,
            base_error,
            maximum_limit,
        )
    fitted, sampled, photoshop_capped = _enforce_photoshop_2022_anchor_limit(
        anchors,
        fitted,
        sampled,
        shape,
        base_error,
        allow_global_refit=not _is_jp_client_exact(options),
    )
    if tightened:
        tighten_warning = "A localized high-Hausdorff segment was refit at a tighter cubic tolerance."
        warning = f"{warning} {tighten_warning}" if warning else tighten_warning
    if photoshop_capped:
        cap_warning = "Subpath was adaptively refit to Photoshop 2022's 1000-anchor host limit."
        warning = f"{warning} {cap_warning}" if warning else cap_warning
    if error > practical_limit:
        error_warning = (
            f"Best topology-safe cubic has P95 {error * _document_scale(image):.2f}px; "
            "maximum mode kept editable curved handles instead of a polygon fallback."
        )
        warning = f"{warning} {error_warning}" if warning else error_warning
    if handle_factor < 0.999:
        handle_warning = f"Cubic handles were shortened to {handle_factor:.0%} to preserve path topology."
        warning = f"{warning} {handle_warning}" if warning else handle_warning
    return PathCandidate(
        operation=operation,
        sampled_preview=sampled,
        points=fitted,
        reference_preview=contour_points,
        warning=warning,
        tolerance_scale=fuzz_tolerance_scale,
    )


def _normalise_vector_alpha(alpha: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    values = np.asarray(alpha)
    if values.ndim != 2:
        raise VectorizationError("Expected a single-channel alpha matte")
    if values.shape != shape:
        raise VectorizationError(
            f"Alpha shape {values.shape[1]}x{values.shape[0]} does not match mask {shape[1]}x{shape[0]}"
        )
    values = values.astype(np.float32, copy=False)
    if not np.all(np.isfinite(values)):
        raise VectorizationError("Alpha matte contains NaN or infinite values")
    maximum = float(np.max(values)) if values.size else 0.0
    if maximum > 1.0 + 1e-6:
        if maximum <= 65535.0 + 1e-6:
            divisor = 255.0 if maximum <= 255.0 + 1e-6 else 65535.0
            values = values / np.float32(divisor)
        else:
            raise VectorizationError("Alpha matte values must be in [0,1], [0,255], or [0,65535]")
    return np.ascontiguousarray(np.clip(values, 0.0, 1.0), dtype=np.float32)


def _split_oversized_add_contour(
    contour: np.ndarray,
    shape: tuple[int, int],
    target_reference_points: int = 8500,
) -> list[np.ndarray]:
    """Tile a complex add silhouette into overlapping Photoshop-safe pieces.

    Subtract/hole contours remain global.  A 2x temporary raster retains
    quarter-pixel clipping coordinates, while overlapping add strips form the
    same union without requiring any subpath to exceed Photoshop 23's limit.
    """
    points = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    if len(points) <= target_reference_points:
        return [contour]
    minimum = np.min(points, axis=0)
    maximum = np.max(points, axis=0)
    span = max(1.0, float(maximum[0] - minimum[0]))
    strip_count = max(2, int(np.ceil(len(points) / target_reference_points)))
    supersample = 2.0
    overlap = 2.0
    pieces: list[np.ndarray] = []
    top = max(0.0, float(np.floor(minimum[1] - 1.0)))
    bottom = min(float(shape[0]), float(np.ceil(maximum[1] + 1.0)))
    for strip_index in range(strip_count):
        nominal_left = float(minimum[0] + span * strip_index / strip_count)
        nominal_right = float(minimum[0] + span * (strip_index + 1) / strip_count)
        left = max(0.0, np.floor(nominal_left - (overlap if strip_index else 1.0)))
        right = min(float(shape[1]), np.ceil(nominal_right + (overlap if strip_index + 1 < strip_count else 1.0)))
        raster_width = max(2, int(round((right - left) * supersample)))
        raster_height = max(2, int(round((bottom - top) * supersample)))
        local = np.zeros((raster_height, raster_width), dtype=np.uint8)
        transformed = (points - np.asarray([left, top])) * supersample
        cv2.fillPoly(local, [np.rint(transformed).astype(np.int32)], 255)
        local_contours, _ = cv2.findContours(local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for local_contour in local_contours:
            if abs(cv2.contourArea(local_contour)) < 4.0:
                continue
            converted = local_contour.reshape(-1, 2).astype(np.float64) / supersample
            converted += np.asarray([left, top], dtype=np.float64)
            pieces.append(converted.reshape(-1, 1, 2))
    return pieces or [contour]


def _contour_hierarchy_signature(hierarchy: np.ndarray) -> dict[str, int]:
    """Return component/hole counts represented by a contour hierarchy."""
    links = np.asarray(hierarchy, dtype=np.int32)
    if links.ndim == 3:
        links = links[0]
    components = 0
    holes = 0
    for index in range(len(links)):
        depth = hierarchy_depth(index, links)
        if depth % 2:
            holes += 1
        else:
            components += 1
    return {"components": components, "holes": holes, "euler": components - holes}


def _refine_binary_contours_to_alpha(
    contours: list[np.ndarray] | tuple[np.ndarray, ...],
    alpha: np.ndarray,
    level: float = 0.5,
) -> list[np.ndarray]:
    """Move binary-topology contour samples onto a soft-alpha isocurve.

    Marching squares is geometrically precise but an ambiguous saddle can
    connect a one-pixel hole differently from Photoshop's binary/even-odd
    topology. In that rare case OpenCV supplies the authoritative hierarchy;
    this routine recovers sub-pixel geometry by searching for the nearest
    alpha crossing along the local image gradient.
    """
    field = np.asarray(alpha, dtype=np.float32)
    gradient_x = cv2.Scharr(field, cv2.CV_32F, 1, 0)
    gradient_y = cv2.Scharr(field, cv2.CV_32F, 0, 1)
    offsets = np.linspace(-2.0, 2.0, 17, dtype=np.float32)
    refined_contours: list[np.ndarray] = []
    for contour in contours:
        # Binary contours of one-pixel-wide features retrace themselves.
        # Remove the zero-area spur before snapping: no simple Bezier path can
        # represent it, and a retoucher would not draw it.
        contour = remove_contour_spurs(contour)
        points = np.asarray(contour, dtype=np.float32).reshape(-1, 2)
        if len(points) < 3:
            refined_contours.append(points.astype(np.float64).reshape(-1, 1, 2))
            continue
        map_x = points[:, 0].reshape(-1, 1)
        map_y = points[:, 1].reshape(-1, 1)
        gx = cv2.remap(gradient_x, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]
        gy = cv2.remap(gradient_y, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]
        magnitude = np.hypot(gx, gy)
        normals = np.zeros_like(points)
        stable = magnitude > 1e-5
        normals[stable, 0] = gx[stable] / magnitude[stable]
        normals[stable, 1] = gy[stable] / magnitude[stable]

        sample_x = points[:, 0, None] + normals[:, 0, None] * offsets[None, :]
        sample_y = points[:, 1, None] + normals[:, 1, None] * offsets[None, :]
        values = cv2.remap(
            field,
            sample_x.astype(np.float32),
            sample_y.astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        delta = values - np.float32(level)
        crossings = delta[:, :-1] * delta[:, 1:] <= 0.0
        refined = points.copy()
        for index in np.flatnonzero(stable):
            choices = np.flatnonzero(crossings[index])
            if choices.size == 0:
                continue
            interval = int(min(choices, key=lambda item: abs(float(offsets[item] + offsets[item + 1]))))
            first_value = float(values[index, interval])
            second_value = float(values[index, interval + 1])
            denominator = second_value - first_value
            fraction = 0.5 if abs(denominator) <= 1e-7 else (level - first_value) / denominator
            distance = float(offsets[interval] + np.clip(fraction, 0.0, 1.0) * (offsets[interval + 1] - offsets[interval]))
            refined[index] += normals[index] * distance
        refined[:, 0] = np.clip(refined[:, 0], 0.0, field.shape[1] - 1.0)
        refined[:, 1] = np.clip(refined[:, 1], 0.0, field.shape[0] - 1.0)
        # Independent per-sample normal snapping can fold neighbouring samples
        # across each other on one-pixel-scale features and produce a contour
        # no simplification epsilon can make simple again. The binary contour
        # is the topology authority here; keep its integer geometry for the
        # affected loop instead of failing the whole document.
        if has_self_intersection([tuple(map(float, point)) for point in refined]):
            refined = points.copy()
        refined_contours.append(refined.astype(np.float64).reshape(-1, 1, 2))
    return refined_contours


def vectorize_mask(
    mask: np.ndarray,
    image: ImagePayload,
    options: VectorizeRequest,
    source_hash: str,
    source_image: np.ndarray | None = None,
    model_name: str = "opencv-grabcut-fallback",
    segmentation_confidence: float | None = None,
    alpha: np.ndarray | None = None,
) -> dict:
    if mask.ndim != 2:
        raise VectorizationError("Expected a single-channel segmentation mask")
    document_scale = _document_scale(image)
    if _is_jp_client_exact(options) and document_scale > 1.15:
        raise VectorizationError(
            "JP Client Exact requires native-resolution or tiled alpha analysis; "
            f"the current raster is downsampled {document_scale:.2f}x"
        )
    using_soft_alpha = alpha is not None
    if using_soft_alpha:
        contour_field: np.ndarray = _normalise_vector_alpha(alpha, mask.shape)
        if options.offset_px:
            # A signed-distance alpha offset is outside the clipping-path
            # contract.  Preserve sub-pixel alpha for zero offset; explicitly
            # quantise only when the user requests a geometric expansion.
            shifted_binary = offset_mask(
                np.where(contour_field >= 0.5, 255, 0).astype(np.uint8),
                options.offset_px / document_scale,
            )
            contour_field = shifted_binary.astype(np.float32) / np.float32(255.0)
        shifted = np.where(contour_field >= 0.5, 255, 0).astype(np.uint8)
    else:
        refined = refine_mask_to_image_edges(mask, source_image, options.accuracy)
        shifted = offset_mask(refined, options.offset_px / document_scale)
        contour_field = shifted
    quality_reference = shifted
    if not options.keep_holes:
        # When holes are intentionally omitted, compare against the filled
        # exterior silhouette. Otherwise internal mask holes dominate P95 and
        # falsely report a large boundary error for a correct clipping path.
        external_contours, _ = cv2.findContours(shifted, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        quality_reference = np.zeros_like(shifted)
        if external_contours:
            cv2.fillPoly(quality_reference, external_contours, 255)
    contours, hierarchy = find_hierarchical_contours(
        contour_field,
        level=0.5,
        subpixel=using_soft_alpha,
    )
    contour_source = "soft-alpha-0.5" if using_soft_alpha else "binary-mask"
    if using_soft_alpha and _is_jp_client_exact(options):
        reference_topology = _topology_signature(shifted)
        contour_topology = _contour_hierarchy_signature(hierarchy)
        topology_delta = (
            abs(contour_topology["components"] - reference_topology["components"])
            + abs(contour_topology["holes"] - reference_topology["holes"])
        )
        # A one/two-loop saddle ambiguity can be repaired safely. A large
        # discrepancy usually means a furry self-overlapping compound path;
        # replacing it wholesale with pixel contours preserves loop counts at
        # the cost of visibly destroying the silhouette.
        if 0 < topology_delta <= 2:
            binary_contours, binary_hierarchy = cv2.findContours(
                shifted,
                cv2.RETR_TREE,
                cv2.CHAIN_APPROX_NONE,
            )
            if binary_hierarchy is not None:
                contours = _refine_binary_contours_to_alpha(binary_contours, contour_field)
                hierarchy = binary_hierarchy[0]
                contour_source = "soft-alpha-0.5-binary-topology"
    if not contours:
        raise VectorizationError("No foreground contour was found")

    candidates: list[PathCandidate] = []
    minimum_component_area = options.min_component_area
    if _is_jp_client_exact(options) and options.min_component_area <= 48:
        # The supplied production paths contain hundreds of valid loops below
        # 48 px² (tea fragments), so within that documented band this profile
        # keeps one-pixel-scale components. AI masks produce same-sized noise
        # specks; a caller passing an area ABOVE the band explicitly opts out
        # of micro preservation (run_user_image does for SAM masks).
        minimum_component_area = min(minimum_component_area, 1)
    minimum_area_preview = minimum_component_area / max(document_scale ** 2, 1e-6)

    # A contour this small is a 1-2 px sliver (spider-thread fragment, alpha
    # speckle). If it cannot be represented it is dropped, never fatal — a
    # retoucher would not draw it. Larger contours that fail are real errors.
    droppable_failure_area = max(64.0, 0.0004 * float(mask.shape[0] * mask.shape[1]))
    dropped_slivers = 0

    def _build_candidates(idealize_fuzz: bool) -> list[PathCandidate]:
        nonlocal dropped_slivers
        built: list[PathCandidate] = []
        for index, contour in enumerate(contours):
            area = abs(cv2.contourArea(np.asarray(contour, dtype=np.float32)))
            if area < minimum_area_preview:
                continue
            depth = hierarchy_depth(index, hierarchy)
            operation = "add" if depth % 2 == 0 else "subtract"
            if operation == "subtract" and not options.keep_holes:
                continue
            # Keep each semantic contour intact.  Photoshop 2022's per-subpath
            # point ceiling is handled by adaptive refitting below; splitting an
            # add silhouette into raster strips can change compound topology.
            try:
                built.append(
                    _fit_human_style_path(
                        contour, operation, mask.shape, options, image,
                        idealize_fuzz=idealize_fuzz,
                    )
                )
            except VectorizationError:
                bbox = cv2.boundingRect(np.asarray(contour, dtype=np.float32).reshape(-1, 1, 2))
                extent = float(max(bbox[2], bbox[3]))
                if area <= droppable_failure_area and extent <= 8.0 / max(document_scale, 1e-6):
                    dropped_slivers += 1
                    continue
                raise
        return built

    candidates = _build_candidates(idealize_fuzz=True)
    if not any(candidate.operation == "add" for candidate in candidates):
        raise VectorizationError("All foreground components were filtered out")

    candidates, compound_handle_factor = _repair_compound_topology(candidates, mask.shape)
    if _is_jp_client_exact(options):
        # Idealizing each contour independently can seal or split a hair-thin
        # gap BETWEEN contours (fur locks, chain slivers) that the per-contour
        # self-intersection guard cannot see. Retry once with raw contours,
        # but only KEEP the retry when it actually restores the topology —
        # when the mismatch is inherent to smooth cubics on one-pixel features
        # the sparser idealized fit stays (small deltas become review items in
        # the final gate below).
        def _signatures_consistent(items: list[PathCandidate]) -> bool:
            return _topology_signature(_rasterize(items, mask.shape)) == _topology_signature(
                _rasterize_references(items, mask.shape)
            )

        if not _signatures_consistent(candidates):
            retried = _build_candidates(idealize_fuzz=False)
            if any(candidate.operation == "add" for candidate in retried):
                retried, retried_factor = _repair_compound_topology(retried, mask.shape)
                if _signatures_consistent(retried):
                    candidates, compound_handle_factor = retried, retried_factor
    exact_local_p95 = float("inf")
    exact_local_hausdorff = float("inf")
    exact_review_warnings: list[str] = []
    if using_soft_alpha and _is_jp_client_exact(options):
        *_, segment_p95_limit, segment_hausdorff_limit = _jp_accuracy_limits(image)
        # A candidate that could not satisfy the exact gates was deliberately
        # delivered as the least-wrong topology-safe curve (see the fallback
        # selection above). Within the retoucher review band it is flagged for
        # inspection instead of failing the whole document; only errors a
        # reviewer could not reasonably absorb still abort.
        review_band_limit = 3.0 / document_scale
        local_metrics: list[tuple[float, float]] = []
        review_subpaths = 0
        for candidate in candidates:
            if candidate.reference_preview is None:
                continue
            candidate.sampled_preview = _adaptive_path_samples(candidate.points)
            segment_p95, segment_hausdorff = _segment_correspondence_metrics(
                candidate.points,
                candidate.reference_preview,
            )
            if not (np.isfinite(segment_p95) and np.isfinite(segment_hausdorff)):
                # A degenerate micro loop (convex-envelope rescue, retraced
                # fragment) has no ordered anchor mapping to measure against.
                # It cannot be verified, so it is flagged for review — failing
                # the whole document over an unmeasurable 3-anchor fragment
                # would discard thousands of verified anchors.
                review_subpaths += 1
                continue
            local_metrics.append((segment_p95, segment_hausdorff))
            if (
                segment_p95 > segment_p95_limit * candidate.tolerance_scale
                or segment_hausdorff > segment_hausdorff_limit * candidate.tolerance_scale
            ):
                if segment_hausdorff > min(
                    review_band_limit * max(1.0, candidate.tolerance_scale / 2.0),
                    8.0 / document_scale,
                ):
                    raise VectorizationError(
                        "JP Client Exact rejected a cubic outside its ordered-arc "
                        f"QA envelope (P95 {segment_p95 * document_scale:.3f}px, "
                        f"maximum {segment_hausdorff * document_scale:.3f}px)"
                    )
                review_subpaths += 1
        if review_subpaths:
            exact_review_warnings.append(
                f"{review_subpaths} subpath(s) exceed the exact ordered-arc gate "
                f"(limit {segment_p95_limit * document_scale:.2f}px) but stay inside "
                f"the {review_band_limit * document_scale:.1f}px review band; "
                "inspect the marked areas."
            )
        if local_metrics:
            exact_local_p95 = max(metric[0] for metric in local_metrics) * document_scale
            exact_local_hausdorff = max(metric[1] for metric in local_metrics) * document_scale
    reconstructed = _rasterize(candidates, mask.shape)
    raster_p95_preview = _boundary_p95(quality_reference, reconstructed)
    continuous_p95_preview, boundary_p99_preview, hausdorff_preview = _continuous_boundary_metrics(candidates)
    boundary_p95_preview = continuous_p95_preview if using_soft_alpha else raster_p95_preview
    boundary_p95_document = boundary_p95_preview * document_scale
    boundary_p99_document = boundary_p99_preview * document_scale
    hausdorff_document = hausdorff_preview * document_scale
    topology_reference = _rasterize_references(candidates, mask.shape)
    reference_topology = _topology_signature(topology_reference)
    reconstructed_topology = _topology_signature(reconstructed)
    topology_match = reference_topology == reconstructed_topology
    anchor_count = sum(len(candidate.points) for candidate in candidates)
    weak_boxes = low_confidence_boundary_boxes(quality_reference, source_image)
    warnings: list[str] = []
    warnings.extend(candidate.warning for candidate in candidates if candidate.warning)
    warnings.extend(exact_review_warnings)
    if dropped_slivers:
        warnings.append(
            f"Dropped {dropped_slivers} sub-pixel sliver contour(s) (spider-thread/speckle) "
            "that could not form an editable path."
        )
    if compound_handle_factor < 0.999:
        warnings.append(
            f"Selected compound-detail handles were shortened to {compound_handle_factor:.0%} "
            "to preserve component/hole topology while protecting the main silhouette."
        )
    exact_geometry_required = using_soft_alpha and _is_jp_client_exact(options)
    if exact_geometry_required:
        target_document, p99_target, hausdorff_target = (0.30, 0.45, 0.60)
    else:
        target_document = _target_boundary_error_document(options)
        p99_target = max(target_document * 1.6, 0.55)
        hausdorff_target = max(target_document * 3.0, 0.75)
    geometry_within_limits = (
        boundary_p95_document <= target_document
        and boundary_p99_document <= p99_target
        and hausdorff_document <= hausdorff_target
        and topology_match
    )
    # Bounded misses stay reviewable: a retoucher inspects flagged spans of an
    # otherwise correct document instead of receiving no path at all. Grossly
    # broken topology or misses beyond the review band remain hard failures;
    # a one-or-two component/hole delta on hair-thin features (fur locks,
    # one-pixel leaf stems that no smooth cubic can honestly reproduce) is a
    # review item like the ordered-arc misses above.
    exact_review_band_document = 3.0
    topology_delta = abs(
        reference_topology["components"] - reconstructed_topology["components"]
    ) + abs(reference_topology["holes"] - reconstructed_topology["holes"])
    # Complexity-relative ceiling: on a fur/fragment-heavy reference (knit
    # hat: 2 components + 51 micro background pockets between fur wisps) a
    # handful of sealed pockets is a review item, while on a simple product
    # the same absolute delta means the silhouette itself broke.
    reference_feature_count = (
        reference_topology["components"] + reference_topology["holes"]
    )
    topology_delta_ceiling = max(2, int(np.ceil(0.15 * reference_feature_count)))
    if exact_geometry_required and not geometry_within_limits:
        # The whole-document Hausdorff fires on spikes the fit *deliberately*
        # skipped (fuzz tails the hand samples skip by up to 190px), so it is
        # reported but does not decide absorbability. The ordered-arc maximum
        # is the true drawn-it-wrong detector: every cubic was compared with
        # the exact source arc it represents.
        review_absorbable = (
            (topology_match or topology_delta <= topology_delta_ceiling)
            and boundary_p95_document <= exact_review_band_document
            and exact_local_hausdorff <= 8.0
        )
        if not review_absorbable:
            per_candidate_metrics = [
                _continuous_pair_metrics(candidate.reference_preview, candidate.sampled_preview)
                for candidate in candidates
                if candidate.reference_preview is not None
            ]
            worst_index = max(
                range(len(per_candidate_metrics)),
                key=lambda index: per_candidate_metrics[index][2],
                default=-1,
            )
            worst_detail = (
                "none"
                if worst_index < 0
                else (
                    f"{worst_index}:P95={per_candidate_metrics[worst_index][0] * document_scale:.3f},"
                    f"P99={per_candidate_metrics[worst_index][1] * document_scale:.3f},"
                    f"H={per_candidate_metrics[worst_index][2] * document_scale:.3f}"
                )
            )
            raise VectorizationError(
                "JP Client Exact rejected the final path: "
                f"P95 {boundary_p95_document:.3f}/{target_document:.3f}px, "
                f"P99 {boundary_p99_document:.3f}/{p99_target:.3f}px, "
                f"Hausdorff {hausdorff_document:.3f}/{hausdorff_target:.3f}px, "
                f"topologyMatch={topology_match} (reference {reference_topology}, "
                f"path {reconstructed_topology}), compoundHandleFactor={compound_handle_factor:.3f}, "
                f"worstSubpath={worst_detail}, anchors={[len(candidate.points) for candidate in candidates]}, "
                f"orderedArc=P95={exact_local_p95:.3f},H={exact_local_hausdorff:.3f}"
            )
    if boundary_p95_document > target_document:
        warnings.append(
            f"Boundary P95 is {boundary_p95_document:.2f}px; target is {target_document:.2f}px. Review marked areas."
        )
    if boundary_p99_document > p99_target:
        warnings.append(
            f"Boundary P99 is {boundary_p99_document:.2f}px; target is {p99_target:.2f}px."
        )
    if hausdorff_document > hausdorff_target:
        warnings.append(
            f"Boundary Hausdorff is {hausdorff_document:.2f}px; target is {hausdorff_target:.2f}px."
        )
    if not topology_match:
        warnings.append(
            "Path topology differs from the alpha/mask (component or hole count changed); result requires review."
        )
    if anchor_count > 400 and not _is_jp_client_exact(options):
        warnings.append("High anchor count; review with Photoshop's Direct Selection tool.")
    if _is_jp_client_exact(options) and not using_soft_alpha:
        warnings.append(
            "JP Client Exact requires a soft alpha matte for sub-pixel geometry; "
            "this binary-mask result requires review."
        )
    if model_name.startswith("opencv"):
        warnings.append("OpenCV fallback is active. Configure SAM 2.1 before production-quality path work.")
    if segmentation_confidence is not None and segmentation_confidence < 0.88:
        warnings.append(f"Segmentation confidence is only {segmentation_confidence:.2f}; add foreground/background prompts.")
    if options.accuracy == "maximum" and document_scale > 1.15:
        warnings.append(
            f"Maximum analysis was downsampled {document_scale:.2f}×; sub-pixel original-detail cannot be guaranteed."
        )

    editable_anchor_budget = max(120, len(candidates) * 24)
    anchor_penalty = (
        0.0
        if _is_jp_client_exact(options)
        else max(0, anchor_count - editable_anchor_budget) * 0.006
    )
    geometry_score = max(
        0.0,
        min(
            100.0,
            100.0
            - boundary_p95_document * 8.0
            - boundary_p99_document * 5.0
            - min(hausdorff_document, 8.0) * 2.0
            - anchor_penalty
            - (24.0 if not topology_match else 0.0),
        ),
    )
    if model_name.startswith("opencv"):
        quality = min(79.0, geometry_score)
    elif segmentation_confidence is not None:
        quality = min(geometry_score, 72.0 + 28.0 * segmentation_confidence)
    else:
        quality = min(90.0, geometry_score)

    paths: list[dict] = []
    for index, candidate in enumerate(candidates):
        paths.append({
            "name": "AUTO_MAIN" if index == 0 else f"AUTO_DETAIL_{index}",
            "closed": True,
            "operation": candidate.operation,
            "points": _to_document_points(candidate.points, image),
        })
    return {
        "width": image.original_width,
        "height": image.original_height,
        "paths": paths,
        "quality": {
            "qualityScore": round(quality, 2),
            "boundaryErrorP95": round(boundary_p95_document, 3),
            "boundaryErrorP99": round(boundary_p99_document, 3),
            "boundaryHausdorff": round(hausdorff_document, 3),
            "topologyMatch": topology_match,
            "referenceTopology": reference_topology,
            "pathTopology": reconstructed_topology,
            "anchorCount": anchor_count,
            "meetsExactGeometry": bool(exact_geometry_required and geometry_within_limits),
            "requiresReview": bool(
                not geometry_within_limits
                or (_is_jp_client_exact(options) and not using_soft_alpha)
                or model_name.startswith("opencv")
                or (segmentation_confidence is not None and segmentation_confidence < 0.88)
                or bool(weak_boxes)
            ),
            "orderedArcErrorP95": (
                round(exact_local_p95, 3) if np.isfinite(exact_local_p95) else None
            ),
            "orderedArcHausdorff": (
                round(exact_local_hausdorff, 3) if np.isfinite(exact_local_hausdorff) else None
            ),
            "lowConfidenceRegions": [_box_to_document(box, image) for box in weak_boxes],
            "warnings": warnings,
        },
        "metadata": {
            "model": model_name,
            "offsetPx": options.offset_px,
            "sourceHash": source_hash,
            "accuracy": options.accuracy,
            "pathProfile": options.path_profile,
            "analysisScale": round(document_scale, 4),
            "segmentationConfidence": segmentation_confidence,
            "contourSource": contour_source,
            "qualityMetricVersion": "continuous-arc-weighted-v2",
        },
    }
