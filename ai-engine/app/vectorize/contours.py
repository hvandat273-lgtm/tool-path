from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import cv2
import numpy as np


_POINT_EPSILON = 1e-9


def _as_points(contour: np.ndarray) -> np.ndarray:
    """Return either an OpenCV ``Nx1x2`` contour or an ``Nx2`` path as points."""
    points = np.asarray(contour, dtype=np.float64)
    if points.ndim == 3 and points.shape[1:] == (1, 2):
        points = points[:, 0, :]
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("A contour must have shape Nx2 or Nx1x2")
    return points


def contour_signed_area(contour: np.ndarray) -> float:
    """
    Signed area in image coordinates.

    Image Y grows downwards, therefore a visually clockwise contour has a
    positive value. An explicitly repeated closing point is supported.
    """
    points = _as_points(contour)
    if len(points) < 3:
        return 0.0
    return 0.5 * float(
        np.sum(points[:, 0] * np.roll(points[:, 1], -1) - np.roll(points[:, 0], -1) * points[:, 1])
    )


def is_closed_contour(contour: np.ndarray, tolerance: float = 1e-7) -> bool:
    """Return whether a contour carries an explicit closing point."""
    points = _as_points(contour)
    return len(points) >= 4 and float(np.linalg.norm(points[0] - points[-1])) <= tolerance


def _close_points(points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points.astype(np.float64)
    if float(np.linalg.norm(points[0] - points[-1])) <= _POINT_EPSILON:
        closed = points.copy()
        closed[-1] = closed[0]
        return closed
    return np.vstack((points, points[0]))


def _strictly_contains_points(
    inner_points: np.ndarray,
    outer_min: np.ndarray,
    outer_max: np.ndarray,
    inner_min: np.ndarray,
    inner_max: np.ndarray,
    outer_polygon: np.ndarray,
    tolerance: float,
) -> bool:
    if np.any(inner_min <= outer_min + tolerance) or np.any(inner_max >= outer_max - tolerance):
        return False
    sample_count = min(11, len(inner_points))
    sample_indices = np.linspace(0, len(inner_points) - 1, sample_count, dtype=np.intp)
    distances = [
        cv2.pointPolygonTest(
            outer_polygon,
            (float(inner_points[index, 0]), float(inner_points[index, 1])),
            True,
        )
        for index in sample_indices
    ]
    return bool(distances) and min(distances) > tolerance


def contour_contains(outer: np.ndarray, inner: np.ndarray, tolerance: float = 1e-7) -> bool:
    """
    Test strict contour containment without relying on a possibly exterior
    polygon centroid.

    A valid child contour is wholly inside its parent, so testing several child
    boundary samples is both cheaper and safer for strongly concave shapes.
    Touching contours are deliberately not treated as parent/child topology.
    """
    outer_points = _as_points(outer)
    inner_points = _as_points(inner)
    if len(outer_points) < 3 or len(inner_points) < 3:
        return False

    outer_open = outer_points[:-1] if is_closed_contour(outer_points) else outer_points
    inner_open = inner_points[:-1] if is_closed_contour(inner_points) else inner_points
    outer_min = np.min(outer_open, axis=0)
    outer_max = np.max(outer_open, axis=0)
    inner_min = np.min(inner_open, axis=0)
    inner_max = np.max(inner_open, axis=0)
    polygon = outer_open.astype(np.float32).reshape(-1, 1, 2)
    # One strictly interior boundary sample establishes containment for
    # non-intersecting marching-squares loops. Requiring all samples also
    # rejects an overlapping (rather than nested) contour.
    return _strictly_contains_points(
        inner_open,
        outer_min,
        outer_max,
        inner_min,
        inner_max,
        polygon,
        tolerance,
    )


def build_contour_hierarchy(contours: Sequence[np.ndarray]) -> np.ndarray:
    """
    Build OpenCV-compatible ``[next, previous, first_child, parent]`` links.

    Each loop is assigned to the smallest-area loop that strictly contains it,
    which supports arbitrary add/subtract/add nesting.
    """
    count = len(contours)
    hierarchy = np.full((count, 4), -1, dtype=np.int32)
    if count == 0:
        return hierarchy

    points = [_as_points(contour) for contour in contours]
    open_points = [item[:-1] if is_closed_contour(item) else item for item in points]
    areas = np.asarray([abs(contour_signed_area(item)) for item in open_points], dtype=np.float64)
    minimums = [np.min(item, axis=0) for item in open_points]
    maximums = [np.max(item, axis=0) for item in open_points]
    polygons = [item.astype(np.float32).reshape(-1, 1, 2) for item in open_points]
    parents = np.full(count, -1, dtype=np.int32)
    for child in range(count):
        enclosing = [
            candidate
            for candidate in range(count)
            if candidate != child
            and areas[candidate] > areas[child] + _POINT_EPSILON
            and _strictly_contains_points(
                open_points[child],
                minimums[candidate],
                maximums[candidate],
                minimums[child],
                maximums[child],
                polygons[candidate],
                _POINT_EPSILON,
            )
        ]
        if enclosing:
            parents[child] = min(enclosing, key=lambda candidate: areas[candidate])
        hierarchy[child, 3] = parents[child]

    siblings: dict[int, list[int]] = defaultdict(list)
    for index, parent in enumerate(parents):
        siblings[int(parent)].append(index)
    for parent, children in siblings.items():
        for position, index in enumerate(children):
            if position > 0:
                hierarchy[index, 1] = children[position - 1]
            if position + 1 < len(children):
                hierarchy[index, 0] = children[position + 1]
        if parent >= 0 and children:
            hierarchy[parent, 2] = children[0]
    return hierarchy


def hierarchy_depth(index: int, hierarchy: np.ndarray) -> int:
    depth = 0
    parent = int(hierarchy[index][3])
    visited = {index}
    while parent >= 0:
        if parent in visited:
            raise ValueError("Contour hierarchy contains a parent cycle")
        visited.add(parent)
        depth += 1
        parent = int(hierarchy[parent][3])
    return depth


def orient_contours_by_hierarchy(
    contours: Sequence[np.ndarray],
    hierarchy: np.ndarray,
) -> list[np.ndarray]:
    """
    Orient even-depth/add loops clockwise and odd-depth/subtract loops
    counter-clockwise in screen coordinates.
    """
    oriented: list[np.ndarray] = []
    for index, contour in enumerate(contours):
        original = np.asarray(contour)
        points = _as_points(original)
        explicitly_closed = is_closed_contour(points)
        open_points = points[:-1] if explicitly_closed else points
        desired_positive = hierarchy_depth(index, hierarchy) % 2 == 0
        if (contour_signed_area(open_points) > 0) != desired_positive:
            open_points = open_points[::-1].copy()
        result = _close_points(open_points) if explicitly_closed else open_points
        if original.ndim == 3:
            result = result.reshape(-1, 1, 2)
        oriented.append(result.astype(np.float64, copy=False))
    return oriented


def _normalize_alpha(alpha: np.ndarray) -> np.ndarray:
    values = np.asarray(alpha)
    if values.ndim != 2:
        raise ValueError("Expected a single-channel alpha matte")
    values = values.astype(np.float64, copy=False)
    if not np.all(np.isfinite(values)):
        raise ValueError("Alpha matte contains NaN or infinite values")
    if values.size == 0:
        return values
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    if minimum < 0.0:
        raise ValueError("Alpha values must not be negative")
    if maximum > 1.0 + 1e-7:
        if maximum <= 255.0 + 1e-7:
            values = values / 255.0
        else:
            raise ValueError("Alpha values must be in [0, 1] or [0, 255]")
    return np.clip(values, 0.0, 1.0)


def _interpolate_edge(
    first: tuple[float, float],
    second: tuple[float, float],
    first_value: float,
    second_value: float,
    level: float,
) -> tuple[float, float]:
    delta = second_value - first_value
    if abs(delta) <= 1e-15:
        fraction = 0.5
    else:
        fraction = float(np.clip((level - first_value) / delta, 0.0, 1.0))
    return (
        first[0] + (second[0] - first[0]) * fraction,
        first[1] + (second[1] - first[1]) * fraction,
    )


def _marching_segments(alpha: np.ndarray, level: float) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Generate unoriented marching-squares segments on a zero-padded matte."""
    padded = np.pad(alpha, 1, mode="constant", constant_values=0.0)
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    simple_cases: dict[int, tuple[tuple[int, int], ...]] = {
        1: ((3, 0),),
        2: ((0, 1),),
        3: ((3, 1),),
        4: ((1, 2),),
        6: ((0, 2),),
        7: ((3, 2),),
        8: ((2, 3),),
        9: ((0, 2),),
        11: ((1, 2),),
        12: ((3, 1),),
        13: ((0, 1),),
        14: ((3, 0),),
    }

    # Classify all cells in NumPy, then enter Python only for cells crossed by
    # the isocontour. On a 4K product image this changes the expensive portion
    # from O(image area) Python iterations to approximately O(boundary length).
    cases = (
        (padded[:-1, :-1] >= level).astype(np.uint8)
        | ((padded[:-1, 1:] >= level).astype(np.uint8) << 1)
        | ((padded[1:, 1:] >= level).astype(np.uint8) << 2)
        | ((padded[1:, :-1] >= level).astype(np.uint8) << 3)
    )
    boundary_rows, boundary_columns = np.nonzero((cases != 0) & (cases != 15))

    for row_value, column_value in zip(boundary_rows, boundary_columns, strict=True):
        row = int(row_value)
        column = int(column_value)
        top_left = float(padded[row, column])
        top_right = float(padded[row, column + 1])
        bottom_right = float(padded[row + 1, column + 1])
        bottom_left = float(padded[row + 1, column])
        case = int(cases[row, column])

        # Edges are top, right, bottom, left. Coordinates are shifted by
        # -0.5 so integer image coordinates denote pixel boundaries rather
        # than pixel centres.
        edge_points = {
            0: _interpolate_edge(
                (column - 0.5, row - 0.5),
                (column + 0.5, row - 0.5),
                top_left,
                top_right,
                level,
            ),
            1: _interpolate_edge(
                (column + 0.5, row - 0.5),
                (column + 0.5, row + 0.5),
                top_right,
                bottom_right,
                level,
            ),
            2: _interpolate_edge(
                (column + 0.5, row + 0.5),
                (column - 0.5, row + 0.5),
                bottom_right,
                bottom_left,
                level,
            ),
            3: _interpolate_edge(
                (column - 0.5, row + 0.5),
                (column - 0.5, row - 0.5),
                bottom_left,
                top_left,
                level,
            ),
        }
        if case in (5, 10):
            # Resolve the saddle consistently. Equality joins diagonal
            # foreground samples (8-connectivity), preserving one-pixel
            # spokes instead of fragmenting them into isolated diamonds.
            center_is_foreground = (top_left + top_right + bottom_right + bottom_left) * 0.25 >= level
            if case == 5:
                pairs = ((0, 1), (2, 3)) if center_is_foreground else ((3, 0), (1, 2))
            else:
                pairs = ((3, 0), (1, 2)) if center_is_foreground else ((0, 1), (2, 3))
        else:
            pairs = simple_cases[case]
        for first_edge, second_edge in pairs:
            first = edge_points[first_edge]
            second = edge_points[second_edge]
            if np.linalg.norm(np.subtract(first, second)) > _POINT_EPSILON:
                segments.append((first, second))
    return segments


def _point_key(point: tuple[float, float]) -> tuple[int, int]:
    # Adjacent cells calculate a shared intersection from the same two alpha
    # samples. Quantization absorbs only floating-point roundoff.
    return round(point[0] / _POINT_EPSILON), round(point[1] / _POINT_EPSILON)


def _stitch_closed_loops(
    segments: Sequence[tuple[tuple[float, float], tuple[float, float]]],
) -> list[np.ndarray]:
    incidence: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, (first, second) in enumerate(segments):
        incidence[_point_key(first)].append(index)
        incidence[_point_key(second)].append(index)

    unused = set(range(len(segments)))
    loops: list[np.ndarray] = []
    while unused:
        segment_index = min(unused)
        unused.remove(segment_index)
        first, second = segments[segment_index]
        points = [first, second]
        start_key = _point_key(first)
        current_key = _point_key(second)
        previous_direction = np.subtract(second, first)

        while current_key != start_key:
            choices = [candidate for candidate in incidence[current_key] if candidate in unused]
            if not choices:
                # Zero padding should make every foreground boundary closed.
                # Ignore a malformed open chain rather than exporting a path
                # that Photoshop would incorrectly close with a straight line.
                points = []
                break

            def continuation_score(candidate: int) -> float:
                candidate_first, candidate_second = segments[candidate]
                if _point_key(candidate_first) == current_key:
                    direction = np.subtract(candidate_second, candidate_first)
                else:
                    direction = np.subtract(candidate_first, candidate_second)
                denominator = np.linalg.norm(previous_direction) * np.linalg.norm(direction)
                return float(np.dot(previous_direction, direction) / denominator) if denominator > 1e-15 else -1.0

            next_index = max(choices, key=lambda candidate: (continuation_score(candidate), -candidate))
            unused.remove(next_index)
            candidate_first, candidate_second = segments[next_index]
            next_point = candidate_second if _point_key(candidate_first) == current_key else candidate_first
            previous_direction = np.subtract(next_point, points[-1])
            points.append(next_point)
            current_key = _point_key(next_point)

            if len(points) > len(segments) + 1:
                points = []
                break

        if len(points) >= 4:
            path = np.asarray(points, dtype=np.float64)
            path[-1] = path[0]
            unique = np.unique(np.round(path[:-1], decimals=10), axis=0)
            if len(unique) >= 3 and abs(contour_signed_area(path)) > _POINT_EPSILON:
                loops.append(path)
    return loops


def find_subpixel_hierarchical_contours(
    alpha: np.ndarray,
    level: float = 0.5,
) -> tuple[list[np.ndarray], np.ndarray]:
    """
    Extract closed, sub-pixel contours from a float alpha matte.

    Marching squares interpolates the requested alpha level between pixel
    centres. The matte is padded with transparent samples so subjects touching
    an image edge still produce closed paths. Returned contours use OpenCV's
    ``Nx1x2`` layout and an OpenCV-compatible hierarchy.
    """
    if not 0.0 < level <= 1.0:
        raise ValueError("Contour level must be in (0, 1]")
    normalized = _normalize_alpha(alpha)
    if normalized.size == 0 or float(np.max(normalized)) < level:
        return [], np.empty((0, 4), dtype=np.int32)

    loops = _stitch_closed_loops(_marching_segments(normalized, level))
    contours = [loop.reshape(-1, 1, 2) for loop in loops]
    hierarchy = build_contour_hierarchy(contours)
    contours = orient_contours_by_hierarchy(contours, hierarchy)
    return contours, hierarchy


def find_hierarchical_contours(
    mask: np.ndarray,
    *,
    level: float = 0.5,
    subpixel: bool | None = None,
) -> tuple[list[np.ndarray], np.ndarray]:
    """
    Extract contour hierarchy from a binary mask or a soft alpha matte.

    Float arrays select sub-pixel marching squares by default. Integer masks
    retain the existing OpenCV behavior unless ``subpixel=True`` is requested.
    """
    if subpixel is None:
        subpixel = np.issubdtype(np.asarray(mask).dtype, np.floating)
    if subpixel:
        return find_subpixel_hierarchical_contours(mask, level=level)

    contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return [], np.empty((0, 4), dtype=np.int32)
    return contours, hierarchy[0]


def remove_contour_spurs(contour: np.ndarray, tolerance: float = 1e-6) -> np.ndarray:
    """Remove zero-area retraced spurs from a closed pixel contour.

    A one-pixel-wide appendage makes ``cv2.findContours`` walk out and back
    over the same samples (``... A, Q, A ...``). Such a contour can never be
    made simple by Douglas-Peucker at sub-pixel tolerances, yet the spur has
    no fillable area: a Pen-Tool operator would simply not draw it. Dropping
    the retraced pair is therefore a topology-preserving cleanup, not a
    geometric simplification.
    """
    original = np.asarray(contour, dtype=np.float64)
    points = list(_as_points(original))
    changed = True
    while changed and len(points) >= 3:
        changed = False
        index = 0
        while index < len(points) and len(points) >= 3:
            count = len(points)
            previous = points[(index - 1) % count]
            following = points[(index + 1) % count]
            if float(np.linalg.norm(following - previous)) <= tolerance:
                # Path goes previous -> spur tip -> previous: drop the tip and
                # the duplicated return sample.
                drop_first = index
                drop_second = (index + 1) % count
                for position in sorted({drop_first, drop_second}, reverse=True):
                    points.pop(position)
                changed = True
                index = max(index - 1, 0)
            else:
                index += 1
    cleaned = np.asarray(points, dtype=np.float64)
    if original.ndim == 3:
        return cleaned.reshape(-1, 1, 2)
    return cleaned


def simplify_contour(contour: np.ndarray, epsilon: float) -> np.ndarray:
    # OpenCV accepts CV_32S/CV_32F only; marching squares deliberately keeps
    # float64 interpolation internally, so narrow explicitly at this boundary.
    compatible = np.asarray(contour, dtype=np.float32).reshape(-1, 1, 2)
    simplified = cv2.approxPolyDP(compatible, epsilon, True).reshape(-1, 2)
    return simplified.astype(np.float64)
