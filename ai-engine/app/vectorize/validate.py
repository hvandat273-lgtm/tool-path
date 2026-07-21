from __future__ import annotations

from collections import defaultdict
from math import floor, hypot
from typing import Iterable


Point = tuple[float, float]


def signed_area(points: Iterable[Point]) -> float:
    points = list(points)
    return 0.5 * sum(
        points[index][0] * points[(index + 1) % len(points)][1]
        - points[(index + 1) % len(points)][0] * points[index][1]
        for index in range(len(points))
    )


def _orientation(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: Point, b: Point, point: Point) -> bool:
    return (
        min(a[0], b[0]) <= point[0] <= max(a[0], b[0])
        and min(a[1], b[1]) <= point[1] <= max(a[1], b[1])
    )


def _intersects(a: Point, b: Point, c: Point, d: Point) -> bool:
    first = _orientation(a, b, c)
    second = _orientation(a, b, d)
    third = _orientation(c, d, a)
    fourth = _orientation(c, d, b)
    if (first > 0) != (second > 0) and (third > 0) != (fourth > 0):
        return True
    epsilon = 1e-9
    return (
        abs(first) < epsilon and _on_segment(a, b, c)
        or abs(second) < epsilon and _on_segment(a, b, d)
        or abs(third) < epsilon and _on_segment(c, d, a)
        or abs(fourth) < epsilon and _on_segment(c, d, b)
    )


def has_self_intersection(points: list[Point]) -> bool:
    """Topology check accelerated with a uniform-grid segment index."""
    count = len(points)
    if count < 4:
        return False

    lengths = [
        ((points[(index + 1) % count][0] - points[index][0]) ** 2
         + (points[(index + 1) % count][1] - points[index][1]) ** 2) ** 0.5
        for index in range(count)
    ]
    ordered_lengths = sorted(lengths)
    median_length = ordered_lengths[len(ordered_lengths) // 2]
    cell_size = max(4.0, min(64.0, median_length * 6.0))
    cells: dict[tuple[int, int], list[int]] = defaultdict(list)

    for current_index in range(count):
        a = points[current_index]
        b = points[(current_index + 1) % count]
        start_x = floor(min(a[0], b[0]) / cell_size)
        end_x = floor(max(a[0], b[0]) / cell_size)
        start_y = floor(min(a[1], b[1]) / cell_size)
        end_y = floor(max(a[1], b[1]) / cell_size)
        occupied = [
            (cell_x, cell_y)
            for cell_x in range(start_x, end_x + 1)
            for cell_y in range(start_y, end_y + 1)
        ]
        possible: set[int] = set()
        for cell in occupied:
            possible.update(cells[cell])
        for other_index in possible:
            # Adjacent polyline edges intentionally meet at a shared endpoint.
            if (
                other_index == current_index
                or (other_index + 1) % count == current_index
                or (current_index + 1) % count == other_index
            ):
                continue
            c = points[other_index]
            d = points[(other_index + 1) % count]
            if _intersects(a, b, c, d):
                return True
        for cell in occupied:
            cells[cell].append(current_index)
    return False


def _distance_to_segment(point: Point, start: Point, end: Point) -> float:
    """Euclidean distance to a finite segment, including degenerate chords."""
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    denominator = dx * dx + dy * dy
    if denominator <= 1e-24:
        return hypot(point[0] - start[0], point[1] - start[1])
    projection = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / denominator
    projection = max(0.0, min(1.0, projection))
    closest = (start[0] + projection * dx, start[1] + projection * dy)
    return hypot(point[0] - closest[0], point[1] - closest[1])


def _midpoint(first: Point, second: Point) -> Point:
    return ((first[0] + second[0]) * 0.5, (first[1] + second[1]) * 0.5)


def _flatten_cubic_segment(
    p0: Point,
    p1: Point,
    p2: Point,
    p3: Point,
    *,
    flatness_px: float,
    max_depth: int,
    max_segments: int,
) -> list[Point]:
    """Return a bounded-flatness polyline using iterative de Casteljau splits.

    Distance is measured to the finite endpoint chord rather than its infinite
    supporting line.  This is important for collinear cubics whose controls
    backtrack beyond an endpoint: a line-distance test would incorrectly call
    that loop-like curve perfectly flat.
    """
    if flatness_px <= 0.0:
        raise ValueError("flatness_px must be positive")
    if max_depth < 1 or max_segments < 2:
        raise ValueError("Adaptive cubic limits must be positive")

    output: list[Point] = [p0]
    stack: list[tuple[Point, Point, Point, Point, int]] = [(p0, p1, p2, p3, 0)]
    while stack:
        start, control1, control2, end, depth = stack.pop()
        flatness = max(
            _distance_to_segment(control1, start, end),
            _distance_to_segment(control2, start, end),
        )
        if flatness <= flatness_px:
            output.append(end)
            if len(output) > max_segments:
                raise ValueError("Adaptive cubic flattening exceeded max_segments")
            continue
        if depth >= max_depth:
            raise ValueError("Adaptive cubic flattening exceeded max_depth")

        p01 = _midpoint(start, control1)
        p12 = _midpoint(control1, control2)
        p23 = _midpoint(control2, end)
        p012 = _midpoint(p01, p12)
        p123 = _midpoint(p12, p23)
        middle = _midpoint(p012, p123)
        # Stack is LIFO; push the right half first to preserve path order.
        stack.append((middle, p123, p23, end, depth + 1))
        stack.append((start, p01, p012, middle, depth + 1))
        if len(output) + len(stack) > max_segments * 2:
            raise ValueError("Adaptive cubic flattening exceeded its work budget")
    return output


def flatten_cubic_path(
    points: list[dict],
    flatness_px: float = 0.05,
    *,
    max_depth: int = 18,
    max_segments: int = 250_000,
) -> list[Point]:
    """Flatten a closed Photoshop cubic path to a guaranteed-fine polyline."""
    if len(points) < 2:
        return []
    flattened: list[Point] = []
    for index, current in enumerate(points):
        following = points[(index + 1) % len(points)]
        segment = _flatten_cubic_segment(
            tuple(map(float, current["anchor"])),
            tuple(map(float, current["right"])),
            tuple(map(float, following["left"])),
            tuple(map(float, following["anchor"])),
            flatness_px=flatness_px,
            max_depth=max_depth,
            max_segments=max_segments - len(flattened),
        )
        # The final endpoint is the next segment's start. Omitting it avoids
        # duplicate vertices and the repeated first point of the closed loop.
        flattened.extend(segment[:-1])
        if len(flattened) > max_segments:
            raise ValueError("Adaptive path flattening exceeded max_segments")
    return flattened


def has_cubic_self_intersection(
    points: list[dict],
    samples_per_segment: int = 10,
    *,
    flatness_px: float | None = None,
) -> bool:
    """Validate the fitted curve, not merely its anchor polygon."""
    sampled = (
        flatten_cubic_path(points, flatness_px=flatness_px)
        if flatness_px is not None
        else sample_cubic_path(points, samples_per_segment)
    )
    return has_self_intersection(sampled)


def sample_cubic_path(points: list[dict], samples_per_segment: int = 12) -> list[Point]:
    """Sample Photoshop cubic handles for raster QC and topology validation."""
    if len(points) < 2:
        return []
    sampled: list[Point] = []
    for index, current in enumerate(points):
        following = points[(index + 1) % len(points)]
        p0 = current["anchor"]
        p1 = current["right"]
        p2 = following["left"]
        p3 = following["anchor"]
        for sample in range(samples_per_segment):
            t = sample / samples_per_segment
            inverse = 1.0 - t
            sampled.append((
                inverse ** 3 * p0[0] + 3 * inverse ** 2 * t * p1[0] + 3 * inverse * t ** 2 * p2[0] + t ** 3 * p3[0],
                inverse ** 3 * p0[1] + 3 * inverse ** 2 * t * p1[1] + 3 * inverse * t ** 2 * p2[1] + t ** 3 * p3[1],
            ))
    return sampled
