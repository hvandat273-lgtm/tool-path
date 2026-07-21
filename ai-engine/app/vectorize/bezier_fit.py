from __future__ import annotations

from math import acos, degrees

import numpy as np


_EPSILON = 1e-9


def _deduplicate(points: np.ndarray) -> np.ndarray:
    """Remove consecutive duplicate samples while preserving contour order."""
    source = np.asarray(points, dtype=np.float64)
    if len(source) < 2:
        return source
    kept = [source[0]]
    for point in source[1:]:
        if np.linalg.norm(point - kept[-1]) > 1e-5:
            kept.append(point)
    if len(kept) > 1 and np.linalg.norm(kept[0] - kept[-1]) <= 1e-5:
        kept.pop()
    return np.asarray(kept, dtype=np.float64)


def _unit(vector: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    if length > _EPSILON:
        return np.asarray(vector, dtype=np.float64) / length
    if fallback is not None:
        fallback_length = float(np.linalg.norm(fallback))
        if fallback_length > _EPSILON:
            return np.asarray(fallback, dtype=np.float64) / fallback_length
    return np.asarray([1.0, 0.0], dtype=np.float64)


def _included_angle(points: np.ndarray, index: int, radius: int) -> float:
    current = points[index]
    previous = points[(index - radius) % len(points)] - current
    following = points[(index + radius) % len(points)] - current
    denominator = float(np.linalg.norm(previous) * np.linalg.norm(following))
    if denominator < 1e-7:
        return 180.0
    cosine = np.clip(float(np.dot(previous, following) / denominator), -1.0, 1.0)
    return degrees(acos(cosine))


def _cyclic_arc_sample(
    points: np.ndarray,
    index: int,
    distance: float,
    direction: int,
) -> np.ndarray:
    """Interpolate a point a physical arc distance before/after an anchor."""
    if direction not in (-1, 1):
        raise ValueError("direction must be -1 or 1")
    if distance <= _EPSILON:
        return points[index].copy()

    remaining = float(distance)
    current = index
    # ``distance`` is always capped below a full lap by callers.  The guard is
    # still useful for degenerate contours containing many zero-length edges.
    for _ in range(len(points) + 1):
        following = (current + direction) % len(points)
        vector = points[following] - points[current]
        length = float(np.linalg.norm(vector))
        if length > _EPSILON:
            if remaining <= length:
                return points[current] + vector * (remaining / length)
            remaining -= length
        current = following
    return points[current].copy()


def _arc_turn(points: np.ndarray, index: int, distance: float) -> float:
    current = points[index]
    previous = _cyclic_arc_sample(points, index, distance, -1) - current
    following = _cyclic_arc_sample(points, index, distance, 1) - current
    denominator = float(np.linalg.norm(previous) * np.linalg.norm(following))
    if denominator < 1e-7:
        return 0.0
    cosine = np.clip(float(np.dot(previous, following) / denominator), -1.0, 1.0)
    return 180.0 - degrees(acos(cosine))


def detect_corners(points: np.ndarray, threshold_degrees: float = 150.0) -> list[bool]:
    """
    Detect spatially-localized corners at several contour scales.

    A single-pixel staircase can have a 90 degree turn at radius one even when
    the underlying boundary is smooth.  A real Pen-Tool corner keeps a strong
    turn at neighbouring radii, whereas a rounded corner has a nearly straight
    fine-scale tangent.  Requiring both fine-scale and multi-scale evidence
    avoids converting rounded product edges into a polygon.
    """
    contour = _deduplicate(points)
    count = len(contour)
    if count == 0:
        return []
    minimum_turn = max(1.0, 180.0 - float(threshold_degrees))
    if count <= 5:
        # With one vertex per side there is no raster shoulder to aggregate.
        return [
            180.0 - _included_angle(contour, index, 1) >= minimum_turn
            for index in range(count)
        ]

    edge_lengths = np.linalg.norm(np.roll(contour, -1, axis=0) - contour, axis=1)
    total_length = float(np.sum(edge_lengths))
    if total_length <= _EPSILON:
        return [False] * count

    # Sampling by point index is unstable after RDP: one neighbour can be
    # 0.5 px away and the other 60 px away.  Fixed arc-length windows model
    # what a retoucher sees on the canvas and aggregate a one-pixel antialiased
    # shoulder without mistaking a broad round cap for a hard corner.
    maximum_distance = min(8.0, total_length / 12.0)
    distances = np.asarray((0.125, 0.25, 0.5, 1.0), dtype=np.float64) * maximum_distance
    candidates: list[tuple[float, int]] = []
    for index in range(count):
        turns = np.asarray(
            [_arc_turn(contour, index, float(distance)) for distance in distances],
            dtype=np.float64,
        )
        # The evidence must survive a broad physical window. A one-pixel
        # staircase on a binary circle has a large fine turn that disappears
        # by 4-8 px; a real corner remains concentrated *and* persistent.
        broad_turn = float(max(turns[-2], turns[-1]))
        if broad_turn < minimum_turn * 0.96:
            continue
        if broad_turn < float(turns[0]) * 0.65:
            continue
        # At a genuine corner most of the broad-window turn is already
        # concentrated within the first 1-2 px. On a circle the ratio stays
        # small because turning grows almost linearly with travelled distance.
        concentration = max(
            float(turns[0] / max(broad_turn, _EPSILON)),
            float(turns[1] / max(broad_turn, _EPSILON)) * 0.82,
        )
        if concentration < 0.48:
            continue
        score = broad_turn * (0.7 + 0.3 * concentration) + float(turns[0]) * 0.15
        candidates.append((score, index))

    cumulative = np.concatenate((
        np.asarray([0.0]),
        np.cumsum(edge_lengths[:-1]),
    ))
    suppression_distance = maximum_distance * 0.62
    selected: list[int] = []
    for _, index in sorted(candidates, reverse=True):
        if all(
            min(
                abs(float(cumulative[index] - cumulative[other])),
                total_length - abs(float(cumulative[index] - cumulative[other])),
            ) > suppression_distance
            for other in selected
        ):
            selected.append(index)
    flags = [False] * count
    for index in selected:
        flags[index] = True
    return flags


def _principal_direction(vectors: np.ndarray, preferred: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Total-least-squares/PCA direction through the anchor being estimated."""
    samples = np.asarray(vectors, dtype=np.float64)
    if len(samples) == 0:
        return _unit(preferred)
    if weights is None:
        weights = np.ones(len(samples), dtype=np.float64)
    covariance = (samples * np.asarray(weights, dtype=np.float64)[:, None]).T @ samples
    try:
        values, axes = np.linalg.eigh(covariance)
        direction = axes[:, int(np.argmax(values))]
    except np.linalg.LinAlgError:
        direction = preferred
    direction = _unit(direction, preferred)
    if float(np.dot(direction, preferred)) < 0.0:
        direction = -direction
    return direction


def _endpoint_tangent(points: np.ndarray, at_start: bool) -> np.ndarray:
    """One-sided physical-distance tangent directed into an open curve run."""
    if len(points) < 2:
        return np.asarray([1.0, 0.0], dtype=np.float64)
    ordered = points if at_start else points[::-1]
    anchor = ordered[0]
    lengths = np.linalg.norm(np.diff(ordered, axis=0), axis=1)
    total = float(np.sum(lengths))
    target = min(2.0, total * 0.12)
    remaining = target
    sample = ordered[1]
    for index, length in enumerate(lengths):
        if length <= _EPSILON:
            continue
        if remaining <= length:
            sample = ordered[index] + (ordered[index + 1] - ordered[index]) * (remaining / length)
            break
        remaining -= float(length)
        sample = ordered[index + 1]
    return _unit(sample - anchor, ordered[1] - anchor)


def _split_tangent(points: np.ndarray, index: int) -> np.ndarray:
    """Symmetric multi-point TLS tangent directed forward through a split."""
    radius = min(5, index, len(points) - index - 1)
    if radius <= 0:
        return _unit(points[min(index + 1, len(points) - 1)] - points[max(index - 1, 0)])
    anchor = points[index]
    offsets: list[np.ndarray] = []
    weights: list[float] = []
    left_arc = float(np.sum(np.linalg.norm(
        np.diff(points[index - radius : index + 1], axis=0),
        axis=1,
    )))
    right_arc = float(np.sum(np.linalg.norm(
        np.diff(points[index : index + radius + 1], axis=0),
        axis=1,
    )))
    incoming = _unit(anchor - points[index - radius])
    outgoing = _unit(points[index + radius] - anchor)
    broad_angle = degrees(acos(np.clip(float(np.dot(incoming, outgoing)), -1.0, 1.0)))
    use_balanced_arc = (
        radius == 5
        and min(left_arc, right_arc) > _EPSILON
        and max(left_arc, right_arc) / min(left_arc, right_arc) >= 2.0
        and broad_angle <= 30.0
    )
    if use_balanced_arc:
        # Index-symmetric samples can cover 0.5 px on one side and 4 px on the
        # other after RDP/marching-squares. Compare equal physical supports so
        # the denser side cannot rotate the Photoshop handles into a hook.
        support = min(left_arc, right_arc)
        for step in range(1, radius + 1):
            distance = support * step / radius
            weight = 1.0 / step ** 1.35
            before = _cyclic_arc_sample(points, index, distance, -1)
            after = _cyclic_arc_sample(points, index, distance, 1)
            offsets.extend((before - anchor, after - anchor))
            weights.extend((weight, weight))
    else:
        for distance in range(1, radius + 1):
            weight = 1.0 / distance ** 1.35
            offsets.extend((points[index - distance] - anchor, points[index + distance] - anchor))
            weights.extend((weight, weight))
    preferred = points[index + 1] - points[index - 1]
    return _principal_direction(np.asarray(offsets), preferred, np.asarray(weights))


def _closed_tangent(points: np.ndarray, index: int) -> np.ndarray:
    """Physical-distance TLS tangent on a cyclic contour, directed forward."""
    count = len(points)
    radius = min(5, max(1, (count - 1) // 2))
    anchor = points[index]
    left_arc = 0.0
    right_arc = 0.0
    for step in range(1, radius + 1):
        left_arc += float(np.linalg.norm(
            points[(index - step + 1) % count] - points[(index - step) % count]
        ))
        right_arc += float(np.linalg.norm(
            points[(index + step) % count] - points[(index + step - 1) % count]
        ))
    total_length = float(np.sum(
        np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    ))
    support = min(left_arc, right_arc, 6.0, total_length / 12.0)
    if support <= _EPSILON:
        return _unit(points[(index + 1) % count] - points[(index - 1) % count])

    offsets: list[np.ndarray] = []
    weights: list[float] = []
    for step in range(1, radius + 1):
        distance = support * step / radius
        weight = 1.0 / step ** 1.35
        offsets.extend((
            _cyclic_arc_sample(points, index, distance, -1) - anchor,
            _cyclic_arc_sample(points, index, distance, 1) - anchor,
        ))
        weights.extend((weight, weight))
    preferred = points[(index + 1) % count] - points[(index - 1) % count]
    return _principal_direction(np.asarray(offsets), preferred, np.asarray(weights))


def _chord_length_parameterize(points: np.ndarray) -> np.ndarray:
    parameters = np.zeros(len(points), dtype=np.float64)
    if len(points) > 1:
        parameters[1:] = np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))
    if parameters[-1] < _EPSILON:
        return np.linspace(0.0, 1.0, len(points))
    return parameters / parameters[-1]


def _bezier_point(curve: np.ndarray, parameter: float) -> np.ndarray:
    inverse = 1.0 - parameter
    return (
        curve[0] * inverse**3
        + curve[1] * 3.0 * parameter * inverse**2
        + curve[2] * 3.0 * parameter**2 * inverse
        + curve[3] * parameter**3
    )


def _bezier_first_derivative(curve: np.ndarray, parameter: float) -> np.ndarray:
    inverse = 1.0 - parameter
    return 3.0 * (
        (curve[1] - curve[0]) * inverse**2
        + 2.0 * (curve[2] - curve[1]) * inverse * parameter
        + (curve[3] - curve[2]) * parameter**2
    )


def _bezier_second_derivative(curve: np.ndarray, parameter: float) -> np.ndarray:
    inverse = 1.0 - parameter
    return 6.0 * (
        (curve[2] - 2.0 * curve[1] + curve[0]) * inverse
        + (curve[3] - 2.0 * curve[2] + curve[1]) * parameter
    )


def _cubic_has_forward_progress(curve: np.ndarray, tolerance: float = 1e-9) -> bool:
    """Return whether a cubic never travels backwards along its anchor chord.

    Self-intersection checks do not catch a short hook that overshoots an
    anchor and returns without crossing itself.  Projecting ``B'(t)`` onto the
    endpoint chord reduces that case to a scalar quadratic, whose exact
    minimum can be checked at the endpoints and its single stationary point.
    """
    controls = np.asarray(curve, dtype=np.float64).reshape(4, 2)
    chord = controls[3] - controls[0]
    chord_squared = float(np.dot(chord, chord))
    if chord_squared <= _EPSILON:
        return False
    derivative_controls = np.asarray((
        np.dot(controls[1] - controls[0], chord),
        np.dot(controls[2] - controls[1], chord),
        np.dot(controls[3] - controls[2], chord),
    ), dtype=np.float64) / chord_squared
    first, middle, last = map(float, derivative_controls)
    values = [first, last]
    quadratic = first - 2.0 * middle + last
    linear = 2.0 * (middle - first)
    if abs(quadratic) > _EPSILON:
        stationary = -linear / (2.0 * quadratic)
        if 0.0 < stationary < 1.0:
            inverse = 1.0 - stationary
            values.append(
                first * inverse**2
                + 2.0 * middle * inverse * stationary
                + last * stationary**2
            )
    return min(values) >= -abs(float(tolerance))


def _cubic_lateral_offsets(curve: np.ndarray) -> tuple[float, float, float]:
    """Signed perpendicular offsets of both controls from the endpoint chord.

    Returns ``(e1, e2, chord_length)``. Opposite signs mean the control
    polygon crosses its own chord: the fitted cubic is an S. The chord-aligned
    forward-progress guard is blind to this axis by construction.
    """
    controls = np.asarray(curve, dtype=np.float64).reshape(4, 2)
    chord_vec = controls[3] - controls[0]
    chord = float(np.linalg.norm(chord_vec))
    if chord <= _EPSILON:
        return 0.0, 0.0, 0.0
    normal_x = -chord_vec[1] / chord
    normal_y = chord_vec[0] / chord
    e1 = float((controls[1][0] - controls[0][0]) * normal_x + (controls[1][1] - controls[0][1]) * normal_y)
    e2 = float((controls[2][0] - controls[0][0]) * normal_x + (controls[2][1] - controls[0][1]) * normal_y)
    return e1, e2, chord


def _twist_significance(chord: float, amplitude_px: float = 0.15, chord_fraction: float = 0.02) -> float:
    return max(amplitude_px, chord * chord_fraction)


def _cubic_is_laterally_twisted(curve: np.ndarray) -> bool:
    """Both controls significantly off-chord on opposite sides (any magnitude)."""
    e1, e2, chord = _cubic_lateral_offsets(curve)
    if chord <= _EPSILON:
        return False
    significance = _twist_significance(chord)
    return e1 * e2 < 0.0 and abs(e1) > significance and abs(e2) > significance


def _cubic_has_hard_lateral_twist(curve: np.ndarray, hard_fraction: float = 0.06) -> bool:
    """A conspicuous machine-made S: opposite sides and a large amplitude.

    Hand-drawn production paths do contain gentle S segments (a real
    inflection drawn with unlinked handles), but their lateral amplitude stays
    a few percent of the chord (~3.5% in the supplied manual paths). The
    visible "twisted handle" defect exceeds ~6% of its chord.
    """
    e1, e2, chord = _cubic_lateral_offsets(curve)
    if chord <= _EPSILON:
        return False
    significance = _twist_significance(chord)
    return (
        e1 * e2 < 0.0
        and min(abs(e1), abs(e2)) > significance
        and max(abs(e1), abs(e2)) > hard_fraction * chord
    )


def has_cubic_lateral_twist(points: list[dict]) -> bool:
    """Detect a conspicuous S-twisted segment in a closed Photoshop path."""
    if len(points) < 2:
        return False
    for index, current in enumerate(points):
        following = points[(index + 1) % len(points)]
        curve = np.asarray((
            current["anchor"],
            current["right"],
            following["left"],
            following["anchor"],
        ), dtype=np.float64)
        if _cubic_has_hard_lateral_twist(curve):
            return True
    return False


def _cubic_is_chordal(curve: np.ndarray, lateral_tolerance: float = 1e-6) -> bool:
    """Whether a cubic renders exactly as its endpoint chord segment.

    True when both controls lie on the chord line within ``lateral_tolerance``
    and their projections stay inside the segment: the traced locus is then
    the straight segment itself, so handle representation is interchangeable.
    """
    controls = np.asarray(curve, dtype=np.float64).reshape(4, 2)
    chord_vec = controls[3] - controls[0]
    chord_squared = float(np.dot(chord_vec, chord_vec))
    if chord_squared <= _EPSILON:
        return False
    e1, e2, chord = _cubic_lateral_offsets(controls)
    allowed = max(lateral_tolerance, chord * 1e-9)
    if abs(e1) > allowed or abs(e2) > allowed:
        return False
    t1 = float(np.dot(controls[1] - controls[0], chord_vec)) / chord_squared
    t2 = float(np.dot(controls[2] - controls[0], chord_vec)) / chord_squared
    return -1e-9 <= t1 <= 1.0 + 1e-9 and -1e-9 <= t2 <= 1.0 + 1e-9


def _twist_within_source_envelope(
    points: np.ndarray,
    curve: np.ndarray,
    tolerance: float,
) -> bool:
    """Whether an S-shaped fit stays inside the source's own lateral envelope.

    A genuine hand-style S (the supplied manual paths contain them, with
    unlinked handles) tracks a boundary that really deviates to both sides of
    the chord. The machine artifact the user sees as a "twisted" handle is an
    S whose excursion exceeds anything present in the source — the fitter
    fabricating geometry out of staircase noise. Comparing the cubic's exact
    lateral extremes against the source's signed extremes (plus the fit
    tolerance) separates the two cases without banning honest inflections.
    """
    values = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(values) < 3:
        return False
    chord_vec = values[-1] - values[0]
    chord = float(np.linalg.norm(chord_vec))
    if chord <= _EPSILON:
        return False
    normal = np.asarray((-chord_vec[1], chord_vec[0]), dtype=np.float64) / chord
    lateral = (values[1:-1] - values[0]) @ normal
    source_min = min(0.0, float(np.min(lateral)))
    source_max = max(0.0, float(np.max(lateral)))
    e1, e2, _ = _cubic_lateral_offsets(curve)
    # Exact-enough extremes of the cubic's lateral deviation
    # d(t) = 3 t (1-t) ((1-t) e1 + t e2); dense sampling is robust and cheap.
    ts = np.linspace(0.0, 1.0, 65, dtype=np.float64)
    deviation = 3.0 * ts * (1.0 - ts) * ((1.0 - ts) * e1 + ts * e2)
    slack = max(0.15, float(tolerance))
    return (
        float(np.min(deviation)) >= source_min - slack
        and float(np.max(deviation)) <= source_max + slack
    )


def _detwist_by_shrinking(curve: np.ndarray) -> np.ndarray | None:
    """Shrink the smaller-offset handle until the cubic is no longer an S.

    Handle direction is preserved, so an endpoint tangent constraint (and any
    later G1 collinearity) survives; only the fabricated lateral excursion is
    removed. Returns None when the curve is not twisted.
    """
    e1, e2, chord = _cubic_lateral_offsets(curve)
    if chord <= _EPSILON or e1 * e2 >= 0.0:
        return None
    significance = _twist_significance(chord)
    if abs(e1) <= abs(e2):
        index, anchor, offset = 1, curve[0], e1
    else:
        index, anchor, offset = 2, curve[3], e2
    if abs(offset) <= _EPSILON:
        return None
    factor = min(1.0, significance * 0.9 / abs(offset))
    proposal = np.asarray(curve, dtype=np.float64).copy()
    proposal[index] = anchor + (proposal[index] - anchor) * factor
    return proposal


def _try_detwisted(
    points: np.ndarray,
    curve: np.ndarray,
    parameters: np.ndarray,
    error_squared: float,
) -> np.ndarray | None:
    """Return a tolerance-satisfying untwisted variant of a twisted fit.

    "The source does not really cross its chord" implies the span is
    representable without an S; try that representation before paying an
    extra anchor for a recursive split.
    """
    proposal = _detwist_by_shrinking(curve)
    if proposal is None:
        return None
    proposal_error, _ = _max_error(points, proposal, parameters)
    if (
        proposal_error <= error_squared
        and _cubic_has_forward_progress(proposal)
        and not _cubic_is_laterally_twisted(proposal)
    ):
        return proposal
    return None


def _chord_cubic(points: np.ndarray) -> np.ndarray:
    delta = points[-1] - points[0]
    return np.asarray((
        points[0],
        points[0] + delta / 3.0,
        points[0] + delta * (2.0 / 3.0),
        points[-1],
    ))


def _chord_fits_run(points: np.ndarray, error_squared: float) -> bool:
    """Whether the plain endpoint chord already satisfies the fit tolerance.

    A retoucher models a straight-within-tolerance span as a straight segment;
    a least-squares cubic instead spends its freedom reproducing sub-pixel
    staircase noise, which is where the twisted machine-made wiggles begin.
    Distances are measured to the finite chord segment, so longitudinal
    doubling-back cannot hide behind a small lateral deviation.
    """
    values = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(values) < 3:
        return True
    start = values[0]
    delta = values[-1] - start
    length_squared = float(np.dot(delta, delta))
    if length_squared <= _EPSILON:
        return False
    interior = values[1:-1] - start
    projection = np.clip((interior @ delta) / length_squared, 0.0, 1.0)
    residual = interior - projection[:, None] * delta
    return float(np.max(np.einsum("ij,ij->i", residual, residual))) <= error_squared


def has_cubic_backtracking(points: list[dict], tolerance: float = 1e-9) -> bool:
    """Detect a hook/reversal in any segment of a closed Photoshop path."""
    if len(points) < 2:
        return False
    for index, current in enumerate(points):
        following = points[(index + 1) % len(points)]
        curve = np.asarray((
            current["anchor"],
            current["right"],
            following["left"],
            following["anchor"],
        ), dtype=np.float64)
        if not _cubic_has_forward_progress(curve, tolerance=tolerance):
            return True
    return False


def has_cubic_handle_overlap(
    points: list[dict],
    progress_budget: float = 0.95,
    tolerance: float = 1e-9,
) -> bool:
    """Detect handles that cross/overlap in endpoint-chord coordinates."""
    if len(points) < 2:
        return False
    for index, current in enumerate(points):
        following = points[(index + 1) % len(points)]
        start = np.asarray(current["anchor"], dtype=np.float64)
        end = np.asarray(following["anchor"], dtype=np.float64)
        chord = end - start
        chord_squared = float(np.dot(chord, chord))
        if chord_squared <= _EPSILON:
            return True
        start_progress = float(
            np.dot(np.asarray(current["right"], dtype=np.float64) - start, chord)
            / chord_squared
        )
        end_progress = float(
            np.dot(end - np.asarray(following["left"], dtype=np.float64), chord)
            / chord_squared
        )
        if (
            start_progress < -abs(float(tolerance))
            or end_progress < -abs(float(tolerance))
            or start_progress + end_progress
            > float(progress_budget) + abs(float(tolerance))
        ):
            return True
    return False


def _local_handle_limit(points: np.ndarray, from_start: bool) -> float:
    """
    Bound a handle by the local one-third arc support, not only its chord.

    This permits the familiar 0.552r handles on round corners while preventing
    an unconstrained least-squares handle from crossing a narrow or folded
    curve span and producing a loop.
    """
    ordered = points if from_start else points[::-1]
    lengths = np.linalg.norm(np.diff(ordered, axis=0), axis=1)
    total = float(np.sum(lengths))
    if total < _EPSILON:
        return _EPSILON
    target = total / 3.0
    travelled = 0.0
    support = ordered[-1]
    for index, length in enumerate(lengths):
        if travelled + length >= target and length > _EPSILON:
            fraction = (target - travelled) / float(length)
            support = ordered[index] + (ordered[index + 1] - ordered[index]) * fraction
            break
        travelled += float(length)
    local_displacement = float(np.linalg.norm(support - ordered[0]))
    return max(_EPSILON, min(total * 0.60, local_displacement * 1.80))


def _generate_bezier(
    points: np.ndarray,
    parameters: np.ndarray,
    left_tangent: np.ndarray,
    right_tangent: np.ndarray,
) -> np.ndarray:
    """Schneider/Graphics Gems least-squares solve with local handle bounds."""
    matrix = np.zeros((2, 2), dtype=np.float64)
    vector = np.zeros(2, dtype=np.float64)
    start, end = points[0], points[-1]
    for point, parameter in zip(points, parameters, strict=True):
        inverse = 1.0 - parameter
        basis0 = inverse**3
        basis1 = 3.0 * parameter * inverse**2
        basis2 = 3.0 * parameter**2 * inverse
        basis3 = parameter**3
        alpha1 = left_tangent * basis1
        alpha2 = right_tangent * basis2
        temporary = point - (start * (basis0 + basis1) + end * (basis2 + basis3))
        matrix[0, 0] += np.dot(alpha1, alpha1)
        matrix[0, 1] += np.dot(alpha1, alpha2)
        matrix[1, 0] += np.dot(alpha1, alpha2)
        matrix[1, 1] += np.dot(alpha2, alpha2)
        vector[0] += np.dot(alpha1, temporary)
        vector[1] += np.dot(alpha2, temporary)

    determinant = matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0]
    chord = float(np.linalg.norm(end - start))
    arc = float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
    fallback = max(chord / 3.0, arc / 6.0, _EPSILON)
    alpha_left = alpha_right = fallback
    if abs(determinant) > 1e-10:
        alpha_left = float((vector[0] * matrix[1, 1] - vector[1] * matrix[0, 1]) / determinant)
        alpha_right = float((matrix[0, 0] * vector[1] - matrix[1, 0] * vector[0]) / determinant)
    minimum_handle = 1e-6 * max(arc, chord, 1.0)
    if not np.isfinite(alpha_left) or alpha_left < minimum_handle:
        alpha_left = fallback
    if not np.isfinite(alpha_right) or alpha_right < minimum_handle:
        alpha_right = fallback
    alpha_left = min(alpha_left, _local_handle_limit(points, True))
    alpha_right = min(alpha_right, _local_handle_limit(points, False))
    return np.asarray((start, start + left_tangent * alpha_left, end + right_tangent * alpha_right, end))


def _max_error(points: np.ndarray, curve: np.ndarray, parameters: np.ndarray) -> tuple[float, int]:
    max_distance = 0.0
    split_index = len(points) // 2
    for index in range(1, len(points) - 1):
        distance = float(np.sum((_bezier_point(curve, parameters[index]) - points[index]) ** 2))
        if distance >= max_distance:
            max_distance = distance
            split_index = index
    return max_distance, split_index


def _newton_reparameterize(
    curve: np.ndarray,
    point: np.ndarray,
    parameter: float,
    lower: float = 0.0,
    upper: float = 1.0,
) -> float:
    """Take one safeguarded orthogonal-projection step on a cubic."""
    first = _bezier_first_derivative(curve, parameter)
    second = _bezier_second_derivative(curve, parameter)
    difference = _bezier_point(curve, parameter) - point
    denominator = float(np.dot(first, first) + np.dot(difference, second))
    if abs(denominator) < 1e-10:
        return parameter
    candidate = parameter - float(np.dot(difference, first)) / denominator
    # Keep Newton inside the cubic domain. Optional tighter bounds let callers
    # preserve an ordered correspondence interval when one is available.
    return float(np.clip(candidate, lower, upper))


def _reparameterize(points: np.ndarray, curve: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    refined = np.asarray([
        _newton_reparameterize(curve, point, parameter)
        for point, parameter in zip(points, parameters, strict=True)
    ])
    return refined if np.all(np.diff(refined) > 1e-7) else parameters


def _fit_open_curve(
    points: np.ndarray,
    left_tangent: np.ndarray,
    right_tangent: np.ndarray,
    error_squared: float,
    output: list[np.ndarray],
) -> None:
    if len(points) == 2:
        delta = points[1] - points[0]
        distance = min(
            float(np.linalg.norm(delta)) / 3.0,
            _local_handle_limit(points, True),
        )
        curve = np.asarray((
            points[0],
            points[0] + left_tangent * distance,
            points[1] + right_tangent * distance,
            points[1],
        ))
        if not _cubic_has_forward_progress(curve) or _cubic_is_laterally_twisted(curve):
            # With no interior evidence, a chord is the only safe exact model.
            # Keeping hostile inherited split tangents here creates a hook that
            # neither pointwise error nor whole-path intersection can see.
            curve = _chord_cubic(points)
        _limit_cubic_handle_overlap(curve)
        output.append(curve)
        return

    # Occam-first: when the straight chord already satisfies the tolerance,
    # a retoucher draws the straight segment. Least squares would instead
    # spend both handles reproducing sub-pixel staircase noise.
    if _chord_fits_run(points, error_squared):
        output.append(_chord_cubic(points))
        return

    # An S-shaped cubic must stay inside the source's own lateral envelope.
    tolerance = float(np.sqrt(error_squared))
    parameters = _chord_length_parameterize(points)
    curve = _generate_bezier(points, parameters, left_tangent, right_tangent)
    _limit_cubic_handle_overlap(curve)
    maximum_error, split_index = _max_error(points, curve, parameters)
    progress_safe = _cubic_has_forward_progress(curve)
    twist_safe = (
        not _cubic_is_laterally_twisted(curve)
        or _twist_within_source_envelope(points, curve, tolerance)
    )
    if maximum_error <= error_squared and progress_safe:
        if twist_safe:
            output.append(curve)
            return
        detwisted = _try_detwisted(points, curve, parameters, error_squared)
        if detwisted is not None:
            output.append(detwisted)
            return

    if maximum_error <= error_squared * 16.0:
        for _ in range(4):
            parameters = _reparameterize(points, curve, parameters)
            curve = _generate_bezier(points, parameters, left_tangent, right_tangent)
            _limit_cubic_handle_overlap(curve)
            maximum_error, split_index = _max_error(points, curve, parameters)
            progress_safe = _cubic_has_forward_progress(curve)
            twist_safe = (
                not _cubic_is_laterally_twisted(curve)
                or _twist_within_source_envelope(points, curve, tolerance)
            )
            if maximum_error <= error_squared and progress_safe:
                if twist_safe:
                    output.append(curve)
                    return
                detwisted = _try_detwisted(points, curve, parameters, error_squared)
                if detwisted is not None:
                    output.append(detwisted)
                    return

    forward_tangent = _split_tangent(points, split_index)
    _fit_open_curve(points[: split_index + 1], left_tangent, -forward_tangent, error_squared, output)
    _fit_open_curve(points[split_index:], forward_tangent, right_tangent, error_squared, output)


def _generate_free_bezier(points: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Fit both cubic controls freely while keeping the two anchors fixed.

    The classic Schneider solve constrains each control to a pre-estimated
    tangent and therefore has only two scalar degrees of freedom. The supplied
    Japanese production paths deliberately use many unlinked handles. Solving
    the two control *positions* is a better model for that editing style and
    often represents the same organic outline with far fewer anchors.
    """
    start = points[0]
    end = points[-1]
    inverse = 1.0 - parameters
    basis = np.column_stack((
        3.0 * parameters * inverse**2,
        3.0 * parameters**2 * inverse,
    ))
    target = (
        points
        - inverse[:, None] ** 3 * start
        - parameters[:, None] ** 3 * end
    )
    chord = float(np.linalg.norm(end - start))
    arc = float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))
    fallback_length = max(chord / 3.0, arc / 6.0, _EPSILON)
    start_direction = _endpoint_tangent(points, True)
    end_direction = _endpoint_tangent(points, False)
    fallback = np.asarray((
        start + start_direction * fallback_length,
        end + end_direction * fallback_length,
    ))
    try:
        controls = np.linalg.lstsq(basis, target, rcond=None)[0]
    except np.linalg.LinAlgError:
        controls = fallback
    if controls.shape != (2, 2) or not np.all(np.isfinite(controls)):
        controls = fallback

    controls = np.asarray(controls, dtype=np.float64)
    for index, (anchor, direction, from_start) in enumerate((
        (start, start_direction, True),
        (end, end_direction, False),
    )):
        vector = controls[index] - anchor
        length = float(np.linalg.norm(vector))
        # A reversed least-squares handle creates a cusp/hook even when the
        # sampled error happens to be small. Restore a safe local tangent.
        if length <= _EPSILON or float(np.dot(vector, direction)) <= 0.0:
            vector = direction * fallback_length
            length = fallback_length
        limit = _local_handle_limit(points, from_start)
        if length > limit:
            vector *= limit / length
        controls[index] = anchor + vector
    return np.asarray((start, controls[0], controls[1], end))


def _fit_open_curve_free(
    points: np.ndarray,
    error_squared: float,
    output: list[np.ndarray],
    source_output: list[np.ndarray] | None = None,
) -> None:
    """Recursive cubic fit with independent control positions."""
    if len(points) == 2:
        output.append(_chord_cubic(points))
        if source_output is not None:
            source_output.append(points.copy())
        return

    # Occam-first straight segment; see _fit_open_curve.
    if _chord_fits_run(points, error_squared):
        output.append(_chord_cubic(points))
        if source_output is not None:
            source_output.append(points.copy())
        return

    tolerance = float(np.sqrt(error_squared))
    parameters = _chord_length_parameterize(points)
    curve = _generate_free_bezier(points, parameters)
    _limit_cubic_handle_overlap(curve)
    maximum_error, split_index = _max_error(points, curve, parameters)
    progress_safe = _cubic_has_forward_progress(curve)
    twist_safe = (
        not _cubic_is_laterally_twisted(curve)
        or _twist_within_source_envelope(points, curve, tolerance)
    )
    if maximum_error <= error_squared and progress_safe:
        accepted = curve if twist_safe else _try_detwisted(points, curve, parameters, error_squared)
        if accepted is not None:
            output.append(accepted)
            if source_output is not None:
                source_output.append(points.copy())
            return

    if maximum_error <= error_squared * 64.0:
        for _ in range(6):
            parameters = _reparameterize(points, curve, parameters)
            curve = _generate_free_bezier(points, parameters)
            _limit_cubic_handle_overlap(curve)
            maximum_error, split_index = _max_error(points, curve, parameters)
            progress_safe = _cubic_has_forward_progress(curve)
            twist_safe = (
                not _cubic_is_laterally_twisted(curve)
                or _twist_within_source_envelope(points, curve, tolerance)
            )
            if maximum_error <= error_squared and progress_safe:
                accepted = curve if twist_safe else _try_detwisted(points, curve, parameters, error_squared)
                if accepted is not None:
                    output.append(accepted)
                    if source_output is not None:
                        source_output.append(points.copy())
                    return

    # Keep both recursive runs non-empty even on a numerically flat span.
    split_index = int(np.clip(split_index, 1, len(points) - 2))
    _fit_open_curve_free(
        points[: split_index + 1],
        error_squared,
        output,
        source_output,
    )
    _fit_open_curve_free(
        points[split_index:],
        error_squared,
        output,
        source_output,
    )


def fit_open_cubic_segments(
    points: np.ndarray,
    max_error_px: float,
    *,
    free_handles: bool = False,
) -> list[np.ndarray]:
    """Fit one ordered, open source arc and return its cubic segments.

    This is used by the production vectorizer to refine only a visibly wrong
    span of an otherwise good hand-style closed path.  Re-fitting the entire
    contour would unnecessarily multiply anchors on long smooth regions.
    """
    source = _deduplicate(points)
    if len(source) < 2:
        raise ValueError("An open curve needs at least two distinct points")
    error_squared = max(float(max_error_px), 1e-6) ** 2
    curves: list[np.ndarray] = []
    if free_handles:
        _fit_open_curve_free(source, error_squared, curves)
    else:
        _fit_open_curve(
            source,
            _endpoint_tangent(source, True),
            _endpoint_tangent(source, False),
            error_squared,
            curves,
        )
    if not curves:
        raise ValueError("Open cubic fitting did not produce a curve")
    return curves


def _point_key(point: np.ndarray) -> tuple[float, float]:
    return round(float(point[0]), 5), round(float(point[1]), 5)


def _sample_cubic_polyline(curve: np.ndarray, step_px: float = 0.08) -> np.ndarray:
    """Densely sample one cubic for a local, parameterization-free QA check."""
    controls = np.asarray(curve, dtype=np.float64).reshape(4, 2)
    control_length = float(np.sum(np.linalg.norm(np.diff(controls, axis=0), axis=1)))
    count = int(np.clip(np.ceil(control_length / max(step_px, 0.02)) + 1, 33, 1025))
    parameter = np.linspace(0.0, 1.0, count, dtype=np.float64)
    inverse = 1.0 - parameter
    return (
        inverse[:, None] ** 3 * controls[0]
        + 3.0 * inverse[:, None] ** 2 * parameter[:, None] * controls[1]
        + 3.0 * inverse[:, None] * parameter[:, None] ** 2 * controls[2]
        + parameter[:, None] ** 3 * controls[3]
    )


def _directed_open_polyline_max_distance(query: np.ndarray, target: np.ndarray) -> float:
    """Exact point-to-segment maximum distance for two small open polylines."""
    query_points = np.asarray(query, dtype=np.float64).reshape(-1, 2)
    target_points = np.asarray(target, dtype=np.float64).reshape(-1, 2)
    if len(query_points) == 0 or len(target_points) < 2:
        return float("inf")
    starts = target_points[:-1]
    vectors = target_points[1:] - starts
    lengths_squared = np.einsum("ij,ij->i", vectors, vectors)
    maximum = 0.0
    # Bound temporary arrays when a production edge contains thousands of
    # sub-pixel samples. Corner collapse is deliberately a local QA pass.
    for start in range(0, len(query_points), 256):
        selected = query_points[start:start + 256]
        difference = selected[:, None, :] - starts[None, :, :]
        projection = np.einsum("qsi,si->qs", difference, vectors)
        projection = np.divide(
            projection,
            lengths_squared[None, :],
            out=np.zeros_like(projection),
            where=lengths_squared[None, :] > _EPSILON,
        )
        projection = np.clip(projection, 0.0, 1.0)
        residual = difference - projection[:, :, None] * vectors[None, :, :]
        distances_squared = np.einsum("qsi,qsi->qs", residual, residual)
        maximum = max(maximum, float(np.sqrt(np.min(distances_squared, axis=1)).max()))
    return maximum


def _open_polyline_hausdorff(first: np.ndarray, second: np.ndarray) -> float:
    return max(
        _directed_open_polyline_max_distance(first, second),
        _directed_open_polyline_max_distance(second, first),
    )


def _curve_source_hausdorff(curve: np.ndarray, source_arc: np.ndarray) -> float:
    return _open_polyline_hausdorff(_sample_cubic_polyline(curve), source_arc)


def _curves_to_points(
    curves: list[np.ndarray],
    corner_keys: set[tuple[float, float]],
) -> list[dict]:
    """Convert an ordered cubic lap to Photoshop anchor dictionaries.

    Chordal cubics collapse both in-line controls onto their anchors: the
    drawn segment is identical, but the knot reads as a hand-placed straight
    segment instead of a machine 1/3-2/3 parameterization with fake handles.
    """
    chordal = [_cubic_is_chordal(curve) for curve in curves]
    fitted: list[dict] = []
    for index, curve in enumerate(curves):
        previous = curves[index - 1]
        anchor = curve[0]
        left = anchor if chordal[index - 1] else previous[2]
        right = anchor if chordal[index] else curve[1]
        incoming = anchor - left
        outgoing = right - anchor
        denominator = float(np.linalg.norm(incoming) * np.linalg.norm(outgoing))
        if denominator <= _EPSILON:
            kind = "corner"
        else:
            cosine = np.clip(float(np.dot(incoming, outgoing) / denominator), -1.0, 1.0)
            join_angle = degrees(acos(cosine))
            kind = "smooth" if join_angle <= 5.0 else "corner"
        fitted.append({
            "anchor": [float(anchor[0]), float(anchor[1])],
            "left": [float(left[0]), float(left[1])],
            "right": [float(right[0]), float(right[1])],
            "kind": "corner" if _point_key(anchor) in corner_keys else kind,
        })
    return fitted


def _collapse_preserves_source_arc(
    original: np.ndarray,
    candidate: np.ndarray,
    source_arc: np.ndarray,
    max_error_px: float,
) -> tuple[bool, float]:
    """Allow collapse only when the represented geometric locus is unchanged."""
    baseline = _curve_source_hausdorff(original, source_arc)
    collapsed = _curve_source_hausdorff(candidate, source_arc)
    # This is intentionally much tighter than the fit tolerance. Collapsing a
    # handle is a representation cleanup, never an excuse to spend unused fit
    # error. Straight segments have effectively zero degradation here even
    # though their t-parameterization changes substantially.
    degradation_budget = max(1e-5, min(0.02, float(max_error_px) * 0.025))
    safe = (
        np.isfinite(baseline)
        and np.isfinite(collapsed)
        and collapsed <= baseline + degradation_budget
        and collapsed <= max(baseline, float(max_error_px)) + degradation_budget
    )
    return bool(safe), collapsed


def _collapse_true_corner_handles(
    curves: list[np.ndarray],
    source_arcs: list[np.ndarray],
    corner_keys: set[tuple[float, float]],
    max_error_px: float,
) -> None:
    """Emit zero/one-sided handles only at verified source-corner seams.

    Manual production paths commonly collapse a handle where a straight side
    meets a curved side, and collapse both at a straight/straight corner. We
    try those equivalent representations in deterministic order. A proposal
    must preserve the local symmetric Hausdorff error and the whole path must
    remain free of cubic self-intersections.
    """
    if not corner_keys or len(curves) != len(source_arcs):
        return

    # Import lazily so the low-level fitter remains usable without loading the
    # validation module during module initialization.
    from app.vectorize.validate import has_cubic_self_intersection

    try:
        if has_cubic_self_intersection(
            _curves_to_points(curves, corner_keys),
            flatness_px=0.05,
        ):
            return
    except ValueError:
        return
    original_curves = [curve.copy() for curve in curves]

    corner_curve_indices = [
        index
        for index, curve in enumerate(curves)
        if _point_key(curve[0]) in corner_keys
    ]
    for curve_index in corner_curve_indices:
        previous_index = (curve_index - 1) % len(curves)
        anchor = curves[curve_index][0].copy()
        operations = (
            ("both", ((previous_index, 2), (curve_index, 1))),
            ("incoming", ((previous_index, 2),)),
            ("outgoing", ((curve_index, 1),)),
        )
        accepted: list[tuple[int, float, str, dict[int, np.ndarray]]] = []
        for name, controls in operations:
            active_controls = tuple(
                (index, control)
                for index, control in controls
                if float(np.linalg.norm(curves[index][control] - anchor)) > 1e-7
            )
            if not active_controls:
                continue
            proposal = {
                index: curves[index].copy()
                for index, _ in active_controls
            }
            for index, control in active_controls:
                proposal[index][control] = anchor

            changed_indices = sorted({index for index, _ in active_controls})
            total_error = 0.0
            safe = True
            for index in changed_indices:
                preserved, error = _collapse_preserves_source_arc(
                    curves[index],
                    proposal[index],
                    source_arcs[index],
                    max_error_px,
                )
                if not preserved:
                    safe = False
                    break
                total_error += error
            if not safe:
                continue
            accepted.append((len(active_controls), total_error, name, proposal))

        if accepted:
            # Prefer the most compact equivalent knot; geometry breaks ties.
            _, _, _, selected = min(
                accepted,
                key=lambda item: (-item[0], item[1], item[2]),
            )
            for index, curve in selected.items():
                curves[index] = curve

    # One exact whole-path topology check covers every accepted local change.
    # If several individually harmless collapses interact at a near-touching
    # boundary, preserve the original fit rather than searching heuristically.
    try:
        intersects = has_cubic_self_intersection(
            _curves_to_points(curves, corner_keys),
            flatness_px=0.05,
        )
    except ValueError:
        intersects = True
    if intersects:
        curves[:] = original_curves


def _arc_seed_indices(points: np.ndarray, count: int, start_index: int = 0) -> list[int]:
    """Choose unique closed-contour break points at equal arc-length intervals."""
    if count >= len(points):
        return list(range(len(points)))
    rotated = np.vstack((points[start_index:], points[:start_index], points[start_index]))
    cumulative = np.concatenate((
        np.asarray([0.0]),
        np.cumsum(np.linalg.norm(np.diff(rotated, axis=0), axis=1)),
    ))
    total = float(cumulative[-1])
    if total < _EPSILON:
        return [start_index]
    selected: list[int] = []
    for position in range(count):
        target = total * position / count
        rotated_index = min(int(np.searchsorted(cumulative, target, side="left")), len(points) - 1)
        original_index = (start_index + rotated_index) % len(points)
        if original_index not in selected:
            selected.append(original_index)
    return sorted(selected)


def _line_intersection(
    first_point: np.ndarray,
    first_direction: np.ndarray,
    second_point: np.ndarray,
    second_direction: np.ndarray,
) -> np.ndarray | None:
    denominator = _cross_2d(first_direction, second_direction)
    if abs(denominator) < 1e-4:
        return None
    distance = _cross_2d(second_point - first_point, second_direction) / denominator
    return first_point + first_direction * distance


def _consolidate_corner_shoulders(
    source: np.ndarray,
    corner_indices: list[int],
    max_anchor_shift: float = 2.25,
) -> tuple[np.ndarray, list[int]]:
    """Collapse a one-pixel antialiased chamfer into one true Pen-Tool corner."""
    if not corner_indices or len(source) <= 5:
        return source, corner_indices
    edge_lengths = np.linalg.norm(np.roll(source, -1, axis=0) - source, axis=1)
    total_length = float(np.sum(edge_lengths))
    cumulative = np.concatenate((np.asarray([0.0]), np.cumsum(edge_lengths[:-1])))
    shoulder_radius = min(1.35, total_length / 80.0)
    refined: dict[int, np.ndarray] = {}
    for index in corner_indices:
        window = min(5.0, total_length / 14.0)
        near_distance = max(shoulder_radius * 1.6, window * 0.48)
        far_distance = min(window, near_distance * 2.0)
        before_near = _cyclic_arc_sample(source, index, near_distance, -1)
        before_far = _cyclic_arc_sample(source, index, far_distance, -1)
        after_near = _cyclic_arc_sample(source, index, near_distance, 1)
        after_far = _cyclic_arc_sample(source, index, far_distance, 1)
        incoming = _unit(before_near - before_far)
        outgoing = _unit(after_far - after_near)
        intersection = _line_intersection(before_near, incoming, after_near, outgoing)
        if (
            intersection is not None
            and float(np.linalg.norm(intersection - source[index])) <= max_anchor_shift
        ):
            refined[index] = intersection
        else:
            refined[index] = source[index]

    keep = np.ones(len(source), dtype=bool)
    corner_set = set(corner_indices)
    for index in range(len(source)):
        if index in corner_set:
            continue
        for corner_index in corner_indices:
            separation = abs(float(cumulative[index] - cumulative[corner_index]))
            separation = min(separation, total_length - separation)
            if separation <= shoulder_radius:
                keep[index] = False
                break

    consolidated: list[np.ndarray] = []
    consolidated_corners: list[int] = []
    for index, point in enumerate(source):
        if not keep[index]:
            continue
        if index in corner_set:
            consolidated_corners.append(len(consolidated))
            consolidated.append(refined[index])
        else:
            consolidated.append(point)
    return np.asarray(consolidated, dtype=np.float64), consolidated_corners


def _forward_join_tangent(
    preferred: np.ndarray,
    incoming_chord: np.ndarray,
    outgoing_chord: np.ndarray,
) -> np.ndarray:
    """Keep a smooth-knot tangent inside both neighbouring forward cones."""
    incoming = _unit(incoming_chord, preferred)
    outgoing = _unit(outgoing_chord, preferred)
    tangent = _unit(preferred, incoming + outgoing)
    minimum_projection = 1e-5
    if (
        float(np.dot(tangent, incoming)) >= minimum_projection
        and float(np.dot(tangent, outgoing)) >= minimum_projection
    ):
        return tangent

    # The chord bisector is the closest deterministic direction guaranteed to
    # point into both segments.  At an exact hairpin the bisector vanishes; a
    # preferred-side normal then gives zero, rather than negative, progress.
    bisector = incoming + outgoing
    if float(np.linalg.norm(bisector)) > _EPSILON:
        return _unit(bisector)
    normal = np.asarray((-incoming[1], incoming[0]), dtype=np.float64)
    return normal if float(np.dot(normal, tangent)) >= 0.0 else -normal


def _limit_cubic_handle_overlap(curve: np.ndarray, progress_budget: float = 0.95) -> None:
    """Keep the two Photoshop handles ordered along their anchor chord.

    A cubic can be mathematically monotone while its two long handles cross in
    the editor.  Coupling their projected lengths gives the control polygon a
    small gap and matches the compact handle layout of a hand-drawn Pen path.
    """
    start = curve[0]
    end = curve[3]
    chord = end - start
    chord_squared = float(np.dot(chord, chord))
    if chord_squared <= _EPSILON:
        return
    start_handle = curve[1] - start
    end_handle = curve[2] - end
    start_progress = float(np.dot(start_handle, chord) / chord_squared)
    end_progress = float(np.dot(-end_handle, chord) / chord_squared)
    total_progress = start_progress + end_progress
    if (
        start_progress < 0.0
        or end_progress < 0.0
        or total_progress <= progress_budget
    ):
        return
    factor = max(0.0, float(progress_budget)) / total_progress
    curve[1] = start + start_handle * factor
    curve[2] = end + end_handle * factor


def _enforce_cubic_forward_progress(curves: list[np.ndarray]) -> None:
    """Order crossing handles and remove any remaining cubic reversal."""
    for curve in curves:
        _limit_cubic_handle_overlap(curve)
        if _cubic_has_forward_progress(curve):
            continue
        start = curve[0].copy()
        end = curve[3].copy()
        if float(np.linalg.norm(end - start)) <= _EPSILON:
            continue
        start_handle = curve[1] - start
        end_handle = curve[2] - end
        lower = 0.0
        upper = 1.0
        # Scaling about the anchors preserves each tangent (and therefore G1).
        # At factor zero the projected cubic is monotone, so bisection finds
        # the largest safe factor and changes the fitted geometry minimally.
        for _ in range(48):
            factor = (lower + upper) * 0.5
            proposal = curve.copy()
            proposal[1] = start + start_handle * factor
            proposal[2] = end + end_handle * factor
            if _cubic_has_forward_progress(proposal):
                lower = factor
            else:
                upper = factor
        curve[1] = start + start_handle * lower
        curve[2] = end + end_handle * lower


def _suppress_hard_lateral_twists(curves: list[np.ndarray]) -> None:
    """Remove conspicuous S-twists that post-fit handle rotation introduced.

    G1 averaging and curvature fairing rotate handles after the fitter's
    acceptance checks ran, so they can push one control across the endpoint
    chord and certify a twist the fitter never approved. Shrinking only the
    smaller-offset handle preserves each tangent direction (G1 survives) and
    perturbs the fitted geometry minimally; gentle genuine inflections stay
    untouched because only hard twists are suppressed.
    """
    for curve in curves:
        if not _cubic_has_hard_lateral_twist(curve):
            continue
        e1, e2, chord = _cubic_lateral_offsets(curve)
        significance = _twist_significance(chord)
        if abs(e1) <= abs(e2):
            index, anchor, offset = 1, curve[0], e1
        else:
            index, anchor, offset = 2, curve[3], e2
        if abs(offset) <= _EPSILON:
            continue
        factor = min(1.0, significance * 0.9 / abs(offset))
        curve[index] = anchor + (curve[index] - anchor) * factor


def suppress_hard_lateral_twists_in_points(points: list[dict]) -> list[dict]:
    """Point-dict variant of the hard-twist suppression pass.

    Used by candidate-level repair: rejecting every twisted candidate can
    empty the whole candidate pool on furry boundaries, whereas shrinking the
    smaller-offset handle below significance always yields a usable,
    visually untwisted path whose accuracy the raster/arc QA re-measures.
    """
    output = [dict(point) for point in points]
    count = len(output)
    if count < 2:
        return output
    for index, current in enumerate(output):
        following = output[(index + 1) % count]
        curve = np.asarray((
            current["anchor"],
            current["right"],
            following["left"],
            following["anchor"],
        ), dtype=np.float64)
        if not _cubic_has_hard_lateral_twist(curve):
            continue
        _suppress_hard_lateral_twists([curve])
        current["right"] = [float(curve[1][0]), float(curve[1][1])]
        following["left"] = [float(curve[2][0]), float(curve[2][1])]
    return output


def _enforce_smooth_g1(curves: list[np.ndarray], corner_keys: set[tuple[float, float]]) -> None:
    """Make incoming/outgoing handles exactly collinear at every smooth join."""
    for index, previous in enumerate(curves):
        following = curves[(index + 1) % len(curves)]
        anchor = previous[3]
        if _point_key(anchor) in corner_keys:
            continue
        incoming = anchor - previous[2]
        outgoing = following[1] - anchor
        incoming_length = float(np.linalg.norm(incoming))
        outgoing_length = float(np.linalg.norm(outgoing))
        if incoming_length < _EPSILON and outgoing_length < _EPSILON:
            continue
        incoming_direction = _unit(incoming, outgoing)
        outgoing_direction = _unit(outgoing, incoming)
        if float(np.dot(incoming_direction, outgoing_direction)) < 0.0:
            # A reversed handle is unsafe. Preserve the direction of the longer,
            # more strongly constrained side instead of averaging to zero.
            preferred = incoming_direction if incoming_length >= outgoing_length else outgoing_direction
        else:
            preferred = _unit(incoming_direction + outgoing_direction, incoming_direction)
        tangent = _forward_join_tangent(
            preferred,
            anchor - previous[0],
            following[3] - anchor,
        )
        previous[2] = anchor - tangent * incoming_length
        following[0] = anchor
        following[1] = anchor + tangent * outgoing_length


def _cross_2d(first: np.ndarray, second: np.ndarray) -> float:
    return float(first[0] * second[1] - first[1] * second[0])


def _three_point_curvature(first: np.ndarray, middle: np.ndarray, last: np.ndarray) -> float:
    """Unsigned circumcircle curvature for three ordered source samples."""
    first_length = float(np.linalg.norm(middle - first))
    second_length = float(np.linalg.norm(last - middle))
    chord_length = float(np.linalg.norm(last - first))
    denominator = first_length * second_length * chord_length
    if denominator <= _EPSILON:
        return 0.0
    return 2.0 * abs(_cross_2d(middle - first, last - middle)) / denominator


def _one_sided_source_curvature(
    source: np.ndarray,
    index: int,
    distance: float,
    direction: int,
) -> float:
    values: list[float] = []
    for factor in (0.82, 1.0, 1.18):
        step = distance * factor
        near = _cyclic_arc_sample(source, index, step, direction)
        far = _cyclic_arc_sample(source, index, step * 2.0, direction)
        if direction < 0:
            values.append(_three_point_curvature(far, near, source[index]))
        else:
            values.append(_three_point_curvature(source[index], near, far))
    return float(np.median(np.asarray(values, dtype=np.float64)))


def _endpoint_curvature_numerator(
    tangent: np.ndarray,
    opposite_control: np.ndarray,
    anchor: np.ndarray,
) -> float:
    # Cubic endpoint curvature is 2*C/(3*h^2), where h is the local handle
    # length and C is this perpendicular distance term.
    return abs(_cross_2d(tangent, opposite_control - anchor))


def _fair_handle_length(
    current_length: float,
    chord_length: float,
    numerator: float,
    source_curvature: float,
) -> float:
    if current_length <= _EPSILON or chord_length <= _EPSILON or numerator <= 1e-8:
        return current_length
    curvature_floor = 1.0 / max(chord_length * 800.0, 8_000.0)
    if source_curvature <= 2.0 * curvature_floor:
        # The source is measurably straight here. The floor would otherwise
        # produce an enormous "desired" length and actively bow a straight
        # edge toward 0.85x its chord — the opposite of a hand-drawn line.
        return min(current_length, chord_length / 3.0)
    desired = float(np.sqrt((2.0 * numerator / 3.0) / max(source_curvature, curvature_floor)))
    desired = float(np.clip(desired, chord_length * 0.035, chord_length * 0.85))
    fitted_curvature = 2.0 * numerator / (3.0 * current_length**2)
    ratio = fitted_curvature / max(source_curvature, curvature_floor)
    if ratio > 1.65:
        # A curvature spike is the visible "hook" reported at the grip cap.
        # Two relaxation passes are used; 0.55 per pass reaches ~80% of the
        # fair target without sacrificing Schneider's original error bound.
        blend = 0.55
    elif ratio < 0.48:
        blend = 0.42
    else:
        return current_length
    return current_length + (desired - current_length) * blend


def _enforce_smooth_fairness(
    curves: list[np.ndarray],
    corner_keys: set[tuple[float, float]],
    source: np.ndarray,
) -> None:
    """
    Match each smooth cubic side to the source's one-sided curvature.

    G1 alone only makes handles collinear. It can still join a 60 px segment
    to an 8 px handle and concentrate all bending into the last few pixels.
    This pass estimates curvature over physical arc length, chooses the tangent
    from the flatter side at a line-to-arc transition, and balances the two
    handle lengths independently. True corners remain untouched.
    """
    source_indices = {_point_key(point): index for index, point in enumerate(source)}
    source_total_length = float(np.sum(
        np.linalg.norm(np.roll(source, -1, axis=0) - source, axis=1)
    ))
    curvature_window = min(6.0, max(0.35, source_total_length / 40.0))
    for _ in range(2):
        for curve_index, previous in enumerate(curves):
            following = curves[(curve_index + 1) % len(curves)]
            anchor = previous[3]
            key = _point_key(anchor)
            if key in corner_keys or key not in source_indices:
                continue
            source_index = source_indices[key]
            previous_chord = float(np.linalg.norm(anchor - previous[0]))
            following_chord = float(np.linalg.norm(following[3] - anchor))
            minimum_chord = min(previous_chord, following_chord)
            if minimum_chord <= 0.2:
                continue
            window = curvature_window
            backward = _cyclic_arc_sample(source, source_index, window, -1)
            forward = _cyclic_arc_sample(source, source_index, window, 1)
            incoming_direction = _unit(anchor - backward, forward - anchor)
            outgoing_direction = _unit(forward - anchor, anchor - backward)
            previous_source_curvature = _one_sided_source_curvature(
                source, source_index, window, -1
            )
            following_source_curvature = _one_sided_source_curvature(
                source, source_index, window, 1
            )
            smaller = min(previous_source_curvature, following_source_curvature)
            larger = max(previous_source_curvature, following_source_curvature)
            if larger > 1e-7 and smaller / larger < 0.45:
                tangent = (
                    incoming_direction
                    if previous_source_curvature <= following_source_curvature
                    else outgoing_direction
                )
            else:
                tangent = _unit(incoming_direction + outgoing_direction, incoming_direction)
            tangent = _forward_join_tangent(
                tangent,
                anchor - previous[0],
                following[3] - anchor,
            )

            incoming_length = float(np.linalg.norm(anchor - previous[2]))
            outgoing_length = float(np.linalg.norm(following[1] - anchor))
            previous_numerator = _endpoint_curvature_numerator(tangent, previous[1], anchor)
            following_numerator = _endpoint_curvature_numerator(tangent, following[2], anchor)
            incoming_length = _fair_handle_length(
                incoming_length,
                previous_chord,
                previous_numerator,
                previous_source_curvature,
            )
            outgoing_length = _fair_handle_length(
                outgoing_length,
                following_chord,
                following_numerator,
                following_source_curvature,
            )
            previous[2] = anchor - tangent * incoming_length
            following[0] = anchor
            following[1] = anchor + tangent * outgoing_length


def fit_closed_cubics(
    points: np.ndarray,
    corner_threshold_degrees: float = 150.0,
    max_error_px: float = 1.25,
) -> list[dict]:
    """
    Fit a closed contour with editable cubic Bezier segments.

    Smooth contours are first divided into four non-degenerate arc-length runs;
    this avoids fitting a single open cubic whose endpoints are identical.
    Endpoint and recursive-split tangents use multi-point TLS/PCA estimates.
    Sharp corners retain independent handles, while every smooth join is made
    exactly G1-continuous and locally curvature-fair before Photoshop anchor
    conversion.
    """
    anchors = _deduplicate(points)
    if len(anchors) < 3:
        raise ValueError("A closed contour needs at least three distinct anchors")
    corner_flags = detect_corners(anchors, corner_threshold_degrees)
    corner_indices = [index for index, flag in enumerate(corner_flags) if flag]
    anchors, corner_indices = _consolidate_corner_shoulders(anchors, corner_indices)
    corner_keys = {_point_key(anchors[index]) for index in corner_indices}

    # A closed path with no real corners needs several smooth seams. Four spans
    # give circles/ellipses the same compact structure a retoucher normally uses.
    if not corner_indices:
        # Canonicalize the first seam at the top-most (then left-most) sample.
        # OpenCV may enumerate the same loop in either direction and at any
        # starting pixel; a stable geometric seam makes the fit invariant to
        # that arbitrary representation.
        canonical_start = min(
            range(len(anchors)),
            key=lambda index: (float(anchors[index, 1]), float(anchors[index, 0])),
        )
        break_indices = _arc_seed_indices(anchors, min(4, len(anchors)), canonical_start)
    elif len(corner_indices) == 1:
        opposite = _arc_seed_indices(anchors, 2, corner_indices[0])
        break_indices = sorted(set(corner_indices + opposite))
    else:
        break_indices = sorted(corner_indices)

    curves: list[np.ndarray] = []
    for position, start_index in enumerate(break_indices):
        end_index = break_indices[(position + 1) % len(break_indices)]
        if end_index > start_index:
            run = anchors[start_index : end_index + 1]
        else:
            run = np.vstack((anchors[start_index:], anchors[: end_index + 1]))
        if len(run) < 2:
            continue
        left_tangent = (
            _endpoint_tangent(run, True)
            if start_index in corner_indices
            else _closed_tangent(anchors, start_index)
        )
        right_tangent = (
            _endpoint_tangent(run, False)
            if end_index in corner_indices
            else -_closed_tangent(anchors, end_index)
        )
        _fit_open_curve(run, left_tangent, right_tangent, max_error_px**2, curves)

    if not curves:
        raise ValueError("Cubic fitting did not produce a curve")
    _enforce_smooth_g1(curves, corner_keys)
    # A fully smooth loop (circle/ellipse) is already globally constrained by
    # its four canonical seams. Raster one-sided curvature is unreliable at
    # cardinal staircase pixels, so fairness is reserved for mixed
    # corner/smooth product contours where local segment imbalance occurs.
    if corner_indices:
        _enforce_smooth_fairness(curves, corner_keys, anchors)
    _enforce_cubic_forward_progress(curves)
    _suppress_hard_lateral_twists(curves)

    fitted: list[dict] = []
    for index, curve in enumerate(curves):
        previous = curves[index - 1]
        anchor = curve[0]
        is_corner = _point_key(anchor) in corner_keys
        left = previous[2]
        right = curve[1]
        # A straight segment between two Pen-Tool corners is drawn with fully
        # retracted handles by hand. Collapsing a chordal cubic's in-line
        # controls changes only the parameterization, never the drawn line.
        # Smooth seams keep their live handles so G1 editing is preserved.
        if is_corner:
            if _cubic_is_chordal(previous):
                left = anchor
            if _cubic_is_chordal(curve):
                right = anchor
        fitted.append({
            "anchor": [float(anchor[0]), float(anchor[1])],
            "left": [float(left[0]), float(left[1])],
            "right": [float(right[0]), float(right[1])],
            "kind": "corner" if is_corner else "smooth",
        })
    return fitted


def fit_closed_cubics_free(
    points: np.ndarray,
    corner_threshold_degrees: float = 150.0,
    max_error_px: float = 1.25,
) -> list[dict]:
    """Fit a closed contour using Photoshop-style independent handles.

    True corner seams are preserved, but the incoming and outgoing controls
    remain independent. This matches the supplied production paths: most live
    handles are unlinked, while sharp product corners still land on deliberate
    Pen-Tool knots instead of being rounded by a cubic spanning across them.
    """
    anchors = _deduplicate(points)
    if len(anchors) < 3:
        raise ValueError("A closed contour needs at least three distinct anchors")

    corner_flags = detect_corners(anchors, corner_threshold_degrees)
    corner_indices = [index for index, flag in enumerate(corner_flags) if flag]
    # A one-pixel antialiased chamfer needs its apex to travel ~1-1.5px to
    # reach the true Pen-Tool corner; capping the shift at the fit tolerance
    # kept BOTH shoulder anchors and produced a two-anchor cluster at every
    # hard corner. The ordered-arc QA downstream still polices the moved apex.
    anchors, corner_indices = _consolidate_corner_shoulders(
        anchors,
        corner_indices,
        max_anchor_shift=min(1.5, max(0.5, 2.0 * float(max_error_px))),
    )
    corner_keys = {_point_key(anchors[index]) for index in corner_indices}
    if not corner_indices:
        canonical_start = min(
            range(len(anchors)),
            key=lambda index: (float(anchors[index, 1]), float(anchors[index, 0])),
        )
        break_indices = _arc_seed_indices(anchors, min(4, len(anchors)), canonical_start)
    elif len(corner_indices) == 1:
        opposite = _arc_seed_indices(anchors, 2, corner_indices[0])
        break_indices = sorted(set(corner_indices + opposite))
    else:
        break_indices = sorted(corner_indices)

    curves: list[np.ndarray] = []
    source_arcs: list[np.ndarray] = []
    for position, start_index in enumerate(break_indices):
        end_index = break_indices[(position + 1) % len(break_indices)]
        if end_index > start_index:
            run = anchors[start_index : end_index + 1]
        else:
            run = np.vstack((anchors[start_index:], anchors[: end_index + 1]))
        if len(run) >= 2:
            _fit_open_curve_free(run, max_error_px**2, curves, source_arcs)

    if not curves:
        raise ValueError("Free-handle cubic fitting did not produce a curve")
    _collapse_true_corner_handles(
        curves,
        source_arcs,
        corner_keys,
        max_error_px,
    )
    return _curves_to_points(curves, corner_keys)
