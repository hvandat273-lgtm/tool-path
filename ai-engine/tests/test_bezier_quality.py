from __future__ import annotations

import numpy as np

from app.vectorize.bezier_fit import (
    _split_tangent,
    detect_corners,
    fit_closed_cubics,
    fit_closed_cubics_free,
)
from app.vectorize.validate import flatten_cubic_path, has_cubic_self_intersection, sample_cubic_path


def _assert_live_g1_handles(points: list[dict], tolerance: float = 1e-8) -> None:
    for point in points:
        if point["kind"] != "smooth":
            continue
        anchor = np.asarray(point["anchor"], dtype=np.float64)
        incoming = anchor - np.asarray(point["left"], dtype=np.float64)
        outgoing = np.asarray(point["right"], dtype=np.float64) - anchor
        incoming_length = float(np.linalg.norm(incoming))
        outgoing_length = float(np.linalg.norm(outgoing))
        assert incoming_length > 1e-4
        assert outgoing_length > 1e-4
        incoming /= incoming_length
        outgoing /= outgoing_length
        cross = incoming[0] * outgoing[1] - incoming[1] * outgoing[0]
        assert abs(float(cross)) <= tolerance
        assert float(np.dot(incoming, outgoing)) > 1.0 - tolerance


def _circle(center: tuple[float, float], radius: float, samples: int = 360) -> np.ndarray:
    angles = np.linspace(0.0, np.pi * 2.0, samples, endpoint=False)
    return np.column_stack((
        center[0] + radius * np.cos(angles),
        center[1] + radius * np.sin(angles),
    ))


def _line(start: tuple[float, float], end: tuple[float, float], samples: int = 20) -> np.ndarray:
    return np.linspace(start, end, samples, endpoint=False)


def _arc(
    center: tuple[float, float],
    radius: float,
    start_angle: float,
    end_angle: float,
    samples: int = 24,
) -> np.ndarray:
    angles = np.linspace(start_angle, end_angle, samples, endpoint=False)
    return np.column_stack((
        center[0] + radius * np.cos(angles),
        center[1] + radius * np.sin(angles),
    ))


def _rounded_rectangle() -> np.ndarray:
    left, top, right, bottom, radius = 10.0, 20.0, 230.0, 160.0, 30.0
    return np.vstack((
        _line((left + radius, top), (right - radius, top)),
        _arc((right - radius, top + radius), radius, -np.pi / 2.0, 0.0),
        _line((right, top + radius), (right, bottom - radius)),
        _arc((right - radius, bottom - radius), radius, 0.0, np.pi / 2.0),
        _line((right - radius, bottom), (left + radius, bottom)),
        _arc((left + radius, bottom - radius), radius, np.pi / 2.0, np.pi),
        _line((left, bottom - radius), (left, top + radius)),
        _arc((left + radius, top + radius), radius, np.pi, np.pi * 1.5),
    ))


def _cubic_samples(controls: np.ndarray, samples: int = 80) -> np.ndarray:
    parameter = np.linspace(0.0, 1.0, samples, endpoint=False)
    inverse = 1.0 - parameter
    return (
        inverse[:, None] ** 3 * controls[0]
        + 3.0 * inverse[:, None] ** 2 * parameter[:, None] * controls[1]
        + 3.0 * inverse[:, None] * parameter[:, None] ** 2 * controls[2]
        + parameter[:, None] ** 3 * controls[3]
    )


def _handle_lengths(point: dict) -> tuple[float, float]:
    anchor = np.asarray(point["anchor"], dtype=np.float64)
    return (
        float(np.linalg.norm(np.asarray(point["left"], dtype=np.float64) - anchor)),
        float(np.linalg.norm(np.asarray(point["right"], dtype=np.float64) - anchor)),
    )


def test_circle_uses_four_live_g1_cubics_with_subpixel_radial_error() -> None:
    source = _circle((100.0, 100.0), 80.0)

    fitted = fit_closed_cubics(source, max_error_px=0.35)

    assert len(fitted) == 4
    assert all(point["kind"] == "smooth" for point in fitted)
    _assert_live_g1_handles(fitted)
    assert not has_cubic_self_intersection(fitted, samples_per_segment=64)
    sampled = np.asarray(sample_cubic_path(fitted, samples_per_segment=128))
    radial_error = np.abs(np.linalg.norm(sampled - np.asarray([100.0, 100.0]), axis=1) - 80.0)
    assert float(np.max(radial_error)) < 0.2


def test_smooth_closed_fit_is_invariant_to_contour_enumeration_direction() -> None:
    source = _circle((120.0, 90.0), 55.0)

    clockwise = fit_closed_cubics(source, max_error_px=0.4)
    counter_clockwise = fit_closed_cubics(source[::-1].copy(), max_error_px=0.4)

    assert len(clockwise) == len(counter_clockwise) == 4
    _assert_live_g1_handles(clockwise)
    _assert_live_g1_handles(counter_clockwise)


def test_split_tangent_is_stable_under_asymmetric_sampling_density() -> None:
    x = np.asarray((
        -4.0, -3.0, -2.0, -1.0, -0.5,
        -0.4, -0.3, -0.2, -0.1, 0.0,
        0.5, 1.0, 2.0, 3.0, 4.0,
    ))
    source = np.column_stack((x, 0.08 * x**2))

    tangent = _split_tangent(source, 9)
    angle = float(np.degrees(np.arctan2(tangent[1], tangent[0])))

    assert tangent[0] > 0.0
    assert abs(angle) < 1.0


def test_free_handles_recover_an_unlinked_manual_shape_with_fewer_anchors() -> None:
    manual = [
        {"anchor": [0.0, 0.0], "left": [-10.0, 10.0], "right": [15.0, -5.0], "kind": "corner"},
        {"anchor": [40.0, 10.0], "left": [25.0, 20.0], "right": [50.0, 0.0], "kind": "corner"},
        {"anchor": [35.0, 45.0], "left": [55.0, 35.0], "right": [20.0, 55.0], "kind": "corner"},
        {"anchor": [-5.0, 30.0], "left": [10.0, 45.0], "right": [-15.0, 15.0], "kind": "corner"},
    ]
    source = np.asarray(sample_cubic_path(manual, samples_per_segment=64), dtype=np.float64)[:-1]

    tangent_locked = fit_closed_cubics(source, corner_threshold_degrees=96.0, max_error_px=1.0)
    free_handles = fit_closed_cubics_free(source, corner_threshold_degrees=96.0, max_error_px=1.0)

    assert len(free_handles) == 4
    assert len(free_handles) < len(tangent_locked)
    assert any(point["kind"] == "corner" for point in free_handles)
    assert not has_cubic_self_intersection(free_handles, samples_per_segment=64)


def test_free_fit_collapses_both_handles_at_true_straight_corner_seams() -> None:
    source = np.asarray(((20.0, 20.0), (180.0, 20.0), (180.0, 120.0), (20.0, 120.0)))

    assert all(detect_corners(source, threshold_degrees=96.0))
    fitted = fit_closed_cubics_free(
        source,
        corner_threshold_degrees=96.0,
        max_error_px=0.1,
    )

    assert len(fitted) == 4
    assert all(point["kind"] == "corner" for point in fitted)
    assert all(max(_handle_lengths(point)) <= 1e-8 for point in fitted)
    assert not has_cubic_self_intersection(fitted, flatness_px=0.03)


def test_free_fit_emits_one_sided_handles_where_a_curve_meets_a_line() -> None:
    # A shallow curved cap joins three exact straight sides. The two cap seams
    # are real corners; only the handle on the straight side is geometrically
    # redundant and may be collapsed.
    cap = _cubic_samples(np.asarray((
        (0.0, 0.0),
        (25.0, 20.0),
        (75.0, 20.0),
        (100.0, 0.0),
    )))
    source = np.vstack((
        cap,
        _line((100.0, 0.0), (100.0, 80.0), 30),
        _line((100.0, 80.0), (0.0, 80.0), 30),
        _line((0.0, 80.0), (0.0, 0.0), 30),
    ))

    fitted = fit_closed_cubics_free(
        source,
        corner_threshold_degrees=96.0,
        max_error_px=0.08,
    )
    left_cap = min(fitted, key=lambda point: np.linalg.norm(np.asarray(point["anchor"]) - (0.0, 0.0)))
    right_cap = min(fitted, key=lambda point: np.linalg.norm(np.asarray(point["anchor"]) - (100.0, 0.0)))
    left_incoming, left_outgoing = _handle_lengths(left_cap)
    right_incoming, right_outgoing = _handle_lengths(right_cap)

    assert left_incoming <= 1e-8
    assert left_outgoing > 1.0
    assert right_incoming > 1.0
    assert right_outgoing <= 1e-8
    assert not has_cubic_self_intersection(fitted, flatness_px=0.03)


def test_free_fit_never_collapses_handles_on_a_smooth_loop() -> None:
    source = _circle((100.0, 100.0), 80.0)

    assert not any(detect_corners(source, threshold_degrees=96.0))
    fitted = fit_closed_cubics_free(
        source,
        corner_threshold_degrees=96.0,
        max_error_px=0.2,
    )

    assert all(min(_handle_lengths(point)) > 1e-4 for point in fitted)
    assert not has_cubic_self_intersection(fitted, flatness_px=0.03)


def test_rounded_rectangle_remains_curved_instead_of_becoming_a_corner_polygon() -> None:
    source = _rounded_rectangle()

    assert not any(detect_corners(source, threshold_degrees=150.0))
    fitted = fit_closed_cubics(source, max_error_px=0.5)

    assert 8 <= len(fitted) <= 20
    assert all(point["kind"] == "smooth" for point in fitted)
    _assert_live_g1_handles(fitted)
    assert not has_cubic_self_intersection(fitted, samples_per_segment=64)


def test_true_rectangle_corners_stay_independent_and_compact() -> None:
    source = np.asarray(((20.0, 20.0), (180.0, 20.0), (180.0, 120.0), (20.0, 120.0)))

    fitted = fit_closed_cubics(source, max_error_px=0.25)

    assert len(fitted) == 4
    assert all(point["kind"] == "corner" for point in fitted)
    assert not has_cubic_self_intersection(fitted, samples_per_segment=32)


def test_adaptive_flattening_keeps_straight_cubics_compact() -> None:
    square = [
        {"anchor": [0.0, 0.0], "left": [0.0, 0.0], "right": [3.0, 0.0], "kind": "corner"},
        {"anchor": [10.0, 0.0], "left": [7.0, 0.0], "right": [10.0, 3.0], "kind": "corner"},
        {"anchor": [10.0, 10.0], "left": [10.0, 7.0], "right": [7.0, 10.0], "kind": "corner"},
        {"anchor": [0.0, 10.0], "left": [3.0, 10.0], "right": [0.0, 7.0], "kind": "corner"},
    ]

    flattened = flatten_cubic_path(square, flatness_px=0.01)

    assert flattened == [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]


def test_adaptive_flattening_detects_collinear_control_backtracking() -> None:
    path = [
        {"anchor": [0.0, 0.0], "left": [0.0, 0.0], "right": [30.0, 0.0], "kind": "smooth"},
        {"anchor": [10.0, 0.0], "left": [-20.0, 0.0], "right": [10.0, 1.0], "kind": "smooth"},
        {"anchor": [0.0, 1.0], "left": [0.0, 1.0], "right": [0.0, 0.0], "kind": "smooth"},
    ]

    flattened = flatten_cubic_path(path, flatness_px=0.05)

    assert len(flattened) > len(path)
    first_segment_x = [point[0] for point in flattened[:5]]
    assert any(following < current for current, following in zip(first_segment_x, first_segment_x[1:]))


def test_adaptive_circle_flattening_respects_subpixel_radial_error() -> None:
    radius = 100.0
    handle = radius * 4.0 * (np.sqrt(2.0) - 1.0) / 3.0
    path = [
        {"anchor": [0.0, -radius], "left": [-handle, -radius], "right": [handle, -radius], "kind": "smooth"},
        {"anchor": [radius, 0.0], "left": [radius, -handle], "right": [radius, handle], "kind": "smooth"},
        {"anchor": [0.0, radius], "left": [handle, radius], "right": [-handle, radius], "kind": "smooth"},
        {"anchor": [-radius, 0.0], "left": [-radius, handle], "right": [-radius, -handle], "kind": "smooth"},
    ]

    flattened = np.asarray(flatten_cubic_path(path, flatness_px=0.04), dtype=np.float64)
    radial_error = np.abs(np.linalg.norm(flattened, axis=1) - radius)

    assert len(flattened) > 64
    assert float(np.max(radial_error)) < 0.04
