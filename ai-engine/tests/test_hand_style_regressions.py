"""Regressions locking the hand-drawn Pen-Tool style of fitted paths.

Calibrated against the four Japanese client production paths in
``datasets/ground-truth/jp-client-samples``: no fabricated S-twists, straight
segments drawn with retracted handles, no anchor clusters a retoucher would
never click, and genuine inflections still allowed one S-shaped segment.
"""
from __future__ import annotations

import cv2
import numpy as np

from app.schemas import Bounds, ImagePayload, VectorizeRequest
from app.vectorize.bezier_fit import (
    _cubic_lateral_offsets,
    _twist_significance,
    fit_closed_cubics,
    fit_closed_cubics_free,
    has_cubic_lateral_twist,
)
from app.vectorize.contours import remove_contour_spurs, simplify_contour
from app.vectorize.validate import has_self_intersection, sample_cubic_path
from app.vectorize.vectorize import (
    CubicFitCandidate,
    _merge_short_cubic_spans,
    vectorize_mask,
)


def _segment_soft_twists(points: list[dict]) -> list[tuple[float, float, float]]:
    """(e1, e2, chord) for every S segment beyond the noise significance."""
    twists = []
    for index, current in enumerate(points):
        following = points[(index + 1) % len(points)]
        curve = np.asarray((
            current["anchor"],
            current["right"],
            following["left"],
            following["anchor"],
        ), dtype=np.float64)
        e1, e2, chord = _cubic_lateral_offsets(curve)
        significance = _twist_significance(chord)
        if e1 * e2 < 0 and abs(e1) > significance and abs(e2) > significance:
            twists.append((e1, e2, chord))
    return twists


def _segment_chords(points: list[dict]) -> np.ndarray:
    anchors = np.asarray([point["anchor"] for point in points], dtype=np.float64)
    return np.linalg.norm(np.roll(anchors, -1, axis=0) - anchors, axis=1)


def _zero_handle_sides(points: list[dict]) -> int:
    count = 0
    for point in points:
        anchor = np.asarray(point["anchor"], dtype=np.float64)
        for side in ("left", "right"):
            if float(np.linalg.norm(np.asarray(point[side]) - anchor)) <= 1e-6:
                count += 1
    return count


def _noisy_rotated_rectangle(seed: int = 7) -> np.ndarray:
    """Marching-squares-like jitter on the boundary of a rotated rectangle."""
    rng = np.random.default_rng(seed)
    corners = np.asarray([(0.0, 0.0), (220.0, 80.0), (190.0, 160.0), (-30.0, 80.0)])
    points = []
    for index in range(4):
        a = corners[index]
        b = corners[(index + 1) % 4]
        length = float(np.linalg.norm(b - a))
        ts = np.linspace(0.0, 1.0, int(length), endpoint=False)
        segment = a + ts[:, None] * (b - a)
        normal = np.asarray([-(b - a)[1], (b - a)[0]]) / length
        segment = segment + normal * rng.uniform(-0.35, 0.35, size=len(segment))[:, None]
        points.append(segment)
    return np.vstack(points) + 200.0


def test_noisy_straight_edges_do_not_grow_fabricated_s_twists() -> None:
    contour = _noisy_rotated_rectangle()
    for fitter in (fit_closed_cubics, fit_closed_cubics_free):
        fitted = fitter(contour, corner_threshold_degrees=96.0, max_error_px=0.6)
        # No conspicuous machine S anywhere on a shape that is four straight
        # sides plus sub-half-pixel noise.
        assert not has_cubic_lateral_twist(fitted)
        # Any surviving gentle S must stay inside the noise envelope.
        for e1, e2, _chord in _segment_soft_twists(fitted):
            assert max(abs(e1), abs(e2)) < 1.0


def test_noisy_straight_edges_are_drawn_with_retoucher_economy() -> None:
    contour = _noisy_rotated_rectangle()
    fitted = fit_closed_cubics_free(contour, corner_threshold_degrees=96.0, max_error_px=0.6)
    # A retoucher draws this with about four corner anchors and retracted
    # handles; allow a small margin but forbid the historical anchor spam.
    assert len(fitted) <= 10
    assert _zero_handle_sides(fitted) >= len(fitted)


def test_straight_chord_segments_emit_zero_handles() -> None:
    # An exactly straight-sided polygon must not receive fake 1/3-chord
    # in-line handles: hand paths retract them fully on straight segments.
    square = np.asarray([
        (10.0 + x, 10.0) for x in np.linspace(0.0, 100.0, 26)
    ] + [
        (110.0, 10.0 + y) for y in np.linspace(4.0, 100.0, 25)
    ] + [
        (110.0 - x, 110.0) for x in np.linspace(4.0, 100.0, 25)
    ] + [
        (10.0, 110.0 - y) for y in np.linspace(4.0, 96.0, 24)
    ])
    fitted = fit_closed_cubics_free(square, corner_threshold_degrees=96.0, max_error_px=0.35)
    assert len(fitted) == 4
    for point in fitted:
        assert point["kind"] == "corner"
        assert point["left"] == point["anchor"]
        assert point["right"] == point["anchor"]


def test_genuine_inflection_still_fits_one_s_segment() -> None:
    # A smooth wave whose boundary really crosses its chord must remain
    # representable by S cubics (the manual paths contain such segments)
    # instead of being split into many chord pieces.
    manual = [
        {"anchor": [0.0, 0.0], "left": [-10.0, 10.0], "right": [15.0, -5.0], "kind": "corner"},
        {"anchor": [40.0, 10.0], "left": [25.0, 20.0], "right": [50.0, 0.0], "kind": "corner"},
        {"anchor": [35.0, 45.0], "left": [55.0, 35.0], "right": [20.0, 55.0], "kind": "corner"},
        {"anchor": [-5.0, 30.0], "left": [10.0, 45.0], "right": [-15.0, 15.0], "kind": "corner"},
    ]
    source = np.asarray(sample_cubic_path(manual, samples_per_segment=64), dtype=np.float64)[:-1]
    fitted = fit_closed_cubics_free(source, corner_threshold_degrees=96.0, max_error_px=1.0)
    assert len(fitted) == 4
    assert len(_segment_soft_twists(fitted)) >= 1


def test_remove_contour_spurs_makes_retraced_pixel_loops_simple() -> None:
    # cv2.findContours walks a one-pixel appendage out and back; before the
    # cleanup no sub-pixel epsilon could simplify this loop without
    # self-intersection, aborting whole jp-client-exact documents.
    loop = np.asarray([
        (0.0, 0.0), (1.0, 0.0), (2.0, 0.0),
        (2.0, -1.0), (2.0, -2.0),  # spur tip
        (2.0, -1.0), (2.0, 0.0),  # retrace
        (3.0, 0.0), (4.0, 0.0),
        (4.0, 4.0), (0.0, 4.0),
    ])
    cleaned = remove_contour_spurs(loop)
    assert len(cleaned) == 7
    assert not has_self_intersection([tuple(map(float, point)) for point in cleaned])
    simplified = simplify_contour(cleaned, 0.05)
    assert not has_self_intersection([tuple(map(float, point)) for point in simplified])


def _subdivide_first_segment(points: list[dict], parameter: float) -> list[dict]:
    """De Casteljau split of segment 0 introducing one extra anchor."""
    current = points[0]
    following = points[1]
    p0 = np.asarray(current["anchor"])
    p1 = np.asarray(current["right"])
    p2 = np.asarray(following["left"])
    p3 = np.asarray(following["anchor"])
    t = parameter
    p01 = p0 + (p1 - p0) * t
    p12 = p1 + (p2 - p1) * t
    p23 = p2 + (p3 - p2) * t
    p012 = p01 + (p12 - p01) * t
    p123 = p12 + (p23 - p12) * t
    split = p012 + (p123 - p012) * t
    inserted = {
        "anchor": split.tolist(),
        "left": p012.tolist(),
        "right": p123.tolist(),
        "kind": "smooth",
    }
    first = {**current, "right": p01.tolist()}
    second = {**following, "left": p23.tolist()}
    return [first, inserted, second, *points[2:]]


def test_merge_pass_removes_anchors_a_retoucher_would_never_click() -> None:
    radius = 40.0
    centre = np.asarray([64.0, 64.0])
    handle = radius * (4.0 * (np.sqrt(2.0) - 1.0) / 3.0)
    quarter_angles = np.arange(4, dtype=np.float64) * (np.pi / 2.0)
    circle: list[dict] = []
    for angle in quarter_angles:
        anchor = centre + radius * np.asarray([np.cos(angle), np.sin(angle)])
        tangent = np.asarray([-np.sin(angle), np.cos(angle)])
        circle.append({
            "anchor": anchor.tolist(),
            "left": (anchor - tangent * handle).tolist(),
            "right": (anchor + tangent * handle).tolist(),
            "kind": "smooth",
        })
    # Insert an anchor ~1.2 px after the first one (t ~ 0.02 of a quarter arc).
    dense = _subdivide_first_segment(circle, 0.02)
    chords = _segment_chords(dense)
    assert float(chords.min()) < 1.5

    angles = np.linspace(0.0, 2.0 * np.pi, 1441, endpoint=False)
    reference = centre + radius * np.column_stack((np.cos(angles), np.sin(angles)))
    sampled = np.asarray(sample_cubic_path(dense, samples_per_segment=64), dtype=np.float64)
    candidate = CubicFitCandidate(
        points=dense,
        sampled=sampled,
        handle_factor=1.0,
        raster_p95=0.1,
        continuous_p95=0.1,
        continuous_p99=0.1,
        hausdorff=0.2,
        segment_p95=0.1,
        segment_hausdorff=0.2,
    )
    merged = _merge_short_cubic_spans(
        candidate,
        reference,
        segment_p95_limit=0.30,
        segment_hausdorff_limit=0.45,
    )
    assert merged.anchor_count == 4
    assert float(_segment_chords(merged.points).min()) > 1.5
    assert merged.segment_p95 <= 0.30
    assert merged.segment_hausdorff <= 0.45


def _image_payload(width: int, height: int) -> ImagePayload:
    return ImagePayload(
        width=width,
        height=height,
        originalWidth=width,
        originalHeight=height,
        sourceBounds=Bounds(left=0, top=0, width=width, height=height),
        pyramidLevel=0,
        channels=3,
        componentSize=8,
        encoding="base64-raw-chunky",
        data="AA==",
    )


def test_jp_client_exact_soft_alpha_result_reads_as_hand_drawn() -> None:
    # Rounded-rectangle product silhouette rendered as a supersampled soft
    # alpha: the profile output must satisfy the hand-style fingerprint —
    # no conspicuous twists, no anchor clusters, retracted handles on the
    # straight sides — while meeting the exact-geometry gates.
    height = width = 192
    supersample = 8
    yy, xx = np.mgrid[: height * supersample, : width * supersample]
    x = (xx + 0.5) / supersample
    y = (yy + 0.5) / supersample
    left, right, top, bottom, corner = 36.0, 156.0, 48.0, 144.0, 26.0
    inner_x = np.clip(x, left + corner, right - corner)
    inner_y = np.clip(y, top + corner, bottom - corner)
    inside = (np.hypot(x - inner_x, y - inner_y) <= corner) & (x >= left) & (x <= right) & (y >= top) & (y <= bottom)
    alpha = inside.reshape(height, supersample, width, supersample).mean(axis=(1, 3)).astype(np.float32)
    mask = np.where(alpha >= 0.5, 255, 0).astype(np.uint8)

    result = vectorize_mask(
        mask,
        _image_payload(width, height),
        VectorizeRequest(
            offsetPx=0,
            anchorDensity="normal",
            accuracy="maximum",
            keepHoles=True,
            minComponentArea=4,
            pathProfile="jp-client-exact",
        ),
        "hand-style-rounded-rect",
        model_name="birefnet-hr",
        segmentation_confidence=0.99,
        alpha=alpha,
    )

    assert result["quality"]["meetsExactGeometry"] is True
    points = result["paths"][0]["points"]
    assert len(points) <= 24
    assert not has_cubic_lateral_twist(points)
    assert not _segment_soft_twists(points)
    chords = _segment_chords(points)
    assert float(chords.min()) >= 1.5
    # The four straight sides must contribute retracted handle sides.
    assert _zero_handle_sides(points) >= 4


def test_binary_mask_rectangle_stays_a_clean_four_corner_path() -> None:
    mask = np.zeros((200, 200), np.uint8)
    cv2.rectangle(mask, (40, 60), (160, 140), 255, -1)

    result = vectorize_mask(
        mask,
        _image_payload(200, 200),
        VectorizeRequest(
            offsetPx=0,
            anchorDensity="normal",
            accuracy="maximum",
            keepHoles=True,
            minComponentArea=4,
        ),
        "hand-style-rectangle",
    )

    points = result["paths"][0]["points"]
    assert len(points) == 4
    assert all(point["kind"] == "corner" for point in points)
    assert all(point["left"] == point["anchor"] and point["right"] == point["anchor"] for point in points)
    assert not has_cubic_lateral_twist(points)
