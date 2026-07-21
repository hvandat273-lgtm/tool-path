from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.schemas import Bounds, ImagePayload, VectorizeRequest
from app.vectorize.bezier_fit import (
    _cubic_has_forward_progress,
    _enforce_cubic_forward_progress,
    detect_corners,
    fit_closed_cubics,
    has_cubic_backtracking,
    has_cubic_handle_overlap,
)
from app.vectorize.validate import has_cubic_self_intersection, sample_cubic_path
from app.vectorize.vectorize import (
    CubicFitCandidate,
    PathCandidate,
    VectorizationError,
    _clamp_path_to_canvas,
    _continuous_quality_band,
    _continuous_pair_metrics,
    _directed_polyline_distances,
    _enforce_photoshop_2022_anchor_limit,
    _geometry_accuracy_frontier,
    _locally_refine_cubic_candidate,
    _rasterize,
    _rasterize_references,
    _repair_compound_topology,
    _select_accuracy_first,
    _select_topology_safe_replacements,
    _segment_correspondence_metrics,
    _topology_safe_fit,
    _topology_signature,
    vectorize_mask,
)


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


def _metric_candidate(
    anchors: int,
    metrics: tuple[float, float, float, float, float],
) -> CubicFitCandidate:
    point = {
        "anchor": [0.0, 0.0],
        "left": [0.0, 0.0],
        "right": [0.0, 0.0],
        "kind": "corner",
    }
    return CubicFitCandidate(
        points=[dict(point) for _ in range(anchors)],
        sampled=np.zeros((anchors, 2), dtype=np.float64),
        handle_factor=1.0,
        raster_p95=metrics[0],
        continuous_p95=metrics[0],
        continuous_p99=metrics[1],
        hausdorff=metrics[2],
        segment_p95=metrics[3],
        segment_hausdorff=metrics[4],
    )


def test_jp_accuracy_frontier_uses_all_geometry_metrics_not_anchor_count() -> None:
    limits = (0.30, 0.45, 0.60, 0.30, 0.45)
    sparse_low_p95_bad_tails = _metric_candidate(4, (0.10, 0.44, 0.59, 0.29, 0.44))
    dense_balanced = _metric_candidate(20, (0.20, 0.25, 0.30, 0.20, 0.25))
    cheaper_but_dominated = _metric_candidate(3, (0.25, 0.40, 0.55, 0.28, 0.42))

    frontier = _geometry_accuracy_frontier(
        [sparse_low_p95_bad_tails, dense_balanced, cheaper_but_dominated],
        limits,
    )

    assert any(item is sparse_low_p95_bad_tails for item in frontier)
    assert any(item is dense_balanced for item in frontier)
    assert all(item is not cheaper_but_dominated for item in frontier)
    assert _select_accuracy_first(frontier, limits) is dense_balanced


def test_continuous_quality_band_cannot_be_empty_when_metric_bests_disagree() -> None:
    candidates = [
        _metric_candidate(10, (0.10, 4.0, 4.0, 0.0, 0.0)),
        _metric_candidate(11, (1.8, 0.10, 4.0, 0.0, 0.0)),
        _metric_candidate(12, (1.8, 4.0, 0.10, 0.0, 0.0)),
    ]

    band = _continuous_quality_band(candidates, practical_limit=2.0)

    assert band
    assert all(item in candidates for item in band)


def test_jp_client_exact_rejects_downsampled_analysis() -> None:
    width = height = 64
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(mask, (32, 32), 20, 255, -1)
    image = ImagePayload(
        width=width,
        height=height,
        originalWidth=width * 2,
        originalHeight=height * 2,
        sourceBounds=Bounds(left=0, top=0, width=width, height=height),
        pyramidLevel=1,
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
        pathProfile="jp-client-exact",
    )

    with pytest.raises(VectorizationError, match="native-resolution"):
        vectorize_mask(mask, image, options, "downsampled", alpha=mask.astype(np.float32) / 255.0)


def test_segment_correspondence_rejects_a_chord_that_shortcuts_its_source_arc() -> None:
    centre = np.asarray([64.0, 64.0])
    radius = 40.0
    angles = np.linspace(0.0, 2.0 * np.pi, 721, endpoint=False)
    reference = centre + radius * np.column_stack((np.cos(angles), np.sin(angles)))
    quarter_angles = np.arange(4, dtype=np.float64) * (np.pi / 2.0)
    anchors = centre + radius * np.column_stack((np.cos(quarter_angles), np.sin(quarter_angles)))

    shortcut = [
        {
            "anchor": anchor.tolist(),
            "left": anchor.tolist(),
            "right": anchor.tolist(),
            "kind": "corner",
        }
        for anchor in anchors
    ]
    shortcut_p95, shortcut_maximum = _segment_correspondence_metrics(shortcut, reference)
    repeated_shortcut_metrics = [
        _segment_correspondence_metrics(shortcut, reference)
        for _ in range(5)
    ]

    handle = radius * (4.0 * (np.sqrt(2.0) - 1.0) / 3.0)
    circle: list[dict] = []
    for angle, anchor in zip(quarter_angles, anchors, strict=True):
        tangent = np.asarray([-np.sin(angle), np.cos(angle)])
        circle.append({
            "anchor": anchor.tolist(),
            "left": (anchor - tangent * handle).tolist(),
            "right": (anchor + tangent * handle).tolist(),
            "kind": "smooth",
        })
    circle_p95, circle_maximum = _segment_correspondence_metrics(circle, reference)

    # The reference has 721 samples, so its four nearest cardinal points are
    # slightly asymmetric; the correct cubic still stays far below one pixel.
    assert circle_p95 < 0.25
    assert circle_maximum < 0.35
    assert shortcut_p95 > 8.0
    assert shortcut_maximum > 10.0
    assert all(
        np.allclose(metrics, (shortcut_p95, shortcut_maximum), atol=0.0, rtol=0.0)
        for metrics in repeated_shortcut_metrics
    )


def test_local_refinement_repairs_only_bad_cubic_spans() -> None:
    centre = np.asarray([64.0, 64.0])
    radius = 40.0
    angles = np.linspace(0.0, 2.0 * np.pi, 721, endpoint=False)
    reference = centre + radius * np.column_stack((np.cos(angles), np.sin(angles)))
    quarter_angles = np.arange(4, dtype=np.float64) * (np.pi / 2.0)
    anchors = centre + radius * np.column_stack((np.cos(quarter_angles), np.sin(quarter_angles)))
    shortcut = [
        {
            "anchor": anchor.tolist(),
            "left": anchor.tolist(),
            "right": anchor.tolist(),
            "kind": "corner",
        }
        for anchor in anchors
    ]
    sampled = np.asarray(sample_cubic_path(shortcut, samples_per_segment=64))
    candidate = CubicFitCandidate(
        points=shortcut,
        sampled=sampled,
        handle_factor=1.0,
        raster_p95=10.0,
        continuous_p95=10.0,
        continuous_p99=12.0,
        hausdorff=12.0,
        segment_p95=10.0,
        segment_hausdorff=12.0,
    )

    repaired = _locally_refine_cubic_candidate(
        candidate,
        reference,
        segment_p95_limit=0.75,
        segment_hausdorff_limit=1.25,
        base_error=0.1,
    )

    assert repaired is not None
    assert repaired.anchor_count <= 8
    assert repaired.segment_p95 <= 0.75
    assert repaired.segment_hausdorff <= 1.25
    assert all(
        point["left"] != point["anchor"] or point["right"] != point["anchor"]
        for point in repaired.points
    )


def _straight_cubic(start: tuple[float, float], end: tuple[float, float]) -> np.ndarray:
    first = np.asarray(start, dtype=np.float64)
    last = np.asarray(end, dtype=np.float64)
    delta = last - first
    return np.asarray((first, first + delta / 3.0, first + delta * 2.0 / 3.0, last))


def test_local_replacement_backtracks_when_most_accurate_combination_intersects() -> None:
    # The nominally best top span bows through the opposite side of the square.
    # Its local score alone cannot reveal the whole-path intersection.
    crossing_top = np.asarray((
        (0.0, 0.0),
        (0.0, 20.0),
        (10.0, 20.0),
        (10.0, 0.0),
    ))
    safe_top = _straight_cubic((0.0, 0.0), (10.0, 0.0))
    right = _straight_cubic((10.0, 0.0), (10.0, 10.0))
    bottom = _straight_cubic((10.0, 10.0), (0.0, 10.0))
    left = _straight_cubic((0.0, 10.0), (0.0, 0.0))
    choices = [
        [(1, 0.1, 0.1, [crossing_top]), (1, 0.2, 0.2, [safe_top])],
        [(1, 0.1, 0.1, [right])],
        [(1, 0.1, 0.1, [bottom])],
        [(1, 0.1, 0.1, [left])],
    ]

    selected_runs = [
        _select_topology_safe_replacements(
            choices,
            segment_p95_limit=1.0,
            segment_hausdorff_limit=1.0,
            max_curves=4,
        )
        for _ in range(3)
    ]

    assert all(selected is not None for selected in selected_runs)
    selected = selected_runs[0]
    assert selected is not None
    assert np.array_equal(selected[0], safe_top)
    assert not has_cubic_self_intersection(
        [
            {
                "anchor": curve[0].tolist(),
                "left": selected[index - 1][2].tolist(),
                "right": curve[1].tolist(),
                "kind": "smooth",
            }
            for index, curve in enumerate(selected)
        ],
        flatness_px=0.08,
    )
    assert all(
        all(np.array_equal(first, repeated) for first, repeated in zip(selected, run, strict=True))
        for run in selected_runs[1:]
        if run is not None
    )


def test_local_replacement_prefers_sparse_gate_passing_spans_and_respects_host_cap() -> None:
    # Every offered choice has already passed the ordered-arc hard gates, so
    # — like the supplied manual paths — the sparser span wins and geometry
    # only settles ties between equal anchor counts.
    split_top = [
        _straight_cubic((0.0, 0.0), (5.0, 0.0)),
        _straight_cubic((5.0, 0.0), (10.0, 0.0)),
    ]
    compact_top = _straight_cubic((0.0, 0.0), (10.0, 0.0))
    compact_top_worse = _straight_cubic((0.0, 0.0), (10.0, 0.0)) + np.asarray((0.0, 1e-6))
    right = _straight_cubic((10.0, 0.0), (10.0, 10.0))
    bottom = _straight_cubic((10.0, 10.0), (0.0, 10.0))
    left = _straight_cubic((0.0, 10.0), (0.0, 0.0))

    choices = [
        [
            (2, 0.1, 0.1, split_top),
            (1, 0.6, 0.6, [compact_top_worse]),
            (1, 0.2, 0.2, [compact_top]),
        ],
        [(1, 0.1, 0.1, [right])],
        [(1, 0.1, 0.1, [bottom])],
        [(1, 0.1, 0.1, [left])],
    ]
    generous_cap = _select_topology_safe_replacements(
        choices,
        segment_p95_limit=1.0,
        segment_hausdorff_limit=1.0,
        max_curves=5,
    )
    host_limited = _select_topology_safe_replacements(
        choices,
        segment_p95_limit=1.0,
        segment_hausdorff_limit=1.0,
        max_curves=4,
    )

    assert generous_cap is not None
    assert len(generous_cap) == 4
    assert np.array_equal(generous_cap[0], compact_top)
    assert host_limited is not None
    assert len(host_limited) == 4
    assert np.array_equal(host_limited[0], compact_top)


def test_continuous_metrics_are_invariant_to_nonuniform_polyline_densification() -> None:
    reference = np.asarray(((0.0, 0.0), (100.0, 0.0), (100.0, 40.0), (0.0, 40.0)))
    # Only a short part of the top edge is four pixels away. Densifying that
    # exact same straight segment must not let it dominate the percentile.
    sparse_candidate = np.asarray((
        (0.0, 4.0),
        (10.0, 4.0),
        (11.0, 0.0),
        (100.0, 0.0),
        (100.0, 40.0),
        (0.0, 40.0),
    ))
    dense_top = np.column_stack((np.linspace(0.0, 10.0, 501), np.full(501, 4.0)))
    dense_candidate = np.vstack((
        dense_top,
        (11.0, 0.0),
        (100.0, 0.0),
        (100.0, 40.0),
        (0.0, 40.0),
    ))

    sparse_metrics = _continuous_pair_metrics(reference, sparse_candidate)
    dense_metrics = _continuous_pair_metrics(reference, dense_candidate)

    assert np.allclose(sparse_metrics, dense_metrics, atol=1e-8)


def _options() -> VectorizeRequest:
    return VectorizeRequest(
        offsetPx=0,
        anchorDensity="normal",
        accuracy="balanced",
        keepHoles=True,
        minComponentArea=4,
    )


def test_float_alpha_selects_subpixel_contours_and_reports_full_quality_metrics() -> None:
    height = width = 128
    yy, xx = np.mgrid[:height, :width]
    radius = np.hypot(xx + 0.5 - 63.7, yy + 0.5 - 64.2)
    outer = np.clip(0.5 + 45.3 - radius, 0.0, 1.0)
    outside_hole = np.clip(0.5 + radius - 18.6, 0.0, 1.0)
    alpha = np.minimum(outer, outside_hole).astype(np.float32)
    mask = np.where(alpha >= 0.5, 255, 0).astype(np.uint8)

    result = vectorize_mask(
        mask,
        _image_payload(width, height),
        _options(),
        "soft-alpha-regression",
        model_name="birefnet-hr",
        segmentation_confidence=0.99,
        alpha=alpha,
    )

    assert result["metadata"]["contourSource"] == "soft-alpha-0.5"
    assert {path["operation"] for path in result["paths"]} == {"add", "subtract"}

    quality = result["quality"]
    for key in ("boundaryErrorP95", "boundaryErrorP99", "boundaryHausdorff"):
        assert key in quality
        assert np.isfinite(quality[key])
        assert quality[key] >= 0.0
    assert quality["topologyMatch"] is True
    assert quality["referenceTopology"] == {"components": 1, "holes": 1, "euler": 0}
    assert quality["pathTopology"] == quality["referenceTopology"]

    # A binary OpenCV contour contains integer coordinates only. Retaining a
    # fractional anchor confirms that the alpha isocontour survived through
    # fitting and document-coordinate conversion.
    coordinates = np.asarray(
        [point["anchor"] for path in result["paths"] for point in path["points"]],
        dtype=np.float64,
    )
    assert np.any(np.abs(coordinates - np.rint(coordinates)) > 1e-3)


def test_maximum_soft_ellipse_prefers_compact_pen_tool_geometry() -> None:
    """A smooth product silhouette must not buy AA-noise anchors for tiny gains."""
    height = width = 256
    supersample = 8
    yy, xx = np.mgrid[: height * supersample, : width * supersample]
    x = (xx + 0.5) / supersample
    y = (yy + 0.5) / supersample
    inside = ((x - 128.0) / 86.0) ** 2 + ((y - 126.0) / 58.0) ** 2 <= 1.0
    alpha = inside.reshape(
        height, supersample, width, supersample
    ).mean(axis=(1, 3)).astype(np.float32)
    mask = np.where(alpha >= 0.5, 255, 0).astype(np.uint8)
    maximum = VectorizeRequest(
        offsetPx=0,
        anchorDensity="normal",
        accuracy="maximum",
        keepHoles=True,
        minComponentArea=4,
    )

    result = vectorize_mask(
        mask,
        _image_payload(width, height),
        maximum,
        "soft-alpha-ellipse",
        model_name="birefnet-hr",
        segmentation_confidence=0.99,
        alpha=alpha,
    )

    points = result["paths"][0]["points"]
    quality = result["quality"]
    assert len(points) <= 8
    assert all(point["kind"] == "smooth" for point in points)
    assert all(point["left"] != point["anchor"] or point["right"] != point["anchor"] for point in points)
    assert quality["boundaryErrorP95"] < 0.30
    assert quality["boundaryErrorP99"] < 0.40
    assert quality["boundaryHausdorff"] < 0.50
    assert quality["topologyMatch"] is True


def test_jp_client_exact_preserves_micro_components_filtered_by_compact_profile() -> None:
    mask = np.zeros((160, 180), dtype=np.uint8)
    cv2.circle(mask, (90, 82), 48, 255, -1)
    mask[12:16, 18:22] = 255
    mask[132:136, 150:154] = 255
    common = dict(
        offsetPx=0,
        anchorDensity="normal",
        accuracy="maximum",
        keepHoles=True,
        minComponentArea=48,
    )

    compact = vectorize_mask(
        mask,
        _image_payload(180, 160),
        VectorizeRequest(**common, pathProfile="compact"),
        "compact-micro-components",
    )
    exact = vectorize_mask(
        mask,
        _image_payload(180, 160),
        VectorizeRequest(**common, pathProfile="jp-client-exact"),
        "jp-micro-components",
    )

    assert len(compact["paths"]) == 1
    assert len(exact["paths"]) == 3
    assert exact["quality"]["topologyMatch"] is True
    assert exact["metadata"]["pathProfile"] == "jp-client-exact"


def test_jp_client_exact_spends_anchors_to_improve_geometry() -> None:
    height = width = 192
    supersample = 8
    yy, xx = np.mgrid[: height * supersample, : width * supersample]
    x = (xx + 0.5) / supersample
    y = (yy + 0.5) / supersample
    inside = ((x - 96.0) / 65.0) ** 2 + ((y - 94.0) / 43.0) ** 2 <= 1.0
    alpha = inside.reshape(height, supersample, width, supersample).mean(axis=(1, 3)).astype(np.float32)
    mask = np.where(alpha >= 0.5, 255, 0).astype(np.uint8)
    common = dict(
        offsetPx=0,
        anchorDensity="normal",
        accuracy="maximum",
        keepHoles=True,
        minComponentArea=4,
    )

    compact = vectorize_mask(
        mask,
        _image_payload(width, height),
        VectorizeRequest(**common, pathProfile="compact"),
        "compact-soft-ellipse",
        alpha=alpha,
    )
    exact = vectorize_mask(
        mask,
        _image_payload(width, height),
        VectorizeRequest(**common, pathProfile="jp-client-exact"),
        "jp-soft-ellipse",
        model_name="sam2.1-hiera-large",
        segmentation_confidence=0.99,
        alpha=alpha,
    )

    assert exact["quality"]["boundaryErrorP95"] <= 0.30
    assert exact["quality"]["boundaryErrorP99"] <= 0.45
    assert exact["quality"]["boundaryHausdorff"] <= 0.60
    assert exact["quality"]["boundaryErrorP95"] < compact["quality"]["boundaryErrorP95"]
    assert exact["quality"]["boundaryErrorP99"] < compact["quality"]["boundaryErrorP99"]
    assert exact["quality"]["boundaryHausdorff"] < compact["quality"]["boundaryHausdorff"]
    # Hand-style selection: once the tighter JP gates are met, the profile
    # must not spend MORE anchors than the compact profile needs for looser
    # gates. (Historically it bought 438 anchors on alphadorn where the
    # retoucher used 122; geometry now improves through better fitting, not
    # through anchor spam.)
    assert exact["quality"]["anchorCount"] <= compact["quality"]["anchorCount"]
    assert exact["quality"]["anchorCount"] <= 1000
    assert exact["quality"]["meetsExactGeometry"] is True
    assert exact["quality"]["requiresReview"] is False
    assert exact["quality"]["orderedArcErrorP95"] <= 0.30
    assert exact["quality"]["orderedArcHausdorff"] <= 0.45


def test_canvas_edge_segment_stays_on_edge_and_never_bows_outside() -> None:
    points = [
        {
            "anchor": [0.0, 18.0],
            "left": [22.0, 8.0],
            "right": [25.0, 36.0],
            "kind": "smooth",
        },
        {
            "anchor": [0.0, 82.0],
            "left": [19.0, 64.0],
            "right": [30.0, 98.0],
            "kind": "smooth",
        },
        {
            "anchor": [86.0, 82.0],
            "left": [60.0, 98.0],
            "right": [101.0, 58.0],
            "kind": "smooth",
        },
        {
            "anchor": [86.0, 18.0],
            "left": [102.0, 42.0],
            "right": [58.0, -12.0],
            "kind": "smooth",
        },
    ]

    bounded = _clamp_path_to_canvas(points, (100, 100))
    sampled = np.asarray(sample_cubic_path(bounded, samples_per_segment=64), dtype=np.float64)

    # The first cubic joins two anchors clipped to x=0. Its handles must also
    # lie on x=0, otherwise the curve visibly bows into/out of the canvas.
    first_segment = sampled[:64]
    assert np.allclose(first_segment[:, 0], 0.0, atol=1e-10)
    assert bounded[0]["right"][0] == 0.0
    assert bounded[1]["left"][0] == 0.0
    assert float(sampled[:, 0].min()) >= 0.0
    assert float(sampled[:, 1].min()) >= 0.0
    assert float(sampled[:, 0].max()) <= 100.0
    assert float(sampled[:, 1].max()) <= 100.0


def test_compound_topology_repair_scales_only_detail_handles() -> None:
    def cubic_circle(radius: float, handle_length: float) -> list[dict]:
        center = 100.0
        definitions = (
            ((center, center - radius), (center - handle_length, center - radius), (center + handle_length, center - radius)),
            ((center + radius, center), (center + radius, center - handle_length), (center + radius, center + handle_length)),
            ((center, center + radius), (center + handle_length, center + radius), (center - handle_length, center + radius)),
            ((center - radius, center), (center - radius, center + handle_length), (center - radius, center - handle_length)),
        )
        return [
            {
                "anchor": list(anchor),
                "left": list(left),
                "right": list(right),
                "kind": "smooth",
            }
            for anchor, left, right in definitions
        ]

    def dense_circle(radius: float) -> np.ndarray:
        angles = np.linspace(0.0, np.pi * 2.0, 720, endpoint=False)
        return np.column_stack((
            100.0 + radius * np.cos(angles),
            100.0 + radius * np.sin(angles),
        ))

    # The principal silhouette is already a valid cubic circle.  The inner
    # detail deliberately has over-long handles, making its sampled curve
    # self-overlap and changing one intended hole into several holes.
    outer_radius = 80.0
    circle_handle_ratio = 4.0 * (np.sqrt(2.0) - 1.0) / 3.0
    main_points = cubic_circle(outer_radius, outer_radius * circle_handle_ratio)
    detail_points = cubic_circle(35.0, 80.0)
    candidates = [
        PathCandidate(
            operation="add",
            sampled_preview=np.asarray(sample_cubic_path(main_points, samples_per_segment=32)),
            points=main_points,
            reference_preview=dense_circle(outer_radius),
        ),
        PathCandidate(
            operation="subtract",
            sampled_preview=np.asarray(sample_cubic_path(detail_points, samples_per_segment=32)),
            points=detail_points,
            reference_preview=dense_circle(35.0),
        ),
    ]
    shape = (200, 200)

    reference_topology = _topology_signature(_rasterize_references(candidates, shape))
    assert _topology_signature(_rasterize(candidates, shape)) != reference_topology

    repaired, factor = _repair_compound_topology(candidates, shape)

    assert 0.0 < factor < 1.0
    assert _topology_signature(_rasterize(repaired, shape)) == reference_topology

    # Regression guard: a bad spoke/hole must never flatten the carefully
    # fitted outer product silhouette.  Its anchors and both handles remain
    # byte-for-byte equivalent; only the offending detail handles shrink.
    assert repaired[0].points == main_points
    assert repaired[1].points != detail_points
    for original, fixed in zip(detail_points, repaired[1].points, strict=True):
        anchor = np.asarray(original["anchor"], dtype=np.float64)
        for side in ("left", "right"):
            old_length = float(np.linalg.norm(np.asarray(original[side]) - anchor))
            new_length = float(np.linalg.norm(np.asarray(fixed[side]) - anchor))
            assert new_length < old_length


def test_complex_subpath_is_adaptively_refit_under_photoshop_2022_limit() -> None:
    count = 1_240
    angles = np.linspace(0.0, np.pi * 2.0, count, endpoint=False)
    radius = 72.0 + 3.0 * np.sin(angles * 48.0) + 0.7 * np.sin(angles * 173.0)
    anchors = np.column_stack(
        (110.0 + np.cos(angles) * radius, 110.0 + np.sin(angles) * radius)
    )
    oversized = [
        {
            "anchor": point.tolist(),
            "left": point.tolist(),
            "right": point.tolist(),
            "kind": "corner",
        }
        for point in anchors
    ]

    with pytest.raises(VectorizationError, match="QA-approved contour exceeds"):
        _enforce_photoshop_2022_anchor_limit(
            anchors,
            oversized,
            anchors.copy(),
            (220, 220),
            base_error=0.3,
            allow_global_refit=False,
        )

    fitted, sampled, was_capped = _enforce_photoshop_2022_anchor_limit(
        anchors,
        oversized,
        anchors.copy(),
        (220, 220),
        base_error=0.3,
    )

    assert was_capped is True
    assert 3 <= len(fitted) <= 1_000
    assert sampled.ndim == 2 and sampled.shape[1] == 2
    assert np.all(np.isfinite(sampled))


def _d_shape(samples_per_pixel: float) -> tuple[np.ndarray, tuple[int, int]]:
    def line(start: tuple[float, float], end: tuple[float, float]) -> np.ndarray:
        length = float(np.linalg.norm(np.subtract(end, start)))
        count = max(2, int(round(length * samples_per_pixel)))
        return np.linspace(start, end, count, endpoint=False, dtype=np.float64)

    def arc(
        center: tuple[float, float],
        radius: float,
        start_angle: float,
        end_angle: float,
    ) -> np.ndarray:
        length = radius * abs(end_angle - start_angle)
        count = max(3, int(round(length * samples_per_pixel)))
        angles = np.linspace(start_angle, end_angle, count, endpoint=False)
        return np.column_stack((
            center[0] + radius * np.cos(angles),
            center[1] + radius * np.sin(angles),
        ))

    top = line((28.0, 35.0), (90.0, 35.0))
    round_end = arc((90.0, 60.0), 25.0, -np.pi / 2.0, np.pi / 2.0)
    bottom = line((90.0, 85.0), (28.0, 85.0))
    flat_end = line((28.0, 85.0), (28.0, 35.0))
    return np.vstack((top, round_end, bottom, flat_end)), (
        len(top),
        len(top) + len(round_end),
    )


def test_d_shape_straight_to_round_transitions_are_compact_smooth_and_hook_free() -> None:
    # This is the silhouette of a handlebar grip: a flat cap on the left,
    # straight upper/lower walls and a semicircular end on the right. The two
    # line-to-arc joins are mathematically tangent, not corners.
    source, tangent_indices = _d_shape(samples_per_pixel=1.0)
    corner_flags = detect_corners(source, threshold_degrees=96.0)

    assert corner_flags[tangent_indices[0]] is False
    assert corner_flags[tangent_indices[1]] is False

    fitted = fit_closed_cubics(
        source,
        corner_threshold_degrees=96.0,
        max_error_px=0.25,
    )

    assert len(fitted) <= 8
    corner_points = [point for point in fitted if point["kind"] == "corner"]
    assert len(corner_points) == 2
    assert all(abs(point["anchor"][0] - 28.0) < 1e-8 for point in corner_points)

    anchors = np.asarray([point["anchor"] for point in fitted], dtype=np.float64)
    for junction in (np.asarray([90.0, 35.0]), np.asarray([90.0, 85.0])):
        nearest = int(np.argmin(np.linalg.norm(anchors - junction, axis=1)))
        assert fitted[nearest]["kind"] == "smooth"

    # Every smooth join must have live, collinear, same-direction handles.
    # A reversed handle is the characteristic source of a tiny hook/kink.
    for point in fitted:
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
        assert abs(float(cross)) < 1e-8
        assert float(np.dot(incoming, outgoing)) > 1.0 - 1e-8

    assert not has_cubic_self_intersection(fitted, samples_per_segment=128)
    sampled = np.asarray(sample_cubic_path(fitted, samples_per_segment=256), dtype=np.float64)
    dense_reference, _ = _d_shape(samples_per_pixel=10.0)
    deviations = np.concatenate((
        _directed_polyline_distances(dense_reference, sampled),
        _directed_polyline_distances(sampled, dense_reference),
    ))

    # A 0.30 px continuous Hausdorff guard catches both a visible kink at a
    # tangent join and a loop/hook that briefly leaves the true silhouette.
    assert float(np.max(deviations)) < 0.30
    assert float(sampled[:, 0].min()) >= 28.0 - 1e-8
    assert float(sampled[:, 0].max()) <= 115.30
    assert float(sampled[:, 1].min()) >= 34.70
    assert float(sampled[:, 1].max()) <= 85.30


def test_smooth_fit_cannot_hide_a_non_crossing_backtracking_hook() -> None:
    # This sparse, rounded outline used to pass the self-intersection guard,
    # yet two cubics travelled backwards along their endpoint chord before
    # returning to the next anchor. In Photoshop that appears as a twisted
    # handle/hook even though the closed path never literally crosses itself.
    source = np.asarray((
        (141.1652, 100.0),
        (141.2027, 141.2027),
        (100.0, 158.3011),
        (70.2541, 129.7459),
        (59.9028, 100.0),
        (56.4978, 56.4978),
        (100.0, 45.2299),
        (130.9774, 69.0226),
    ), dtype=np.float64)

    assert not any(detect_corners(source, threshold_degrees=96.0))
    fitted = fit_closed_cubics(
        source,
        corner_threshold_degrees=96.0,
        max_error_px=0.5,
    )

    assert 4 <= len(fitted) <= 8
    assert all(point["kind"] == "smooth" for point in fitted)
    assert not has_cubic_self_intersection(fitted, flatness_px=0.005)
    for index, current in enumerate(fitted):
        following = fitted[(index + 1) % len(fitted)]
        controls = np.asarray((
            current["anchor"],
            current["right"],
            following["left"],
            following["anchor"],
        ), dtype=np.float64)
        chord = controls[3] - controls[0]
        chord_squared = float(np.dot(chord, chord))
        parameters = np.linspace(0.0, 1.0, 513)
        inverse = 1.0 - parameters
        derivative = 3.0 * (
            inverse[:, None] ** 2 * (controls[1] - controls[0])
            + 2.0 * inverse[:, None] * parameters[:, None] * (controls[2] - controls[1])
            + parameters[:, None] ** 2 * (controls[3] - controls[2])
        )
        normalized_progress = derivative @ chord / (3.0 * chord_squared)
        assert float(np.min(normalized_progress)) >= -1e-9
        projected_handles = (
            float(np.dot(controls[1] - controls[0], chord) / chord_squared),
            float(np.dot(controls[3] - controls[2], chord) / chord_squared),
        )
        assert min(projected_handles) >= -1e-9
        assert sum(projected_handles) <= 0.95 + 1e-9


def test_interior_cubic_reversal_is_repaired_even_when_endpoint_tangents_are_forward() -> None:
    # Both endpoint handles point toward the following anchor, but their long
    # overlap makes the derivative reverse in the middle of the cubic. Looking
    # only at endpoint tangent dots therefore misses this production failure.
    curve = np.asarray((
        (366.0, 88.0),
        (333.6602092, 85.30501743),
        (372.9284356, 86.80517011),
        (341.0, 81.0),
    ), dtype=np.float64)
    chord = curve[3] - curve[0]
    endpoint_progress = (
        float(np.dot(curve[1] - curve[0], chord)),
        float(np.dot(curve[3] - curve[2], chord)),
    )
    original_lengths = (
        float(np.linalg.norm(curve[1] - curve[0])),
        float(np.linalg.norm(curve[3] - curve[2])),
    )

    assert min(endpoint_progress) > 0.0
    assert not _cubic_has_forward_progress(curve)

    _enforce_cubic_forward_progress([curve])

    repaired_lengths = (
        float(np.linalg.norm(curve[1] - curve[0])),
        float(np.linalg.norm(curve[3] - curve[2])),
    )
    repaired_progress = (
        float(np.dot(curve[1] - curve[0], chord) / np.dot(chord, chord)),
        float(np.dot(curve[3] - curve[2], chord) / np.dot(chord, chord)),
    )
    assert _cubic_has_forward_progress(curve)
    assert sum(repaired_progress) <= 0.95 + 1e-9
    assert all(0.0 < repaired < original for repaired, original in zip(
        repaired_lengths,
        original_lengths,
        strict=True,
    ))


def test_topology_safe_fit_repairs_progress_noise_introduced_at_canvas_edge() -> None:
    # Canvas clamping can perturb one coordinate of a live handle and leave a
    # tiny backwards projection. Scaling cannot change its sign, so repair the
    # offending endpoint while retaining the rest of the smooth candidate.
    points = [
        {
            "anchor": [0.0, 0.0],
            "left": [0.0, 3.0],
            "right": [6.0, 0.0],
            "kind": "corner",
        },
        {
            "anchor": [10.0, 0.0],
            "left": [5.0, 0.0],
            "right": [10.0, 3.0],
            "kind": "corner",
        },
        {
            "anchor": [10.0, 10.0],
            "left": [10.0, 7.0],
            "right": [10.0002, 10.0],
            "kind": "corner",
        },
        {
            "anchor": [0.0, 10.0],
            "left": [3.0, 10.0],
            "right": [0.0, 7.0],
            "kind": "corner",
        },
    ]

    assert has_cubic_backtracking(points)
    assert has_cubic_handle_overlap(points)

    repaired = _topology_safe_fit(points)

    assert repaired is not None
    repaired_points, _ = repaired
    assert not has_cubic_backtracking(repaired_points)
    assert not has_cubic_handle_overlap(repaired_points)
    assert not has_cubic_self_intersection(repaired_points, flatness_px=0.01)
    assert repaired_points[2]["right"] == repaired_points[2]["anchor"]


def test_soft_alpha_d_shape_preserves_tangent_round_end_without_bowing_straight_walls() -> None:
    height = width = 144
    supersample = 8
    yy, xx = np.mgrid[: height * supersample, : width * supersample]
    x = (xx + 0.5) / supersample
    y = (yy + 0.5) / supersample
    inside = (
        ((x >= 28.0) & (x <= 90.0) & (y >= 35.0) & (y <= 85.0))
        | ((x - 90.0) ** 2 + (y - 60.0) ** 2 <= 25.0**2)
    )
    alpha = inside.reshape(height, supersample, width, supersample).mean(axis=(1, 3)).astype(np.float32)
    mask = np.where(alpha >= 0.5, 255, 0).astype(np.uint8)
    maximum = VectorizeRequest(
        offsetPx=0,
        anchorDensity="normal",
        accuracy="maximum",
        keepHoles=True,
        minComponentArea=4,
    )

    result = vectorize_mask(
        mask,
        _image_payload(width, height),
        maximum,
        "soft-alpha-d-shape",
        model_name="birefnet-hr",
        segmentation_confidence=0.99,
        alpha=alpha,
    )
    points = result["paths"][0]["points"]
    sampled = np.asarray(sample_cubic_path(points, samples_per_segment=256), dtype=np.float64)
    dense_reference, _ = _d_shape(samples_per_pixel=10.0)
    hausdorff = max(
        float(np.max(_directed_polyline_distances(dense_reference, sampled))),
        float(np.max(_directed_polyline_distances(sampled, dense_reference))),
    )

    anchors = np.asarray([point["anchor"] for point in points], dtype=np.float64)
    tangent_kinds: list[str] = []
    for junction in (np.asarray([90.0, 35.0]), np.asarray([90.0, 85.0])):
        nearest = int(np.argmin(np.linalg.norm(anchors - junction, axis=1)))
        tangent_kinds.append(points[nearest]["kind"])
    corner_points = [point for point in points if point["kind"] == "corner"]

    top_wall = sampled[(sampled[:, 0] >= 40.0) & (sampled[:, 0] <= 75.0) & (sampled[:, 1] < 60.0)]
    bottom_wall = sampled[(sampled[:, 0] >= 40.0) & (sampled[:, 0] <= 75.0) & (sampled[:, 1] > 60.0)]
    top_bow = float(np.max(np.abs(top_wall[:, 1] - 35.0)))
    bottom_bow = float(np.max(np.abs(bottom_wall[:, 1] - 85.0)))

    failures: list[str] = []
    if tangent_kinds != ["smooth", "smooth"]:
        failures.append(f"tangent kinds={tangent_kinds}")
    if len(corner_points) != 2:
        failures.append(f"flat-cap corner count={len(corner_points)}")
    if len(points) > 12:
        failures.append(f"anchor count={len(points)} (>12)")
    if hausdorff >= 0.35:
        failures.append(f"continuous Hausdorff={hausdorff:.3f}px (>=0.35px)")
    if top_bow >= 0.35 or bottom_bow >= 0.35:
        failures.append(f"straight-wall bow=top {top_bow:.3f}px, bottom {bottom_bow:.3f}px")
    if has_cubic_self_intersection(points, samples_per_segment=128):
        failures.append("cubic self-intersection detected")

    assert not failures, "; ".join(failures)
