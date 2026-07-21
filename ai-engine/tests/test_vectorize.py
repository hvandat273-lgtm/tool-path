from __future__ import annotations

import cv2
import numpy as np

from app.schemas import Bounds, ImagePayload, VectorizeRequest
from app.vectorize.offset import offset_mask
from app.vectorize.validate import has_cubic_self_intersection, has_self_intersection
from app.vectorize.vectorize import vectorize_mask


def image_payload(width: int = 200, height: int = 200) -> ImagePayload:
    return ImagePayload(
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


def options(**changes: object) -> VectorizeRequest:
    base = {
        "offsetPx": 0,
        "anchorDensity": "normal",
        "accuracy": "balanced",
        "keepHoles": True,
        "minComponentArea": 20,
    }
    base.update(changes)
    return VectorizeRequest(**base)


def test_donut_becomes_add_and_subtract_compound_paths() -> None:
    mask = np.zeros((200, 200), np.uint8)
    cv2.circle(mask, (100, 100), 70, 255, -1)
    cv2.circle(mask, (100, 100), 28, 0, -1)

    result = vectorize_mask(mask, image_payload(), options(), "fixture")

    assert result["width"] == 400
    assert {path["operation"] for path in result["paths"]} == {"add", "subtract"}
    assert result["quality"]["anchorCount"] >= 6
    for path in result["paths"]:
        anchors = [tuple(point["anchor"]) for point in path["points"]]
        assert not has_self_intersection(anchors)


def test_offset_changes_foreground_area_in_expected_direction() -> None:
    mask = np.zeros((101, 101), np.uint8)
    cv2.rectangle(mask, (30, 30), (70, 70), 255, -1)

    assert np.count_nonzero(offset_mask(mask, 2)) > np.count_nonzero(mask)
    assert np.count_nonzero(offset_mask(mask, -2)) < np.count_nonzero(mask)


def test_keep_holes_false_removes_subtractive_path() -> None:
    mask = np.zeros((200, 200), np.uint8)
    cv2.circle(mask, (100, 100), 70, 255, -1)
    cv2.circle(mask, (100, 100), 28, 0, -1)

    result = vectorize_mask(mask, image_payload(), options(keepHoles=False), "fixture")

    assert [path["operation"] for path in result["paths"]] == ["add"]
    assert result["quality"]["boundaryErrorP95"] < 3


def test_maximum_rectangle_has_four_human_corner_anchors() -> None:
    mask = np.zeros((200, 200), np.uint8)
    cv2.rectangle(mask, (30, 45), (170, 155), 255, -1)

    result = vectorize_mask(
        mask,
        image_payload(),
        options(accuracy="maximum", anchorDensity="normal"),
        "fixture",
    )

    path = result["paths"][0]
    assert len(path["points"]) == 4
    assert all(point["kind"] == "corner" for point in path["points"])
    assert result["quality"]["boundaryErrorP95"] == 0


def test_fallback_quality_is_never_reported_as_production_ai_quality() -> None:
    mask = np.zeros((200, 200), np.uint8)
    cv2.circle(mask, (100, 100), 70, 255, -1)

    result = vectorize_mask(mask, image_payload(), options(accuracy="maximum"), "fixture")

    assert result["quality"]["qualityScore"] <= 79
    assert any("SAM 2.1" in warning for warning in result["quality"]["warnings"])


def test_maximum_circle_uses_editable_smooth_cubic_handles() -> None:
    mask = np.zeros((240, 240), np.uint8)
    cv2.circle(mask, (120, 120), 82, 255, -1)

    result = vectorize_mask(
        mask,
        image_payload(240, 240),
        options(accuracy="maximum", anchorDensity="normal"),
        "fixture",
    )

    points = result["paths"][0]["points"]
    assert len(points) <= 12
    assert all(point["kind"] == "smooth" for point in points)
    assert all(point["left"] != point["anchor"] or point["right"] != point["anchor"] for point in points)
    assert not has_cubic_self_intersection(points, samples_per_segment=32)


def test_noisy_product_curve_does_not_fall_back_to_point_per_pixel_polygon() -> None:
    mask = np.zeros((260, 260), np.uint8)
    center = np.asarray([130.0, 130.0])
    contour = []
    for index in range(360):
        angle = index / 360.0 * np.pi * 2.0
        radius = 88.0 + (1.2 if index % 8 < 4 else -1.2)
        contour.append(center + np.asarray([np.cos(angle), np.sin(angle)]) * radius)
    cv2.fillPoly(mask, [np.rint(contour).astype(np.int32)], 255)

    result = vectorize_mask(
        mask,
        image_payload(260, 260),
        options(accuracy="maximum", anchorDensity="normal"),
        "fixture",
    )

    points = result["paths"][0]["points"]
    assert len(points) < 80
    assert any(point["left"] != point["anchor"] or point["right"] != point["anchor"] for point in points)
    assert not has_cubic_self_intersection(points, samples_per_segment=32)


def test_pareto_selection_avoids_buying_tiny_error_with_excess_anchors() -> None:
    mask = np.zeros((320, 320), np.uint8)
    contour = []
    for index in range(720):
        angle = index / 720.0 * np.pi * 2.0
        radius = 108.0 + 2.2 * np.sin(angle * 54.0)
        contour.append((160 + np.cos(angle) * radius, 160 + np.sin(angle) * radius))
    cv2.fillPoly(mask, [np.rint(contour).astype(np.int32)], 255)

    result = vectorize_mask(
        mask,
        image_payload(320, 320),
        options(accuracy="maximum", anchorDensity="normal"),
        "fixture",
    )

    assert result["quality"]["anchorCount"] < 140
    assert result["quality"]["boundaryErrorP95"] <= 4.2
