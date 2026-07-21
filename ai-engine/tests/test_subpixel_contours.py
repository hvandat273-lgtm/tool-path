from __future__ import annotations

import cv2
import numpy as np

from app.vectorize.contours import (
    build_contour_hierarchy,
    contour_contains,
    contour_signed_area,
    find_hierarchical_contours,
    find_subpixel_hierarchical_contours,
    hierarchy_depth,
    is_closed_contour,
)


def _open_points(contour: np.ndarray) -> np.ndarray:
    points = contour.reshape(-1, 2)
    return points[:-1] if is_closed_contour(points) else points


def test_soft_alpha_circle_is_interpolated_below_pixel_precision() -> None:
    height = width = 96
    yy, xx = np.mgrid[:height, :width]
    center = np.asarray([48.25, 46.75])
    radius = 24.4
    distance = np.hypot(xx + 0.5 - center[0], yy + 0.5 - center[1])
    alpha = np.clip(0.5 + radius - distance, 0.0, 1.0).astype(np.float32)

    contours, hierarchy = find_subpixel_hierarchical_contours(alpha)

    assert len(contours) == 1
    assert hierarchy.tolist() == [[-1, -1, -1, -1]]
    assert is_closed_contour(contours[0])
    points = _open_points(contours[0])
    radii = np.hypot(points[:, 0] - center[0], points[:, 1] - center[1])
    # Linear interpolation over a one-pixel sampling grid is not an analytic
    # circle solve, but should remain comfortably below one tenth of a pixel.
    assert float(np.max(np.abs(radii - radius))) < 0.1
    # Interpolation must retain coordinates that binary findContours cannot.
    assert np.any(np.abs(points - np.rint(points)) > 0.05)


def test_nested_alpha_preserves_add_subtract_winding_and_hierarchy() -> None:
    yy, xx = np.mgrid[:160, :160]
    distance = np.hypot(xx + 0.5 - 80.0, yy + 0.5 - 80.0)
    alpha = np.zeros((160, 160), dtype=np.float32)
    alpha[distance <= 62.0] = 1.0
    alpha[distance <= 36.0] = 0.0
    alpha[distance <= 14.0] = 1.0

    contours, hierarchy = find_hierarchical_contours(alpha)

    assert len(contours) == 3
    depths = [hierarchy_depth(index, hierarchy) for index in range(3)]
    assert sorted(depths) == [0, 1, 2]
    for index, contour in enumerate(contours):
        assert is_closed_contour(contour)
        if depths[index] % 2 == 0:
            assert contour_signed_area(contour) > 0  # add: clockwise on screen
        else:
            assert contour_signed_area(contour) < 0  # subtract: counter-clockwise

    root = depths.index(0)
    hole = depths.index(1)
    island = depths.index(2)
    assert hierarchy[hole, 3] == root
    assert hierarchy[island, 3] == hole
    assert contour_contains(contours[root], contours[hole])
    assert contour_contains(contours[hole], contours[island])


def test_single_pixel_diagonal_structure_stays_one_closed_component() -> None:
    alpha = np.zeros((28, 28), dtype=np.float32)
    for index in range(4, 24):
        alpha[index, index] = 1.0

    contours, hierarchy = find_subpixel_hierarchical_contours(alpha)

    assert len(contours) == 1
    assert hierarchy[0, 3] == -1
    assert is_closed_contour(contours[0])
    points = _open_points(contours[0])
    assert points[:, 0].min() == 4.0
    assert points[:, 1].min() == 4.0
    assert points[:, 0].max() == 24.0
    assert points[:, 1].max() == 24.0
    assert abs(contour_signed_area(contours[0])) >= 10.0


def test_subject_touching_image_edges_is_still_closed_at_pixel_boundaries() -> None:
    alpha = np.zeros((12, 14), dtype=np.float32)
    alpha[2:10, :6] = 1.0

    contours, _ = find_subpixel_hierarchical_contours(alpha)

    assert len(contours) == 1
    assert is_closed_contour(contours[0])
    points = _open_points(contours[0])
    assert np.isclose(points[:, 0].min(), 0.0)
    assert np.isclose(points[:, 0].max(), 6.0)
    assert np.isclose(points[:, 1].min(), 2.0)
    assert np.isclose(points[:, 1].max(), 10.0)


def test_containment_hierarchy_links_siblings_like_opencv() -> None:
    outer = np.asarray([[0, 0], [30, 0], [30, 30], [0, 30], [0, 0]], dtype=np.float64).reshape(-1, 1, 2)
    first_hole = np.asarray([[3, 3], [3, 10], [10, 10], [10, 3], [3, 3]], dtype=np.float64).reshape(-1, 1, 2)
    second_hole = np.asarray([[18, 18], [18, 27], [27, 27], [27, 18], [18, 18]], dtype=np.float64).reshape(-1, 1, 2)

    hierarchy = build_contour_hierarchy([outer, first_hole, second_hole])

    assert hierarchy[0].tolist() == [-1, -1, 1, -1]
    assert hierarchy[1].tolist() == [2, -1, -1, 0]
    assert hierarchy[2].tolist() == [-1, 1, -1, 0]


def test_integer_masks_keep_original_opencv_contour_mode() -> None:
    mask = np.zeros((20, 20), dtype=np.uint8)
    cv2.rectangle(mask, (4, 5), (15, 14), 255, -1)

    contours, hierarchy = find_hierarchical_contours(mask)

    assert len(contours) == 1
    assert contours[0].dtype == np.int32
    assert not is_closed_contour(contours[0])
    assert hierarchy.tolist() == [[-1, -1, -1, -1]]
