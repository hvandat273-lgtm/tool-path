from __future__ import annotations

import numpy as np

from app.ground_truth.evaluate import rasterize_ground_truth


def _point(anchor, left, right):
    return {"anchor": list(anchor), "left": list(left), "right": list(right), "kind": "smooth"}


def _ground_truth(subpaths):
    return {
        "source": {"width": 100, "height": 100},
        "paths": [{"initialFill": False, "subpaths": subpaths}],
    }


def test_evenodd_raster_is_invariant_to_subpath_winding() -> None:
    square = [
        _point((10, 10), (10, 10), (10, 10)),
        _point((90, 10), (90, 10), (90, 10)),
        _point((90, 90), (90, 90), (90, 90)),
        _point((10, 90), (10, 90), (10, 90)),
    ]
    forward = rasterize_ground_truth(_ground_truth([{"active": True, "closed": True, "points": square}]))
    reversed_path = [
        {**point, "left": point["right"], "right": point["left"]}
        for point in reversed(square)
    ]
    backward = rasterize_ground_truth(_ground_truth([{"active": True, "closed": True, "points": reversed_path}]))

    assert np.array_equal(forward, backward)


def test_evenodd_nested_subpath_creates_a_hole() -> None:
    outer = [
        _point((5, 5), (5, 5), (5, 5)),
        _point((95, 5), (95, 5), (95, 5)),
        _point((95, 95), (95, 95), (95, 95)),
        _point((5, 95), (5, 95), (5, 95)),
    ]
    inner = [
        _point((35, 35), (35, 35), (35, 35)),
        _point((65, 35), (65, 35), (65, 35)),
        _point((65, 65), (65, 65), (65, 65)),
        _point((35, 65), (35, 65), (35, 65)),
    ]

    alpha = rasterize_ground_truth(_ground_truth([
        {"active": True, "closed": True, "points": outer},
        {"active": True, "closed": True, "points": inner},
    ]))

    assert alpha[20, 20] > 0.99
    assert alpha[50, 50] < 0.01


def test_closed_two_knot_cubic_lens_is_not_dropped() -> None:
    lens = [
        _point((25, 50), (25, 30), (25, 70)),
        _point((75, 50), (75, 70), (75, 30)),
    ]

    alpha = rasterize_ground_truth(_ground_truth([
        {"active": True, "closed": True, "points": lens},
    ]))

    assert int(np.count_nonzero(alpha >= 0.5)) > 500


def test_inactive_subpaths_are_excluded_by_default_and_opt_in() -> None:
    square = [
        _point((10, 10), (10, 10), (10, 10)),
        _point((90, 10), (90, 10), (90, 10)),
        _point((90, 90), (90, 90), (90, 90)),
        _point((10, 90), (10, 90), (10, 90)),
    ]
    inactive_square = [
        _point((20, 20), (20, 20), (20, 20)),
        _point((40, 20), (40, 20), (40, 20)),
        _point((40, 40), (40, 40), (40, 40)),
        _point((20, 40), (20, 40), (20, 40)),
    ]
    # Client files mark drawn-but-disabled subpaths with state (-1, 0); the
    # importer stores that as active=False. Default rendering must keep the
    # historical behaviour, include_inactive must add the full geometry via
    # the same even-odd rule (here: the small square becomes a hole).
    ground_truth = _ground_truth([
        {"active": True, "closed": True, "points": square},
        {"active": False, "closed": True, "points": inactive_square},
    ])
    default_alpha = rasterize_ground_truth(ground_truth)
    assert default_alpha[30, 30] >= 0.5

    full_alpha = rasterize_ground_truth(ground_truth, include_inactive=True)
    assert full_alpha[30, 30] < 0.5  # even-odd hole punched by the inactive square
    assert full_alpha[60, 60] >= 0.5
    assert np.count_nonzero(full_alpha >= 0.5) < np.count_nonzero(default_alpha >= 0.5)
