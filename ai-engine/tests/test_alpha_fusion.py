from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.segmentation.alpha_fusion import AlphaFusionConfig, fuse_semantic_alpha


def _wheel_scene(size: int = 101) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centre = size // 2
    semantic = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(semantic, (centre, centre), 36, 255, thickness=5)

    alpha = semantic.astype(np.float32) / 255.0
    rgb = np.full((size, size, 3), 247, dtype=np.uint8)
    rgb[semantic > 0] = (20, 20, 20)
    return semantic, alpha, rgb


def test_thin_disconnected_spokes_inside_semantic_envelope_are_retained() -> None:
    semantic, alpha, rgb = _wheel_scene()
    centre = semantic.shape[0] // 2
    cv2.line(alpha, (centre - 29, centre), (centre + 29, centre), 0.84, thickness=1)
    cv2.line(alpha, (centre, centre - 29), (centre, centre + 29), 0.71, thickness=1)
    rgb[alpha == np.float32(0.84)] = (35, 35, 35)
    rgb[alpha == np.float32(0.71)] = (50, 50, 50)

    fused = fuse_semantic_alpha(
        semantic,
        alpha,
        rgb,
        config=AlphaFusionConfig(envelope_radius=2),
    )

    assert fused.dtype == np.float32
    assert fused.flags.c_contiguous
    assert fused[centre, centre + 20] == pytest.approx(0.84, abs=1e-6)
    assert fused[centre - 20, centre] == pytest.approx(0.71, abs=1e-6)


def test_bright_background_like_internal_ghost_is_not_promoted() -> None:
    semantic, alpha, rgb = _wheel_scene()
    # The wheel's external contour deliberately puts its open centre inside the
    # semantic envelope.  A false alpha response matching the image border must
    # not turn into a floating clipping-path component there.
    alpha[45:55, 45:55] = 0.93
    rgb[45:55, 45:55] = 247

    fused = fuse_semantic_alpha(
        semantic,
        alpha,
        rgb,
        config=AlphaFusionConfig(envelope_radius=2),
    )

    assert float(fused[48:52, 48:52].max()) < 0.05
    assert float(fused[semantic > 0].min()) > 0.99


def test_alpha_noise_outside_semantic_roi_is_removed_even_if_dark() -> None:
    semantic = np.zeros((80, 100), dtype=np.uint8)
    semantic[25:55, 35:65] = 255
    alpha = semantic.astype(np.float32) / 255.0
    alpha[3:9, 4:11] = 1.0
    rgb = np.full((80, 100, 3), 245, dtype=np.uint8)
    rgb[semantic > 0] = 20
    rgb[3:9, 4:11] = 0

    fused = fuse_semantic_alpha(
        semantic,
        alpha,
        rgb,
        config=AlphaFusionConfig(envelope_radius=3),
    )

    assert np.count_nonzero(fused[3:9, 4:11]) == 0
    assert np.all(fused[30:50, 40:60] == 1.0)


def test_soft_subpixel_edge_values_are_retained_without_rgb_prior() -> None:
    semantic = np.zeros((24, 30), dtype=np.uint8)
    semantic[5:19, 9:22] = 255
    alpha = np.zeros((24, 30), dtype=np.float32)
    alpha[5:19, 7] = 0.08
    alpha[5:19, 8] = 0.29
    alpha[5:19, 9] = 0.57
    alpha[5:19, 10] = 0.83
    alpha[5:19, 11:22] = 1.0
    alpha[5:19, 22] = 0.62
    alpha[5:19, 23] = 0.21

    fused = fuse_semantic_alpha(
        semantic,
        alpha,
        config=AlphaFusionConfig(envelope_radius=3),
    )

    np.testing.assert_array_equal(fused, alpha)


def test_empty_semantic_roi_and_invalid_shapes_are_handled_safely() -> None:
    alpha = np.ones((12, 14), dtype=np.float32)
    fused = fuse_semantic_alpha(np.zeros_like(alpha, dtype=np.uint8), alpha)
    assert fused.dtype == np.float32
    assert not np.any(fused)

    with pytest.raises(ValueError, match="identical"):
        fuse_semantic_alpha(np.zeros((11, 14), dtype=np.uint8), alpha)

    with pytest.raises(ValueError, match="rgb must have shape"):
        fuse_semantic_alpha(np.ones((12, 14), dtype=np.uint8), alpha, np.zeros((12, 14, 4)))


def test_uint8_zero_one_sam_mask_is_accepted() -> None:
    semantic = np.zeros((18, 20), dtype=np.uint8)
    semantic[4:14, 5:15] = 1
    alpha = semantic.astype(np.float32) * 0.73

    fused = fuse_semantic_alpha(
        semantic,
        alpha,
        config=AlphaFusionConfig(envelope_radius=0),
    )

    np.testing.assert_array_equal(fused, alpha)
