from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.segmentation.birefnet import BiRefNetAlphaSegmenter, read_rgb_image, write_alpha_png16


def red_channel_predictor(rgb: np.ndarray) -> np.ndarray:
    return rgb[:, :, 0].astype(np.float32) / 255.0


def test_tiled_alpha_blending_is_seam_free_and_keeps_original_shape() -> None:
    height, width = 173, 251
    red = np.tile(np.arange(width, dtype=np.uint8), (height, 1))
    image = np.dstack((red, np.zeros_like(red), np.zeros_like(red)))
    segmenter = BiRefNetAlphaSegmenter(
        predictor=red_channel_predictor,
        mode="tile",
        input_size=96,
        tile_size=96,
        overlap=31,
    )

    alpha = segmenter.predict(image)

    assert alpha.shape == (height, width)
    assert alpha.dtype == np.float32
    # Tile edges may make a fixed-resolution round trip; the result must remain
    # within one 8-bit source level with no seam discontinuities.
    expected = red.astype(np.float32) / 255.0
    np.testing.assert_allclose(alpha, expected, atol=1.0 / 255.0)
    assert float(np.max(np.abs(np.diff(alpha, axis=1) - np.diff(expected, axis=1)))) < 1.0 / 255.0


def test_resize_mode_restores_soft_alpha_to_source_dimensions() -> None:
    image = np.zeros((79, 137, 3), dtype=np.uint8)

    def soft_circle(rgb: np.ndarray) -> np.ndarray:
        y, x = np.mgrid[: rgb.shape[0], : rgb.shape[1]]
        radius = np.hypot(x - rgb.shape[1] / 2, y - rgb.shape[0] / 2)
        return np.clip(1.0 - radius / max(rgb.shape[:2]), 0.0, 1.0).astype(np.float32)

    segmenter = BiRefNetAlphaSegmenter(
        predictor=soft_circle,
        mode="resize",
        input_size=96,
        tile_size=96,
        overlap=16,
    )
    alpha = segmenter.predict(image)

    assert alpha.shape == image.shape[:2]
    assert alpha.dtype == np.float32
    assert 0.0 <= float(alpha.min()) < float(alpha.max()) <= 1.0


def test_alpha_png16_round_trip_preserves_more_than_eight_bits(tmp_path) -> None:
    alpha = np.linspace(0.0, 1.0, 1025, dtype=np.float32).reshape(25, 41)
    destination = tmp_path / "alpha-độ-chính-xác-16bit.png"

    write_alpha_png16(destination, alpha)
    decoded = cv2.imdecode(np.fromfile(str(destination), dtype=np.uint8), cv2.IMREAD_UNCHANGED)

    assert decoded is not None
    assert decoded.dtype == np.uint16
    assert decoded.shape == alpha.shape
    np.testing.assert_allclose(decoded.astype(np.float32) / 65535.0, alpha, atol=1.0 / 65535.0)
    assert np.unique(decoded).size > 256


def test_invalid_tile_overlap_is_rejected_without_loading_a_model() -> None:
    with pytest.raises(ValueError, match="overlap"):
        BiRefNetAlphaSegmenter(tile_size=128, overlap=128, predictor=red_channel_predictor)


def test_predict_accepts_a_unicode_image_path_without_loading_a_model(tmp_path) -> None:
    source_rgb = np.zeros((37, 53, 3), dtype=np.uint8)
    source_rgb[:, :, 0] = np.arange(53, dtype=np.uint8)[None, :]
    source_bgr = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(".png", source_bgr)
    assert success
    source = tmp_path / "xe-đạp-ảnh-gốc.png"
    encoded.tofile(str(source))

    decoded = read_rgb_image(source)
    segmenter = BiRefNetAlphaSegmenter(
        predictor=red_channel_predictor,
        mode="dynamic",
        input_size=256,
        tile_size=256,
        overlap=32,
    )
    alpha = segmenter.predict(source)

    np.testing.assert_array_equal(decoded, source_rgb)
    assert alpha.shape == source_rgb.shape[:2]
    np.testing.assert_allclose(alpha, source_rgb[:, :, 0] / 255.0, atol=1.0 / 255.0)
