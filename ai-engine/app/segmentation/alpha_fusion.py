"""Fuse a semantic ROI with a high-resolution alpha matte.

SAM-style masks are useful for deciding *which object* is wanted, but their
binary boundary is not suitable for a production clipping path.  Conversely,
an alpha model can retain a sub-pixel boundary while occasionally producing
small foreground responses on background texture.  This module combines the
two without thresholding the alpha matte or deleting small components (thin
bicycle spokes are small components too).

The semantic mask is treated as a region of interest, not as the final object
silhouette.  Holes enclosed by its outer contours are included in the
envelope, allowing an alpha model to recover spokes and other disconnected
details inside a wheel.  Optional border-colour evidence is deliberately
conservative and is only used away from the semantic boundary.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class AlphaFusionConfig:
    """Tuning controls for :func:`fuse_semantic_alpha`.

    Pixel radii may be supplied explicitly for repeatable tests.  When
    ``envelope_radius`` is ``None`` it is derived from the image diagonal and
    capped, so the behaviour remains useful from previews through full-size
    product photographs.
    """

    semantic_threshold: float = 0.5
    envelope_radius: int | None = None
    envelope_radius_ratio: float = 0.006
    envelope_radius_cap: int = 64
    protected_edge_radius: int = 2
    border_width_ratio: float = 0.035
    border_width_min: int = 2
    border_width_cap: int = 96
    background_scale_floor: float = 3.0
    background_full_confidence_z: float = 0.75
    background_zero_confidence_z: float = 2.25
    background_max_spread: float = 32.0
    background_suppression: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.semantic_threshold <= 1.0:
            raise ValueError("semantic_threshold must be in [0, 1]")
        if self.envelope_radius is not None and self.envelope_radius < 0:
            raise ValueError("envelope_radius cannot be negative")
        if self.envelope_radius_ratio < 0.0 or self.envelope_radius_cap < 0:
            raise ValueError("envelope radius controls cannot be negative")
        if self.protected_edge_radius < 0:
            raise ValueError("protected_edge_radius cannot be negative")
        if self.border_width_ratio < 0.0:
            raise ValueError("border_width_ratio cannot be negative")
        if self.border_width_min < 1 or self.border_width_cap < self.border_width_min:
            raise ValueError("invalid border width limits")
        if self.background_scale_floor <= 0.0:
            raise ValueError("background_scale_floor must be positive")
        if self.background_zero_confidence_z <= self.background_full_confidence_z:
            raise ValueError("background confidence z limits are reversed")
        if self.background_max_spread <= 0.0:
            raise ValueError("background_max_spread must be positive")
        if not 0.0 <= self.background_suppression <= 1.0:
            raise ValueError("background_suppression must be in [0, 1]")


def fuse_semantic_alpha(
    semantic_mask: np.ndarray,
    alpha: np.ndarray,
    rgb: np.ndarray | None = None,
    *,
    config: AlphaFusionConfig | None = None,
) -> np.ndarray:
    """Return a finite, contiguous float32 alpha matte in ``[0, 1]``.

    Args:
        semantic_mask: SAM2-style HxW ROI mask.  Bool, 0..1, uint8 0..255 and
            other integer mask representations are accepted.
        alpha: HxW high-resolution foreground alpha.  Floating-point input is
            expected; integer 8/16-bit mattes are normalised as a convenience.
        rgb: Optional HxWx3 source image.  Channel order is immaterial to the
            robust colour-distance calculation, so RGB and BGR arrays give the
            same evidence.
        config: Optional immutable tuning configuration.

    The result is never binarised.  Alpha responses outside the semantic
    envelope are zeroed; responses inside it, including disconnected thin
    structures, retain their original floating-point values unless robust
    border evidence identifies them as background-like.
    """

    settings = config or AlphaFusionConfig()
    matte = _normalise_alpha(alpha)
    semantic = _normalise_semantic_mask(semantic_mask, settings.semantic_threshold)
    if semantic.shape != matte.shape:
        raise ValueError(
            "semantic_mask and alpha must have identical HxW shapes; "
            f"got {semantic.shape} and {matte.shape}"
        )
    if rgb is not None:
        image = _normalise_rgb(rgb, matte.shape)
    else:
        image = None

    if not np.any(semantic):
        return np.zeros(matte.shape, dtype=np.float32)

    envelope = _semantic_envelope(semantic, settings)
    fused = matte * envelope.astype(np.float32)

    if image is not None and settings.background_suppression > 0.0:
        background_confidence = _background_confidence(image, envelope, settings)
        if background_confidence is not None:
            # Never let colour statistics sharpen the immediate alpha boundary.
            # Farther into an enclosed ROI (for example the middle of a wheel),
            # exact border-colour pixels are useful evidence against ghosts.
            protected = _dilate(semantic, settings.protected_edge_radius)
            suppressible = envelope & ~protected
            attenuation = np.ones(matte.shape, dtype=np.float32)
            attenuation[suppressible] -= np.float32(settings.background_suppression) * (
                background_confidence[suppressible]
            )
            np.clip(attenuation, 0.0, 1.0, out=attenuation)
            fused *= attenuation

    np.nan_to_num(fused, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
    np.clip(fused, 0.0, 1.0, out=fused)
    return np.ascontiguousarray(fused, dtype=np.float32)


def _normalise_semantic_mask(mask: np.ndarray, threshold: float) -> np.ndarray:
    plane = np.asarray(mask).squeeze()
    if plane.ndim != 2:
        raise ValueError(f"semantic_mask must be one HxW plane; got {plane.shape}")
    if plane.dtype == np.bool_:
        return np.ascontiguousarray(plane)

    values = np.asarray(plane, dtype=np.float32)
    values = np.nan_to_num(values, nan=0.0, posinf=1.0, neginf=0.0)
    finite_max = float(values.max(initial=0.0))
    if finite_max <= 1.0:
        # SAM adapters commonly return uint8 masks containing either {0, 1}
        # or {0, 255}; the array dtype alone cannot distinguish those forms.
        scale = 1.0
    elif np.issubdtype(plane.dtype, np.integer):
        scale = finite_max
    elif finite_max > 1.0:
        scale = 255.0 if finite_max <= 255.0 else finite_max
    else:
        scale = 1.0
    return np.ascontiguousarray(values >= np.float32(threshold * scale))


def _normalise_alpha(alpha: np.ndarray) -> np.ndarray:
    source = np.asarray(alpha)
    matte = source.squeeze()
    if matte.ndim != 2:
        raise ValueError(f"alpha must be one HxW plane; got {matte.shape}")
    matte = np.asarray(matte, dtype=np.float32)
    matte = np.nan_to_num(matte, nan=0.0, posinf=1.0, neginf=0.0)
    if np.issubdtype(source.dtype, np.integer):
        maximum = float(np.iinfo(source.dtype).max)
        if maximum > 1.0:
            matte /= np.float32(maximum)
    elif float(matte.max(initial=0.0)) > 1.0:
        # Accommodate alpha PNGs decoded into a float array without silently
        # rescaling arbitrary logits.
        maximum = float(matte.max(initial=0.0))
        if maximum <= 255.0:
            matte /= np.float32(255.0)
    np.clip(matte, 0.0, 1.0, out=matte)
    return np.ascontiguousarray(matte, dtype=np.float32)


def _normalise_rgb(rgb: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.shape[:2] != shape:
        raise ValueError(f"rgb must have shape {shape + (3,)}; got {image.shape}")
    image = np.asarray(image, dtype=np.float32)
    image = np.nan_to_num(image, nan=0.0, posinf=255.0, neginf=0.0)
    if float(image.max(initial=0.0)) <= 1.0:
        image *= np.float32(255.0)
    np.clip(image, 0.0, 255.0, out=image)
    return np.ascontiguousarray(image)


def _semantic_envelope(semantic: np.ndarray, config: AlphaFusionConfig) -> np.ndarray:
    binary = semantic.astype(np.uint8) * np.uint8(255)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    enclosed = np.zeros(semantic.shape, dtype=np.uint8)
    if contours:
        cv2.drawContours(enclosed, contours, -1, 255, thickness=cv2.FILLED)

    if config.envelope_radius is None:
        height, width = semantic.shape
        diagonal = float(np.hypot(height, width))
        radius = int(round(diagonal * config.envelope_radius_ratio))
        radius = min(config.envelope_radius_cap, max(1, radius))
    else:
        radius = min(config.envelope_radius_cap, config.envelope_radius)
    return _dilate(enclosed > 0, radius)


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return np.ascontiguousarray(mask, dtype=bool)
    diameter = radius * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    expanded = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)
    return np.ascontiguousarray(expanded > 0)


def _background_confidence(
    rgb: np.ndarray,
    envelope: np.ndarray,
    config: AlphaFusionConfig,
) -> np.ndarray | None:
    """Estimate confidence of matching one coherent border background mode.

    Returning ``None`` is intentional when the border is heterogeneous.  It is
    safer to keep an alpha candidate than to apply an untrustworthy colour
    prior and lose a real thin structure.
    """

    height, width = envelope.shape
    border_width = int(round(min(height, width) * config.border_width_ratio))
    border_width = max(config.border_width_min, min(config.border_width_cap, border_width))

    border = np.zeros((height, width), dtype=bool)
    border[:border_width, :] = True
    border[-border_width:, :] = True
    border[:, :border_width] = True
    border[:, -border_width:] = True
    samples = rgb[border & ~envelope]
    if samples.shape[0] < 32:
        return None

    # Deterministic subsampling prevents large source images from creating an
    # unnecessary temporary array while retaining the whole border distribution.
    if samples.shape[0] > 100_000:
        stride = int(np.ceil(samples.shape[0] / 100_000.0))
        samples = samples[::stride]

    centre = np.median(samples, axis=0).astype(np.float32)
    absolute = np.abs(samples - centre)
    spread90 = np.percentile(absolute, 90.0, axis=0)
    if float(np.max(spread90)) > config.background_max_spread:
        return None

    mad = np.median(absolute, axis=0).astype(np.float32)
    scale = np.maximum(np.float32(1.4826) * mad, np.float32(config.background_scale_floor))
    robust_z = np.max(np.abs(rgb - centre) / scale, axis=2)
    confidence = (
        np.float32(config.background_zero_confidence_z) - robust_z
    ) / np.float32(
        config.background_zero_confidence_z - config.background_full_confidence_z
    )
    np.clip(confidence, 0.0, 1.0, out=confidence)
    return np.ascontiguousarray(confidence, dtype=np.float32)


__all__ = ["AlphaFusionConfig", "fuse_semantic_alpha"]
