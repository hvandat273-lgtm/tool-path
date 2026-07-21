"""High-resolution BiRefNet alpha inference with bounded-memory tiling.

This module is deliberately independent from the binary-mask segmenter.  Its
output is a floating-point alpha matte so downstream code can locate the
foreground boundary between pixels instead of first quantising it to uint8.

The model is loaded lazily and never downloaded by importing this module.  A
small injectable ``predictor`` is supported for deterministic, offline tests.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any, Literal

import cv2
import numpy as np


InferenceMode = Literal["auto", "resize", "tile", "dynamic"]
Precision = Literal["auto", "fp32", "fp16", "bf16"]
PatchPredictor = Callable[[np.ndarray], np.ndarray]

MODEL_ALIASES = {
    "hr": "ZhengPeng7/BiRefNet_HR",
    "dynamic": "ZhengPeng7/BiRefNet_dynamic",
}


def read_rgb_image(source: str | Path) -> np.ndarray:
    """Read an image as contiguous uint8 RGB, including Unicode Windows paths."""
    path = Path(source)
    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
    except OSError as error:
        raise FileNotFoundError(path) from error
    bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not decode image: {path}")
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def write_alpha_png16(destination: str | Path, alpha: np.ndarray) -> Path:
    """Write a float alpha matte to a loss-minimising 16-bit grayscale PNG."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    matte = _normalise_alpha(alpha)
    encoded_alpha = np.rint(matte * np.float32(65535.0)).astype(np.uint16)
    success, encoded = cv2.imencode(".png", encoded_alpha)
    if not success:
        raise OSError(f"OpenCV could not encode alpha PNG: {path}")
    encoded.tofile(str(path))
    return path


def _normalise_alpha(alpha: np.ndarray, shape: tuple[int, int] | None = None) -> np.ndarray:
    matte = np.asarray(alpha, dtype=np.float32).squeeze()
    if matte.ndim != 2:
        raise ValueError(f"Alpha predictor must return one HxW plane; got {matte.shape}")
    matte = np.nan_to_num(matte, nan=0.0, posinf=1.0, neginf=0.0)
    matte = np.clip(matte, 0.0, 1.0).astype(np.float32, copy=False)
    if shape is not None and matte.shape != shape:
        matte = cv2.resize(matte, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(matte, dtype=np.float32)


@dataclass
class BiRefNetAlphaSegmenter:
    """Run BiRefNet_HR or BiRefNet_dynamic and return a float32 alpha matte.

    ``tile`` mode runs overlapping crops and blends their soft predictions.
    ``resize`` preserves the full image context but uses a fixed square model
    input.  ``dynamic`` preserves aspect ratio and limits only the longest edge.
    In ``auto`` mode, images larger than ``tile_size`` are tiled.
    """

    model: str = "ZhengPeng7/BiRefNet_HR"
    device: str = "auto"
    precision: Precision = "auto"
    mode: InferenceMode = "auto"
    input_size: int = 2048
    tile_size: int = 2048
    overlap: int = 384
    allow_cpu_fallback: bool = True
    local_files_only: bool = False
    predictor: PatchPredictor | None = field(default=None, repr=False)
    name: str = field(init=False)
    _model: Any = field(default=None, init=False, repr=False)
    _torch: Any = field(default=None, init=False, repr=False)
    _resolved_device: str | None = field(default=None, init=False, repr=False)
    _resolved_precision: str | None = field(default=None, init=False, repr=False)
    _lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        self.model = MODEL_ALIASES.get(self.model.lower(), self.model)
        if self.mode not in {"auto", "resize", "tile", "dynamic"}:
            raise ValueError(f"Unsupported BiRefNet inference mode: {self.mode}")
        if self.precision not in {"auto", "fp32", "fp16", "bf16"}:
            raise ValueError(f"Unsupported BiRefNet precision: {self.precision}")
        if self.input_size < 64:
            raise ValueError("input_size must be at least 64 pixels")
        if self.tile_size < 64:
            raise ValueError("tile_size must be at least 64 pixels")
        if self.overlap < 0 or self.overlap >= self.tile_size:
            raise ValueError("overlap must satisfy 0 <= overlap < tile_size")
        self.name = f"birefnet:{self.model}"

    def predict(self, image: np.ndarray | str | Path) -> np.ndarray:
        """Return alpha in the original image size as finite float32 [0, 1]."""
        rgb = read_rgb_image(image) if isinstance(image, (str, Path)) else self._coerce_rgb(image)
        with self._lock:
            try:
                return self._predict_impl(rgb)
            except RuntimeError as error:
                if not self._is_cuda_oom(error):
                    raise
                if not self.allow_cpu_fallback or self._resolved_device != "cuda":
                    raise RuntimeError(
                        "BiRefNet exhausted CUDA memory. Reduce --tile-size or enable CPU fallback."
                    ) from error
                self._move_runtime_to_cpu()
                return self._predict_impl(rgb)

    def _predict_impl(self, rgb: np.ndarray) -> np.ndarray:
        height, width = rgb.shape[:2]
        selected_mode = self.mode
        if selected_mode == "auto":
            selected_mode = "tile" if max(height, width) > self.tile_size else (
                "dynamic" if self.model == MODEL_ALIASES["dynamic"] else "resize"
            )
        if selected_mode == "tile":
            return self._predict_tiled(rgb)
        if selected_mode == "dynamic":
            return self._predict_dynamic(rgb)
        return self._predict_resized(rgb)

    @staticmethod
    def _coerce_rgb(image: np.ndarray) -> np.ndarray:
        rgb = np.asarray(image)
        if rgb.ndim != 3 or rgb.shape[2] < 3:
            raise ValueError(f"Expected an HxWx3 RGB image; got {rgb.shape}")
        rgb = rgb[:, :, :3]
        if np.issubdtype(rgb.dtype, np.floating):
            maximum = float(np.nanmax(rgb)) if rgb.size else 0.0
            if maximum <= 1.0:
                rgb = rgb * 255.0
        return np.ascontiguousarray(np.clip(rgb, 0, 255).astype(np.uint8))

    def _predict_resized(self, rgb: np.ndarray) -> np.ndarray:
        original_shape = rgb.shape[:2]
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        alpha = self._predict_patch(resized)
        return _normalise_alpha(alpha, original_shape)

    def _predict_dynamic(self, rgb: np.ndarray) -> np.ndarray:
        original_shape = rgb.shape[:2]
        scale = min(1.0, self.input_size / max(original_shape))
        if scale < 1.0:
            width = max(1, int(round(original_shape[1] * scale)))
            height = max(1, int(round(original_shape[0] * scale)))
            working = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
        else:
            working = rgb
        alpha = self._predict_dynamic_patch(working)
        return _normalise_alpha(alpha, original_shape)

    def _predict_tiled(self, rgb: np.ndarray) -> np.ndarray:
        height, width = rgb.shape[:2]
        y_starts = self._tile_starts(height)
        x_starts = self._tile_starts(width)
        accumulated = np.zeros((height, width), dtype=np.float32)
        weights = np.zeros((height, width), dtype=np.float32)

        for top in y_starts:
            bottom = min(top + self.tile_size, height)
            for left in x_starts:
                right = min(left + self.tile_size, width)
                patch = rgb[top:bottom, left:right]
                # BiRefNet_HR is trained on a fixed square input.  Resize each
                # tile independently, then restore its soft matte before
                # blending.  The dynamic checkpoint deliberately skips this.
                if self.model == MODEL_ALIASES["dynamic"]:
                    alpha = self._predict_dynamic_patch(patch)
                else:
                    model_input = cv2.resize(
                        patch,
                        (self.input_size, self.input_size),
                        interpolation=cv2.INTER_AREA,
                    )
                    alpha = _normalise_alpha(self._predict_patch(model_input), patch.shape[:2])
                weight = self._tile_weight(
                    patch.shape[:2],
                    touches_top=top == 0,
                    touches_bottom=bottom == height,
                    touches_left=left == 0,
                    touches_right=right == width,
                )
                accumulated[top:bottom, left:right] += alpha * weight
                weights[top:bottom, left:right] += weight

        return np.divide(
            accumulated,
            np.maximum(weights, np.float32(1e-6)),
            dtype=np.float32,
        )

    def _tile_starts(self, length: int) -> list[int]:
        if length <= self.tile_size:
            return [0]
        stride = self.tile_size - self.overlap
        starts = list(range(0, max(1, length - self.tile_size + 1), stride))
        final = length - self.tile_size
        if not starts or starts[-1] != final:
            starts.append(final)
        return starts

    def _tile_weight(
        self,
        shape: tuple[int, int],
        *,
        touches_top: bool,
        touches_bottom: bool,
        touches_left: bool,
        touches_right: bool,
    ) -> np.ndarray:
        height, width = shape
        vertical = np.ones(height, dtype=np.float32)
        horizontal = np.ones(width, dtype=np.float32)
        self._apply_overlap_ramp(vertical, touches_top, touches_bottom)
        self._apply_overlap_ramp(horizontal, touches_left, touches_right)
        return vertical[:, None] * horizontal[None, :]

    def _apply_overlap_ramp(self, weights: np.ndarray, touches_start: bool, touches_end: bool) -> None:
        ramp_size = min(self.overlap, max(0, len(weights) // 2))
        if ramp_size == 0:
            return
        # Half a Hann window has zero derivative where the tile reaches full
        # confidence.  Keep a tiny non-zero edge for unusual sparse layouts.
        phase = np.linspace(0.0, np.pi, ramp_size, endpoint=False, dtype=np.float32)
        ramp = np.maximum(np.float32(1e-3), (np.float32(1.0) - np.cos(phase)) * np.float32(0.5))
        if not touches_start:
            weights[:ramp_size] *= ramp
        if not touches_end:
            weights[-ramp_size:] *= ramp[::-1]

    def _predict_patch(self, rgb: np.ndarray) -> np.ndarray:
        if self.predictor is not None:
            return self.predictor(rgb)
        self._ensure_runtime()
        assert self._torch is not None and self._model is not None
        torch = self._torch
        values = torch.from_numpy(np.ascontiguousarray(rgb)).to(
            device=self._resolved_device,
            dtype=self._torch_dtype(),
        )
        values = values.permute(2, 0, 1).unsqueeze(0).div_(255.0)
        mean = torch.tensor((0.485, 0.456, 0.406), device=values.device, dtype=values.dtype)[None, :, None, None]
        std = torch.tensor((0.229, 0.224, 0.225), device=values.device, dtype=values.dtype)[None, :, None, None]
        values = (values - mean) / std
        with torch.inference_mode():
            output = self._model(values)
            logits = self._extract_logits(output)
            alpha = logits.sigmoid().float().detach().cpu().numpy()
        return _normalise_alpha(alpha, rgb.shape[:2])

    def _predict_dynamic_patch(self, rgb: np.ndarray) -> np.ndarray:
        """Pad arbitrary dynamic inputs to a network-friendly stride, then crop."""
        height, width = rgb.shape[:2]
        stride = 32
        padded_height = max(256, ((height + stride - 1) // stride) * stride)
        padded_width = max(256, ((width + stride - 1) // stride) * stride)
        if (padded_height, padded_width) == (height, width):
            return _normalise_alpha(self._predict_patch(rgb), (height, width))
        padded = cv2.copyMakeBorder(
            rgb,
            0,
            padded_height - height,
            0,
            padded_width - width,
            borderType=cv2.BORDER_REFLECT_101,
        )
        alpha = _normalise_alpha(self._predict_patch(padded))
        return np.ascontiguousarray(alpha[:height, :width], dtype=np.float32)

    def _ensure_runtime(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForImageSegmentation
        except ImportError as error:
            raise RuntimeError(
                "BiRefNet requires PyTorch and Transformers. Install the optional "
                "BiRefNet dependencies before selecting this backend."
            ) from error

        requested = self.device.strip().lower()
        if requested not in {"auto", "cpu", "cuda"}:
            raise ValueError(f"Unsupported BiRefNet device: {self.device}")
        if requested == "cuda" and not torch.cuda.is_available():
            if not self.allow_cpu_fallback:
                raise RuntimeError("CUDA was requested for BiRefNet but is unavailable")
            requested = "cpu"
        resolved_device = "cuda" if requested == "auto" and torch.cuda.is_available() else requested
        if resolved_device == "auto":
            resolved_device = "cpu"
        resolved_precision = self.precision
        if resolved_precision == "auto":
            resolved_precision = "fp16" if resolved_device == "cuda" else "fp32"
        if resolved_device == "cpu" and resolved_precision == "fp16":
            resolved_precision = "fp32"

        model = AutoModelForImageSegmentation.from_pretrained(
            self.model,
            trust_remote_code=True,
            local_files_only=self.local_files_only,
        )
        self._torch = torch
        self._resolved_device = resolved_device
        self._resolved_precision = resolved_precision
        # Store the CPU model before transferring it.  If the transfer itself
        # runs out of VRAM, predict() can still move this instance back to CPU.
        self._model = model.eval()
        self._model = self._model.to(device=resolved_device, dtype=self._torch_dtype())
        self.name = f"birefnet:{self.model}:{resolved_device}:{resolved_precision}"

    def _torch_dtype(self) -> Any:
        assert self._torch is not None
        if self._resolved_precision == "fp16":
            return self._torch.float16
        if self._resolved_precision == "bf16":
            return self._torch.bfloat16
        return self._torch.float32

    @classmethod
    def _extract_logits(cls, output: Any) -> Any:
        if hasattr(output, "logits"):
            return cls._extract_logits(output.logits)
        if isinstance(output, dict):
            for key in ("logits", "preds", "prediction", "out"):
                if key in output:
                    return cls._extract_logits(output[key])
            if output:
                last_key = next(reversed(output))
                return cls._extract_logits(output[last_key])
        if isinstance(output, (list, tuple)) and output:
            return cls._extract_logits(output[-1])
        if hasattr(output, "ndim"):
            if output.ndim == 3:
                return output[:, None, :, :]
            if output.ndim == 4:
                return output
        raise RuntimeError("BiRefNet returned an unsupported prediction structure")

    def _is_cuda_oom(self, error: RuntimeError) -> bool:
        return self._resolved_device == "cuda" and "out of memory" in str(error).lower()

    def _move_runtime_to_cpu(self) -> None:
        assert self._torch is not None and self._model is not None
        self._model = self._model.to(device="cpu", dtype=self._torch.float32)
        self._resolved_device = "cpu"
        self._resolved_precision = "fp32"
        self._torch.cuda.empty_cache()
        self.name = f"birefnet:{self.model}:cpu:fp32-fallback"
