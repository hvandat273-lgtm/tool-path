from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Protocol

import cv2
import numpy as np

from app.schemas import PromptBox, PromptPoint


class SegmentationBackend(Protocol):
    name: str

    def segment(
        self,
        image: np.ndarray,
        mode: str,
        points: list[PromptPoint],
        box: PromptBox | None,
    ) -> "SegmentationOutput | np.ndarray": ...


@dataclass
class SegmentationOutput:
    mask: np.ndarray
    confidence: float | None = None
    # Optional soft foreground matte used by the sub-pixel vector stage.
    # ``mask`` remains uint8 for the existing API/Photoshop preview.
    alpha: np.ndarray | None = None


@dataclass
class Sam2Segmenter:
    """Official SAM 2.1 image predictor loaded only from an explicit checkpoint."""

    checkpoint: str
    model_config: str
    device: str = "auto"
    name: str = field(init=False)
    _lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        if not Path(self.checkpoint).is_file():
            raise FileNotFoundError(f"SAM 2.1 checkpoint not found: {self.checkpoint}")
        try:
            import torch
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as error:
            raise RuntimeError(
                "SAM 2.1 was requested but its official package/PyTorch is not installed. "
                "See ai-engine/README.md."
            ) from error

        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._torch = torch
        self._model = build_sam2(self.model_config, self.checkpoint, device=self.device)
        self._predictor = SAM2ImagePredictor(self._model)
        self._automatic_generator = SAM2AutomaticMaskGenerator(
            self._model,
            points_per_side=32,
            pred_iou_thresh=0.88,
            stability_score_thresh=0.95,
            min_mask_region_area=64,
        )
        self.name = f"sam2.1:{Path(self.checkpoint).stem}:{self.device}"

    def segment(
        self,
        image: np.ndarray,
        mode: str,
        points: list[PromptPoint],
        box: PromptBox | None,
    ) -> SegmentationOutput:
        rgb = np.ascontiguousarray(image[:, :, :3])
        point_coordinates = np.asarray([[point.x, point.y] for point in points], dtype=np.float32) if points else None
        point_labels = np.asarray([1 if point.label == "foreground" else 0 for point in points], dtype=np.int32) if points else None
        box_array = np.asarray([box.left, box.top, box.right, box.bottom], dtype=np.float32) if box else None

        # The predictor caches image embeddings and is not thread-safe.
        with self._lock, self._torch.inference_mode():
            if mode == "auto" and point_coordinates is None and box_array is None:
                candidates = self._automatic_generator.generate(rgb)
                if not candidates:
                    raise ValueError("SAM 2.1 automatic mask generation returned no subject")
                height, width = rgb.shape[:2]
                image_area = height * width

                def subject_score(candidate: dict) -> float:
                    x, y, box_width, box_height = candidate["bbox"]
                    touches_border = x <= 1 or y <= 1 or x + box_width >= width - 1 or y + box_height >= height - 1
                    area_ratio = float(candidate["area"]) / image_area
                    useful_area = min(area_ratio, 0.65) / 0.65
                    return (
                        float(candidate.get("predicted_iou", 0.0))
                        * float(candidate.get("stability_score", 0.0))
                        * (0.25 + 0.75 * useful_area)
                        * (0.35 if touches_border else 1.0)
                    )

                selected = max(candidates, key=subject_score)
                confidence = subject_score(selected)
                return SegmentationOutput(
                    mask=np.where(selected["segmentation"], 255, 0).astype(np.uint8),
                    confidence=float(np.clip(confidence, 0.0, 1.0)),
                )
            self._predictor.set_image(rgb)
            masks, scores, low_res_logits = self._predictor.predict(
                point_coords=point_coordinates,
                point_labels=point_labels,
                box=box_array,
                multimask_output=True,
                return_logits=False,
            )
        if point_coordinates is not None and point_labels is not None:
            # The predictor's IoU score alone can prefer a mask that ignores a
            # deliberate background click (for example, a hole in a ring).
            # Prompt consistency is therefore part of candidate ranking.
            prompt_x = np.clip(np.rint(point_coordinates[:, 0]).astype(int), 0, rgb.shape[1] - 1)
            prompt_y = np.clip(np.rint(point_coordinates[:, 1]).astype(int), 0, rgb.shape[0] - 1)
            consistency = []
            for candidate in masks:
                observed = candidate[prompt_y, prompt_x]
                consistency.append(float(np.mean(observed == (point_labels == 1))))
            combined_scores = np.asarray(scores, dtype=np.float32) * 0.65 + np.asarray(consistency, dtype=np.float32) * 0.35
            best = int(np.argmax(combined_scores))
            confidence = float(np.clip(combined_scores[best], 0.0, 1.0))
        else:
            best = int(np.argmax(scores))
            confidence = float(np.clip(scores[best], 0.0, 1.0))
        constrained = self._apply_background_prompts(rgb, masks[best], points)
        alpha = self._soft_alpha_from_logits(
            low_res_logits, best, masks[best], constrained, rgb.shape[:2]
        )
        return SegmentationOutput(
            mask=np.where(constrained, 255, 0).astype(np.uint8),
            confidence=confidence,
            alpha=alpha,
        )

    @staticmethod
    def _soft_alpha_from_logits(
        low_res_logits: np.ndarray | None,
        index: int,
        model_mask: np.ndarray,
        constrained: np.ndarray,
        shape: tuple[int, int],
    ) -> np.ndarray | None:
        """Upsample the winning candidate's logits into a soft probability map.

        The 0.5 level of this map is the decoder's own boundary, so marching
        squares on it yields the same geometry as the binary mask but with a
        smooth sub-pixel contour instead of pixel staircase noise
        (PLAN_HAND_STYLE_QUALITY Phase 1.2).
        """
        if low_res_logits is None:
            return None
        logits = np.asarray(low_res_logits)[index].astype(np.float32)
        if logits.ndim != 2:
            return None
        probability = 1.0 / (1.0 + np.exp(-logits))
        height, width = shape
        probability = cv2.resize(probability, (width, height), interpolation=cv2.INTER_CUBIC)
        probability = np.clip(probability, 0.0, 1.0)
        # Remove-click flood fills are authoritative: a hole carved out of the
        # model mask must not survive in the soft matte.
        carved = np.asarray(model_mask, dtype=bool) & ~np.asarray(constrained, dtype=bool)
        if carved.any():
            probability[carved] = 0.0
        return np.ascontiguousarray(probability, dtype=np.float32)

    @staticmethod
    def _apply_background_prompts(image: np.ndarray, mask: np.ndarray, points: list[PromptPoint]) -> np.ndarray:
        """Make Remove clicks authoritative for holes missed by the base mask."""
        constrained = mask.astype(bool).copy()
        background_points = [point for point in points if point.label == "background"]
        if not background_points:
            return constrained
        bgr = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2BGR)
        height, width = constrained.shape
        for point in background_points:
            x = int(np.clip(round(point.x), 0, width - 1))
            y = int(np.clip(round(point.y), 0, height - 1))
            # An external background click is already represented as zero in
            # the model mask. Only flood-fill when the click landed inside a
            # predicted foreground region (the intended hole/subtract case).
            if not constrained[y, x]:
                continue
            flood_mask = np.zeros((height + 2, width + 2), dtype=np.uint8)
            # Flood in color space finds the continuous background region. A
            # product edge stops this fill, so an interior ring hole is removed
            # without erasing the exterior subject.
            cv2.floodFill(
                bgr.copy(),
                flood_mask,
                (x, y),
                (0, 0, 0),
                loDiff=(18, 18, 18),
                upDiff=(18, 18, 18),
                flags=cv2.FLOODFILL_MASK_ONLY | 4 | (255 << 8),
            )
            constrained[(flood_mask[1:-1, 1:-1] > 0) & constrained] = False
        return constrained


@dataclass
class HybridSam2BiRefNetSegmenter:
    """SAM2 chooses the subject; BiRefNet_HR supplies its soft HR boundary."""

    semantic: Sam2Segmenter
    birefnet_model: str = "hr"
    birefnet_device: str = "auto"
    birefnet_precision: str = "auto"
    birefnet_mode: str = "tile"
    birefnet_input_size: int = 1536
    birefnet_tile_size: int = 1536
    birefnet_overlap: int = 320
    name: str = field(init=False)
    _alpha_segmenter: object = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # Optional dependencies and model weights remain lazy; merely starting
        # the local API never downloads BiRefNet.
        from app.segmentation.birefnet import BiRefNetAlphaSegmenter

        self._alpha_segmenter = BiRefNetAlphaSegmenter(
            model=self.birefnet_model,
            device=self.birefnet_device,
            precision=self.birefnet_precision,
            mode=self.birefnet_mode,
            input_size=self.birefnet_input_size,
            tile_size=self.birefnet_tile_size,
            overlap=self.birefnet_overlap,
        )
        self.name = f"{self.semantic.name}+birefnet:{self.birefnet_model}"

    def segment(
        self,
        image: np.ndarray,
        mode: str,
        points: list[PromptPoint],
        box: PromptBox | None,
    ) -> SegmentationOutput:
        from app.segmentation.alpha_fusion import AlphaFusionConfig, fuse_semantic_alpha

        semantic = self.semantic.segment(image, mode, points, box)
        alpha = self._alpha_segmenter.predict(image)  # type: ignore[attr-defined]
        fused = fuse_semantic_alpha(
            semantic.mask,
            alpha,
            image,
            config=AlphaFusionConfig(
                background_suppression=float(os.environ.get("AUTO_PATH_BACKGROUND_SUPPRESSION", "0"))
            ),
        )
        mask = np.where(fused >= 0.5, 255, 0).astype(np.uint8)
        self.name = f"{self.semantic.name}+{self._alpha_segmenter.name}"  # type: ignore[attr-defined]
        return SegmentationOutput(mask=mask, confidence=semantic.confidence, alpha=fused)


@dataclass
class HeuristicGrabCutSegmenter:
    """Offline baseline for product shots; replace with SAM2/BiRefNet adapter."""

    name: str = "opencv-grabcut-fallback"

    def segment(
        self,
        image: np.ndarray,
        mode: str,
        points: list[PromptPoint],
        box: PromptBox | None,
    ) -> SegmentationOutput:
        height, width = image.shape[:2]
        bgr = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2BGR)
        mask = np.full((height, width), cv2.GC_BGD, dtype=np.uint8)
        margin_x = max(1, round(width * 0.04))
        margin_y = max(1, round(height * 0.04))
        if box:
            left, top, right, bottom = self._clip_box(box, width, height)
        else:
            left, top, right, bottom = margin_x, margin_y, width - margin_x, height - margin_y
        mask[top:bottom, left:right] = cv2.GC_PR_FGD

        radius = max(3, round(min(width, height) * 0.012))
        for prompt in points:
            x, y = self._clip_point(prompt.x, prompt.y, width, height)
            value = cv2.GC_FGD if prompt.label == "foreground" else cv2.GC_BGD
            cv2.circle(mask, (x, y), radius, value, -1)

        background_model = np.zeros((1, 65), np.float64)
        foreground_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(bgr, mask, None, background_model, foreground_model, 4, cv2.GC_INIT_WITH_MASK)
            binary = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        except cv2.error:
            binary = self._border_distance_fallback(bgr)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        return SegmentationOutput(mask=self._select_component(binary, points), confidence=None)

    @staticmethod
    def _clip_point(x: float, y: float, width: int, height: int) -> tuple[int, int]:
        return int(np.clip(round(x), 0, width - 1)), int(np.clip(round(y), 0, height - 1))

    def _clip_box(self, box: PromptBox, width: int, height: int) -> tuple[int, int, int, int]:
        left, top = self._clip_point(box.left, box.top, width, height)
        right, bottom = self._clip_point(box.right, box.bottom, width, height)
        return min(left, right), min(top, bottom), max(left + 1, right), max(top + 1, bottom)

    @staticmethod
    def _border_distance_fallback(bgr: np.ndarray) -> np.ndarray:
        border = np.concatenate((bgr[0], bgr[-1], bgr[:, 0], bgr[:, -1]))
        background = np.median(border.astype(np.float32), axis=0)
        distance = np.linalg.norm(bgr.astype(np.float32) - background, axis=2)
        threshold = max(12.0, float(np.percentile(distance, 65)))
        return np.where(distance > threshold, 255, 0).astype(np.uint8)

    def _select_component(self, binary: np.ndarray, points: list[PromptPoint]) -> np.ndarray:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if count <= 1:
            return binary
        for point in points:
            if point.label == "foreground":
                x, y = self._clip_point(point.x, point.y, binary.shape[1], binary.shape[0])
                component = labels[y, x]
                if component:
                    return np.where(labels == component, 255, 0).astype(np.uint8)
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return np.where(labels == largest, 255, 0).astype(np.uint8)


@dataclass
class BiRefNetSegmenter:
    """Automatic high-resolution matting segmenter — the default flow.

    BiRefNet_HR needs no prompts and returns a clean silhouette plus a soft
    alpha matte that the sub-pixel vector stage traces directly. It replaced
    SAM as the production default because SAM's binary boundary is unreliable
    on thin metal hardware and organic edges, where BiRefNet keeps ring holes
    and fine structure clean (PLAN_HAND_STYLE_QUALITY Phase 3).
    """

    model: str = "hr"
    device: str = "auto"
    precision: str = "auto"
    mode: str = "auto"
    input_size: int = 2048
    tile_size: int = 2048
    overlap: int = 384
    name: str = field(init=False)
    _alpha: object = field(init=False, repr=False)

    def __post_init__(self) -> None:
        from app.segmentation.birefnet import BiRefNetAlphaSegmenter

        self._alpha = BiRefNetAlphaSegmenter(
            model=self.model,
            device=self.device,
            precision=self.precision,
            mode=self.mode,
            input_size=self.input_size,
            tile_size=self.tile_size,
            overlap=self.overlap,
        )
        self.name = self._alpha.name

    def segment(
        self,
        image: np.ndarray,
        mode: str,
        points: list[PromptPoint],
        box: PromptBox | None,
    ) -> SegmentationOutput:
        # BiRefNet is prompt-free; click/box hints are ignored by design.
        rgb = np.ascontiguousarray(image[:, :, :3])
        alpha = self._alpha.predict(rgb)  # type: ignore[attr-defined]
        alpha = np.asarray(alpha, dtype=np.float32)
        if alpha.shape != rgb.shape[:2]:
            alpha = cv2.resize(alpha, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        alpha = np.clip(alpha, 0.0, 1.0)
        mask = np.where(alpha >= 0.5, 255, 0).astype(np.uint8)
        self.name = self._alpha.name  # type: ignore[attr-defined]
        return SegmentationOutput(mask=mask, confidence=None, alpha=alpha)


def _create_birefnet_segmenter() -> "BiRefNetSegmenter":
    return BiRefNetSegmenter(
        model=os.environ.get("AUTO_PATH_BIREFNET_MODEL", "hr").strip(),
        device=os.environ.get("AUTO_PATH_BIREFNET_DEVICE", "auto").strip().lower(),
        precision=os.environ.get("AUTO_PATH_BIREFNET_PRECISION", "auto").strip().lower(),
        mode=os.environ.get("AUTO_PATH_BIREFNET_MODE", "auto").strip().lower(),
        input_size=int(os.environ.get("AUTO_PATH_BIREFNET_INPUT_SIZE", "2048")),
        tile_size=int(os.environ.get("AUTO_PATH_BIREFNET_TILE_SIZE", "2048")),
        overlap=int(os.environ.get("AUTO_PATH_BIREFNET_OVERLAP", "384")),
    )


def create_segmenter() -> SegmentationBackend:
    # BiRefNet_HR is the default production segmenter; "auto" prefers it and
    # degrades to the offline OpenCV baseline only when the DL runtime is
    # absent, preserving the repo's run-without-downloads contract.
    backend = os.environ.get("AUTO_PATH_SEGMENTER", "auto").strip().lower()
    checkpoint = os.environ.get("AUTO_PATH_SAM2_CHECKPOINT", "").strip()
    model_config = os.environ.get("AUTO_PATH_SAM2_CONFIG", "").strip()
    if backend in {"birefnet", "birefnet_hr", "birefnet-hr"}:
        return _create_birefnet_segmenter()
    if backend == "auto":
        # Prefer BiRefNet; fall back to the offline OpenCV baseline only if the
        # deep-learning runtime is unavailable in this environment.
        import importlib.util as _il

        runtime_ready = all(
            _il.find_spec(name) is not None for name in ("torch", "transformers", "timm")
        )
        if runtime_ready:
            try:
                return _create_birefnet_segmenter()
            except Exception:
                return HeuristicGrabCutSegmenter()
        return HeuristicGrabCutSegmenter()
    if backend in {"hybrid", "sam2-birefnet", "sam2+birefnet"}:
        if not checkpoint or not model_config:
            raise RuntimeError("Hybrid SAM2+BiRefNet requires AUTO_PATH_SAM2_CHECKPOINT and AUTO_PATH_SAM2_CONFIG")
        semantic = Sam2Segmenter(
            checkpoint=checkpoint,
            model_config=model_config,
            device=os.environ.get("AUTO_PATH_DEVICE", "auto").strip().lower(),
        )
        return HybridSam2BiRefNetSegmenter(
            semantic=semantic,
            birefnet_model=os.environ.get("AUTO_PATH_BIREFNET_MODEL", "hr").strip(),
            birefnet_device=os.environ.get("AUTO_PATH_BIREFNET_DEVICE", "auto").strip().lower(),
            birefnet_precision=os.environ.get("AUTO_PATH_BIREFNET_PRECISION", "auto").strip().lower(),
            birefnet_mode=os.environ.get("AUTO_PATH_BIREFNET_MODE", "tile").strip().lower(),
            birefnet_input_size=int(os.environ.get("AUTO_PATH_BIREFNET_INPUT_SIZE", "1536")),
            birefnet_tile_size=int(os.environ.get("AUTO_PATH_BIREFNET_TILE_SIZE", "1536")),
            birefnet_overlap=int(os.environ.get("AUTO_PATH_BIREFNET_OVERLAP", "320")),
        )
    if backend == "sam2" or (backend == "auto" and checkpoint and model_config):
        if not checkpoint or not model_config:
            raise RuntimeError("SAM 2.1 requires AUTO_PATH_SAM2_CHECKPOINT and AUTO_PATH_SAM2_CONFIG")
        return Sam2Segmenter(
            checkpoint=checkpoint,
            model_config=model_config,
            device=os.environ.get("AUTO_PATH_DEVICE", "auto").strip().lower(),
        )
    if backend != "opencv":
        raise RuntimeError(f"Unsupported AUTO_PATH_SEGMENTER: {backend}")
    return HeuristicGrabCutSegmenter()
