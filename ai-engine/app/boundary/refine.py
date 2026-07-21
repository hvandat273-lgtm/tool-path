from __future__ import annotations

import cv2
import numpy as np


def refine_mask_to_image_edges(mask: np.ndarray, image: np.ndarray | None, accuracy: str) -> np.ndarray:
    """Snap a model mask to local color edges inside a narrow topology-safe band."""
    binary = np.where(mask > 127, 255, 0).astype(np.uint8)
    if image is None or accuracy == "fast" or min(binary.shape) < 8:
        return binary

    band_radius = 2 if accuracy == "balanced" else 4
    iterations = 1 if accuracy == "balanced" else 3
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (band_radius * 2 + 1, band_radius * 2 + 1))
    eroded = cv2.erode(binary, kernel)
    dilated = cv2.dilate(binary, kernel)

    grabcut_mask = np.full(binary.shape, cv2.GC_BGD, dtype=np.uint8)
    grabcut_mask[(dilated > 0) & (binary == 0)] = cv2.GC_PR_BGD
    grabcut_mask[(binary > 0) & (eroded == 0)] = cv2.GC_PR_FGD
    grabcut_mask[eroded > 0] = cv2.GC_FGD
    background_model = np.zeros((1, 65), np.float64)
    foreground_model = np.zeros((1, 65), np.float64)
    bgr = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2BGR)
    try:
        cv2.grabCut(
            bgr,
            grabcut_mask,
            None,
            background_model,
            foreground_model,
            iterations,
            cv2.GC_INIT_WITH_MASK,
        )
    except cv2.error:
        return binary
    refined = np.where(
        (grabcut_mask == cv2.GC_FGD) | (grabcut_mask == cv2.GC_PR_FGD),
        255,
        0,
    ).astype(np.uint8)
    # Never allow refinement to jump beyond the narrow band supplied by the
    # segmentation model; this protects holes and neighboring objects.
    refined[dilated == 0] = 0
    refined[eroded > 0] = 255
    return refined


def low_confidence_boundary_boxes(mask: np.ndarray, image: np.ndarray | None, maximum_boxes: int = 12) -> list[tuple[int, int, int, int]]:
    if image is None:
        return []
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2GRAY)
    gradient_x = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
    gradient_y = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
    magnitude = cv2.magnitude(gradient_x, gradient_y)
    boundary = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    values = magnitude[boundary]
    if values.size == 0:
        return []
    threshold = max(24.0, float(np.percentile(values, 22)))
    weak = np.where(boundary & (magnitude <= threshold), 255, 0).astype(np.uint8)
    weak = cv2.dilate(weak, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    count, _, stats, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
    boxes = [
        (int(row[cv2.CC_STAT_LEFT]), int(row[cv2.CC_STAT_TOP]), int(row[cv2.CC_STAT_WIDTH]), int(row[cv2.CC_STAT_HEIGHT]))
        for row in stats[1:]
        if row[cv2.CC_STAT_AREA] >= 12
    ]
    return sorted(boxes, key=lambda box: box[2] * box[3], reverse=True)[:maximum_boxes]
