from __future__ import annotations

import cv2
import numpy as np


def offset_mask(mask: np.ndarray, offset_px: float) -> np.ndarray:
    """Positive expands foreground; negative contracts it before final vector fit."""
    amount = int(round(abs(offset_px)))
    if amount == 0:
        return mask.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (amount * 2 + 1, amount * 2 + 1))
    operation = cv2.dilate if offset_px > 0 else cv2.erode
    return operation(mask, kernel, iterations=1)
