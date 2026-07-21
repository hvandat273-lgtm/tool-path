"""Generate deterministic product-like fixtures and evaluate the full local pipeline.

The fixtures have known raster ground truth, so this measures segmentation and
vector path geometry without claiming that synthetic shapes replace a real
retoucher benchmark.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from app.schemas import Bounds, ImagePayload, PromptPoint, VectorizeRequest
from app.segmentation.adapter import SegmentationOutput, create_segmenter
from app.vectorize.vectorize import _boundary_p95, vectorize_mask


def canvas() -> np.ndarray:
    image = np.full((512, 512, 3), (242, 242, 238), dtype=np.uint8)
    image += np.linspace(0, 9, image.shape[1], dtype=np.uint8)[None, :, None]
    return image


def bottle_fixture() -> tuple[np.ndarray, np.ndarray, list[PromptPoint]]:
    image, mask = canvas(), np.zeros((512, 512), np.uint8)
    # Soft shadow stays outside the clipping path.
    cv2.ellipse(image, (260, 433), (142, 21), 0, 0, 360, (215, 215, 211), -1, cv2.LINE_AA)
    outline = np.array([[178, 392], [178, 184], [205, 152], [205, 96], [314, 96], [314, 152], [344, 184], [344, 392]], np.int32)
    cv2.fillPoly(mask, [outline], 255)
    cv2.fillPoly(image, [outline], (41, 69, 118), lineType=cv2.LINE_AA)
    cv2.rectangle(image, (206, 97), (313, 151), (29, 43, 65), -1, cv2.LINE_AA)
    cv2.rectangle(image, (190, 208), (332, 226), (204, 72, 55), -1, cv2.LINE_AA)
    cv2.line(image, (202, 190), (202, 380), (111, 151, 206), 7, cv2.LINE_AA)
    return image, mask, [PromptPoint(x=258, y=285, label="foreground"), PromptPoint(x=30, y=30, label="background")]


def ring_fixture() -> tuple[np.ndarray, np.ndarray, list[PromptPoint]]:
    image, mask = canvas(), np.zeros((512, 512), np.uint8)
    cv2.ellipse(image, (258, 407), (137, 18), 0, 0, 360, (215, 215, 211), -1, cv2.LINE_AA)
    cv2.circle(mask, (256, 250), 150, 255, -1)
    cv2.circle(mask, (256, 250), 67, 0, -1)
    cv2.circle(image, (256, 250), 150, (177, 134, 40), -1, cv2.LINE_AA)
    cv2.circle(image, (256, 250), 67, (244, 244, 240), -1, cv2.LINE_AA)
    cv2.circle(image, (256, 250), 108, (211, 175, 74), 15, cv2.LINE_AA)
    return image, mask, [
        PromptPoint(x=364, y=250, label="foreground"),
        PromptPoint(x=256, y=112, label="foreground"),
        PromptPoint(x=256, y=250, label="background"),
    ]


def concave_fixture() -> tuple[np.ndarray, np.ndarray, list[PromptPoint]]:
    image, mask = canvas(), np.zeros((512, 512), np.uint8)
    points = np.array([[95, 144], [217, 144], [238, 108], [292, 108], [316, 144], [420, 144], [420, 240], [379, 240], [379, 337], [420, 337], [420, 402], [92, 402], [92, 337], [135, 337], [135, 240], [95, 240]], np.int32)
    cv2.fillPoly(mask, [points], 255)
    cv2.fillPoly(image, [points], (72, 96, 91), lineType=cv2.LINE_AA)
    cv2.circle(mask, (257, 274), 33, 0, -1)
    cv2.circle(image, (257, 274), 33, (244, 244, 240), -1, cv2.LINE_AA)
    cv2.rectangle(image, (104, 160), (407, 182), (125, 165, 156), -1, cv2.LINE_AA)
    return image, mask, [PromptPoint(x=180, y=195, label="foreground"), PromptPoint(x=257, y=274, label="background")]


def payload(width: int, height: int) -> ImagePayload:
    return ImagePayload(
        width=width,
        height=height,
        originalWidth=width,
        originalHeight=height,
        sourceBounds=Bounds(left=0, top=0, width=width, height=height),
        pyramidLevel=0,
        channels=3,
        componentSize=8,
        encoding="base64-raw-chunky",
        data="AA==",
    )


def main() -> None:
    output_dir = Path(os.environ.get("AUTO_PATH_EVAL_DIR", "artifacts/sam2-evaluation"))
    output_dir.mkdir(parents=True, exist_ok=True)
    backend = create_segmenter()
    options = VectorizeRequest(offsetPx=0, anchorDensity="normal", accuracy="maximum", keepHoles=True, minComponentArea=8)
    fixtures = {"bottle": bottle_fixture, "ring": ring_fixture, "concave": concave_fixture}
    report: list[dict] = []

    for name, build in fixtures.items():
        image, truth, prompts = build()
        segmentation = backend.segment(image, "click", prompts, None)
        if isinstance(segmentation, SegmentationOutput):
            predicted, confidence = segmentation.mask, segmentation.confidence
        else:
            predicted, confidence = segmentation, None
        intersection = np.count_nonzero((predicted > 0) & (truth > 0))
        union = np.count_nonzero((predicted > 0) | (truth > 0))
        vector = vectorize_mask(predicted, payload(image.shape[1], image.shape[0]), options, name, image, backend.name, confidence)
        item = {
            "name": name,
            "segmentationIoU": round(intersection / union if union else 0.0, 4),
            "segmentationBoundaryP95": round(_boundary_p95(truth, predicted), 3),
            "pathBoundaryP95": vector["quality"]["boundaryErrorP95"],
            "anchors": vector["quality"]["anchorCount"],
            "operations": [path["operation"] for path in vector["paths"]],
            "model": backend.name,
            "confidence": confidence,
            "warnings": vector["quality"]["warnings"],
        }
        report.append(item)
        cv2.imwrite(str(output_dir / f"{name}-input.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(output_dir / f"{name}-ground-truth.png"), truth)
        cv2.imwrite(str(output_dir / f"{name}-mask.png"), predicted)
        (output_dir / f"{name}-path.json").write_text(json.dumps(vector, indent=2), encoding="utf-8")

    (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
