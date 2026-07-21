"""Run one user-supplied RGB/JPEG image through SAM2 and the vector pipeline."""
from __future__ import annotations

import base64
import gc
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.schemas import Bounds, ImagePayload, PromptBox, PromptPoint, VectorizeRequest
from app.segmentation.adapter import SegmentationOutput, create_segmenter
from app.segmentation.alpha_fusion import AlphaFusionConfig, fuse_semantic_alpha
from app.segmentation.birefnet import BiRefNetAlphaSegmenter, write_alpha_png16
from app.vectorize.validate import sample_cubic_path
from app.vectorize.vectorize import vectorize_mask


def load_alpha(path: str | Path) -> np.ndarray:
    source = Path(path)
    if source.suffix.lower() == ".npy":
        alpha = np.load(source, allow_pickle=False)
    else:
        encoded = np.fromfile(str(source), dtype=np.uint8)
        alpha = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
        if alpha is None or alpha.ndim != 2:
            raise ValueError(f"Could not decode single-channel alpha: {source}")
        divisor = 65535.0 if alpha.dtype == np.uint16 else 255.0
        alpha = alpha.astype(np.float32) / np.float32(divisor)
    alpha = np.asarray(alpha, dtype=np.float32).squeeze()
    if alpha.ndim != 2:
        raise ValueError(f"Alpha must be HxW, got {alpha.shape}")
    return np.ascontiguousarray(np.clip(alpha, 0.0, 1.0), dtype=np.float32)


def release_cuda_models() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def recover_thin_details(mask: np.ndarray, image: np.ndarray) -> np.ndarray:
    """Recover dark narrow structures inside a SAM object on a bright background."""
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2GRAY)
    local_background = cv2.GaussianBlur(gray, (0, 0), 5.0)
    dark_ridge = local_background.astype(np.int16) - gray.astype(np.int16)
    dark_limit = int(os.environ.get("AUTO_PATH_THIN_DETAIL_DARK_LIMIT", "205"))
    contrast_limit = int(os.environ.get("AUTO_PATH_THIN_DETAIL_CONTRAST", "4"))
    region = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    recovered = (
        ((gray < dark_limit) | ((dark_ridge > contrast_limit) & (gray < 246)))
        & region
    ).astype(np.uint8) * 255
    return cv2.morphologyEx(
        recovered,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )


def svg_from_result(result: dict) -> str:
    def fmt(value: float) -> str:
        return f"{value:.3f}".rstrip("0").rstrip(".")

    paths = []
    for path in result["paths"]:
        points = path["points"]
        if not points:
            continue
        commands = [f"M {fmt(points[0]['anchor'][0])} {fmt(points[0]['anchor'][1])}"]
        for index, current in enumerate(points):
            following = points[(index + 1) % len(points)]
            commands.append(
                "C "
                f"{fmt(current['right'][0])} {fmt(current['right'][1])} "
                f"{fmt(following['left'][0])} {fmt(following['left'][1])} "
                f"{fmt(following['anchor'][0])} {fmt(following['anchor'][1])}"
            )
        commands.append("Z")
        paths.append(" ".join(commands))
    metadata = json.dumps(result["metadata"], ensure_ascii=False).replace("&", "&amp;").replace("<", "&lt;")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{result["width"]}" height="{result["height"]}" '
        f'viewBox="0 0 {result["width"]} {result["height"]}"><metadata>{metadata}</metadata>'
        f'<path fill="#000" fill-rule="evenodd" d="{" ".join(paths)}"/></svg>'
    )


def main() -> None:
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\Users\Admin\Downloads\334272332_1397246807688832_3952739380552732117_n.jpg")
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("artifacts/user-dog")
    output.mkdir(parents=True, exist_ok=True)
    # cv2.imread on Windows can fail for Unicode paths depending on the active
    # code page. Read bytes with Python/NumPy, then decode in memory.
    encoded_source = np.fromfile(str(source), dtype=np.uint8)
    bgr = cv2.imdecode(encoded_source, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(source)
    original_image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    original_height, original_width = original_image.shape[:2]
    maximum_analysis_edge = max(512, min(4096, int(os.environ.get("AUTO_PATH_MAX_ANALYSIS_EDGE", "4096"))))
    analysis_scale = min(1.0, maximum_analysis_edge / max(original_width, original_height))
    if analysis_scale < 1.0:
        width = max(1, int(round(original_width * analysis_scale)))
        height = max(1, int(round(original_height * analysis_scale)))
        image = cv2.resize(original_image, (width, height), interpolation=cv2.INTER_AREA)
    else:
        image = original_image
        height, width = image.shape[:2]

    prompt_json = os.environ.get("AUTO_PATH_PROMPTS_JSON")
    if prompt_json:
        prompt_values = json.loads(prompt_json)
        prompts = [
            PromptPoint(
                x=float(value["x"]) * width / original_width,
                y=float(value["y"]) * height / original_height,
                label=value["label"],
            )
            for value in prompt_values
        ]
    else:
        # Default coordinates target the original 720x960 dog fixture.
        prompts = [
            PromptPoint(x=390, y=315, label="foreground"),
            PromptPoint(x=200, y=365, label="foreground"),
            PromptPoint(x=310, y=700, label="foreground"),
            PromptPoint(x=660, y=780, label="background"),
            PromptPoint(x=65, y=820, label="background"),
            PromptPoint(x=650, y=80, label="background"),
        ]
    box_json = os.environ.get("AUTO_PATH_BOX_JSON")
    prompt_box: PromptBox | None = None
    if box_json:
        box_value = json.loads(box_json)
        prompt_box = PromptBox(
            left=float(box_value["left"]) * width / original_width,
            top=float(box_value["top"]) * height / original_height,
            right=float(box_value["right"]) * width / original_width,
            bottom=float(box_value["bottom"]) * height / original_height,
        )
    alpha: np.ndarray | None = None
    reuse_mask_path = os.environ.get("AUTO_PATH_REUSE_MASK")
    if reuse_mask_path:
        mask = cv2.imread(reuse_mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(reuse_mask_path)
        if mask.shape != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        confidence_text = os.environ.get("AUTO_PATH_REUSE_CONFIDENCE")
        confidence = float(confidence_text) if confidence_text else None
        model_name = os.environ.get("AUTO_PATH_REUSE_MODEL", "sam2.1:reused-mask")
    else:
        backend = create_segmenter()
        segmentation = backend.segment(
            image,
            "box" if prompt_box is not None else "click",
            prompts,
            prompt_box,
        )
        if isinstance(segmentation, SegmentationOutput):
            mask, confidence, alpha = segmentation.mask, segmentation.confidence, segmentation.alpha
        else:
            mask, confidence = segmentation, None
        model_name = backend.name
        del backend
    output.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output / "mask-sam2.png"), mask)

    alpha_file = os.environ.get("AUTO_PATH_ALPHA_FILE")
    use_birefnet = os.environ.get("AUTO_PATH_USE_BIREFNET", "false").strip().lower() in {"1", "true", "yes"}
    if alpha_file:
        alpha = load_alpha(alpha_file)
        model_name += "+birefnet:reused-alpha"
    elif use_birefnet and alpha is None:
        # SAM has already selected the object.  Release its CUDA allocations
        # before loading the high-resolution boundary model on 6 GB GPUs.
        release_cuda_models()
        alpha_backend = BiRefNetAlphaSegmenter(
            model=os.environ.get("AUTO_PATH_BIREFNET_MODEL", "hr"),
            device=os.environ.get("AUTO_PATH_BIREFNET_DEVICE", "auto"),
            precision=os.environ.get("AUTO_PATH_BIREFNET_PRECISION", "auto"),
            mode=os.environ.get("AUTO_PATH_BIREFNET_MODE", "tile"),
            input_size=int(os.environ.get("AUTO_PATH_BIREFNET_INPUT_SIZE", "1536")),
            tile_size=int(os.environ.get("AUTO_PATH_BIREFNET_TILE_SIZE", "1536")),
            overlap=int(os.environ.get("AUTO_PATH_BIREFNET_OVERLAP", "320")),
        )
        alpha = alpha_backend.predict(original_image)
        model_name += f"+{alpha_backend.name}"
        del alpha_backend
        release_cuda_models()

    vector_image = image
    if alpha is not None:
        # Prefer the matte's native resolution.  A full-resolution BiRefNet
        # alpha therefore bypasses the previous 4096px vector quantisation.
        alpha_height, alpha_width = alpha.shape
        if (alpha_width, alpha_height) == (original_width, original_height):
            vector_image = original_image
        elif (alpha_width, alpha_height) != (width, height):
            alpha = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_LINEAR)
            alpha_height, alpha_width = alpha.shape
        semantic_for_alpha = mask
        if semantic_for_alpha.shape != alpha.shape:
            semantic_for_alpha = cv2.resize(
                semantic_for_alpha,
                (alpha.shape[1], alpha.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        mask = semantic_for_alpha
        alpha = fuse_semantic_alpha(
            mask,
            alpha,
            vector_image,
            config=AlphaFusionConfig(
                background_suppression=float(os.environ.get("AUTO_PATH_BACKGROUND_SUPPRESSION", "0"))
            ),
        )
        mask = np.where(alpha >= 0.5, 255, 0).astype(np.uint8)
        write_alpha_png16(output / "alpha-fused-16.png", alpha)

    recover_details = os.environ.get("AUTO_PATH_RECOVER_THIN_DETAILS", "false").strip().lower() in {"1", "true", "yes"}
    if recover_details and alpha is None:
        mask = recover_thin_details(mask, vector_image)
        model_name += "+thin-detail"
    cv2.imwrite(str(output / "mask-pre-vector.png"), mask)

    height, width = vector_image.shape[:2]

    payload = ImagePayload(
        width=width,
        height=height,
        originalWidth=original_width,
        originalHeight=original_height,
        sourceBounds=Bounds(left=0, top=0, width=original_width, height=original_height),
        pyramidLevel=0,
        channels=3,
        componentSize=8,
        encoding="base64-raw-chunky",
        data=base64.b64encode(vector_image.tobytes()).decode("ascii"),
    )
    keep_holes = os.environ.get("AUTO_PATH_KEEP_HOLES", "true").strip().lower() not in {"0", "false", "no"}
    minimum_component_area = int(os.environ.get("AUTO_PATH_MIN_COMPONENT_AREA", "48"))
    options = VectorizeRequest(
        offsetPx=0,
        anchorDensity="normal",
        accuracy="maximum",
        keepHoles=keep_holes,
        minComponentArea=minimum_component_area,
        pathProfile=os.environ.get("AUTO_PATH_PATH_PROFILE", "jp-client-exact"),
    )
    result = vectorize_mask(
        mask,
        payload,
        options,
        source.stem,
        vector_image,
        model_name,
        confidence,
        alpha,
    )

    cv2.imwrite(str(output / "input.jpg"), bgr)
    cv2.imwrite(str(output / "mask.png"), mask)
    output_alpha = alpha if alpha is not None else mask.astype(np.float32) / np.float32(255.0)
    if output_alpha.shape != (original_height, original_width):
        output_alpha = cv2.resize(output_alpha, (original_width, original_height), interpolation=cv2.INTER_LINEAR)
    rgba = np.dstack((original_image, np.rint(output_alpha * 255.0).astype(np.uint8)))
    cv2.imwrite(str(output / "cutout.png"), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    overlay = bgr.copy()
    for path in result["paths"]:
        points = np.asarray(sample_cubic_path(path["points"], samples_per_segment=24), dtype=np.float32)
        if len(points) < 2:
            continue
        polygon = np.round(points).astype(np.int32).reshape(-1, 1, 2)
        color = (0, 220, 0) if path["operation"] == "add" else (0, 80, 255)
        cv2.polylines(overlay, [polygon], True, color, 2, cv2.LINE_AA)
    cv2.imwrite(str(output / "path-overlay.png"), overlay)
    (output / "path.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "path.svg").write_text(svg_from_result(result), encoding="utf-8")
    summary = {
        "source": str(source),
        "model": model_name,
        "width": original_width,
        "height": original_height,
        "analysisWidth": width,
        "analysisHeight": height,
        "analysisScale": analysis_scale,
        "foregroundPixels": int(np.count_nonzero(mask)),
        "confidence": confidence,
        "pathBoundaryP95": result["quality"]["boundaryErrorP95"],
        "pathBoundaryP99": result["quality"]["boundaryErrorP99"],
        "pathBoundaryHausdorff": result["quality"]["boundaryHausdorff"],
        "topologyMatch": result["quality"]["topologyMatch"],
        "anchors": result["quality"]["anchorCount"],
        "operations": [item["operation"] for item in result["paths"]],
        "warnings": result["quality"]["warnings"],
        "output": str(output.resolve()),
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
