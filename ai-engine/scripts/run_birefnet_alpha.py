"""Run BiRefNet on one image and export a high-precision alpha matte."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.segmentation.birefnet import BiRefNetAlphaSegmenter, read_rgb_image, write_alpha_png16


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate float/16-bit foreground alpha with BiRefNet HR or dynamic.",
    )
    parser.add_argument("image", type=Path, help="Input RGB/JPEG/PNG image")
    parser.add_argument("output", type=Path, help="Output 16-bit grayscale PNG")
    parser.add_argument(
        "--model",
        default="hr",
        help="hr, dynamic, or a Hugging Face model id/path (default: hr)",
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    parser.add_argument("--mode", choices=("auto", "resize", "tile", "dynamic"), default="auto")
    parser.add_argument("--input-size", type=int, default=2048, help="Model input/max edge")
    parser.add_argument("--tile-size", type=int, default=2048, help="Original-image tile size")
    parser.add_argument("--overlap", type=int, default=384, help="Tile overlap in pixels")
    parser.add_argument("--local-files-only", action="store_true", help="Do not download model files")
    parser.add_argument("--no-cpu-fallback", action="store_true", help="Fail instead of retrying CUDA OOM on CPU")
    parser.add_argument("--npy", type=Path, help="Optional raw float32 .npy output")
    parser.add_argument("--cutout", type=Path, help="Optional RGBA preview PNG")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    image = read_rgb_image(args.image)
    segmenter = BiRefNetAlphaSegmenter(
        model=args.model,
        device=args.device,
        precision=args.precision,
        mode=args.mode,
        input_size=args.input_size,
        tile_size=args.tile_size,
        overlap=args.overlap,
        allow_cpu_fallback=not args.no_cpu_fallback,
        local_files_only=args.local_files_only,
    )
    alpha = segmenter.predict(image)
    write_alpha_png16(args.output, alpha)

    if args.npy:
        args.npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.npy, alpha.astype(np.float32, copy=False), allow_pickle=False)
    if args.cutout:
        args.cutout.parent.mkdir(parents=True, exist_ok=True)
        rgba = np.dstack((image, np.rint(alpha * 255.0).astype(np.uint8)))
        bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        success, encoded = cv2.imencode(".png", bgra)
        if not success:
            raise OSError(f"Could not encode cutout: {args.cutout}")
        encoded.tofile(str(args.cutout))

    print(
        f"BiRefNet alpha written: {args.output} | shape={alpha.shape[1]}x{alpha.shape[0]} "
        f"| range={float(alpha.min()):.6f}..{float(alpha.max()):.6f} | {segmenter.name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

