"""Embed an AI Auto Path result into a JPEG as a native Photoshop clipping path.

The inverse of ``app.ground_truth.photoshop_path``: writes the 8BIM path
resource (id 2000) plus the clipping-path name resource (id 2999) into APP13,
so opening the JPEG in Photoshop shows the path in the Paths panel exactly
like the client-supplied hand-drawn files.

Usage:
    python embed_photoshop_path.py <source.jpg> <path.json> <output.jpg> [--name "Path 1"]
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ground_truth.photoshop_path import (
    PHOTOSHOP_APP13_HEADER,
    read_embedded_clipping_paths,
)

FIXED_SCALE = 1 << 24
MAX_APP13_PAYLOAD = 65535 - 2 - len(PHOTOSHOP_APP13_HEADER)


def _fixed_8_24(value: float) -> bytes:
    scaled = int(round(value * FIXED_SCALE))
    scaled = max(-(1 << 31), min((1 << 31) - 1, scaled))
    return struct.pack(">i", scaled)


def _knot_record(point: dict, width: int, height: int, closed: bool) -> bytes:
    # Photoshop stores linked (smooth) knots as selector 1/4 and unlinked
    # (corner) knots as selector 2/5; coordinates are (y, x) fractions of the
    # document size in signed 8.24 fixed point: preceding, anchor, leaving.
    linked = point.get("kind") == "smooth"
    if closed:
        selector = 1 if linked else 2
    else:
        selector = 4 if linked else 5
    record = struct.pack(">H", selector)
    for pair in (point["left"], point["anchor"], point["right"]):
        record += _fixed_8_24(float(pair[1]) / height)
        record += _fixed_8_24(float(pair[0]) / width)
    return record


def build_path_resource_data(result: dict) -> bytes:
    width = int(result["width"])
    height = int(result["height"])
    records = [
        struct.pack(">H", 6) + b"\x00" * 24,  # fill rule record
        struct.pack(">HH", 8, 0) + b"\x00" * 22,  # initial fill: none
    ]
    for path in result["paths"]:
        points = path["points"]
        if not points:
            continue
        closed = bool(path.get("closed", True))
        length_selector = 0 if closed else 3
        records.append(
            struct.pack(">HHhH", length_selector, len(points), 0, 1) + b"\x00" * 18
        )
        for point in points:
            records.append(_knot_record(point, width, height, closed))
    return b"".join(records)


def _pascal_string(text: str) -> bytes:
    raw = text.encode("macroman", errors="replace")[:255]
    value = bytes([len(raw)]) + raw
    if len(value) % 2:
        value += b"\x00"
    return value


def _resource_block(resource_id: int, name: str, data: bytes) -> bytes:
    block = b"8BIM" + struct.pack(">H", resource_id) + _pascal_string(name)
    block += struct.pack(">I", len(data)) + data
    if len(data) % 2:
        block += b"\x00"
    return block


def _clipping_name_resource(name: str, flatness: int = 0) -> bytes:
    # Pascal name + 4-byte fixed flatness + 2-byte fill rule (1 = even-odd).
    raw = name.encode("macroman", errors="replace")[:255]
    data = bytes([len(raw)]) + raw
    if len(data) % 2:
        data += b"\x00"
    data += struct.pack(">IH", flatness, 1)
    return data


def build_app13_segments(result: dict, path_name: str) -> list[bytes]:
    resources = _resource_block(2000, path_name, build_path_resource_data(result))
    resources += _resource_block(2999, "", _clipping_name_resource(path_name))
    segments: list[bytes] = []
    for offset in range(0, len(resources), MAX_APP13_PAYLOAD):
        chunk = PHOTOSHOP_APP13_HEADER + resources[offset : offset + MAX_APP13_PAYLOAD]
        segments.append(b"\xff\xed" + struct.pack(">H", len(chunk) + 2) + chunk)
    return segments


def _strip_existing_app13(jpeg: bytes) -> tuple[bytes, int]:
    """Remove existing APP13 segments; return (stream, insert_offset)."""
    if jpeg[:2] != b"\xff\xd8":
        raise ValueError("Input is not a JPEG stream")
    output = bytearray(jpeg[:2])
    insert_offset = len(output)
    offset = 2
    seen_non_app = False
    while offset + 4 <= len(jpeg) and jpeg[offset] == 0xFF:
        marker = jpeg[offset + 1]
        if marker in {0xD8, 0xD9} or 0xD0 <= marker <= 0xD7 or marker == 0x01:
            break
        segment_length = int.from_bytes(jpeg[offset + 2 : offset + 4], "big")
        segment = jpeg[offset : offset + 2 + segment_length]
        is_app13 = marker == 0xED and segment[4:].startswith(PHOTOSHOP_APP13_HEADER)
        if not is_app13:
            output += segment
            # Keep APP0/APP1 first; insert our APP13 after the APP segments.
            if 0xE0 <= marker <= 0xEF and not seen_non_app:
                insert_offset = len(output)
            else:
                seen_non_app = True
        offset += 2 + segment_length
        if marker == 0xDA:
            break
    output += jpeg[offset:]
    return bytes(output), insert_offset


def embed(source: Path, path_json: Path, output: Path, path_name: str) -> dict:
    result = json.loads(path_json.read_text(encoding="utf-8"))
    if "paths" in result and "width" not in result:
        raise ValueError("path.json must carry top-level width/height")
    jpeg = source.read_bytes()
    stripped, insert_offset = _strip_existing_app13(jpeg)
    segments = b"".join(build_app13_segments(result, path_name))
    output.write_bytes(stripped[:insert_offset] + segments + stripped[insert_offset:])

    # Round-trip through the production parser: the same code that read the
    # client ground-truth files must read this output identically.
    parsed = read_embedded_clipping_paths(output)
    expected_anchors = sum(len(path["points"]) for path in result["paths"])
    parsed_anchors = parsed["statistics"]["anchors"]
    if parsed_anchors != expected_anchors:
        raise ValueError(
            f"Round-trip mismatch: wrote {expected_anchors} anchors, parser sees {parsed_anchors}"
        )
    first = parsed["paths"][0]["subpaths"][0]["points"][0]["anchor"]
    original = result["paths"][0]["points"][0]["anchor"]
    drift = max(abs(first[0] - original[0]), abs(first[1] - original[1]))
    if drift > 0.001:
        raise ValueError(f"Round-trip coordinate drift {drift:.6f}px exceeds 0.001px")
    return {
        "output": str(output.resolve()),
        "clippingPath": parsed["clippingPath"],
        "subpaths": parsed["statistics"]["subpaths"],
        "anchors": parsed_anchors,
        "roundTripDriftPx": drift,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("path_json", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--name", default="Path 1")
    arguments = parser.parse_args()
    summary = embed(arguments.source, arguments.path_json, arguments.output, arguments.name)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
