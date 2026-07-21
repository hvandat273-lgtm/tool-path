from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any


PHOTOSHOP_APP13_HEADER = b"Photoshop 3.0\x00"
PATH_RESOURCE_MIN = 2000
PATH_RESOURCE_MAX = 2997
CLIPPING_PATH_NAME_RESOURCE = 2999
FIXED_POINT_SCALE = float(1 << 24)


class PhotoshopPathError(ValueError):
    pass


def iter_jpeg_segments(data: bytes) -> Iterator[tuple[int, bytes]]:
    """Yield JPEG marker and payload pairs before the entropy-coded image."""
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        raise PhotoshopPathError("Input is not a JPEG stream")
    offset = 2
    standalone = {0x01, 0xD8, 0xD9, *range(0xD0, 0xD8)}
    while offset < len(data):
        if data[offset] != 0xFF:
            raise PhotoshopPathError(f"Invalid JPEG marker at byte {offset}")
        while offset < len(data) and data[offset] == 0xFF:
            offset += 1
        if offset >= len(data):
            break
        marker = data[offset]
        offset += 1
        if marker in standalone:
            if marker == 0xD9:
                break
            continue
        if offset + 2 > len(data):
            raise PhotoshopPathError("Truncated JPEG segment length")
        segment_length = int.from_bytes(data[offset : offset + 2], "big")
        if segment_length < 2 or offset + segment_length > len(data):
            raise PhotoshopPathError("Invalid JPEG segment length")
        payload = data[offset + 2 : offset + segment_length]
        yield marker, payload
        offset += segment_length
        if marker == 0xDA:  # Start of Scan; metadata segments have ended.
            break


def jpeg_dimensions(data: bytes) -> tuple[int, int]:
    start_of_frame = {
        0xC0, 0xC1, 0xC2, 0xC3,
        0xC5, 0xC6, 0xC7,
        0xC9, 0xCA, 0xCB,
        0xCD, 0xCE, 0xCF,
    }
    for marker, payload in iter_jpeg_segments(data):
        if marker in start_of_frame:
            if len(payload) < 5:
                raise PhotoshopPathError("Truncated JPEG start-of-frame segment")
            height = int.from_bytes(payload[1:3], "big")
            width = int.from_bytes(payload[3:5], "big")
            if width <= 0 or height <= 0:
                raise PhotoshopPathError("Invalid JPEG dimensions")
            return width, height
    raise PhotoshopPathError("JPEG dimensions were not found")


def read_photoshop_resources(data: bytes) -> list[dict[str, Any]]:
    """Parse concatenated Photoshop Image Resource Blocks from APP13.

    Photoshop repeats ``Photoshop 3.0\0`` in every APP13 segment. Large path
    resources may be split in the middle of an IRB, so each header must be
    removed and the bodies concatenated *before* parsing resource blocks.
    """
    parts = [
        payload[len(PHOTOSHOP_APP13_HEADER) :]
        for marker, payload in iter_jpeg_segments(data)
        if marker == 0xED and payload.startswith(PHOTOSHOP_APP13_HEADER)
    ]
    if not parts:
        raise PhotoshopPathError("JPEG has no Photoshop APP13 resources")
    stream = b"".join(parts)
    resources: list[dict[str, Any]] = []
    offset = 0
    while offset < len(stream):
        if offset + 7 > len(stream):
            if any(stream[offset:]):
                raise PhotoshopPathError("Truncated Photoshop resource header")
            break
        signature = stream[offset : offset + 4]
        if signature not in {b"8BIM", b"8B64"}:
            raise PhotoshopPathError(f"Invalid Photoshop resource signature at byte {offset}")
        resource_id = int.from_bytes(stream[offset + 4 : offset + 6], "big")
        offset += 6
        name_length = stream[offset]
        offset += 1
        if offset + name_length > len(stream):
            raise PhotoshopPathError("Truncated Photoshop resource name")
        raw_name = stream[offset : offset + name_length]
        offset += name_length
        if (1 + name_length) % 2:
            offset += 1
        size_width = 8 if signature == b"8B64" else 4
        if offset + size_width > len(stream):
            raise PhotoshopPathError("Truncated Photoshop resource size")
        size = int.from_bytes(stream[offset : offset + size_width], "big")
        offset += size_width
        if offset + size > len(stream):
            raise PhotoshopPathError("Truncated Photoshop resource data")
        payload = stream[offset : offset + size]
        offset += size + (size % 2)
        resources.append({
            "signature": signature.decode("ascii"),
            "id": resource_id,
            "name": raw_name.decode("macroman", errors="replace"),
            "data": payload,
        })
    return resources


def _fixed_8_24(raw: bytes) -> float:
    if len(raw) != 4:
        raise PhotoshopPathError("An 8.24 fixed-point value needs four bytes")
    return int.from_bytes(raw, "big", signed=True) / FIXED_POINT_SCALE


def _parse_knot(record: bytes, width: int, height: int, selector: int) -> dict[str, Any]:
    values = [_fixed_8_24(record[index : index + 4]) for index in range(2, 26, 4)]
    preceding_y, preceding_x, anchor_y, anchor_x, leaving_y, leaving_x = values
    anchor = [anchor_x * width, anchor_y * height]
    left = [preceding_x * width, preceding_y * height]
    right = [leaving_x * width, leaving_y * height]
    # In these production files Photoshop's DOM marks only zero-handle knots
    # as CORNERPOINT; the raw linked/unlinked selector is retained separately.
    both_handles_zero = (
        abs(left[0] - anchor[0]) <= 1e-7
        and abs(left[1] - anchor[1]) <= 1e-7
        and abs(right[0] - anchor[0]) <= 1e-7
        and abs(right[1] - anchor[1]) <= 1e-7
    )
    return {
        "anchor": anchor,
        "left": left,
        "right": right,
        "kind": "corner" if both_handles_zero else "smooth",
        "recordType": "linked" if selector in {1, 4} else "unlinked",
    }


def parse_path_resource(payload: bytes, width: int, height: int) -> dict[str, Any]:
    if len(payload) % 26:
        raise PhotoshopPathError("Photoshop path resource is not a multiple of 26 bytes")
    subpaths: list[dict[str, Any]] = []
    fill_rule = "evenodd"
    initial_fill = False
    current: dict[str, Any] | None = None
    expected_knots = 0

    for offset in range(0, len(payload), 26):
        record = payload[offset : offset + 26]
        selector = int.from_bytes(record[:2], "big")
        if selector in {0, 3}:
            if current is not None and len(current["points"]) != expected_knots:
                raise PhotoshopPathError("Path knot count does not match its length record")
            expected_knots = int.from_bytes(record[2:4], "big")
            state_a = int.from_bytes(record[4:6], "big", signed=True)
            state_b = int.from_bytes(record[6:8], "big")
            current = {
                "closed": selector == 0,
                "active": state_a == 0 and state_b == 1,
                "state": [state_a, state_b],
                "points": [],
            }
            subpaths.append(current)
        elif selector in {1, 2, 4, 5}:
            if current is None:
                raise PhotoshopPathError("Knot record appeared before a subpath length record")
            expected_selector = {1, 2} if current["closed"] else {4, 5}
            if selector not in expected_selector:
                raise PhotoshopPathError("Open/closed knot selector does not match its subpath")
            if len(current["points"]) >= expected_knots:
                raise PhotoshopPathError("Path contains more knots than declared")
            current["points"].append(_parse_knot(record, width, height, selector))
        elif selector == 6:
            fill_rule = "evenodd"
        elif selector == 8:
            initial_fill = bool(int.from_bytes(record[2:4], "big"))
        elif selector == 7:
            continue  # Clipboard record; it does not change path geometry.
        else:
            raise PhotoshopPathError(f"Unsupported Photoshop path selector {selector}")

    if current is not None and len(current["points"]) != expected_knots:
        raise PhotoshopPathError("Final path knot count does not match its length record")
    return {
        "fillRule": fill_rule,
        "initialFill": initial_fill,
        "subpaths": subpaths,
    }


def _parse_clipping_path_name(payload: bytes) -> dict[str, Any]:
    if not payload:
        return {"name": "", "flatness": 0, "fillRule": "evenodd"}
    length = payload[0]
    if 1 + length > len(payload):
        raise PhotoshopPathError("Truncated clipping-path name resource")
    name = payload[1 : 1 + length].decode("macroman", errors="replace")
    offset = 1 + length
    if offset % 2:
        offset += 1
    flatness = int.from_bytes(payload[offset : offset + 4], "big") if offset + 4 <= len(payload) else 0
    rule = int.from_bytes(payload[offset + 4 : offset + 6], "big") if offset + 6 <= len(payload) else 1
    return {
        "name": name,
        "flatness": flatness,
        "fillRule": {0: "same", 1: "evenodd", 2: "nonzero"}.get(rule, f"unknown-{rule}"),
    }


def read_embedded_clipping_paths(source: str | Path) -> dict[str, Any]:
    path = Path(source)
    data = path.read_bytes()
    width, height = jpeg_dimensions(data)
    resources = read_photoshop_resources(data)
    clipping_info = next(
        (_parse_clipping_path_name(item["data"]) for item in resources if item["id"] == CLIPPING_PATH_NAME_RESOURCE),
        {"name": "", "flatness": 0, "fillRule": "evenodd"},
    )
    paths: list[dict[str, Any]] = []
    for resource in resources:
        if not PATH_RESOURCE_MIN <= resource["id"] <= PATH_RESOURCE_MAX:
            continue
        parsed = parse_path_resource(resource["data"], width, height)
        parsed.update({
            "resourceId": resource["id"],
            "name": resource["name"],
            "kind": "clipping" if resource["name"] == clipping_info["name"] else "path",
        })
        paths.append(parsed)
    if not paths:
        raise PhotoshopPathError("JPEG has no Photoshop path resource")

    active_subpaths = [
        subpath
        for item in paths
        for subpath in item["subpaths"]
        if subpath["active"]
    ]
    return {
        "schemaVersion": "photoshop-clipping-path-ground-truth-v1",
        "source": {
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(data).hexdigest(),
            "documentName": path.name,
            "width": width,
            "height": height,
        },
        "clippingPath": clipping_info,
        "paths": paths,
        "statistics": {
            "pathItems": len(paths),
            "subpaths": len(active_subpaths),
            "anchors": sum(len(item["points"]) for item in active_subpaths),
            "inactiveSubpaths": sum(
                1
                for item in paths
                for subpath in item["subpaths"]
                if not subpath["active"]
            ),
            "inactiveAnchors": sum(
                len(subpath["points"])
                for item in paths
                for subpath in item["subpaths"]
                if not subpath["active"]
            ),
        },
    }


def write_ground_truth(source: str | Path, output: str | Path) -> dict[str, Any]:
    result = read_embedded_clipping_paths(source)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result

