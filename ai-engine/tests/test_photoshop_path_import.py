from __future__ import annotations

from pathlib import Path

import pytest

from app.ground_truth.photoshop_path import (
    PHOTOSHOP_APP13_HEADER,
    PhotoshopPathError,
    parse_path_resource,
    read_photoshop_resources,
)


def _fixed(value: float) -> bytes:
    return int(round(value * (1 << 24))).to_bytes(4, "big", signed=True)


def _length_record(count: int, *, active: bool = True) -> bytes:
    state = b"\x00\x00\x00\x01" if active else b"\xff\xff\x00\x00"
    return b"\x00\x00" + count.to_bytes(2, "big") + state + bytes(18)


def _knot(selector: int, values: tuple[float, float, float, float, float, float]) -> bytes:
    return selector.to_bytes(2, "big") + b"".join(_fixed(value) for value in values)


def _irb(resource_id: int, payload: bytes, name: bytes = b"Path 1") -> bytes:
    pascal = bytes((len(name),)) + name
    pascal += bytes(len(pascal) % 2)
    data = payload + bytes(len(payload) % 2)
    return b"8BIM" + resource_id.to_bytes(2, "big") + pascal + len(payload).to_bytes(4, "big") + data


def _jpeg_with_split_app13(stream: bytes, split: int) -> bytes:
    def segment(marker: int, payload: bytes) -> bytes:
        return b"\xff" + bytes((marker,)) + (len(payload) + 2).to_bytes(2, "big") + payload

    sof = bytes((8,)) + (100).to_bytes(2, "big") + (200).to_bytes(2, "big") + b"\x03"
    return (
        b"\xff\xd8"
        + segment(0xC0, sof)
        + segment(0xED, PHOTOSHOP_APP13_HEADER + stream[:split])
        + segment(0xED, PHOTOSHOP_APP13_HEADER + stream[split:])
        + b"\xff\xd9"
    )


def test_app13_parts_are_concatenated_before_irb_parsing() -> None:
    payload = (
        _length_record(2)
        + _knot(1, (0.10, 0.10, 0.20, 0.20, 0.30, 0.30))
        + _knot(2, (0.40, 0.40, 0.50, 0.50, 0.60, 0.60))
    )
    stream = _irb(2000, payload)
    jpeg = _jpeg_with_split_app13(stream, len(stream) // 2)

    resources = read_photoshop_resources(jpeg)

    assert len(resources) == 1
    assert resources[0]["id"] == 2000
    assert resources[0]["data"] == payload


def test_path_parser_preserves_fixed_point_geometry_and_disabled_subpaths() -> None:
    payload = (
        _length_record(2)
        + _knot(1, (0.10, 0.15, 0.20, 0.25, 0.30, 0.35))
        + _knot(2, (0.40, 0.45, 0.50, 0.55, 0.60, 0.65))
        + _length_record(1, active=False)
        + _knot(2, (0.0, 0.0, 0.70, 0.80, 0.0, 0.0))
    )

    parsed = parse_path_resource(payload, width=200, height=100)

    assert len(parsed["subpaths"]) == 2
    assert parsed["subpaths"][0]["active"] is True
    assert parsed["subpaths"][1]["active"] is False
    first = parsed["subpaths"][0]["points"][0]
    assert first["left"] == pytest.approx([30.0, 10.0], abs=2e-5)
    assert first["anchor"] == pytest.approx([50.0, 20.0], abs=2e-5)
    assert first["right"] == pytest.approx([70.0, 30.0], abs=2e-5)


def test_path_parser_rejects_declared_knot_count_mismatch() -> None:
    with pytest.raises(PhotoshopPathError, match="knot count"):
        parse_path_resource(_length_record(2) + _knot(1, (0, 0, 0, 0, 0, 0)), 10, 10)
