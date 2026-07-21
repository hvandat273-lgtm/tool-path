from __future__ import annotations

import asyncio
import base64

import cv2
import numpy as np

from app.jobs.store import JobStore, decode_file_job
from app.schemas import EncodedFileJob, JobCreate, JobState, VectorizeRequest


class StaticSegmenter:
    name = "test-static"

    def segment(self, image, mode, points, box):
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.rectangle(mask, (12, 12), (image.shape[1] - 13, image.shape[0] - 13), 255, -1)
        return mask


def payload(width: int = 80, height: int = 60) -> dict:
    data = np.full((height, width, 3), 180, dtype=np.uint8)
    return {
        "image": {
            "width": width,
            "height": height,
            "originalWidth": width,
            "originalHeight": height,
            "sourceBounds": {"left": 0, "top": 0, "width": width, "height": height},
            "pyramidLevel": 0,
            "channels": 3,
            "componentSize": 8,
            "encoding": "base64-raw-chunky",
            "data": base64.b64encode(data.tobytes()).decode("ascii"),
        },
        "mode": "auto",
        "points": [],
        "preset": "product",
    }


async def wait_for(store: JobStore, job_id: str, desired: set[JobState]) -> JobState:
    for _ in range(100):
        state = store.get(job_id).status
        if state in desired:
            return state
        await asyncio.sleep(0.01)
    raise AssertionError("background job did not finish")


def test_job_runs_segmentation_then_vectorization_without_disk_artifacts() -> None:
    async def scenario() -> None:
        store = JobStore(segmenter=StaticSegmenter())
        created = await store.create(JobCreate(**payload()))
        assert await wait_for(store, created.id, {JobState.READY, JobState.FAILED}) == JobState.READY

        await store.vectorize(created.id, VectorizeRequest(
            offsetPx=0,
            anchorDensity="normal",
            accuracy="balanced",
            keepHoles=True,
            minComponentArea=1,
        ))
        assert await wait_for(store, created.id, {JobState.COMPLETED, JobState.FAILED}) == JobState.COMPLETED
        result = store.get_result(created.id)
        assert result["paths"]
        assert result["metadata"]["sourceHash"]
        assert result["metadata"]["model"] == "test-static"
        store.delete(created.id)

    asyncio.run(scenario())


def test_cep_file_bridge_decodes_png_and_keeps_document_dimensions() -> None:
    bgr = np.zeros((12, 16, 3), dtype=np.uint8)
    bgr[:, :, 1] = 180
    success, encoded = cv2.imencode(".png", bgr)
    assert success
    request = EncodedFileJob(
        imageBase64=base64.b64encode(encoded.tobytes()).decode("ascii"),
        originalWidth=1600,
        originalHeight=1200,
        mode="auto",
        preset="maximum",
    )

    decoded = decode_file_job(request)

    assert decoded.image.width == 16
    assert decoded.image.height == 12
    assert decoded.image.original_width == 1600
    assert decoded.image.original_height == 1200
    assert decoded.image.channels == 3


def test_file_bridge_normalizes_16_bit_images_to_declared_8_bit_payload() -> None:
    gray16 = np.linspace(0, 65535, 12 * 16, dtype=np.uint16).reshape(12, 16)
    success, encoded = cv2.imencode(".png", gray16)
    assert success
    request = EncodedFileJob(
        imageBase64=base64.b64encode(encoded.tobytes()).decode("ascii"),
        originalWidth=16,
        originalHeight=12,
        mode="auto",
    )

    decoded = decode_file_job(request)
    raw = base64.b64decode(decoded.image.data)

    assert decoded.image.component_size == 8
    assert len(raw) == 16 * 12 * 3


def test_file_bridge_limits_analysis_size_without_losing_original_dimensions() -> None:
    bgr = np.zeros((1200, 1800, 3), dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", bgr)
    assert success
    request = EncodedFileJob(
        imageBase64=base64.b64encode(encoded.tobytes()).decode("ascii"),
        originalWidth=5400,
        originalHeight=3600,
        analysisMaxEdge=900,
        mode="auto",
    )

    decoded = decode_file_job(request)

    assert (decoded.image.width, decoded.image.height) == (900, 600)
    assert (decoded.image.original_width, decoded.image.original_height) == (5400, 3600)
