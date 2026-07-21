from __future__ import annotations

import asyncio
import base64
import hashlib
import uuid
from dataclasses import dataclass, field

import cv2
import numpy as np

from app.schemas import (
    Bounds,
    ImagePayload,
    EncodedFileJob,
    JobCreate,
    JobPublic,
    JobState,
    PromptBox,
    PromptPoint,
    RefineRequest,
    VectorizeRequest,
)
from app.segmentation.adapter import SegmentationBackend, SegmentationOutput, create_segmenter
from app.vectorize import vectorize_mask


class JobNotFound(KeyError):
    pass


@dataclass
class Job:
    id: str
    image_payload: ImagePayload
    image: np.ndarray
    source_hash: str
    mode: str
    preset: str
    points: list[PromptPoint]
    box: PromptBox | None
    status: JobState = JobState.QUEUED
    progress: float = 0.0
    message: str = "Queued"
    mask: np.ndarray | None = None
    alpha: np.ndarray | None = None
    mask_preview: str | None = None
    result: dict | None = None
    segmentation_confidence: float | None = None
    error: str | None = None
    task: asyncio.Task | None = field(default=None, repr=False)


def decode_image(payload: ImagePayload) -> tuple[np.ndarray, str]:
    try:
        raw = base64.b64decode(payload.data, validate=True)
    except ValueError as error:
        raise ValueError("image.data is not valid base64") from error
    expected = payload.width * payload.height * payload.channels
    if len(raw) != expected:
        raise ValueError(f"image.data has {len(raw)} bytes; expected {expected}")
    image = np.frombuffer(raw, dtype=np.uint8).reshape(payload.height, payload.width, payload.channels).copy()
    return image, hashlib.sha256(raw).hexdigest()


def decode_file_job(request: EncodedFileJob) -> JobCreate:
    try:
        encoded = base64.b64decode(request.image_base64, validate=True)
    except ValueError as error:
        raise ValueError("imageBase64 is not valid base64") from error
    decoded = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ValueError("imageBase64 is not a supported PNG/JPEG image")
    if decoded.dtype != np.uint8:
        if decoded.dtype == np.uint16:
            decoded = np.rint(decoded.astype(np.float32) / 257.0).astype(np.uint8)
        else:
            minimum = float(np.min(decoded))
            maximum = float(np.max(decoded))
            if maximum <= minimum:
                decoded = np.zeros(decoded.shape, dtype=np.uint8)
            else:
                decoded = np.clip((decoded - minimum) * (255.0 / (maximum - minimum)), 0, 255).astype(np.uint8)
    if request.analysis_max_edge and max(decoded.shape[:2]) > request.analysis_max_edge:
        scale = request.analysis_max_edge / max(decoded.shape[:2])
        resized_width = max(1, int(round(decoded.shape[1] * scale)))
        resized_height = max(1, int(round(decoded.shape[0] * scale)))
        decoded = cv2.resize(decoded, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
    if decoded.ndim == 2:
        rgb = cv2.cvtColor(decoded, cv2.COLOR_GRAY2RGB)
    elif decoded.shape[2] == 4:
        rgb = cv2.cvtColor(decoded, cv2.COLOR_BGRA2RGBA)
    else:
        rgb = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    height, width, channels = rgb.shape
    payload = ImagePayload(
        width=width,
        height=height,
        originalWidth=request.original_width,
        originalHeight=request.original_height,
        sourceBounds=Bounds(left=0, top=0, width=request.original_width, height=request.original_height),
        pyramidLevel=0,
        channels=channels,
        componentSize=8,
        encoding="base64-raw-chunky",
        data=base64.b64encode(rgb.tobytes()).decode("ascii"),
    )
    return JobCreate(image=payload, mode=request.mode, points=request.points, box=request.box, preset=request.preset)


def mask_data_url(mask: np.ndarray) -> str:
    success, encoded = cv2.imencode(".png", mask)
    if not success:
        raise RuntimeError("Could not encode segmentation preview")
    return "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


class JobStore:
    def __init__(self, segmenter: SegmentationBackend | None = None) -> None:
        self.segmenter = segmenter or create_segmenter()
        self._jobs: dict[str, Job] = {}

    async def create(self, request: JobCreate) -> JobPublic:
        image, source_hash = decode_image(request.image)
        job = Job(
            id=uuid.uuid4().hex,
            image_payload=request.image,
            image=image,
            source_hash=source_hash,
            mode=request.mode,
            preset=request.preset,
            points=request.points,
            box=request.box,
        )
        self._jobs[job.id] = job
        job.task = asyncio.create_task(self._segment(job))
        return self.public(job)

    async def create_from_file(self, request: EncodedFileJob) -> JobPublic:
        return await self.create(decode_file_job(request))

    async def refine(self, job_id: str, request: RefineRequest) -> JobPublic:
        job = self.require(job_id)
        if job.status not in (JobState.READY, JobState.COMPLETED):
            raise ValueError("Job must be ready before refinement")
        job.points = request.points
        job.box = request.box
        job.result = None
        job.error = None
        job.task = asyncio.create_task(self._segment(job))
        return self.public(job)

    async def vectorize(self, job_id: str, request: VectorizeRequest) -> JobPublic:
        job = self.require(job_id)
        if job.status != JobState.READY or job.mask is None:
            raise ValueError("Job must be ready before vectorization")
        job.task = asyncio.create_task(self._vectorize(job, request))
        return self.public(job)

    def get(self, job_id: str) -> JobPublic:
        return self.public(self.require(job_id))

    def get_result(self, job_id: str) -> dict:
        job = self.require(job_id)
        if job.status != JobState.COMPLETED or job.result is None:
            raise ValueError("Vector result is not ready")
        return job.result

    def delete(self, job_id: str) -> None:
        job = self.require(job_id)
        if job.task and not job.task.done():
            job.task.cancel()
        del self._jobs[job_id]

    def require(self, job_id: str) -> Job:
        try:
            return self._jobs[job_id]
        except KeyError as error:
            raise JobNotFound(job_id) from error

    def public(self, job: Job) -> JobPublic:
        return JobPublic(
            id=job.id,
            status=job.status,
            progress=job.progress,
            message=job.message,
            maskPreview=job.mask_preview,
            result=job.result if job.status == JobState.COMPLETED else None,
            error=job.error,
        )

    async def _segment(self, job: Job) -> None:
        job.status = JobState.SEGMENTING
        job.progress = 0.08
        job.message = "Preparing local segmentation"
        try:
            preview_points = [self._document_to_preview_point(point, job.image_payload) for point in job.points]
            preview_box = self._document_to_preview_box(job.box, job.image_payload) if job.box else None
            job.progress = 0.3
            job.message = "Segmenting object"
            segmentation = await asyncio.to_thread(self.segmenter.segment, job.image, job.mode, preview_points, preview_box)
            if isinstance(segmentation, SegmentationOutput):
                mask = segmentation.mask
                job.alpha = segmentation.alpha
                job.segmentation_confidence = segmentation.confidence
            else:  # Keeps small test/custom backends source-compatible.
                mask = segmentation
                job.alpha = None
                job.segmentation_confidence = None
            if not np.any(mask):
                raise ValueError("Segmentation produced an empty mask")
            job.mask = mask
            job.mask_preview = mask_data_url(mask)
            job.status = JobState.READY
            job.progress = 1.0
            job.message = "Mask ready for vectorization"
        except asyncio.CancelledError:
            raise
        except Exception as error:  # Error text is safe; raw pixels are never logged.
            job.status = JobState.FAILED
            job.progress = 1.0
            job.message = "Segmentation failed"
            job.error = str(error)

    async def _vectorize(self, job: Job, request: VectorizeRequest) -> None:
        job.status = JobState.VECTORIZING
        job.progress = 0.12
        job.message = "Extracting contour hierarchy"
        try:
            assert job.mask is not None
            job.progress = 0.42
            job.message = "Fitting cubic Bezier path"
            result = await asyncio.to_thread(
                vectorize_mask,
                job.mask,
                job.image_payload,
                request,
                job.source_hash,
                job.image,
                self.segmenter.name,
                job.segmentation_confidence,
                job.alpha,
            )
            job.progress = 0.92
            job.message = "Checking topology and quality"
            job.result = result
            job.status = JobState.COMPLETED
            job.progress = 1.0
            job.message = "Vector path ready"
        except asyncio.CancelledError:
            raise
        except Exception as error:
            job.status = JobState.FAILED
            job.progress = 1.0
            job.message = "Vectorization failed"
            job.error = str(error)

    @staticmethod
    def _document_to_preview_point(point: PromptPoint, image: ImagePayload) -> PromptPoint:
        scale = 2 ** image.pyramid_level
        x_level = point.x / scale
        y_level = point.y / scale
        x = (x_level - image.source_bounds.left) / image.source_bounds.width * image.width
        y = (y_level - image.source_bounds.top) / image.source_bounds.height * image.height
        return PromptPoint(
            x=float(np.clip(x, 0, image.width - 1)),
            y=float(np.clip(y, 0, image.height - 1)),
            label=point.label,
        )

    @classmethod
    def _document_to_preview_box(cls, box: PromptBox, image: ImagePayload) -> PromptBox:
        start = cls._document_to_preview_point(PromptPoint(x=box.left, y=box.top, label="foreground"), image)
        end = cls._document_to_preview_point(PromptPoint(x=box.right, y=box.bottom, label="foreground"), image)
        return PromptBox(left=min(start.x, end.x), top=min(start.y, end.y), right=max(start.x + 1, end.x), bottom=max(start.y + 1, end.y))
