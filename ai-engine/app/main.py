from __future__ import annotations

import hmac
import os
import asyncio
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Response, status

from app.jobs import JobNotFound, JobStore
from app.photoshop_bridge import PhotoshopBridgeError, apply_path_result
from app.schemas import (
    ApplyPhotoshopRequest,
    EncodedFileJob,
    JobCreate,
    JobPublic,
    RefineRequest,
    VectorizeRequest,
)

app = FastAPI(title="AI Auto Path Local Engine", version="0.1.0", docs_url=None, redoc_url=None)
store = JobStore()


def require_token(x_auto_path_token: Annotated[str | None, Header()] = None) -> None:
    expected = os.environ.get("AUTO_PATH_TOKEN")
    if not expected:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="AUTO_PATH_TOKEN is not configured")
    if not x_auto_path_token or not hmac.compare_digest(x_auto_path_token, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid local engine token")


def lookup(job_id: str) -> None:
    try:
        store.require(job_id)
    except JobNotFound as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown job") from error


@app.get("/v1/health")
async def health() -> dict:
    return {
        "status": "ok",
        "version": app.version,
        "model": store.segmenter.name,
        "tokenRequired": True,
        "configured": bool(os.environ.get("AUTO_PATH_TOKEN")),
    }


@app.post("/v1/jobs", response_model=JobPublic, dependencies=[Depends(require_token)])
async def create_job(request: JobCreate) -> JobPublic:
    try:
        return await store.create(request)
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)) from error


@app.post("/v1/jobs/file", response_model=JobPublic, dependencies=[Depends(require_token)])
async def create_file_job(request: EncodedFileJob) -> JobPublic:
    try:
        return await store.create_from_file(request)
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)) from error


@app.get("/v1/jobs/{job_id}", response_model=JobPublic, dependencies=[Depends(require_token)])
async def get_job(job_id: str) -> JobPublic:
    lookup(job_id)
    return store.get(job_id)


@app.post("/v1/jobs/{job_id}/refine", response_model=JobPublic, dependencies=[Depends(require_token)])
async def refine_job(job_id: str, request: RefineRequest) -> JobPublic:
    lookup(job_id)
    try:
        return await store.refine(job_id, request)
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error)) from error


@app.post("/v1/jobs/{job_id}/vectorize", response_model=JobPublic, dependencies=[Depends(require_token)])
async def vectorize_job(job_id: str, request: VectorizeRequest) -> JobPublic:
    lookup(job_id)
    try:
        return await store.vectorize(job_id, request)
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error)) from error


@app.get("/v1/jobs/{job_id}/result", dependencies=[Depends(require_token)])
async def get_result(job_id: str) -> dict:
    lookup(job_id)
    try:
        return store.get_result(job_id)
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error)) from error


@app.post("/v1/jobs/{job_id}/apply-photoshop", dependencies=[Depends(require_token)])
async def apply_photoshop(job_id: str, request: ApplyPhotoshopRequest) -> dict:
    lookup(job_id)
    try:
        result = store.get_result(job_id)
        return await asyncio.to_thread(apply_path_result, result, request.image_path)
    except (ValueError, PhotoshopBridgeError) as error:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error)) from error


@app.delete("/v1/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=[Depends(require_token)])
async def delete_job(job_id: str) -> Response:
    lookup(job_id)
    store.delete(job_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
