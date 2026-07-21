from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class CamelModel(BaseModel):
    model_config = ConfigDict(populate_by_name=True)


class Bounds(CamelModel):
    left: float
    top: float
    width: float = Field(gt=0)
    height: float = Field(gt=0)


class PromptPoint(CamelModel):
    x: float
    y: float
    label: Literal["foreground", "background"]


class PromptBox(CamelModel):
    left: float
    top: float
    right: float
    bottom: float

    @field_validator("right")
    @classmethod
    def right_is_not_left(cls, value: float, info):
        left = info.data.get("left")
        if left is not None and value <= left:
            raise ValueError("right must be greater than left")
        return value

    @field_validator("bottom")
    @classmethod
    def bottom_is_not_top(cls, value: float, info):
        top = info.data.get("top")
        if top is not None and value <= top:
            raise ValueError("bottom must be greater than top")
        return value


class ImagePayload(CamelModel):
    # Maximum mode may carry a full-resolution alpha matte.  The local engine
    # still validates the exact byte count in decode_image; this higher bound
    # avoids forcing a 5694px product photo back through a 4096px quantisation.
    width: int = Field(gt=0, le=16384)
    height: int = Field(gt=0, le=16384)
    original_width: int = Field(alias="originalWidth", gt=0)
    original_height: int = Field(alias="originalHeight", gt=0)
    source_bounds: Bounds = Field(alias="sourceBounds")
    pyramid_level: int = Field(alias="pyramidLevel", ge=0, le=12)
    channels: Literal[3, 4]
    component_size: Literal[8] = Field(alias="componentSize")
    encoding: Literal["base64-raw-chunky"]
    data: str = Field(min_length=1)


class JobCreate(CamelModel):
    image: ImagePayload
    mode: Literal["auto", "click", "box", "selection"]
    points: list[PromptPoint] = Field(default_factory=list)
    box: PromptBox | None = None
    preset: str = Field(default="product", min_length=1, max_length=40)


class EncodedFileJob(CamelModel):
    """CEP bridge request: base64 PNG/JPEG, decoded only in local memory."""

    image_base64: str = Field(alias="imageBase64", min_length=1)
    original_width: int = Field(alias="originalWidth", gt=0)
    original_height: int = Field(alias="originalHeight", gt=0)
    analysis_max_edge: int | None = Field(alias="analysisMaxEdge", default=None, ge=512, le=8192)
    mode: Literal["auto", "click", "box", "selection"] = "auto"
    points: list[PromptPoint] = Field(default_factory=list)
    box: PromptBox | None = None
    preset: str = Field(default="product", min_length=1, max_length=40)


class RefineRequest(CamelModel):
    points: list[PromptPoint] = Field(default_factory=list)
    box: PromptBox | None = None


class VectorizeRequest(CamelModel):
    offset_px: float = Field(alias="offsetPx", ge=-3, le=3)
    anchor_density: Literal["sparse", "normal", "dense"] = Field(alias="anchorDensity")
    accuracy: Literal["fast", "balanced", "maximum"]
    keep_holes: bool = Field(alias="keepHoles", default=True)
    min_component_area: int = Field(alias="minComponentArea", ge=0, le=10_000_000)
    # The UXP panel and run_user_image.py request "jp-client-exact" explicitly
    # (PLAN_HAND_STYLE_QUALITY Phase 1.1). The API default stays "compact"
    # because jp-client-exact hard-rejects downsampled analysis (>1.15x): a
    # schema-level default would turn large-image requests that omit the field
    # into errors instead of paths.
    path_profile: Literal["compact", "jp-client-exact"] = Field(
        alias="pathProfile",
        default="compact",
    )


class ApplyPhotoshopRequest(CamelModel):
    """Options used by a standalone client when handing a result to Photoshop."""

    image_path: str | None = Field(alias="imagePath", default=None, max_length=32_768)


class JobState(str, Enum):
    QUEUED = "queued"
    SEGMENTING = "segmenting"
    READY = "ready"
    VECTORIZING = "vectorizing"
    COMPLETED = "completed"
    FAILED = "failed"


class JobPublic(CamelModel):
    id: str
    status: JobState
    progress: float = Field(ge=0, le=1)
    message: str
    mask_preview: str | None = Field(alias="maskPreview", default=None)
    result: dict | None = None
    error: str | None = None
