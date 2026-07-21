# Local AI Engine API contract

All endpoints are loopback-only. Every endpoint except `GET /v1/health`
requires `X-Auto-Path-Token` to match `AUTO_PATH_TOKEN`.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/v1/health` | Service/version/model availability |
| `POST` | `/v1/jobs` | Submit raw 8-bit RGB/RGBA preview pixels and prompts |
| `POST` | `/v1/jobs/file` | Submit a base64 PNG/JPEG/TIFF file from the desktop/CEP client |
| `GET` | `/v1/jobs/{jobId}` | Poll state, progress and mask preview |
| `POST` | `/v1/jobs/{jobId}/refine` | Add/remove prompts and rerun segmentation |
| `POST` | `/v1/jobs/{jobId}/vectorize` | Produce native-path JSON from the mask |
| `GET` | `/v1/jobs/{jobId}/result` | Retrieve final vector result |
| `POST` | `/v1/jobs/{jobId}/apply-photoshop` | Open the optional source image and write the completed native Photoshop Path |
| `DELETE` | `/v1/jobs/{jobId}` | Purge in-memory pixels/result |

Coordinates in all requests/results are document pixel coordinates. The UXP
client requests an 8-bit preview, sends the original document dimensions, and
the engine maps the vector result back to those original dimensions.

The `image.data` field is base64 encoded *raw chunky* RGB/RGBA data, not a PNG
or JPEG. This avoids a temporary image file and leaves ownership of source
pixels with Photoshop.

The standalone desktop client calls `apply-photoshop` only after a job reaches
`completed` and supplies `{ "imagePath": "D:\\images\\source.jpg" }`. The path
is resolved locally, Photoshop opens that image, validates its dimensions
against the vector result, and creates the `AI Auto Path` native path. An empty
object keeps the existing panel behavior and applies to the active document.

File jobs may include `analysisMaxEdge` (512–8192). The engine downsamples only
the analysis raster while preserving `originalWidth`/`originalHeight`, so the
returned Photoshop path remains in original document coordinates. The desktop
uses 1280 px for the OpenCV fallback to keep large photos responsive and switches
from `jp-client-exact` to `compact` whenever the analysis scale exceeds the exact
profile's native-resolution gate.

## Vectorize options

`POST /v1/jobs/{jobId}/vectorize` accepts:

```json
{
  "offsetPx": 0,
  "anchorDensity": "normal",
  "accuracy": "maximum",
  "keepHoles": true,
  "minComponentArea": 1,
  "pathProfile": "jp-client-exact"
}
```

`pathProfile` is optional and defaults to `compact`. Use `jp-client-exact` for
the production profile calibrated against embedded Photoshop paths: it keeps
micro-components and evaluates both tangent-locked and independent-handle
cubic fits before selecting the smallest candidate inside the geometry gates.
