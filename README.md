# AI Auto Path for Photoshop

Local-first MVP for generating editable Photoshop clipping paths from a mask.

The repository implements the executable parts of phases 0–3 in
`PLAN_AUTO_PATH_PHOTOSHOP.md`:

- **Phase 0:** baseline protocol, acceptance criteria and dataset layout.
- **Phase 1:** Photoshop 23.3+ UXP panel, document-pixel reader, native
  `PathItem` writer, selection/clipping-path actions and SVG/JSON export.
- **Phase 2:** localhost FastAPI job service with auto/click/box prompts,
  progress polling, mask preview and a replaceable SAM 2.1/BiRefNet adapter.
- **Phase 3:** contour hierarchy, holes, signed offset, recursive Schneider
  cubic fitting, topology checks and quality reporting.
- **Phase 4 core:** Maximum/Pen Tool mode, 4096 px analysis, edge-guided mask
  refinement, adaptive anchor pruning, cubic-raster QC and low-confidence areas.

The built-in segmenter is an OpenCV fallback for hard-edge product images. It
makes the system runnable offline without silently downloading a model. See
`ai-engine/README.md` to wire a licensed SAM 2.1/BiRefNet checkpoint into the
supplied adapter boundary.

## Requirements

- Windows, Photoshop **23.3+**, and UXP Developer Tool.
- Node.js 20+ for the UXP build/tests.
- Python 3.11–3.13 for the fallback engine; use Python 3.11/3.12 for SAM 2.1.

## Run the local engine

```powershell
cd ai-engine
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:AUTO_PATH_TOKEN = "replace-with-a-long-random-local-token"
uvicorn app.main:app --host 127.0.0.1 --port 8765
```

`AUTO_PATH_TOKEN` is mandatory outside tests. Copy the same value into the
plugin connection setting before running Analyze. The server only binds to
`127.0.0.1`; image pixels are never uploaded by this repository.

## Build and load the UXP panel

```powershell
cd plugin-uxp
npm install
npm run build
```

In UXP Developer Tool, add `plugin-uxp/manifest.json` and load the plugin.
Set its local-service token in the panel, open an image, then use **Analyze**
and **Create Path**. The result is written as `AUTO_MAIN` and can be edited
with Photoshop's Direct Selection/Pen tools.

## Windows desktop application

The standalone UI in `desktop-app` can start the packaged engine process,
select an image, show job progress and preview the generated Bezier path. The
Photoshop import button is enabled only after vectorization completes; it opens
the selected image and writes the native path through the local API bridge.

```powershell
.\scripts\build-desktop-exe.ps1
```

The two executables are created together in `dist\AI-Auto-Path`. See
`desktop-app/README.md` for source-run and packaging details.

## Verification

```powershell
cd plugin-uxp; npm test; npm run typecheck
cd ..\ai-engine; python -m pytest
```

## Security and scope

This is an MVP for product and other hard-edge objects. Hair, glass and
semi-transparency must use a future hybrid alpha-mask adapter; they are not
represented as thousands of unreliable vector anchors. The local token is a
shared secret between the panel and engine, not a network-exposure mechanism:
the engine remains loopback-only.

For production-quality segmentation, configure the official SAM 2.1 large
checkpoint as described in `docs/maximum-quality.md`. The UI deliberately caps
fallback quality below 80 so a clean geometric fit is not mistaken for a
verified AI boundary.
