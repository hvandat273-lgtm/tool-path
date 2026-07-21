# Local AI Engine

The engine has a stable HTTP contract and a deterministic OpenCV segmentation
fallback so the complete UXP workflow runs without external services.

## Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:AUTO_PATH_TOKEN = "a-long-random-token"
uvicorn app.main:app --host 127.0.0.1 --port 8765
```

The process rejects image-bearing requests when `AUTO_PATH_TOKEN` is missing or
does not match `X-Auto-Path-Token`. Never change the bind address from
`127.0.0.1` for this local-first MVP.

## Enable SAM 2.1 for production-quality segmentation

The engine now includes an adapter for Meta's official `SAM2ImagePredictor` and
automatic mask generator. Install the official SAM 2 package in a Python
3.11/3.12 environment, then set:

```powershell
$env:AUTO_PATH_SEGMENTER = "sam2"
$env:AUTO_PATH_SAM2_CHECKPOINT = "D:\models\sam2\checkpoints\sam2.1_hiera_large.pt"
$env:AUTO_PATH_SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
$env:AUTO_PATH_DEVICE = "cuda"
```

The engine fails at startup when `sam2` is explicitly selected but its package,
config or checkpoint is missing. In `auto` mode it activates SAM 2 only when
both SAM environment variables are present; otherwise it reports the OpenCV
fallback. No model is downloaded silently.

See `../docs/maximum-quality.md` for setup and quality behavior.

After the environment and checkpoint have been installed, run the included
launcher (it prints a fresh local token for the UXP panel):

```powershell
.\scripts\start-sam2-engine.ps1
```
