param(
    [int]$Port = 8765,
    [string]$Token
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$python = Join-Path $root '.venv-sam2\Scripts\python.exe'
$checkpoint = 'D:\PS\models\sam2\checkpoints\sam2.1_hiera_large.pt'

if (-not (Test-Path -LiteralPath $python)) { throw "SAM 2.1 environment is missing: $python" }
if (-not (Test-Path -LiteralPath $checkpoint)) { throw "SAM 2.1 Large checkpoint is missing: $checkpoint" }
if (-not $Token) {
    # Windows PowerShell 5.1 runs on .NET Framework, which does not expose the
    # newer static RandomNumberGenerator.GetBytes(Int32) helper.
    $tokenBytes = New-Object byte[] 32
    $random = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try {
        $random.GetBytes($tokenBytes)
    }
    finally {
        $random.Dispose()
    }
    $Token = [Convert]::ToBase64String($tokenBytes)
}

$env:AUTO_PATH_TOKEN = $Token
$env:AUTO_PATH_SEGMENTER = 'sam2'
$env:AUTO_PATH_SAM2_CHECKPOINT = $checkpoint
$env:AUTO_PATH_SAM2_CONFIG = 'configs/sam2.1/sam2.1_hiera_l.yaml'
$env:AUTO_PATH_DEVICE = 'cuda'

Write-Host "AI Auto Path SAM 2.1 engine: http://127.0.0.1:$Port"
Write-Host "Paste this token into the AI Auto Path panel: $Token"
& $python -m uvicorn app.main:app --host 127.0.0.1 --port $Port
