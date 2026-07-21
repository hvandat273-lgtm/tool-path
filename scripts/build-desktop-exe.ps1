[CmdletBinding()]
param(
  [string]$Python
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $Python) { $Python = Join-Path $root 'ai-engine\.venv\Scripts\python.exe' }
$pythonPath = (Resolve-Path -LiteralPath $Python).Path
$buildRoot = Join-Path $root '.tmp\desktop-build'
$distRoot = Join-Path $root 'dist\AI-Auto-Path'

$hasPyInstaller = & $pythonPath -c "import importlib.util; print('yes' if importlib.util.find_spec('PyInstaller') else 'no')"
if ($hasPyInstaller -ne 'yes') {
  & $pythonPath -m pip install 'pyinstaller>=6.10,<7.0'
  if ($LASTEXITCODE -ne 0) { throw 'Could not install PyInstaller.' }
}

New-Item -ItemType Directory -Path $buildRoot -Force | Out-Null
New-Item -ItemType Directory -Path $distRoot -Force | Out-Null

$modelPackages = @()
$hasSam2 = & $pythonPath -c "import importlib.util; print('yes' if importlib.util.find_spec('sam2') else 'no')"
if ($hasSam2 -eq 'yes') {
  $modelPackages += @('--collect-all', 'sam2', '--hidden-import', 'torch')
  Write-Host 'SAM2 detected; including SAM2 and PyTorch runtime.' -ForegroundColor Cyan
}
$hasTransformers = & $pythonPath -c "import importlib.util; print('yes' if importlib.util.find_spec('transformers') else 'no')"
if ($hasTransformers -eq 'yes') {
  $modelPackages += @('--collect-all', 'transformers', '--hidden-import', 'timm')
  Write-Host 'Transformers detected; including optional BiRefNet runtime.' -ForegroundColor Cyan
}

Push-Location (Join-Path $root 'ai-engine')
try {
  $engineArguments = @(
    '-m', 'PyInstaller', '--noconfirm', '--clean', '--onefile',
    '--name', 'AI-Auto-Path-Engine',
    '--distpath', $distRoot, '--workpath', (Join-Path $buildRoot 'engine'),
    '--specpath', $buildRoot, '--collect-submodules', 'app',
    '--add-data', "$(Join-Path $root 'scripts\apply-path-to-photoshop.ps1');scripts",
    '--add-data', "$(Join-Path $root 'plugin-cep\jsx\host.jsx');plugin-cep\jsx"
  ) + $modelPackages + @('engine_entry.py')
  & $pythonPath @engineArguments
  if ($LASTEXITCODE -ne 0) { throw 'Engine EXE build failed.' }
}
finally { Pop-Location }

Push-Location $root
try {
  & $pythonPath -m PyInstaller --noconfirm --clean --onefile --windowed `
    --name 'AI-Auto-Path' `
    --distpath $distRoot --workpath (Join-Path $buildRoot 'desktop') `
    --specpath $buildRoot (Join-Path $root 'desktop-app\app.py')
  if ($LASTEXITCODE -ne 0) { throw 'Desktop EXE build failed.' }
}
finally { Pop-Location }

Write-Host "Desktop package created: $distRoot" -ForegroundColor Green
