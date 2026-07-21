[CmdletBinding()]
param(
    [switch]$SkipBuild,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'

$PluginSrcDir = Join-Path $PSScriptRoot 'plugin-uxp'
$ManifestPath = Join-Path $PluginSrcDir 'manifest.json'
if (-not (Test-Path -LiteralPath $ManifestPath)) {
    throw "UXP manifest not found: $ManifestPath"
}

$manifest = Get-Content -LiteralPath $ManifestPath -Raw | ConvertFrom-Json
$PluginId = [string]$manifest.id
if (-not $PluginId) {
    throw "UXP manifest has no plugin id: $ManifestPath"
}

$UxpPluginsDir = Join-Path $env:APPDATA 'Adobe\UXP\Plugins\External'
$PluginDestDir = Join-Path $UxpPluginsDir $PluginId
$UsesPs2022Runtime = Test-Path -LiteralPath (Join-Path $PluginSrcDir 'ps2022.js')

Write-Host ''
Write-Host '============================================' -ForegroundColor Cyan
Write-Host '  Deploy AI Auto Path to Photoshop 2022    ' -ForegroundColor Cyan
Write-Host '============================================' -ForegroundColor Cyan
Write-Host "Plugin ID  : $PluginId"
Write-Host "Source     : $PluginSrcDir"
Write-Host "Target     : $PluginDestDir"
Write-Host ''

if (-not $UsesPs2022Runtime -and -not $SkipBuild) {
    Write-Host '[1/4] Building UXP bundle...' -ForegroundColor Yellow
    Push-Location $PluginSrcDir
    try {
        if (-not (Test-Path -LiteralPath 'node_modules')) {
            npm install
            if ($LASTEXITCODE -ne 0) { throw 'npm install failed.' }
        }
        npm run build
        if ($LASTEXITCODE -ne 0) { throw 'UXP build failed.' }
    }
    finally {
        Pop-Location
    }
}
elseif ($UsesPs2022Runtime) {
    Write-Host '[1/4] Photoshop 2022 static runtime - no build required.' -ForegroundColor Gray
}
else {
    Write-Host '[1/4] Build skipped.' -ForegroundColor Gray
}

if ($UsesPs2022Runtime) {
    $filesToCopy = @(
        @{ Src = 'manifest.json'; Dest = 'manifest.json' },
        @{ Src = 'index.html'; Dest = 'index.html' },
        @{ Src = 'ps2022.css'; Dest = 'ps2022.css' },
        @{ Src = 'ps2022.js'; Dest = 'ps2022.js' }
    )
}
else {
    $distFile = Join-Path $PluginSrcDir 'dist\index.js'
    if (-not (Test-Path -LiteralPath $distFile)) {
        throw "UXP bundle not found: $distFile"
    }
    $filesToCopy = @(
        @{ Src = 'manifest.json'; Dest = 'manifest.json' },
        @{ Src = 'index.html'; Dest = 'index.html' },
        @{ Src = 'dist\index.js'; Dest = 'dist\index.js' },
        @{ Src = 'src\ui\styles.css'; Dest = 'src\ui\styles.css' }
    )
}

Write-Host '[2/4] Preparing destination...' -ForegroundColor Yellow
if ($Force -and (Test-Path -LiteralPath $PluginDestDir)) {
    $resolvedRoot = [IO.Path]::GetFullPath($UxpPluginsDir).TrimEnd('\') + '\'
    $resolvedTarget = [IO.Path]::GetFullPath($PluginDestDir)
    if (-not $resolvedTarget.StartsWith($resolvedRoot, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to remove a destination outside the UXP External directory: $resolvedTarget"
    }
    Remove-Item -LiteralPath $resolvedTarget -Recurse -Force
}
New-Item -ItemType Directory -Path $PluginDestDir -Force | Out-Null

Write-Host '[3/4] Copying plugin files...' -ForegroundColor Yellow
foreach ($file in $filesToCopy) {
    $srcPath = Join-Path $PluginSrcDir $file.Src
    $destPath = Join-Path $PluginDestDir $file.Dest
    if (-not (Test-Path -LiteralPath $srcPath)) {
        throw "Required plugin file is missing: $srcPath"
    }
    $destParent = Split-Path -Parent $destPath
    New-Item -ItemType Directory -Path $destParent -Force | Out-Null
    Copy-Item -LiteralPath $srcPath -Destination $destPath -Force
    Write-Host "  [OK] $($file.Dest)" -ForegroundColor Green
}

Write-Host '[4/4] Verifying deployed files...' -ForegroundColor Yellow
foreach ($file in $filesToCopy) {
    $srcPath = Join-Path $PluginSrcDir $file.Src
    $destPath = Join-Path $PluginDestDir $file.Dest
    $sourceHash = (Get-FileHash -LiteralPath $srcPath -Algorithm SHA256).Hash
    $destinationHash = (Get-FileHash -LiteralPath $destPath -Algorithm SHA256).Hash
    if ($sourceHash -ne $destinationHash) {
        throw "Deployed file hash mismatch: $($file.Dest)"
    }
}

Write-Host ''
Write-Host 'DEPLOY SUCCESSFUL' -ForegroundColor Green
Write-Host "Installed at: $PluginDestDir" -ForegroundColor Cyan
Write-Host 'Restart Photoshop 2022 to reload the updated UXP controller.'
