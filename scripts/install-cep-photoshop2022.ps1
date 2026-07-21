[CmdletBinding()]
param(
  [string]$Destination = "$env:APPDATA\Adobe\CEP\extensions\com.local.autopath.cep",
  [string]$SharedDestination = "${env:ProgramFiles(x86)}\Common Files\Adobe\CEP\extensions\com.local.autopath.cep"
)

$ErrorActionPreference = 'Stop'
$source = Join-Path $PSScriptRoot '..\plugin-cep'
if (-not (Test-Path (Join-Path $source 'CSXS\manifest.xml'))) {
  throw "CEP source not found: $source"
}

New-Item -ItemType Directory -Force -Path $Destination | Out-Null
Copy-Item -Path (Join-Path $source '*') -Destination $Destination -Recurse -Force

# Some Photoshop 2022 installations ignore the per-user CEP scan path. Install
# the identical unsigned development extension in Adobe's shared CEP location
# as well so either discovery path can load it.
$sharedInstalled = $false
try {
  New-Item -ItemType Directory -Force -Path $SharedDestination | Out-Null
  Copy-Item -Path (Join-Path $source '*') -Destination $SharedDestination -Recurse -Force
  $sharedInstalled = $true
}
catch [System.UnauthorizedAccessException] {
  Write-Warning "Shared CEP location requires elevated PowerShell. Per-user installation completed: $Destination"
}

$registryPath = 'HKCU:\Software\Adobe\CSXS.11'
New-Item -Path $registryPath -Force | Out-Null
New-ItemProperty -Path $registryPath -Name PlayerDebugMode -Value '1' -PropertyType String -Force | Out-Null

Write-Host "CEP extension installed: $Destination"
if ($sharedInstalled) {
  Write-Host "CEP shared extension installed: $SharedDestination"
}
Write-Host 'Restart Photoshop, then open Window > Extensions (Legacy) > AI Auto Path (Photoshop 2022).'
