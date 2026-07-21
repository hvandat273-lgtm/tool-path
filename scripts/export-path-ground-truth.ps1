[CmdletBinding()]
param(
  [Parameter(Mandatory = $true, ValueFromPipeline = $true)]
  [string[]]$InputPath,
  [string]$OutputDirectory = "$(Join-Path $PSScriptRoot '..\datasets\ground-truth\photoshop')"
)

begin {
  $ErrorActionPreference = 'Stop'
  $python = Join-Path $PSScriptRoot '..\ai-engine\.venv\Scripts\python.exe'
  $importer = Join-Path $PSScriptRoot '..\ai-engine\scripts\import_photoshop_ground_truth.py'
  if (-not (Test-Path -LiteralPath $python)) { throw "AI engine Python not found: $python" }
  if (-not (Test-Path -LiteralPath $importer)) { throw "Ground-truth importer not found: $importer" }
  $sources = @()
}

process {
  foreach ($candidate in $InputPath) {
    $sources += (Resolve-Path -LiteralPath $candidate).Path
  }
}

end {
  # Direct APP13 parsing preserves Photoshop's signed 8.24 coordinates and is
  # much faster than enumerating thousands of PathPoints through COM.
  & $python $importer @sources --output $OutputDirectory
  if ($LASTEXITCODE -ne 0) { throw "Ground-truth importer failed with exit code $LASTEXITCODE" }
}
