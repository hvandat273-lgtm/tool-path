[CmdletBinding()]
param(
  [Parameter(Mandatory = $true)]
  [string]$PathJson,
  [string]$ImagePath,
  [string]$ExpectedDocument,
  [switch]$AsJson
)

$ErrorActionPreference = 'Stop'
$resolvedJson = (Resolve-Path -LiteralPath $PathJson).Path
$hostBridge = Join-Path $PSScriptRoot '..\plugin-cep\jsx\host.jsx'
if (-not (Test-Path -LiteralPath $hostBridge)) { throw "Photoshop host bridge not found: $hostBridge" }

$photoshop = New-Object -ComObject Photoshop.Application
if ($ImagePath) {
  $resolvedImage = (Resolve-Path -LiteralPath $ImagePath).Path
  $document = $null
  if ($photoshop.Documents.Count -gt 0) {
    try {
      $activePath = [IO.Path]::GetFullPath([string]$photoshop.ActiveDocument.FullName)
      if ($activePath -eq $resolvedImage) { $document = $photoshop.ActiveDocument }
    }
    catch { }
  }
  if (-not $document) { $document = $photoshop.Open($resolvedImage) }
  $photoshop.ActiveDocument = $document
}
else {
  if ($photoshop.Documents.Count -eq 0) { throw 'Photoshop has no active document.' }
  $document = $photoshop.ActiveDocument
}
if ($ExpectedDocument -and $document.Name -ne $ExpectedDocument) {
  throw "Active document changed. Expected '$ExpectedDocument', found '$($document.Name)'."
}

$resultJson = Get-Content -LiteralPath $resolvedJson -Raw
$result = $resultJson | ConvertFrom-Json
if ($result.width -ne [int]$document.Width -or $result.height -ne [int]$document.Height) {
  throw "Path size $($result.width)x$($result.height) does not match active document $([int]$document.Width)x$([int]$document.Height)."
}

# JSON object syntax is valid ExtendScript object-literal syntax. Passing it
# directly avoids Photoshop 23.0's incomplete JSON runtime for large payloads.
$jsx = (Get-Content -LiteralPath $hostBridge -Raw) + "`r`n" + '$._ext.applyPathObject(' + $resultJson + ');'
$replyText = $photoshop.DoJavaScript($jsx)
$reply = $replyText | ConvertFrom-Json
if (-not $reply.ok) { throw $reply.error }

$output = [pscustomobject]@{
  Document = $document.Name
  PathName = $reply.value.name
  SubPathCount = $reply.value.subPathCount
  AnchorCount = $result.quality.anchorCount
  BoundaryErrorP95 = $result.quality.boundaryErrorP95
  QualityScore = $result.quality.qualityScore
}
if ($AsJson) {
  $output | ConvertTo-Json -Compress
}
else {
  $output
}
