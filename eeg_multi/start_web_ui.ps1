param(
    [int]$Port = 8787,
    [string]$Manifest = "",
    [string]$Graph = "",
    [string]$Coordinates = "",
    [string]$OutDir = "",
    [string]$TempDir = "",
    [string]$ImportSrcDir = "",
    [string]$AnalysisDir = "",
    [string]$ConfigFile = "",
    [string]$Python = "",
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Repo = Split-Path -Parent $Here

if (-not $Python) {
    $candidates = @(
        (Join-Path $Repo ".venv\Scripts\python.exe"),
        "C:\rings-eeg\.venv\Scripts\python.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { $Python = $c; break }
    }
    if (-not $Python) { $Python = "python" }
}

if ($TempDir) {
    New-Item -ItemType Directory -Force -Path $TempDir | Out-Null
    $env:TEMP = $TempDir
    $env:TMP = $TempDir
}

$argsList = @(
    (Join-Path $Here "web_ui.py"),
    "--port", "$Port"
)
if ($Manifest)     { $argsList += @("--manifest", $Manifest) }
if ($Graph)        { $argsList += @("--graph", $Graph) }
if ($Coordinates)  { $argsList += @("--coordinates", $Coordinates) }
if ($OutDir)       { $argsList += @("--out-dir", $OutDir) }
if ($TempDir)      { $argsList += @("--temp-dir", $TempDir) }
if ($ImportSrcDir) { $argsList += @("--import-src-dir", $ImportSrcDir) }
if ($AnalysisDir)  { $argsList += @("--analysis-dir", $AnalysisDir) }
if ($ConfigFile)   { $argsList += @("--config-file", $ConfigFile) }
if ($NoBrowser)    { $argsList += @("--no-browser") }

Write-Host "Starting RINGS EEG Web Control Panel on http://127.0.0.1:$Port ..." -ForegroundColor Cyan
& $Python @argsList
