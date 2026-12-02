param(
    [string]$OutDir = "D:\rings-multi-patient-study\gpu_build",
    [string]$TempDir = "D:\rings-multi-patient-study\tmp",
    [string]$Arch = "sm_86"
)

$ErrorActionPreference = "Stop"

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
New-Item -ItemType Directory -Force -Path $TempDir | Out-Null

$env:TEMP = $TempDir
$env:TMP = $TempDir

$repoSrc = Join-Path $PSScriptRoot "src"
$mainCu = Join-Path $repoSrc "rings_gpu_main.cu"
$outExe = Join-Path $OutDir "rings_gpu_multi.exe"

# Locate MSVC cl.exe (VS 2019/2022 BuildTools or Community/Pro/Enterprise)
$clCandidates = @(
    "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Tools\MSVC\*\bin\Hostx64\x64\cl.exe",
    "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\*\bin\Hostx64\x64\cl.exe",
    "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\*\bin\Hostx64\x64\cl.exe",
    "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Tools\MSVC\*\bin\Hostx64\x64\cl.exe"
)
$clExe = $null
foreach ($pat in $clCandidates) {
    $found = Get-ChildItem -Path $pat -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | Select-Object -First 1
    if ($found) { $clExe = $found.FullName; break }
}
if (-not $clExe) {
    $cmd = Get-Command cl.exe -ErrorAction SilentlyContinue
    if ($cmd) { $clExe = $cmd.Source }
}
if (-not $clExe) {
    throw "MSVC cl.exe not found! Install VS Build Tools or add cl.exe to PATH."
}
$clDir = Split-Path -Parent $clExe
$env:PATH = "$clDir;$env:PATH"

Write-Host "[build_gpu] Compiling rings_gpu_multi.exe (--fmad=false, -arch=$Arch) -> $outExe"
# Strict IEEE-754 float64: --fmad=false on device AND /fp:precise /fp:contract- (MSVC default is no FMA) on host
& nvcc -O3 -std=c++17 "-arch=$Arch" --fmad=false `
    -Xcompiler "/O2 /fp:precise /EHsc /W3 /wd4996" `
    -ccbin $clExe `
    -I $repoSrc `
    $mainCu -o $outExe

if ($LASTEXITCODE -ne 0) {
    throw "nvcc build failed with exit code $LASTEXITCODE"
}
Write-Host "[build_gpu] SUCCESS: $outExe"
