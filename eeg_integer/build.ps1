param(
    [ValidateSet("cpu", "cuda", "both")][string]$Backend = "both",
    [string]$BuildDir = "D:\rings-multi-patient-study\integer_build",
    [string]$Python = "C:\rings-eeg\.venv\Scripts\python.exe",
    [string]$Arch = "sm_86"
)
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
$tempDir = Join-Path $BuildDir "tmp"
New-Item -ItemType Directory -Force -Path $tempDir | Out-Null
$env:TEMP = $tempDir
$env:TMP = $tempDir

# Import the compiler environment into this process; never print `set` output.
# This supplies both cl.exe and the matching Windows SDK include/library paths.
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $candidates = @(
        "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\Common7\Tools\VsDevCmd.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat",
        "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\Common7\Tools\VsDevCmd.bat"
    )
    $devCmd = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $devCmd) { throw "MSVC environment unavailable. Run from an x64 Developer PowerShell." }
    $setup = '"{0}" -arch=x64 -host_arch=x64 >nul && set' -f $devCmd
    $compilerEnvironment = & cmd.exe /d /s /c $setup
    if ($LASTEXITCODE -ne 0) { throw "MSVC environment setup failed" }
    foreach ($line in $compilerEnvironment) {
        if ($line -match '^([^=]+)=(.*)$') {
            [Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
        }
    }
}
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    & $Python -m eeg_integer.build --backend $Backend --build-dir $BuildDir --arch $Arch
    if ($LASTEXITCODE -ne 0) { throw "Integer engine build failed" }
} finally {
    Pop-Location
}
