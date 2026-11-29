$ErrorActionPreference = 'Stop'
$build = Join-Path $PSScriptRoot 'build'
cmake -S $PSScriptRoot -B $build -G 'Visual Studio 17 2022' -A x64 -DCMAKE_CUDA_ARCHITECTURES=86
if ($LASTEXITCODE) { exit $LASTEXITCODE }
cmake --build $build --config Release
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$dll = Join-Path $build 'Release/rings_eeg_cuda.dll'
$classes = Join-Path $build 'classes'
New-Item -ItemType Directory -Force $classes | Out-Null
javac --release 21 -encoding UTF-8 -d $classes "$PSScriptRoot/../java/RingsBenchmark.java" "$PSScriptRoot/../eeg/EegSimulation.java"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
java "-Drings.eeg.cuda=$dll" -cp $classes EegSimulation --self-test
exit $LASTEXITCODE
