$dll = Join-Path $PSScriptRoot 'build/Release/rings_eeg_cuda.dll'
if (!(Test-Path $dll)) { throw 'Run eeg_gpu/build.ps1 first.' }
python "$PSScriptRoot/../eeg/run_eeg.py" --cuda-library $dll @args
exit $LASTEXITCODE
