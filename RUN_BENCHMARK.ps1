$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (!(Test-Path '.venv\Scripts\python.exe')) { py -3.12 -m venv .venv; if ($LASTEXITCODE -ne 0) { throw 'Install Python 3.12 first' } }
$python = '.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
if (!(Test-Path 'data\train_FD001.txt') -or !(Test-Path 'data\test_FD001.txt') -or !(Test-Path 'data\RUL_FD001.txt')) {
    if (Test-Path 'CMAPSSData.zip') { & $python data.py --out data --archive CMAPSSData.zip } else { & $python data.py --out data }
    if ($LASTEXITCODE -ne 0) { throw 'Download failed; obtain CMAPSSData.zip from https://zenodo.org/records/15346912 and rerun' }
}
& $python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
$out = 'runs/fd001-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
& $python train.py --data data --out $out --epochs 10
if ($LASTEXITCODE -ne 0) { throw 'Benchmark failed' }
Write-Host "Results: $out/metrics.json"
Write-Host "To serve: set MODEL_PATH to $out/model.joblib, then run python -m uvicorn api:app --port 8000"
