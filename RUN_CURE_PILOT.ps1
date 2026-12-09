param(
    [string]$Python = 'python',
    [Parameter(Mandatory=$true)][string]$VideoRoot,
    [string]$OutputRoot = 'runs/cure_motion_pilot'
)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $env:OMP_NUM_THREADS = '2'
    $dataRoot = Join-Path $OutputRoot 'data'
    if (-not (Test-Path (Join-Path $dataRoot 'inventory.json'))) {
        if (Test-Path $dataRoot) { throw 'Incomplete data output exists; choose a new OutputRoot.' }
        & $Python -m tools.prepare_cure_motion_rois --input $VideoRoot --output $dataRoot
        if ($LASTEXITCODE -ne 0) { throw 'Data preparation failed.' }
    }
    & $Python -m tools.run_cure_pilot --data $dataRoot --output (Join-Path $OutputRoot 'experiment') --initial 'weights/reconstruction.pt'
    if ($LASTEXITCODE -ne 0) { throw 'Training/evaluation failed. Inspect output logs.' }
} finally { Pop-Location }
