param(
    [Parameter(Mandatory=$true)][string]$InputVideo,
    [string]$Device = 'cuda:0',
    [string]$Output = 'runs/cure_video.mp4',
    [string]$WeightsDirectory = '',
    [string]$Restorer = 'restorer.pt',
    [string]$Python = ''
)
$ErrorActionPreference = 'Stop'
$source = (Resolve-Path -LiteralPath $InputVideo).Path
if (-not $WeightsDirectory) { $WeightsDirectory = Join-Path $PSScriptRoot 'weights/cure_tsd' }
$WeightsDirectory = (Resolve-Path -LiteralPath $WeightsDirectory).Path
if (-not $Python) {
    $portable = Join-Path $PSScriptRoot '../../work/python312/python.exe'
    if (Test-Path -LiteralPath $portable) { $Python = (Resolve-Path -LiteralPath $portable).Path }
    else { $Python = 'python' }
}
Push-Location $PSScriptRoot
try {
    $env:OMP_NUM_THREADS = '2'
    & $Python -m kg_tsrdeblur.pipeline --input $source --detector (Join-Path $WeightsDirectory 'detector.pt') --restorer (Join-Path $WeightsDirectory $Restorer) --classifier (Join-Path $WeightsDirectory 'classifier.pt') --classes (Join-Path $WeightsDirectory 'classes.json') --device $Device --output $Output --timing-report ($Output+'.timing.json')
    if ($LASTEXITCODE -ne 0) { throw 'Video inference failed; inspect the error above.' }
} finally { Pop-Location }
