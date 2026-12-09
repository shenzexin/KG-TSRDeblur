param([Parameter(Mandatory=$true)][string]$InputImage, [string]$Device='cuda', [string]$Output='runs/prediction', [string]$Python='')
$ErrorActionPreference='Stop'
$source=(Resolve-Path -LiteralPath $InputImage).Path
if (-not $Python) {
    $portable=Join-Path $PSScriptRoot '../../work/python312/python.exe'
    if (Test-Path -LiteralPath $portable) { $Python=(Resolve-Path $portable).Path } else { $Python='python' }
}
Set-Location $PSScriptRoot
& $Python tools/predict_image.py --input $source --detector weights/detector.pt --weights weights --device $Device --output $Output
if ($LASTEXITCODE) { throw 'Inference failed; inspect the error above' }
