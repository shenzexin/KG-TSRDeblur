param(
    [Parameter(Mandatory=$true)][string]$VideoRoot,
    [Parameter(Mandatory=$true)][string]$PairData,
    [Parameter(Mandatory=$true)][string]$RoiInitialization,
    [string]$GeometryJson = '',
    [string]$Python = 'python',
    [string]$OutputRoot = 'runs/cure_extension',
    [string]$StaticInitialization = 'weights/reconstruction.pt',
    [string]$CocoInitialization = 'yolov8n-coco.pt'
)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $env:OMP_NUM_THREADS = '2'
    $env:OPENCV_FFMPEG_THREADS = '1'
    $PairData = (Resolve-Path -LiteralPath $PairData).Path
    $RoiInitialization = (Resolve-Path -LiteralPath $RoiInitialization).Path
    if (-not $GeometryJson) { $GeometryJson = Join-Path $PairData 'inventory.json' }
    $GeometryJson = (Resolve-Path -LiteralPath $GeometryJson).Path
    function Run-Python([string[]]$Arguments) {
        & $Python @Arguments
        if ($LASTEXITCODE -ne 0) { throw "Experiment command failed: $($Arguments -join ' ')" }
    }
    if (-not (Test-Path (Join-Path $OutputRoot 'observations/inventory.json'))) {
        Run-Python @('-m','tools.prepare_cure_observations','--video-root',$VideoRoot,'--pairs',$PairData,'--output',(Join-Path $OutputRoot 'observations'))
    }
    Run-Python @('-m','tools.run_cure_extension','--root',$OutputRoot,'--data',$PairData,'--initial',$StaticInitialization,'--roi-initial',$RoiInitialization,'--coco-initial',$CocoInitialization)
    Run-Python @('-m','tools.run_cure_guidance_extension','--root',$OutputRoot,'--data',$PairData,'--geometry-json',$GeometryJson,'--initial',$StaticInitialization)
    Run-Python @('-m','tools.download_restormer_reference','--output',(Join-Path $OutputRoot 'external/restormer'))
    Run-Python @('-m','tools.evaluate_cure_extension','--root',$OutputRoot,'--data',$PairData,'--initial',$StaticInitialization,'--roi-initial',$RoiInitialization)
    Run-Python @('-m','tools.evaluate_cure_pipeline','--root',$OutputRoot,'--video-root',$VideoRoot,'--pairs',$PairData,'--geometry-json',$GeometryJson)
    Run-Python @('-m','tools.package_cure_extension','--root',$OutputRoot)
} finally { Pop-Location }
