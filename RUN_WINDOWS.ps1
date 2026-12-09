param([string]$Python = 'python', [string]$Device = 'cpu', [string]$Output = 'runs/demo')
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
& $Python -c "import sys; assert sys.version_info >= (3,11), 'Use Python 3.11 or newer'"
if ($LASTEXITCODE) { throw 'Python version check failed' }
& $Python -m pip install -e '.[dev]'
if ($LASTEXITCODE) { throw 'Dependency installation failed' }
& $Python -m pytest -q
if ($LASTEXITCODE) { throw 'Tests failed' }
& $Python tools/reproduce.py --demo --device $Device --output $Output
if ($LASTEXITCODE) { throw 'Training failed; inspect execution.log' }
