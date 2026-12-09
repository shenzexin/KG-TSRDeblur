param([string]$Python='python')
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
& $Python -c "import sys; assert (3,10)<=sys.version_info[:2]<=(3,13), 'Use Python 3.10-3.13'"
if ($LASTEXITCODE) { throw 'Unsupported Python' }
& $Python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
if ($LASTEXITCODE) { throw 'PyTorch installation failed' }
& $Python -m pip install -e '.[dev,video]'
if ($LASTEXITCODE) { throw 'Package installation failed' }
& $Python -c "import torch; print(torch.__version__); print('CUDA:',torch.cuda.is_available())"
if ($LASTEXITCODE) { throw 'Environment verification failed' }
