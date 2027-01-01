@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"
set "P=runtime\python\python.exe"
if not exist "%P%" (
  echo install.cmd를 먼저 실행하세요.
  exit /b 1
)
if exist "runtime\supervisor.pid" (
  echo 설치할 작업실 서버를 먼저 종료하세요.
  exit /b 1
)
echo NVIDIA CUDA 12.8 및 Qwen3-8B 선택 설치
"%P%" -B -s -m pip install --disable-pip-version-check --only-binary=:all: --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128 || goto failed
"%P%" -B -s -m pip install --disable-pip-version-check --only-binary=:all: -r requirements-gpu.txt || goto failed
"%P%" -B -s -m pip check || goto failed
"%P%" -B -s -X utf8 -c "import torch,transformers; print(torch.__version__,transformers.__version__);assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'BF16 CUDA GPU required'" || goto failed
"%P%" -B -s -X utf8 -m operations.fetch_model models\Qwen3-8B || goto failed
echo 모델 파일 14개 검증 완료. start.cmd를 실행하세요.
exit /b 0
:failed
echo GPU 설정을 완료하지 못했습니다. 위의 오류와 GPU 드라이버를 확인하세요.
if /I not "%~1"=="--no-pause" pause
exit /b 1
