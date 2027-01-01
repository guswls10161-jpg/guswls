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
if exist "runtime\supervisor.pid" (
  echo RDL Studio 서버를 먼저 종료하세요.
  exit /b 1
)
if exist "%P%" goto packages
if not exist "runtime" mkdir "runtime" || goto failed
echo [1/3] Python 3.11.18 Windows x64 다운로드 및 SHA-256 확인
curl.exe --proto "=https" --proto-redir "=https" -fL --retry 2 --connect-timeout 20 "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.11.18+20261215-x86_64-pc-windows-msvc-install_only.tar.gz" -o "runtime\python-win64.tar.gz" || goto failed
powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; if([BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([IO.File]::ReadAllBytes('runtime\python-win64.tar.gz'))).Replace('-','') -ne '5A58E2F6B1DAE96D8C6494B9D6452EF428498A6513A6097A157A6569F7AEB489'){throw 'Python SHA-256 mismatch'}" || goto failed
tar.exe -xzf "runtime\python-win64.tar.gz" -C "runtime" || goto failed
:packages
echo [2/3] 배선 계산 및 테스트 패키지 설치
"%P%" -B -s -X utf8 -c "import sys; assert sys.version_info[:2]==(3,11) and sys.maxsize>2**32" || goto failed
"%P%" -B -s -X utf8 -m pip install --disable-pip-version-check --only-binary=:all: -r requirements.txt -r tests\requirements.txt || goto failed
echo [3/3] 정밀 복구 모듈과 100개 전선의 실제 배선 및 검산 확인
"%P%" -B -s -X utf8 -c "from diagnostics.health_check import modules,check_recovery,test_core; from desktop.engine_check import diagnose; print(modules(),check_recovery(),test_core()); r=diagnose();print(r);assert r['routing'] and r['recovery']" || goto failed
echo 설치 완료. start.cmd로 작업실을 열 수 있습니다.
exit /b 0
:failed
echo 설치 또는 검산 실패. 위 메시지를 확인하세요.
if /I not "%~1"=="--no-pause" pause
exit /b 1
