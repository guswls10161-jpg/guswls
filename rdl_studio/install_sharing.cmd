@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
if not exist "runtime\python\python.exe" (
  echo install.cmd를 먼저 실행하세요.
  exit /b 1
)
if exist "runtime\supervisor.pid" (
  echo 설치할 작업실 서버를 먼저 종료하세요.
  exit /b 1
)
curl.exe --proto "=https" --proto-redir "=https" -fL --retry 2 --connect-timeout 20 "https://github.com/cloudflare/cloudflared/releases/download/2026.12.2/cloudflared-windows-amd64.exe" -o "runtime\cloudflared.download" || goto failed
"runtime\python\python.exe" -B -s -X utf8 -c "from operations.cloudflare_tunnel import CF,CF_HASH; from operations.fetch_model import sha; f=CF.with_suffix('.download');assert sha(f)==CF_HASH, 'cloudflared SHA-256 mismatch';f.replace(CF)" || goto failed
echo 설치와 검증 완료. 외부 공유는 share.cmd로 직접 켜세요.
exit /b 0
:failed
echo 공유 모듈 준비 실패. 위 오류를 확인하세요.
if /I not "%~1"=="--no-pause" pause
exit /b 1
