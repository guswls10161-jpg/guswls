@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONHOME="
set "PYTHONPATH="
"%~dp0runtime\python\python.exe" -B -s -X utf8 -u "%~dp0run_all.py" unshare %*
set "studio_status=%errorlevel%"
if errorlevel 1 pause
exit /b %studio_status%
