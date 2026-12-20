@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PY=.venv8\Scripts\python.exe"
if not exist "%PY%" set "PY=..\.venv_M3\Scripts\python.exe"
if not exist "%PY%" (
 echo Chua tim thay Python. Chay CAI_DAT.cmd trong thu muc nay truoc.
 pause
 exit /b 1
)
"%PY%" -u internet8.py
if errorlevel 1 pause
