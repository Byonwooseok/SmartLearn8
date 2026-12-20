@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
if exist ".venv8\Scripts\python.exe" goto install
py -3.12 -m venv .venv8
if errorlevel 1 goto failed
:install
".venv8\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv8\Scripts\python.exe" -m pip check
if errorlevel 1 goto failed
echo Cai dat xong. Mo CHAY_DEMO.cmd
pause
exit /b 0
:failed
echo Kiem tra Python 3.12 x64, ket noi Internet va cac phien ban trong requirements.txt.
pause
exit /b 1
