@echo off
setlocal
cd /d "%~dp0.."
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PY=.venv8\Scripts\python.exe"
if not exist "%PY%" set "PY=..\.venv_M3\Scripts\python.exe"
if not exist "%PY%" (
 echo Chua tim thay Python. Chay scripts\CAI_DAT.cmd trong thu muc nay truoc.
 pause
 exit /b 1
)
echo Ghi lai sau mo hinh M8_net va ket qua. Chi chay trong ban sao.
choice /M "Tiep tuc"
if errorlevel 2 exit /b 0
"%PY%" -u -m ml.internet8
if errorlevel 1 pause
