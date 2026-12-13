@echo off
setlocal
cd /d "%~dp0"
"D:\ProgramData\anaconda3\python.exe" -B -m experiments.monitor_v012 %*
set "rc=%errorlevel%"
if "%~1"=="" pause
exit /b %rc%
