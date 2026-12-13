@echo off
setlocal
cd /d "%~dp0"
"D:\ProgramData\anaconda3\python.exe" -B -m experiments.validate_trend_pair_v012 %*
set "rc=%errorlevel%"
if not "%rc%"=="0" echo STOPPED. See the error above. Resume only with the same code, manifest and command.
if "%~1"=="" pause
exit /b %rc%
