@echo off
setlocal
cd /d "%~dp0"
"D:\ProgramData\anaconda3\python.exe" -B -m experiments.validate_v011 %*
set "rc=%errorlevel%"
if not "%rc%"=="0" echo STOPPED. See the error above. Resume with the same command.
if "%~1"=="" pause
exit /b %rc%
