@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=D:\ProgramData\anaconda3\python.exe"

if not exist "%PYTHON%" (
  echo Python not found: %PYTHON%
  exit /b 2
)

if /i "%~1"=="check" (
  "%PYTHON%" -B -m experiments.validate_mechanism_v013 check
  if errorlevel 1 exit /b 1
  exit /b 0
)

if /i "%~1"=="all" (
  "%PYTHON%" -B -m experiments.validate_mechanism_v013 check
  if errorlevel 1 exit /b 1
  "%PYTHON%" -B -m experiments.validate_mechanism_v013 all
  if errorlevel 1 exit /b 1
  "%PYTHON%" -B -m experiments.analyze_mechanism_v013
  if errorlevel 1 exit /b 1
  exit /b 0
)

if /i "%~1"=="analyze" (
  "%PYTHON%" -B -m experiments.analyze_mechanism_v013
  if errorlevel 1 exit /b 1
  exit /b 0
)

echo Usage: run_v013.cmd check^|all^|analyze
exit /b 2
