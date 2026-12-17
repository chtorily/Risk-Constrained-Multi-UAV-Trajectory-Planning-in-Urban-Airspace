@echo off
setlocal
cd /d "%~dp0\.."

if defined PYTHON (
  set "PY=%PYTHON%"
) else if exist ".venv\Scripts\python.exe" (
  set "PY=.venv\Scripts\python.exe"
) else (
  set "PY=py -3"
)

set "OUT=%~1"
if "%OUT%"=="" set "OUT=smoke_results"

%PY% -I -c "import numpy, scipy, psutil, mpmath" >nul 2>&1
if errorlevel 1 (
  echo Missing runtime dependencies under isolated mode ^(-I^). Install in a venv: python -m pip install -e .
  exit /b 2
)

%PY% -I -c "import p3da" >nul 2>&1
if errorlevel 1 goto legacy_entry

%PY% -I -B -m p3da verify-inputs --suite full || goto failure
%PY% -I -B -m p3da reproduce --suite smoke --output "%OUT%" || goto failure
%PY% -I -B -m p3da compare-fingerprints "%OUT%" || goto failure
goto summary

:legacy_entry
%PY% -I -B reproduce.py check --suite all || goto failure
%PY% -I -B reproduce.py pipeline --suite smoke --output "%OUT%" || goto failure
%PY% -I -B verification\compare.py "%OUT%" || goto failure

:summary
type "%OUT%\reports\setting_outcome_counts.csv"
echo Smoke verification complete. Reports at %OUT%\reports
if /i "%~2"=="--pause" pause
exit /b 0

:failure
echo Verification failed. Check logs in %OUT%.
if /i "%~2"=="--pause" pause
exit /b 1
