@echo off
rem stemsep launcher for Windows - runs stemsep.py in this folder's own venv (built by setup.ps1).
setlocal
set "S=%~dp0"
if not exist "%S%.venv\Scripts\python.exe" (
  echo stemsep: no venv yet - run "%S%setup.ps1" 1>&2
  exit /b 1
)
set "HF_HUB_DISABLE_TELEMETRY=1"
set "PYTHONWARNINGS=ignore::SyntaxWarning"
set "TRANSFORMERS_VERBOSITY=error"
set "PYTHONUTF8=1"
"%S%.venv\Scripts\python.exe" "%S%stemsep.py" %*
exit /b %ERRORLEVEL%
