@echo off
cd /d "%~dp0"
set "PORT=%~1"
if "%PORT%"=="" set "PORT=8618"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m llm_live --port %PORT%
) else (
  python -m llm_live --port %PORT%
)
