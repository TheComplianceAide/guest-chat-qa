@echo off
cd /d "%~dp0"
python -m llm_live --port %1
if "%1"=="" python -m llm_live --port 8618
