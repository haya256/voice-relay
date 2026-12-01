@echo off
rem Skip the "Terminate batch job (Y/N)?" prompt on Ctrl+C:
rem re-run this file with input from nul, so the prompt gets no answer and ends at once.
rem (python gets the keyboard back with "<con" below)
if not defined VOICE_RELAY_NESTED (
    set "VOICE_RELAY_NESTED=1"
    "%~f0" %* <nul
)
set "VOICE_RELAY_NESTED="

rem Keep everything inside this folder (nothing is installed to Windows)
cd /d "%~dp0"
set "UV_CACHE_DIR=%~dp0.local\uv-cache"
set "UV_PYTHON_INSTALL_DIR=%~dp0.local\python"
set "UV_PYTHON_PREFERENCE=only-managed"
set "HF_HOME=%~dp0.local\models"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
set "HF_HUB_VERBOSITY=error"

rem No options: ask them interactively
if "%~1"=="" (
    "%~dp0uv.exe" run voice_relay.py --ask <con
) else (
    "%~dp0uv.exe" run voice_relay.py %* <con
)
