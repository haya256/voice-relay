@echo off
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
    "%~dp0uv.exe" run voice_relay.py --ask
) else (
    "%~dp0uv.exe" run voice_relay.py %*
)
