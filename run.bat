@echo off
setlocal
set "PY="
if exist "%~dp0.python-path" set /p PY=<"%~dp0.python-path"
if not defined PY set "PY=python"
"%PY%" "%~dp0face_blur_live.py" %*
