@echo off
rem Starts the app with whichever Python is on PATH.
setlocal
cd /d "%~dp0"
set "PY="
where python >nul 2>nul && set "PY=python"
if not defined PY ( where py >nul 2>nul && set "PY=py -3" )
if not defined PY (
    echo Python was not found. Install Python 3.10 or newer, then run: pip install -r requirements.txt
    pause
    exit /b 1
)
echo Open http://127.0.0.1:5000  (Ctrl+C to stop)
%PY% -m app
pause
