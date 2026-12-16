@echo off
setlocal
cd /d "%~dp0"
call "%~dp0runtime_env.bat"

set "RUNTIME_DIR="
if exist "%KVA_HOME%\active_runtime.txt" set /p RUNTIME_DIR=<"%KVA_HOME%\active_runtime.txt"
if not defined RUNTIME_DIR goto first_install

set "VENV_PYTHON=%RUNTIME_DIR%\Scripts\python.exe"
if not exist "%VENV_PYTHON%" goto first_install

set "REQ_HASH="
if exist "requirements.sha256" set /p REQ_HASH=<"requirements.sha256"
if not defined REQ_HASH goto first_install
if not exist "%RUNTIME_DIR%\requirements-%REQ_HASH%.ready" goto first_install

echo Reusing shared Python packages. Starting the app now...
"%VENV_PYTHON%" -m streamlit run "%~dp0app.py"
pause
exit /b %errorlevel%

:first_install
echo The shared runtime is missing or this version needs new packages.
echo Switching to the installer...
call "%~dp0run_windows.bat"
exit /b %errorlevel%
