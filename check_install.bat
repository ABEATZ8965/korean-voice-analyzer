@echo off
setlocal
cd /d "%~dp0"
call "%~dp0runtime_env.bat"

set "RUNTIME_DIR="
if exist "%KVA_HOME%\active_runtime.txt" set /p RUNTIME_DIR=<"%KVA_HOME%\active_runtime.txt"
if not defined RUNTIME_DIR goto not_ready

set "VENV_PYTHON=%RUNTIME_DIR%\Scripts\python.exe"
if not exist "%VENV_PYTHON%" goto not_ready

echo Shared runtime: %RUNTIME_DIR%
"%VENV_PYTHON%" "%~dp0check_install.py"
pause
exit /b %errorlevel%

:not_ready
echo Shared runtime was not found.
echo Run run_windows.bat first.
pause
exit /b 1
