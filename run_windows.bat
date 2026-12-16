@echo off
setlocal
cd /d "%~dp0"
call "%~dp0runtime_env.bat"

echo ==============================================
echo Korean Voice Analyzer v5.4.8.6 - Segment Evidence Context
echo ==============================================
echo.
echo Program files stay in this folder.
echo Python packages, caches, and the latest report are reused from:
echo %KVA_HOME%
echo.

set "PYTHON_CMD="
py --version >nul 2>nul
if not errorlevel 1 set "PYTHON_CMD=py"

if not defined PYTHON_CMD (
    python --version >nul 2>nul
    if not errorlevel 1 set "PYTHON_CMD=python"
)

if not defined PYTHON_CMD (
    echo Python was not found.
    echo Please install Python 3.12 or newer and check Add python.exe to PATH.
    pause
    exit /b 1
)

%PYTHON_CMD% --version
for /f "delims=" %%V in ('%PYTHON_CMD% -c "import sys; print('py'+str(sys.version_info.major)+str(sys.version_info.minor))"') do set "PY_TAG=%%V"
if not defined PY_TAG (
    echo Failed to identify the Python version.
    pause
    exit /b 1
)

set "RUNTIME_DIR=%KVA_HOME%\runtime-%PY_TAG%"
set "VENV_PYTHON=%RUNTIME_DIR%\Scripts\python.exe"

if not exist "%VENV_PYTHON%" (
    echo.
    echo Creating the shared Python runtime once...
    %PYTHON_CMD% -m venv "%RUNTIME_DIR%"
    if errorlevel 1 (
        echo Failed to create the shared Python runtime.
        pause
        exit /b 1
    )
)

set "REQ_HASH="
if exist "requirements.sha256" set /p REQ_HASH=<"requirements.sha256"
if not defined REQ_HASH (
    echo Package-list ID file was not found.
    pause
    exit /b 1
)

set "BOOTSTRAP_MARKER=%RUNTIME_DIR%\pip-bootstrap.ready"
set "REQUIREMENTS_MARKER=%RUNTIME_DIR%\requirements-%REQ_HASH%.ready"

if not exist "%BOOTSTRAP_MARKER%" (
    echo.
    echo Preparing the package installer. This happens only once per Python version...
    "%VENV_PYTHON%" -m pip install --upgrade pip setuptools wheel
    if errorlevel 1 (
        echo Package installer preparation failed.
        pause
        exit /b 1
    )
    >"%BOOTSTRAP_MARKER%" echo ready
)

if not exist "%REQUIREMENTS_MARKER%" (
    echo.
    echo Installing packages required by this version...
    echo The first shared installation may take several minutes.
    "%VENV_PYTHON%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo Package installation failed.
        echo Python 3.12 is recommended if installation keeps failing.
        pause
        exit /b 1
    )
    >"%REQUIREMENTS_MARKER%" echo %REQ_HASH%
) else (
    echo.
    echo Shared packages are already ready. Installation skipped.
)

>"%KVA_HOME%\active_runtime.txt" echo %RUNTIME_DIR%

echo.
echo Starting the app...
echo Open browser: http://localhost:8501
echo Stop: press Ctrl+C in this window.
echo.
"%VENV_PYTHON%" -m streamlit run "%~dp0app.py"

pause
