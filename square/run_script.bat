@echo off
setlocal

set SCRIPT=%~1
if "%SCRIPT%"=="" (
    echo Usage: run_script.bat script_name.py
    exit /b 1
)

if not exist "%SCRIPT%" (
    echo Error: file "%SCRIPT%" was not found in the current directory.
    exit /b 1
)

python "%SCRIPT%"
exit /b %ERRORLEVEL%
