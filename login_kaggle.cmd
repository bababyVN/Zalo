@echo off
set "KAGGLE_CONFIG_DIR=%~dp0.publish\kaggle-auth"
set "PYTHONUTF8=1"
if not exist "%KAGGLE_CONFIG_DIR%" mkdir "%KAGGLE_CONFIG_DIR%"
"%~dp0.venv\Scripts\python.exe" "%~dp0tools\kaggle_cli.py" auth login
pause
