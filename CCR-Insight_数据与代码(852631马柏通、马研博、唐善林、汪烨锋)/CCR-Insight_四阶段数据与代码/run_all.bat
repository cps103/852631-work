@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  py -m venv .venv
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
".venv\Scripts\python.exe" scripts\run_all.py
if errorlevel 1 exit /b %errorlevel%
echo.
echo All results regenerated. See results\ and models\model_bundle.joblib.
