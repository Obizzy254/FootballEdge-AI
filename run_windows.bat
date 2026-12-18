@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.10+ and enable Add Python to PATH.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  python -m venv .venv
  if errorlevel 1 goto error
)
echo Installing or updating dependencies...
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto error
echo Starting FootballEdge AI...
.venv\Scripts\python.exe -m streamlit run app.py
if errorlevel 1 goto error
exit /b 0
:error
echo Something went wrong. Check the error above.
pause
exit /b 1
