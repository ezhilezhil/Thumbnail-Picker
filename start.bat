@echo off
cd /d "%~dp0"
if not exist .venv (
  echo First run: setting up Python environment...
  python -m venv .venv
  .venv\Scripts\python.exe -m pip install -r requirements.txt
)
.venv\Scripts\python.exe app.py
pause
