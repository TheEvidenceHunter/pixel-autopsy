@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe python -m venv .venv || goto :fail
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto :fail
.venv\Scripts\python.exe get_model.py || echo WARNING: AI detector not downloaded. The app will run WITHOUT AI detection.
echo.
echo Open http://127.0.0.1:8000 in your browser. Keep this window open.
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
:fail
pause
