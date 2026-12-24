@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe echo Run run.bat once first. & pause & exit /b 1
.venv\Scripts\python.exe get_model.py || goto :fail
.venv\Scripts\python.exe -m pip install pyinstaller || goto :fail
.venv\Scripts\pyinstaller.exe --noconfirm --clean --name PixelAutopsy --add-data "frontend;frontend" --add-data "models;models" --collect-all timm --collect-all c2pa --collect-all reportlab --collect-submodules uvicorn launcher.py || goto :fail
echo Done: dist\PixelAutopsy\PixelAutopsy.exe
:fail
pause
