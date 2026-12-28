@echo off
cd /d "%~dp0"
python -m pip install -r req.txt
python main.py

echo.
echo Program finished.
pause