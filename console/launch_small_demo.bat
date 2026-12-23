@echo off
cd /d "%~dp0\.."
python -B console/server.py --model small_hf --host 127.0.0.1 --port 7860 %*
pause
