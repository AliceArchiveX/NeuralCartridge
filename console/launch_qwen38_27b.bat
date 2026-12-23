@echo off
chcp 65001 >nul
set PYTHONDONTWRITEBYTECODE=1
echo Launching NeuralCartridge Console on Qwen3.8-27B-FP8 Pure Dense (PeakVRAM ~ 1.9 GiB)...
python -B "%~dp0server.py" --model qwen38_27b --host 127.0.0.1 --port 7860
pause
