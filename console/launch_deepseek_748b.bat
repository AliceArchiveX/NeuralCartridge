@echo off
chcp 65001 >nul
set PYTHONDONTWRITEBYTECODE=1
echo Launching NeuralCartridge Console on DeepSeek-V4.1-Flash-1214 748B (PeakVRAM ~ 5.2 GiB)...
python -B "%~dp0server.py" --model v41_748b --host 127.0.0.1 --port 7860
pause
