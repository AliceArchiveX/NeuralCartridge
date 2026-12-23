@echo off
chcp 65001 >nul
set PYTHONDONTWRITEBYTECODE=1
if "%QWEN4_PYTHON%"=="" set QWEN4_PYTHON=python
echo Launching NeuralCartridge Console on Qwen4-35B-A3B-FP8 (PeakVRAM ~ 0.4-1.1 GiB inference; up to 2.4 GiB live Tab 2/3)...
"%QWEN4_PYTHON%" -B "%~dp0server.py" --model qwen4_35b --host 127.0.0.1 --port 7860
pause
