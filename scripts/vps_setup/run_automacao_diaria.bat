@echo off
cd /d "%~dp0..\.."
python -m src.greyhounds.run_daily
python -m src.horses.run_daily
