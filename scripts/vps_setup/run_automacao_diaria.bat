@echo off
cd /d "%~dp0..\.."
python src/greyhounds/run_daily.py
python src/horses/run_daily.py
