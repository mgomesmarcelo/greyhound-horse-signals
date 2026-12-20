@echo off
echo Iniciando a API de Sinais...
cd /d "%~dp0..\.."

python scripts\api_server.py
