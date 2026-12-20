@echo off
cd /d "%~dp0..\.."
python -m streamlit run scripts/horses/streamlit_horses_app.py --server.port 8502 --server.headless true
