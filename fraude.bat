@echo off
cd /d "%~dp0"
set "PY=env\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

"%PY%" -m streamlit run fraude.py
exit /b %errorlevel%