@echo off
chcp 65001 >nul
cd /d "%~dp0"
python ../../BuildWindowsRender.py
python ../../BuildWindowsServer.py
pause
