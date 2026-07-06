@echo off
chcp 65001 >nul
cd /d "%~dp0"
python main.py -c "ZDOCS/examples/uhmap/ppoma+uhmap10vs10hete.jsonc"
pause
