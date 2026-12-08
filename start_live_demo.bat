@echo off
chcp 65001 >nul
cd /d "%~dp0"
python -m live_demo.server %*
pause
