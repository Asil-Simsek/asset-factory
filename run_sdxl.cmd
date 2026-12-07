@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe -m asset_factory serve --backend sdxl --offload model
pause
