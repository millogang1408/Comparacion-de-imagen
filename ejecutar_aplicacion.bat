@echo off
setlocal

cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo No se encontro el entorno virtual en venv\Scripts\python.exe
    echo Ejecuta primero: python -m venv venv
    pause
    exit /b 1
)

start "Detector de cambios" "venv\Scripts\python.exe" "main.py"
exit /b 0
