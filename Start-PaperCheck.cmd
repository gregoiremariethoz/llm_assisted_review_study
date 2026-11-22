@echo off
"%~dp0.venv\Scripts\python.exe" -m papercheck.cli launch
if errorlevel 1 pause
