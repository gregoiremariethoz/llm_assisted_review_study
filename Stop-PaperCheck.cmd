@echo off
"%~dp0.venv\Scripts\python.exe" -m papercheck.cli stop
if errorlevel 1 pause
