@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" -Remove %*
set result=%errorlevel%
if "%~1"=="" pause
exit /b %result%
