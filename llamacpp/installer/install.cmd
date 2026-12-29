@echo off
rem Runs install.ps1, which explains its options. Windows does not start .ps1 files on a double-click.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
set result=%errorlevel%
if "%~1"=="" pause
exit /b %result%
