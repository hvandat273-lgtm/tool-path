@echo off
setlocal
REM Deploy the Photoshop 2022 UXP plugin using the manifest id and runtime files.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0deploy-to-photoshop.ps1" %*
set EXIT_CODE=%ERRORLEVEL%
if not "%EXIT_CODE%"=="0" pause
exit /b %EXIT_CODE%
