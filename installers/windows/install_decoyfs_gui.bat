@echo off
REM Double-click to install the DecoyFS graphical interface for the current Windows user.
REM No administrator rights needed. Internet is needed once, to download Python packages.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_decoyfs_gui.ps1" %*
echo.
pause
