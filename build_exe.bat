@echo off
REM ============================================================
REM  Builds dist\btlab.exe on Windows. Double-click this file.
REM  Needs Python 3.10+ from https://www.python.org/downloads/
REM  (tick "Add python.exe to PATH" during install). One-time only.
REM ============================================================
cd /d "%~dp0"
where python >nul 2>nul || (echo Python not found. Install it from python.org and tick "Add to PATH". & pause & exit /b 1)

if not exist .buildenv python -m venv .buildenv
call .buildenv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -e ".[stocks,mt5,gui]" pyinstaller || (echo Install failed & pause & exit /b 1)

pyinstaller --noconfirm --clean btlab.spec || (echo Build failed & pause & exit /b 1)

echo.
echo ============================================================
echo  Done:  %~dp0dist\btlab.exe
echo  Copy btlab.exe into its own folder (e.g. C:\btlab\) and
echo  double-click it. Data, reports and logs are kept next to it.
echo ============================================================
pause
