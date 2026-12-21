@echo off
title SignVerify AI Multi-User Server
color 0A
echo =======================================================================
echo     SIGNVERIFY AI - SIGNATURE FORGERY DETECTION PRODUCTION SERVER
echo =======================================================================
echo.
cd /d "%~dp0"

:: Check if venv exists
if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment 'venv' not found in this directory.
    echo Please ensure python virtual environment is initialized.
    pause
    exit /b
)

:: Get Local IP Address
for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /i "IPv4"') do (
    set LOCAL_IP=%%a
    goto :found_ip
)
set LOCAL_IP= 127.0.0.1
:found_ip

:: Clean space from IP variable
set LOCAL_IP=%LOCAL_IP: =%

echo Starting multi-threaded WSGI server for unlimited multi-user access...
echo.
echo -----------------------------------------------------------------------
echo  ACCESS URLS FOR ALL BROWSERS & DEVICES:
echo -----------------------------------------------------------------------
echo  1. On This Computer : http://127.0.0.1:5000
echo  2. On Same Wi-Fi / LAN: http://%LOCAL_IP%:5000
echo -----------------------------------------------------------------------
echo  Note: Anyone on your Wi-Fi/Network can use URL #2 on Chrome, Safari,
echo        Edge, Firefox, Mobile Phones, Tablets, and PCs without limits!
echo =======================================================================
echo.

:: Open default web browser locally after brief delay for server initialization
start "" /b cmd /c "timeout /t 3 /nobreak >nul & start http://127.0.0.1:5000"

:: Start Waitress Production Server via python
"venv\Scripts\python.exe" app.py

pause
