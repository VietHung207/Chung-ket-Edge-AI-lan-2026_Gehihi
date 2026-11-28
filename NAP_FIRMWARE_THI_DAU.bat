@echo off
chcp 65001 >nul
echo ==================================================================
echo   GEHIHI - CONG CU TU DONG TIM CONG COM VA NAP FIRMWARE ESP32-S3
echo ==================================================================
powershell -ExecutionPolicy Bypass -File "%~dp0flash_competition_softap.ps1"
echo.
pause
