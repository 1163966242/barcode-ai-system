@echo off
chcp 65001 >nul
title Barcode AI System

:: 如果存在虚拟环境则激活
if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
)

echo ============================================================
echo    Barcode AI System v4.2
echo    工业级条码识别系统
echo ============================================================
echo.
echo 启动图形界面...

python barcode_gui.py

if %errorlevel% neq 0 (
    echo.
    echo [错误] 启动失败，请先运行 install.bat 安装依赖
    pause
)
