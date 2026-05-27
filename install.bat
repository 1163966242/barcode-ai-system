@echo off
chcp 65001 >nul
title Barcode AI System — 安装程序

echo ============================================================
echo    Barcode AI System v4.2 — 一键安装
echo ============================================================
echo.

:: 检查 Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] 未检测到 Python，请先安装 Python 3.8+
    echo 下载地址: https://www.python.org/downloads/
    pause
    exit /b 1
)
echo [OK] Python 已检测到
python --version
echo.

:: 创建虚拟环境（可选）
if "%1"=="--venv" (
    echo [*] 创建虚拟环境 .venv ...
    python -m venv .venv
    call .venv\Scripts\activate.bat
    echo [OK] 虚拟环境已创建并激活
    echo.
)

:: 升级 pip
echo [*] 升级 pip ...
python -m pip install --upgrade pip --quiet
echo [OK] pip 已升级
echo.

:: 安装依赖
echo [*] 安装依赖包 (requirements.txt) ...
python -m pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [错误] 依赖安装失败，请检查网络连接
    pause
    exit /b 1
)
echo [OK] 依赖安装完成
echo.

:: 验证关键模块
echo [*] 验证关键模块 ...
python -c "import torch; import cv2; import ultralytics; from pyzbar import pyzbar; print('[OK] 所有核心模块正常')" 2>nul
echo.

:: 验证模型文件
if exist "yolov8n.pt" (
    echo [OK] yolov8n.pt 已就绪
) else (
    echo [警告] yolov8n.pt 未找到，首次运行时会自动下载
)

if exist "barcode_ai_system\models\best.pt" (
    echo [OK] best.pt 已就绪
) else (
    echo [警告] barcode_ai_system\models\best.pt 未找到
)

echo.
echo ============================================================
echo    安装完成！
echo    启动方式:
echo      1. 双击 run.bat
echo      2. 命令行: python barcode_gui.py
echo      3. 命令行: python cli.py gui
echo ============================================================
pause
