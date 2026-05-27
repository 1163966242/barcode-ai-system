@echo off
chcp 65001 >nul
title BarcodeApp — 一键构建

echo ============================================================
echo    BarcodeApp v4.2 — 一键构建脚本
echo ============================================================
echo.

set "PROJ_ROOT=%~dp0"
cd /d "%PROJ_ROOT%"

:: ================================================================
:: 1. 环境检查
:: ================================================================
echo [1/5] 检查构建环境...

python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] 未检测到 Python，请先安装 Python 3.8+
    pause && exit /b 1
)
echo   Python: 已就绪

python -c "import PyInstaller" >nul 2>&1
if %errorlevel% neq 0 (
    echo [提示] PyInstaller 未安装，正在安装...
    python -m pip install pyinstaller --quiet
)
echo   PyInstaller: 已就绪

if not exist "assets\icon.ico" (
    echo [警告] assets\icon.ico 不存在，正在生成...
    python -c "from PIL import Image; img=Image.new('RGBA',(256,256),(15,52,96,255)); img.save('assets/icon.ico',format='ICO',sizes=[(256,256),(128,128),(64,64),(48,48),(32,32),(16,16)])"
)

:: ================================================================
:: 2. 清理旧构建
:: ================================================================
echo.
echo [2/5] 清理旧构建...

if exist "dist\BarcodeApp" rmdir /s /q "dist\BarcodeApp" 2>nul
if exist "dist\BarcodeAISystem" rmdir /s /q "dist\BarcodeAISystem" 2>nul
if exist "build\BarcodeApp" rmdir /s /q "build\BarcodeApp" 2>nul
if exist "build\BarcodeAISystem" rmdir /s /q "build\BarcodeAISystem" 2>nul

:: ================================================================
:: 3. PyInstaller 打包
:: ================================================================
echo.
echo [3/5] 开始 PyInstaller 打包 (5-15分钟)...
python -m PyInstaller BarcodeAISystem.spec --noconfirm --log-level=WARN

if %errorlevel% neq 0 (
    echo [错误] PyInstaller 打包失败!
    pause && exit /b 1
)
echo   打包完成!

:: ================================================================
:: 4. 复制到 release
:: ================================================================
echo.
echo [4/5] 复制到 release\BarcodeApp\ ...

if not exist "release\BarcodeApp" mkdir "release\BarcodeApp"

copy /y "dist\BarcodeApp\BarcodeApp.exe" "release\BarcodeApp\" >nul
if exist "release\BarcodeApp\_internal" rmdir /s /q "release\BarcodeApp\_internal" 2>nul
xcopy /e /i /q "dist\BarcodeApp\_internal" "release\BarcodeApp\_internal" >nul

echo BarcodeApp v4.2 stable > "release\BarcodeApp\VERSION.txt"
echo Build: %date% %time:~0,5% >> "release\BarcodeApp\VERSION.txt"

echo   已复制到 release\BarcodeApp\

:: ================================================================
:: 5. 完成
:: ================================================================
echo.
echo ============================================================
echo    构建完成!
echo    输出: release\BarcodeApp\BarcodeApp.exe
echo    安装: release\BarcodeApp\安装.bat
echo ============================================================

explorer "release\BarcodeApp"
pause
