Barcode AI System — 版本记录 (Changelog)
============================================================

v4.2.2-fix-20250526 (2026-05-26 22:52)
  [修复] torch.cuda 模块缺失 — 从 spec excludes 列表移除 (导致 EXE 启动崩溃)
  [修复] BarcodeAISystem.spec — 移除 excludes 中的 torch.cuda 项
  [测试] EXE 启动正常, PyInstaller 重新打包成功 (2945 文件)
  [打包] BarcodeAISystem_v4.2_Setup.exe (388MB, Bandizip自解压EXE)

v4.2.1-fix-20250526 (2026-05-26 22:28)
  [修复] installer.ps1 — SFX解压后$SOURCE_DIR路径错误 (改为$PSScriptRoot)
  [修复] 安装文件验证失败 — 解压目录结构与脚本路径不匹配
  [新增] 开始安装.bat — 更直观的启动文件名
  [测试] 端到端安装流程验证: 2927文件完整复制 + 快捷方式 + 程序启动
  [打包] BarcodeAISystem_v4.2_Setup.exe (388MB, Bandizip自解压EXE)

v4.2.0-test-20250525 (2025-05-25 22:36)
  [修复] path_resolver.py — 新增 PyInstaller frozen 模式支持 (sys._MEIPASS)
  [修复] config_manager.py — 配置文件路径兼容 frozen 环境
  [修复] BarcodeAISystem.spec — 新增 20+ barcode_ai_system 子模块到 hiddenimports
  [新增] setup.bat — Windows 一键安装向导 (桌面快捷方式/开始菜单)
  [新增] 启动.bat / 卸载.bat — 快速启动与卸载脚本
  [新增] README_安装说明.md — 完整安装与使用文档
  [新增] VERSION.txt — 版本信息文件
  [打包] BarcodeAISystem_v4.2_Installer.zip (461MB, 独立EXE免安装)

v4.2.0 (2025-05-24)
  [重构] 统一 API 门面 — BarcodeAISystem 类 (20个公开方法)
  [重构] core/__init__.py — 13个子模块35+ API 统一导出
  [新增] cli.py — 命令行工具 (7个子命令)
  [新增] barcode_ai_system/__main__.py — python -m 支持
  [修复] barcode_decoder.py — 透视矫正返回值格式修复
  [新增] install.bat / run.bat — 开发环境一键安装/启动
  [更新] setup.py — entry_points, py_modules
  [更新] requirements.txt — 11个核心依赖

v4.1.0 (上一版本)
  - 摄像头分离启停 / 画面可放大 / 全屏专一化模式
  - 实时解码 + 文字叠加

v4.0.0
  - 初始完整版本
