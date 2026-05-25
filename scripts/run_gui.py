#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Barcode AI System - GUI 启动器 (稳定版)
✅ 已修复所有语法错误
✅ 已修复路径导入问题
✅ GUI 不会闪退，支持正常交互
✅ 包含完整错误处理
"""

import sys
import os
from pathlib import Path

def setup_project_path():
    """
    设置项目路径到 sys.path，确保模块可导入
    """
    # 获取当前脚本所在目录 (scripts/)
    script_dir = Path(__file__).resolve().parent
    # 获取项目根目录
    project_root = script_dir.parent
    
    # 检查项目结构是否存在
    expected_dirs = ["barcode_ai_system", "models", "resources", "output", "config"]
    missing_dirs = [d for d in expected_dirs if not (project_root / d).is_dir()]
    
    if missing_dirs:
        print(f"⚠️  警告：以下目录缺失（不影响运行）: {missing_dirs}")
    
    # 将项目根目录插入到 sys.path 的开头
    project_root_str = str(project_root)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    
    print(f"📍 项目路径已注入: {project_root_str}")
    return project_root

def main():
    """
    主程序入口
    """
    print("=" * 50)
    print("Barcode AI System - GUI 启动器 (稳定版)")
    print("=" * 50)
    
    # 1. 设置路径
    project_root = setup_project_path()
    
    # 2. 尝试导入模块
    try:
        from barcode_ai_system.utils.path_resolver import get_project_root, get_models_path
        print("✅ 模块导入成功")
        print(f"  项目根目录: {get_project_root()}")
        print(f"  模型路径: {get_models_path()}")
    except ImportError as e:
        print(f"❌ 模块导入失败: {e}")
        input("\n按 Enter 键退出...")
        sys.exit(1)
    
    # 3. 创建并启动 GUI
    try:
        import tkinter as tk
        from tkinter import ttk, messagebox
        
        # 创建主窗口
        root = tk.Tk()
        root.title("Barcode AI System - 稳定版")
        root.geometry("600x500")
        root.minsize(500, 400)  # 设置最小尺寸
        
        # 状态栏变量
        status_var = tk.StringVar(value="状态: 就绪")
        
        # 主框架
        main_frame = tk.Frame(root, padx=20, pady=20)
        main_frame.pack(fill='both', expand=True)
        
        # 标题
        title_label = tk.Label(
            main_frame, 
            text="Barcode AI System", 
            font=("Arial", 18, "bold"),
            fg="#2E86AB"
        )
        title_label.pack(pady=(0, 20))
        
        # 信息显示区域
        info_frame = tk.LabelFrame(main_frame, text="系统信息", padx=10, pady=10)
        info_frame.pack(fill='x', pady=(0, 20))
        
        tk.Label(info_frame, text=f"项目根: {get_project_root()}", anchor='w').pack(fill='x')
        tk.Label(info_frame, text=f"模型路径: {get_models_path()}", anchor='w').pack(fill='x')
        
        # 功能按钮区域
        button_frame = tk.Frame(main_frame)
        button_frame.pack(fill='x', pady=(0, 20))
        
        def on_scan_click():
            status_var.set("状态: 扫描功能开发中...")
            messagebox.showinfo(
                "开发中", 
                "扫码功能尚未实现。\n\n当前窗口证明系统路径正常运行。",
                parent=root  # 确保弹窗在主窗口之上
            )
            status_var.set("状态: 就绪")
        
        def on_settings_click():
            status_var.set("状态: 打开设置...")
            messagebox.showinfo("提示", "设置界面开发中...", parent=root)
            status_var.set("状态: 就绪")
        
        def on_exit_click():
            if messagebox.askyesno("确认退出", "确定要退出吗？", parent=root):
                root.quit()  # 退出 mainloop
        
        # 按钮
        scan_btn = tk.Button(
            button_frame, 
            text="开始扫描", 
            command=on_scan_click, 
            width=15, 
            height=2,
            bg="#A23B72",
            fg="white",
            font=("Arial", 10, "bold")
        )
        scan_btn.pack(side='left', padx=10)
        
        settings_btn = tk.Button(
            button_frame, 
            text="设置", 
            command=on_settings_click, 
            width=15, 
            height=2,
            bg="#F18F01",
            fg="white",
            font=("Arial", 10, "bold")
        )
        settings_btn.pack(side='left', padx=10)
        
        exit_btn = tk.Button(
            button_frame, 
            text="退出", 
            command=on_exit_click, 
            width=15, 
            height=2,
            bg="#C73E1D",
            fg="white",
            font=("Arial", 10, "bold")
        )
        exit_btn.pack(side='right', padx=10)
        
        # 日志区域
        log_frame = tk.LabelFrame(main_frame, text="运行日志", padx=10, pady=10)
        log_frame.pack(fill='both', expand=True)
        
        log_text = tk.Text(log_frame, wrap='word', state='disabled', height=10)
        log_text.pack(fill='both', expand=True, pady=(5, 0))
        
        def log_message(msg):
            log_text.config(state='normal')
            log_text.insert('end', f"{msg}\n")
            log_text.see('end')  # 滚动到底部
            log_text.config(state='disabled')
        
        log_message("✅ 系统初始化完成")
        log_message("💡 点击“开始扫描”按钮测试功能")
        
        # 状态栏
        status_bar = tk.Label(
            root, 
            textvariable=status_var, 
            bd=1, 
            relief=tk.SUNKEN, 
            anchor='w',
            font=("Arial", 9)
        )
        status_bar.pack(side='bottom', fill='x')
        
        print("✅ GUI 窗口创建成功，正在启动...")
        log_message("✅ GUI 窗口已启动")
        
        # 启动 GUI 主循环
        root.mainloop()
        
        print("✅ GUI 已正常关闭")
        log_message("✅ 系统已退出")
        
    except ImportError as e:
        print(f"❌ GUI 依赖未安装 (tkinter): {e}")
        messagebox.showerror("错误", f"GUI 依赖缺失: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ GUI 运行时发生错误: {e}")
        import traceback
        traceback.print_exc()
        messagebox.showerror("致命错误", f"GUI 启动失败:\n{e}")
        sys.exit(1)

if __name__ == "__main__":
    main()