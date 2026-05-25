# barcode_ai_system/gui/main_window.py
"""
Barcode AI System GUI 模板
此文件用于防止 'ModuleNotFoundError: No module named ...gui'
"""

try:
    import tkinter as tk
    from tkinter import ttk, messagebox
    from barcode_ai_system.utils.path_resolver import get_project_root, get_models_path
except ImportError as e:
    print(f"❌ GUI 依赖导入失败: {e}")
    raise


class MainWindow:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Barcode AI System - 主界面")
        self.root.geometry("800x600")
        
        # 创建界面
        self._create_widgets()
        
    def _create_widgets(self):
        # 标题
        title_label = tk.Label(self.root, text="Barcode AI System", 
                              font=("Arial", 16, "bold"))
        title_label.pack(pady=20)
        
        # 项目信息
        info_frame = tk.Frame(self.root)
        info_frame.pack(pady=10, fill='x', padx=20)
        
        tk.Label(info_frame, text=f"项目根目录: {get_project_root()}").pack(anchor='w')
        tk.Label(info_frame, text=f"模型目录: {get_models_path()}").pack(anchor='w')
        
        # 按钮区域
        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=20)
        
        tk.Button(btn_frame, text="开始扫描", command=self.scan_barcode).pack(side='left', padx=10)
        tk.Button(btn_frame, text="设置", command=self.open_settings).pack(side='left', padx=10)
        tk.Button(btn_frame, text="退出", command=self.root.quit).pack(side='left', padx=10)
    
    def scan_barcode(self):
        messagebox.showinfo("提示", "扫码功能尚未实现")
    
    def open_settings(self):
        messagebox.showinfo("设置", "设置界面尚未实现")
    
    def show(self):
        self.root.mainloop()
    
    def run(self):
        self.show()


# 测试入口
if __name__ == "__main__":
    app = MainWindow()
    app.run()