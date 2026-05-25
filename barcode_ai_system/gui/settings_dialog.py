# barcode_ai_system/gui/settings_dialog.py
"""
设置对话框 - 模块化配置界面
"""

import tkinter as tk
from tkinter import ttk, messagebox

class SettingsDialog:
    """设置对话框"""
    
    def __init__(self, parent, config_manager):
        self.parent = parent
        self.config = config_manager
        self.window = tk.Toplevel(parent)
        self.window.title("⚙️ 设置")
        self.window.geometry("600x700")
        self.window.resizable(False, False)
        
        self.create_widgets()
        self.load_current_config()
    
    def create_widgets(self):
        """创建控件"""
        notebook = ttk.Notebook(self.window)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 检测设置页
        detection_frame = ttk.Frame(notebook)
        notebook.add(detection_frame, text="检测设置")
        
        tk.Label(detection_frame, text="检测参数", font=("Arial", 12, "bold")).pack(anchor="w", padx=10, pady=10)
        
        # 置信度滑块
        tk.Label(detection_frame, text="置信度阈值:").pack(anchor="w", padx=20)
        self.confidence_var = tk.DoubleVar()
        self.confidence_scale = tk.Scale(
            detection_frame, from_=0.1, to=0.9, resolution=0.05, 
            orient=tk.HORIZONTAL, variable=self.confidence_var
        )
        self.confidence_scale.pack(fill=tk.X, padx=20, pady=5)
        
        # IOU阈值滑块
        tk.Label(detection_frame, text="IOU阈值:").pack(anchor="w", padx=20)
        self.iou_var = tk.DoubleVar()
        self.iou_scale = tk.Scale(
            detection_frame, from_=0.1, to=0.9, resolution=0.05, 
            orient=tk.HORIZONTAL, variable=self.iou_var
        )
        self.iou_scale.pack(fill=tk.X, padx=20, pady=5)
        
        # 自动标注开关
        self.auto_annotate_var = tk.BooleanVar()
        tk.Checkbutton(
            detection_frame, text="启用自动标注", 
            variable=self.auto_annotate_var, 
            font=("Arial", 10, "bold")
        ).pack(anchor="w", padx=20, pady=10)
        
        # 标签设置页
        labels_frame = ttk.Frame(notebook)
        notebook.add(labels_frame, text="标签设置")
        
        tk.Label(labels_frame, text="选择要标注的标签:", font=("Arial", 12, "bold")).pack(anchor="w", padx=10, pady=10)
        
        # 标签复选框
        self.label_vars = {}
        labels = [
            ("device_model", "设备型号"),
            ("resolution", "分辨率"),
            ("exposure_time", "曝光时间"),
            ("iso_speed", "ISO感光度"),
            ("focal_length", "焦距"),
            ("capture_time", "拍摄时间"),
            ("file_size", "文件大小"),
            ("custom_fields", "自定义标签")
        ]
        
        for key, desc in labels:
            var = tk.BooleanVar()
            tk.Checkbutton(labels_frame, text=desc, variable=var).pack(anchor="w", padx=20)
            self.label_vars[key] = var
        
        # 输出设置页
        output_frame = ttk.Frame(notebook)
        notebook.add(output_frame, text="输出设置")
        
        tk.Label(output_frame, text="输出选项", font=("Arial", 12, "bold")).pack(anchor="w", padx=10, pady=10)
        
        self.save_annotated_var = tk.BooleanVar()
        tk.Checkbutton(output_frame, text="保存带标签的图像", variable=self.save_annotated_var).pack(anchor="w", padx=20)
        
        self.save_json_var = tk.BooleanVar()
        tk.Checkbutton(output_frame, text="保存JSON标注文件", variable=self.save_json_var).pack(anchor="w", padx=20)
        
        # 输出格式选择
        tk.Label(output_frame, text="标注格式:").pack(anchor="w", padx=20, pady=5)
        self.format_var = tk.StringVar(value="yolo")
        format_frame = tk.Frame(output_frame)
        format_frame.pack(anchor="w", padx=20)
        tk.Radiobutton(format_frame, text="YOLO", variable=self.format_var, value="yolo").pack(side=tk.LEFT)
        tk.Radiobutton(format_frame, text="JSON", variable=self.format_var, value="json").pack(side=tk.LEFT)
        
        # 底部按钮
        btn_frame = tk.Frame(self.window)
        btn_frame.pack(fill=tk.X, padx=10, pady=10)
        
        tk.Button(btn_frame, text="恢复默认", command=self.reset_to_default).pack(side=tk.LEFT)
        tk.Button(btn_frame, text="取消", command=self.window.destroy).pack(side=tk.RIGHT, padx=5)
        tk.Button(btn_frame, text="保存", command=self.save_settings).pack(side=tk.RIGHT, padx=5)
    
    def load_current_config(self):
        """加载当前配置到控件"""
        # 检测设置
        self.confidence_var.set(self.config.get('detection.confidence_threshold', 0.5))
        self.iou_var.set(self.config.get('detection.iou_threshold', 0.5))
        self.auto_annotate_var.set(self.config.get('annotation.enabled', True))
        
        # 标签设置
        labels_config = self.config.get('labels', {})
        for key, var in self.label_vars.items():
            var.set(labels_config.get(key, True))
        
        # 输出设置
        self.save_annotated_var.set(self.config.get('annotation.save_annotated_images', True))
        self.save_json_var.set(self.config.get('annotation.save_annotations_json', True))
        self.format_var.set(self.config.get('annotation.output_format', 'yolo'))
    
    def reset_to_default(self):
        """重置为默认配置"""
        from ..config.settings import ConfigManager
        default_config = ConfigManager()._load_default_config()
        
        # 更新当前配置
        self.config.update(default_config)
        self.load_current_config()
        messagebox.showinfo("重置成功", "已恢复为默认配置")
    
    def save_settings(self):
        """保存设置"""
        # 更新配置
        updates = {
            'detection': {
                'confidence_threshold': self.confidence_var.get(),
                'iou_threshold': self.iou_var.get(),
            },
            'annotation': {
                'enabled': self.auto_annotate_var.get(),
                'save_annotated_images': self.save_annotated_var.get(),
                'save_annotations_json': self.save_json_var.get(),
                'output_format': self.format_var.get(),
            },
            'labels': {k: v.get() for k, v in self.label_vars.items()}
        }
        
        try:
            self.config.update(updates)
            messagebox.showinfo("保存成功", "设置已保存！")
            self.window.destroy()
        except Exception as e:
            messagebox.showerror("保存失败", f"保存配置时出错：{e}")

__all__ = ['SettingsDialog']