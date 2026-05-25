# gui/settings_window.py
import tkinter as tk
from tkinter import ttk, messagebox
import os
import sys

# 修复路径
project_root = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, project_root)

from core.config_manager import get_config, update_config

class SettingsWindow:
    def __init__(self, parent):
        self.parent = parent
        self.window = tk.Toplevel(parent)
        self.window.title("⚙️ 设置")
        self.window.geometry("600x700")
        self.window.resizable(False, False)
        
        # 加载当前配置
        self.config = get_config()
        
        self.create_widgets()
        self.load_config_to_widgets()
        
    def create_widgets(self):
        notebook = ttk.Notebook(self.window)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 检测设置页
        detection_frame = ttk.Frame(notebook)
        notebook.add(detection_frame, text="_detection")
        
        tk.Label(detection_frame, text="检测参数", font=("Arial", 12, "bold")).pack(anchor="w", padx=10, pady=10)
        
        # 置信度
        tk.Label(detection_frame, text="置信度阈值:").pack(anchor="w", padx=20)
        self.confidence_var = tk.DoubleVar()
        self.confidence_scale = tk.Scale(detection_frame, from_=0.1, to=0.9, resolution=0.05, orient=tk.HORIZONTAL, variable=self.confidence_var)
        self.confidence_scale.pack(fill=tk.X, padx=20, pady=5)
        
        # IOU
        tk.Label(detection_frame, text="IOU阈值:").pack(anchor="w", padx=20)
        self.iou_var = tk.DoubleVar()
        self.iou_scale = tk.Scale(detection_frame, from_=0.1, to=0.9, resolution=0.05, orient=tk.HORIZONTAL, variable=self.iou_var)
        self.iou_scale.pack(fill=tk.X, padx=20, pady=5)
        
        # 自动标注开关
        self.auto_annotate_var = tk.BooleanVar()
        tk.Checkbutton(detection_frame, text="启用自动标注", variable=self.auto_annotate_var, font=("Arial", 10, "bold")).pack(anchor="w", padx=20, pady=10)
        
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
        
        # 输出格式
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
        
    def load_config_to_widgets(self):
        """从配置加载到控件"""
        det = self.config['detection']
        labels = self.config['labels']
        annot = self.config['annotation']
        
        self.confidence_var.set(det['confidence_threshold'])
        self.iou_var.set(det['iou_threshold'])
        self.auto_annotate_var.set(det['enable_auto_annotate'])
        
        for key, var in self.label_vars.items():
            var.set(labels.get(key, True))
        
        self.save_annotated_var.set(annot['save_annotated_images'])
        self.save_json_var.set(annot['save_annotations_json'])
        self.format_var.set(annot['output_format'])
        
    def reset_to_default(self):
        """重置为默认配置"""
        from core.config_manager import DEFAULT_CONFIG
        self.config = DEFAULT_CONFIG.copy()
        self.load_config_to_widgets()
        
    def save_settings(self):
        """保存设置到配置文件"""
        new_config = {
            "detection": {
                "confidence_threshold": self.confidence_var.get(),
                "iou_threshold": self.iou_var.get(),
                "enable_auto_annotate": self.auto_annotate_var.get()
            },
            "labels": {k: v.get() for k, v in self.label_vars.items()},
            "annotation": {
                "save_annotated_images": self.save_annotated_var.get(),
                "save_annotations_json": self.save_json_var.get(),
                "output_format": self.format_var.get()
            }
        }
        
        try:
            update_config(new_config)
            messagebox.showinfo("保存成功", "设置已保存！")
            self.window.destroy()
        except Exception as e:
            messagebox.showerror("保存失败", f"保存配置时出错：{e}")