# gui/app.py
import sys
import os
import tkinter as tk
from tkinter import filedialog, messagebox, Toplevel, ttk
from PIL import Image, ImageDraw, ImageTk
import threading
import time
import cv2
import numpy as np
import json

# 🔑 修复路径
project_root = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, project_root)

from core.pipeline import process_image, batch_annotate_folder
from core.metadata_extractor import save_metadata_with_annotation
from gui.settings_window import SettingsWindow

class BarcodeApp:
    def __init__(self, root):
        self.root = root
        self.root.title("条形码识别系统 v5.0 | 可配置标注")
        self.root.geometry("800x600")
        self.root.minsize(700, 500)

        # 菜单栏
        menubar = tk.Menu(root)
        root.config(menu=menubar)
        
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="文件", menu=file_menu)
        file_menu.add_command(label="打开图片", command=self.open_image)
        file_menu.add_separator()
        file_menu.add_command(label="批量标注", command=self.batch_annotate)
        file_menu.add_command(label="退出", command=root.quit)
        
        settings_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="设置", menu=settings_menu)
        settings_menu.add_command(label="参数设置", command=self.open_settings)

        # 主界面布局
        top_frame = tk.Frame(root)
        top_frame.pack(fill=tk.X, padx=10, pady=10)

        self.btn_open = tk.Button(top_frame, text="📁 打开图片", command=self.open_image, font=("Microsoft YaHei", 10))
        self.btn_open.pack(side=tk.LEFT, padx=5)
        self.btn_process = tk.Button(top_frame, text="🔍 识别条形码", command=self.process_image_threaded, state=tk.DISABLED)
        self.btn_process.pack(side=tk.LEFT, padx=5)
        self.status_label = tk.Label(top_frame, text="就绪", fg="gray")
        self.status_label.pack(side=tk.RIGHT, padx=10)

        self.canvas_frame = tk.Frame(root)
        self.canvas_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        self.canvas = tk.Canvas(self.canvas_frame, bg="#f0f0f0", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        self.image_path = None
        self.photo = None
        self.result_window = None

    def open_settings(self):
        """打开设置窗口"""
        SettingsWindow(self.root)

    def batch_annotate(self):
        """批量标注功能"""
        folder_path = filedialog.askdirectory(title="选择待标注文件夹")
        if not folder_path:
            return
        
        # 弹出进度窗口
        progress_win = Toplevel(self.root)
        progress_win.title("批量标注中...")
        progress_win.geometry("400x100")
        progress_win.transient(self.root)
        progress_win.grab_set()

        tk.Label(progress_win, text="正在批量标注，请稍候...").pack(pady=20)
        progress = ttk.Progressbar(progress_win, mode='indeterminate')
        progress.pack(fill=tk.X, padx=20, pady=10)
        progress.start()

        def run_batch():
            try:
                result = batch_annotate_folder(folder_path)
                progress.stop()
                progress_win.destroy()
                
                if result['status'] == 'completed':
                    messagebox.showinfo("批量标注完成", 
                        f"处理完成！\n成功: {result['success']}\n失败: {result['failed']}\n输出目录: {folder_path}/annotated")
                else:
                    messagebox.showerror("批量标注失败", result['message'])
            except Exception as e:
                progress.stop()
                progress_win.destroy()
                messagebox.showerror("错误", f"批量标注时出错：{e}")

        thread = threading.Thread(target=run_batch, daemon=True)
        thread.start()

    def open_image(self):
        file_path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp *.tiff")]
        )
        if not file_path:
            return
        try:
            img = Image.open(file_path)
            self.image_path = file_path
            self.display_image(img)
            self.btn_process.config(state=tk.NORMAL)
            self.status_label.config(text="✅ 图片已加载", fg="green")
        except Exception as e:
            messagebox.showerror("❌ 错误", f"打开失败：{e}")

    def display_image(self, img):
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        if cw == 1 or ch == 1: cw, ch = 600, 400
        ratio = img.width / img.height
        if ratio > cw/ch:
            nw, nh = cw, int(cw / ratio)
        else:
            nh, nw = ch, int(ch * ratio)
        resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(resized)
        self.canvas.delete("all")
        self.canvas.create_image(cw//2, ch//2, image=self.photo, anchor=tk.CENTER)

    def process_image_threaded(self):
        if not self.image_path:
            messagebox.showwarning("⚠️", "请先打开图片！")
            return
        self.btn_process.config(state=tk.DISABLED)
        self.status_label.config(text="⏳ 识别中...", fg="orange")
        thread = threading.Thread(target=self._run_recognition, daemon=True)
        thread.start()

    def _run_recognition(self):
        try:
            start = time.time()
            success, result, is_fallback, bbox, metadata = process_image(self.image_path)
            elapsed = time.time() - start
            self.root.after(0, self._show_result_window, success, result, is_fallback, bbox, metadata, elapsed)
        except Exception as e:
            self.root.after(0, self._show_error_popup, f"系统错误：{e}")

    def _show_result_window(self, success, result, is_fallback, bbox, metadata, elapsed):
        if self.result_window and self.result_window.winfo_exists():
            self.result_window.destroy()

        win = Toplevel(self.root)
        win.title("🔍 识别结果 + 元数据")
        win.geometry("1200x800")
        win.resizable(True, True)

        # 状态栏
        color = "#d4edda" if success else "#f8d7da"
        status = tk.Label(win, text=f"{'✅ 识别成功' if success else '❌ 识别失败'} | 耗时: {elapsed:.2f}s", 
                          bg=color, font=("Arial", 10, "bold"), anchor="w", padx=10)
        status.pack(fill=tk.X)

        # 主框架：左右分栏
        main = tk.Frame(win)
        main.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 左侧：图像预览区
        left = tk.Frame(main, width=500)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))

        # 显示带检测框的图像
        try:
            img_pil = Image.open(self.image_path)
            draw = ImageDraw.Draw(img_pil)
            if bbox:
                x1, y1, x2, y2 = bbox
                draw.rectangle([x1, y1, x2, y2], outline="lime", width=4)
            img_pil.thumbnail((480, 480), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img_pil)
            label = tk.Label(left, image=photo)
            label.image = photo
            label.pack()
        except Exception as e:
            tk.Label(left, text="❌ 图像加载失败", fg="red").pack()

        # 右侧：详情区（上下分栏）
        right = tk.Frame(main)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # 上半部分：识别详情
        upper = tk.LabelFrame(right, text="🔍 识别详情", font=("Arial", 10, "bold"))
        upper.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        txt_frame = tk.Frame(upper)
        txt_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        scrollbar = tk.Scrollbar(txt_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        txt = tk.Text(txt_frame, wrap=tk.WORD, yscrollcommand=scrollbar.set, font=("Consolas", 9))
        txt.pack(fill=tk.BOTH, expand=True)
        scrollbar.config(command=txt.yview)

        # 构建识别详情
        content = ""
        if success:
            content += f"✅ 解码成功！\n\n"
            content += f"条码内容：{result}\n"
            content += f"类型推测：{self._detect_type(result)}\n"
        else:
            content += f"⚠️ 未解码成功，但：\n\n"
            if bbox:
                content += f"🔹 已定位条形码区域！\n"
                content += f"   位置：[{bbox[0]},{bbox[1]}] → [{bbox[2]},{bbox[3]}]\n\n"
            content += f"原因：{result}\n"

        content += f"\n📊 技术参数：\n"
        content += f"- 检测模型：YOLOv8n (best.pt)\n"
        content += f"- 解码引擎：Pyzbar\n"
        content += f"- 是否兜底：{'是' if is_fallback else '否'}\n"
        content += f"- 处理耗时：{elapsed:.2f}s\n"
        content += f"- 图像：{os.path.basename(self.image_path)}"

        txt.insert(tk.END, content)
        txt.config(state=tk.DISABLED)

        # 下半部分：元数据区
        lower = tk.LabelFrame(right, text="📋 图像元数据", font=("Arial", 10, "bold"))
        lower.pack(fill=tk.BOTH, expand=True)

        # 元数据显示表格
        tree = ttk.Treeview(lower, columns=("key", "value"), show="headings", height=6)
        tree.heading("key", text="字段")
        tree.heading("value", text="值")
        tree.column("key", width=150)
        tree.column("value", width=200)

        # 插入元数据
        for key, value in metadata.items():
            if isinstance(value, dict):
                value = json.dumps(value, ensure_ascii=False, default=str)
            tree.insert("", "end", values=(key, value))

        tree.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # 底部按钮
        btns = tk.Frame(right)
        btns.pack(fill=tk.X, pady=(10, 0))

        tk.Button(btns, text="📋 复制结果", command=lambda: self._copy(content + "\n\n" + json.dumps(metadata, ensure_ascii=False, indent=2))).pack(side=tk.LEFT, padx=5)
        tk.Button(btns, text="💾 导出标注", command=lambda: self._export_annotation(success, result, is_fallback, bbox, metadata)).pack(side=tk.LEFT, padx=5)
        tk.Button(btns, text="🔄 重试", command=lambda: [win.destroy(), self.process_image_threaded()]).pack(side=tk.LEFT, padx=5)
        tk.Button(btns, text="✖ 关闭", command=win.destroy).pack(side=tk.RIGHT, padx=5)

        self.btn_process.config(state=tk.NORMAL)
        self.status_label.config(text="✅ 识别完成", fg="green")
        self.result_window = win

    def _export_annotation(self, success, result, is_fallback, bbox, metadata):
        """导出带元数据的标注文件"""
        try:
            output_path = save_metadata_with_annotation(self.image_path, {
                "success": success,
                "result": result,
                "is_fallback": is_fallback,
                "bbox": bbox
            })
            messagebox.showinfo("导出成功", f"标注文件已保存至：\n{output_path}")
        except Exception as e:
            messagebox.showerror("导出失败", f"保存标注时出错：{e}")

    def _detect_type(self, code):
        if len(code) == 13 and code.isdigit(): return "EAN-13"
        elif len(code) == 12 and code.isdigit(): return "UPC-A"
        elif code.startswith(("http://", "https://")): return "QR Code"
        elif code.isdigit() and 8 <= len(code) <= 18: return "Code-128/39"
        else: return "未知"

    def _copy(self, text):
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        messagebox.showinfo("复制成功", "结果已复制！")

    def _show_error_popup(self, msg):
        messagebox.showerror("致命错误", msg)
        self.btn_process.config(state=tk.NORMAL)
        self.status_label.config(text="❌ 错误", fg="red")

if __name__ == "__main__":
    root = tk.Tk()
    app = BarcodeApp(root)
    root.mainloop()