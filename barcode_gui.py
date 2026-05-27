# barcode_gui.py — 工业级条码识别系统 v4.2
# ============================================================
# v4.1: 摄像头分离启停 | 画面可放大 | 全屏专一化模式 | 实时解码+文字叠加
# v4.2: 图像处理管线增强(旋转/仿射/灰度) | 摄像头分辨率+曝光 |
#        拍照保存 | 批量处理非阻塞进度 | 合理置信度

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
from ultralytics import YOLO
from PIL import Image, ImageTk, ImageDraw, ImageFont
import numpy as np
import os, sys, threading, glob, json, time, tempfile
from datetime import datetime
from typing import Optional

# PyInstaller 打包兼容：frozen 时使用 _MEIPASS 作为资源根目录
if getattr(sys, 'frozen', False):
    PROJ_ROOT = sys._MEIPASS
else:
    PROJ_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJ_ROOT not in sys.path:
    sys.path.insert(0, PROJ_ROOT)

# 统一接口 — 从 barcode_ai_system 包导入所有公开 API
_HAS_CORE = False
_HAS_ROBOFLOW = False
_HAS_TRAINER = False
try:
    from barcode_ai_system import (
        RecognitionEngine, BarcodeResult, RecognitionReport, BarcodeFormat,
        InventoryManager, InventoryItem, SortingPathGenerator, BusinessExporter,
        analyze_image, enhance_image, decode_barcodes, load_config, save_config,
    )
    _HAS_CORE = True
except Exception:
    pass

try:
    from barcode_ai_system import (
        RoboflowClient, RoboflowConfig, UniverseBrowser,
        AnnotationConverter, SyncResult, RoboflowModel,
    )
    _HAS_ROBOFLOW = True
except Exception:
    pass

try:
    from barcode_ai_system import (
        ModelTrainer, ModelRegistry, TrainingConfig, TrainingMetrics, ModelVersion,
    )
    _HAS_TRAINER = True
except Exception:
    pass

# 如果所有核心导入都失败，弹窗提示错误
if not _HAS_CORE and not _HAS_ROBOFLOW and not _HAS_TRAINER:
    import tkinter.messagebox as _mb
    try:
        _mb.showerror("Barcode AI System — 启动失败",
            "核心模块导入失败，请检查安装包完整性。\n\n"
            "可能原因:\n"
            "1. 解压不完整，请重新解压\n"
            "2. _internal 文件夹与 EXE 不在同一目录\n"
            "3. 杀毒软件拦截了部分文件\n\n"
            f"错误详情请查看同目录下的 barcode_startup.log")
    except:
        pass

# ===================================================================
# 样式常量
# ===================================================================
COLORS = {
    "sidebar": "#1a1a2e", "sidebar_hover": "#16213e", "primary": "#0f3460",
    "accent": "#e94560", "success": "#00b894", "warning": "#fdcb6e",
    "info": "#0984e3", "bg": "#f0f2f5", "card": "#ffffff",
    "text": "#2d3436", "text_light": "#636e72", "border": "#dfe6e9",
    "danger": "#d63031", "cam_on": "#e17055", "cam_off": "#00b894",
}

# ===================================================================
# 中文绘制工具
# ===================================================================
def _get_chinese_font(size=14):
    """获取中文字体"""
    for fp in ["C:/Windows/Fonts/simsun.ttc", "C:/Windows/Fonts/msyh.ttc",
               "C:/Windows/Fonts/simhei.ttf"]:
        try: return ImageFont.truetype(fp, size)
        except: pass
    return ImageFont.load_default()

def _draw_text_on_image(img_bgr, text, pos, font_size=14, color=(0, 255, 0), bg_alpha=0.6):
    """在OpenCV BGR图像上绘制带背景框的中文文本"""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img)
    font = _get_chinese_font(font_size)

    bbox = draw.textbbox(pos, text, font=font)
    # 背景框
    draw.rectangle([bbox[0] - 4, bbox[1] - 2, bbox[2] + 4, bbox[3] + 2],
                   fill=(0, 0, 0, int(bg_alpha * 255)))
    draw.text(pos, text, font=font, fill=color)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


# ===================================================================
# 工具函数
# ===================================================================
def _scan_pt_files():
    pt_files = []
    for root_dir in [PROJ_ROOT, os.path.join(PROJ_ROOT, "barcode_ai_system")]:
        for dirpath, _, filenames in os.walk(root_dir):
            for fn in filenames:
                if fn.endswith(".pt"):
                    full = os.path.join(dirpath, fn)
                    if full not in pt_files:
                        pt_files.append(full)
    return sorted(pt_files)

def _enumerate_cameras(max_test=6):
    cams = []
    try:
        old_fd = os.dup(2)
        try:
            os.close(2)
            os.open(os.devnull, os.O_WRONLY)
            for i in range(max_test):
                cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
                if cap.isOpened():
                    cams.append((i, f"摄像头 #{i}"))
                    cap.release()
        finally:
            os.close(2)
            os.dup(old_fd)
            os.close(old_fd)
    except OSError:
        # windowed 模式下 stderr 可能不可用，降级处理
        for i in range(max_test):
            try:
                cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
                if cap.isOpened():
                    cams.append((i, f"摄像头 #{i}"))
                    cap.release()
            except Exception:
                pass
    return cams

def _fmt_time(ms):
    return f"{ms:.0f}ms" if ms < 1000 else f"{ms/1000:.2f}s"


# ===================================================================
# 全屏摄像头专一化窗口
# ===================================================================
class CameraFullscreenWindow:
    """全屏摄像头专一化窗口 — 独立线程渲染"""

    def __init__(self, parent_system):
        self._sys = parent_system  # BarcodeSystem 实例
        self.win = tk.Toplevel(parent_system.root)
        self.win.title("摄像头专一化模式 — 全屏实时识别")
        self.win.attributes("-fullscreen", True)
        self.win.configure(bg="black")
        self._running = True

        # 画面标签
        self.label = tk.Label(self.win, bg="black")
        self.label.pack(fill=tk.BOTH, expand=True)

        # 底部信息栏
        info_bar = tk.Frame(self.win, bg="#111", height=36)
        info_bar.pack(fill=tk.X, side=tk.BOTTOM)
        info_bar.pack_propagate(False)
        self._info_var = tk.StringVar(value="实时识别中...")
        tk.Label(info_bar, textvariable=self._info_var, bg="#111", fg="#0f0",
                 font=("Consolas", 11)).pack(side=tk.LEFT, padx=15, pady=6)

        # 操作提示
        hints_frame = tk.Frame(info_bar, bg="#111")
        hints_frame.pack(side=tk.RIGHT, padx=15)
        for key, desc in [("ESC", "退出"), ("SPACE", "截图分析"), ("D", "切换解码")]:
            f = tk.Frame(hints_frame, bg="#111")
            f.pack(side=tk.LEFT, padx=8)
            tk.Label(f, text=key, bg="#333", fg="#fff", font=("Consolas", 9, "bold"),
                     padx=4).pack(side=tk.LEFT)
            tk.Label(f, text=desc, bg="#111", fg="#888",
                     font=("Microsoft YaHei", 8)).pack(side=tk.LEFT, padx=2)

        self._decode_enabled = True

        # 快捷键
        self.win.bind("<Escape>", lambda e: self.close())
        self.win.bind("<space>", lambda e: self._sys._cam_capture())
        self.win.bind("<d>", lambda e: self._toggle_decode())
        self.win.protocol("WM_DELETE_WINDOW", self.close)

        # 启动渲染循环
        self._render_loop()

    def _toggle_decode(self):
        self._decode_enabled = not self._decode_enabled

    def _render_loop(self):
        if not self._running:
            return
        with self._sys._cam_lock:
            frame = self._sys._cam_frame.copy() if self._sys._cam_frame is not None else None

        if frame is not None:
            display = frame.copy()

            # ---- 轻量增强（CLAHE） ----
            try:
                lab = cv2.cvtColor(display, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                l = clahe.apply(l)
                enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
            except Exception:
                enhanced = display

            # ---- YOLO 检测（降低阈值） ----
            yolo_bboxes = []
            if self._sys.model is not None:
                try:
                    results = self._sys.model(enhanced, conf=0.25, verbose=False)
                    for box in results[0].boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        yolo_bboxes.append([x1, y1, x2, y2, conf])
                except Exception:
                    pass

            # ---- 多策略解码（含 ROI 外扩 + 超分放大） ----
            decode_info = ""
            if self._decode_enabled and _HAS_CORE:
                try:
                    from barcode_ai_system.core.barcode_decoder import decode_barcodes
                    bbox_list = [b[:4] for b in yolo_bboxes] if yolo_bboxes else None
                    display, dec_results = decode_barcodes(enhanced, yolo_bboxes=bbox_list, draw_result=True)
                    if dec_results:
                        decode_info = " | ".join([f"{r[1]}:{r[0][:25]}" for r in dec_results[:3]])
                except Exception:
                    pass

            # 绘制YOLO检测框
            for x1, y1, x2, y2, conf in yolo_bboxes:
                color = (0, 255, 0) if conf >= 0.6 else (0, 200, 255)
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                label = f"{conf:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 2)
                cv2.rectangle(display, (x1, y1 - th - 5), (x1 + tw + 4, y1), color, -1)
                cv2.putText(display, label, (x1 + 2, y1 - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

            # 转换为 RGB 显示
            display = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)

            # 缩放到全屏尺寸
            sw = self.win.winfo_screenwidth()
            sh = self.win.winfo_screenheight() - 40
            h, w = display.shape[:2]
            scale = min(sw / w, sh / h)
            display = cv2.resize(display, (int(w * scale), int(h * scale)))

            tk_img = ImageTk.PhotoImage(Image.fromarray(display))
            self.label.configure(image=tk_img)
            self.label.image = tk_img

            n_yolo = len(yolo_bboxes)
            self._info_var.set(
                f"YOLO: {n_yolo}区 | 解码: {'ON' if self._decode_enabled else 'OFF'} "
                f"| {decode_info}" if decode_info else
                f"YOLO: {n_yolo}区 | 解码: {'ON' if self._decode_enabled else 'OFF'} | 未识别到条码"
            )

        self.win.after(33, self._render_loop)  # ~30fps

    def close(self):
        self._running = False
        self.win.destroy()


# ===================================================================
# 工业级仪表盘 GUI
# ===================================================================
class BarcodeSystem:
    def __init__(self, root):
        self.root = root
        self.root.title("条码识别系统 v4.1 — 工业级")
        self.root.geometry("1400x900")
        self.root.minsize(1100, 700)
        self.root.configure(bg=COLORS["bg"])

        # ---- 核心状态 ----
        self.model = None
        self.engine = None
        self.inventory_mgr = InventoryManager()
        self.current_image = None
        self.current_image_bgr = None
        self.result_image = None
        self.image_path = None
        self._image_list = []
        self._image_index = -1
        self._reports: list = []
        self._camera_running = False
        self._cap = None
        self._cam_frame = None
        self._cam_lock = threading.Lock()
        self._batch_running = False
        self._fullscreen_win = None
        self._cam_zoom = 1.0

        # ---- 构建界面 ----
        self._build_sidebar()
        self._build_main_area()
        self._bind_shortcuts()
        self._auto_init()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ================================================================
    # 左侧导航栏
    # ================================================================
    def _build_sidebar(self):
        sidebar = tk.Frame(self.root, bg=COLORS["sidebar"], width=200)
        sidebar.pack(side=tk.LEFT, fill=tk.Y)
        sidebar.pack_propagate(False)

        tk.Label(sidebar, text="BARCODE AI", font=("Arial", 14, "bold"),
                 bg=COLORS["sidebar"], fg="white").pack(pady=(20, 5))
        tk.Label(sidebar, text="条码识别系统 v4.1", font=("Microsoft YaHei", 8),
                 bg=COLORS["sidebar"], fg="#8899aa").pack(pady=(0, 20))

        for label, icon, cmd in [
            ("采集与识别", "📷", self._show_tab_capture),
            ("数据管理", "📊", self._show_tab_data),
            ("业务对接", "🔗", self._show_tab_business),
            ("Roboflow", "☁", self._show_tab_roboflow),
            ("模型训练", "🧠", self._show_tab_training),
            ("系统设置", "⚙", self._show_tab_settings),
        ]:
            tk.Button(sidebar, text=f"  {icon}  {label}", command=cmd,
                      font=("Microsoft YaHei", 10), anchor=tk.W,
                      bg=COLORS["sidebar"], fg="#aabbcc", bd=0,
                      activebackground=COLORS["sidebar_hover"],
                      activeforeground="white",
                      padx=16, pady=10, cursor="hand2").pack(fill=tk.X)

        tk.Frame(sidebar, bg=COLORS["sidebar"]).pack(fill=tk.BOTH, expand=True)
        self._sidebar_status = tk.Label(sidebar, text="● 系统就绪", font=("Microsoft YaHei", 8),
                                        bg=COLORS["sidebar"], fg=COLORS["success"])
        self._sidebar_status.pack(pady=(0, 15))

    # ================================================================
    # 主内容区
    # ================================================================
    def _build_main_area(self):
        main = tk.Frame(self.root, bg=COLORS["bg"])
        main.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # ---- 顶部标题栏 ----
        top_bar = tk.Frame(main, bg=COLORS["card"], height=50)
        top_bar.pack(fill=tk.X, padx=10, pady=(10, 0))
        top_bar.pack_propagate(False)

        tk.Label(top_bar, text="条码识别系统", font=("Microsoft YaHei", 14, "bold"),
                 bg=COLORS["card"], fg=COLORS["text"]).pack(side=tk.LEFT, padx=15, pady=10)

        tk.Label(top_bar, text="模型:", bg=COLORS["card"], fg=COLORS["text_light"],
                 font=("Microsoft YaHei", 9)).pack(side=tk.LEFT, padx=(30, 4))
        self._model_var = tk.StringVar(value="检测中...")
        self._model_combo = ttk.Combobox(top_bar, textvariable=self._model_var,
                                         width=30, state="readonly", font=("Consolas", 9))
        self._model_combo.pack(side=tk.LEFT, padx=2)
        self._model_combo.bind("<<ComboboxSelected>>", lambda e: self._on_model_select())
        tk.Button(top_bar, text="↻", command=self._refresh_models, width=3,
                  bg=COLORS["card"]).pack(side=tk.LEFT)

        metrics_frame = tk.Frame(top_bar, bg=COLORS["card"])
        metrics_frame.pack(side=tk.RIGHT, padx=15)
        self._metric_labels = {}
        for key, label in [("total", "处理"), ("success", "成功"), ("time", "平均耗时")]:
            f = tk.Frame(metrics_frame, bg=COLORS["card"])
            f.pack(side=tk.LEFT, padx=8)
            tk.Label(f, text=label, font=("Microsoft YaHei", 7), bg=COLORS["card"],
                     fg=COLORS["text_light"]).pack()
            lb = tk.Label(f, text="--", font=("Arial", 13, "bold"), bg=COLORS["card"],
                          fg=COLORS["primary"])
            lb.pack()
            self._metric_labels[key] = lb

        # ---- Notebook ----
        self._notebook = ttk.Notebook(main)
        self._notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self._tab_capture = ttk.Frame(self._notebook)
        self._tab_data = ttk.Frame(self._notebook)
        self._tab_business = ttk.Frame(self._notebook)
        self._tab_roboflow = ttk.Frame(self._notebook)
        self._tab_training = ttk.Frame(self._notebook)
        self._tab_settings = ttk.Frame(self._notebook)

        self._notebook.add(self._tab_capture, text=" 采集与识别 ")
        self._notebook.add(self._tab_data, text=" 数据管理 ")
        self._notebook.add(self._tab_business, text=" 业务对接 ")
        self._notebook.add(self._tab_roboflow, text=" Roboflow ")
        self._notebook.add(self._tab_training, text=" 模型训练 ")
        self._notebook.add(self._tab_settings, text=" 系统设置 ")

        self._build_capture_tab()
        self._build_data_tab()
        self._build_business_tab()
        self._build_roboflow_tab()
        self._build_training_tab()
        self._build_settings_tab()

        # ---- 底部状态栏 ----
        status_bar = tk.Frame(main, bg=COLORS["card"], height=28)
        status_bar.pack(fill=tk.X, padx=10, pady=(0, 10))
        status_bar.pack_propagate(False)
        self._status_var = tk.StringVar(value="就绪 — 选择图片或启动摄像头开始识别")
        tk.Label(status_bar, textvariable=self._status_var, bg=COLORS["card"],
                 fg=COLORS["text_light"], anchor=tk.W, font=("Microsoft YaHei", 8),
                 padx=10).pack(fill=tk.X, pady=3)
        self._progress_bar = ttk.Progressbar(status_bar, mode='indeterminate', length=150)
        self._progress_bar.pack(side=tk.RIGHT, padx=10, pady=2)

    # ================================================================
    # Tab 1: 采集与识别
    # ================================================================
    def _build_capture_tab(self):
        tab = self._tab_capture
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(0, weight=0)
        tab.rowconfigure(1, weight=0)
        tab.rowconfigure(2, weight=1)

        # ---- 控制按钮行 ----
        ctrl = tk.Frame(tab, bg=COLORS["bg"])
        ctrl.grid(row=0, column=0, sticky="ew", padx=5, pady=(5, 0))

        for text, cmd, color in [
            ("打开图片", self.select_image, COLORS["primary"]),
            ("批量导入", self.batch_import, "#6c5ce7"),
            ("开始识别", self.run_recognition, COLORS["accent"]),
            ("保存结果", self.save_results, COLORS["success"]),
        ]:
            tk.Button(ctrl, text=text, command=cmd, bg=color, fg="white",
                      font=("Microsoft YaHei", 9), width=10,
                      bd=0, padx=8, pady=4, cursor="hand2",
                      activebackground=color).pack(side=tk.LEFT, padx=3)

        ttk.Separator(ctrl, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)

        # 图片导航
        tk.Button(ctrl, text="◀", command=self.prev_image, width=3).pack(side=tk.LEFT, padx=1)
        self._nav_label = tk.Label(ctrl, text="0/0", width=6, font=("Arial", 9), bg=COLORS["bg"])
        self._nav_label.pack(side=tk.LEFT, padx=2)
        tk.Button(ctrl, text="▶", command=self.next_image, width=3).pack(side=tk.LEFT, padx=1)

        # ---- 摄像头控制区（右侧） ----
        ttk.Separator(ctrl, orient=tk.VERTICAL).pack(side=tk.RIGHT, fill=tk.Y, padx=5)
        self._cam_combo = ttk.Combobox(ctrl, width=14, state="readonly")
        self._cam_combo.pack(side=tk.RIGHT, padx=2)

        # 摄像头按钮：启动 / 停止 / 专一化全屏
        self._cam_start_btn = tk.Button(ctrl, text="▶ 启动", command=self._start_camera,
                                        bg=COLORS["cam_off"], fg="white",
                                        font=("Microsoft YaHei", 9), width=7,
                                        bd=0, padx=4, pady=4, cursor="hand2")
        self._cam_start_btn.pack(side=tk.RIGHT, padx=2)
        self._cam_stop_btn = tk.Button(ctrl, text="■ 停止", command=self._stop_camera,
                                       bg="#999", fg="white",
                                       font=("Microsoft YaHei", 9), width=7,
                                       bd=0, padx=4, pady=4, cursor="hand2",
                                       state=tk.DISABLED)
        self._cam_stop_btn.pack(side=tk.RIGHT, padx=2)
        self._cam_fs_btn = tk.Button(ctrl, text="⛶ 全屏", command=self._open_fullscreen,
                                     bg="#6c5ce7", fg="white",
                                     font=("Microsoft YaHei", 9), width=7,
                                     bd=0, padx=4, pady=4, cursor="hand2",
                                     state=tk.DISABLED)
        self._cam_fs_btn.pack(side=tk.RIGHT, padx=2)

        # 缩放按钮
        tk.Button(ctrl, text="🔍+", command=lambda: self._zoom_cam(0.15),
                  width=3, bd=0).pack(side=tk.RIGHT, padx=1)
        tk.Button(ctrl, text="🔍-", command=lambda: self._zoom_cam(-0.15),
                  width=3, bd=0).pack(side=tk.RIGHT, padx=1)

        tk.Label(ctrl, text="摄像头:", bg=COLORS["bg"],
                 font=("Microsoft YaHei", 8)).pack(side=tk.RIGHT, padx=(10, 2))

        # ---- 摄像头设置行（分辨率 + 曝光 + 拍照保存） ----
        cam_set = tk.Frame(tab, bg=COLORS["bg"])
        cam_set.grid(row=1, column=0, sticky="ew", padx=5, pady=2)

        tk.Label(cam_set, text="分辨率:", bg=COLORS["bg"], font=("Microsoft YaHei", 8)
                 ).pack(side=tk.LEFT, padx=(0, 2))
        self._res_var = tk.StringVar(value="640x480")
        self._res_combo = ttk.Combobox(cam_set, textvariable=self._res_var, width=10, state="readonly",
                                       values=["640x480", "800x600", "1280x720", "1920x1080"])
        self._res_combo.pack(side=tk.LEFT, padx=2)
        self._res_combo.bind("<<ComboboxSelected>>", lambda e: self._apply_cam_resolution())

        tk.Label(cam_set, text="曝光:", bg=COLORS["bg"], font=("Microsoft YaHei", 8)
                 ).pack(side=tk.LEFT, padx=(10, 2))
        self._exp_var = tk.IntVar(value=0)
        tk.Scale(cam_set, from_=-8, to=8, variable=self._exp_var, orient=tk.HORIZONTAL,
                 length=120, bg=COLORS["bg"], command=lambda v: self._apply_exposure()).pack(side=tk.LEFT)

        tk.Label(cam_set, text="亮度:", bg=COLORS["bg"], font=("Microsoft YaHei", 8)
                 ).pack(side=tk.LEFT, padx=(10, 2))
        self._bri_var = tk.DoubleVar(value=1.0)
        tk.Scale(cam_set, from_=0.3, to=2.0, resolution=0.1, variable=self._bri_var,
                 orient=tk.HORIZONTAL, length=120, bg=COLORS["bg"]).pack(side=tk.LEFT)

        tk.Button(cam_set, text="📷 拍照保存", command=self._save_snapshot,
                  bg="#00b894", fg="white", font=("Microsoft YaHei", 8),
                  width=10, bd=0, padx=4, pady=2, cursor="hand2").pack(side=tk.RIGHT, padx=5)

        # ---- 主显示区 ----
        display_frame = tk.Frame(tab, bg=COLORS["bg"])
        display_frame.grid(row=2, column=0, sticky="nsew", padx=5, pady=5)
        display_frame.columnconfigure(0, weight=1)
        display_frame.columnconfigure(1, weight=1)
        display_frame.rowconfigure(0, weight=3)  # 上方图片区更大
        display_frame.rowconfigure(1, weight=2)  # 下方摄像头/详情区

        # 原图
        orig_card = tk.LabelFrame(display_frame, text="原始图像", bg=COLORS["card"],
                                  fg=COLORS["text"], font=("Microsoft YaHei", 9, "bold"),
                                  padx=4, pady=4)
        orig_card.grid(row=0, column=0, sticky="nsew", padx=(0, 3), pady=(0, 3))
        orig_card.rowconfigure(0, weight=1)
        orig_card.columnconfigure(0, weight=1)
        self._orig_label = tk.Label(orig_card, text="请选择图片\n\nCtrl+O 打开",
                                    bg="#e8e8e8", fg="#999", font=("Microsoft YaHei", 10))
        self._orig_label.grid(row=0, column=0, sticky="nsew")

        # 结果
        res_card = tk.LabelFrame(display_frame, text="识别结果", bg=COLORS["card"],
                                 fg=COLORS["text"], font=("Microsoft YaHei", 9, "bold"),
                                 padx=4, pady=4)
        res_card.grid(row=0, column=1, sticky="nsew", padx=(3, 0), pady=(0, 3))
        res_card.rowconfigure(0, weight=1)
        res_card.columnconfigure(0, weight=1)
        self._res_label = tk.Label(res_card, text="等待识别", bg="#e8e8e8", fg="#999",
                                   font=("Microsoft YaHei", 10))
        self._res_label.grid(row=0, column=0, sticky="nsew")

        # 摄像头预览（可调大小）- 占下半部分左/右全宽
        cam_card = tk.LabelFrame(display_frame, text="摄像头实时预览 (可缩放)", bg=COLORS["card"],
                                 fg=COLORS["text"], font=("Microsoft YaHei", 9, "bold"),
                                 padx=4, pady=4)
        cam_card.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(3, 0))
        cam_card.rowconfigure(0, weight=1)
        cam_card.columnconfigure(0, weight=1)
        self._cam_label = tk.Label(cam_card, text="摄像头未启动\n\n点击 ▶ 启动 按钮开启摄像头",
                                   bg="#1a1a2e", fg="#aaa", font=("Microsoft YaHei", 10))
        self._cam_label.grid(row=0, column=0, sticky="nsew")

    # ================================================================
    # Tab 2: 数据管理
    # ================================================================
    def _build_data_tab(self):
        tab = self._tab_data
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(0, weight=0)
        tab.rowconfigure(1, weight=1)

        dctrl = tk.Frame(tab, bg=COLORS["bg"])
        dctrl.grid(row=0, column=0, sticky="ew", padx=5, pady=5)
        for text, cmd in [("导出CSV", self._export_csv), ("导出JSON", self._export_json),
                          ("生成HTML报告", self._export_html), ("清空记录", self._clear_records)]:
            tk.Button(dctrl, text=text, command=cmd, bg=COLORS["primary"], fg="white",
                      font=("Microsoft YaHei", 9), width=12, bd=0, padx=8, pady=3,
                      cursor="hand2").pack(side=tk.LEFT, padx=3)
        tk.Label(dctrl, text="", bg=COLORS["bg"]).pack(side=tk.LEFT, expand=True)
        self._data_count_label = tk.Label(dctrl, text="共 0 条记录", bg=COLORS["bg"],
                                          fg=COLORS["text_light"], font=("Microsoft YaHei", 9))
        self._data_count_label.pack(side=tk.RIGHT, padx=10)

        tree_frame = tk.Frame(tab, bg=COLORS["card"])
        tree_frame.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)
        tree_frame.rowconfigure(0, weight=1)
        tree_frame.columnconfigure(0, weight=1)

        dcols = ("#", "文件名", "条码内容", "类型", "耗时", "状态", "增强步骤")
        self._data_tree = ttk.Treeview(tree_frame, columns=dcols, show="headings")
        for c, w in zip(dcols, [30, 180, 200, 80, 70, 60, 150]):
            self._data_tree.heading(c, text=c)
            self._data_tree.column(c, width=w, anchor=tk.W)
        dscroll = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self._data_tree.yview)
        self._data_tree.configure(yscrollcommand=dscroll.set)
        self._data_tree.grid(row=0, column=0, sticky="nsew")
        dscroll.grid(row=0, column=1, sticky="ns")

    # ================================================================
    # Tab 3: 业务对接
    # ================================================================
    def _build_business_tab(self):
        tab = self._tab_business
        tab.columnconfigure(0, weight=1)
        tab.columnconfigure(1, weight=1)
        tab.rowconfigure(0, weight=0)
        tab.rowconfigure(1, weight=1)

        inv_card = tk.LabelFrame(tab, text="库存管理 (WMS)", bg=COLORS["card"],
                                 fg=COLORS["text"], font=("Microsoft YaHei", 10, "bold"),
                                 padx=8, pady=8)
        inv_card.grid(row=0, column=0, rowspan=2, sticky="nsew", padx=5, pady=5)
        inv_card.rowconfigure(1, weight=1)
        inv_card.columnconfigure(0, weight=1)

        inv_ctrl = tk.Frame(inv_card, bg=COLORS["card"])
        inv_ctrl.grid(row=0, column=0, sticky="ew", pady=(0, 5))
        self._barcode_entry = tk.Entry(inv_ctrl, width=20, font=("Consolas", 10))
        self._barcode_entry.pack(side=tk.LEFT, padx=2)
        self._barcode_entry.insert(0, "手动输入条码...")
        self._barcode_entry.bind("<FocusIn>", lambda e: self._barcode_entry.delete(0, tk.END)
                                 if "手动" in self._barcode_entry.get() else None)
        for text, cmd in [("入库", lambda: self._wms_action("inbound")),
                          ("出库", lambda: self._wms_action("outbound")),
                          ("查询", lambda: self._wms_action("query"))]:
            tk.Button(inv_ctrl, text=text, command=cmd, bg=COLORS["info"], fg="white",
                      width=6, bd=0, padx=4, pady=2, cursor="hand2").pack(side=tk.LEFT, padx=2)

        icols = ("条码", "商品名", "数量", "库位", "最后扫描")
        self._inv_tree = ttk.Treeview(inv_card, columns=icols, show="headings")
        for c, w in zip(icols, [150, 120, 60, 80, 140]):
            self._inv_tree.heading(c, text=c)
            self._inv_tree.column(c, width=w, anchor=tk.W)
        self._inv_tree.grid(row=1, column=0, sticky="nsew")

        sort_card = tk.LabelFrame(tab, text="分拣指令生成", bg=COLORS["card"],
                                  fg=COLORS["text"], font=("Microsoft YaHei", 10, "bold"),
                                  padx=8, pady=8)
        sort_card.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)
        sort_card.rowconfigure(1, weight=1)
        sort_card.columnconfigure(0, weight=1)

        tk.Button(sort_card, text="生成分拣指令", command=self._generate_sorting,
                  bg=COLORS["accent"], fg="white", font=("Microsoft YaHei", 9),
                  width=14, bd=0, padx=8, pady=4, cursor="hand2").grid(row=0, column=0, pady=(0,5))

        scols = ("条码", "目标位置", "优先级", "类型")
        self._sort_tree = ttk.Treeview(sort_card, columns=scols, show="headings")
        for c, w in zip(scols, [150, 140, 60, 80]):
            self._sort_tree.heading(c, text=c)
            self._sort_tree.column(c, width=w, anchor=tk.W)
        self._sort_tree.grid(row=1, column=0, sticky="nsew")

        exp_card = tk.LabelFrame(tab, text="数据导出", bg=COLORS["card"],
                                 fg=COLORS["text"], font=("Microsoft YaHei", 10, "bold"),
                                 padx=8, pady=8)
        exp_card.grid(row=1, column=1, sticky="nsew", padx=5, pady=5)
        for text, cmd in [
            ("导出库存CSV", self._export_inventory),
            ("导出分拣指令CSV", self._export_sorting),
            ("生成业务报表HTML", self._export_html),
        ]:
            tk.Button(exp_card, text=text, command=cmd, bg=COLORS["primary"], fg="white",
                      font=("Microsoft YaHei", 9), width=18, bd=0, padx=8, pady=4,
                      cursor="hand2").pack(pady=3)

    # ================================================================
    # Tab 4: Roboflow 平台接入
    # ================================================================
    def _build_roboflow_tab(self):
        tab = self._tab_roboflow
        tab.columnconfigure(0, weight=1)
        tab.columnconfigure(1, weight=1)
        tab.rowconfigure(0, weight=0)
        tab.rowconfigure(1, weight=1)

        # ---- API Key 配置 ----
        api_card = tk.LabelFrame(tab, text="Roboflow API 配置", bg=COLORS["card"],
                                 fg=COLORS["text"], font=("Microsoft YaHei", 10, "bold"),
                                 padx=10, pady=10)
        api_card.grid(row=0, column=0, columnspan=2, sticky="ew", padx=5, pady=5)

        api_row = tk.Frame(api_card, bg=COLORS["card"])
        api_row.pack(fill=tk.X)
        tk.Label(api_row, text="API Key:", bg=COLORS["card"],
                 font=("Microsoft YaHei", 9)).pack(side=tk.LEFT)
        self._rf_api_entry = tk.Entry(api_row, width=40, show="*", font=("Consolas", 9))
        self._rf_api_entry.pack(side=tk.LEFT, padx=8)
        self._rf_api_entry.bind("<FocusIn>", lambda e: self._rf_api_entry.config(show="")
                                if self._rf_api_entry.get() == "" else None)
        self._rf_connect_btn = tk.Button(api_row, text="连接", command=self._rf_connect,
                                         bg=COLORS["info"], fg="white", width=6, bd=0,
                                         font=("Microsoft YaHei", 9), cursor="hand2")
        self._rf_connect_btn.pack(side=tk.LEFT, padx=4)
        self._rf_status = tk.Label(api_row, text="● 未连接", bg=COLORS["card"],
                                   fg="#999", font=("Microsoft YaHei", 9))
        self._rf_status.pack(side=tk.LEFT, padx=10)

        tk.Label(api_row, text="工作区:", bg=COLORS["card"],
                 font=("Microsoft YaHei", 9)).pack(side=tk.LEFT, padx=(15, 4))
        self._rf_ws_combo = ttk.Combobox(api_row, width=20, state="readonly")
        self._rf_ws_combo.pack(side=tk.LEFT, padx=2)

        # ---- 主内容区（左右分栏） ----
        # 左: 项目管理 + 上传
        left_frame = tk.Frame(tab, bg=COLORS["bg"])
        left_frame.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)
        left_frame.columnconfigure(0, weight=1)
        left_frame.rowconfigure(0, weight=0)
        left_frame.rowconfigure(1, weight=1)
        left_frame.rowconfigure(2, weight=1)

        # 项目列表
        proj_card = tk.LabelFrame(left_frame, text="项目列表", bg=COLORS["card"],
                                  fg=COLORS["text"], font=("Microsoft YaHei", 9, "bold"),
                                  padx=6, pady=6)
        proj_card.grid(row=0, column=0, sticky="ew", pady=(0, 3))
        proj_ctrl = tk.Frame(proj_card, bg=COLORS["card"])
        proj_ctrl.pack(fill=tk.X)
        tk.Button(proj_ctrl, text="刷新", command=self._rf_refresh_projects,
                  bg=COLORS["info"], fg="white", width=5, bd=0,
                  font=("Microsoft YaHei", 8), cursor="hand2").pack(side=tk.LEFT)
        self._rf_new_proj_entry = tk.Entry(proj_ctrl, width=16, font=("Consolas", 9))
        self._rf_new_proj_entry.pack(side=tk.LEFT, padx=4)
        self._rf_new_proj_entry.insert(0, "新项目名称...")
        tk.Button(proj_ctrl, text="创建", command=self._rf_create_project,
                  bg=COLORS["success"], fg="white", width=5, bd=0,
                  font=("Microsoft YaHei", 8), cursor="hand2").pack(side=tk.LEFT, padx=2)
        self._rf_proj_combo = ttk.Combobox(proj_ctrl, width=22, state="readonly")
        self._rf_proj_combo.pack(side=tk.LEFT, padx=4)

        # 上传区
        upload_card = tk.LabelFrame(left_frame, text="数据上传", bg=COLORS["card"],
                                    fg=COLORS["text"], font=("Microsoft YaHei", 9, "bold"),
                                    padx=6, pady=6)
        upload_card.grid(row=1, column=0, sticky="nsew", pady=3)
        tk.Button(upload_card, text="选择图片上传", command=self._rf_upload_images,
                  bg=COLORS["primary"], fg="white", font=("Microsoft YaHei", 9),
                  width=14, bd=0, padx=6, pady=3, cursor="hand2").pack(pady=3)
        tk.Button(upload_card, text="上传当前识别结果(含标注)", command=self._rf_upload_with_annotations,
                  bg="#6c5ce7", fg="white", font=("Microsoft YaHei", 9),
                  width=20, bd=0, padx=6, pady=3, cursor="hand2").pack(pady=3)
        self._rf_upload_progress = ttk.Progressbar(upload_card, mode='determinate', length=200)
        self._rf_upload_progress.pack(fill=tk.X, pady=3)

        # 下载区
        dl_card = tk.LabelFrame(left_frame, text="数据下载", bg=COLORS["card"],
                                fg=COLORS["text"], font=("Microsoft YaHei", 9, "bold"),
                                padx=6, pady=6)
        dl_card.grid(row=2, column=0, sticky="nsew", pady=3)
        dl_row = tk.Frame(dl_card, bg=COLORS["card"])
        dl_row.pack(fill=tk.X)
        tk.Label(dl_row, text="版本:", bg=COLORS["card"],
                 font=("Microsoft YaHei", 8)).pack(side=tk.LEFT)
        self._rf_version_var = tk.IntVar(value=1)
        tk.Spinbox(dl_row, from_=1, to=20, textvariable=self._rf_version_var,
                   width=4).pack(side=tk.LEFT, padx=2)
        tk.Label(dl_row, text="格式:", bg=COLORS["card"],
                 font=("Microsoft YaHei", 8)).pack(side=tk.LEFT, padx=(8, 2))
        self._rf_fmt_combo = ttk.Combobox(dl_row, width=8, state="readonly",
                                          values=["yolov8", "coco", "voc", "yolov5", "csv"])
        self._rf_fmt_combo.current(0)
        self._rf_fmt_combo.pack(side=tk.LEFT, padx=2)
        tk.Button(dl_row, text="下载数据集", command=self._rf_download_dataset,
                  bg=COLORS["accent"], fg="white", font=("Microsoft YaHei", 8),
                  width=9, bd=0, padx=4, pady=1, cursor="hand2").pack(side=tk.LEFT, padx=8)
        tk.Button(dl_row, text="下载模型(.pt)", command=self._rf_download_model,
                  bg="#e17055", fg="white", font=("Microsoft YaHei", 8),
                  width=10, bd=0, padx=4, pady=1, cursor="hand2").pack(side=tk.LEFT)

        # 右: Universe 搜索 + 标注转换
        right_frame = tk.Frame(tab, bg=COLORS["bg"])
        right_frame.grid(row=1, column=1, sticky="nsew", padx=5, pady=5)
        right_frame.columnconfigure(0, weight=1)
        right_frame.rowconfigure(0, weight=0)
        right_frame.rowconfigure(1, weight=1)

        # Universe 搜索
        uni_card = tk.LabelFrame(right_frame, text="Roboflow Universe 搜索", bg=COLORS["card"],
                                 fg=COLORS["text"], font=("Microsoft YaHei", 9, "bold"),
                                 padx=6, pady=6)
        uni_card.grid(row=0, column=0, sticky="ew", pady=(0, 3))
        uni_row = tk.Frame(uni_card, bg=COLORS["card"])
        uni_row.pack(fill=tk.X)
        self._rf_search_entry = tk.Entry(uni_row, width=20, font=("Consolas", 9))
        self._rf_search_entry.pack(side=tk.LEFT, padx=2)
        self._rf_search_entry.insert(0, "barcode")
        tk.Button(uni_row, text="搜索", command=self._rf_search_universe,
                  bg=COLORS["info"], fg="white", width=6, bd=0,
                  font=("Microsoft YaHei", 8), cursor="hand2").pack(side=tk.LEFT, padx=4)
        tk.Button(uni_row, text="热门条码模型", command=self._rf_popular_models,
                  bg=COLORS["success"], fg="white", width=10, bd=0,
                  font=("Microsoft YaHei", 8), cursor="hand2").pack(side=tk.LEFT, padx=2)

        unicols = ("模型名称", "类型", "下载量")
        self._rf_uni_tree = ttk.Treeview(uni_card, columns=unicols, show="headings", height=5)
        for c, w in zip(unicols, [180, 90, 60]):
            self._rf_uni_tree.heading(c, text=c)
            self._rf_uni_tree.column(c, width=w, anchor=tk.W)
        self._rf_uni_tree.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
        self._rf_uni_tree.bind("<Double-1>", lambda e: self._rf_copy_model_id())

        # 标注转换
        conv_card = tk.LabelFrame(right_frame, text="标注格式转换", bg=COLORS["card"],
                                  fg=COLORS["text"], font=("Microsoft YaHei", 9, "bold"),
                                  padx=6, pady=6)
        conv_card.grid(row=1, column=0, sticky="nsew", pady=3)
        tk.Label(conv_card, text="将本地识别结果转换为 Roboflow 标注格式，\n"
                 "或导出为 YOLO 格式用于在线训练。", bg=COLORS["card"],
                 fg=COLORS["text_light"], font=("Microsoft YaHei", 8),
                 justify=tk.LEFT).pack(anchor=tk.W, pady=(0, 6))
        conv_btns = tk.Frame(conv_card, bg=COLORS["card"])
        conv_btns.pack(fill=tk.X)
        tk.Button(conv_btns, text="导出本地标注→Roboflow JSON",
                  command=self._rf_export_annotations, bg=COLORS["primary"], fg="white",
                  font=("Microsoft YaHei", 8), width=22, bd=0, padx=4, pady=3,
                  cursor="hand2").pack(pady=2)
        tk.Button(conv_btns, text="Roboflow JSON→YOLO格式",
                  command=self._rf_convert_roboflow_json, bg=COLORS["primary"], fg="white",
                  font=("Microsoft YaHei", 8), width=22, bd=0, padx=4, pady=3,
                  cursor="hand2").pack(pady=2)
        tk.Button(conv_btns, text="生成YOLO data.yaml",
                  command=self._rf_generate_yaml, bg="#6c5ce7", fg="white",
                  font=("Microsoft YaHei", 8), width=22, bd=0, padx=4, pady=3,
                  cursor="hand2").pack(pady=2)

        # 初始化 Roboflow 状态
        self._rf_client: Optional[RoboflowClient] = None

    # ---- Roboflow 回调方法 ----
    def _rf_connect(self):
        api_key = self._rf_api_entry.get().strip()
        if not api_key:
            messagebox.showwarning("提示", "请输入 Roboflow API Key")
            return
        if not _HAS_ROBOFLOW:
            messagebox.showerror("错误", "Roboflow 模块未加载，请检查 roboflow_connector.py")
            return
        self._rf_client = RoboflowClient(api_key)
        if self._rf_client.connect():
            self._rf_status.config(text="● 已连接", fg=COLORS["success"])
            self._set_status("Roboflow 连接成功")
            # 加载工作区
            workspaces = self._rf_client.get_workspaces()
            self._rf_ws_combo["values"] = [
                w.get("id", w.get("name", "")) for w in workspaces
            ]
            if workspaces:
                self._rf_ws_combo.current(0)
                self._rf_refresh_projects()
        else:
            self._rf_status.config(text="● 连接失败", fg=COLORS["danger"])
            self._set_status("Roboflow 连接失败，请检查 API Key")

    def _rf_refresh_projects(self):
        if not self._rf_client or not self._rf_client.connected:
            return
        ws = self._rf_ws_combo.get()
        projects = self._rf_client.list_projects(ws)
        self._rf_proj_combo["values"] = list(projects.keys())
        if projects:
            self._rf_proj_combo.current(0)
        self._set_status(f"已加载 {len(projects)} 个项目")

    def _rf_create_project(self):
        name = self._rf_new_proj_entry.get().strip()
        if not name or "新项目" in name:
            messagebox.showwarning("提示", "请输入项目名称")
            return
        if not self._rf_client or not self._rf_client.connected:
            messagebox.showwarning("提示", "请先连接 Roboflow")
            return
        ws = self._rf_ws_combo.get()
        proj = self._rf_client.create_project(name, workspace=ws)
        if proj:
            self._set_status(f"项目已创建: {name}")
            self._rf_refresh_projects()
        else:
            messagebox.showerror("错误", "创建项目失败")

    def _rf_upload_images(self):
        if not self._rf_client or not self._rf_client.connected:
            messagebox.showwarning("提示", "请先连接 Roboflow")
            return
        project = self._rf_proj_combo.get()
        if not project:
            messagebox.showwarning("提示", "请先选择项目")
            return
        files = filedialog.askopenfilenames(
            title="选择图片上传",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not files:
            return
        ws = self._rf_ws_combo.get()
        self._rf_upload_progress.config(maximum=len(files), value=0)

        def _upload_worker():
            for i, fp in enumerate(files):
                ok = self._rf_client.upload_image(fp, project, workspace=ws, split="train")
                self.root.after(0, lambda v=i+1: self._rf_upload_progress.config(value=v))
            self.root.after(0, lambda: self._set_status(f"上传完成: {len(files)} 张图片"))

        threading.Thread(target=_upload_worker, daemon=True).start()
        self._set_status(f"正在上传 {len(files)} 张图片...")

    def _rf_upload_with_annotations(self):
        """上传当前识别结果（含标注）到 Roboflow"""
        if not self._rf_client or not self._rf_client.connected:
            messagebox.showwarning("提示", "请先连接 Roboflow")
            return
        if not self._reports:
            messagebox.showwarning("提示", "请先执行条码识别")
            return

        project = self._rf_proj_combo.get()
        if not project:
            messagebox.showwarning("提示", "请先选择项目")
            return

        ws = self._rf_ws_combo.get()
        last_report = self._reports[-1]
        if not last_report.image_path or not os.path.exists(last_report.image_path):
            # 保存当前结果图
            if self.result_image is not None:
                tmp_path = os.path.join(tempfile.gettempdir(), "barcode_upload.jpg")
                cv2.imwrite(tmp_path, self.result_image)
                ann_path = os.path.join(tempfile.gettempdir(), "barcode_upload.json")
            else:
                messagebox.showwarning("提示", "无图片可上传")
                return
        else:
            tmp_path = last_report.image_path
            ann_path = os.path.splitext(tmp_path)[0] + "_roboflow.json"

        # 生成标注 JSON
        barcode_tuples = [(br.data, br.format.value,
                           (br.bbox[0], br.bbox[1],
                            br.bbox[2] - br.bbox[0], br.bbox[3] - br.bbox[1]),
                           br.confidence)
                          for br in last_report.barcodes if not br.is_fallback]

        ann_data = AnnotationConverter.barcode_result_to_roboflow(barcode_tuples, tmp_path)
        with open(ann_path, "w", encoding="utf-8") as f:
            json.dump(ann_data, f, ensure_ascii=False, indent=2)

        ok = self._rf_client.upload_image(tmp_path, project,
                                          annotation_path=ann_path, workspace=ws)
        if ok:
            self._set_status("图片+标注已上传到 Roboflow")
        else:
            self._set_status("上传失败")

    def _rf_download_dataset(self):
        if not self._rf_client or not self._rf_client.connected:
            messagebox.showwarning("提示", "请先连接 Roboflow")
            return
        project = self._rf_proj_combo.get()
        if not project:
            messagebox.showwarning("提示", "请先选择项目")
            return

        out_dir = filedialog.askdirectory(title="选择下载目录")
        if not out_dir:
            return

        ws = self._rf_ws_combo.get()
        ver = self._rf_version_var.get()
        fmt = self._rf_fmt_combo.get()

        self._set_status(f"正在下载数据集 {project} v{ver} ({fmt})...")
        threading.Thread(target=self._rf_download_worker,
                         args=(project, ver, fmt, out_dir, ws), daemon=True).start()

    def _rf_download_worker(self, project, ver, fmt, out_dir, ws):
        result_path = self._rf_client.download_dataset(
            project, version=ver, download_format=fmt,
            output_dir=out_dir, workspace=ws)
        if result_path:
            self.root.after(0, lambda: self._set_status(
                f"数据集已下载到: {os.path.basename(result_path) or out_dir}"))
        else:
            self.root.after(0, lambda: self._set_status("下载失败"))

    def _rf_download_model(self):
        if not self._rf_client or not self._rf_client.connected:
            messagebox.showwarning("提示", "请先连接 Roboflow")
            return
        project = self._rf_proj_combo.get()
        if not project:
            messagebox.showwarning("提示", "请先选择项目")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".pt", filetypes=[("PyTorch Model", "*.pt")])
        if not path:
            return
        ws = self._rf_ws_combo.get()
        ver = self._rf_version_var.get()
        self._set_status(f"正在下载模型 {project} v{ver}...")
        threading.Thread(target=self._rf_download_model_worker,
                         args=(project, ver, path, ws), daemon=True).start()

    def _rf_download_model_worker(self, project, ver, path, ws):
        result = self._rf_client.download_model(project, version=ver,
                                                output_path=path, workspace=ws)
        if result:
            self.root.after(0, lambda: self._set_status(f"模型已下载: {os.path.basename(path)}"))
            self.root.after(0, self._refresh_models)
        else:
            self.root.after(0, lambda: self._set_status("模型下载失败"))

    def _rf_search_universe(self):
        query = self._rf_search_entry.get().strip() or "barcode"
        self._set_status(f"正在搜索 Roboflow Universe: {query}...")
        threading.Thread(target=self._rf_search_worker, args=(query,), daemon=True).start()

    def _rf_search_worker(self, query):
        models = UniverseBrowser.search_barcode_models(limit=20)
        # 如果通用搜索无结果，用预置搜索
        if not models:
            models = UniverseBrowser.get_popular_barcode_models()
        self.root.after(0, lambda: self._rf_populate_universe(models))

    def _rf_popular_models(self):
        models = UniverseBrowser.get_popular_barcode_models()
        self._rf_populate_universe(models)

    def _rf_populate_universe(self, models):
        for item in self._rf_uni_tree.get_children():
            self._rf_uni_tree.delete(item)
        for m in models:
            self._rf_uni_tree.insert("", "end", values=(m.name, m.type, m.downloads),
                                     iid=m.id, text=m.id)
        self._set_status(f"搜索到 {len(models)} 个模型")

    def _rf_copy_model_id(self):
        sel = self._rf_uni_tree.selection()
        if sel:
            model_id = sel[0]
            self.root.clipboard_clear()
            self.root.clipboard_append(model_id)
            self._set_status(f"已复制模型ID: {model_id}")

    def _rf_export_annotations(self):
        if not self._reports:
            messagebox.showwarning("提示", "请先执行条码识别")
            return
        out_dir = filedialog.askdirectory(title="选择导出目录")
        if not out_dir:
            return
        for i, report in enumerate(self._reports):
            if not report.barcodes:
                continue
            img_path = report.image_path or f"image_{i}.jpg"
            tuples = [(br.data, br.format.value,
                       (br.bbox[0], br.bbox[1],
                        br.bbox[2] - br.bbox[0], br.bbox[3] - br.bbox[1]),
                       br.confidence)
                      for br in report.barcodes if not br.is_fallback]
            ann = AnnotationConverter.barcode_result_to_roboflow(tuples, img_path)
            out_name = os.path.splitext(os.path.basename(img_path))[0] + "_rf.json"
            with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as f:
                json.dump(ann, f, ensure_ascii=False, indent=2)
        self._set_status(f"标注已导出到: {out_dir}")

    def _rf_convert_roboflow_json(self):
        path = filedialog.askopenfilename(
            title="选择 Roboflow JSON 标注文件",
            filetypes=[("JSON", "*.json")])
        if not path:
            return
        out_dir = filedialog.askdirectory(title="选择 YOLO 标注输出目录")
        if not out_dir:
            return
        files = AnnotationConverter.roboflow_to_yolo(path, out_dir)
        self._set_status(f"已生成 {len(files)} 个 YOLO 标注文件到: {out_dir}")

    def _rf_generate_yaml(self):
        img_dir = filedialog.askdirectory(title="选择图片目录")
        if not img_dir:
            return
        lbl_dir = filedialog.askdirectory(title="选择标注目录")
        if not lbl_dir:
            return
        out_dir = filedialog.askdirectory(title="选择 YAML 输出目录")
        if not out_dir:
            return
        yaml_path = AnnotationConverter.export_yolo_dataset(img_dir, lbl_dir, out_dir)
        self._set_status(f"data.yaml 已生成: {yaml_path}")

    # ================================================================
    # Tab 5: 模型训练
    # ================================================================
    def _build_training_tab(self):
        tab = self._tab_training
        tab.columnconfigure(0, weight=1)
        tab.columnconfigure(1, weight=2)
        tab.rowconfigure(0, weight=1)

        # ---- 左栏: 训练配置 ----
        left = tk.Frame(tab, bg=COLORS["bg"])
        left.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)

        # 数据集
        ds_card = tk.LabelFrame(left, text="数据集配置", bg=COLORS["card"],
                                fg=COLORS["text"], font=("Microsoft YaHei", 9, "bold"),
                                padx=8, pady=6)
        ds_card.pack(fill=tk.X, pady=(0, 4))
        for label, attr in [("data.yaml:", "_train_yaml"), ("基础模型:", "_train_base")]:
            row = tk.Frame(ds_card, bg=COLORS["card"])
            row.pack(fill=tk.X, pady=1)
            tk.Label(row, text=label, bg=COLORS["card"], width=8, anchor=tk.W,
                     font=("Microsoft YaHei", 8)).pack(side=tk.LEFT)
            ent = tk.Entry(row, font=("Consolas", 9))
            ent.pack(side=tk.LEFT, fill=tk.X, expand=True)
            setattr(self, attr + "_entry", ent)
        self._train_yaml_entry.insert(0, "data.yaml")
        self._train_base_entry.insert(0, "yolov8n.pt")
        tk.Button(ds_card, text="自动生成 data.yaml", command=self._train_create_yaml,
                  bg=COLORS["info"], fg="white", font=("Microsoft YaHei", 8),
                  width=16, bd=0, pady=2, cursor="hand2").pack(pady=(3, 0))

        # 超参数
        hp_card = tk.LabelFrame(left, text="训练超参数", bg=COLORS["card"],
                                fg=COLORS["text"], font=("Microsoft YaHei", 9, "bold"),
                                padx=8, pady=6)
        hp_card.pack(fill=tk.X, pady=4)
        self._train_hp_vars = {}
        params = [
            ("Epochs", "epochs", 100), ("Batch", "batch", 16),
            ("ImgSize", "imgsz", 640), ("LR", "lr", "0.01"),
            ("Workers", "workers", 8), ("Patience", "patience", 50),
        ]
        for i, (label, key, default) in enumerate(params):
            f = tk.Frame(hp_card, bg=COLORS["card"])
            f.pack(fill=tk.X, pady=1)
            tk.Label(f, text=f"{label}:", bg=COLORS["card"], width=8, anchor=tk.W,
                     font=("Microsoft YaHei", 8)).pack(side=tk.LEFT)
            v = tk.StringVar(value=str(default))
            tk.Entry(f, textvariable=v, width=8, font=("Consolas", 9)).pack(side=tk.LEFT)
            self._train_hp_vars[key] = v
        # 预设配置
        pre_frame = tk.Frame(hp_card, bg=COLORS["card"])
        pre_frame.pack(fill=tk.X, pady=(4, 0))
        tk.Label(pre_frame, text="预设:", bg=COLORS["card"],
                 font=("Microsoft YaHei", 8)).pack(side=tk.LEFT)
        for name, cfg_map in [
            ("快速基线", {"epochs": "50", "batch": "16", "imgsz": "640"}),
            ("标准精度", {"epochs": "100", "batch": "16", "imgsz": "640"}),
            ("高精度", {"epochs": "200", "batch": "8", "imgsz": "640"}),
            ("轻量快速", {"epochs": "30", "batch": "32", "imgsz": "320"}),
        ]:
            tk.Button(pre_frame, text=name,
                      command=lambda m=cfg_map: self._train_apply_preset(m),
                      bg=COLORS["primary"], fg="white", font=("Microsoft YaHei", 7),
                      width=7, bd=0, padx=2, pady=1, cursor="hand2").pack(side=tk.LEFT, padx=1)

        # 操作按钮
        btn_frame = tk.Frame(left, bg=COLORS["bg"])
        btn_frame.pack(fill=tk.X, pady=(5, 0))
        self._train_start_btn = tk.Button(btn_frame, text="▶ 开始训练", command=self._train_start,
                                          bg=COLORS["accent"], fg="white",
                                          font=("Microsoft YaHei", 10, "bold"),
                                          width=12, bd=0, padx=8, pady=6, cursor="hand2")
        self._train_start_btn.pack(side=tk.LEFT, padx=2)
        self._train_stop_btn = tk.Button(btn_frame, text="■ 停止", command=self._train_stop,
                                         bg="#999", fg="white", font=("Microsoft YaHei", 9),
                                         width=6, bd=0, padx=4, pady=6, cursor="hand2",
                                         state=tk.DISABLED)
        self._train_stop_btn.pack(side=tk.LEFT, padx=2)
        self._train_progress = ttk.Progressbar(btn_frame, mode='determinate', length=120)
        self._train_progress.pack(side=tk.LEFT, padx=8, fill=tk.X, expand=True)
        self._train_prog_label = tk.Label(btn_frame, text="0/0", bg=COLORS["bg"],
                                          font=("Consolas", 9), width=8)
        self._train_prog_label.pack(side=tk.LEFT)

        # ---- 右栏: 版本列表 + 对比 ----
        right = tk.Frame(tab, bg=COLORS["bg"])
        right.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=0)
        right.rowconfigure(1, weight=1)

        ver_ctrl = tk.Frame(right, bg=COLORS["bg"])
        ver_ctrl.grid(row=0, column=0, sticky="ew", pady=(0, 3))
        tk.Label(ver_ctrl, text="模型版本库", bg=COLORS["bg"],
                 font=("Microsoft YaHei", 10, "bold")).pack(side=tk.LEFT)
        self._train_count_label = tk.Label(ver_ctrl, text="共 0 个版本", bg=COLORS["bg"],
                                           fg=COLORS["text_light"], font=("Microsoft YaHei", 8))
        self._train_count_label.pack(side=tk.LEFT, padx=10)
        for text, cmd in [
            ("刷新", self._train_refresh_versions),
            ("对比选中", self._train_compare),
            ("对比HTML", self._train_export_compare_html),
        ]:
            tk.Button(ver_ctrl, text=text, command=cmd,
                      bg=COLORS["info"], fg="white", font=("Microsoft YaHei", 8),
                      width=7, bd=0, padx=3, pady=1, cursor="hand2").pack(side=tk.RIGHT, padx=2)

        vcols = ("版本", "mAP50", "mAP50-95", "P", "R", "推理ms", "大小MB", "状态", "备注")
        self._train_tree = ttk.Treeview(right, columns=vcols, show="headings")
        for c, w in zip(vcols, [130, 60, 65, 50, 50, 60, 60, 70, 120]):
            self._train_tree.heading(c, text=c)
            self._train_tree.column(c, width=w, anchor=tk.W)
        self._train_tree.grid(row=1, column=0, sticky="nsew")
        vscroll = ttk.Scrollbar(right, orient=tk.VERTICAL, command=self._train_tree.yview)
        self._train_tree.configure(yscrollcommand=vscroll.set)
        vscroll.grid(row=1, column=1, sticky="ns")
        self._train_tree.bind("<Double-1>", lambda e: self._train_use_model())

        # 初始化训练器
        self._trainer: Optional[ModelTrainer] = None
        self._train_registry: Optional[ModelRegistry] = None

    # ---- 训练回调方法 ----
    def _train_init(self):
        if not _HAS_TRAINER:
            messagebox.showerror("错误", "模型训练模块未加载")
            return False
        if self._train_registry is None:
            self._train_registry = ModelRegistry()
        if self._trainer is None:
            self._trainer = ModelTrainer(self._train_registry)
        return True

    def _train_apply_preset(self, cfg_map):
        for key, val in cfg_map.items():
            if key in self._train_hp_vars:
                self._train_hp_vars[key].set(val)

    def _train_create_yaml(self):
        img_dir = filedialog.askdirectory(title="选择训练图片目录")
        if not img_dir:
            return
        lbl_dir = filedialog.askdirectory(title="选择标注目录")
        if not lbl_dir:
            return
        out = filedialog.asksaveasfilename(defaultextension=".yaml",
                                           filetypes=[("YAML", "*.yaml")])
        if not out:
            return
        ModelTrainer.create_data_yaml(img_dir, lbl_dir, output_path=out)
        self._train_yaml_entry.delete(0, tk.END)
        self._train_yaml_entry.insert(0, out)
        self._set_status(f"data.yaml 已创建: {out}")

    def _train_start(self):
        if not self._train_init():
            return
        yaml_path = self._train_yaml_entry.get().strip()
        base_model = self._train_base_entry.get().strip()
        if not yaml_path or not os.path.exists(yaml_path):
            messagebox.showwarning("提示", "data.yaml 文件不存在")
            return
        if not base_model:
            base_model = "yolov8n.pt"

        config = TrainingConfig()
        config.data_yaml = yaml_path
        config.base_model = base_model
        try:
            config.epochs = int(self._train_hp_vars["epochs"].get())
            config.batch_size = int(self._train_hp_vars["batch"].get())
            config.image_size = int(self._train_hp_vars["imgsz"].get())
            config.learning_rate = float(self._train_hp_vars["lr"].get())
            config.workers = int(self._train_hp_vars["workers"].get())
            config.patience = int(self._train_hp_vars["patience"].get())
        except ValueError:
            messagebox.showerror("错误", "超参数格式不正确")
            return

        config.notes = f"手动训练 {datetime.now().strftime('%m-%d %H:%M')}"

        self._train_start_btn.config(state=tk.DISABLED, bg="#999")
        self._train_stop_btn.config(state=tk.NORMAL, bg=COLORS["danger"])
        self._train_progress.config(maximum=config.epochs, value=0)
        self._train_prog_label.config(text=f"0/{config.epochs}")
        self._set_status(f"开始训练: {config.notes}")

        threading.Thread(target=self._train_worker, args=(config,), daemon=True).start()

    def _train_worker(self, config):
        try:
            def progress_cb(epoch, total, metrics):
                self.root.after(0, lambda: self._train_progress.config(value=epoch))
                self.root.after(0, lambda: self._train_prog_label.config(text=f"{epoch}/{total}"))
                loss_str = f"box={metrics.get('box_loss',0):.3f}"
                if 'mAP50' in metrics:
                    loss_str += f" mAP50={metrics['mAP50']:.3f}"
                self.root.after(0, lambda: self._set_status(
                    f"训练中 Epoch {epoch}/{total}: {loss_str}"))

            version = self._trainer.train(config, progress_callback=progress_cb)
            self.root.after(0, lambda: self._on_train_done(version))
        except Exception as e:
            self.root.after(0, lambda: self._on_train_error(str(e)))

    def _on_train_done(self, version: ModelVersion):
        self._train_start_btn.config(state=tk.NORMAL, bg=COLORS["accent"])
        self._train_stop_btn.config(state=tk.DISABLED, bg="#999")
        m = version.metrics
        self._set_status(
            f"训练完成! 版本:{version.version} "
            f"mAP50={m.mAP50:.4f} mAP50-95={m.mAP50_95:.4f} "
            f"P={m.precision:.4f} R={m.recall:.4f} "
            f"耗时:{m.total_time_min:.1f}min")
        self._train_refresh_versions()
        self._refresh_models()

    def _on_train_error(self, msg):
        self._train_start_btn.config(state=tk.NORMAL, bg=COLORS["accent"])
        self._train_stop_btn.config(state=tk.DISABLED, bg="#999")
        messagebox.showerror("训练失败", msg)
        self._set_status(f"训练失败: {msg}")

    def _train_stop(self):
        if self._trainer:
            self._trainer.stop()
        self._set_status("正在停止训练...")

    def _train_refresh_versions(self):
        if not self._train_init():
            return
        for item in self._train_tree.get_children():
            self._train_tree.delete(item)
        versions = self._train_registry.list_all()
        for v in versions:
            m = v.metrics
            tag = "★ " if v.is_best else ""
            self._train_tree.insert("", "end", iid=v.version, values=(
                tag + v.version,
                f"{m.mAP50:.4f}", f"{m.mAP50_95:.4f}",
                f"{m.precision:.4f}", f"{m.recall:.4f}",
                f"{m.inference_speed_ms:.1f}", f"{m.model_size_mb:.1f}",
                m.status, m.notes[:40],
            ))
        self._train_count_label.config(text=f"共 {len(versions)} 个版本")

    def _train_compare(self):
        if not self._train_init():
            return
        sel = self._train_tree.selection()
        if len(sel) < 2:
            messagebox.showinfo("提示", "请按住Ctrl选择2个或以上版本进行对比")
            return
        comparison = self._train_registry.compare_versions(list(sel))

        # 弹窗显示对比
        win = tk.Toplevel(self.root)
        win.title("模型版本对比")
        win.geometry("850x300")

        cols = list(comparison[0].keys()) if comparison else []
        tree = ttk.Treeview(win, columns=cols, show="headings")
        for c in cols:
            tree.heading(c, text=c)
            tree.column(c, width=100, anchor=tk.W)
        for d in comparison:
            tree.insert("", "end", values=[str(d.get(c, "")) for c in cols])
        tree.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    def _train_export_compare_html(self):
        if not self._train_init():
            return
        path = filedialog.asksaveasfilename(defaultextension=".html",
                                            filetypes=[("HTML", "*.html")])
        if path:
            self._train_registry.export_comparison_html(path)
            self._set_status(f"对比报告已导出: {os.path.basename(path)}")

    def _train_use_model(self):
        """双击版本树节点，加载该模型"""
        sel = self._train_tree.selection()
        if not sel:
            return
        version = self._train_registry.get(sel[0])
        if version and version.file_path and os.path.exists(version.file_path):
            if messagebox.askyesno("加载模型", f"是否加载模型 {sel[0]}？"):
                self._load_model(version.file_path)
                self._show_tab_capture()
        elif version:
            messagebox.showinfo("提示", f"版本 {sel[0]} 的模型文件不存在")

    # ================================================================
    # Tab 6: 系统设置
    # ================================================================
    def _build_settings_tab(self):
        tab = self._tab_settings
        tab.columnconfigure(0, weight=1)
        tab.columnconfigure(1, weight=1)

        det_card = tk.LabelFrame(tab, text="检测参数", bg=COLORS["card"],
                                 fg=COLORS["text"], font=("Microsoft YaHei", 10, "bold"),
                                 padx=10, pady=10)
        det_card.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)

        tk.Label(det_card, text="置信度阈值", bg=COLORS["card"]).pack(anchor=tk.W)
        self._conf_var = tk.DoubleVar(value=0.25)
        tk.Scale(det_card, from_=0.1, to=0.9, resolution=0.05, variable=self._conf_var,
                 orient=tk.HORIZONTAL).pack(fill=tk.X)

        tk.Label(det_card, text="IOU阈值", bg=COLORS["card"]).pack(anchor=tk.W, pady=(8,0))
        self._iou_var = tk.DoubleVar(value=0.5)
        tk.Scale(det_card, from_=0.1, to=0.9, resolution=0.05, variable=self._iou_var,
                 orient=tk.HORIZONTAL).pack(fill=tk.X)

        tk.Label(det_card, text="图像最大尺寸", bg=COLORS["card"]).pack(anchor=tk.W, pady=(8,0))
        self._imgsz_var = tk.IntVar(value=640)
        tk.Spinbox(det_card, from_=320, to=1280, increment=32, textvariable=self._imgsz_var,
                   width=6).pack(anchor=tk.W)

        enh_card = tk.LabelFrame(tab, text="预处理增强", bg=COLORS["card"],
                                 fg=COLORS["text"], font=("Microsoft YaHei", 10, "bold"),
                                 padx=10, pady=10)
        enh_card.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)

        self._enhance_var = tk.BooleanVar(value=True)
        tk.Checkbutton(enh_card, text="启用自适应增强管线", variable=self._enhance_var,
                       bg=COLORS["card"], font=("Microsoft YaHei", 9, "bold")).pack(anchor=tk.W)

        self._pp_vars = {}
        for name, default in [
            ("双边滤波去噪", True), ("倾斜矫正", True), ("CLAHE增强", True),
            ("Retinex光照均衡", False), ("USM锐化", True), ("Gamma校正", False),
        ]:
            v = tk.BooleanVar(value=default)
            tk.Checkbutton(enh_card, text=name, variable=v, bg=COLORS["card"]).pack(anchor=tk.W, padx=(15,0))
            self._pp_vars[name] = v

        tag_card = tk.LabelFrame(tab, text="标签化选项", bg=COLORS["card"],
                                 fg=COLORS["text"], font=("Microsoft YaHei", 10, "bold"),
                                 padx=10, pady=10)
        tag_card.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=5, pady=5)

        self._tag_vars = {}
        tag_frame = tk.Frame(tag_card, bg=COLORS["card"])
        tag_frame.pack(fill=tk.X)
        for i, (name, default) in enumerate([
            ("清晰度", True), ("曝光度", True), ("对比度", True),
            ("噪声水平", True), ("综合评分", True), ("拍摄设备", True),
            ("拍摄时间", False), ("ISO/快门/光圈", False), ("分辨率", True),
            ("可用性标记", True),
        ]):
            v = tk.BooleanVar(value=default)
            tk.Checkbutton(tag_frame, text=name, variable=v, bg=COLORS["card"],
                           width=14, anchor=tk.W).grid(row=i // 3, column=i % 3, sticky=tk.W, padx=3)
            self._tag_vars[name] = v

    # ================================================================
    # 模型管理
    # ================================================================
    def _auto_init(self):
        self._refresh_models()
        self._refresh_cameras()

    def _refresh_models(self):
        pt_files = _scan_pt_files()
        self._pt_files = pt_files
        names = [os.path.relpath(f, PROJ_ROOT) for f in pt_files]
        self._model_combo["values"] = names
        if names:
            self._model_var.set(names[0])
            self._load_model(pt_files[0])

    def _on_model_select(self):
        idx = self._model_combo.current()
        if idx >= 0 and hasattr(self, '_pt_files') and idx < len(self._pt_files):
            self._load_model(self._pt_files[idx])

    def _load_model(self, path):
        try:
            self.model = YOLO(path)
            self.engine = RecognitionEngine(self.model, enable_enhancement=True)
            self._set_status(f"模型已加载: {os.path.basename(path)}")
            self._sidebar_status.config(text="● 模型就绪", fg=COLORS["success"])
        except Exception as e:
            self._set_status(f"模型加载失败: {e}")

    # ================================================================
    # 摄像头控制 (分离式启停 + 缩放 + 全屏专一化)
    # ================================================================
    def _refresh_cameras(self):
        cams = _enumerate_cameras()
        self._cameras = cams
        self._cam_combo["values"] = [f"摄像头 #{i}" for i, _ in cams] or ["0 (默认)", "1", "2", "3"]
        self._cam_combo.current(0)

    def _zoom_cam(self, delta):
        self._cam_zoom = max(0.3, min(3.0, self._cam_zoom + delta))
        self._set_status(f"摄像头缩放: {self._cam_zoom:.1f}x")

    def _apply_cam_resolution(self):
        """切换摄像头分辨率"""
        if self._cap and self._cap.isOpened():
            res = self._res_var.get()
            w, h = map(int, res.split("x"))
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            self._set_status(f"分辨率已切换: {res}")

    def _apply_exposure(self):
        """调整摄像头曝光"""
        if self._cap and self._cap.isOpened():
            val = self._exp_var.get()
            self._cap.set(cv2.CAP_PROP_EXPOSURE, val)
            self._set_status(f"曝光已调整: {val}")

    def _save_snapshot(self):
        """保存当前摄像头帧为图片文件"""
        with self._cam_lock:
            if self._cam_frame is None:
                messagebox.showwarning("提示", "请先启动摄像头")
                return
            frame = self._cam_frame.copy()

        # 应用亮度
        bri = self._bri_var.get()
        if bri != 1.0:
            frame = cv2.convertScaleAbs(frame, alpha=bri, beta=0)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_name = f"snapshot_{timestamp}.jpg"
        path = filedialog.asksaveasfilename(
            defaultextension=".jpg", initialfile=default_name,
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")]
        )
        if path:
            cv2.imwrite(path, frame)
            self._set_status(f"快照已保存: {os.path.basename(path)}")

    def _start_camera(self):
        idx_str = self._cam_combo.get()
        try:
            idx = int(idx_str.replace("摄像头 #", "").split()[0])
        except ValueError:
            idx = 0
        self._cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            messagebox.showerror("错误", f"无法打开 {idx_str}")
            return
        # 应用初始分辨率和曝光
        res = self._res_var.get()
        w, h = map(int, res.split("x"))
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self._camera_running = True
        self._cam_start_btn.config(state=tk.DISABLED, bg="#999")
        self._cam_stop_btn.config(state=tk.NORMAL, bg=COLORS["danger"])
        self._cam_fs_btn.config(state=tk.NORMAL, bg="#6c5ce7")
        self._set_status(f"摄像头 {idx_str} 已启动 — 空格截图 | 全屏专一化 | 📷拍照保存")
        self._sidebar_status.config(text="● 摄像头运行中", fg=COLORS["cam_on"])
        threading.Thread(target=self._camera_loop, daemon=True).start()

    def _stop_camera(self):
        self._camera_running = False
        if self._cap:
            self._cap.release()
            self._cap = None
        self._cam_start_btn.config(state=tk.NORMAL, bg=COLORS["cam_off"])
        self._cam_stop_btn.config(state=tk.DISABLED, bg="#999")
        self._cam_fs_btn.config(state=tk.DISABLED, bg="#999")
        self._cam_label.configure(image="", text="摄像头已停止", bg="#1a1a2e", fg="#aaa")
        self._cam_label.image = None
        self._set_status("摄像头已停止")
        self._sidebar_status.config(text="● 系统就绪", fg=COLORS["success"])

    def _open_fullscreen(self):
        """打开全屏专一化窗口"""
        if not self._camera_running:
            messagebox.showwarning("提示", "请先启动摄像头")
            return
        if self._fullscreen_win is not None:
            try:
                self._fullscreen_win.close()
            except Exception:
                pass
        self._fullscreen_win = CameraFullscreenWindow(self)
        self._set_status("已进入全屏专一化模式 — 按 ESC 退出")

    def _camera_loop(self):
        """摄像头循环 — 实时增强 + YOLO检测 + 多策略解码"""
        while self._camera_running and self._cap:
            ret, frame = self._cap.read()
            if not ret:
                continue

            # 亮度调整
            bri = self._bri_var.get()
            if bri != 1.0:
                frame = cv2.convertScaleAbs(frame, alpha=bri, beta=0)

            with self._cam_lock:
                self._cam_frame = frame.copy()

            display = frame.copy()

            # ---- 轻量增强（CLAHE） ----
            try:
                lab = cv2.cvtColor(display, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                l = clahe.apply(l)
                enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
            except Exception:
                enhanced = display

            # ---- YOLO 检测（降低阈值提高召回率） ----
            yolo_bboxes = []
            decode_texts = []
            if self.model is not None:
                try:
                    results = self.model(enhanced, conf=0.25, verbose=False)
                    for box in results[0].boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        yolo_bboxes.append([x1, y1, x2, y2, conf])
                except Exception:
                    pass

                # ---- 多策略解码 ----
                if _HAS_CORE:
                    try:
                        from barcode_ai_system.core.barcode_decoder import decode_barcodes
                        bbox_list = [b[:4] for b in yolo_bboxes] if yolo_bboxes else None
                        display, dec_results = decode_barcodes(enhanced, yolo_bboxes=bbox_list, draw_result=True)
                        # 映射回原始未增强的坐标
                        for r in dec_results:
                            decode_texts.append(r[0])
                    except Exception:
                        pass

            # 手动绘制YOLO框
            for x1, y1, x2, y2, conf in yolo_bboxes:
                color = (0, 255, 0) if conf >= 0.6 else (0, 200, 255)
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                label = f"{conf:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 2)
                cv2.rectangle(display, (x1, y1 - th - 5), (x1 + tw + 4, y1), color, -1)
                cv2.putText(display, label, (x1 + 2, y1 - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

            # 叠加解码文本到画面
            if decode_texts:
                y_offset = 30
                for text in decode_texts[:5]:
                    display = _draw_text_on_image(
                        display, f"✓ {text[:40]}", (10, y_offset),
                        font_size=14, color=(0, 255, 100), bg_alpha=0.5
                    )
                    y_offset += 26

            # 画面信息叠加
            n_yolo = len(yolo_bboxes)
            n_dec = len(decode_texts)
            info = f"YOLO:{n_yolo} 解码:{n_dec}"
            display = _draw_text_on_image(display, info, (10, display.shape[0] - 30),
                                          font_size=12, color=(255, 255, 255), bg_alpha=0.5)

            # 缩放显示
            rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            base = 500
            scale = min(base / w, base / h, 1.0) * self._cam_zoom
            new_w, new_h = int(w * scale), int(h * scale)
            img = cv2.resize(rgb, (new_w, new_h))
            tk_img = ImageTk.PhotoImage(Image.fromarray(img))
            self.root.after(0, lambda i=tk_img, t=f"YOLO:{n_yolo}区 解码:{n_dec}条":
                            self._cam_label.configure(image=i, text="", bg="black") or
                            setattr(self._cam_label, 'image', i))

    def _cam_capture(self):
        """截取摄像头帧用于静态分析"""
        if not self._camera_running:
            return
        with self._cam_lock:
            if self._cam_frame is None:
                return
            frame = self._cam_frame.copy()
        self.current_image_bgr = frame
        self.current_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.image_path = None
        img = self._resize_display(self.current_image)
        tk_img = ImageTk.PhotoImage(Image.fromarray(img))
        self._orig_label.configure(image=tk_img, text="", bg="black")
        self._orig_label.image = tk_img
        self._set_status("已截取摄像头画面 — 点击 开始识别 进行静态分析")

    # ================================================================
    # 图片管理
    # ================================================================
    def select_image(self):
        path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp *.tiff *.gif")]
        )
        if path:
            self._load_image(path)

    def batch_import(self):
        folder = filedialog.askdirectory(title="选择图片文件夹")
        if not folder:
            return
        patterns = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.gif"]
        files = []
        for p in patterns:
            files.extend(glob.glob(os.path.join(folder, p)))
            files.extend(glob.glob(os.path.join(folder, p.upper())))
        files = sorted(set(files))
        if not files:
            messagebox.showinfo("提示", "未找到图片文件")
            return
        self._image_list = files
        self._image_index = 0
        self._update_nav()
        self._load_image(files[0])
        self._set_status(f"已导入 {len(files)} 张图片")

    def _load_image(self, path):
        try:
            img = cv2.imread(path)
            if img is None:
                raise ValueError("无法读取")
            self.current_image_bgr = img
            self.current_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            self.image_path = path
            self.result_image = None

            display = self._resize_display(self.current_image)
            tk_img = ImageTk.PhotoImage(Image.fromarray(display))
            self._orig_label.configure(image=tk_img, text="", bg="black")
            self._orig_label.image = tk_img
            self._res_label.configure(image="", text="等待识别", bg="#e8e8e8", fg="#999")
            self._res_label.image = None

            if not self._image_list:
                self._refresh_image_list(path)
            self._update_nav()

            h, w = self.current_image.shape[:2]
            self._set_status(f"已加载: {os.path.basename(path)} ({w}x{h})")
        except Exception as e:
            messagebox.showerror("错误", f"加载失败: {e}")

    def _refresh_image_list(self, file_path):
        folder = os.path.dirname(file_path)
        self._image_list = []
        for p in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.gif"]:
            self._image_list.extend(glob.glob(os.path.join(folder, p)))
            self._image_list.extend(glob.glob(os.path.join(folder, p.upper())))
        self._image_list = sorted(set(self._image_list))
        try:
            self._image_index = self._image_list.index(os.path.abspath(file_path))
        except ValueError:
            self._image_index = 0

    def _update_nav(self):
        if self._image_list:
            self._nav_label.config(text=f"{self._image_index + 1}/{len(self._image_list)}")
        else:
            self._nav_label.config(text="0/0")

    def prev_image(self):
        if self._image_list and self._image_index > 0:
            self._image_index -= 1
            self._load_image(self._image_list[self._image_index])

    def next_image(self):
        if self._image_list and self._image_index < len(self._image_list) - 1:
            self._image_index += 1
            self._load_image(self._image_list[self._image_index])

    def _resize_display(self, img, max_size=480):
        h, w = img.shape[:2]
        s = min(max_size / w, max_size / h, 1.0)
        return cv2.resize(img, (int(w * s), int(h * s)))

    # ================================================================
    # 核心识别 (静态 — 结果图片叠加条码内容文字)
    # ================================================================
    def run_recognition(self):
        if self.current_image is None:
            messagebox.showwarning("提示", "请先选择图片")
            return
        if self.engine is None:
            messagebox.showwarning("提示", "请先加载模型")
            return

        if self._image_list and len(self._image_list) > 1:
            # 非阻塞批量确认 — 使用 after 避免阻塞 UI
            self.root.after(50, lambda: self._ask_batch_confirm())
            return

        self._progress_bar.start()
        self._set_status("正在识别...")
        threading.Thread(target=self._run_single, daemon=True).start()

    def _ask_batch_confirm(self):
        """延迟弹出批量确认框，避免 UI 卡顿"""
        if messagebox.askyesno("批量处理",
                               f"检测到 {len(self._image_list)} 张图片\n\n是否批量处理全部？\n(处理期间可随时取消)"):
            self._run_batch()
        else:
            self._progress_bar.start()
            self._set_status("正在识别...")
            threading.Thread(target=self._run_single, daemon=True).start()

    def _run_single(self):
        try:
            self.engine.conf_threshold = self._conf_var.get()
            self.engine.enable_enhancement = self._enhance_var.get()
            report = self.engine.recognize(self.current_image_bgr)
            self._reports.append(report)

            # ---- 在结果图上叠加条码内容文字 ----
            annotated = self.current_image_bgr.copy()
            for br in report.barcodes:
                if not br.is_fallback:
                    x1, y1, x2, y2 = br.bbox
                    # 绘制检测框
                    color = (0, 220, 50) if br.confidence >= 0.7 else (0, 180, 255)
                    thickness = 3
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

                    # 条码内容文字 (中文渲染带背景框)
                    text = f"{br.format.value}: {br.data}"
                    annotated = _draw_text_on_image(
                        annotated, text, (x1, max(0, y1 - 26)),
                        font_size=13, color=color, bg_alpha=0.65
                    )

                    # 置信度小标
                    conf_text = f"置信度: {br.confidence:.0%}"
                    cv2.putText(annotated, conf_text, (x1, y2 + 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

            self.result_image = annotated

            # 标签数据
            tag_data = None
            if _HAS_CORE and self.image_path:
                tag_data = analyze_image(self.image_path)

            display = cv2.cvtColor(self._resize_display(annotated), cv2.COLOR_BGR2RGB)
            tk_img = ImageTk.PhotoImage(Image.fromarray(display))

            self.root.after(0, self._on_recognition_done, report, tk_img, tag_data)
        except Exception as e:
            self.root.after(0, lambda: self._on_recognition_error(str(e)))

    def _run_batch(self):
        self._batch_running = True
        self._progress_bar.config(mode='determinate', maximum=len(self._image_list), value=0)
        self._set_status(f"批量处理 0/{len(self._image_list)} — 点击 ■ 取消")
        # 显示取消按钮
        self._show_cancel_btn()
        threading.Thread(target=self._batch_worker, daemon=True).start()

    def _batch_worker(self):
        total = len(self._image_list)
        for idx, path in enumerate(self._image_list):
            if not self._batch_running:
                self.root.after(0, lambda: self._set_status("批量处理已取消"))
                self.root.after(0, self._hide_cancel_btn)
                self.root.after(0, self._progress_bar.stop)
                return
            # 使用 after 确保 UI 实时更新
            self.root.after(0, lambda i=idx, t=total, p=path:
                            self._update_batch_progress(i, t, p))
            img = cv2.imread(path)
            if img is None:
                self.root.after(0, lambda v=idx+1: self._progress_bar.config(value=v))
                continue
            try:
                self.engine.conf_threshold = self._conf_var.get()
                self.engine.enable_enhancement = self._enhance_var.get()
                report = self.engine.recognize(img)
                report.image_path = path
                self._reports.append(report)
            except Exception:
                pass
            self.root.after(0, lambda v=idx+1: self._progress_bar.config(value=v))
        self.root.after(0, self._on_batch_done, total)

    def _update_batch_progress(self, idx, total, path):
        """更新批量处理进度（主线程安全）"""
        self._set_status(f"批量处理 {idx + 1}/{total}: {os.path.basename(path)}")

    def _show_cancel_btn(self):
        """显示批量取消按钮"""
        if not hasattr(self, '_cancel_btn'):
            self._cancel_btn = tk.Button(
                self.root, text="■ 取消批量", command=self._cancel_batch,
                bg=COLORS["danger"], fg="white", font=("Microsoft YaHei", 8),
                bd=0, padx=6, pady=1, cursor="hand2")
        self._cancel_btn.place(relx=1.0, rely=1.0, x=-10, y=-38, anchor=tk.SE)

    def _hide_cancel_btn(self):
        if hasattr(self, '_cancel_btn'):
            self._cancel_btn.place_forget()

    def _cancel_batch(self):
        self._batch_running = False
        self._set_status("正在取消批量处理...")
        self._hide_cancel_btn()

    def _on_recognition_done(self, report, tk_img, tag_data):
        self._progress_bar.stop()
        self._res_label.configure(image=tk_img, text="", bg="black")
        self._res_label.image = tk_img

        # 更新解码结果 (简化为直接在状态栏显示)
        yolo_n = len(report.barcodes)
        dec_n = sum(1 for b in report.barcodes if not b.is_fallback)

        details = []
        for i, br in enumerate(report.barcodes):
            if not br.is_fallback:
                details.append(f"[{br.format.value}] {br.data[:30]}")

        self._set_status(
            f"完成 ({_fmt_time(report.total_time_ms)}) — "
            f"检测 {yolo_n} 区域, 解码 {dec_n} 条码 | {'; '.join(details[:3])}"
        )
        self._update_metrics()
        self._update_data_tab()

        # 自动更新库存
        for br in report.barcodes:
            if not br.is_fallback:
                self.inventory_mgr.scan_inbound(br.data, operator="auto")

    def _on_recognition_error(self, msg):
        self._progress_bar.stop()
        messagebox.showerror("错误", msg)
        self._set_status("识别失败")

    def _on_batch_done(self, total):
        self._progress_bar.config(mode='indeterminate')
        self._progress_bar.stop()
        self._batch_running = False
        self._hide_cancel_btn()
        batch_reports = self._reports[-total:] if len(self._reports) >= total else self._reports
        success = sum(1 for r in batch_reports if r.success)
        decoded = sum(len([b for b in r.barcodes if not b.is_fallback]) for r in batch_reports)
        self._set_status(f"批量处理完成: {success}/{len(batch_reports)} 成功, 共解码 {decoded} 条码")
        self._update_metrics()
        self._update_data_tab()
        if self._reports:
            last = self._reports[-1]
            if last.image_path:
                self._load_image(last.image_path)

    # ================================================================
    # 数据管理
    # ================================================================
    def _update_data_tab(self):
        for item in self._data_tree.get_children():
            self._data_tree.delete(item)
        for i, r in enumerate(self._reports):
            name = os.path.basename(r.image_path) if r.image_path else "摄像头截图"
            barcodes_str = "; ".join([br.data[:25] for br in r.barcodes if not br.is_fallback]) or "(无)"
            fmt_str = "; ".join(set(br.format.value for br in r.barcodes if not br.is_fallback)) or "-"
            self._data_tree.insert("", "end", values=(
                i + 1, name, barcodes_str, fmt_str,
                _fmt_time(r.total_time_ms),
                "OK" if r.success else "FAIL",
                ", ".join(r.enhancement_steps[:3]) if r.enhancement_steps else "-"
            ))
        self._data_count_label.config(text=f"共 {len(self._reports)} 条记录")

    def _update_metrics(self):
        if not self._reports:
            return
        total = len(self._reports)
        success = sum(1 for r in self._reports if r.success)
        avg_t = sum(r.total_time_ms for r in self._reports) / total
        self._metric_labels["total"].config(text=str(total))
        self._metric_labels["success"].config(text=str(success))
        self._metric_labels["time"].config(text=_fmt_time(avg_t))

    def _clear_records(self):
        self._reports.clear()
        if self.engine:
            self.engine.reset_metrics()
        self._update_data_tab()
        self._update_metrics()
        self._set_status("数据记录已清空")

    def _export_csv(self):
        if not self._reports:
            messagebox.showwarning("提示", "无数据可导出")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if path:
            BusinessExporter.export_scan_report(self._reports, os.path.dirname(path),
                                                prefix=os.path.basename(path).replace(".csv", ""))
            self._set_status(f"已导出: {os.path.basename(path)}")

    def _export_json(self):
        if not self._reports:
            return
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")])
        if path:
            c, j = BusinessExporter.export_scan_report(self._reports, os.path.dirname(path),
                                                       prefix=os.path.basename(path).replace(".json", ""))
            self._set_status(f"已导出: {os.path.basename(j)}")

    def _export_html(self):
        if not self._reports:
            return
        path = filedialog.asksaveasfilename(defaultextension=".html", filetypes=[("HTML", "*.html")])
        if path:
            BusinessExporter.generate_summary_html(self._reports, path)
            self._set_status(f"HTML报告已生成: {os.path.basename(path)}")

    # ================================================================
    # 业务对接
    # ================================================================
    def _wms_action(self, action):
        barcode = self._barcode_entry.get().strip()
        if not barcode or "手动" in barcode:
            if self._reports:
                for br in self._reports[-1].barcodes:
                    if not br.is_fallback:
                        barcode = br.data
                        break
            if not barcode:
                messagebox.showwarning("提示", "请输入条码或先执行识别")
                return

        if action == "inbound":
            item = self.inventory_mgr.scan_inbound(barcode, operator="GUI用户")
            self._set_status(f"入库: {barcode} → {item.location} (库存:{item.quantity})")
        elif action == "outbound":
            item = self.inventory_mgr.scan_outbound(barcode, operator="GUI用户")
            self._set_status(f"出库: {barcode} → 剩余:{item.quantity}" if item else f"出库失败: {barcode}")
        elif action == "query":
            item = self.inventory_mgr.get_inventory(barcode)
            msg = (f"条码: {barcode}\n商品: {item.item_name}\n数量: {item.quantity}\n"
                   f"库位: {item.location}\n最后扫描: {item.last_scan_time}") if item else f"{barcode} 不在库存中"
            messagebox.showinfo("库存查询", msg)
        self._refresh_inventory_tree()

    def _refresh_inventory_tree(self):
        for item in self._inv_tree.get_children():
            self._inv_tree.delete(item)
        for item in self.inventory_mgr.get_all_inventory().values():
            self._inv_tree.insert("", "end", values=(
                item.barcode, item.item_name, item.quantity, item.location, item.last_scan_time[:19]
            ))

    def _generate_sorting(self):
        if not self._reports:
            messagebox.showwarning("提示", "请先执行识别")
            return
        all_barcodes = [br for r in self._reports for br in r.barcodes if not br.is_fallback]
        if not all_barcodes:
            return
        instructions = SortingPathGenerator.generate(all_barcodes)
        for item in self._sort_tree.get_children():
            self._sort_tree.delete(item)
        for inst in instructions:
            self._sort_tree.insert("", "end", values=(
                inst.barcode, inst.destination, inst.priority, inst.item_type
            ))
        self._set_status(f"已生成 {len(instructions)} 条分拣指令")

    def _export_inventory(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if path:
            self.inventory_mgr.export_inventory_csv(path)
            self._set_status(f"库存已导出: {os.path.basename(path)}")

    def _export_sorting(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if path:
            all_barcodes = [br for r in self._reports for br in r.barcodes if not br.is_fallback]
            SortingPathGenerator.export_csv(SortingPathGenerator.generate(all_barcodes), path)
            self._set_status(f"分拣指令已导出: {os.path.basename(path)}")

    # ================================================================
    # 保存
    # ================================================================
    def save_results(self):
        if self.result_image is None:
            messagebox.showwarning("提示", "无结果可保存")
            return
        path = filedialog.asksaveasfilename(defaultextension=".jpg",
                                            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")])
        if path:
            cv2.imwrite(path, self.result_image)
            if self._reports:
                jp = os.path.splitext(path)[0] + "_results.json"
                with open(jp, "w", encoding="utf-8") as f:
                    json.dump([{
                        "data": br.data, "format": br.format.value,
                        "confidence": br.confidence, "bbox": br.bbox,
                    } for br in self._reports[-1].barcodes if not br.is_fallback],
                        f, ensure_ascii=False, indent=2)
            self._set_status(f"已保存: {os.path.basename(path)}")

    # ================================================================
    # 导航
    # ================================================================
    def _show_tab_capture(self): self._notebook.select(0)
    def _show_tab_data(self): self._notebook.select(1); self._update_data_tab()
    def _show_tab_business(self): self._notebook.select(2); self._refresh_inventory_tree()
    def _show_tab_roboflow(self): self._notebook.select(3)
    def _show_tab_training(self): self._notebook.select(4); self._train_refresh_versions()
    def _show_tab_settings(self): self._notebook.select(5)

    # ================================================================
    # 快捷键
    # ================================================================
    def _bind_shortcuts(self):
        for key, cmd in [
            ("<Control-o>", self.select_image),
            ("<Control-d>", self.run_recognition),
            ("<Control-s>", self.save_results),
            ("<Control-Right>", self.next_image),
            ("<Control-Left>", self.prev_image),
            ("<space>", self._cam_capture),
        ]:
            self.root.bind(key, lambda e, c=cmd: c())

    def _set_status(self, msg):
        self._status_var.set(msg)

    def _on_close(self):
        self._batch_running = False
        self._camera_running = False
        if self._cap:
            self._cap.release()
        if self._fullscreen_win:
            try: self._fullscreen_win.close()
            except: pass
        self.root.destroy()


# ===================================================================
# 入口
# ===================================================================
def main():
    root = tk.Tk()
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    BarcodeSystem(root)
    root.mainloop()


if __name__ == "__main__":
    main()
