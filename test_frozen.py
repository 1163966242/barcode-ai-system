# test_frozen.py — 诊断脚本：测试 frozen 环境下所有功能
import sys, os, time
import traceback

print("=" * 50)
print("Barcode AI System — Frozen 环境诊断")
print("=" * 50)
print(f"Frozen: {getattr(sys, 'frozen', False)}")
print(f"MEIPASS: {getattr(sys, '_MEIPASS', 'N/A')}")
print(f"Executable: {sys.executable}")
print()

# 1. 路径解析
print("--- 1. 路径解析 ---")
try:
    from barcode_ai_system.utils.path_resolver import find_model_file, get_project_root, get_config_path
    print(f"  [OK] path_resolver 导入成功")
    print(f"  project_root: {get_project_root()}")
    print(f"  best.pt: {find_model_file('best.pt')}")
    print(f"  config: {get_config_path('config.json')}")
except Exception as e:
    print(f"  [FAIL] {e}")
    traceback.print_exc()

# 2. 配置管理
print()
print("--- 2. 配置管理 ---")
try:
    from barcode_ai_system.core.config_manager import load_config, CONFIG_FILE
    print(f"  [OK] config_manager 导入成功")
    print(f"  CONFIG_FILE: {CONFIG_FILE}")
    cfg = load_config()
    print(f"  Keys: {list(cfg.keys())}")
except Exception as e:
    print(f"  [FAIL] {e}")
    traceback.print_exc()

# 3. 核心导入
print()
print("--- 3. 核心模块 ---")
try:
    from barcode_ai_system import (
        RecognitionEngine, BarcodeResult, RecognitionReport, BarcodeFormat,
        enhance_image, decode_barcodes, analyze_image,
    )
    print(f"  [OK] 核心模块全部导入成功")
except Exception as e:
    print(f"  [FAIL] {e}")
    traceback.print_exc()

# 4. 识别测试（如果有 YOLO 模型）
print()
print("--- 4. 识别测试 ---")
try:
    from ultralytics import YOLO
    model_path = find_model_file("best.pt")
    if model_path and os.path.exists(str(model_path)):
        print(f"  加载模型: {model_path}")
        model = YOLO(str(model_path))
        print(f"  [OK] YOLO 模型加载成功")

        engine = RecognitionEngine(model, enable_enhancement=True)
        print(f"  [OK] RecognitionEngine 初始化成功")

        # 创建一张测试图片（纯白背景 + 黑色条码区域）
        import cv2
        import numpy as np
        test_img = np.ones((480, 640, 3), dtype=np.uint8) * 255
        cv2.rectangle(test_img, (200, 200), (440, 280), (0, 0, 0), -1)
        cv2.putText(test_img, "6901234567890", (210, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        report = engine.recognize(test_img)
        print(f"  [OK] 识别完成: {len(report.barcodes)} 个条码")
        for b in report.barcodes:
            print(f"    - 数据: {b.data}, 格式: {b.format.value}, 置信度: {b.confidence:.2%}")
        print(f"  处理时间: {report.processing_time_ms:.1f}ms")
    else:
        print(f"  [SKIP] 找不到模型文件 best.pt")
except Exception as e:
    print(f"  [FAIL] {e}")
    traceback.print_exc()

print()
print("=" * 50)
print("诊断完成")
print("=" * 50)
