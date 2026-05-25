# core/barcode_detector.py
"""条码检测器（pipeline 使用）— YOLOv8 定位 + 增强预处理解码"""

import os
import cv2
import numpy as np
from ultralytics import YOLO
from .barcode_decoder import _decode_roi_with_preprocessing, decode_simple
from ..utils.path_resolver import find_model_file

_model = None


def _load_model():
    global _model
    if _model is None:
        model_path = find_model_file("best.pt")
        if model_path is None:
            raise FileNotFoundError(
                "模型文件 best.pt 未找到。请放在: models/best.pt, core/best.pt 或项目根目录"
            )
        _model = YOLO(str(model_path))
        print(f"[INFO] 已加载 YOLO 模型: {model_path}")
    return _model


def recognize_barcode_single_image(image_path, confidence_threshold=0.5):
    """返回: (success, result, is_fallback, bbox)"""
    try:
        model = _load_model()
        img_cv = cv2.imread(image_path)
        if img_cv is None:
            raise ValueError("无法读取图像")

        results = model(img_cv, conf=confidence_threshold, verbose=False)
        boxes = results[0].boxes

        bbox = None
        conf = 0.0
        for box in boxes:
            cls_id = int(box.cls.item())
            if cls_id == 0:
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf.item())
                bbox = [int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])]
                break

        # 用增强解码器解码检测区域
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            h, w = img_cv.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 > x1 and y2 > y1:
                roi = img_cv[y1:y2, x1:x2]
                decoded = _decode_roi_with_preprocessing(roi)
                if decoded:
                    return True, decoded, False, bbox

        # 检测到但解码失败
        if bbox is not None:
            return False, f"检测到条形码（置信度: {conf:.2f}），但无法解码", False, bbox

        # 全图兜底解码
        fallback = decode_simple(img_cv)
        if fallback:
            return True, fallback[0]["data"], True, None

        return False, "未检测到条形码区域", True, None

    except Exception as e:
        return False, f"处理异常: {e}", True, None


def detect_barcode_only(image_path, confidence_threshold=0.5):
    """返回检测到的边界框列表 [[x1,y1,x2,y2], ...]"""
    try:
        model = _load_model()
        img_cv = cv2.imread(image_path)
        if img_cv is None:
            return []
        results = model(img_cv, conf=confidence_threshold, verbose=False)
        bboxes = []
        for box in results[0].boxes:
            if int(box.cls.item()) == 0:
                xyxy = box.xyxy[0].cpu().numpy()
                bboxes.append([int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])])
        return bboxes
    except Exception:
        return []
