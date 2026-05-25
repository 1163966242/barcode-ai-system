# barcode_ai_system/core/detector.py
"""条形码检测器 — YOLOv8 检测 + 增强解码"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional, Dict, Any
from ultralytics import YOLO

from ..utils.path_resolver import find_model_file
from ..config.settings import get_config
from .barcode_decoder import _decode_roi_with_preprocessing


class BarcodeDetector:
    """条形码检测器"""

    def __init__(self, model_path=None):
        self.model = None
        self.config = get_config()
        self._load_model(model_path)

    def _load_model(self, model_path=None):
        if model_path is None:
            model_path = find_model_file("best.pt")
        if model_path is None or not Path(model_path).exists():
            raise FileNotFoundError(
                "模型文件 best.pt 未找到。请将模型文件放在以下任一位置:\n"
                "  - barcode_ai_system/models/best.pt\n"
                "  - barcode_ai_system/core/best.pt\n"
                "  - 项目根目录/yolov8n.pt"
            )
        try:
            self.model = YOLO(str(model_path))
            print(f"[INFO] 模型加载成功: {model_path}")
        except Exception as e:
            raise RuntimeError(f"模型加载失败: {e}")

    def detect_single_image(self, image_path: str) -> Tuple[bool, str, bool, Optional[List[int]], float]:
        try:
            conf_thresh = self.config.get('detection', {}).get('confidence_threshold', 0.5)
            iou_thresh = self.config.get('detection', {}).get('iou_threshold', 0.5)
            imgsz = self.config.get('detection', {}).get('imgsz', 640)

            img_cv = cv2.imread(image_path)
            if img_cv is None:
                return False, "无法读取图像", True, None, 0.0

            results = self.model(img_cv, conf=conf_thresh, iou=iou_thresh, imgsz=imgsz, verbose=False)

            boxes = results[0].boxes
            best_box = None
            best_conf = 0.0

            for box in boxes:
                cls_id = int(box.cls.item())
                if cls_id == 0:
                    conf = float(box.conf.item())
                    if conf > best_conf:
                        best_conf = conf
                        xyxy = box.xyxy[0].cpu().numpy()
                        best_box = [int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])]

            # 使用增强解码器解码 ROI
            if best_box:
                x1, y1, x2, y2 = best_box
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(img_cv.shape[1], x2), min(img_cv.shape[0], y2)
                if x2 > x1 and y2 > y1:
                    roi = img_cv[y1:y2, x1:x2]
                    decoded = _decode_roi_with_preprocessing(roi)
                    if decoded:
                        return True, decoded, False, best_box, best_conf
                    return False, f"检测到条形码但无法解码 (置信度: {best_conf:.2f})", False, best_box, best_conf

            # 全局解码备选
            from .barcode_decoder import decode_simple
            fallback = decode_simple(img_cv)
            if fallback:
                return True, fallback[0]["data"], True, None, 0.0

            return False, "未检测到条形码", True, None, 0.0

        except Exception as e:
            return False, f"检测失败: {e}", True, None, 0.0

    def batch_detect(self, image_paths: List[str]) -> List[Dict[str, Any]]:
        results = []
        for img_path in image_paths:
            success, result, is_fallback, bbox, conf = self.detect_single_image(img_path)
            results.append({
                'image_path': img_path,
                'success': success,
                'result': result,
                'is_fallback': is_fallback,
                'bbox': bbox,
                'confidence': conf,
            })
        return results


detector = BarcodeDetector()


def get_detector() -> BarcodeDetector:
    return detector


__all__ = ['BarcodeDetector', 'detector', 'get_detector']
