# core/recognition_engine.py
# 工业级统一识别引擎
# 整合：YOLO检测 + 增强预处理 + 多策略解码 + 性能度量

import os
import cv2
import time
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple
from enum import Enum

from .barcode_decoder import decode_barcodes, _decode_roi_with_preprocessing
from .enhancement_pipeline import EnhancementPipeline


class BarcodeFormat(Enum):
    EAN13 = "EAN-13"
    EAN8 = "EAN-8"
    UPC_A = "UPC-A"
    CODE128 = "CODE-128"
    CODE39 = "CODE-39"
    QRCODE = "QR Code"
    PDF417 = "PDF417"
    DATAMATRIX = "Data Matrix"
    UNKNOWN = "Unknown"


@dataclass
class BarcodeResult:
    """单条识别结果"""
    data: str                        # 条码内容
    format: BarcodeFormat            # 条码类型
    confidence: float                # 置信度 0-1
    bbox: List[int]                  # [x1, y1, x2, y2]
    is_fallback: bool = False        # 是否兜底解码
    decode_method: str = ""          # 解码方法名称


@dataclass
class RecognitionReport:
    """单次识别完整报告"""
    image_path: str = ""
    barcodes: List[BarcodeResult] = field(default_factory=list)
    total_time_ms: float = 0.0
    detection_time_ms: float = 0.0
    decode_time_ms: float = 0.0
    enhancement_applied: bool = False
    enhancement_steps: List[str] = field(default_factory=list)
    quality_before: int = 0
    quality_after: int = 0
    success: bool = False
    error_message: str = ""


class RecognitionEngine:
    """
    统一识别引擎 — 工业级条码识别核心
    使用：engine = RecognitionEngine(model); report = engine.recognize(image_path)
    """

    def __init__(self, yolo_model=None, enable_enhancement=True, conf_threshold=0.25):
        self.model = yolo_model
        self.enable_enhancement = enable_enhancement
        self.conf_threshold = conf_threshold
        self._metrics: List[RecognitionReport] = []

    # ------------------------------------------------------------------
    # 主识别接口
    # ------------------------------------------------------------------
    def recognize(self, source) -> RecognitionReport:
        """
        识别条码 — 支持文件路径、numpy数组(BGR)、PIL Image

        返回 RecognitionReport
        """
        report = RecognitionReport()
        t_total = time.time()

        try:
            # 1. 加载图像
            if isinstance(source, str):
                report.image_path = source
                img_bgr = cv2.imread(source)
                if img_bgr is None:
                    raise ValueError(f"无法读取: {source}")
            elif isinstance(source, np.ndarray):
                img_bgr = source
            else:
                img_bgr = np.array(source)
                if img_bgr.shape[2] == 4:
                    img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_RGBA2BGR)

            # 2. 质量评估 + 自适应增强
            if self.enable_enhancement:
                enhance_result = EnhancementPipeline.enhance(img_bgr)
                report.enhancement_applied = True
                report.enhancement_steps = enhance_result.applied_steps
                report.quality_before = enhance_result.original_quality.overall_score
                report.quality_after = enhance_result.enhanced_quality.overall_score
                img_processed = enhance_result.enhanced_image
            else:
                img_processed = img_bgr

            # 3. YOLO检测
            t_detect = time.time()
            yolo_bboxes = []
            if self.model is not None:
                results = self.model(img_processed, conf=self.conf_threshold, verbose=False)
                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    if cls_id == 0:  # barcode class
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        yolo_bboxes.append([x1, y1, x2, y2, conf])
            report.detection_time_ms = (time.time() - t_detect) * 1000

            # 4. 多策略解码（ROI外扩 + 全图兜底）
            t_decode = time.time()
            bbox_list = [b[:4] for b in yolo_bboxes] if yolo_bboxes else None
            _, decode_results = decode_barcodes(img_processed, yolo_bboxes=bbox_list, draw_result=False)
            report.decode_time_ms = (time.time() - t_decode) * 1000

            # 5. 组装结果
            decoded_data = set()
            for data, btype, rect, conf in decode_results:
                decoded_data.add(data)
                fmt = self._classify_format(data, btype)
                report.barcodes.append(BarcodeResult(
                    data=data,
                    format=fmt,
                    confidence=conf,
                    bbox=[rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3]],
                    decode_method=btype,
                ))

            # 补充YOLO检测到但未解码成功的（降低固有权重）
            for x1, y1, x2, y2, conf in yolo_bboxes:
                if conf >= 0.5:  # 只报告高置信度的未解码区域
                    report.barcodes.append(BarcodeResult(
                        data=f"(未解码区域) {conf:.0%}",
                        format=BarcodeFormat.UNKNOWN,
                        confidence=conf,
                        bbox=[x1, y1, x2, y2],
                        is_fallback=True,
                    ))

            report.success = any(not r.is_fallback for r in report.barcodes)
            if not report.success and not report.barcodes:
                report.error_message = "未检测到任何条码"

        except Exception as e:
            report.error_message = str(e)

        report.total_time_ms = (time.time() - t_total) * 1000
        self._metrics.append(report)
        return report

    # ------------------------------------------------------------------
    # 批量识别 (可用于文件夹批量处理)
    # ------------------------------------------------------------------
    def recognize_batch(self, image_paths: List[str], progress_callback=None) -> List[RecognitionReport]:
        reports = []
        total = len(image_paths)
        for i, path in enumerate(image_paths):
            report = self.recognize(path)
            reports.append(report)
            if progress_callback:
                progress_callback(i + 1, total, os.path.basename(path))
        return reports

    # ------------------------------------------------------------------
    # 性能统计
    # ------------------------------------------------------------------
    def get_statistics(self) -> Dict:
        if not self._metrics:
            return {}
        success = [r for r in self._metrics if r.success]
        times = [r.total_time_ms for r in self._metrics]
        barcode_counts = [len([b for b in r.barcodes if not b.is_fallback]) for r in self._metrics]

        return {
            "total_processed": len(self._metrics),
            "success_rate": f"{len(success) / len(self._metrics):.1%}",
            "avg_time_ms": f"{np.mean(times):.1f}",
            "max_time_ms": f"{max(times):.1f}",
            "min_time_ms": f"{min(times):.1f}",
            "total_barcodes": sum(barcode_counts),
            "avg_barcodes_per_image": f"{np.mean(barcode_counts):.1f}",
        }

    def reset_metrics(self):
        self._metrics.clear()

    # ------------------------------------------------------------------
    # 条码类型分类
    # ------------------------------------------------------------------
    @staticmethod
    def _classify_format(data, detected_type):
        type_map = {
            "EAN13": BarcodeFormat.EAN13, "EAN8": BarcodeFormat.EAN8,
            "UPC-A": BarcodeFormat.UPC_A, "CODE128": BarcodeFormat.CODE128,
            "CODE39": BarcodeFormat.CODE39, "QRCODE": BarcodeFormat.QRCODE,
            "PDF417": BarcodeFormat.PDF417, "DATAMATRIX": BarcodeFormat.DATAMATRIX,
        }
        if detected_type.upper() in type_map:
            return type_map[detected_type.upper()]
        # 启发式分类
        if data.startswith(("http://", "https://")):
            return BarcodeFormat.QRCODE
        if len(data) == 13 and data.isdigit():
            return BarcodeFormat.EAN13
        if len(data) == 8 and data.isdigit():
            return BarcodeFormat.EAN8
        if len(data) == 12 and data.isdigit():
            return BarcodeFormat.UPC_A
        if data.isdigit() and 6 <= len(data) <= 18:
            return BarcodeFormat.CODE128
        return BarcodeFormat.UNKNOWN
