# barcode_ai_system/__init__.py
# Barcode AI System — 工业级条码识别系统
# ============================================================
# 统一入口：所有公开接口从此包直接导入
# 用法:
#   from barcode_ai_system import BarcodeAISystem
#   system = BarcodeAISystem()
#   report = system.recognize("barcode.png")
# ============================================================

import os
from typing import List, Dict, Optional

__version__ = "4.2.0"
__author__ = "BarcodeAI Team"
__description__ = "工业级条码识别系统 — YOLOv8检测 + 增强解码 + Roboflow接入 + 模型训练"

# ---------------------------------------------------------------------------
# 路径工具 (最基础，先加载)
# ---------------------------------------------------------------------------
from .utils.path_resolver import get_project_root, get_models_path, find_model_file

# ---------------------------------------------------------------------------
# 核心 API — 从 core/__init__ 统一导入
# ---------------------------------------------------------------------------
from .core import (
    # 识别引擎
    RecognitionEngine, BarcodeResult, RecognitionReport, BarcodeFormat,
    # Roboflow 平台
    RoboflowClient, RoboflowConfig, RoboflowProject, RoboflowModel,
    SyncResult, AnnotationConverter, UniverseBrowser,
    # 模型训练
    ModelTrainer, ModelRegistry, TrainingConfig, TrainingMetrics, ModelVersion,
    # 业务对接
    InventoryManager, InventoryItem, SortingPathGenerator,
    SortingInstruction, ScanRecord, BusinessExporter,
    # 增强管线
    EnhancementPipeline, QualityAssessor, AdaptiveDecisionEngine,
    EnhancementExecutor, QualityReport, EnhancementResult, DamageType,
    # 简易增强
    enhance_image,
    # 条码解码
    decode_barcodes, put_chinese_text, decode_simple, decode_image_file,
    # 条码检测器
    recognize_barcode_single_image, detect_barcode_only,
    # 图像分析
    analyze_image, get_exif_info,
    # 配置管理
    load_config, save_config, DEFAULT_CONFIG,
    # 检测与标注
    BarcodeDetector, AutoAnnotator,
    # 元数据
    extract_metadata,
    # 管线
    process_image, batch_annotate_folder,
    # 路径
    PathManager,
)


# ============================================================================
# 统一系统门面 — 一站式调用所有功能
# ============================================================================
class BarcodeAISystem:
    """
    Barcode AI System 统一门面

    封装所有子系统，提供简洁的一站式调用接口。

    用法:
        system = BarcodeAISystem(model_path="best.pt")
        system.connect_roboflow(api_key="...")

        # 单张识别
        report = system.recognize("image.png")
        for r in report.barcodes:
            print(r.data, r.format.value, f"{r.confidence:.2%}")

        # 批量识别
        reports = system.recognize_batch(["img1.png", "img2.png"])

        # 模型训练
        system.train(TrainingConfig(data_yaml="data.yaml", epochs=100))

        # 库存管理
        system.inventory.scan_inbound("6901234567890", location="A-01")

        # 导出报告
        system.export_report(reports, "output/")
    """

    def __init__(self, model_path=None, enable_enhancement=True, conf_threshold=0.25):
        """
        初始化系统

        参数:
            model_path: YOLO 模型路径，None 则自动查找 best.pt
            enable_enhancement: 是否启用图像增强
            conf_threshold: YOLO 检测置信度阈值
        """
        self._model_path = model_path
        self._conf_threshold = conf_threshold
        self._enable_enhancement = enable_enhancement

        # 懒加载的子系统
        self._engine: Optional[RecognitionEngine] = None
        self._roboflow_client: Optional[RoboflowClient] = None
        self._trainer: Optional[ModelTrainer] = None
        self._inventory: Optional[InventoryManager] = None
        self._config = None

    # ------------------------------------------------------------------
    # 属性：子系统懒加载
    # ------------------------------------------------------------------
    @property
    def engine(self) -> RecognitionEngine:
        """识别引擎（懒加载）"""
        if self._engine is None:
            self._engine = RecognitionEngine(
                yolo_model=self._load_yolo(),
                enable_enhancement=self._enable_enhancement,
                conf_threshold=self._conf_threshold,
            )
        return self._engine

    @property
    def inventory(self) -> InventoryManager:
        """库存管理器"""
        if self._inventory is None:
            self._inventory = InventoryManager()
        return self._inventory

    @property
    def trainer(self) -> ModelTrainer:
        """模型训练器"""
        if self._trainer is None:
            self._trainer = ModelTrainer()
        return self._trainer

    @property
    def config(self):
        """系统配置"""
        if self._config is None:
            self._config = load_config()
        return self._config

    # ------------------------------------------------------------------
    # 识别接口
    # ------------------------------------------------------------------
    def recognize(self, source) -> RecognitionReport:
        """
        识别单张图像中的条码

        参数:
            source: 图像路径(str)、numpy数组(BGR) 或 PIL Image

        返回:
            RecognitionReport — 包含所有识别结果
        """
        return self.engine.recognize(source)

    def recognize_batch(self, image_paths: List[str],
                        progress_callback=None) -> List[RecognitionReport]:
        """批量识别多张图像"""
        return self.engine.recognize_batch(image_paths, progress_callback)

    def get_statistics(self) -> Dict:
        """获取识别性能统计"""
        return self.engine.get_statistics()

    # ------------------------------------------------------------------
    # Roboflow 接口
    # ------------------------------------------------------------------
    def connect_roboflow(self, api_key: str) -> bool:
        """连接 Roboflow 平台"""
        self._roboflow_client = RoboflowClient(api_key)
        return self._roboflow_client.connect()

    @property
    def roboflow(self) -> Optional[RoboflowClient]:
        """Roboflow 客户端（需先调用 connect_roboflow）"""
        return self._roboflow_client

    def search_universe(self, query: str = "barcode", limit: int = 10) -> List[RoboflowModel]:
        """搜索 Roboflow Universe 模型"""
        if self._roboflow_client:
            return self._roboflow_client.search_universe(query, limit=limit)
        return UniverseBrowser.search_barcode_models(limit=limit)

    def download_dataset(self, project_name: str, version: int = 1,
                         fmt: str = "yolov8", output_dir: str = "") -> Optional[str]:
        """从 Roboflow 下载数据集"""
        if not self._roboflow_client:
            return None
        return self._roboflow_client.download_dataset(
            project_name, version=version, download_format=fmt, output_dir=output_dir
        )

    # ------------------------------------------------------------------
    # 训练接口
    # ------------------------------------------------------------------
    def train(self, config: TrainingConfig, progress_callback=None) -> Optional[ModelVersion]:
        """启动模型训练"""
        return self.trainer.train(config, progress_callback=progress_callback)

    def stop_training(self):
        """停止当前训练"""
        self.trainer.stop()

    def list_models(self) -> List[ModelVersion]:
        """列出所有已训练模型版本"""
        return self.trainer.registry.list_all()

    def get_best_model(self) -> Optional[ModelVersion]:
        """获取最佳模型"""
        return self.trainer.registry.get_best()

    # ------------------------------------------------------------------
    # 库存管理接口
    # ------------------------------------------------------------------
    def scan_inbound(self, barcode: str, location: str = "RECEIVING",
                     operator: str = "") -> InventoryItem:
        """入库扫码"""
        return self.inventory.scan_inbound(barcode, location=location, operator=operator)

    def scan_outbound(self, barcode: str, operator: str = "") -> Optional[InventoryItem]:
        """出库扫码"""
        return self.inventory.scan_outbound(barcode, operator=operator)

    def export_inventory_csv(self, path: str) -> str:
        """导出库存为 CSV"""
        return self.inventory.export_inventory_csv(path)

    # ------------------------------------------------------------------
    # 报告导出
    # ------------------------------------------------------------------
    @staticmethod
    def export_report(reports: List[RecognitionReport], output_dir: str,
                      prefix: str = "scan_report") -> tuple:
        """导出识别报告为 CSV + JSON"""
        return BusinessExporter.export_scan_report(reports, output_dir, prefix)

    @staticmethod
    def export_summary_html(reports: List[RecognitionReport], output_path: str) -> str:
        """生成可视化汇总 HTML 报告"""
        return BusinessExporter.generate_summary_html(reports, output_path)

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    def _load_yolo(self):
        """加载 YOLO 模型"""
        from ultralytics import YOLO
        model_path = self._model_path
        if model_path is None:
            try:
                model_path = find_model_file("best.pt")
            except Exception:
                pass
        if model_path and os.path.exists(str(model_path)):
            return YOLO(str(model_path))
        return None


# ============================================================================
# 公开 API 清单
# ============================================================================
__all__ = [
    # 门面
    "BarcodeAISystem",
    # 版本
    "__version__",
    # 路径
    "get_project_root", "get_models_path", "find_model_file",
    # 识别引擎
    "RecognitionEngine", "BarcodeResult", "RecognitionReport", "BarcodeFormat",
    # Roboflow
    "RoboflowClient", "RoboflowConfig", "RoboflowProject", "RoboflowModel",
    "SyncResult", "AnnotationConverter", "UniverseBrowser",
    # 模型训练
    "ModelTrainer", "ModelRegistry", "TrainingConfig", "TrainingMetrics", "ModelVersion",
    # 业务对接
    "InventoryManager", "InventoryItem", "SortingPathGenerator",
    "SortingInstruction", "ScanRecord", "BusinessExporter",
    # 增强管线
    "EnhancementPipeline", "QualityAssessor", "AdaptiveDecisionEngine",
    "EnhancementExecutor", "QualityReport", "EnhancementResult", "DamageType",
    # 简易增强
    "enhance_image",
    # 条码解码
    "decode_barcodes", "put_chinese_text", "decode_simple", "decode_image_file",
    # 条码检测器
    "recognize_barcode_single_image", "detect_barcode_only",
    # 图像分析
    "analyze_image", "get_exif_info",
    # 配置
    "load_config", "save_config", "DEFAULT_CONFIG",
    # 检测与标注
    "BarcodeDetector", "AutoAnnotator",
    # 元数据
    "extract_metadata",
    # 管线
    "process_image", "batch_annotate_folder",
    # 路径
    "PathManager",
]
