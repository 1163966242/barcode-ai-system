# barcode_ai_system/core/__init__.py
# 核心模块统一接口 — 所有公开 API 从此入口导出
# ============================================================

# ---------------------------------------------------------------------------
# 识别引擎 (recognition_engine)
# ---------------------------------------------------------------------------
from .recognition_engine import (
    RecognitionEngine,
    BarcodeResult,
    RecognitionReport,
    BarcodeFormat,
)

# ---------------------------------------------------------------------------
# Roboflow 平台接入 (roboflow_connector)
# ---------------------------------------------------------------------------
from .roboflow_connector import (
    RoboflowClient,
    RoboflowConfig,
    RoboflowProject,
    RoboflowModel,
    SyncResult,
    AnnotationConverter,
    UniverseBrowser,
)

# ---------------------------------------------------------------------------
# 模型训练与版本管理 (model_trainer)
# ---------------------------------------------------------------------------
from .model_trainer import (
    ModelTrainer,
    ModelRegistry,
    TrainingConfig,
    TrainingMetrics,
    ModelVersion,
)

# ---------------------------------------------------------------------------
# 业务系统对接 (business_connector)
# ---------------------------------------------------------------------------
from .business_connector import (
    InventoryManager,
    InventoryItem,
    SortingPathGenerator,
    SortingInstruction,
    ScanRecord,
    BusinessExporter,
)

# ---------------------------------------------------------------------------
# 图像增强管线 (enhancement_pipeline)
# ---------------------------------------------------------------------------
from .enhancement_pipeline import (
    EnhancementPipeline,
    QualityAssessor,
    AdaptiveDecisionEngine,
    EnhancementExecutor,
    QualityReport,
    EnhancementResult,
    DamageType,
)

# ---------------------------------------------------------------------------
# 简易增强器 (enhancer)
# ---------------------------------------------------------------------------
from .enhancer import enhance_image

# ---------------------------------------------------------------------------
# 条码解码器 (barcode_decoder)
# ---------------------------------------------------------------------------
from .barcode_decoder import decode_barcodes, put_chinese_text, decode_simple, decode_image_file

# ---------------------------------------------------------------------------
# 条码检测器 (barcode_detector)
# ---------------------------------------------------------------------------
from .barcode_detector import recognize_barcode_single_image, detect_barcode_only

# ---------------------------------------------------------------------------
# 图像质量分析 (analyzer)
# ---------------------------------------------------------------------------
from .analyzer import analyze_image, get_exif_info

# ---------------------------------------------------------------------------
# 配置管理 (config_manager)
# ---------------------------------------------------------------------------
from .config_manager import load_config, save_config, DEFAULT_CONFIG

# ---------------------------------------------------------------------------
# 检测器 (detector)
# ---------------------------------------------------------------------------
from .detector import BarcodeDetector

# ---------------------------------------------------------------------------
# 自动标注 (annotator)
# ---------------------------------------------------------------------------
from .annotator import AutoAnnotator

# ---------------------------------------------------------------------------
# 元数据提取 (metadata_extractor)
# ---------------------------------------------------------------------------
from .metadata_extractor import extract_metadata

# ---------------------------------------------------------------------------
# 处理管线 (pipeline)
# ---------------------------------------------------------------------------
from .pipeline import process_image, batch_annotate_folder

# ---------------------------------------------------------------------------
# 路径管理 (path_manager)
# ---------------------------------------------------------------------------
from .path_manager import PathManager


# ============================================================================
# 公开 API 清单
# ============================================================================
__all__ = [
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
    # 解码器
    "decode_barcodes", "put_chinese_text", "decode_simple", "decode_image_file",
    # 条码检测器
    "recognize_barcode_single_image", "detect_barcode_only",
    # 分析器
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
