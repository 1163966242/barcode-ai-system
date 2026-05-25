# core/enhancement_pipeline.py
# 工业级多损伤协同增强管线
# 创新点：质量评估 → 自适应决策 → 协同增强 三阶处理框架
# 支持：污损修复 / 几何矫正(≤60°倾斜) / 光照均衡 / 多码分离

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
from enum import Enum


# ============================================================================
# 损伤类型定义
# ============================================================================
class DamageType(Enum):
    CLEAN = "clean"
    STAIN = "stain"            # 污损
    SKEW = "skew"              # 倾斜
    GLARE = "glare"            # 强光反光
    SHADOW = "shadow"          # 阴影
    BLUR = "blur"              # 模糊
    OVERLAP = "overlap"        # 多码重叠
    LOW_CONTRAST = "low_contrast"  # 低对比度


@dataclass
class QualityReport:
    """图像质量评估报告"""
    sharpness_score: float = 0.0       # 清晰度 0-100
    brightness_mean: float = 0.0       # 平均亮度
    contrast_std: float = 0.0          # 对比度标准差
    skew_angle: float = 0.0            # 倾斜角度(度)
    noise_level: float = 0.0           # 噪声水平
    has_stain: bool = False            # 是否有污损
    has_glare: bool = False            # 是否有反光
    has_shadow: bool = False           # 是否有阴影
    overall_score: int = 0             # 综合质量 0-100
    damages: List[DamageType] = field(default_factory=list)


@dataclass
class EnhancementResult:
    """增强处理结果"""
    enhanced_image: np.ndarray = None
    original_quality: QualityReport = None
    enhanced_quality: QualityReport = None
    applied_steps: List[str] = field(default_factory=list)
    processing_time_ms: float = 0.0


# ============================================================================
# 阶段1: 图像质量评估
# ============================================================================
class QualityAssessor:
    """图像质量评估器 — 量化损伤类型和程度"""

    @staticmethod
    def assess(image_bgr) -> QualityReport:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        h, w = gray.shape

        report = QualityReport()

        # 清晰度 (Laplacian方差)
        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        report.sharpness_score = min(100, lap_var / 3)

        # 亮度
        report.brightness_mean = float(np.mean(hsv[:, :, 2]))

        # 对比度
        report.contrast_std = float(gray.std())

        # 倾斜角度估算 (Hough线检测)
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=100)
        angles = []
        if lines is not None:
            for line in lines[:20]:
                rho, theta = line[0]
                angle = np.degrees(theta) - 90
                angle = angle % 180
                if angle > 90:
                    angle -= 180
                if abs(angle) < 60:
                    angles.append(angle)
        report.skew_angle = float(np.median(angles)) if angles else 0.0

        # 噪声估计
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        report.noise_level = float(np.mean(np.abs(gray.astype(np.float32) - blurred.astype(np.float32))))

        # 损伤检测
        report.damages = []

        # 模糊检测
        if report.sharpness_score < 30:
            report.damages.append(DamageType.BLUR)

        # 倾斜检测
        if abs(report.skew_angle) > 5:
            report.damages.append(DamageType.SKEW)

        # 光照问题
        if report.brightness_mean > 200:
            report.damages.append(DamageType.GLARE)
        elif report.brightness_mean < 50:
            report.damages.append(DamageType.SHADOW)

        # 低对比度
        if report.contrast_std < 25:
            report.damages.append(DamageType.LOW_CONTRAST)

        # 噪声 → 可能污损
        if report.noise_level > 15:
            report.has_stain = True
            report.damages.append(DamageType.STAIN)

        # 综合评分
        score = 100
        if DamageType.BLUR in report.damages:
            score -= 30
        if DamageType.SKEW in report.damages:
            score -= 20
        if DamageType.GLARE in report.damages or DamageType.SHADOW in report.damages:
            score -= 20
        if DamageType.LOW_CONTRAST in report.damages:
            score -= 15
        if DamageType.STAIN in report.damages:
            score -= 15
        report.overall_score = max(0, score)

        return report


# ============================================================================
# 阶段2: 自适应决策 — 匹配最优增强策略
# ============================================================================
class AdaptiveDecisionEngine:
    """根据损伤类型动态匹配增强策略序列"""

    STRATEGIES = {
        DamageType.STAIN: [
            ("denoise_bilateral", "双边滤波去噪"),
            ("denoise_nl_means", "非局部均值去噪"),
        ],
        DamageType.SKEW: [
            ("deskew_hough", "Hough矫正"),
            ("deskew_min_area_rect", "最小外接矩形矫正"),
        ],
        DamageType.GLARE: [
            ("retinex_msrcr", "多尺度Retinex均衡"),
            ("gamma_correct", "Gamma校正"),
        ],
        DamageType.SHADOW: [
            ("clahe", "限制对比度自适应直方图均衡"),
            ("retinex_msrcr", "多尺度Retinex均衡"),
        ],
        DamageType.BLUR: [
            ("sharpen_unsharp_mask", "USM锐化"),
            ("sharpen_laplacian", "Laplacian锐化"),
        ],
        DamageType.LOW_CONTRAST: [
            ("clahe", "CLAHE增强"),
            ("histogram_eq", "直方图均衡化"),
        ],
        DamageType.OVERLAP: [
            ("morphology_erode", "形态学腐蚀分离"),
            ("distance_transform", "距离变换分离"),
        ],
    }

    @classmethod
    def decide(cls, quality: QualityReport) -> List[Tuple[str, str]]:
        """返回 (technique_key, description) 列表"""
        steps = []
        # 按处理优先级排序: 去噪→矫正→光照→增强
        priority = [DamageType.STAIN, DamageType.OVERLAP, DamageType.SKEW,
                     DamageType.GLARE, DamageType.SHADOW, DamageType.BLUR, DamageType.LOW_CONTRAST]

        for damage in priority:
            if damage in quality.damages:
                strategies = cls.STRATEGIES.get(damage, [])
                if strategies:
                    steps.append(strategies[0])  # 取主要策略

        # 去重
        seen = set()
        unique = []
        for s in steps:
            if s[0] not in seen:
                seen.add(s[0])
                unique.append(s)
        return unique


# ============================================================================
# 阶段3: 协同增强执行器
# ============================================================================
class EnhancementExecutor:
    """执行增强策略的具体操作"""

    @staticmethod
    def denoise_bilateral(img, d=9, sigma_color=75, sigma_space=75):
        return cv2.bilateralFilter(img, d, sigma_color, sigma_space)

    @staticmethod
    def denoise_nl_means(img, h=10, template_window=7, search_window=21):
        return cv2.fastNlMeansDenoisingColored(img, None, h, h, template_window, search_window)

    @staticmethod
    def deskew_hough(img):
        """基于Hough变换的倾斜矫正"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=100)
        if lines is None:
            return img
        angles = []
        for line in lines:
            rho, theta = line[0]
            angle = np.degrees(theta) - 90
            angle = angle % 180
            if angle > 90:
                angle -= 180
            if abs(angle) < 45:
                angles.append(angle)
        if not angles:
            return img
        angle = np.median(angles)
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    @staticmethod
    def deskew_min_area_rect(img):
        """最小外接矩形矫正"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return img
        largest = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(largest)
        angle = rect[2]
        if angle < -45:
            angle += 90
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    @staticmethod
    def clahe(img, clip_limit=2.0, tile_grid_size=(8, 8)):
        """CLAHE 自适应直方图均衡"""
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    @staticmethod
    def retinex_msrcr(img, sigma_list=(15, 80, 250)):
        """多尺度Retinex色彩恢复 (MSRCR)"""
        img_float = img.astype(np.float32) / 255.0
        retinex = np.zeros_like(img_float)
        for sigma in sigma_list:
            blur = cv2.GaussianBlur(img_float, (0, 0), sigma)
            retinex += np.log10(img_float + 1e-6) - np.log10(blur + 1e-6)
        retinex /= len(sigma_list)
        # 色彩恢复
        for c in range(3):
            retinex[:, :, c] = retinex[:, :, c] * np.log10(125.0 * img_float[:, :, c] + 1e-6)
        retinex = (retinex - retinex.min()) / (retinex.max() - retinex.min() + 1e-6) * 255
        return retinex.astype(np.uint8)

    @staticmethod
    def sharpen_unsharp_mask(img, sigma=1.0, amount=1.5):
        """USM锐化"""
        blur = cv2.GaussianBlur(img, (0, 0), sigma)
        sharp = cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)
        return sharp

    @staticmethod
    def sharpen_laplacian(img):
        """Laplacian锐化"""
        kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        return cv2.filter2D(img, -1, kernel)

    @staticmethod
    def gamma_correct(img, gamma=1.2):
        """Gamma校正"""
        table = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)]).astype(np.uint8)
        return cv2.LUT(img, table)

    @staticmethod
    def histogram_eq(img):
        """直方图均衡化 (转YUV处理亮度通道)"""
        yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
        yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)


# ============================================================================
# 主增强管线
# ============================================================================
class EnhancementPipeline:
    """多损伤协同增强管线 — 对外统一入口"""

    TECHNIQUE_MAP = {
        "denoise_bilateral": EnhancementExecutor.denoise_bilateral,
        "denoise_nl_means": EnhancementExecutor.denoise_nl_means,
        "deskew_hough": EnhancementExecutor.deskew_hough,
        "deskew_min_area_rect": EnhancementExecutor.deskew_min_area_rect,
        "clahe": EnhancementExecutor.clahe,
        "retinex_msrcr": EnhancementExecutor.retinex_msrcr,
        "sharpen_unsharp_mask": EnhancementExecutor.sharpen_unsharp_mask,
        "sharpen_laplacian": EnhancementExecutor.sharpen_laplacian,
        "gamma_correct": EnhancementExecutor.gamma_correct,
        "histogram_eq": EnhancementExecutor.histogram_eq,
    }

    @classmethod
    def enhance(cls, image_bgr, enabled_steps=None) -> EnhancementResult:
        """
        对输入图像执行自适应增强管线

        参数:
            image_bgr: BGR格式图像
            enabled_steps: 可选，手动指定要执行的增强步骤列表
                          如果为 None，则自动评估并决策

        返回:
            EnhancementResult 包含增强后图像和处理信息
        """
        import time
        t0 = time.time()

        result = EnhancementResult()
        result.original_quality = QualityAssessor.assess(image_bgr)

        enhanced = image_bgr.copy()

        if enabled_steps is None:
            # 自动决策
            steps = AdaptiveDecisionEngine.decide(result.original_quality)
        else:
            steps = [(s, s) for s in enabled_steps if s in cls.TECHNIQUE_MAP]

        for tech_key, desc in steps:
            try:
                if tech_key in cls.TECHNIQUE_MAP:
                    enhanced = cls.TECHNIQUE_MAP[tech_key](enhanced)
                    result.applied_steps.append(desc)
            except Exception:
                continue

        result.enhanced_image = enhanced
        result.enhanced_quality = QualityAssessor.assess(enhanced)
        result.processing_time_ms = (time.time() - t0) * 1000

        return result

    @classmethod
    def quick_enhance(cls, image_bgr):
        """快速增强 — 仅CLAHE + USM锐化（轻量级）"""
        img = EnhancementExecutor.clahe(image_bgr)
        img = EnhancementExecutor.sharpen_unsharp_mask(img)
        return img

    @classmethod
    def full_enhance(cls, image_bgr):
        """全面增强 — 去噪→矫正→光照均衡→锐化"""
        img = EnhancementExecutor.denoise_bilateral(image_bgr)
        img = EnhancementExecutor.deskew_hough(img)
        img = EnhancementExecutor.clahe(img)
        img = EnhancementExecutor.sharpen_unsharp_mask(img)
        return img
