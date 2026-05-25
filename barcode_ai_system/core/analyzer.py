# core/analyzer.py
# 完整版自动标注分析模块
# 功能：
# 1. 分辨率检测
# 2. 清晰度检测
# 3. 曝光检测
# 4. 对比度检测
# 5. 噪声估计
# 6. EXIF元数据读取
# 7. 综合质量评分
# 8. usable数据筛选标签

import cv2
import numpy as np
from PIL import Image
from PIL.ExifTags import TAGS


# =============================
# EXIF读取
# =============================
def get_exif_info(path):
    try:
        img = Image.open(path)
        exif_data = img._getexif()

        info = {}

        if exif_data:
            for tag, value in exif_data.items():
                tag_name = TAGS.get(tag, tag)
                info[tag_name] = value

        return {
            "camera_brand": str(info.get("Make", "unknown")),
            "camera_model": str(info.get("Model", "unknown")),
            "iso": str(info.get("ISOSpeedRatings", "unknown")),
            "shutter": str(info.get("ExposureTime", "unknown")),
            "aperture": str(info.get("FNumber", "unknown")),
            "focal_length": str(info.get("FocalLength", "unknown"))
        }

    except:
        return {
            "camera_brand": "unknown",
            "camera_model": "unknown",
            "iso": "unknown",
            "shutter": "unknown",
            "aperture": "unknown",
            "focal_length": "unknown"
        }


# =============================
# 主分析函数
# =============================
def analyze_image(path):
    # 读取图像
    img = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # PIL读取尺寸
    pil_img = Image.open(path)
    width, height = pil_img.size

    # =============================
    # 1. 分辨率
    # =============================
    if max(width, height) >= 3000:
        resolution = "high"
    elif max(width, height) >= 1920:
        resolution = "medium"
    else:
        resolution = "low"

    # =============================
    # 2. 清晰度（Laplacian）
    # =============================
    sharp_value = cv2.Laplacian(gray, cv2.CV_64F).var()

    if sharp_value < 80:
        sharpness = "blurry"
    elif sharp_value < 200:
        sharpness = "normal"
    else:
        sharpness = "sharp"

    # =============================
    # 3. 曝光检测
    # =============================
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    brightness = np.mean(hsv[:, :, 2])

    if brightness < 60:
        exposure = "underexposed"
    elif brightness > 190:
        exposure = "overexposed"
    else:
        exposure = "normal"

    # =============================
    # 4. 对比度
    # =============================
    contrast_value = gray.std()

    if contrast_value < 30:
        contrast = "low"
    elif contrast_value < 60:
        contrast = "normal"
    else:
        contrast = "high"

    # =============================
    # 5. 噪声估计
    # =============================
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    noise_value = np.mean(np.abs(gray - blur))

    if noise_value < 5:
        noise = "low"
    elif noise_value < 15:
        noise = "normal"
    else:
        noise = "high"

    # =============================
    # 6. EXIF读取
    # =============================
    exif = get_exif_info(path)

    # =============================
    # 7. 综合质量评分（0~100）
    # =============================
    score = 100

    # 清晰度扣分
    if sharpness == "blurry":
        score -= 30
    elif sharpness == "normal":
        score -= 10

    # 曝光扣分
    if exposure != "normal":
        score -= 20

    # 对比度扣分
    if contrast == "low":
        score -= 15

    # 噪声扣分
    if noise == "high":
        score -= 15

    score = max(score, 0)

    # =============================
    # 8. 质量等级
    # =============================
    if score >= 80:
        quality = "high"
    elif score >= 60:
        quality = "medium"
    else:
        quality = "low"

    # =============================
    # 9. usable标签
    # =============================
    usable = "yes" if score >= 60 else "no"

    # =============================
    # 输出结果
    # =============================
    result = {
        "resolution": f"{width}x{height}",
        "resolution_level": resolution,

        "sharpness": sharpness,
        "sharp_value": round(sharp_value, 2),

        "exposure": exposure,
        "brightness": round(float(brightness), 2),

        "contrast": contrast,
        "contrast_value": round(float(contrast_value), 2),

        "noise": noise,
        "noise_value": round(float(noise_value), 2),

        "quality_score": score,
        "quality": quality,
        "usable": usable,

        **exif
    }

    return result