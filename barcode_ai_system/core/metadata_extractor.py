# core/metadata_extractor.py
"""图像元数据提取模块"""

import os
import json
from datetime import datetime
from pathlib import Path
from PIL import Image
from PIL.ExifTags import TAGS


def extract_metadata(image_path):
    """提取图像 EXIF 元数据"""
    metadata = {
        "file_size_mb": round(os.path.getsize(image_path) / (1024 * 1024), 2),
        "capture_time": None,
        "device_model": None,
        "resolution": None,
        "exposure": None,
        "iso": None,
        "focal_length": None,
    }

    try:
        pil_img = Image.open(image_path)
        metadata["resolution"] = f"{pil_img.width}x{pil_img.height}"

        exif_data = pil_img._getexif()
        if exif_data:
            for tag_id, value in exif_data.items():
                tag = TAGS.get(tag_id, tag_id)
                if tag == "DateTime":
                    metadata["capture_time"] = value
                elif tag == "Model":
                    metadata["device_model"] = value
                elif tag == "ExposureTime":
                    metadata["exposure"] = str(value)
                elif tag == "ISOSpeedRatings":
                    metadata["iso"] = value
                elif tag == "FocalLength":
                    metadata["focal_length"] = str(value)
    except Exception:
        pass

    return metadata


def save_metadata_with_annotation(image_path, detection_result, output_dir=None):
    """保存带元数据的标注 JSON 文件"""
    if output_dir is None:
        output_dir = os.path.dirname(image_path)

    name = Path(image_path).stem
    output_path = os.path.join(output_dir, f"{name}_annotation.json")

    record = {
        "image": os.path.basename(image_path),
        "detection": detection_result,
        "metadata": extract_metadata(image_path),
        "timestamp": datetime.now().isoformat(),
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2, default=str)

    return output_path
