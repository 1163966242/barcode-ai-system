# config/settings.py
"""桥接模块 — 对接到 core/config_manager.py"""

import json
import os
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent
CONFIG_FILE = CONFIG_DIR / "config.json"

DEFAULT_CONFIG = {
    "detection": {
        "confidence_threshold": 0.5,
        "iou_threshold": 0.5,
        "imgsz": 640,
        "enable_auto_annotate": False,
    },
    "labels": {
        "device_model": True,
        "resolution": True,
        "exposure_time": True,
        "iso_speed": True,
        "focal_length": True,
        "capture_time": True,
        "file_size": True,
        "custom_fields": True,
    },
    "annotation": {
        "save_annotated_images": True,
        "save_annotations_json": True,
        "output_format": "yolo",
    },
}


def _merge_dict(default, user):
    for k, v in default.items():
        if k not in user:
            user[k] = v
        elif isinstance(v, dict) and isinstance(user.get(k), dict):
            user[k] = _merge_dict(v, user[k])
    return user


def _load_config():
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            config = json.load(f)
        merged = _merge_dict(DEFAULT_CONFIG.copy(), config)
        _save_config(merged)
        return merged
    else:
        _save_config(DEFAULT_CONFIG.copy())
        return DEFAULT_CONFIG.copy()


def _save_config(config):
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


_config = _load_config()


def get_config():
    return _config


def get_setting(key_path, default=None):
    """
    用点分隔路径获取配置项
    例如: get_setting('detection.confidence_threshold', 0.5)
    """
    keys = key_path.split(".")
    value = _config
    for k in keys:
        if isinstance(value, dict):
            value = value.get(k)
        else:
            return default
    return value if value is not None else default


def update_config(new_values):
    global _config
    _config = _merge_dict(_config, new_values)
    _save_config(_config)
    return _config
