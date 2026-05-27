# core/config_manager.py
import json
import os
import sys

DEFAULT_CONFIG = {
    "detection": {
        "confidence_threshold": 0.5,
        "iou_threshold": 0.5,
        "enable_auto_annotate": False
    },
    "labels": {
        "device_model": True,
        "resolution": True,
        "exposure_time": True,
        "iso_speed": True,
        "focal_length": True,
        "capture_time": True,
        "file_size": True,
        "custom_fields": True
    },
    "annotation": {
        "save_annotated_images": True,
        "save_annotations_json": True,
        "output_format": "yolo"
    }
}


def _get_config_file():
    """获取配置文件路径，兼容 PyInstaller frozen 模式"""
    if getattr(sys, 'frozen', False):
        base = sys._MEIPASS
        candidates = [
            os.path.join(base, "barcode_ai_system", "config", "config.json"),
            os.path.join(base, "config", "config.json"),
        ]
        for p in candidates:
            if os.path.exists(p):
                return p
        return candidates[0]
    return os.path.join(os.path.dirname(__file__), "..", "config", "config.json")


CONFIG_FILE = _get_config_file()

def load_config():
    """加载配置，若不存在则创建默认配置"""
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            config = json.load(f)
        # 合并新字段（防止旧版本缺少新配置项）
        merged = merge_dict(DEFAULT_CONFIG, config)
        save_config(merged)
        return merged
    else:
        save_config(DEFAULT_CONFIG)
        return DEFAULT_CONFIG

def save_config(config):
    """保存配置到文件"""
    with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=4)

def merge_dict(default, user):
    """递归合并字典，保留用户设置，补充缺失项"""
    for k, v in default.items():
        if k not in user:
            user[k] = v
        elif isinstance(v, dict) and isinstance(user[k], dict):
            user[k] = merge_dict(v, user[k])
    return user

# 全局配置实例
current_config = load_config()

def get_config():
    """获取当前配置"""
    return current_config

def update_config(new_values):
    """更新配置并保存"""
    global current_config
    current_config = merge_dict(current_config, new_values)
    save_config(current_config)
    return current_config