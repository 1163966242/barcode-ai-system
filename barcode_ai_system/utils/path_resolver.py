# barcode_ai_system/utils/path_resolver.py
"""安全路径解析器 — 兼容源码运行与 PyInstaller frozen 模式"""

import sys
from pathlib import Path


def _is_frozen():
    return getattr(sys, 'frozen', False)


def _get_base():
    """
    获取资源根目录。
    - frozen 模式: sys._MEIPASS (即 _internal 目录)
    - 源码模式: 当前文件向上两级 (barcode_ai_system 包目录)
    """
    if _is_frozen():
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent


def _get_project_root():
    """
    获取外层项目根目录。
    - frozen 模式: _MEIPASS 就是 _internal，里面直接放了项目级文件
    - 源码模式: 包目录再向上一级
    """
    if _is_frozen():
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent.parent


def get_project_root():
    """获取项目根目录"""
    return _get_project_root()


def get_package_root():
    """获取 barcode_ai_system 包根目录"""
    base = Path(sys._MEIPASS) if _is_frozen() else Path(__file__).resolve().parent.parent
    pkg = base / "barcode_ai_system"
    if pkg.exists():
        return pkg
    return base


def get_resource_path(*parts):
    return _get_base().joinpath("resources", *parts)


def get_models_path(*parts):
    """获取模型路径（frozen 下从 _internal 直接或 barcode_ai_system/core 查找）"""
    base = _get_base()
    candidates = [
        base / "barcode_ai_system" / "models",
        base / "barcode_ai_system" / "core",
        base,
    ]
    for cand in candidates:
        p = cand.joinpath(*parts)
        if p.exists():
            return p
    return base / "barcode_ai_system" / "models" / Path(*parts)


def get_output_path(*parts):
    return _get_project_root().joinpath("output", *parts)


def get_config_path(*parts):
    """获取配置路径"""
    base = _get_base()
    candidates = [
        base / "barcode_ai_system" / "config",
        base / "config",
    ]
    for cand in candidates:
        p = cand.joinpath(*parts)
        if p.exists():
            return p
    return base / "barcode_ai_system" / "config" / Path(*parts)


def find_model_file(name="best.pt"):
    """智能搜索模型文件，返回第一个匹配的路径"""
    base = _get_base()
    candidates = [
        base / "barcode_ai_system" / "models" / name,
        base / "barcode_ai_system" / "core" / name,
        base / name,
        base / "models" / name,
    ]
    for p in candidates:
        if p.exists():
            return p
    return None

