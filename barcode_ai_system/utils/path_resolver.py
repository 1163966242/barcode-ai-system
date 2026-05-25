# barcode_ai_system/utils/path_resolver.py
"""安全路径解析器"""

from pathlib import Path

# 当前文件: barcode_ai_system/utils/path_resolver.py
# _PKG = barcode_ai_system/ (Python 包根目录)
# _ROOT = 外层项目根目录
_PKG = Path(__file__).resolve().parent.parent
_ROOT = _PKG.parent


def get_project_root():
    """获取外层项目根目录（含 setup.py）"""
    return _ROOT


def get_package_root():
    """获取 Python 包根目录（含 models/, core/ 等）"""
    return _PKG


def get_resource_path(*parts):
    return _ROOT.joinpath("resources", *parts)


def get_models_path(*parts):
    """获取模型路径（优先包内 models/，回退包内 core/，再回退外层根目录）"""
    candidates = [
        _PKG / "models",
        _PKG / "core",
        _ROOT,
    ]
    for base in candidates:
        p = base.joinpath(*parts)
        if p.exists():
            return p
    return _PKG / "models" / Path(*parts)


def get_output_path(*parts):
    return _ROOT.joinpath("output", *parts)


def get_config_path(*parts):
    return _ROOT.joinpath("config", *parts)


def find_model_file(name="best.pt"):
    """智能搜索模型文件，返回第一个匹配的路径"""
    candidates = [
        _PKG / "models" / name,
        _PKG / "core" / name,
        _ROOT / name,
        _ROOT / "models" / name,
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


if __name__ == "__main__":
    print("Path Resolver 加载成功")
    print("项目根:", get_project_root())
    print("包根:", get_package_root())
    print("模型路径:", get_models_path())
    print("best.pt 找到:", find_model_file("best.pt"))
