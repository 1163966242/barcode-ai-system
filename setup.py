# setup.py — Barcode AI System 安装配置
# pip install -e .          开发模式安装
# pip install .             正式安装
# python setup.py sdist     源码分发包
# ============================================================

from setuptools import setup, find_packages

# 读取依赖（跳过注释和空行）
with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [
        line.strip() for line in fh
        if line.strip() and not line.startswith("#")
    ]

setup(
    name="barcode-ai-system",
    version="4.2.0",
    author="BarcodeAI Team",
    description="工业级条形码识别系统 — YOLOv8检测 + 增强解码 + Roboflow接入 + 模型训练",
    long_description=open("README.md", "r", encoding="utf-8").read() if __import__("os").path.exists("README.md") else "",
    long_description_content_type="text/markdown",
    packages=find_packages(),
    py_modules=["barcode_gui", "cli"],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Manufacturing",
        "License :: OSI Approved :: MIT License",
        "Operating System :: Microsoft :: Windows",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "barcode-cli=cli:main",
            "barcode-gui=scripts.run_gui:main",
        ],
    },
    include_package_data=True,
    package_data={
        "barcode_ai_system": [
            "models/*.pt",
            "config/*.json",
        ],
    },
    # 额外数据文件
    data_files=[
        ("", ["requirements.txt", "yolov8n.pt"]),
    ],
)
