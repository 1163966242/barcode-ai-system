# setup.py
from setuptools import setup, find_packages

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="barcode-ai-system",
    version="4.2.0",
    author="BarcodeAI Team",
    description="工业级条形码识别系统 — YOLOv8检测 + 增强解码 + Roboflow接入 + 模型训练",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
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
        "barcode_ai_system": ["models/*", "config/*"],
    },
)
