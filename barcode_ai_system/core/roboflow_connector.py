# core/roboflow_connector.py
# Roboflow 平台接入模块
# 功能: API认证 / 数据集管理 / 在线标注同步 / Universe模型搜索 / 格式转换

import os
import json
import time
import shutil
import zipfile
import tempfile
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from enum import Enum

import cv2
import numpy as np
import requests


# ============================================================================
# 配置与数据结构
# ============================================================================
@dataclass
class RoboflowConfig:
    """Roboflow 连接配置"""
    api_key: str = ""
    workspace: str = ""
    project_name: str = ""
    version: int = 1
    base_url: str = "https://api.roboflow.com"
    upload_batch_size: int = 10  # 批量上传数量


@dataclass
class RoboflowProject:
    """Roboflow 项目信息"""
    id: str = ""
    name: str = ""
    type: str = "object-detection"
    images: int = 0
    versions: List[int] = field(default_factory=list)
    created: str = ""
    updated: str = ""


@dataclass
class RoboflowModel:
    """Roboflow Universe 模型信息"""
    id: str = ""
    name: str = ""
    type: str = ""
    description: str = ""
    downloads: int = 0
    accuracy: float = 0.0
    version: int = 1


@dataclass
class SyncResult:
    """同步操作结果"""
    success: bool = True
    uploaded: int = 0
    downloaded: int = 0
    errors: List[str] = field(default_factory=list)
    message: str = ""


# ============================================================================
# Roboflow API 客户端
# ============================================================================
class RoboflowClient:
    """Roboflow REST API 客户端 — 工作区/项目管理 + 数据集上传下载 + 标注同步"""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.roboflow.com"
        self._session = requests.Session()
        self._session.params = {"api_key": api_key}
        self._connected = False
        self._workspace = ""
        self._projects_cache: Dict[str, RoboflowProject] = {}

    # ------------------------------------------------------------------
    # 连接与认证
    # ------------------------------------------------------------------
    @property
    def connected(self) -> bool:
        return self._connected

    def connect(self) -> bool:
        """验证 API Key 并连接"""
        try:
            resp = self._session.get(f"{self.base_url}/")
            if resp.status_code == 200:
                self._connected = True
                return True
            # 尝试获取工作区列表验证
            resp = self._session.get(f"{self.base_url}/workspaces")
            if resp.status_code == 200:
                data = resp.json()
                workspaces = data.get("workspaces", [])
                if workspaces:
                    self._workspace = workspaces[0].get("id", workspaces[0].get("name", ""))
                self._connected = True
                return True
            return False
        except Exception:
            return False

    def get_workspaces(self) -> List[Dict]:
        """获取工作区列表"""
        if not self._connected:
            self.connect()
        try:
            resp = self._session.get(f"{self.base_url}/workspaces")
            if resp.status_code == 200:
                return resp.json().get("workspaces", [])
        except Exception:
            pass
        return []

    # ------------------------------------------------------------------
    # 项目管理
    # ------------------------------------------------------------------
    def list_projects(self, workspace: str = "") -> Dict[str, RoboflowProject]:
        """列出工作区下的所有项目"""
        ws = workspace or self._workspace
        if not ws:
            workspaces = self.get_workspaces()
            ws = workspaces[0].get("id", workspaces[0].get("name", "")) if workspaces else ""
        if not ws:
            return {}

        try:
            resp = self._session.get(f"{self.base_url}/{ws}")
            if resp.status_code != 200:
                return {}
            data = resp.json()
            projects = {}
            for proj_data in data.get("projects", []):
                proj = RoboflowProject(
                    id=proj_data.get("id", ""),
                    name=proj_data.get("name", ""),
                    type=proj_data.get("type", "object-detection"),
                    images=proj_data.get("images", 0),
                    versions=proj_data.get("versions", []),
                    created=proj_data.get("created", ""),
                    updated=proj_data.get("updated", ""),
                )
                projects[proj.name] = proj
            self._projects_cache = projects
            return projects
        except Exception:
            return {}

    def get_project(self, project_name: str, workspace: str = "") -> Optional[RoboflowProject]:
        """获取单个项目信息"""
        ws = workspace or self._workspace
        try:
            resp = self._session.get(f"{self.base_url}/{ws}/{project_name}")
            if resp.status_code == 200:
                data = resp.json().get("project", resp.json())
                return RoboflowProject(
                    id=data.get("id", ""),
                    name=data.get("name", project_name),
                    type=data.get("type", "object-detection"),
                    images=data.get("images", 0),
                )
        except Exception:
            pass
        return None

    def create_project(self, project_name: str, project_type: str = "object-detection",
                       workspace: str = "", annotation_group: str = "") -> Optional[RoboflowProject]:
        """创建新项目"""
        ws = workspace or self._workspace
        if not ws:
            return None
        try:
            payload = {"name": project_name, "type": project_type}
            if annotation_group:
                payload["annotation"] = annotation_group
            resp = self._session.post(f"{self.base_url}/{ws}/projects", json=payload)
            if resp.status_code in (200, 201):
                data = resp.json().get("project", resp.json())
                return RoboflowProject(
                    id=data.get("id", ""),
                    name=project_name,
                    type=project_type,
                )
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------
    # 数据集上传
    # ------------------------------------------------------------------
    def upload_image(self, image_path: str, project_name: str,
                     annotation_path: str = "", split: str = "train",
                     workspace: str = "") -> bool:
        """上传单张图片（可选带标注）"""
        ws = workspace or self._workspace
        if not ws or not os.path.exists(image_path):
            return False

        url = f"{self.base_url}/dataset/{ws}/{project_name}/upload"
        params = {
            "api_key": self.api_key,
            "split": split,
            "image": os.path.basename(image_path),
        }
        try:
            with open(image_path, "rb") as img_file:
                files = {"file": img_file}
                if annotation_path and os.path.exists(annotation_path):
                    with open(annotation_path, "rb") as ann_file:
                        files["annotation"] = ann_file
                        resp = self._session.post(url, params=params, files=files)
                else:
                    # 仅上传图片
                    resp = self._session.post(url, params=params, files=files)
            return resp.status_code == 200
        except Exception:
            return False

    def upload_batch(self, image_paths: List[str], project_name: str,
                     progress_callback=None, workspace: str = "",
                     split: str = "train", batch_size: int = 5) -> SyncResult:
        """批量上传图片"""
        result = SyncResult()
        total = len(image_paths)

        for i in range(0, total, batch_size):
            batch = image_paths[i:i + batch_size]
            for j, img_path in enumerate(batch):
                idx = i + j
                try:
                    ok = self.upload_image(img_path, project_name,
                                           split=split, workspace=workspace)
                    if ok:
                        result.uploaded += 1
                    else:
                        result.errors.append(f"上传失败: {os.path.basename(img_path)}")
                except Exception as e:
                    result.errors.append(f"{os.path.basename(img_path)}: {e}")

                if progress_callback:
                    progress_callback(idx + 1, total, os.path.basename(img_path))
            time.sleep(0.3)  # API 速率限制

        result.success = len(result.errors) == 0
        result.message = f"上传完成: {result.uploaded}/{total} 成功"
        return result

    # ------------------------------------------------------------------
    # 数据集下载
    # ------------------------------------------------------------------
    def download_dataset(self, project_name: str, version: int = 1,
                         download_format: str = "yolov8",
                         output_dir: str = "", workspace: str = "",
                         progress_callback=None) -> Optional[str]:
        """
        下载数据集

        参数:
            download_format: yolov8 / coco / voc / yolov5 / csv / json
            output_dir: 输出目录，默认创建临时目录
        """
        ws = workspace or self._workspace
        if not ws:
            return None

        url = f"{self.base_url}/dataset/{ws}/{project_name}/{version}/download/{download_format}"
        output_dir = output_dir or tempfile.mkdtemp(prefix="roboflow_")

        try:
            resp = self._session.get(url, stream=True)
            if resp.status_code != 200:
                return None

            zip_path = os.path.join(output_dir, f"{project_name}_v{version}.zip")
            total_size = int(resp.headers.get("content-length", 0))
            downloaded = 0

            with open(zip_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
                    downloaded += len(chunk)
                    if progress_callback and total_size > 0:
                        progress_callback(downloaded, total_size, "下载中...")

            # 解压
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(output_dir)

            os.remove(zip_path)
            return output_dir
        except Exception as e:
            return None

    def download_model(self, project_name: str, version: int = 1,
                       output_path: str = "", workspace: str = "") -> Optional[str]:
        """从 Roboflow 下载已训练模型"""
        ws = workspace or self._workspace
        if not ws:
            return None

        url = f"{self.base_url}/dataset/{ws}/{project_name}/{version}/download/model"
        output_path = output_path or f"{project_name}_v{version}_roboflow.pt"

        try:
            resp = self._session.get(url, stream=True)
            if resp.status_code != 200:
                return None

            with open(output_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
            return output_path
        except Exception:
            return None

    # ------------------------------------------------------------------
    # 标注导出与转换
    # ------------------------------------------------------------------
    def export_annotations(self, project_name: str, version: int = 1,
                           fmt: str = "json", workspace: str = "") -> Optional[List[Dict]]:
        """导出标注数据为 JSON"""
        ws = workspace or self._workspace
        if not ws:
            return None
        try:
            resp = self._session.get(
                f"{self.base_url}/{ws}/{project_name}/{version}/annotations/{fmt}")
            if resp.status_code == 200:
                return resp.json().get("annotations", [])
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------
    # Roboflow Universe 搜索
    # ------------------------------------------------------------------
    def search_universe(self, query: str = "barcode", page: int = 1,
                        limit: int = 10) -> List[RoboflowModel]:
        """搜索 Roboflow Universe 上的公开模型"""
        url = "https://universe.roboflow.com/api/search"
        params = {"q": query, "page": page, "limit": limit}
        results = []

        try:
            resp = requests.get(url, params=params, timeout=15)
            if resp.status_code != 200:
                return results

            data = resp.json()
            for item in data.get("results", []):
                results.append(RoboflowModel(
                    id=item.get("id", ""),
                    name=item.get("name", ""),
                    type=item.get("type", ""),
                    description=item.get("description", ""),
                    downloads=item.get("downloads", 0),
                    accuracy=item.get("accuracy", 0.0) if item.get("accuracy") else 0.0,
                    version=item.get("version", 1),
                ))
        except Exception:
            pass
        return results


# ============================================================================
# 标注格式转换器
# ============================================================================
class AnnotationConverter:
    """条码标注格式转换: Roboflow ↔ YOLO ↔ 自定义 JSON"""

    @staticmethod
    def yolo_to_roboflow(yolo_label_file: str, image_width: int, image_height: int,
                         class_names: List[str] = None) -> List[Dict]:
        """YOLO 格式 → Roboflow JSON 格式"""
        class_names = class_names or ["barcode"]
        annotations = []

        if not os.path.exists(yolo_label_file):
            return annotations

        with open(yolo_label_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                x_center = float(parts[1]) * image_width
                y_center = float(parts[2]) * image_height
                w = float(parts[3]) * image_width
                h = float(parts[4]) * image_height

                x1 = x_center - w / 2
                y1 = y_center - h / 2

                annotations.append({
                    "class": class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}",
                    "x": round(x1, 2),
                    "y": round(y1, 2),
                    "width": round(w, 2),
                    "height": round(h, 2),
                })
        return annotations

    @staticmethod
    def roboflow_to_yolo(roboflow_json_path: str, output_dir: str,
                         class_map: Dict[str, int] = None) -> List[str]:
        """Roboflow JSON → YOLO 格式文件"""
        class_map = class_map or {"barcode": 0}
        created_files = []

        with open(roboflow_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for img_name, ann_data in data.items():
            if not isinstance(ann_data, dict):
                continue
            h = ann_data.get("height", 640)
            w = ann_data.get("width", 640)
            label_name = os.path.splitext(img_name)[0] + ".txt"
            label_path = os.path.join(output_dir, label_name)

            lines = []
            for ann in ann_data.get("annotations", []):
                cls_name = ann.get("class", "barcode")
                cls_id = class_map.get(cls_name, 0)
                x, y = ann.get("x", 0), ann.get("y", 0)
                bw, bh = ann.get("width", 0), ann.get("height", 0)

                x_center = (x + bw / 2) / w
                y_center = (y + bh / 2) / h
                norm_w = bw / w
                norm_h = bh / h

                lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")

            with open(label_path, "w") as lf:
                lf.write("\n".join(lines))
            created_files.append(label_path)

        return created_files

    @staticmethod
    def barcode_result_to_roboflow(results: List[Tuple], image_path: str) -> Dict:
        """
        将本地识别结果转换为 Roboflow 标注格式
        results: [(data, btype, (x, y, w, h), conf), ...]
        """
        img = cv2.imread(image_path)
        h, w = img.shape[:2] if img is not None else (640, 640)

        annotations = []
        for data, btype, (x, y, bw, bh), conf in results:
            annotations.append({
                "class": btype,
                "label": data,
                "x": x,
                "y": y,
                "width": bw,
                "height": bh,
                "confidence": conf,
            })

        return {
            "image": os.path.basename(image_path),
            "width": w,
            "height": h,
            "annotations": annotations,
            "timestamp": datetime.now().isoformat(),
        }

    @staticmethod
    def export_yolo_dataset(image_dir: str, label_dir: str, output_dir: str,
                            class_names: List[str] = None) -> str:
        """生成 YOLO 格式的 data.yaml"""
        class_names = class_names or ["barcode"]
        yaml_content = f"""# Generated by BarcodeAI Roboflow Connector
path: {output_dir}
train: {image_dir}
val: {image_dir}
test: {image_dir}

nc: {len(class_names)}
names: {class_names}
"""
        yaml_path = os.path.join(output_dir, "data.yaml")
        with open(yaml_path, "w") as f:
            f.write(yaml_content)
        return yaml_path


# ============================================================================
# Universe 条码模型浏览器
# ============================================================================
class UniverseBrowser:
    """Roboflow Universe 条码专用模型搜索"""

    # 条码相关的预置搜索词
    BARCODE_QUERIES = [
        "barcode detection",
        "barcode scanner",
        "qr code detection",
        "barcode reader",
        "product barcode",
    ]

    @classmethod
    def search_barcode_models(cls, api_key: str = "", limit: int = 20) -> List[RoboflowModel]:
        """搜索条码相关公开模型"""
        client = RoboflowClient(api_key) if api_key else None
        all_models: List[RoboflowModel] = []
        seen = set()

        for query in cls.BARCODE_QUERIES:
            try:
                url = f"https://universe.roboflow.com/api/search?q={query}&limit={limit}"
                resp = requests.get(url, timeout=15)
                if resp.status_code != 200:
                    continue

                data = resp.json()
                for item in data.get("results", data if isinstance(data, list) else []):
                    if isinstance(item, str):
                        continue
                    model_id = item.get("id", "")
                    if model_id in seen:
                        continue
                    seen.add(model_id)
                    all_models.append(RoboflowModel(
                        id=model_id,
                        name=item.get("name", ""),
                        type=item.get("type", ""),
                        description=item.get("description", ""),
                        downloads=item.get("downloads", 0),
                    ))
            except Exception:
                continue

        return sorted(all_models, key=lambda m: m.downloads, reverse=True)

    @classmethod
    def get_popular_barcode_models(cls, api_key: str = "") -> List[RoboflowModel]:
        """获取热门的条码检测模型"""
        # 预置已知的高质量条码模型
        known_models = [
            ("barcode-detection-v2", "通用条码检测 v2", "object-detection"),
            ("barcode-and-qr-code-detection", "条码+二维码检测", "object-detection"),
            ("barcode-scanner-model", "条码扫描器模型", "object-detection"),
            ("barcode-reader-yolov8", "YOLOv8 条码读取", "object-detection"),
            ("product-barcode-detection", "商品条码检测", "object-detection"),
        ]
        results = []
        for model_id, desc, mtype in known_models:
            results.append(RoboflowModel(
                id=model_id, name=desc, type=mtype,
                description=f"Roboflow Universe: {model_id}"
            ))
        return results
