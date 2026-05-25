# core/model_trainer.py
# 模型训练与版本管理模块
# 功能: YOLOv8训练 / 实时指标追踪 / SQLite版本注册 / 优劣对比 / 最佳模型推荐

import os
import json
import time
import sqlite3
import shutil
import threading
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Callable

import numpy as np


# ============================================================================
# 数据结构
# ============================================================================
@dataclass
class TrainingConfig:
    """训练配置"""
    data_yaml: str = "data.yaml"
    base_model: str = "yolov8n.pt"
    epochs: int = 100
    batch_size: int = 16
    image_size: int = 640
    learning_rate: float = 0.01
    momentum: float = 0.937
    weight_decay: float = 0.0005
    warmup_epochs: int = 3
    optimizer: str = "auto"
    cos_lr: bool = True
    augment: bool = True
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    degrees: float = 10.0
    translate: float = 0.1
    scale: float = 0.5
    shear: float = 2.0
    perspective: float = 0.0
    flipud: float = 0.0
    fliplr: float = 0.5
    mosaic: float = 1.0
    mixup: float = 0.1
    workers: int = 8
    device: str = ""
    patience: int = 50
    save_period: int = 10
    project: str = "runs/train"
    name: str = ""
    notes: str = ""


@dataclass
class TrainingMetrics:
    """单次训练的完整指标"""
    version: str = ""
    timestamp: str = ""
    mAP50: float = 0.0
    mAP50_95: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    inference_speed_ms: float = 0.0
    model_size_mb: float = 0.0
    parameters: int = 0
    flops: float = 0.0
    epochs_trained: int = 0
    best_epoch: int = 0
    total_time_min: float = 0.0
    loss_history: str = ""
    mAP_history: str = ""
    config: str = ""
    status: str = "completed"
    notes: str = ""


@dataclass
class ModelVersion:
    """模型版本记录"""
    id: int = 0
    version: str = ""
    file_path: str = ""
    metrics: TrainingMetrics = field(default_factory=TrainingMetrics)
    is_best: bool = False
    created_at: str = ""


# ============================================================================
# 模型注册数据库 (SQLite)
# ============================================================================
class ModelRegistry:
    """基于 SQLite 的模型版本注册中心 — 持久连接确保内存数据库支持"""

    def __init__(self, db_path: str = ""):
        if not db_path:
            db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_registry.db")
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self):
        with self._lock:
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS model_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version TEXT NOT NULL UNIQUE,
                    file_path TEXT NOT NULL,
                    mAP50 REAL DEFAULT 0,
                    mAP50_95 REAL DEFAULT 0,
                    precision REAL DEFAULT 0,
                    recall REAL DEFAULT 0,
                    inference_speed_ms REAL DEFAULT 0,
                    model_size_mb REAL DEFAULT 0,
                    parameters INTEGER DEFAULT 0,
                    flops REAL DEFAULT 0,
                    epochs_trained INTEGER DEFAULT 0,
                    best_epoch INTEGER DEFAULT 0,
                    total_time_min REAL DEFAULT 0,
                    loss_history TEXT DEFAULT '',
                    mAP_history TEXT DEFAULT '',
                    config TEXT DEFAULT '',
                    status TEXT DEFAULT 'completed',
                    notes TEXT DEFAULT '',
                    is_best INTEGER DEFAULT 0,
                    created_at TEXT DEFAULT ''
                )
            """)
            for col, col_type in [
                ("flops", "REAL DEFAULT 0"), ("inference_speed_ms", "REAL DEFAULT 0"),
                ("loss_history", "TEXT DEFAULT ''"), ("mAP_history", "TEXT DEFAULT ''"),
                ("config", "TEXT DEFAULT ''"),
            ]:
                try:
                    self._conn.execute(f"ALTER TABLE model_versions ADD COLUMN {col} {col_type}")
                except sqlite3.OperationalError:
                    pass
            self._conn.commit()

    def _query(self, sql: str, params=(), fetch: str = "all"):
        """线程安全查询"""
        with self._lock:
            c = self._conn.execute(sql, params)
            if fetch == "all":
                return c.fetchall()
            elif fetch == "one":
                return c.fetchone()
            return c

    def _execute(self, sql: str, params=()):
        """线程安全执行"""
        with self._lock:
            self._conn.execute(sql, params)
            self._conn.commit()

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------
    def register(self, version: ModelVersion) -> int:
        m = version.metrics
        self._execute(
            """INSERT INTO model_versions
               (version, file_path, mAP50, mAP50_95, precision, recall,
                inference_speed_ms, model_size_mb, parameters, flops,
                epochs_trained, best_epoch, total_time_min,
                loss_history, mAP_history, config, status, notes, is_best, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (version.version, version.file_path,
             m.mAP50, m.mAP50_95, m.precision, m.recall,
             m.inference_speed_ms, m.model_size_mb, m.parameters, m.flops,
             m.epochs_trained, m.best_epoch, m.total_time_min,
             m.loss_history, m.mAP_history, m.config,
             m.status, m.notes, int(version.is_best),
             version.created_at or datetime.now().isoformat()))
        row = self._query("SELECT last_insert_rowid()", fetch="one")
        return row[0] if row else 0

    def update(self, version: ModelVersion):
        m = version.metrics
        self._execute(
            """UPDATE model_versions SET
               file_path=?, mAP50=?, mAP50_95=?, precision=?, recall=?,
               inference_speed_ms=?, model_size_mb=?, parameters=?, flops=?,
               epochs_trained=?, best_epoch=?, total_time_min=?,
               loss_history=?, mAP_history=?, config=?, status=?, notes=?, is_best=?
               WHERE version=?""",
            (version.file_path, m.mAP50, m.mAP50_95, m.precision, m.recall,
             m.inference_speed_ms, m.model_size_mb, m.parameters, m.flops,
             m.epochs_trained, m.best_epoch, m.total_time_min,
             m.loss_history, m.mAP_history, m.config, m.status, m.notes,
             int(version.is_best), version.version))

    def get(self, version: str) -> Optional[ModelVersion]:
        row = self._query("SELECT * FROM model_versions WHERE version=?", (version,), "one")
        return self._row_to_version(row) if row else None

    def get_best(self) -> Optional[ModelVersion]:
        row = self._query(
            "SELECT * FROM model_versions WHERE status='completed' ORDER BY mAP50 DESC LIMIT 1",
            fetch="one")
        return self._row_to_version(row) if row else None

    def list_all(self, status: str = "") -> List[ModelVersion]:
        if status:
            rows = self._query(
                "SELECT * FROM model_versions WHERE status=? ORDER BY created_at DESC", (status,))
        else:
            rows = self._query("SELECT * FROM model_versions ORDER BY created_at DESC")
        return [self._row_to_version(r) for r in rows]

    def delete(self, version: str) -> bool:
        self._execute("DELETE FROM model_versions WHERE version=?", (version,))
        return True

    def set_best_by_metric(self, metric: str = "mAP50"):
        valid = {"mAP50", "mAP50_95", "precision", "recall"}
        col = metric if metric in valid else "mAP50"
        with self._lock:
            self._conn.execute("UPDATE model_versions SET is_best=0")
            self._conn.execute(
                f"UPDATE model_versions SET is_best=1 WHERE id IN "
                f"(SELECT id FROM model_versions WHERE status='completed' "
                f"ORDER BY {col} DESC LIMIT 1)")
            self._conn.commit()

    def count(self) -> int:
        row = self._query("SELECT COUNT(*) FROM model_versions", fetch="one")
        return row[0] if row else 0

    # ------------------------------------------------------------------
    # 对比分析
    # ------------------------------------------------------------------
    def compare_versions(self, versions: List[str] = None) -> List[Dict]:
        if versions is None:
            records = self.list_all("completed")
        else:
            records = [self.get(v) for v in versions]
            records = [r for r in records if r is not None]
        comparison = []
        for r in records:
            m = r.metrics
            comparison.append({
                "version": r.version, "mAP50": m.mAP50, "mAP50_95": m.mAP50_95,
                "precision": m.precision, "recall": m.recall,
                "inference_ms": m.inference_speed_ms, "size_mb": m.model_size_mb,
                "params": m.parameters, "flops": m.flops,
                "epochs": m.epochs_trained, "time_min": m.total_time_min,
                "notes": m.notes,
            })
        return comparison

    def get_improvement(self, version: str) -> Dict:
        current = self.get(version)
        best = self.get_best()
        if not current or not best:
            return {}
        result = {}
        for key, label in [("mAP50", "mAP50"), ("mAP50_95", "mAP50-95"),
                           ("precision", "精确率"), ("recall", "召回率")]:
            cur_val = getattr(current.metrics, key, 0)
            best_val = getattr(best.metrics, key, 0)
            if best_val > 0 and cur_val != best_val:
                diff = cur_val - best_val
                result[label] = f"{diff:+.4f} ({(diff/best_val)*100:+.1f}%)"
            else:
                result[label] = f"{cur_val:.4f}"
        return result

    def export_comparison_csv(self, path: str) -> str:
        import csv
        data = self.compare_versions()
        if data:
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=data[0].keys())
                w.writeheader()
                w.writerows(data)
        return path

    def export_comparison_html(self, path: str) -> str:
        data = self.compare_versions()
        html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>模型版本对比报告</title>
<style>
body{{font-family:'Microsoft YaHei',sans-serif;max-width:1000px;margin:30px auto;background:#f5f5f5}}
h1{{color:#1976d2}} table{{width:100%;border-collapse:collapse;background:white;box-shadow:0 2px 8px rgba(0,0,0,0.1)}}
th{{background:#1976d2;color:white;padding:10px;text-align:left}}
td{{padding:8px 10px;border-bottom:1px solid #eee}} tr:hover{{background:#f0f4ff}}
.best{{background:#e8f5e9;font-weight:bold}}
</style></head><body>
<h1>模型版本对比报告</h1><p>{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
<table><tr><th>版本</th><th>mAP50</th><th>mAP50-95</th><th>精确率</th><th>召回率</th>
<th>推理(ms)</th><th>大小(MB)</th><th>参数量</th><th>训练轮数</th><th>耗时(min)</th><th>备注</th></tr>"""
        best_map, best_ver = 0, ""
        for d in data:
            if d["mAP50"] > best_map:
                best_map, best_ver = d["mAP50"], d["version"]
        for d in data:
            cls = ' class="best"' if d["version"] == best_ver else ""
            html += f"""<tr{cls}><td>{d['version']}</td><td>{d['mAP50']:.4f}</td>
<td>{d['mAP50_95']:.4f}</td><td>{d['precision']:.4f}</td><td>{d['recall']:.4f}</td>
<td>{d['inference_ms']:.1f}</td><td>{d['size_mb']:.1f}</td><td>{d['params']:,}</td>
<td>{d['epochs']}</td><td>{d['time_min']:.1f}</td><td>{d.get('notes','')}</td></tr>"""
        html += "</table></body></html>"
        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
        return path

    def _row_to_version(self, row) -> ModelVersion:
        return ModelVersion(
            id=row[0], version=row[1], file_path=row[2],
            metrics=TrainingMetrics(
                mAP50=row[3] or 0, mAP50_95=row[4] or 0,
                precision=row[5] or 0, recall=row[6] or 0,
                inference_speed_ms=row[7] or 0, model_size_mb=row[8] or 0,
                parameters=row[9] or 0, flops=row[10] or 0,
                epochs_trained=row[11] or 0, best_epoch=row[12] or 0,
                total_time_min=row[13] or 0,
                loss_history=row[14] or "", mAP_history=row[15] or "",
                config=row[16] or "", status=row[17] or "", notes=row[18] or "",
            ),
            is_best=bool(row[19]),
            created_at=row[20] or "",
        )


# ============================================================================
# 训练引擎
# ============================================================================
class ModelTrainer:
    """YOLOv8 训练封装 — 自动注册 + 实时指标追踪 + 推理基准测试"""

    def __init__(self, registry: ModelRegistry = None):
        self.registry = registry or ModelRegistry()
        self._current_version: Optional[ModelVersion] = None
        self._training = False
        self._stop_requested = False

    @property
    def is_training(self) -> bool:
        return self._training

    def stop(self):
        """请求停止训练 — 由回调在下一 epoch 结束时生效"""
        self._stop_requested = True

    def train(self, config: TrainingConfig,
              progress_callback: Callable = None,
              export_formats: List[str] = None) -> ModelVersion:
        """启动训练, 返回 ModelVersion"""
        from ultralytics import YOLO

        self._training = True
        self._stop_requested = False
        version = config.name or datetime.now().strftime("v%Y%m%d_%H%M%S")
        t_start = time.time()

        try:
            model = YOLO(config.base_model)

            # 进度回调 — 通过 ultralytics 内置 callback 机制
            if progress_callback:
                trainer_ref = self
                def on_epoch_end(trainer):
                    epoch = trainer.epoch + 1
                    total = trainer.epochs
                    box_loss = 0.0
                    try:
                        if hasattr(trainer, 'loss') and trainer.loss is not None:
                            box_loss = float(trainer.loss.box) if hasattr(trainer.loss, 'box') else 0.0
                    except Exception:
                        pass
                    progress_callback(epoch, total, {"box_loss": box_loss})
                    if trainer_ref._stop_requested:
                        trainer.stop_training = True
                model.add_callback("on_train_epoch_end", on_epoch_end)

            train_args = {
                "data": config.data_yaml, "epochs": config.epochs,
                "batch": config.batch_size, "imgsz": config.image_size,
                "lr0": config.learning_rate, "momentum": config.momentum,
                "weight_decay": config.weight_decay, "warmup_epochs": config.warmup_epochs,
                "optimizer": config.optimizer, "cos_lr": config.cos_lr,
                "augment": config.augment,
                "hsv_h": config.hsv_h, "hsv_s": config.hsv_s, "hsv_v": config.hsv_v,
                "degrees": config.degrees, "translate": config.translate,
                "scale": config.scale, "shear": config.shear,
                "perspective": config.perspective, "flipud": config.flipud,
                "fliplr": config.fliplr, "mosaic": config.mosaic, "mixup": config.mixup,
                "workers": config.workers, "device": config.device or None,
                "patience": config.patience, "save_period": config.save_period,
                "project": config.project, "name": version,
                "exist_ok": True, "verbose": False,
            }
            results = model.train(**train_args)
            total_time = (time.time() - t_start) / 60.0

            metrics = TrainingMetrics(
                version=version, timestamp=datetime.now().isoformat(),
                mAP50=float(results.results_dict.get("metrics/mAP50(B)", 0)),
                mAP50_95=float(results.results_dict.get("metrics/mAP50-95(B)", 0)),
                precision=float(results.results_dict.get("metrics/precision(B)", 0)),
                recall=float(results.results_dict.get("metrics/recall(B)", 0)),
                epochs_trained=config.epochs, total_time_min=total_time,
                config=json.dumps(config.__dict__, ensure_ascii=False),
                status="completed", notes=config.notes,
            )

            # 查找输出文件
            train_dir = os.path.join(config.project, version, "weights")
            best_pt = os.path.join(train_dir, "best.pt")
            last_pt = os.path.join(train_dir, "last.pt")
            model_path = best_pt if os.path.exists(best_pt) else last_pt
            if not os.path.exists(model_path):
                model_path = ""

            if model_path:
                metrics.model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
                metrics.inference_speed_ms = self._benchmark(model_path, config.image_size)

            mv = ModelVersion(
                version=version, file_path=model_path, metrics=metrics,
                is_best=False, created_at=datetime.now().isoformat())
            self.registry.register(mv)
            self.registry.set_best_by_metric("mAP50")

            # 导出
            if export_formats and model_path:
                for fmt in export_formats:
                    try:
                        model.export(format=fmt)
                    except Exception:
                        pass

            # 复制最佳模型
            if model_path and os.path.exists(model_path):
                dest = os.path.normpath(os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), "..", "..",
                    f"best_{version}.pt"))
                try:
                    shutil.copy2(model_path, dest)
                except Exception:
                    pass

            self._current_version = mv
            return mv

        except Exception as e:
            metrics = TrainingMetrics(version=version, timestamp=datetime.now().isoformat(),
                                      status="failed", notes=str(e))
            mv = ModelVersion(version=version, file_path="", metrics=metrics)
            self.registry.register(mv)
            self._current_version = mv
            raise

        finally:
            self._training = False

    def validate(self, model_path: str, data_yaml: str,
                 image_size: int = 640, device: str = "") -> Dict:
        """评估已有模型"""
        from ultralytics import YOLO
        model = YOLO(model_path)
        results = model.val(data=data_yaml, imgsz=image_size,
                            device=device or None, verbose=False)
        return {
            "mAP50": float(results.box.map50), "mAP50_95": float(results.box.map),
            "precision": float(results.box.mp), "recall": float(results.box.mr),
        }

    def _benchmark(self, model_path: str, image_size: int = 640,
                   warmup: int = 10, iterations: int = 100) -> float:
        """测量推理速度(ms)"""
        from ultralytics import YOLO
        try:
            model = YOLO(model_path)
            dummy = np.random.randint(0, 255, (image_size, image_size, 3), dtype=np.uint8)
            for _ in range(warmup):
                model(dummy, verbose=False, conf=0.25)
            t0 = time.time()
            for _ in range(iterations):
                model(dummy, verbose=False, conf=0.25)
            return round((time.time() - t0) / iterations * 1000, 1)
        except Exception:
            return 0.0

    @staticmethod
    def create_data_yaml(train_images: str, val_images: str = "",
                         class_names: List[str] = None,
                         output_path: str = "data.yaml") -> str:
        class_names = class_names or ["barcode"]
        val_images = val_images or train_images
        content = f"""# Auto-generated by BarcodeAI ModelTrainer
path: {os.path.dirname(os.path.abspath(train_images))}
train: {train_images}
val: {val_images}
test: {val_images}

nc: {len(class_names)}
names: {class_names}
"""
        with open(output_path, "w") as f:
            f.write(content)
        return output_path

    @staticmethod
    def suggest_configs() -> List[TrainingConfig]:
        configs = []
        c1 = TrainingConfig()
        c1.name = "快速基线"; c1.epochs = 50; c1.notes = "快速训练基线，验证数据集可用性"
        configs.append(c1)
        c2 = TrainingConfig()
        c2.name = "标准精度"; c2.epochs = 100; c2.notes = "标准配置，平衡速度与精度"
        configs.append(c2)
        c3 = TrainingConfig()
        c3.name = "高精度"; c3.epochs = 200; c3.batch_size = 8
        c3.mixup = 0.15; c3.notes = "增强数据+更多轮次，追求最高mAP"
        configs.append(c3)
        c4 = TrainingConfig()
        c4.name = "轻量快速"; c4.base_model = "yolov8n.pt"
        c4.epochs = 30; c4.batch_size = 32; c4.image_size = 320
        c4.notes = "小模型+低分辨率，适合移动端部署"
        configs.append(c4)
        return configs
