# core/business_connector.py
# 业务系统对接模块
# 功能：WMS库存对接 / 分拣路径生成 / 数据导出(CSV/JSON/Excel) / 报表生成

import json
import csv
import os
import time
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Dict, Optional


@dataclass
class InventoryItem:
    """库存项"""
    barcode: str
    item_name: str = ""
    quantity: int = 0
    location: str = ""
    last_scan_time: str = ""
    status: str = "active"  # active / damaged / unknown


@dataclass
class SortingInstruction:
    """分拣指令"""
    barcode: str
    destination: str       # 目标库位/出口
    priority: int = 0      # 优先级
    item_type: str = ""    # 商品类型
    weight_kg: float = 0.0


@dataclass
class ScanRecord:
    """扫码记录"""
    barcode: str
    timestamp: str
    action: str            # "inbound" / "outbound" / "inventory_check"
    operator: str = ""
    location: str = ""
    result: str = "success"


# ============================================================================
# 库存管理系统对接
# ============================================================================
class InventoryManager:
    """模拟 WMS 库存管理系统"""

    def __init__(self, db_path=None):
        self._inventory: Dict[str, InventoryItem] = {}
        self._scan_history: List[ScanRecord] = []
        self._db_path = db_path
        if db_path and os.path.exists(db_path):
            self._load()

    def register_item(self, barcode, name="", location="A-01"):
        """注册商品"""
        self._inventory[barcode] = InventoryItem(
            barcode=barcode, item_name=name, quantity=1,
            location=location, last_scan_time=datetime.now().isoformat()
        )

    def scan_inbound(self, barcode, location="RECEIVING", operator=""):
        """入库扫码 → 自动更新库存"""
        if barcode not in self._inventory:
            self.register_item(barcode, location=location)
        else:
            self._inventory[barcode].quantity += 1

        self._inventory[barcode].last_scan_time = datetime.now().isoformat()
        self._inventory[barcode].location = location

        record = ScanRecord(barcode=barcode, timestamp=datetime.now().isoformat(),
                            action="inbound", operator=operator, location=location)
        self._scan_history.append(record)
        return self._inventory[barcode]

    def scan_outbound(self, barcode, operator=""):
        """出库扫码 → 自动扣减库存"""
        if barcode in self._inventory and self._inventory[barcode].quantity > 0:
            self._inventory[barcode].quantity -= 1
            self._inventory[barcode].last_scan_time = datetime.now().isoformat()
            record = ScanRecord(barcode=barcode, timestamp=datetime.now().isoformat(),
                                action="outbound", operator=operator, result="success")
            self._scan_history.append(record)
            return self._inventory[barcode]
        else:
            record = ScanRecord(barcode=barcode, timestamp=datetime.now().isoformat(),
                                action="outbound", operator=operator, result="failed: 库存不足")
            self._scan_history.append(record)
            return None

    def get_inventory(self, barcode):
        return self._inventory.get(barcode)

    def get_all_inventory(self):
        return dict(self._inventory)

    def get_low_stock(self, threshold=5):
        return {k: v for k, v in self._inventory.items() if v.quantity < threshold}

    def export_inventory_csv(self, path):
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["条码", "商品名", "数量", "库位", "最后扫描时间", "状态"])
            for item in self._inventory.values():
                w.writerow([item.barcode, item.item_name, item.quantity,
                            item.location, item.last_scan_time, item.status])
        return path

    def _save(self):
        if self._db_path:
            data = {
                "inventory": {k: v.__dict__ for k, v in self._inventory.items()},
                "history": [r.__dict__ for r in self._scan_history[-1000:]],
            }
            with open(self._db_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

    def _load(self):
        with open(self._db_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for k, v in data.get("inventory", {}).items():
            self._inventory[k] = InventoryItem(**v)


# ============================================================================
# 分拣路径生成
# ============================================================================
class SortingPathGenerator:
    """根据扫码结果生成分拣路径指令"""

    DESTINATIONS = {
        "EAN13": "标准零售区",
        "CODE128": "物流中转区",
        "QRCODE": "信息核验区",
        "UNKNOWN": "异常处理区",
    }

    @classmethod
    def generate(cls, barcode_results, default_dest="物流中转区"):
        """根据识别的条码生成分拣指令列表"""
        instructions = []
        for i, r in enumerate(barcode_results):
            fmt_name = r.format.value if hasattr(r, 'format') else "UNKNOWN"
            dest = cls.DESTINATIONS.get(fmt_name, default_dest)

            # QR码通常是信息类，优先级最高
            priority = 1 if "QR" in fmt_name else 3

            instructions.append(SortingInstruction(
                barcode=r.data,
                destination=dest,
                priority=priority,
                item_type=fmt_name,
            ))
        return sorted(instructions, key=lambda x: x.priority)

    @classmethod
    def export_csv(cls, instructions, path):
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["条码", "目标位置", "优先级", "类型"])
            for inst in instructions:
                w.writerow([inst.barcode, inst.destination, inst.priority, inst.item_type])
        return path


# ============================================================================
# 业务数据导出器
# ============================================================================
class BusinessExporter:
    """统一数据导出"""

    @staticmethod
    def export_scan_report(recognition_reports, output_dir, prefix="scan_report"):
        """导出识别报告到 CSV + JSON"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # CSV
        csv_path = os.path.join(output_dir, f"{prefix}_{timestamp}.csv")
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["文件名", "条码内容", "类型", "置信度", "位置", "耗时(ms)", "成功"])
            for report in recognition_reports:
                name = os.path.basename(report.image_path)
                for r in report.barcodes:
                    if not r.is_fallback:
                        w.writerow([name, r.data, r.format.value, f"{r.confidence:.2%}",
                                    f"({r.bbox[0]},{r.bbox[1]})-({r.bbox[2]},{r.bbox[3]})",
                                    f"{report.total_time_ms:.1f}", str(report.success)])

        # JSON
        json_path = os.path.join(output_dir, f"{prefix}_{timestamp}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump([{
                "image": os.path.basename(r.image_path),
                "barcodes": [{
                    "data": br.data,
                    "format": br.format.value,
                    "confidence": br.confidence,
                    "bbox": br.bbox,
                } for br in r.barcodes if not br.is_fallback],
                "time_ms": r.total_time_ms,
                "success": r.success,
                "enhancement": r.enhancement_steps,
            } for r in recognition_reports], f, ensure_ascii=False, indent=2)

        return csv_path, json_path

    @staticmethod
    def generate_summary_html(reports, output_path):
        """生成可视化汇总报告 HTML"""
        total = len(reports)
        success = sum(1 for r in reports if r.success)
        total_barcodes = sum(len([b for b in r.barcodes if not b.is_fallback]) for r in reports)
        avg_time = sum(r.total_time_ms for r in reports) / max(total, 1)

        html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>条码识别报告</title>
<style>
body{{font-family:'Microsoft YaHei',sans-serif;max-width:900px;margin:40px auto;background:#f5f5f5}}
.card{{background:white;border-radius:8px;padding:20px;margin:16px 0;box-shadow:0 2px 8px rgba(0,0,0,0.1)}}
.stats{{display:flex;gap:20px;flex-wrap:wrap}}
.stat{{flex:1;min-width:140px;text-align:center;padding:16px;background:#f0f4ff;border-radius:8px}}
.stat .num{{font-size:28px;font-weight:bold;color:#1976d2}}
.stat .label{{color:#666;margin-top:4px}}
table{{width:100%;border-collapse:collapse;margin-top:10px}}
th{{background:#1976d2;color:white;padding:10px;text-align:left}}
td{{padding:8px 10px;border-bottom:1px solid #eee}}
tr:hover{{background:#f5f5f5}}
</style></head><body>
<h1>条码识别汇总报告</h1><p>{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
<div class="card"><div class="stats">
<div class="stat"><div class="num">{total}</div><div class="label">处理总数</div></div>
<div class="stat"><div class="num">{success}</div><div class="label">识别成功</div></div>
<div class="stat"><div class="num">{total_barcodes}</div><div class="label">条码总数</div></div>
<div class="stat"><div class="num">{avg_time:.0f}ms</div><div class="label">平均耗时</div></div>
<div class="stat"><div class="num">{success/max(total,1):.0%}</div><div class="label">成功率</div></div>
</div></div>
<div class="card"><h2>识别详情</h2><table>
<tr><th>#</th><th>文件名</th><th>条码内容</th><th>类型</th><th>耗时</th><th>状态</th></tr>"""
        for i, r in enumerate(reports):
            name = os.path.basename(r.image_path)
            for b in r.barcodes:
                if not b.is_fallback:
                    html += f"<tr><td>{i+1}</td><td>{name}</td><td>{b.data}</td><td>{b.format.value}</td><td>{r.total_time_ms:.0f}ms</td><td>{'OK' if r.success else 'FAIL'}</td></tr>"
        html += "</table></div></body></html>"

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html)
        return output_path
