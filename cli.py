# cli.py — BarcodeAI System 命令行接口
# ============================================================
# 用法:
#   python cli.py recognize <image>          单张识别
#   python cli.py batch <folder>             批量处理
#   python cli.py roboflow search <query>    搜索 Universe 模型
#   python cli.py roboflow download <proj>   下载数据集
#   python cli.py train --data <yaml>        训练模型
#   python cli.py models list                模型版本列表
#   python cli.py inventory scan <barcode>   库存扫码
#   python cli.py inventory export <path>    导出库存
#   python cli.py gui                        启动图形界面
# ============================================================

import os
import sys
import argparse
import json
import time
from pathlib import Path

# PyInstaller 打包兼容
if getattr(sys, 'frozen', False):
    PROJ_ROOT = sys._MEIPASS
else:
    PROJ_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJ_ROOT not in sys.path:
    sys.path.insert(0, PROJ_ROOT)


def _load_system(model_path=None, conf=0.25, no_enhance=False):
    """加载 BarcodeAISystem 统一门面"""
    from barcode_ai_system import BarcodeAISystem
    return BarcodeAISystem(
        model_path=model_path,
        conf_threshold=conf,
        enable_enhancement=not no_enhance,
    )


def _print_report(report, verbose=False):
    """格式化打印单张识别报告"""
    print(f"\n{'='*60}")
    print(f"图像: {os.path.basename(report.image_path) or '(内存图像)'}")
    print(f"耗时: {report.total_time_ms:.1f}ms  |  检测: {report.detection_time_ms:.1f}ms  |  解码: {report.decode_time_ms:.1f}ms")
    if report.enhancement_applied:
        print(f"增强: {' → '.join(report.enhancement_steps) if report.enhancement_steps else '自动'}")
        print(f"质量: {report.quality_before} → {report.quality_after}")
    print(f"状态: {'成功' if report.success else '失败'}")

    if not report.barcodes:
        print("  未检测到条码")
        if report.error_message:
            print(f"  错误: {report.error_message}")
        return

    for i, r in enumerate(report.barcodes):
        tag = " [兜底]" if r.is_fallback else ""
        print(f"  [{i+1}] {r.data}")
        print(f"       类型: {r.format.value}{tag}  |  置信度: {r.confidence:.2%}")
        if verbose:
            print(f"       位置: ({r.bbox[0]}, {r.bbox[1]}) → ({r.bbox[2]}, {r.bbox[3]})")
            if r.decode_method:
                print(f"       解码: {r.decode_method}")


# ===================================================================
# 子命令处理
# ===================================================================

def cmd_recognize(args):
    """单张图像识别"""
    system = _load_system(args.model, args.conf, args.no_enhance)
    report = system.recognize(args.image)
    _print_report(report, args.verbose)

    if args.output:
        csv_path, json_path = system.export_report([report], args.output)
        print(f"\n报告已导出: {csv_path}\n           {json_path}")

    return 0 if report.success else 1


def cmd_batch(args):
    """批量文件夹处理"""
    import glob

    patterns = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tiff", "*.webp"]
    image_paths = []
    for pat in patterns:
        image_paths.extend(glob.glob(os.path.join(args.folder, pat)))
        image_paths.extend(glob.glob(os.path.join(args.folder, pat.upper())))

    if not image_paths:
        print(f"[错误] 文件夹 {args.folder} 中未找到图像文件")
        return 1

    print(f"找到 {len(image_paths)} 张图像，开始批量识别...\n")

    system = _load_system(args.model, args.conf, args.no_enhance)
    t_start = time.time()

    def _progress(current, total, name):
        pct = current / total * 100
        bar = "█" * int(pct / 2) + "░" * (50 - int(pct / 2))
        print(f"\r  [{bar}] {current}/{total} ({pct:.0f}%)  {name:<30}", end="", flush=True)

    reports = system.recognize_batch(image_paths, progress_callback=_progress)
    elapsed = time.time() - t_start
    print(f"\n\n完成: {len(reports)} 张 / {elapsed:.1f}秒")

    # 统计
    success = sum(1 for r in reports if r.success)
    total_barcodes = sum(len([b for b in r.barcodes if not b.is_fallback]) for r in reports)
    avg_time = sum(r.total_time_ms for r in reports) / max(len(reports), 1)
    print(f"成功: {success}/{len(reports)}  |  条码数: {total_barcodes}  |  平均耗时: {avg_time:.0f}ms")

    if args.output:
        csv_path, json_path = system.export_report(reports, args.output)
        print(f"\n报告已导出到: {args.output}")

    return 0 if success == len(reports) else 0


def cmd_roboflow(args):
    """Roboflow 操作"""
    from barcode_ai_system import RoboflowClient, UniverseBrowser

    if args.roboflow_action == "search":
        models = UniverseBrowser.search_barcode_models(args.api_key or "", limit=args.limit)
        if not models:
            print("未找到条码相关模型")
            return 1
        print(f"\nRoboflow Universe 条码模型 (共 {len(models)} 个):")
        print("-" * 70)
        for m in models:
            downloads = f"{m.downloads:,}" if m.downloads else "N/A"
            print(f"  {m.name}")
            print(f"    ID: {m.id}  |  类型: {m.type}  |  下载: {downloads}")
            if m.description:
                print(f"    描述: {m.description[:80]}")
            print()

    elif args.roboflow_action == "download":
        if not args.api_key:
            print("[错误] 需要 --api-key 参数")
            return 1
        client = RoboflowClient(args.api_key)
        if not client.connect():
            print("[错误] Roboflow 连接失败，请检查 API Key")
            return 1
        print(f"正在下载数据集: {args.project} v{args.version} ({args.format})...")
        result = client.download_dataset(
            args.project, version=args.version,
            download_format=args.format, output_dir=args.output or ""
        )
        if result:
            print(f"下载完成: {result}")
        else:
            print("下载失败")
            return 1

    elif args.roboflow_action == "projects":
        if not args.api_key:
            print("[错误] 需要 --api-key 参数")
            return 1
        client = RoboflowClient(args.api_key)
        if not client.connect():
            print("[错误] Roboflow 连接失败")
            return 1
        projects = client.list_projects()
        if not projects:
            print("工作区中没有项目")
            return 0
        print(f"\n项目列表 (共 {len(projects)} 个):")
        for name, proj in projects.items():
            print(f"  {name}  |  ID: {proj.id}  |  图片: {proj.images}  |  版本: {proj.versions}")

    return 0


def cmd_train(args):
    """模型训练"""
    from barcode_ai_system import ModelTrainer, TrainingConfig

    if not os.path.exists(args.data):
        print(f"[错误] 数据配置文件不存在: {args.data}")
        return 1

    config = TrainingConfig(
        data_yaml=args.data,
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch,
        image_size=args.imgsz,
        learning_rate=args.lr,
        device=args.device,
        name=args.name,
        patience=args.patience,
        workers=args.workers,
        notes=args.notes,
    )

    trainer = ModelTrainer()
    print(f"开始训练: {config.data_yaml}")
    print(f"基础模型: {config.base_model}  |  Epochs: {config.epochs}  |  Batch: {config.batch_size}  |  设备: {config.device or 'auto'}")
    print("-" * 50)

    last_epoch = [0]

    def _progress(epoch, total, metrics):
        last_epoch[0] = epoch
        bar_len = 40
        filled = int(bar_len * epoch / total)
        bar = "█" * filled + "░" * (bar_len - filled)
        loss_str = f"box_loss={metrics.get('box_loss', 0):.4f}" if metrics else ""
        print(f"\r  Epoch [{bar}] {epoch}/{total}  {loss_str}", end="", flush=True)

    try:
        result = trainer.train(config, progress_callback=_progress)
        print()
        if result:
            print(f"\n训练完成!")
            print(f"  版本: {result.version}")
            print(f"  mAP50: {result.metrics.mAP50:.4f}")
            print(f"  mAP50-95: {result.metrics.mAP50_95:.4f}")
            print(f"  精度: {result.metrics.precision:.4f}  |  召回: {result.metrics.recall:.4f}")
            print(f"  耗时: {result.metrics.total_time_min:.1f}min")
            print(f"  模型文件: {result.file_path}")
        else:
            print("\n训练未产生结果")
            return 1
    except KeyboardInterrupt:
        print("\n训练已手动停止")
        trainer.stop()

    return 0


def cmd_models(args):
    """模型版本管理"""
    from barcode_ai_system import ModelRegistry

    registry = ModelRegistry()

    if args.models_action == "list":
        versions = registry.list_all()
        if not versions:
            print("暂无已训练的模型版本")
            return 0
        print(f"\n模型版本列表 (共 {len(versions)} 个):")
        print("-" * 80)
        for v in versions:
            best_tag = " [当前最佳]" if v.is_best else ""
            print(f"  {v.version}{best_tag}")
            print(f"    mAP50: {v.metrics.mAP50:.4f}  |  mAP50-95: {v.metrics.mAP50_95:.4f}  |  精度: {v.metrics.precision:.4f}  |  召回: {v.metrics.recall:.4f}")
            print(f"    文件: {v.file_path}  |  时间: {v.created_at}")
            print()

    elif args.models_action == "best":
        best = registry.get_best()
        if not best:
            print("暂无最佳模型")
            return 0
        print(f"\n当前最佳模型:")
        print(f"  版本: {best.version}")
        print(f"  mAP50: {best.metrics.mAP50:.4f}  |  mAP50-95: {best.metrics.mAP50_95:.4f}")
        print(f"  精度: {best.metrics.precision:.4f}  |  召回: {best.metrics.recall:.4f}")
        print(f"  文件: {best.file_path}")

    elif args.models_action == "compare":
        versions = registry.list_all()
        if len(versions) < 2:
            print("至少需要2个模型版本才能对比")
            return 1
        print(f"\n模型对比 (共 {len(versions)} 个):")
        print("-" * 90)
        header = f"{'版本':<20} {'mAP50':>8} {'mAP50-95':>8} {'精度':>8} {'召回':>8} {'推理ms':>8} {'大小MB':>8}"
        print(header)
        print("-" * 90)
        for v in versions:
            m = v.metrics
            print(f"{v.version:<20} {m.mAP50:>8.4f} {m.mAP50_95:>8.4f} {m.precision:>8.4f} {m.recall:>8.4f} {m.inference_speed_ms:>8.1f} {m.model_size_mb:>8.1f}")

    elif args.models_action == "export":
        path = registry.export_csv(args.output or "model_versions.csv")
        print(f"模型列表已导出: {path}")

    return 0


def cmd_inventory(args):
    """库存管理"""
    from barcode_ai_system import InventoryManager

    inv = InventoryManager(args.db)

    if args.inventory_action == "scan":
        item = inv.scan_inbound(args.barcode, location=args.location, operator=args.operator or "")
        print(f"\n入库成功:")
        print(f"  条码: {item.barcode}")
        print(f"  数量: {item.quantity}")
        print(f"  库位: {item.location}")
        print(f"  时间: {item.last_scan_time}")

    elif args.inventory_action == "check":
        item = inv.get_inventory(args.barcode)
        if item:
            print(f"\n库存信息:")
            print(f"  条码: {item.barcode}")
            print(f"  商品名: {item.item_name or '(未设置)'}")
            print(f"  数量: {item.quantity}")
            print(f"  库位: {item.location}")
        else:
            print(f"未找到条码: {args.barcode}")

    elif args.inventory_action == "list":
        items = inv.get_all_inventory()
        if not items:
            print("库存为空")
            return 0
        print(f"\n库存列表 (共 {len(items)} 项):")
        print("-" * 70)
        for barcode, item in items.items():
            print(f"  {barcode}  |  {item.item_name:<15}  |  x{item.quantity:<4}  |  {item.location}")

    elif args.inventory_action == "low":
        items = inv.get_low_stock(args.threshold)
        if not items:
            print(f"没有低于阈值({args.threshold})的库存")
            return 0
        print(f"\n低库存预警 (阈值: {args.threshold}):")
        for barcode, item in items.items():
            print(f"  {barcode}  |  {item.item_name}  |  仅剩: {item.quantity}")

    elif args.inventory_action == "export":
        path = inv.export_inventory_csv(args.output or "inventory.csv")
        print(f"库存已导出: {path}")

    return 0


def cmd_gui(args):
    """启动图形界面"""
    import subprocess
    gui_path = os.path.join(PROJ_ROOT, "barcode_gui.py")
    if not os.path.exists(gui_path):
        # 尝试在 frozen 环境中查找
        gui_path = os.path.join(os.path.dirname(sys.executable), "barcode_gui.py") if getattr(sys, 'frozen', False) else gui_path
    print(f"启动图形界面: {gui_path}")
    subprocess.run([sys.executable, gui_path])


# ===================================================================
# 主入口
# ===================================================================
def main():
    parser = argparse.ArgumentParser(
        prog="barcode-cli",
        description="Barcode AI System — 工业级条码识别系统命令行接口",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  barcode-cli recognize image.png
  barcode-cli recognize image.png --verbose --output reports/
  barcode-cli batch ./images/ --output reports/
  barcode-cli roboflow search "qr code"
  barcode-cli roboflow download my-project --api-key YOUR_KEY
  barcode-cli train --data data.yaml --epochs 100
  barcode-cli models list
  barcode-cli inventory scan 6901234567890 --location A-01
  barcode-cli inventory export inventory.csv
  barcode-cli gui
        """,
    )

    sub = parser.add_subparsers(dest="command", help="可用命令")

    # ---- recognize ----
    p_rec = sub.add_parser("recognize", help="识别单张图像中的条码")
    p_rec.add_argument("image", help="图像文件路径")
    p_rec.add_argument("--model", "-m", help="YOLO 模型路径", default=None)
    p_rec.add_argument("--conf", "-c", type=float, default=0.25, help="置信度阈值 (默认: 0.25)")
    p_rec.add_argument("--no-enhance", action="store_true", help="禁用图像增强")
    p_rec.add_argument("--verbose", "-v", action="store_true", help="详细输出")
    p_rec.add_argument("--output", "-o", help="报告输出目录")
    p_rec.set_defaults(func=cmd_recognize)

    # ---- batch ----
    p_bat = sub.add_parser("batch", help="批量处理文件夹中的图像")
    p_bat.add_argument("folder", help="图像文件夹路径")
    p_bat.add_argument("--model", "-m", help="YOLO 模型路径", default=None)
    p_bat.add_argument("--conf", "-c", type=float, default=0.25, help="置信度阈值")
    p_bat.add_argument("--no-enhance", action="store_true", help="禁用图像增强")
    p_bat.add_argument("--output", "-o", help="报告输出目录")
    p_bat.set_defaults(func=cmd_batch)

    # ---- roboflow ----
    p_rf = sub.add_parser("roboflow", help="Roboflow 平台操作")
    p_rf.add_argument("roboflow_action", choices=["search", "download", "projects"], help="操作类型")
    p_rf.add_argument("query_or_project", nargs="?", help="搜索关键词 或 项目名")
    p_rf.add_argument("--api-key", "-k", help="Roboflow API Key")
    p_rf.add_argument("--version", "-V", type=int, default=1, help="数据集版本号")
    p_rf.add_argument("--format", "-f", default="yolov8", help="下载格式 (yolov8/coco/voc)")
    p_rf.add_argument("--output", "-o", help="输出目录")
    p_rf.add_argument("--limit", "-l", type=int, default=10, help="搜索结果数量")
    # 映射位置参数
    p_rf.set_defaults(func=lambda args: cmd_roboflow(args))
    # 修正: 将 query_or_project 赋值给对应属性
    p_rf.set_defaults(project=None, query=None)

    # ---- train ----
    p_tr = sub.add_parser("train", help="训练条码检测模型")
    p_tr.add_argument("--data", "-d", required=True, help="data.yaml 路径")
    p_tr.add_argument("--base-model", default="yolov8n.pt", help="基础模型 (默认: yolov8n.pt)")
    p_tr.add_argument("--epochs", "-e", type=int, default=100, help="训练轮数 (默认: 100)")
    p_tr.add_argument("--batch", "-b", type=int, default=16, help="批次大小 (默认: 16)")
    p_tr.add_argument("--imgsz", type=int, default=640, help="图像尺寸 (默认: 640)")
    p_tr.add_argument("--lr", type=float, default=0.01, help="学习率 (默认: 0.01)")
    p_tr.add_argument("--device", default="", help="设备 (cpu/cuda:0, 默认: auto)")
    p_tr.add_argument("--name", default="", help="训练名称")
    p_tr.add_argument("--patience", type=int, default=50, help="早停耐心 (默认: 50)")
    p_tr.add_argument("--workers", type=int, default=8, help="数据加载线程数 (默认: 8)")
    p_tr.add_argument("--notes", default="", help="训练备注")
    p_tr.set_defaults(func=cmd_train)

    # ---- models ----
    p_md = sub.add_parser("models", help="模型版本管理")
    p_md.add_argument("models_action", choices=["list", "best", "compare", "export"], help="操作类型")
    p_md.add_argument("--output", "-o", help="导出路径 (用于 export)")
    p_md.set_defaults(func=cmd_models)

    # ---- inventory ----
    p_inv = sub.add_parser("inventory", help="库存管理")
    p_inv.add_argument("inventory_action", choices=["scan", "check", "list", "low", "export"], help="操作类型")
    p_inv.add_argument("barcode", nargs="?", help="条码")
    p_inv.add_argument("--location", "-l", default="RECEIVING", help="库位 (默认: RECEIVING)")
    p_inv.add_argument("--operator", help="操作员")
    p_inv.add_argument("--db", help="库存数据库文件路径")
    p_inv.add_argument("--threshold", "-t", type=int, default=5, help="低库存阈值 (默认: 5)")
    p_inv.add_argument("--output", "-o", help="导出路径 (用于 export)")
    p_inv.set_defaults(func=cmd_inventory)

    # ---- gui ----
    p_gui = sub.add_parser("gui", help="启动图形用户界面")
    p_gui.set_defaults(func=cmd_gui)

    # ---- 解析 ----
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return 1

    # 后处理: roboflow 的位置参数
    if args.command == "roboflow":
        if args.roboflow_action in ("download", "projects"):
            args.project = args.query_or_project
        elif args.roboflow_action == "search":
            args.query = args.query_or_project or "barcode"

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
