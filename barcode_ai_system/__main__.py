# barcode_ai_system/__main__.py
# 支持 python -m barcode_ai_system 直接启动
# ============================================================
# 用法:
#   python -m barcode_ai_system              → 启动 GUI
#   python -m barcode_ai_system gui          → 启动 GUI
#   python -m barcode_ai_system recognize .. → CLI 模式
# ============================================================

import sys
import os

if __name__ == "__main__":
    args = sys.argv[1:]

    # 无参数 或 第一个参数是 gui → 启动图形界面
    if not args or args[0] == "gui":
        gui_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "barcode_gui.py")
        if not os.path.exists(gui_path):
            print(f"[错误] 找不到 GUI 入口: {gui_path}")
            sys.exit(1)
        # 将 barcode_gui.py 加入 sys.path 并执行
        sys.path.insert(0, os.path.dirname(gui_path))
        import runpy
        runpy.run_path(gui_path, run_name="__main__")
    else:
        # 传递给 CLI
        from . import cli  # noqa: E402
        sys.argv = ["barcode-cli"] + args
        sys.exit(cli.main())
