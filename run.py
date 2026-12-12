"""容器/本地统一入口：在隔离模式（python -I）下显式注入包路径后启动。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.main import main  # noqa: E402

if __name__ == "__main__":
    main(port=int(os.environ.get("PORT", "8080")))
