"""支持 ``python -m benchmarks ...`` 调用。"""

from __future__ import annotations

from benchmarks.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
