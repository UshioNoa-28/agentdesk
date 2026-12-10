"""AgentDesk 运行时进程入口：支持常驻校验（``python -m agent``）与 stdio JSON-RPC（``--rpc``）。"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence

from agent.bootstrap import AgentBootstrap
from agent.rpc import serve_stdio_rpc


async def _run_standalone() -> None:
    bootstrap = AgentBootstrap()
    await bootstrap.start()
    print("AgentDesk local runtime ready; press Ctrl+C to stop")
    try:
        await asyncio.Event().wait()
    finally:
        await bootstrap.stop()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m agent",
        description="AgentDesk runtime entrypoint.",
    )
    parser.add_argument(
        "--rpc",
        action="store_true",
        help="Serve JSON-RPC 2.0 (NDJSON) over stdio instead of idle standby.",
    )
    args = parser.parse_args(argv)

    log_stream = sys.stderr if args.rpc else None
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=log_stream,
    )
    try:
        if args.rpc:
            asyncio.run(serve_stdio_rpc())
        else:
            asyncio.run(_run_standalone())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
