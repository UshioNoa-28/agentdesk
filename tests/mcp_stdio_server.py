"""stdio 传输测试用的最小 MCP Server 载体。

stdio transport 需要一个真实的子进程对端，本模块就是那个对端：一个 ``echo`` 工具，
不读配置、不碰文件系统、不执行代码，因此可以安全地在测试里拉起。它只服务于传输层
断言，不承载任何业务语义。
"""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

server = FastMCP("stdio-test-server")


@server.tool()
def echo(text: str) -> dict[str, Any]:
    """原样返回输入，用于断言工具发现与调用往返。"""

    return {"echoed": text}


if __name__ == "__main__":
    server.run(transport="stdio")
