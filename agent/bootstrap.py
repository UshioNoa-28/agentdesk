"""进程内嵌 Agent 运行时的装配与生命周期(传输无关)。

启动/关闭序列原先长在 FastAPI lifespan 里;摘除 HTTP 层后
``AgentBootstrap`` 是这套序列的唯一来源,CLI 嵌入传输与
``python -m agent`` 手动入口都复用它。

关闭顺序是有意的:先停后台任务与 runtime、再关 MCP、关模型客户端、关 Hub,最后关容器。
"""

from __future__ import annotations

import logging

from dishka import AsyncContainer, make_async_container
from sqlalchemy.ext.asyncio import AsyncEngine

from agent.container import providers
from agent.core.application.ports.model import AgentModelPort
from agent.core.application.ports.runtime import (
    AgentRuntimePort,
    AgentStreamHubPort,
)
from agent.core.application.ports.tasks import BackgroundTaskPort
from agent.core.infrastructure.db import initialize_database
from agent.core.infrastructure.settings import StartupConfig
from agent.modules.hooks.infrastructure.subprocess_runner import SubprocessHookContributor
from agent.modules.mcp.application.ports import McpRegistryPort
from agent.modules.sandbox.infrastructure.bwrap import BubblewrapSandbox

logger = logging.getLogger("app")


class AgentBootstrap:
    """持有 Dishka 容器;``start``/``stop`` 必须按序成对调用。"""

    def __init__(self, config: StartupConfig | None = None) -> None:
        self.config = config if config is not None else StartupConfig.load()
        self.container: AsyncContainer = make_async_container(*providers(self.config))

    async def start(self) -> None:
        """预热配置与外部连接;任何一步失败都直接抛出,拒绝半启动状态。"""

        # 启动期立即校验 settings.json 中的 hooks 与 sandbox 配置及 bwrap 可用性。
        await self.container.get(SubprocessHookContributor)
        sandbox = await self.container.get(BubblewrapSandbox)
        sandbox.ensure_available()
        # 模型目录是启动快照（settings.json 的 model 段）：在此构造一次，让
        # 缺 profile、窗口不合法等配置错误在 start 失败，而不是延迟到 stop
        # 关客户端时才暴露。
        await self.container.get(AgentModelPort)
        await initialize_database(await self.container.get(AsyncEngine))
        registry = await self.container.get(McpRegistryPort)
        # MCP/Skill 在这里预热并暴露配置错误;Meta Tool 只在请求中
        # 使用当前已连接的注册表,不把数据库或 Session 状态提升到 APP scope。
        await registry.start_all_async()

    async def stop(self) -> None:
        """逆序释放资源;单个环节失败只记录,不阻塞后续清理。"""

        # 后台任务先终止并回收子进程，避免停机后留下孤儿进程。
        try:
            tasks = await self.container.get(BackgroundTaskPort)
            await tasks.stop()
        except Exception:
            logger.exception("Failed to stop background tasks")
        # 多智能体 Runtime 的工厂安装与启动由 AgentRuntimeManager 幂等负责,
        # 这里只做优雅停机;随后再关 MCP 与数据库资源。
        try:
            runtime = await self.container.get(AgentRuntimePort)
            if runtime.is_running:
                await runtime.stop()
        except Exception:
            logger.exception("Failed to stop multi-agent runtime")
        try:
            registry = await self.container.get(McpRegistryPort)
            await registry.close_async()
        except Exception:
            logger.exception("Failed to close MCP registry")
        try:
            model = await self.container.get(AgentModelPort)
            close = getattr(model, "aclose", None)
            if close is not None:
                await close()
        except Exception:
            logger.exception("Failed to close Agent model client")
        try:
            hub = await self.container.get(AgentStreamHubPort)
            hub.close()
        except Exception:
            logger.exception("Failed to close stream hub")
        await self.container.close()

    async def __aenter__(self) -> "AgentBootstrap":
        await self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.stop()


__all__ = ["AgentBootstrap"]
