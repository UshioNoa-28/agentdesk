"""进程内模型适配器 Provider。"""

from __future__ import annotations

from dishka import Provider, Scope, provide

from agent.core.application.ports.model import AgentModelPort, CurrentModelProfilePort
from agent.core.infrastructure.model import LangChainAgentModel, LangChainToolAdapter, ModelCatalog
from agent.core.infrastructure.settings import (
    AgentRuntimeSettings,
    ObservabilitySettings,
)


class AgentModelProvider(Provider):
    """提供进程内聊天模型端口与多模型目录。"""

    @provide(scope=Scope.APP)
    def provide_tool_adapter(self) -> LangChainToolAdapter:
        """提供将工具 schema 绑定到 LangChain 的适配器。

        Returns:
            LangChainToolAdapter: 只负责 schema 包装、不执行 Agent 工具的适配器。
        """

        return LangChainToolAdapter()

    @provide(scope=Scope.APP)
    def provide_model_catalog(self, settings: AgentRuntimeSettings) -> ModelCatalog:
        """从 workspace 发现链加载 settings.json 的 model 段，得到启动快照。

        逐键不校验：未知键直接忽略，缺的键吃 ``ModelProfile`` 默认值，所以
        ``name``/``base_url``/``api_key`` 缺失、窗口或输出上限配错都能带着默认
        值启动，错误要到首次模型调用才暴露。唯一的启动失败条件是整个发现链
        一个 model 条目都没有——空目录无从选出当前模型。预算派生同样不做
        交叉校验，任何窗口都能启动。
        """

        return ModelCatalog.from_root(settings.workspace_start)

    @provide(scope=Scope.APP)
    def provide_current_model_profile(
        self,
        catalog: ModelCatalog,
    ) -> CurrentModelProfilePort:
        """把应用层需要的窄档案端口绑到同一个 APP 作用域目录。

        必须返回已有实例：模型选择是进程内共享状态，另造目录会让上下文
        预算看不见 CLI 的切换。
        """

        return catalog

    @provide(scope=Scope.APP)
    def provide_agent_model(
        self,
        catalog: ModelCatalog,
        tool_adapter: LangChainToolAdapter,
        observability: ObservabilitySettings,
    ) -> AgentModelPort:
        """装配单一聊天模型适配器：每轮向 catalog 取当前模型（窗口、输出上限
        与协议开关都在其 ``profile`` 里随模型走）；供 graph、摘要与子代理共用
        （切换模型会同时影响摘要）。"""

        return LangChainAgentModel(
            catalog=catalog,
            tool_adapter=tool_adapter,
            observability=observability,
        )


__all__ = ["AgentModelProvider"]
