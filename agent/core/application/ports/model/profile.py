"""当前模型档案的窄端口：应用层只消费"现取当前 profile"这一个面。

完整目录（发现链加载、``select_model``、模型客户端创建）是基础设施内部
事务；上下文与压缩只需要窗口预算，每次现取，模型切换自然在下一圈生效。
"""

from __future__ import annotations

from typing import Protocol

from agent.core.domain.model_profile import ModelProfile


class CurrentModelProfilePort(Protocol):
    """返回当前活跃模型档案的只读入口。"""

    def current_profile(self) -> ModelProfile:
        """每次调用现取；实现与调用方都不得缓存返回值。"""
        ...


__all__ = ["CurrentModelProfilePort"]
