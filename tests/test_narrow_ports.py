"""P3 收口验收：窄端口与现有实现共享同一实例与选择状态（计划 7.6）。"""

from __future__ import annotations

import json
import os
import re
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

from dishka import make_async_container

import agent
from agent.container import providers
from agent.core.application.hooks import HookBus
from agent.core.application.ports.model import AgentWorkflow, CurrentModelProfilePort
from agent.core.application.services.agent_service import AgentService
from agent.core.application.services.message_service import MessageService
from agent.core.application.services.session_service import SessionService
from agent.core.application.services.token_counter_service import TokenCounterService
from agent.core.domain.model_profile import ModelProfile
from agent.core.infrastructure.model import ModelCatalog
from agent.core.infrastructure.prompt import PromptBuilder
from agent.core.infrastructure.settings import StartupConfig
from agent.modules.context.application.ports import SummaryPromptPort, SystemPromptPort
from agent.modules.memory.application.consolidator import MemoryConsolidator
from agent.modules.memory.application.ports import MemoryPromptPort


def _model_entry(name: str, context_window: int, max_output_tokens: int) -> dict[str, object]:
    return {
        "name": name,
        "base_url": "https://test/v1",
        "api_key": "test-key",
        "context_window": context_window,
        "max_output_tokens": max_output_tokens,
    }


def _workspace_env(root: Path) -> dict[str, str]:
    """落一份两模型的工作区配置，返回启动容器所需的环境变量。"""

    config_dir = root / ".agent-desk"
    config_dir.mkdir()
    (config_dir / "settings.json").write_text(
        json.dumps(
            {
                "model": {
                    "model-fast": _model_entry("Fast", 128_000, 4_096),
                    "model-smart": _model_entry("Smart", 400_000, 8_192),
                }
            }
        ),
        encoding="utf-8",
    )
    return {
        "WORKSPACE_ROOT": str(root),
        "DATABASE_URL": f"sqlite+aiosqlite:///{root / 'db.sqlite'}",
        "SESSION_LOCK_DIR": str(root / "locks"),
    }


def _catalog() -> ModelCatalog:
    return ModelCatalog(
        [
            (
                "model-fast",
                ModelProfile(
                    model_id="model-fast",
                    name="Fast",
                    base_url="u",
                    api_key="k",
                    context_window=128_000,
                    max_output_tokens=4_096,
                ),
            ),
            (
                "model-smart",
                ModelProfile(
                    model_id="model-smart",
                    name="Smart",
                    base_url="u",
                    api_key="k",
                    context_window=400_000,
                    max_output_tokens=8_192,
                ),
            ),
        ]
    )


class NarrowPortBindingTests(IsolatedAsyncioTestCase):
    async def test_ports_share_the_single_catalog_and_prompt_builder_instances(self) -> None:
        with TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory).resolve()
            stack.enter_context(patch.dict(os.environ, _workspace_env(root), clear=False))
            config = StartupConfig.load()
            container = make_async_container(*providers(config))
            try:
                catalog = await container.get(ModelCatalog)
                profile_port = await container.get(CurrentModelProfilePort)
                self.assertIs(profile_port, catalog)

                # 选择状态共享：切换模型后，下一次经端口取值立即生效。
                catalog.select_model("model-smart")
                self.assertEqual(400_000, profile_port.current_profile().context_window)

                builder = await container.get(PromptBuilder)
                for port_type in (SystemPromptPort, SummaryPromptPort, MemoryPromptPort):
                    self.assertIs(await container.get(port_type), builder)
            finally:
                await container.close()

    def test_model_catalog_structurally_satisfies_the_profile_port(self) -> None:
        catalog = _catalog()
        profile: CurrentModelProfilePort = catalog
        self.assertEqual("model-fast", profile.current_profile().model_id)
        catalog.select_model("model-smart")
        self.assertEqual("model-smart", profile.current_profile().model_id)


class LayeringTests(TestCase):
    """端口只留给基础设施实现：应用层不得反向依赖基础设施。

    ``application/`` 内部按具体类互相注入用例服务，前提是这条箭头本身
    不存在；一旦有人图省事在应用层 import 适配器，端口的边界就悄悄失效，
    这里当场失败。
    """

    def test_application_never_imports_infrastructure(self) -> None:
        pattern = re.compile(
            r"^\s*(?:from|import)\s+agent\.(?:core\.infrastructure|modules\.[^.]+\.infrastructure)",
            re.MULTILINE,
        )
        root = Path(agent.__file__).parent
        app_dirs = [
            root / "core" / "application",
            *(
                p / "application"
                for p in (root / "modules").iterdir()
                if (p / "application").is_dir()
            ),
        ]
        offenders = [
            path.relative_to(root).as_posix()
            for app_dir in sorted(app_dirs)
            for path in sorted(app_dir.rglob("*.py"))
            if pattern.search(path.read_text(encoding="utf-8"))
        ]
        self.assertEqual([], offenders)

    def test_core_domain_and_application_never_import_modules(self) -> None:
        pattern = re.compile(r"^\s*(?:from|import)\s+agent\.modules\b", re.MULTILINE)
        root = Path(agent.__file__).parent
        offenders = [
            path.relative_to(root).as_posix()
            for layer in ("domain", "application")
            for path in sorted((root / "core" / layer).rglob("*.py"))
            if pattern.search(path.read_text(encoding="utf-8"))
        ]
        self.assertEqual([], offenders)


class ServiceKeyBindingTests(IsolatedAsyncioTestCase):
    """服务端口退场后：具体类本身是容器键，DI 配错要在真实容器里炸。"""

    async def test_app_container_resolves_every_service_key(self) -> None:
        from agent.core.application.ports.runtime import AgentMessageBusPort, AgentRuntimePort
        from agent.core.application.ports.tasks import BackgroundTaskPort
        from agent.core.application.ports.tools import ToolRunner

        keys = (
            AgentService,
            AgentMessageBusPort,
            BackgroundTaskPort,
            AgentRuntimePort,
            ToolRunner,
            SessionService,
            MessageService,
            TokenCounterService,
            MemoryConsolidator,
            HookBus,
            AgentWorkflow,
        )
        with TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory).resolve()
            stack.enter_context(patch.dict(os.environ, _workspace_env(root), clear=False))
            container = make_async_container(*providers(StartupConfig.load()))
            try:
                for key in keys:
                    with self.subTest(key=key.__name__):
                        self.assertIsNotNone(await container.get(key))
            finally:
                await container.close()
