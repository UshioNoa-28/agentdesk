from __future__ import annotations

import os
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from sqlalchemy import make_url

from agent.core.infrastructure.settings import (
    AgentRuntimeSettings,
    DatabaseSettings,
    StartupConfig,
)


class SettingsBoundaryTests(TestCase):
    """验证配置对象按职责拆分。"""

    def test_specialized_settings_keep_only_their_boundary_fields(self) -> None:
        self.assertEqual(
            {"database_url"},
            set(DatabaseSettings.model_fields),
        )

    def test_settings_are_kept_at_their_infrastructure_boundaries(self) -> None:
        # 模型配置已迁出 Settings 边界：改由 settings.json 的 model 段经
        # ModelCatalog 加载为扁平的 ModelProfile，不再有 ChatModelSettings。
        import agent.core.infrastructure.settings as settings_module

        self.assertFalse(hasattr(settings_module, "ChatModelSettings"))
        # 全局窗口与压缩水位已废除：预算随模型走（ModelProfile 的字段与
        # base_url 同级平铺在 model.<id> 条目里），不再有 ContextSettings 边界。
        self.assertFalse(hasattr(settings_module, "ContextSettings"))
        # 协议开关（responses api、超时、重试）不再是全局 env 边界：
        # 它们是同一条 profile 上的每模型字段。
        self.assertFalse(hasattr(settings_module, "ModelProtocolSettings"))
        # Mem0/Qdrant 长期记忆管线已拆除：不再有 MemorySettings 边界。
        self.assertFalse(hasattr(settings_module, "MemorySettings"))

    def test_root_dotenv_is_not_an_application_config_source(self) -> None:
        """根 .env 遗留内容不得重新混入分组配置。"""

        original_cwd = os.getcwd()
        try:
            with TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
                os.chdir(directory)
                Path(".env").write_text("MAX_TURNS=999\n", encoding="utf-8")
                (Path("config") / "env").mkdir(parents=True)
                (Path("config") / "env" / "agent.env").write_text(
                    "MAX_TURNS=12\n", encoding="utf-8"
                )

                settings = AgentRuntimeSettings()

            self.assertEqual(12, settings.max_turns)
        finally:
            os.chdir(original_cwd)

    def test_startup_paths_are_resolved_once(self) -> None:
        with TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            root = Path(directory).resolve()
            with chdir(root), patch(
                "pathlib.Path.home", return_value=root / "home"
            ):
                config = StartupConfig.load()

            self.assertEqual(root, config.runtime.workspace_start)
            self.assertEqual(str(root / "data/locks"), config.runtime.session_lock_dir)
            self.assertEqual(
                f"sqlite+aiosqlite:///{root / 'data/agentdesk.db'}",
                config.database.database_url,
            )
            self.assertEqual(root / "home", config.home)

    def test_explicit_workspace_does_not_relocate_database(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with patch.dict(os.environ, {
                "WORKSPACE_ROOT": str(root / "project"),
                "DATABASE_URL": f"sqlite+aiosqlite:///{root / 'state/db.sqlite'}",
                "SESSION_LOCK_DIR": str(root / "locks"),
            }, clear=True):
                config = StartupConfig.load()
            self.assertEqual(root / "project", config.runtime.workspace_start)
            self.assertEqual(str(root / "locks"), config.runtime.session_lock_dir)
            self.assertEqual(
                f"sqlite+aiosqlite:///{root / 'state/db.sqlite'}",
                config.database.database_url,
            )

    def test_relative_and_tilde_workspace_roots_are_normalized(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with chdir(root), patch.dict(
                os.environ, {"WORKSPACE_ROOT": "nested/project"}, clear=True
            ):
                config = StartupConfig.load()
            self.assertEqual(root / "nested" / "project", config.runtime.workspace_start)

            home = root / "home"
            home.mkdir()
            with patch.dict(
                os.environ,
                {"WORKSPACE_ROOT": "~/workspace-x", "HOME": str(home)},
                clear=True,
            ):
                config = StartupConfig.load()
            self.assertEqual(home / "workspace-x", config.runtime.workspace_start)

    def test_snapshot_does_not_drift_when_cwd_changes_after_load(self) -> None:
        with TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            root = Path(directory).resolve()
            (root / "elsewhere").mkdir()
            with chdir(root):
                config = StartupConfig.load()
            with chdir(root / "elsewhere"):
                self.assertEqual(root, config.runtime.workspace_start)
                self.assertEqual(str(root / "data/locks"), config.runtime.session_lock_dir)
                self.assertEqual(
                    f"sqlite+aiosqlite:///{root / 'data/agentdesk.db'}",
                    config.database.database_url,
                )

    def test_memory_database_url_is_not_turned_into_a_file(self) -> None:
        with TemporaryDirectory() as directory, patch.dict(
            os.environ, {"DATABASE_URL": "sqlite+aiosqlite:///:memory:"}, clear=True
        ):
            with chdir(Path(directory).resolve()):
                config = StartupConfig.load()
            self.assertEqual("sqlite+aiosqlite:///:memory:", config.database.database_url)

    def test_database_path_with_space_and_percent_survives_roundtrip(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            db_path = root / "weird dir" / "p%s.db"
            with patch.dict(
                os.environ,
                {"DATABASE_URL": f"sqlite+aiosqlite:///{db_path}"},
                clear=True,
            ):
                config = StartupConfig.load()
            url = make_url(config.database.database_url)
            self.assertEqual(str(db_path), url.database)

    def test_empty_lock_dir_setting_falls_back_to_default(self) -> None:
        with TemporaryDirectory() as directory, patch.dict(
            os.environ, {"SESSION_LOCK_DIR": ""}, clear=True
        ):
            root = Path(directory).resolve()
            with chdir(root):
                config = StartupConfig.load()
            self.assertEqual(
                str(root / "data/locks"),
                config.runtime.session_lock_dir,
            )

