"""文件式长期记忆的 Provider：装配存储、锁工厂、整理者、Hook 贡献者与记忆工具。"""

from __future__ import annotations

from collections.abc import Callable

from dishka import Provider, Scope, provide

from agent.core.application.hooks.bus import HookContributor
from agent.core.application.ports.model import AgentModelPort
from agent.core.application.ports.tools import MetaToolRegistryPort
from agent.core.domain.tools import AgentTool
from agent.core.infrastructure.settings import AgentRuntimeSettings, StartupConfig
from agent.modules.memory.application.consolidator import MemoryConsolidator
from agent.modules.memory.application.hooks import MemoryConsolidationHook
from agent.modules.memory.application.ports import (
    MemoryConsolidationLockPort,
    MemoryNoteBookPort,
    MemoryPromptPort,
    MemoryStorePort,
)
from agent.modules.memory.domain.models import MemoryLayer
from agent.modules.memory.infrastructure.consolidation_lock import MemoryConsolidationLock
from agent.modules.memory.infrastructure.notes import NoteBook
from agent.modules.memory.infrastructure.settings import load_memory_enabled
from agent.modules.memory.infrastructure.store import MemoryStore
from agent.modules.memory.infrastructure.tools import (
    DeleteNoteTool,
    ForgetTool,
    ReadIndexTool,
    ReadNoteTool,
    RememberTool,
    UpdateNoteTool,
    WriteNoteTool,
)


class MemoryProvider(Provider):
    """提供两层记忆目录、笔记读写入口、整理者、Hook 贡献者与全部记忆工具。"""

    @provide(scope=Scope.APP)
    def provide_memory_store(self, config: StartupConfig) -> MemoryStorePort:
        start = config.runtime.workspace_start
        return MemoryStore(start=start, home=config.home, enabled=load_memory_enabled(start))

    @provide(scope=Scope.APP)
    def provide_note_book(self, store: MemoryStorePort) -> MemoryNoteBookPort:
        return NoteBook(store)

    @provide(scope=Scope.APP)
    def provide_consolidation_lock_factory(
        self,
        store: MemoryStorePort,
    ) -> Callable[[], MemoryConsolidationLockPort]:
        roots = tuple(store.layer_root(layer) for layer in MemoryLayer)
        return lambda: MemoryConsolidationLock(roots)

    @provide(scope=Scope.APP)
    def provide_consolidator(
        self,
        store: MemoryStorePort,
        notebook: MemoryNoteBookPort,
        meta_tools: MetaToolRegistryPort,
        model: AgentModelPort,
        prompt_builder: MemoryPromptPort,
        lock_factory: Callable[[], MemoryConsolidationLockPort],
        settings: AgentRuntimeSettings,
    ) -> MemoryConsolidator:
        return MemoryConsolidator(
            store=store,
            notebook=notebook,
            meta_tools=meta_tools,
            model=model,
            prompt_builder=prompt_builder,
            max_turns=settings.max_turns,
            lock=lock_factory,
        )

    @provide(scope=Scope.APP)
    def provide_hook_contributor(self, consolidator: MemoryConsolidator) -> HookContributor:
        return MemoryConsolidationHook(consolidator, priority=200)

    @provide(scope=Scope.APP)
    def provide_remember_tool(self, store: MemoryStorePort) -> AgentTool:
        return RememberTool(store)

    @provide(scope=Scope.APP)
    def provide_forget_tool(self, store: MemoryStorePort) -> AgentTool:
        return ForgetTool(store)

    @provide(scope=Scope.APP)
    def provide_read_index_tool(self, notebook: MemoryNoteBookPort) -> AgentTool:
        return ReadIndexTool(notebook)

    @provide(scope=Scope.APP)
    def provide_read_note_tool(self, notebook: MemoryNoteBookPort) -> AgentTool:
        return ReadNoteTool(notebook)

    @provide(scope=Scope.APP)
    def provide_write_note_tool(
        self,
        store: MemoryStorePort,
        notebook: MemoryNoteBookPort,
    ) -> AgentTool:
        return WriteNoteTool(store, notebook)

    @provide(scope=Scope.APP)
    def provide_update_note_tool(
        self,
        store: MemoryStorePort,
        notebook: MemoryNoteBookPort,
    ) -> AgentTool:
        return UpdateNoteTool(store, notebook)

    @provide(scope=Scope.APP)
    def provide_delete_note_tool(
        self,
        store: MemoryStorePort,
        notebook: MemoryNoteBookPort,
    ) -> AgentTool:
        return DeleteNoteTool(store, notebook)


__all__ = ["MemoryProvider"]
