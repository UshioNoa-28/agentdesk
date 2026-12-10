from __future__ import annotations

from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase

from agent.core.application.graph.agent_graph import AgentGraph, AgentGraphExecutionError
from agent.core.application.hooks import HookBus, MessagePersistenceHook
from agent.core.application.services.agent_service import AgentService
from agent.core.application.services.message_service import MessageService
from agent.core.application.services.session_service import SessionService
from agent.core.application.services.token_counter_service import TokenCounterService
from agent.core.domain.entities import Session
from agent.core.domain.messages import Message, MessageKind
from agent.core.domain.model_messages import ModelMessage, ModelTurn, ToolCall
from agent.core.domain.model_profile import ModelProfile
from agent.core.infrastructure.model import ModelProviderError
from agent.core.infrastructure.prompt import PromptBuilder
from agent.core.infrastructure.runtime import AgentRuntimeManager
from agent.core.infrastructure.runtime.stream_hub import StreamHub
from agent.exceptions import AgentExecutionError
from agent.modules.context.application.compactor import ContextCompactor
from agent.modules.context.application.hooks import ContextPreparationHook
from agent.modules.context.application.manager import ContextManager
from agent.modules.context.application.projector import (
    MessageContextProjector,
    SummaryContextProjector,
)
from agent.modules.context.domain.settings import ContextSettings
from tests.tokenizer_support import budget_token_counter
from tests.tool_runner_support import DirectTestToolRunner


class _FakeUnitOfWork:
    def __init__(self, sessions, messages) -> None:
        self.sessions = sessions
        self.messages = messages


class _FakeUnitOfWorkRunner:
    def __init__(self, sessions, messages) -> None:
        self._sessions = sessions
        self._messages = messages

    async def run(self, fn):
        return await fn(_FakeUnitOfWork(self._sessions, self._messages))


class _Sessions:
    def __init__(self, session: Session) -> None:
        self.items = {session.id: session}

    async def add(self, session: Session) -> None:
        self.items[session.id] = session

    async def get(self, session_id: str):
        return self.items.get(session_id)

    async def list_by_main_session(self, main_session_id: str) -> list[Session]:
        return [s for s in self.items.values() if s.main_session_id == main_session_id]

    async def save(self, session: Session):
        self.items[session.id] = session
        return session


class _Messages:
    def __init__(self) -> None:
        self.items: dict[str, list[Message]] = {}

    async def add(self, message: Message) -> Message:
        self.items.setdefault(message.session_id, []).append(message)
        return message

    async def add_with_next_seq(self, *, session_id, message, metadata=None):
        seq = max(
            (m.seq for m in self.items.get(session_id, ())),
            default=0,
        ) + 1
        entity = Message.create(
            session_id=session_id,
            seq=seq,
            message=message,
            metadata=dict(metadata or {}),
        )
        self.items.setdefault(session_id, []).append(entity)
        return entity

    async def seed(self, message: Message) -> None:
        self.items.setdefault(message.session_id, []).append(message)

    async def list_for_session(self, session_id: str, *, max_seq: int | None = None):
        messages = sorted(self.items.get(session_id, ()), key=lambda message: message.seq)
        return [message for message in messages if max_seq is None or message.seq <= max_seq]

    async def last_seq(self, session_id: str) -> int:
        return max((message.seq for message in self.items.get(session_id, ())), default=0)

    async def delete_for_session(self, session_id: str) -> int:
        return len(self.items.pop(session_id, []))


class _FakeMcpRegistry:
    def server_descriptions(self) -> tuple[tuple[str, str], ...]:
        return ()


class _FakeSkillCatalog:
    def metadata(self) -> tuple:
        return ()


class _MetaTools:
    tools = ()

    def get_tools(self, allowed_tools=()):
        allowed_set = set(allowed_tools or ())
        return tuple(t for t in self.tools if t.definition.name in allowed_set)


class _AnswerGraph:
    def __init__(self) -> None:
        self.tools = ()
        self.message_service: MessageService | None = None

    async def ainvoke(
        self,
        *,
        messages,
        tools,
        caller_session_id=None,
        main_session_id=None,
        is_subagent=False,
    ):
        del main_session_id, is_subagent
        self.tools = tuple(tools)
        assert self.message_service is not None
        answer = ModelMessage.assistant(content="done")
        await self.message_service.add(
            session_id=caller_session_id,
            message=answer,
            metadata={"kind": MessageKind.ASSISTANT_ANSWER},
        )
        return {
            "messages": [*messages, answer],
            "turns": 1,
        }


class _FailingGraph:
    async def ainvoke(self, **_kwargs):
        # 上游 provider 失败：异常链携带 ModelProviderError，入口层应落 502。
        raise AgentGraphExecutionError("graph failed") from ModelProviderError(
            "provider unavailable"
        )


class _ServiceFixture:
    def __init__(
        self,
        graph,
    ) -> None:
        self.session = Session.create(title="test")
        self.sessions = _Sessions(self.session)
        self.messages = _Messages()
        self.mcp_registry = _FakeMcpRegistry()
        self.skill_catalog = _FakeSkillCatalog()
        self.meta_tools = _MetaTools()
        uow_runner = _FakeUnitOfWorkRunner(self.sessions, self.messages)
        self.session_service = SessionService(uow_runner=uow_runner)
        # 老版本入库的根会话 SYSTEM 行：现拼架构下它只作历史遗留，投影时被切除
        self.messages.items[self.session.id] = [
            Message.create(
                session_id=self.session.id,
                seq=1,
                message=ModelMessage.system("You are an AI agent."),
                metadata={"kind": MessageKind.SYSTEM},
            )
        ]
        message_service = MessageService(
            uow_runner=uow_runner,
            session_service=self.session_service,
        )
        counter = TokenCounterService(budget_token_counter())
        catalog = SimpleNamespace(current_profile=lambda: ModelProfile(context_window=200_000))
        settings = ContextSettings()
        projector = MessageContextProjector(
            token_counter=counter,
            settings=settings,
        )
        compactor = ContextCompactor(
            projector=projector,
            summary_projector=SummaryContextProjector(
                token_counter=counter,
                settings=settings,
            ),
            token_counter=counter,
            model=object(),
            model_profile=catalog,
            settings=settings,
            prompt_builder=PromptBuilder(
                mcp_registry=self.mcp_registry, skill_catalog=self.skill_catalog
            ),
        )
        context_manager = ContextManager(
            message_service=message_service,
            projector=projector,
            compactor=compactor,
            token_counter=counter,
            model_profile=catalog,
            settings=settings,
            session_service=self.session_service,
            meta_tools=self.meta_tools,
            prompt_builder=PromptBuilder(
                mcp_registry=self.mcp_registry,
                skill_catalog=self.skill_catalog,
            ),
        )
        hook_bus = HookBus()
        ContextPreparationHook(context_manager, priority=10).register(hook_bus)
        MessagePersistenceHook(message_service, priority=200).register(hook_bus)
        if isinstance(graph, _AnswerGraph):
            graph.message_service = message_service
        if isinstance(graph, AgentGraph):
            graph._hooks = hook_bus
        self.runtime = AgentRuntimeManager(
            session_service=self.session_service,
            message_service=message_service,
            graph=graph,
            meta_tools=self.meta_tools,
            stream_hub=StreamHub(),
        )
        self.service = AgentService(runtime=self.runtime)

    async def stop(self) -> None:
        if self.runtime.is_running:
            await self.runtime.stop()


class AgentServiceMessageTests(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._fixtures = []

    def _fixture(self, *args, **kwargs) -> _ServiceFixture:
        fixture = _ServiceFixture(*args, **kwargs)
        self._fixtures.append(fixture)
        return fixture

    async def asyncTearDown(self) -> None:
        for fixture in self._fixtures:
            await fixture.stop()

    async def test_success_persists_user_and_final_assistant_messages(self) -> None:
        fixture = self._fixture(_AnswerGraph())

        answer = await fixture.service.ask(
            session_id=fixture.session.id, question="hello", sender="user"
        )
        messages = fixture.messages.items[fixture.session.id]

        self.assertEqual("assistant", answer.message.role)
        self.assertEqual(["system", "human", "assistant"], [message.role for message in messages])
        self.assertEqual([1, 2, 3], [message.seq for message in messages])

    async def test_provider_failure_keeps_user_message_without_failure_message(self) -> None:
        fixture = self._fixture(_FailingGraph())

        with self.assertRaises(AgentExecutionError) as raised:
            await fixture.service.ask(
                session_id=fixture.session.id, question="hello", sender="user"
            )

        messages = fixture.messages.items[fixture.session.id]
        self.assertEqual(["system", "human"], [message.role for message in messages])
        self.assertEqual(fixture.session.id, raised.exception.details["session_id"])

    async def test_missing_tool_result_is_left_for_projection_not_persistence(self) -> None:
        call = ToolCall(id="call-1", name="execute_mcp", arguments={"mcp": "rag"})
        fixture = self._fixture(_AnswerGraph())
        old = Message.create(
            session_id=fixture.session.id,
            seq=2,
            message=ModelMessage.assistant(content="", tool_calls=(call,)),
            metadata={"kind": MessageKind.ASSISTANT_TOOL_CALL},
        )
        await fixture.messages.seed(old)

        await fixture.service.ask(session_id=fixture.session.id, question="continue", sender="user")
        messages = fixture.messages.items[fixture.session.id]

        # 持久化层不再自动补齐 synthetic tool result；协议缺口由投影层修复。
        self.assertEqual(
            ["system", "assistant", "human", "assistant"],
            [message.role for message in messages],
        )
        self.assertNotIn("synthetic", messages[2].metadata)

    async def test_graph_receives_only_the_fixed_meta_tools(self) -> None:
        graph = _AnswerGraph()
        fixture = self._fixture(graph)

        await fixture.service.ask(session_id=fixture.session.id, question="hello", sender="user")

        self.assertEqual((), graph.tools)

    async def test_real_graph_runs_explicit_context_and_persistence_steps(self) -> None:
        graph = AgentGraph(
            max_turns=4,
            model=_OneTurnAnswerModel(),
            tool_runner=DirectTestToolRunner(),
        )
        fixture = self._fixture(graph)

        answer = await fixture.service.ask(
            session_id=fixture.session.id,
            question="hello through the real graph",
            sender="user",
        )

        self.assertEqual("assistant", answer.message.role)
        self.assertEqual("real graph answer", answer.message.content)
        messages = fixture.messages.items[fixture.session.id]
        self.assertEqual(["system", "human", "assistant"], [item.role for item in messages])
        self.assertEqual([1, 2, 3], [item.seq for item in messages])

    async def test_agent_service_ask_does_not_rebuild_prompt(self) -> None:
        fixture = self._fixture(_AnswerGraph())
        initial_system = fixture.messages.items[fixture.session.id][0]

        for round_idx in range(5):
            await fixture.service.ask(
                session_id=fixture.session.id,
                question=f"question {round_idx}",
                sender="user",
            )

        current_messages = fixture.messages.items[fixture.session.id]
        self.assertEqual(initial_system.content, current_messages[0].content)
        self.assertEqual("system", current_messages[0].role)


class _OneTurnAnswerModel:
    async def ainvoke(
        self, *, messages, tools, tool_choice=None, max_output_tokens=None
    ) -> ModelTurn:
        assert messages[0].role == "system"
        assert messages[-1].role == "human"
        return ModelTurn(
            message=ModelMessage.assistant(content="real graph answer"),
            tool_calls=(),
        )
