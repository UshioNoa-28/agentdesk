"""Agent Session 用例服务实现。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from uuid import uuid4

from agent.core.application.ports.repositories import (
    SessionRepository,
    UnitOfWork,
    UnitOfWorkRunner,
)
from agent.core.domain.entities import Session
from agent.core.domain.exceptions import DomainValidationError
from agent.core.domain.interruption import (
    SuspendedItem,
    Suspension,
    SuspensionStatus,
)
from agent.core.domain.messages import Message, MessageKind
from agent.core.domain.model_messages import ModelMessage
from agent.core.domain.tools import MAIN_AGENT_ONLY_TOOL_NAMES
from agent.exceptions import (
    DomainStateError,
    SessionDeletionConflictError,
    SessionNotFoundError,
    SuspensionExpiredError,
    SuspensionNotFoundError,
)


def _is_silent_agent_inbound(message: Message) -> bool:
    """放宽版水位校验：挂起后仅允许静默入库的子代理/后台任务汇报消息。"""

    return message.role == "human" and message.metadata.get("source") == "agent"


class SessionService:
    """负责 Session 元数据、自定义 System Prompt 持久化、resume 和删除。

    默认 system prompt 是活配置（MCP/Skill/工具授权/记忆目录），不在这里
    落库——每轮由 ContextManager 现拼；只有 define_subagent 写入的自定义
    persona 属于会话本体，作为 seq=1 SYSTEM 消息持久化。
    """

    def __init__(self, *, uow_runner: UnitOfWorkRunner) -> None:
        self._uow = uow_runner

    async def create(
        self,
        *,
        title: str,
        user_id: str = "default_user",
        parent_session_id: str | None = None,
        main_session_id: str | None = None,
        allowed_tools: tuple[str, ...] = (),
        custom_system_prompt: str | None = None,
    ) -> Session:
        """创建 Session；仅自定义 System Prompt 原子落库，默认 prompt 每轮现拼。"""

        clean_title = title.strip()
        if not clean_title:
            raise DomainValidationError("Session title cannot be empty.")

        if custom_system_prompt is not None and not custom_system_prompt.strip():
            raise DomainValidationError("Custom system prompt cannot be empty.")

        if parent_session_id is not None and custom_system_prompt is not None:
            raise DomainValidationError("A resumed session cannot define a new system prompt.")

        async def _tx(uow: UnitOfWork) -> Session:
            all_sessions = await uow.sessions.list_all()
            if any(s.title == clean_title for s in all_sessions):
                raise DomainValidationError(f"Session with title '{clean_title}' already exists.")
            parent_last_seq: int | None = None
            if parent_session_id is not None:
                parent = await uow.sessions.get(parent_session_id)
                if parent is None:
                    raise SessionNotFoundError(parent_session_id)
                parent_last_seq = await uow.messages.last_seq(parent_session_id)
            if main_session_id is not None:
                main_sess = await uow.sessions.get(main_session_id)
                if main_sess is None:
                    raise SessionNotFoundError(main_session_id)
                forbidden = [
                    name for name in allowed_tools if name in MAIN_AGENT_ONLY_TOOL_NAMES
                ]
                if forbidden:
                    raise DomainValidationError(
                        "Subagent sessions cannot be granted main-agent-only tools: "
                        + ", ".join(forbidden)
                        + ". Only the main agent may use them."
                    )

            session = Session.create(
                title=clean_title,
                user_id=user_id,
                parent_session_id=parent_session_id,
                main_session_id=main_session_id,
                allowed_tools=allowed_tools,
                parent_last_seq=parent_last_seq,
            )
            await uow.sessions.add(session)

            if custom_system_prompt is not None:
                system_message = Message.create(
                    session_id=session.id,
                    seq=1,
                    message=ModelMessage.system(custom_system_prompt.strip()),
                    metadata={"kind": MessageKind.SYSTEM},
                )
                await uow.messages.add(system_message)

            return session

        return await self._uow.run(_tx)

    async def get(self, session_id: str) -> Session:
        async def _tx(uow: UnitOfWork) -> Session:
            session = await uow.sessions.get(session_id)
            if session is None:
                raise SessionNotFoundError(session_id)
            return session

        return await self._uow.run(_tx)

    async def list(self) -> list[Session]:
        async def _tx(uow: UnitOfWork) -> list[Session]:
            return await uow.sessions.list_all()

        return await self._uow.run(_tx)

    async def list_by_main_session(self, main_session_id: str) -> list[Session]:
        async def _tx(uow: UnitOfWork) -> list[Session]:
            return await uow.sessions.list_by_main_session(main_session_id)

        return await self._uow.run(_tx)

    async def inbound_last_seq(self, session_id: str) -> int:
        """该会话入站消息（role=human）的最大 seq，即消息水位。"""

        async def _tx(uow: UnitOfWork) -> int:
            return await uow.messages.inbound_last_seq(session_id)

        return await self._uow.run(_tx)

    async def create_suspension(
        self,
        *,
        session_id: str,
        notify_session_id: str,
        pending_items: Sequence[SuspendedItem],
        turns: int = 0,
        scratch: Mapping[str, object] | None = None,
        sent_to_main: bool = False,
    ) -> Suspension:
        """在单个短事务内作废该会话旧挂起、记录当前 ``anchor_seq`` 并持久化新挂起快照。"""

        async def _tx(uow: UnitOfWork) -> Suspension:
            await uow.suspensions.cancel_for_session(session_id)
            anchor_seq = await uow.messages.last_seq(session_id)
            record = Suspension(
                id=str(uuid4()),
                session_id=session_id,
                notify_session_id=notify_session_id,
                status=SuspensionStatus.SUSPENDED,
                anchor_seq=anchor_seq,
                turns=turns,
                scratch=dict(scratch or {}),
                sent_to_main=sent_to_main,
                pending_items=tuple(pending_items),
            )
            return await uow.suspensions.save(record)

        return await self._uow.run(_tx)

    async def get_suspension(self, suspend_id: str) -> Suspension | None:
        """按 ``suspend_id`` 查询挂起记录。"""

        return await self._uow.run(lambda uow: uow.suspensions.get(suspend_id))

    async def list_suspensions(self, notify_session_id: str) -> list[Suspension]:
        """查询归属指定主会话（含其子代理）的活跃挂起记录。"""

        return await self._uow.run(
            lambda uow: uow.suspensions.list_active_by_notify_session(notify_session_id)
        )

    async def claim_suspension(
        self,
        *,
        session_id: str,
        suspend_id: str,
        responses: Mapping[str, Mapping[str, object]],
    ) -> tuple[Suspension, dict[str, dict[str, object]]]:
        """校验放宽版 ``anchor_seq`` 水位与用户答复，并原子 CAS 消费挂起记录。"""

        async def _tx(uow: UnitOfWork) -> tuple[Suspension, dict[str, dict[str, object]]]:
            record = await uow.suspensions.get(suspend_id)
            if record is None or record.session_id != session_id:
                raise SuspensionNotFoundError(suspend_id)
            if record.status is not SuspensionStatus.SUSPENDED:
                raise SuspensionExpiredError(suspend_id, reason="already_consumed")

            later = await uow.messages.list_after_seq(
                session_id,
                after_seq=record.anchor_seq,
            )
            if any(not _is_silent_agent_inbound(msg) for msg in later):
                raise SuspensionExpiredError(suspend_id, reason="session_advanced")

            built = record.build_resolutions(responses)
            if not await uow.suspensions.consume(suspend_id):
                raise SuspensionExpiredError(suspend_id, reason="already_consumed")
            return record, built

        return await self._uow.run(_tx)

    async def cancel_suspensions(self, session_id: str) -> int:
        """将指定会话下所有活跃挂起置为 ``cancelled``。"""

        return await self._uow.run(lambda uow: uow.suspensions.cancel_for_session(session_id))

    async def rename(self, *, session_id: str, title: str) -> Session:
        clean_title = title.strip()
        if not clean_title:
            raise DomainValidationError("Session title cannot be empty.")

        async def _tx(uow: UnitOfWork) -> Session:
            all_sessions = await uow.sessions.list_all()
            if any(s.title == clean_title and s.id != session_id for s in all_sessions):
                raise DomainValidationError(f"Session with title '{clean_title}' already exists.")

            session = await uow.sessions.get(session_id)
            if session is None:
                raise SessionNotFoundError(session_id)
            if session.main_session_id is not None:
                raise DomainStateError("Subagent sessions cannot be renamed.")
            session.rename(clean_title)
            return await uow.sessions.save(session)

        return await self._uow.run(_tx)

    async def resume(
        self,
        *,
        session_id: str,
        title: str | None = None,
        parent_last_seq: int | None = None,
    ) -> Session:
        async def _tx(uow: UnitOfWork) -> Session:
            parent = await uow.sessions.get(session_id)
            if parent is None:
                raise SessionNotFoundError(session_id)

            all_sessions = await uow.sessions.list_all()
            existing_titles = {s.title for s in all_sessions}

            if title is not None:
                clean_title = title.strip()
                if not clean_title:
                    raise DomainValidationError("Session title cannot be empty.")
                if clean_title in existing_titles:
                    raise DomainValidationError(
                        f"Session with title '{clean_title}' already exists."
                    )
                target_title = clean_title
            else:
                base_title = f"Resume: {parent.title}"
                target_title = base_title
                counter = 2
                while target_title in existing_titles:
                    target_title = f"{base_title} ({counter})"
                    counter += 1

            if parent_last_seq is None:
                resolved_parent_seq = await uow.messages.last_seq(session_id)
            elif parent_last_seq < 1:
                raise DomainValidationError("parent_last_seq must be positive.")
            else:
                current_max = await uow.messages.last_seq(session_id)
                if parent_last_seq > current_max:
                    raise DomainValidationError(
                        f"parent_last_seq {parent_last_seq} exceeds parent session "
                        f"last seq {current_max}."
                    )
                resolved_parent_seq = parent_last_seq

            child = parent.resume(title=target_title, parent_last_seq=resolved_parent_seq)
            await uow.sessions.add(child)
            return child

        return await self._uow.run(_tx)

    async def delete(self, session_id: str) -> None:
        async def _tx(uow: UnitOfWork) -> None:
            has_children = await uow.sessions.has_children(session_id)
            if has_children:
                raise SessionDeletionConflictError(session_id=session_id, reason="children")
            await uow.messages.delete_for_session(session_id)
            deleted = await uow.sessions.delete(session_id)
            if not deleted:
                raise SessionNotFoundError(session_id)

        await self._uow.run(_tx)

    async def history(self, session_id: str) -> list[Message]:
        """读取当前 Session 可继承的祖先消息和本地消息（严格按分叉点截断）。"""

        async def _tx(uow: UnitOfWork) -> list[Message]:
            session = await uow.sessions.get(session_id)
            if session is None:
                raise SessionNotFoundError(session_id)
            chain = await self._session_chain(uow.sessions, session)
            history: list[Message] = []
            for i in range(len(chain) - 1):
                ancestor = chain[i]
                child = chain[i + 1]
                history.extend(
                    await uow.messages.list_for_session(
                        ancestor.id,
                        max_seq=child.parent_last_seq,
                    )
                )
            history.extend(await uow.messages.list_for_session(session.id))
            return history

        return await self._uow.run(_tx)

    async def _session_chain(
        self,
        sessions: SessionRepository,
        session: Session,
    ) -> list[Session]:
        chain = [session]
        parent_id = session.parent_session_id
        while parent_id is not None:
            parent = await sessions.get(parent_id)
            if parent is None:
                raise SessionNotFoundError(parent_id)
            chain.append(parent)
            parent_id = parent.parent_session_id
        chain.reverse()
        return chain


__all__ = ["SessionService"]
