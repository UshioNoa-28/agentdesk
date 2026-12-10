"""基于一次性子进程 + stdin/stdout JSON 的外部 Hook 执行器。"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agent.core.application.hooks import HookBus, HookContributor
from agent.core.domain.hooks import (
    AfterModelHookContext,
    AfterToolHookContext,
    BeforeModelHookContext,
    BeforeToolHookContext,
    HookContext,
    HookStage,
    OnStopHookContext,
    TurnEndHookContext,
)
from agent.core.domain.model_messages import ToolCall
from agent.core.domain.tools import ToolResult
from agent.modules.hooks.domain.models import HookConfigEntry, HookExecutionError


class SubprocessHookRunner:
    """一次性子进程 Hook 执行器：stdin 传 JSON，按 stdout JSON 与 exit_code 写回上下文。"""

    def __init__(self, *, cwd: Path | None = None) -> None:
        self._cwd = cwd

    async def execute(self, entry: HookConfigEntry, context: HookContext) -> None:
        if isinstance(context, AfterToolHookContext) and not context.run_hooks:
            return
        if entry.matcher is not None and isinstance(
            context, (BeforeToolHookContext, AfterToolHookContext)
        ):
            if re.search(entry.matcher, context.call.name) is None:
                return

        payload = _serialize_context(entry.stage, context)
        stdin_bytes = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        proc = await _spawn(entry.command, cwd=self._cwd)
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(stdin_bytes),
                timeout=entry.timeout_ms / 1000.0,
            )
        except TimeoutError as exc:
            proc.kill()
            await proc.wait()
            raise HookExecutionError(
                f"Hook command timed out after {entry.timeout_ms}ms: {entry.command!r}"
            ) from exc

        stdout_text = stdout_bytes.decode("utf-8", errors="replace").strip()
        stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
        returncode = proc.returncode

        if returncode == 2:
            _apply_exit_block(
                entry=entry,
                context=context,
                stdout_text=stdout_text,
                stderr_text=stderr_text,
            )
            return

        if returncode != 0:
            detail = stderr_text or stdout_text or f"exit code {returncode}"
            raise HookExecutionError(
                f"Hook command failed ({entry.stage.value}, exit={returncode}): {detail}"
            )

        if not stdout_text:
            return
        response = _parse_json_object(stdout_text, entry=entry)
        _apply_json_response(context=context, response=response)


class SubprocessHookContributor(HookContributor):
    """将 ``settings.json`` 加载的外部脚本 Hook 批量注册到 ``HookBus``。"""

    def __init__(
        self,
        entries: Sequence[HookConfigEntry],
        runner: SubprocessHookRunner,
    ) -> None:
        self._entries = tuple(entries)
        self._runner = runner

    def register(self, bus: HookBus) -> None:
        for index, entry in enumerate(self._entries):
            hook_name = entry.name or f"subprocess.{entry.stage.value}.{index}"
            handler = _make_handler(self._runner, entry)
            bus.register(
                entry.stage,
                handler,
                priority=entry.priority,
                name=hook_name,
            )


def _make_handler(runner: SubprocessHookRunner, entry: HookConfigEntry):
    async def _handler(context: HookContext) -> None:
        await runner.execute(entry, context)

    return _handler


async def _spawn(
    command: str | tuple[str, ...],
    *,
    cwd: Path | None,
) -> asyncio.subprocess.Process:
    try:
        if isinstance(command, str):
            return await asyncio.create_subprocess_shell(
                command,
                cwd=str(cwd) if cwd is not None else None,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        return await asyncio.create_subprocess_exec(
            *command,
            cwd=str(cwd) if cwd is not None else None,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        raise HookExecutionError(f"Failed to start hook command {command!r}: {exc}") from exc


def _serialize_context(stage: HookStage, context: HookContext) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "stage": stage.value,
        "session_id": context.session_id,
        "turns": context.turns,
        "is_subagent": context.is_subagent,
        "scratch": dict(context.scratch),
    }
    if isinstance(context, BeforeModelHookContext):
        payload.update({
            "message_count": len(context.messages),
            "tools": [
                {"name": tool.name, "description": tool.description}
                for tool in context.tools
            ],
            "skills": [
                {
                    "name": skill.name,
                    "description": skill.description,
                    "path": getattr(skill, "path", ""),
                }
                for skill in context.skills
            ],
            "mcps": [
                {"name": mcp.name, "description": mcp.description}
                for mcp in context.mcps
            ],
        })
    elif isinstance(context, AfterModelHookContext):
        usage_payload = (
            {
                "input_tokens": context.usage.input_tokens,
                "output_tokens": context.usage.output_tokens,
                "total_tokens": context.usage.total_tokens,
            }
            if context.usage is not None
            else None
        )
        payload.update({
            "assistant_content": context.assistant_message.content,
            "pending_tool_calls": [
                {"id": call.id, "name": call.name, "arguments": dict(call.arguments)}
                for call in context.pending_tool_calls
            ],
            "usage": usage_payload,
        })
    elif isinstance(context, BeforeToolHookContext):
        payload.update({
            "tool_call": {
                "id": context.call.id,
                "name": context.call.name,
                "arguments": dict(context.call.arguments),
            },
            "blocked": context.blocked,
        })
    elif isinstance(context, AfterToolHookContext):
        payload.update({
            "tool_call": {
                "id": context.call.id,
                "name": context.call.name,
                "arguments": dict(context.call.arguments),
            },
            "result": {"content": context.result.content},
        })
    elif isinstance(context, OnStopHookContext):
        payload.update({
            "assistant_content": (
                context.assistant_message.content if context.assistant_message else ""
            ),
        })
    elif isinstance(context, TurnEndHookContext):
        payload.update({
            "final_message": {
                "id": context.final_message.id,
                "seq": context.final_message.seq,
                "content": context.final_message.content,
                "metadata": dict(context.final_message.metadata),
            },
        })
    return payload


def _parse_json_object(stdout_text: str, *, entry: HookConfigEntry) -> dict[str, Any]:
    try:
        parsed = json.loads(stdout_text)
    except json.JSONDecodeError as exc:
        raise HookExecutionError(
            f"Hook command returned invalid JSON ({entry.stage.value}): {exc}"
        ) from exc
    if not isinstance(parsed, dict):
        raise HookExecutionError(
            f"Hook command JSON output must be an object ({entry.stage.value})"
        )
    return parsed


def _apply_exit_block(
    *,
    entry: HookConfigEntry,
    context: HookContext,
    stdout_text: str,
    stderr_text: str,
) -> None:
    reason = stderr_text
    if stdout_text:
        data = _parse_json_object(stdout_text, entry=entry)
        for key in ("reason", "block_reason", "continue_prompt", "message"):
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                reason = value.strip()
                break

    if isinstance(context, BeforeToolHookContext):
        context.block(reason or f"Blocked by hook: {context.call.name}")
        return
    if isinstance(context, (BeforeModelHookContext, AfterModelHookContext)):
        context.abort_reason = reason or f"Aborted by {entry.stage.value} hook"
        context.stop_propagation = True
        return
    if isinstance(context, OnStopHookContext):
        context.request_continue(reason or "Please continue and verify your work.")
        return
    raise HookExecutionError(
        f"Hook stage {entry.stage.value!r} does not support exit code 2 interception"
    )


def _apply_json_response(
    *,
    context: HookContext,
    response: dict[str, Any],
) -> None:
    scratch_updates = response.get("scratch_updates")
    if scratch_updates is not None:
        if not isinstance(scratch_updates, dict):
            raise HookExecutionError("Hook 'scratch_updates' must be an object")
        context.scratch.update(scratch_updates)

    if response.get("stop_propagation") is True:
        context.stop_propagation = True

    if isinstance(context, BeforeModelHookContext):
        fragments = response.get("append_system_fragments")
        if fragments is not None:
            if not isinstance(fragments, list) or not all(
                isinstance(item, str) for item in fragments
            ):
                raise HookExecutionError(
                    "Hook 'append_system_fragments' must be a list of strings"
                )
            context.append_system_fragments.extend(fragments)
        abort_reason = response.get("abort_reason")
        if isinstance(abort_reason, str) and abort_reason.strip():
            context.abort_reason = abort_reason.strip()
        return

    if isinstance(context, AfterModelHookContext):
        abort_reason = response.get("abort_reason")
        if isinstance(abort_reason, str) and abort_reason.strip():
            context.abort_reason = abort_reason.strip()
        return

    if isinstance(context, BeforeToolHookContext):
        updated_args = response.get("updated_arguments")
        if updated_args is not None:
            if not isinstance(updated_args, dict):
                raise HookExecutionError("Hook 'updated_arguments' must be an object")
            context.call = ToolCall(
                id=context.call.id,
                name=context.call.name,
                arguments=dict(updated_args),
            )
        block_flag = response.get("block")
        block_reason = response.get("block_reason")
        if block_flag is not None and not isinstance(block_flag, bool):
            raise HookExecutionError("Hook 'block' must be a boolean")
        if block_reason is not None and not isinstance(block_reason, str):
            raise HookExecutionError("Hook 'block_reason' must be a string")
        if block_flag is True or (isinstance(block_reason, str) and block_reason.strip()):
            reason = (
                (block_reason.strip() if isinstance(block_reason, str) else "")
                or str(response.get("reason") or "").strip()
                or f"Blocked by hook: {context.call.name}"
            )
            context.block(
                reason,
                stop_propagation=bool(response.get("stop_propagation", True)),
            )
        return

    if isinstance(context, AfterToolHookContext):
        updated_content = response.get("updated_content")
        if updated_content is not None:
            if not isinstance(updated_content, str):
                raise HookExecutionError("Hook 'updated_content' must be a string")
            context.result = ToolResult(content=updated_content)
        return

    if isinstance(context, OnStopHookContext):
        prompt = response.get("continue_prompt")
        if prompt is not None:
            if not isinstance(prompt, str) or not prompt.strip():
                raise HookExecutionError("Hook 'continue_prompt' must be a non-empty string")
            context.request_continue(
                prompt,
                stop_propagation=bool(response.get("stop_propagation", True)),
            )


__all__ = [
    "HookExecutionError",
    "SubprocessHookContributor",
    "SubprocessHookRunner",
]
