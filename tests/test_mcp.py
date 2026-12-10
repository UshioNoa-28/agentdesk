from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

import httpx

from agent.core.domain.messages import MessageKind
from agent.core.domain.tools import ToolContext
from agent.core.infrastructure.prompt import PromptBuilder
from agent.modules.mcp import ListMcpTool, LoadMcpTool
from agent.modules.mcp.infrastructure import (
    McpRegistry,
    McpServerConfig,
    McpServerState,
    load_mcp_configuration,
)
from agent.modules.mcp.infrastructure.registry import (
    MCP_TOOL_CATALOG_FALLBACK_MAX,
    MCP_TOOL_SUMMARY_DESCRIPTION_CHARS,
    _match_tools,
    _McpToolSpec,
)

_REAL_ASYNC_CLIENT = httpx.AsyncClient
_STDIO_SERVER = str(Path(__file__).with_name("mcp_stdio_server.py"))


def _mcp_file(base: Path, content: str) -> Path:
    """在 ``base`` 下落盘一个 ``.agent-desk/mcp.json`` 测试夹具。"""

    (base / ".agent-desk").mkdir(parents=True, exist_ok=True)
    (base / ".agent-desk" / "mcp.json").write_text(content, encoding="utf-8")
    return base


class McpConfigTests(TestCase):
    def test_repository_example_ships_route_ready_descriptions(self) -> None:
        with TemporaryDirectory() as directory:
            example = Path(__file__).parents[1] / ".agent-desk" / "mcp.json.example"
            _mcp_file(Path(directory), example.read_text(encoding="utf-8"))
            config = load_mcp_configuration(Path(directory), home=Path(directory))

        self.assertEqual(("exa-search",), tuple(server.id for server in config.servers))
        self.assertTrue(all(len(server.description) > 100 for server in config.servers))
        self.assertTrue(config.servers[0].enabled)
        prompt = PromptBuilder(
            mcp_registry=SimpleNamespace(
                server_descriptions=lambda: tuple(
                    (s.id, s.description) for s in config.servers
                )
            ),
            skill_catalog=SimpleNamespace(metadata=lambda: ()),
        ).build_system_prompt()
        self.assertIn('server: "exa-search"', prompt)

    def test_stdio_entry_defaults_type_and_timeout(self) -> None:
        with TemporaryDirectory() as directory:
            _mcp_file(
                Path(directory),
                '{"mcpServers": {"local": {"description": "local", '
                '"command": "python", "args": ["-s"]}}}',
            )
            server = load_mcp_configuration(Path(directory), home=Path(directory)).servers[0]

        self.assertEqual("stdio", server.transport)
        self.assertEqual(30.0, server.timeout_seconds)
        self.assertTrue(server.enabled)
        self.assertEqual(("-s",), server.args)

    def test_streamable_http_is_an_http_alias(self) -> None:
        with TemporaryDirectory() as directory:
            _mcp_file(
                Path(directory),
                '{"mcpServers": {"rag": {"type": "streamable-http", "description": "rag", '
                '"url": "http://rag/mcp"}}}',
            )
            server = load_mcp_configuration(Path(directory), home=Path(directory)).servers[0]

        self.assertEqual("http", server.transport)
        self.assertEqual("http://rag/mcp", server.url)

    def test_memory_aliases_normalize_to_in_memory(self) -> None:
        with TemporaryDirectory() as directory:
            _mcp_file(
                Path(directory),
                '{"mcpServers": {"py": {"type": "memory", "description": "in-proc"}}}',
            )
            server = load_mcp_configuration(Path(directory), home=Path(directory)).servers[0]

        self.assertEqual("in-memory", server.transport)

    def test_description_is_required_for_routing(self) -> None:
        with TemporaryDirectory() as directory:
            _mcp_file(Path(directory), '{"mcpServers": {"x": {"command": "python"}}}')
            config = load_mcp_configuration(Path(directory), home=Path(directory))

        self.assertEqual((), config.servers)

    def test_unknown_entry_field_drops_file(self) -> None:
        with TemporaryDirectory() as directory:
            _mcp_file(
                Path(directory),
                '{"mcpServers": {"x": {"description": "d", "command": "python", '
                '"autoApprove": ["a"]}}}',
            )
            config = load_mcp_configuration(Path(directory), home=Path(directory))

        self.assertEqual((), config.servers)

    def test_url_without_type_is_an_error_not_a_stdio_guess(self) -> None:
        with TemporaryDirectory() as directory:
            _mcp_file(
                Path(directory),
                '{"mcpServers": {"x": {"description": "d", "url": "http://a/b"}}}',
            )
            config = load_mcp_configuration(Path(directory), home=Path(directory))

        self.assertEqual((), config.servers)

    def test_unsupported_type_drops_file(self) -> None:
        with TemporaryDirectory() as directory:
            _mcp_file(
                Path(directory),
                '{"mcpServers": {"x": {"type": "sse", "description": "d", '
                '"url": "http://a/b"}}}',
            )
            config = load_mcp_configuration(Path(directory), home=Path(directory))

        self.assertEqual((), config.servers)

    def test_stdio_headers_drops_file(self) -> None:
        with TemporaryDirectory() as directory:
            _mcp_file(
                Path(directory),
                '{"mcpServers": {"local": {"description": "d", "command": "python", '
                '"headers": {"x-api-key": "secret"}}}}',
            )
            config = load_mcp_configuration(Path(directory), home=Path(directory))

        self.assertEqual((), config.servers)

    def test_enabled_must_be_boolean(self) -> None:
        with TemporaryDirectory() as directory:
            _mcp_file(
                Path(directory),
                '{"mcpServers": {"x": {"description": "d", "command": "python", '
                '"enabled": "false"}}}',
            )
            config = load_mcp_configuration(Path(directory), home=Path(directory))

        self.assertEqual((), config.servers)

    def test_missing_top_level_mcp_servers_drops_file(self) -> None:
        with TemporaryDirectory() as directory:
            _mcp_file(Path(directory), '{"servers": {}}')
            config = load_mcp_configuration(Path(directory), home=Path(directory))

        self.assertEqual((), config.servers)

    def test_non_json_syntax_drops_file(self) -> None:
        with TemporaryDirectory() as directory:
            _mcp_file(Path(directory), "mcpServers: {}\n")
            config = load_mcp_configuration(Path(directory), home=Path(directory))

        self.assertEqual((), config.servers)

    def test_explicit_empty_registry_loads_zero_servers(self) -> None:
        with TemporaryDirectory() as directory:
            _mcp_file(Path(directory), '{"mcpServers": {}}')
            config = load_mcp_configuration(Path(directory), home=Path(directory))

        self.assertEqual((), config.servers)

    def test_absent_config_file_loads_zero_servers(self) -> None:
        with TemporaryDirectory() as directory:
            config = load_mcp_configuration(Path(directory), home=Path(directory))

        self.assertEqual((), config.servers)

    def test_http_headers_expand_from_environment(self) -> None:
        with TemporaryDirectory() as directory:
            _mcp_file(
                Path(directory),
                '{"mcpServers": {"exa": {"type": "http", "description": "Exa", '
                '"url": "https://mcp.exa.ai/mcp", '
                '"headers": {"x-api-key": "${EXA_API_KEY}"}}}}',
            )
            with patch.dict(os.environ, {"EXA_API_KEY": "test-exa-key"}):
                server = load_mcp_configuration(Path(directory), home=Path(directory)).servers[0]

        self.assertEqual((("x-api-key", "test-exa-key"),), server.headers)

    def test_http_headers_expand_from_dotenv_without_process_environment(self) -> None:
        with TemporaryDirectory() as directory:
            _mcp_file(
                Path(directory),
                '{"mcpServers": {"exa": {"type": "http", "description": "Exa", '
                '"url": "https://mcp.exa.ai/mcp", '
                '"headers": {"x-api-key": "${EXA_API_KEY}"}}}}',
            )
            with patch(
                "agent.modules.mcp.infrastructure.config.load_dotenv_environment",
                return_value={"EXA_API_KEY": "dotenv-exa-key"},
            ):
                previous = os.environ.pop("EXA_API_KEY", None)
                try:
                    server = load_mcp_configuration(
                        Path(directory), home=Path(directory)
                    ).servers[0]
                finally:
                    if previous is not None:
                        os.environ["EXA_API_KEY"] = previous

        self.assertEqual((("x-api-key", "dotenv-exa-key"),), server.headers)

    def test_unset_environment_variable_without_default_drops_file(self) -> None:
        with TemporaryDirectory() as directory:
            _mcp_file(
                Path(directory),
                '{"mcpServers": {"exa": {"type": "http", "description": "Exa", '
                '"url": "https://mcp.exa.ai/mcp", '
                '"headers": {"x-api-key": "${AGENTDESK_TEST_UNSET_KEY}"}}}}',
            )
            with patch(
                "agent.modules.mcp.infrastructure.config.load_dotenv_environment",
                return_value={},
            ):
                config = load_mcp_configuration(Path(directory), home=Path(directory))

        self.assertEqual((), config.servers)

    def test_broken_nearer_file_does_not_block_farther_layer(self) -> None:
        with TemporaryDirectory() as directory:
            home = Path(directory) / "home"
            project = home / "work" / "repo"
            project.mkdir(parents=True)
            _mcp_file(project, "{ not json")
            _mcp_file(
                home,
                '{"mcpServers": {"far": {"description": "far", "command": "far-cmd"}}}',
            )

            config = load_mcp_configuration(project, home=home)

        self.assertEqual(("far",), tuple(server.id for server in config.servers))

    def test_nearer_file_shadows_same_name_and_merges_other_servers(self) -> None:
        with TemporaryDirectory() as directory:
            home = Path(directory) / "home"
            project = home / "work" / "repo"
            project.mkdir(parents=True)
            _mcp_file(
                project,
                '{"mcpServers": {"shared": {"description": "near", "command": "near-cmd"}}}',
            )
            _mcp_file(
                home,
                '{"mcpServers": {"shared": {"description": "far", "command": "far-cmd"}, '
                '"extra": {"description": "extra", "command": "python"}}}',
            )

            config = load_mcp_configuration(project, home=home)

            servers = {server.id: server for server in config.servers}
            self.assertEqual(("shared", "extra"), tuple(s.id for s in config.servers))
            self.assertEqual("near", servers["shared"].description)
            self.assertIn("extra", servers)


class McpRegistryTests(IsolatedAsyncioTestCase):
    async def test_disabled_server_is_visible_but_never_started_or_advertised(self) -> None:
        registry = McpRegistry(
            (
                McpServerConfig(
                    id="disabled",
                    description="disabled server",
                    command="/missing/anna-command",
                    args=(),
                    timeout_seconds=1,
                    enabled=False,
                ),
            )
        )
        self.addAsyncCleanup(registry.close_async)

        await registry.start_all_async()
        status = registry.list_statuses()[0]

        self.assertEqual(McpServerState.DISABLED, status.state)
        self.assertIsNone(status.error)
        self.assertEqual((), registry.server_descriptions())
        self.assertEqual(McpServerState.DISABLED, (await registry.retry_async("disabled")).state)
        with self.assertRaisesRegex(ValueError, "disabled"):
            registry.list_tools(mcp="disabled", query="anything", limit=1)

    async def test_start_all_replaces_a_previous_connection_without_leaving_it_running(
        self,
    ) -> None:
        registry = McpRegistry(
            (
                McpServerConfig(
                    "python",
                    "working server",
                    sys.executable,
                    (_STDIO_SERVER,),
                    5,
                ),
            )
        )
        self.addAsyncCleanup(registry.close_async)

        await registry.start_all_async()
        first = registry._connections["python"]  # type: ignore[attr-defined]
        await registry.start_all_async()
        second = registry._connections["python"]  # type: ignore[attr-defined]

        self.assertIsNot(first, second)
        self.assertEqual(McpServerState.CONNECTED, registry.list_statuses()[0].state)
        self.assertEqual(
            "6 * 7",
            json.loads(
                (
                    await registry.execute_tool(
                        mcp="python", tool="echo", arguments={"text": "6 * 7"}
                    )
                ).content
            )["echoed"],
        )

    async def test_stdio_server_connects_discovers_and_executes_tool(self) -> None:
        registry = McpRegistry(
            (
                McpServerConfig(
                    id="python",
                    description="test",
                    command=sys.executable,
                    args=(_STDIO_SERVER,),
                    timeout_seconds=5,
                ),
            )
        )
        self.addAsyncCleanup(registry.close_async)

        await registry.start_all_async()
        status = registry.list_statuses()[0]
        tools = registry.list_tools(mcp="python", query="echo", limit=5).tools
        result = await registry.execute_tool(
            mcp="python", tool=tools[0].name, arguments={"text": "6 * 7"}
        )

        self.assertEqual(McpServerState.CONNECTED, status.state)
        self.assertEqual(1, status.tool_count)
        self.assertEqual("echo", tools[0].name)
        self.assertEqual("6 * 7", json.loads(result.content)["echoed"])

    async def test_failed_server_does_not_prevent_other_server_startup_and_can_retry(self) -> None:
        registry = McpRegistry(
            (
                McpServerConfig("bad", "bad server", "/missing/anna-command", (), 1),
                McpServerConfig(
                    "python",
                    "working server",
                    sys.executable,
                    (_STDIO_SERVER,),
                    5,
                ),
            )
        )
        self.addAsyncCleanup(registry.close_async)

        with self.assertLogs("agent.modules.mcp.infrastructure.registry", level="WARNING") as logs:
            await registry.start_all_async()
        statuses = {status.id: status for status in registry.list_statuses()}

        self.assertEqual(McpServerState.FAILED, statuses["bad"].state)
        self.assertTrue(statuses["bad"].error)
        self.assertEqual(McpServerState.CONNECTED, statuses["python"].state)
        self.assertTrue(
            any("bad" in line and "failed to connect" in line for line in logs.output),
            msg=logs.output,
        )
        self.assertEqual(McpServerState.FAILED, (await registry.retry_async("bad")).state)

    async def test_list_mcp_catalog_does_not_carry_schemas(self) -> None:
        registry = McpRegistry(
            (
                McpServerConfig(
                    "python",
                    "working server",
                    sys.executable,
                    (_STDIO_SERVER,),
                    5,
                ),
            )
        )
        self.addAsyncCleanup(registry.close_async)
        await registry.start_all_async()
        context = ToolContext(caller_session_id="s-1")

        listing = await ListMcpTool(registry).aexecute(
            {"mcp": "python", "query": "echo"},
            context=context,
        )
        payload = json.loads(listing.content)

        self.assertTrue(payload["ok"])
        self.assertTrue(payload["matched"])
        self.assertEqual(1, payload["total"])
        self.assertEqual("echo", payload["tools"][0]["name"])
        # 分层的全部意义：目录层只给名字和短描述，schema 由 load_mcp 单独付费。
        self.assertNotIn("parameters", payload["tools"][0])
        self.assertEqual(MessageKind.MCP_TOOL_DEFINITION, listing.kind)

    async def test_load_mcp_returns_schema_and_fails_each_entry_alone(self) -> None:
        registry = McpRegistry(
            (
                McpServerConfig(
                    "python",
                    "working server",
                    sys.executable,
                    (_STDIO_SERVER,),
                    5,
                ),
            )
        )
        self.addAsyncCleanup(registry.close_async)
        await registry.start_all_async()

        loaded = await LoadMcpTool(registry).aexecute(
            {
                "tools": [
                    {"mcp": "python", "tool": "echo"},
                    {"mcp": "python", "tool": "missing"},
                ]
            },
            context=ToolContext(caller_session_id="s-1"),
        )
        payload = json.loads(loaded.content)

        self.assertEqual(1, payload["loaded"])
        self.assertIn("text", payload["tools"][0]["definition"]["parameters"]["required"])
        self.assertIn("has no tool named 'missing'", payload["tools"][1]["error"])
        self.assertEqual(MessageKind.MCP_TOOL_DEFINITION, loaded.kind)

        first = registry.get_tool(mcp="python", tool="echo")
        second = registry.get_tool(mcp="python", tool="echo")
        self.assertEqual(dict(first.parameters), dict(second.parameters))

    async def test_unknown_server_is_a_structured_list_error(self) -> None:
        payload = json.loads(
            (
                await ListMcpTool(McpRegistry(())).aexecute(
                    {"mcp": "missing", "query": "anything"},
                    context=ToolContext(caller_session_id="s-1"),
                )
            ).content
        )
        self.assertFalse(payload["ok"])
        self.assertEqual("list_mcp_failed", payload["error"]["code"])

    async def test_http_server_negotiates_protocol_lists_and_calls_tool(self) -> None:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            payload = json.loads(request.content)
            method = payload["method"]
            if method == "initialize":
                result = {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "anna-rag", "version": "0.1.0"},
                }
            elif method == "notifications/initialized":
                return httpx.Response(202)
            elif method == "tools/list":
                result = {
                    "tools": [
                        {
                            "name": "search_knowledge",
                            "description": "Search indexed knowledge",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"query": {"type": "string"}},
                                "required": ["query"],
                            },
                        }
                    ]
                }
            else:
                self.assertEqual("tools/call", method)
                self.assertEqual("search_knowledge", payload["params"]["name"])
                result = {
                    "content": [{"type": "text", "text": '{"hits": []}'}],
                    "isError": False,
                }
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": payload.get("id"), "result": result},
            )

        config = McpServerConfig(
            id="rag",
            description="test RAG",
            command="",
            args=(),
            timeout_seconds=5,
            transport="http",
            url="http://rag:8200/mcp",
            headers=(("x-api-key", "test-key"),),
        )
        def client_factory(**kwargs):
            return _REAL_ASYNC_CLIENT(transport=httpx.MockTransport(handler), **kwargs)

        with patch(
            "agent.modules.mcp.infrastructure.registry.httpx.AsyncClient",
            side_effect=client_factory,
        ) as factory:
            registry = McpRegistry((config,))
            self.addAsyncCleanup(registry.close_async)
            await registry.start_all_async()
            tools = registry.list_tools(mcp="rag", query="search knowledge", limit=5).tools
            result = await registry.execute_tool(
                mcp="rag", tool=tools[0].name, arguments={"query": "policy"}
            )

        self.assertEqual('{"hits": []}', result.content)
        self.assertEqual(4, len(requests))
        for request in requests:
            self.assertEqual("test-key", request.headers["x-api-key"])
        self.assertNotIn("MCP-Protocol-Version", requests[0].headers)
        for request in requests[1:]:
            self.assertEqual("2025-06-18", request.headers["MCP-Protocol-Version"])
        self.assertNotIn("Mcp-Session-Id", requests[-1].headers)
        factory.assert_called_once()
        self.assertEqual({"x-api-key": "test-key"}, factory.call_args.kwargs["headers"])
        self.assertFalse(factory.call_args.kwargs["trust_env"])

    async def test_json_rpc_tool_error_does_not_disconnect_server(self) -> None:
        requests: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            method = payload["method"]
            requests.append(method)
            if method == "initialize":
                result = {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "serverInfo": {"name": "mock", "version": "0.1.0"},
                }
            elif method == "notifications/initialized":
                return httpx.Response(202)
            elif method == "tools/list":
                result = {"tools": [{"name": "search", "inputSchema": {"type": "object"}}]}
            else:
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": payload["id"],
                        "error": {"code": -32602, "message": "bad arguments"},
                    },
                )
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": payload.get("id"), "result": result},
            )

        config = McpServerConfig("rag", "test", "", (), 5, "http", "http://rag/mcp")
        def client_factory(**kwargs):
            return _REAL_ASYNC_CLIENT(transport=httpx.MockTransport(handler), **kwargs)

        with patch(
            "agent.modules.mcp.infrastructure.registry.httpx.AsyncClient",
            side_effect=client_factory,
        ):
            registry = McpRegistry((config,))
            self.addAsyncCleanup(registry.close_async)
            await registry.start_all_async()
            tool = registry.list_tools(mcp="rag", query="search", limit=1).tools[0]
            first = json.loads(
                (await registry.execute_tool(mcp="rag", tool=tool.name, arguments={})).content
            )
            second = json.loads(
                (await registry.execute_tool(mcp="rag", tool=tool.name, arguments={})).content
            )

        self.assertEqual("mcp_rpc_error", first["error"]["code"])
        self.assertEqual("mcp_rpc_error", second["error"]["code"])
        self.assertEqual(McpServerState.CONNECTED, registry.list_statuses()[0].state)
        self.assertEqual(2, requests.count("tools/call"))

    async def test_structured_content_is_kept_in_tool_text(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            method = payload["method"]
            if method == "initialize":
                result = {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "serverInfo": {"name": "mock", "version": "0.1.0"},
                }
            elif method == "notifications/initialized":
                return httpx.Response(202)
            elif method == "tools/list":
                result = {
                    "tools": [
                        {
                            "name": "search",
                            "inputSchema": {"type": "object"},
                        }
                    ]
                }
            else:
                hit = {
                    "document_id": "doc-1",
                    "document_name": "policy.md",
                    "chunk_index": 0,
                    "page_number": None,
                    "text": "expense policy",
                }
                result = {
                    "content": [{"type": "text", "text": json.dumps({"hits": [hit]})}],
                    "structuredContent": {"hits": [hit]},
                    "isError": False,
                }
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": payload.get("id"), "result": result},
            )

        config = McpServerConfig("rag", "test", "", (), 5, "http", "http://rag/mcp")
        def client_factory(**kwargs):
            return _REAL_ASYNC_CLIENT(transport=httpx.MockTransport(handler), **kwargs)

        with patch(
            "agent.modules.mcp.infrastructure.registry.httpx.AsyncClient",
            side_effect=client_factory,
        ):
            registry = McpRegistry((config,))
            self.addAsyncCleanup(registry.close_async)
            await registry.start_all_async()
            tool = registry.list_tools(mcp="rag", query="search", limit=1).tools[0]
            result = await registry.execute_tool(mcp="rag", tool=tool.name, arguments={})

        self.assertIn("policy.md", result.content)
        self.assertIn('"hits"', result.content)



def _spec(name: str, description: str) -> _McpToolSpec:
    """构造一条最小工具规格，只为目录层的纯函数断言服务。"""

    return _McpToolSpec(name, description, {"type": "object"})


class McpToolCatalogTests(TestCase):
    """目录层的相关性、落空兜底与规模上限。"""

    def test_hit_truncates_the_description(self) -> None:
        specs = (_spec("maps_geo", "Turn an address into coordinates. " + "x" * 300),)

        listing = _match_tools(specs, "address", 8)

        self.assertTrue(listing.matched)
        description = listing.tools[0].description
        self.assertIsNotNone(description)
        self.assertTrue(str(description).endswith("…"))
        self.assertLessEqual(len(str(description)), MCP_TOOL_SUMMARY_DESCRIPTION_CHARS)

    def test_miss_on_small_catalog_returns_every_name(self) -> None:
        specs = tuple(_spec(f"tool_{index}", "description") for index in range(3))

        # 中文 query 对上英文工具名与描述，BM25 一个词都命中不了。
        listing = _match_tools(specs, "地图", 8)

        self.assertFalse(listing.matched)
        self.assertEqual(3, listing.total)
        self.assertEqual(("tool_0", "tool_1", "tool_2"), tuple(item.name for item in listing.tools))
        self.assertIsNone(listing.tools[0].description)

    def test_miss_on_large_catalog_returns_no_names(self) -> None:
        specs = tuple(
            _spec(f"tool_{index}", "description")
            for index in range(MCP_TOOL_CATALOG_FALLBACK_MAX + 1)
        )

        listing = _match_tools(specs, "地图", 8)

        self.assertFalse(listing.matched)
        self.assertEqual(MCP_TOOL_CATALOG_FALLBACK_MAX + 1, listing.total)
        self.assertEqual((), listing.tools)

    def test_browse_without_query_is_ordered_by_name(self) -> None:
        specs = (_spec("zeta", "z"), _spec("alpha", "a"))

        listing = _match_tools(specs, None, 1)

        self.assertTrue(listing.matched)
        self.assertEqual(2, listing.total)
        self.assertEqual(("alpha",), tuple(item.name for item in listing.tools))
