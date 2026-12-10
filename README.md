# AgentDesk

AgentDesk 是一个运行在终端里的 **coding agent**：围绕本地代码工作区读取和搜索文件、
编辑代码、执行命令，并通过主代理与子代理协作完成任务。支持会话历史、工具权限审批、
上下文压缩，以及可选的 MCP、Skills 和长期记忆。

CLI 与 Agent 运行时在同一进程内运行；会话与消息保存在本地 SQLite，
无需独立后端或外部数据库。模型请求连接配置的模型服务，MCP 按需连接外部工具。

## 快速开始

需要 Python **3.11 或 3.12**，使用 [uv](https://docs.astral.sh/uv/) 管理环境。

```bash
git clone https://github.com/UshioNoa-28/agent.git
cd agent
cp .agent-desk/settings.json.example .agent-desk/settings.json
```

编辑 `.agent-desk/settings.json`，填写 `model` 中的模型 id、`base_url` 和 `api_key`，
并将示例权限规则中的路径改为实际项目路径，然后启动：

```bash
uv run agentdesk
```

至少需要一个模型配置。MCP 和 Skills 可选，长期记忆默认关闭。

## 当前能力

| 能力 | 实现 |
| --- | --- |
| 代码操作 | `read_file`、`edit_file`、`bash` |
| 多代理协作 | 定义子代理、发送消息、查询状态、等待回复；主代理协调任务 |
| 扩展工具 | 发现、加载和执行 MCP 工具；按需加载 Skill |
| 人机交互 | 终端事件展示、工具审批、`ask_user`、取消当前任务 |
| 会话与上下文 | 会话/消息持久化、模型上下文预算、历史投影与压缩 |
| 长期记忆 | 可选的用户级/项目级文件记忆，记录与笔记整理分离 |

外部 Hook 功能暂缓实现；工作流中的生命周期节点目前是内部流程边界。

## 架构

### 运行链路

```mermaid
flowchart TD
    CLI[终端 CLI] --> Client[LocalApiClient]
    Client --> Service[AgentService]
    Service --> Runtime[AgentRuntimeManager]
    Runtime --> Main[主代理 Actor]
    Runtime --> Sub[子代理 Actor]
    Main --> Graph[LangGraph 工作流]
    Sub --> Graph
    Graph --> Context[ContextManager：上下文准备与压缩]
    Graph --> Model[LangChain 模型适配器]
    Graph --> Permission[权限检查与交互审批]
    Permission --> Tools[Meta Tools]
    Tools --> Workspace[文件与 Bash]
    Tools --> Extensions[MCP / Skills]
    Tools --> Runtime
    Graph --> Persistence[持久化 Hook：after_model / after_tool]
    Context --> DB[(SQLite：会话与消息)]
    Persistence --> DB
```

CLI 的 `LocalApiClient` 经 `cli/runtime_thread.py` 的专用线程持有 asyncio 事件循环与
`AgentBootstrap` 启停序列；dict 载荷形状集中在 `cli/payloads.py`，异常到状态码的映射
集中在 `cli/errors.py`。UI 调用经本地客户端进入应用服务，运行时事件再回传到终端。

**运行时调度与 LangGraph 分工不同：** `AgentRuntimeManager` 负责代理身份、消息路由和 Actor 生命周期；
LangGraph 负责单个代理的一轮模型调用与工具执行。用户请求通过 RPC / `ask_stream` 驱动主代理，
代理间任务与回复通过异步任务投递。

单个代理的工作流为：

```text
before_model → model_turn → after_model
      ↑                         ├─ 无工具调用 → on_stop → 结束
      │                         ↓ 有工具调用
      └─ after_tool ← execute_tools ← before_tool
```

`after_model` 在需要调用工具时进入 `before_tool`，否则进入 `on_stop`。
上下文准备与压缩委托给 `ContextManager`，原始消息写入由注册在
`after_model` / `after_tool` 的内置持久化 Hook 完成，工具执行前经过权限检查。
模型、工具和运行时通过端口接口协作。

### 代码分层

| 目录 | 职责 | 主要入口 |
| --- | --- | --- |
| `cli/` | 终端交互、命令、事件显示与本地客户端 | `app.py`、`local_client.py`、`payloads.py` |
| `agent/domain/` | 消息、工具、权限、模型档案等领域类型与规则 | `messages.py`、`tools.py`、`multi_agent.py` |
| `agent/application/` | 用例服务、Agent 图、上下文管理、持久化和记忆整理 | `services/`、`graph/`、`context/`、`persistence/`、`memory/` |
| `agent/application/ports/` | 接口契约（Protocol），由用例层拥有：模型、运行时、工具、存储与上下文/持久化/图管理的边界 | `model/`、`runtime/`、`tools/`、`services/`、`repositories/`、`context/` |
| `agent/infrastructure/` | 模型、本地运行时、SQLite、MCP、Skills、文件和命令工具的具体实现 | `model/`、`runtime/`、`db/`、`metatools/` |
| `agent/container/` | Dishka Provider 与依赖装配 | `composition.py` |
| `agent/bootstrap.py` | 配置预热、数据库建表、MCP 连接与资源释放 | `AgentBootstrap` |
| `tests/` | 业务、适配器和端到端局部链路测试 | `test_*.py` |
| `evals/` | 评估相关资源 | — |
| `docs/` | 专题说明与设计草案 | — |

整体采用端口与适配器分层：契约声明在用例层（`application/ports/`），应用层组织
业务流程，基础设施提供实现，组合根完成注入。同一份契约的实现可以落在两处：
需要隔离的外部能力（模型、本地运行时、SQLite 仓储、MCP、Skills、文件与锁）
由 `infrastructure/` 实现；用例自身的边界（上下文管理、上下文压缩、持久化管理、
Agent 图）由 `application/` 自己实现。应用层自己的用例服务（Session、Message、
Permission、Agent、Token 计数、记忆整理）不再各配一个同形接口，组合根与调用方
直接使用具体类，Dishka 的注册键就是类本身。依赖箭头全部指向内层：`application/`
对 `infrastructure/` 的导入为零，`infrastructure/` 只依赖 `application/ports/`
里的契约。

新增能力时，优先沿现有边界扩展：工具实现放入 `infrastructure/metatools/` 并在
`container/metatools.py` 注册；业务流程放入 `application/`；需要暴露的契约放入
`application/ports/`。APP 作用域用于共享资源，REQUEST 作用域用于请求服务与数据库工作单元。

### 数据与状态

- **会话与消息**：默认保存在 `data/agentdesk.db`，启动时按 SQLAlchemy 模型创建缺失的表。
- **模型上下文**：从持久化消息准备和投影，按当前模型的窗口预算触发压缩。
- **长期记忆**：用户级 `~/.agent-desk/.memory/` 和项目级 `.agent-desk/.memory/`，
  采用待整理日志、笔记与索引；不存入会话数据库。
- **进程内状态**：Actor、事件流和交互等待由运行时管理。
- **文件锁**：会话驾驶权默认位于 `data/locks/`，多个 CLI 进程共享同一锁目录时，
  同一会话只允许一个窗口驾驶。记忆整理的锁跟着被保护的资源，位于各记忆层根目录下
  的 `.locks/`；因此从不同 workspace 起跑、但共享同一用户记忆目录的进程会正确互斥。

## 配置

项目配置从 workspace 根开始发现，缺省为进程当前目录，可用 `WORKSPACE_ROOT` 指定。
沿父目录查找 `.agent-desk/`，并纳入用户目录配置，近层级优先。

| 路径 / 配置段 | 用途 |
| --- | --- |
| `.agent-desk/settings.json` → `model` | 按模型 id 配置连接、窗口、输出上限与可选协议参数；首个条目为默认模型 |
| `.agent-desk/settings.json` → `permissions` | `mode` 和 `allow` / `ask` / `deny` 规则，支持工具与作用范围匹配 |
| `.agent-desk/settings.json` → `memory.enabled` | 是否启用长期记忆，默认 `false` |
| `.agent-desk/mcp.json` | `mcpServers` 映射；服务器配置包含用于路由的 `description`，可用 `enabled` 控制启用 |
| `.agent-desk/skills/<name>/SKILL.md` | front matter 包含与目录一致的 `name` 和 `description` |

默认权限模式下，未匹配规则的工具调用需要审批。审批可选择本次允许、项目内持续允许、
拒绝；持续允许会把规则写入 workspace 层的 `settings.json`。
MCP 配置缺失或加载失败时跳过对应层，Skills 缺失时不加载；没有模型条目则启动失败。

运行时参数由环境变量与 `config/env/agent.env`、`config/env/agent.env.local` 提供，
如 `MAX_TURNS`、`WORKSPACE_ROOT`、`SESSION_LOCK_DIR`；进程环境变量优先。
数据库连接可通过 `DATABASE_URL` 设置，目前仅支持 SQLite。
`WORKSPACE_ROOT` 控制项目配置发现，不会自动改变进程当前目录或默认数据库相对路径。

`StartupConfig.load()` 在启动入口读取运行时、数据库和日志设置，并将 workspace、
数据库文件和锁目录解析为绝对路径，同时确定记忆使用的 home。CLI 与运行时共享这份
配置；建表和业务读写使用容器内同一个数据库引擎。运行中修改这些环境变量
不会重新定位资源，需重启应用生效。模型、MCP 和 Skills 仍由各自模块加载项目配置。

## 打包与安装

项目使用 setuptools，发行包名为 `anna-agent`，安装后的命令名为 `agentdesk`。

```bash
uv build
uv tool install --from ./dist/anna_agent-0.1.0-py3-none-any.whl anna-agent
```

安装后，在目标代码项目中创建 `.agent-desk/settings.json` 并配置模型，运行：

```bash
agentdesk
```

数据库表定义随包分发，安装到其他目录也能自动建库。

## 开发与验证

```bash
uv run python -m pytest
uv run ruff check .
```

仅验证运行时生命周期、不启动 CLI UI：

```bash
uv run python -m agent
```

这个入口启动后持续运行，使用 Ctrl+C 退出；同样需要模型配置。

数据库不使用迁移系统。修改 `agent/infrastructure/db/models.py` 的已有表结构后，
退出应用并删除对应 SQLite 数据库及其 `-wal`、`-shm` 文件，再启动重建。
`create_all()` 只创建缺失的表，不更新已有表结构；本项目不保留旧数据兼容。
