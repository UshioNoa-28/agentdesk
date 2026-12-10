"""Workspace Meta Tools.

Each operation lives in its own module; this package keeps the historical
``agent.core.infrastructure.metatools.workspace`` import path as a small compatibility facade.
"""

# ``os`` is intentionally imported here as a compatibility alias.  Existing
# callers/tests that patch ``agent.core.infrastructure.metatools.workspace.os.replace`` still patch
# the shared ``os`` module used by ``edit_file``.
import os  # noqa: F401

from agent.core.infrastructure.metatools.workspace._base import (
    DEFAULT_MAX_FILE_BYTES,
    DEFAULT_MAX_FILE_CHARS,
    UserPathError,  # noqa: F401
)
from agent.core.infrastructure.metatools.workspace.edit_file import (
    EDIT_FILE_DEFINITION,
    EditFileTool,
)
from agent.core.infrastructure.metatools.workspace.file_guard import (
    FileModifiedExternallyError,
    FileNotReadError,
    WorkspaceFileGuard,
)
from agent.core.infrastructure.metatools.workspace.read_file import (
    READ_FILE_DEFINITION,
    ReadFileTool,
)

__all__ = [
    "DEFAULT_MAX_FILE_BYTES",
    "DEFAULT_MAX_FILE_CHARS",
    "EDIT_FILE_DEFINITION",
    "READ_FILE_DEFINITION",
    "EditFileTool",
    "FileModifiedExternallyError",
    "FileNotReadError",
    "ReadFileTool",
    "WorkspaceFileGuard",
]
