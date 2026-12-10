from __future__ import annotations

from enum import StrEnum


class PermissionDecision(StrEnum):
    ALLOW = "allow"
    ALLOW_ALWAYS = "allow_always"
    REJECT = "reject"


__all__ = [
    "PermissionDecision",
]
