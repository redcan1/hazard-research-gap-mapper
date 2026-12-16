"""Append-only audit log of agent tool calls, so every agent decision can be traced.

Each call is one JSON line: time, tool name, arguments, the award it was made for (if any),
whether it was served from cache, the result, and any error.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_LOG = Path(__file__).resolve().parents[3] / "data" / "processed" / "agent_tool_calls.jsonl"


class ToolCallLog:
    def __init__(self, path: Path = DEFAULT_LOG) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def record(
        self,
        tool: str,
        args: dict[str, Any],
        result: Any,
        *,
        award_id: str | None = None,
        cached: bool = False,
        error: str | None = None,
    ) -> dict[str, Any]:
        entry = {
            "time": datetime.now(UTC).isoformat(),
            "tool": tool,
            "args": args,
            "award_id": award_id,
            "cached": cached,
            "error": error,
            "result": result,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
