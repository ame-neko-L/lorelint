"""Read-only, sandboxed repository tools exposed to the agent."""

from __future__ import annotations

import csv
import fnmatch
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


class ToolError(Exception):
    """A tool call that the sandbox refuses or cannot complete."""


@dataclass
class ToolOutcome:
    output: str
    truncated: bool = False
    error: str | None = None


@dataclass
class ToolTelemetry:
    calls: int = 0
    errors: int = 0
    truncated: int = 0
    chars_returned: int = 0
    by_name: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "errors": self.errors,
            "truncated": self.truncated,
            "chars_returned": self.chars_returned,
            "by_name": dict(self.by_name),
        }


TEXT_SUFFIXES = {".md", ".txt", ".json", ".csv", ".yaml", ".yml", ".xml"}


class RepoToolchain:
    """Read-only tools confined to one repository root.

    Every path argument is resolved and must stay inside the root, including
    after symlink resolution. Each successful output is truncated to
    `output_limit` characters so one call cannot blow the context budget.
    """

    def __init__(self, root: str | Path, output_limit: int = 3_500) -> None:
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise ToolError(f"repository root is not a directory: {root}")
        self.output_limit = output_limit
        self.telemetry = ToolTelemetry()

    def resolve_inside(self, relative: str) -> Path:
        if relative is None:
            raise ToolError("path is required")
        raw = str(relative).strip()
        if raw == "":
            raw = "."
        if "\x00" in raw:
            raise ToolError("path contains a null byte")
        candidate = Path(raw)
        if candidate.is_absolute():
            raise ToolError(f"absolute paths are not allowed: {raw}")
        resolved = (self.root / candidate).resolve()
        if not self._is_inside(resolved):
            raise ToolError(f"path escapes repository root: {raw}")
        return resolved

    def _is_inside(self, path: Path) -> bool:
        try:
            path.relative_to(self.root)
        except ValueError:
            return False
        return True

    def relpath(self, path: Path) -> str:
        return path.resolve().relative_to(self.root).as_posix()

    def list_files(self, subdir: str = "") -> str:
        target = self.resolve_inside(subdir or ".")
        if not target.exists():
            raise ToolError(f"directory not found: {subdir}")
        if not target.is_dir():
            raise ToolError(f"not a directory: {subdir}")
        rows: list[str] = []
        for path in sorted(target.rglob("*")):
            if not path.is_file():
                continue
            if not self._is_inside(path.resolve()):
                continue
            if any(part.startswith(".") for part in path.relative_to(self.root).parts):
                continue
            rel = self.relpath(path)
            rows.append(f"{rel}\t{path.stat().st_size}")
        if not rows:
            return "(no files)"
        return "path\tbytes\n" + "\n".join(rows)

    def search_text(self, pattern: str, glob: str = "*") -> str:
        if not pattern:
            raise ToolError("pattern is required")
        try:
            regex = re.compile(pattern)
        except re.error:
            regex = re.compile(re.escape(pattern))
        hits: list[str] = []
        for path in sorted(self.root.rglob("*")):
            if not path.is_file() or not self._is_inside(path.resolve()):
                continue
            rel = self.relpath(path)
            if any(part.startswith(".") for part in Path(rel).parts):
                continue
            if not (
                fnmatch.fnmatch(rel, glob)
                or fnmatch.fnmatch(path.name, glob)
                or fnmatch.fnmatch(rel, f"*/{glob}")
            ):
                continue
            if path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                continue
            for index, line in enumerate(lines, start=1):
                if regex.search(line):
                    hits.append(f"{rel}:{index}: {line.rstrip()}")
        if not hits:
            return "(no matches)"
        return "\n".join(hits)

    def read_lines(self, path: str, start_line: int = 1, end_line: int | None = None) -> str:
        target = self._existing_file(path)
        lines = target.read_text(encoding="utf-8").splitlines()
        start = int(start_line)
        end = int(end_line) if end_line is not None else len(lines)
        if start < 1:
            raise ToolError("start_line must be >= 1")
        if end < start:
            raise ToolError("end_line must be >= start_line")
        if start > len(lines):
            raise ToolError(f"start_line {start} is past end of file ({len(lines)} lines)")
        end = min(end, len(lines))
        rendered = [f"{number}|{lines[number - 1]}" for number in range(start, end + 1)]
        header = f"{self.relpath(target)} lines {start}-{end} of {len(lines)}"
        return header + "\n" + "\n".join(rendered)

    def parse_data_file(self, path: str) -> str:
        target = self._existing_file(path)
        suffix = target.suffix.lower()
        text = target.read_text(encoding="utf-8")
        if suffix == ".json":
            trailing = ""
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                # Real repositories often keep prose notes after an otherwise valid JSON value.
                stripped = text.lstrip("\ufeff \t\r\n")
                try:
                    data, end = json.JSONDecoder().raw_decode(stripped)
                except json.JSONDecodeError:
                    raise ToolError(f"invalid JSON: {exc}") from exc
                trailing = stripped[end:].strip()
                if not trailing:
                    raise ToolError(f"invalid JSON: {exc}") from exc
            pretty = json.dumps(data, ensure_ascii=False, indent=2)
            note = "\n[note: ignored trailing non-JSON text]" if trailing else ""
            return f"{self.relpath(target)} (json)\n{pretty}{note}"
        if suffix == ".csv":
            reader = csv.reader(io.StringIO(text))
            rows = list(reader)
            rendered = ["\t".join(row) for row in rows]
            return f"{self.relpath(target)} (csv, {len(rows)} rows)\n" + "\n".join(rendered)
        raise ToolError(f"parse_data_file supports .json and .csv only, got {suffix or 'no suffix'}")

    def _existing_file(self, path: str) -> Path:
        target = self.resolve_inside(path)
        if not target.exists():
            raise ToolError(f"file not found: {path}")
        if not target.is_file():
            raise ToolError(f"not a file: {path}")
        if not self._is_inside(target.resolve()):
            raise ToolError(f"path escapes repository root: {path}")
        return target

    def dispatch(self, name: str, arguments: dict[str, Any] | None) -> ToolOutcome:
        args = dict(arguments or {})
        handlers: dict[str, Callable[..., str]] = {
            "list_files": self.list_files,
            "search_text": self.search_text,
            "read_lines": self.read_lines,
            "parse_data_file": self.parse_data_file,
        }
        self.telemetry.calls += 1
        self.telemetry.by_name[name] = self.telemetry.by_name.get(name, 0) + 1
        handler = handlers.get(name)
        if handler is None:
            self.telemetry.errors += 1
            message = f"unknown tool: {name}"
            return ToolOutcome(output=message, error=message)
        try:
            output = handler(**args)
        except ToolError as exc:
            self.telemetry.errors += 1
            return ToolOutcome(output=f"ERROR: {exc}", error=str(exc))
        except TypeError as exc:
            self.telemetry.errors += 1
            message = f"bad arguments for {name}: {exc}"
            return ToolOutcome(output=f"ERROR: {message}", error=message)
        truncated = False
        if len(output) > self.output_limit:
            output = output[: self.output_limit] + "\n...[truncated]"
            truncated = True
            self.telemetry.truncated += 1
        self.telemetry.chars_returned += len(output)
        return ToolOutcome(output=output, truncated=truncated)


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files under a subdirectory of the game repository.",
            "parameters": {
                "type": "object",
                "properties": {"subdir": {"type": "string", "description": "Relative directory, default repo root."}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_text",
            "description": "Search text files with a regular expression. Returns path:line: text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "glob": {"type": "string", "description": "Filename glob, default *."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_lines",
            "description": "Read an inclusive 1-indexed line range. Output lines are prefixed with N|.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "parse_data_file",
            "description": "Parse a JSON or CSV data file and return a readable dump.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
]
