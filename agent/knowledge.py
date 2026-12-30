from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.domain import AgentState, utc_now
from agent.memory.service import MemoryService


README = """# OpenCore run knowledge

This folder is the harness's working knowledge base inside the current GitHub
Actions run. It is git-ignored, so it never leaks into task pull requests.

Files:
- `memory.md` — compact snapshot of durable memory carried in from state.
- `open-work.md` — latest scan of incomplete work from tasks, goals, reports,
  repository signals, control state, and knowledge notes.
- `journal.md` — append-only loop journal (planning, tasks, model failover,
  idle rescans).
- `notes/` — markdown notes written by the task model during this run. The
  harness ingests them into durable memory after each cycle.

The `knowledge/` folder is uploaded as an Actions artifact at the end of every
shift and is reconstructed from durable state at the start of the next one.
"""


def _clip(value: Any, limit: int) -> str:
    text = "" if value is None else str(value)
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."


class KnowledgeBase:
    """Run-local knowledge folder that mirrors durable state and model notes."""

    def __init__(self, root: Path | str, directory: str = "knowledge") -> None:
        self.root = Path(root).resolve()
        configured = Path(directory)
        self.path = configured if configured.is_absolute() else self.root / configured
        self.notes_dir = self.path / "notes"
        self.relative = (
            str(self.path.relative_to(self.root))
            if self.path.is_relative_to(self.root)
            else str(self.path)
        )

    def prepare(self) -> None:
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        readme = self.path / "README.md"
        if not readme.exists():
            readme.write_text(README, encoding="utf-8")
        for name in ("memory.md", "open-work.md", "journal.md"):
            target = self.path / name
            if not target.exists():
                target.write_text("", encoding="utf-8")

    def append_journal(self, message: str) -> None:
        try:
            self.prepare()
            line = f"- {utc_now()} — {' '.join(str(message).split())[:2000]}\n"
            with (self.path / "journal.md").open("a", encoding="utf-8") as handle:
                handle.write(line)
        except OSError:
            pass

    def note_files(self) -> list[Path]:
        if not self.notes_dir.is_dir():
            return []
        files = [
            path
            for path in self.notes_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in {".md", ".txt"}
        ]
        files.sort(key=lambda item: item.stat().st_mtime, reverse=True)
        return files[:50]

    def notes_index(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        for path in self.note_files():
            try:
                raw = path.read_bytes()
            except OSError:
                continue
            entries.append(
                {
                    "file": str(path.relative_to(self.path)),
                    "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest()[:16],
                }
            )
        return entries

    def ingest_notes(self, memory: MemoryService, limit_files: int = 20, limit_chars: int = 6000) -> int:
        """Copy model-authored notes into durable memory; returns new records."""
        try:
            self.prepare()
        except OSError:
            return 0
        files = self.note_files()[:limit_files]
        if not files:
            return 0
        try:
            existing = {
                (record.category, record.content.strip(), record.source.strip())
                for record in memory.store.load().memory
            }
        except Exception:
            return 0
        added = 0
        for path in files:
            try:
                if path.stat().st_size > 100_000:
                    continue
                content = path.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
            if not content:
                continue
            content = _clip(content, limit_chars)
            source = f"knowledge/notes/{path.relative_to(self.notes_dir)}"
            key = ("knowledge", content.strip(), source.strip())
            # Memory records are keyed by (category, content, source); skip notes
            # already ingested so a steady knowledge folder does not write state
            # on every loop cycle.
            if key in existing:
                continue
            try:
                memory.remember(
                    "knowledge",
                    content,
                    confidence="unverified",
                    source=source,
                    metadata={"file": path.name},
                )
            except (ValueError, OSError):
                continue
            existing.add(key)
            added += 1
        return added

    def sync_state(
        self,
        state: AgentState,
        scan: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        try:
            self.prepare()
        except OSError:
            return
        memory_lines = ["# Durable memory snapshot", "", f"Updated: `{utc_now()}`", ""]
        categories = ("identity", "goal", "long_term", "working", "knowledge", "episodic")
        records = sorted(
            state.memory,
            key=lambda record: (record.category, record.updated_at),
        )
        for category in categories:
            selected = [record for record in records if record.category == category]
            if not selected:
                continue
            memory_lines.append(f"## {category.title()} ({len(selected)})")
            for record in selected[-40:]:
                source = record.source or "internal"
                memory_lines.append(
                    f"- [{record.confidence}] {_clip(record.content, 1200)} (source: {source})"
                )
            memory_lines.append("")
        if extra:
            memory_lines.extend(["## Run", "```json", json.dumps(extra, indent=2, sort_keys=True)[:4000], "```", ""])
        try:
            (self.path / "memory.md").write_text(
                "\n".join(memory_lines) + "\n", encoding="utf-8"
            )
        except OSError:
            pass

        open_lines = ["# Open work scan", "", f"Updated: `{utc_now()}`", ""]
        if scan:
            tasks = scan.get("tasks", {})
            open_lines.append(f"- Pending ready: {len(tasks.get('pending_ready', []))}")
            open_lines.append(f"- Pending delayed: {len(tasks.get('pending_delayed', []))}")
            open_lines.append(f"- In progress: {len(tasks.get('in_progress', []))}")
            open_lines.append(f"- Blocked: {len(tasks.get('blocked', []))}")
            open_lines.append(f"- Waiting for approval: {len(tasks.get('waiting_for_approval', []))}")
            open_lines.append(f"- Failed (terminal): {len(tasks.get('failed', []))}")
            open_lines.append("")
            for label in (
                "pending_ready",
                "pending_delayed",
                "in_progress",
                "blocked",
                "waiting_for_approval",
                "failed",
            ):
                items = tasks.get(label, [])
                if not items:
                    continue
                open_lines.append(f"## {label.replace('_', ' ').title()}")
                for item in items[:25]:
                    open_lines.append(
                        f"- [{_clip(item.get('priority'), 6)}] {_clip(item.get('title'), 300)} "
                        f"(`{_clip(item.get('id'), 60)}`)"
                        + (f" — {_clip(item.get('last_error'), 300)}" if item.get("last_error") else "")
                    )
                open_lines.append("")
            goals = scan.get("goals", [])
            if goals:
                open_lines.append("## Active goals")
                for goal in goals:
                    open_lines.append(
                        f"- {_clip(goal.get('title'), 300)} (progress {goal.get('progress')}%)"
                    )
                open_lines.append("")
            reports = scan.get("reports", {})
            plan = reports.get("last_next_shift_plan") or []
            if plan:
                open_lines.append("## Last shift next plan")
                open_lines.extend(f"- {_clip(value, 500)}" for value in plan[:20])
                open_lines.append("")
            repos = scan.get("repositories", {})
            for key, title in (
                ("open_pull_requests", "Open pull requests"),
                ("open_issues", "Open GitHub issues"),
                ("failing_workflows", "Recent failing workflows"),
                ("opencore_branches", "OpenCore branches"),
            ):
                items = repos.get(key, [])
                if not items:
                    continue
                open_lines.append(f"## {title}")
                for item in items[:15]:
                    open_lines.append(f"- {_clip(json.dumps(item, sort_keys=True), 600)}")
                open_lines.append("")
            notes = scan.get("knowledge_notes", [])
            if notes:
                open_lines.append("## Knowledge notes")
                for note in notes[:20]:
                    open_lines.append(
                        f"- `{_clip(note.get('file'), 200)}` ({note.get('bytes')} bytes, sha {note.get('sha256')})"
                    )
                open_lines.append("")
        else:
            open_lines.append("No scan recorded yet.")
        try:
            (self.path / "open-work.md").write_text(
                "\n".join(open_lines) + "\n", encoding="utf-8"
            )
        except OSError:
            pass
        try:
            index = {
                "updated_at": utc_now(),
                "directory": self.relative,
                "notes": self.notes_index(),
                "scan_generated_at": (scan or {}).get("generated_at"),
                "extra": extra or {},
            }
            (self.path / "index.json").write_text(
                json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        except OSError:
            pass

    def context(self, limit: int = 6000) -> str:
        """Render compact knowledge context for the planner prompt."""
        parts: list[str] = []
        try:
            notes = self.notes_index()
        except Exception:
            notes = []
        if notes:
            parts.append(
                "KNOWLEDGE NOTES FILES: "
                + ", ".join(f"{item['file']} ({item['bytes']} bytes)" for item in notes[:20])
            )
        try:
            journal = (self.path / "journal.md").read_text(encoding="utf-8")
        except OSError:
            journal = ""
        if journal.strip():
            tail = "\n".join(journal.strip().splitlines()[-12:])
            parts.append("RECENT RUN JOURNAL:\n" + tail)
        return _clip("\n\n".join(parts), limit)
