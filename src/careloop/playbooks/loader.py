"""Playbook loader: `skills/<name>/SKILL.md` files with YAML frontmatter.

Frontmatter fields:
    name               unique id (must match the directory name)
    description        one line, shown in the console
    agent              domain agent that executes it (falls back to `general` if not registered)
    schedule           5-field cron, evaluated in the configured timezone (omit for rule-only skills)
    approval_required  output must go through the clinician approval queue (default: true)
    audience           patient | clinician (default: patient)
    scope              patient (adopted per patient) | global (system job, e.g. consolidation)
    active_for_days    adoption expires after N days (e.g. the 7-day post-discharge follow-up)
    settings           default per-patient settings, overridable at adoption time
The markdown body is the playbook's instructions; `{setting}` placeholders are filled per patient.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from apscheduler.triggers.cron import CronTrigger
from pydantic import BaseModel, Field, field_validator

log = logging.getLogger(__name__)

_FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?(.*)\Z", re.S)
_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{1,63}$")


_DOW = ["sun", "mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def _dow_token(token: str) -> str:
    if token == "*" or token.startswith("*/"):
        return token
    step = ""
    if "/" in token:
        token, step = token.split("/", 1)
        step = "/" + step
    parts = token.split("-")
    if all(p.isdigit() for p in parts):
        if any(int(p) > 7 for p in parts):
            raise ValueError(f"day-of-week out of range: {token}")
        return "-".join(_DOW[int(p)] for p in parts) + step
    return token + step


def cron_trigger(expr: str, tz: str, *, end_date: datetime | None = None) -> CronTrigger:
    """CronTrigger from a *standard* crontab expression (weekday 0/7 = Sunday)."""
    fields = expr.split()
    if len(fields) != 5:
        raise ValueError(f"cron expression needs 5 fields, got {len(fields)}: {expr!r}")
    minute, hour, day, month, dow = fields
    dow = ",".join(_dow_token(t) for t in dow.split(","))
    return CronTrigger(minute=minute, hour=hour, day=day, month=month, day_of_week=dow, end_date=end_date, timezone=tz)


class PlaybookError(ValueError):
    pass


class Playbook(BaseModel):
    name: str
    description: str
    agent: str | None = None
    schedule: str | None = None
    approval_required: bool = True
    audience: Literal["patient", "clinician"] = "patient"
    scope: Literal["patient", "global"] = "patient"
    active_for_days: int | None = Field(default=None, ge=1, le=365)
    settings: dict[str, Any] = Field(default_factory=dict)
    body: str = ""
    path: str | None = None

    @field_validator("name")
    @classmethod
    def _valid_name(cls, v: str) -> str:
        if not _NAME.match(v):
            raise ValueError("name must be lowercase kebab-case")
        return v

    @field_validator("schedule")
    @classmethod
    def _valid_cron(cls, v: str | None) -> str | None:
        if v is None:
            return None
        try:
            cron_trigger(v, "UTC")
        except ValueError as exc:
            raise ValueError(f"invalid cron expression {v!r}: {exc}") from exc
        return v

    @property
    def schedulable(self) -> bool:
        return self.schedule is not None and self.scope == "patient"

    def render(self, settings: dict[str, Any] | None = None) -> str:
        """Instructions with per-patient settings substituted (unknown placeholders are left intact)."""
        values = {**self.settings, **(settings or {})}

        class _Safe(dict):
            def __missing__(self, key: str) -> str:
                return "{" + key + "}"

        try:
            return self.body.format_map(_Safe(values))
        except (ValueError, IndexError):  # literal braces in the markdown
            return self.body

    def public(self) -> dict[str, Any]:
        return self.model_dump(exclude={"body", "path"})


def parse_playbook(text: str, path: str | None = None) -> Playbook:
    m = _FRONTMATTER.match(text)
    if not m:
        raise PlaybookError(f"{path or 'playbook'}: missing YAML frontmatter")
    try:
        meta = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError as exc:
        raise PlaybookError(f"{path or 'playbook'}: invalid YAML frontmatter: {exc}") from exc
    if not isinstance(meta, dict):
        raise PlaybookError(f"{path or 'playbook'}: frontmatter must be a mapping")
    try:
        return Playbook(**meta, body=m.group(2).strip(), path=path)
    except Exception as exc:
        raise PlaybookError(f"{path or 'playbook'}: {exc}") from exc


def load_playbooks(skills_dir: str | Path) -> dict[str, Playbook]:
    """Load every `<dir>/*/SKILL.md`. Raises PlaybookError on invalid files or duplicate names."""
    root = Path(skills_dir)
    playbooks: dict[str, Playbook] = {}
    if not root.is_dir():
        log.warning("skills directory %s does not exist", root)
        return playbooks
    for skill_file in sorted(root.glob("*/SKILL.md")):
        pb = parse_playbook(skill_file.read_text(encoding="utf-8"), str(skill_file))
        if pb.name != skill_file.parent.name:
            raise PlaybookError(f"{skill_file}: name {pb.name!r} does not match directory {skill_file.parent.name!r}")
        if pb.name in playbooks:
            raise PlaybookError(f"duplicate playbook name {pb.name!r}")
        playbooks[pb.name] = pb
    return playbooks
