"""Versioned prompt registry backed by Git-tracked YAML templates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    version: str
    description: str
    system: str
    user: str

    @property
    def version_tag(self) -> str:
        return f"{self.name}@{self.version}"

    def render_user(self, **kwargs: Any) -> str:
        return self.user.format(**kwargs)


class PromptRegistry:
    """Loads versioned YAML prompt definitions so every answer records its prompt_version."""

    def __init__(self, prompts_dir: Path) -> None:
        self.prompts_dir = prompts_dir
        self._cache: dict[str, PromptTemplate] = {}
        self._load_all()

    def _load_all(self) -> None:
        if not self.prompts_dir.exists():
            return
        for yaml_path in sorted(self.prompts_dir.glob("*.yaml")):
            data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            template = PromptTemplate(
                name=str(data["name"]),
                version=str(data["version"]),
                description=str(data.get("description", "")),
                system=str(data["system"]),
                user=str(data["user"]),
            )
            self._cache[template.name] = template

    def get(self, name: str) -> PromptTemplate:
        if name not in self._cache:
            raise KeyError(f"Prompt template '{name}' not found in {self.prompts_dir}")
        return self._cache[name]

    def list_versions(self) -> dict[str, str]:
        return {name: tpl.version for name, tpl in self._cache.items()}
