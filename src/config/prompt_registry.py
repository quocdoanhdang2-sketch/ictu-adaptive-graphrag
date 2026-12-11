"""Versioned Prompt Registry for ICTU Adaptive GraphRAG (Phase 1 Upgrade).

Loads versioned agent prompt templates from ``configs/prompts/<version>/agents.yaml``
controlled by ``PROMPT_VERSION`` (default: ``v1``).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROMPTS_ROOT = Path(__file__).resolve().parents[2] / "configs" / "prompts"


@lru_cache(maxsize=8)
def load_prompt_registry(version: str = "v1") -> dict[str, Any]:
    """Load and cache a versioned prompt registry YAML file."""
    safe_ver = version.strip() or "v1"
    path = PROMPTS_ROOT / safe_ver / "agents.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Prompt registry not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "agents" not in data:
        raise ValueError(f"Invalid prompt registry format in {path}")
    return data


def get_agent_prompt(agent_name: str, version: str | None = None) -> dict[str, Any]:
    """Return the prompt entry for ``agent_name`` from the active prompt version."""
    raw_ver = version if version is not None else os.getenv("PROMPT_VERSION", "v1")
    active_version = (raw_ver or "v1").strip() or "v1"
    registry = load_prompt_registry(active_version)
    agents: dict[str, Any] = registry.get("agents") or {}
    if agent_name not in agents:
        raise KeyError(f"Agent '{agent_name}' not found in prompt registry '{active_version}'.")
    entry = dict(agents[agent_name])
    entry.setdefault("version", active_version)
    return entry
