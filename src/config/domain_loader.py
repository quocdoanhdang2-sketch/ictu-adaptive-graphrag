"""Domain-Agnostic Transfer Architecture Loader (Axis 5).

Decouples domain-specific terminology, normative filtering keywords,
``user_profile`` context schemas, and honest-fallback messages into standalone
YAML files under ``configs/domains/<domain_id>.yaml``. Switching to a new
legal domain (e.g., Vietnamese Labor Law) requires only setting
``ACTIVE_DOMAIN=labor_law_template``.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

DEFAULT_DOMAINS_DIR = Path("configs/domains")
DEFAULT_ACTIVE_DOMAIN = "ictu"


class ProfileFieldSpec(BaseModel):
    label: str
    allowed_values: list[str] = Field(default_factory=list)
    default: str = ""


class DomainConfig(BaseModel):
    domain_id: str
    domain_name: str
    organization: str
    language: str = "vi"
    default_tenant_id: str = "shared"
    hierarchy_levels: list[str] = Field(default_factory=list)
    abbreviations: dict[str, str] = Field(default_factory=dict)
    normative_keywords: list[str] = Field(default_factory=list)
    noise_keywords: list[str] = Field(default_factory=list)
    user_profile_schema: dict[str, ProfileFieldSpec] = Field(default_factory=dict)
    fallback_message: str
    citation_format: str = "[{doc_id} — Điều {dieu}, Khoản {khoan}]"


class DomainConfigLoader:
    """Loads and applies domain-specific YAML configs selected via ``ACTIVE_DOMAIN``."""

    def __init__(self, domains_dir: Path = DEFAULT_DOMAINS_DIR) -> None:
        self.domains_dir = domains_dir
        self._cache: dict[str, DomainConfig] = {}

    def list_available_domains(self) -> list[str]:
        if not self.domains_dir.exists():
            return []
        return sorted(p.stem for p in self.domains_dir.glob("*.yaml"))

    def load(self, domain_id: str | None = None, *, use_cache: bool = True) -> DomainConfig:
        resolved_id = (domain_id or os.getenv("ACTIVE_DOMAIN") or DEFAULT_ACTIVE_DOMAIN).strip()
        if use_cache and resolved_id in self._cache:
            return self._cache[resolved_id]

        cfg_path = self.domains_dir / f"{resolved_id}.yaml"
        if not cfg_path.exists():
            available = ", ".join(self.list_available_domains()) or "(none)"
            raise FileNotFoundError(
                f"Domain config '{resolved_id}' not found at {cfg_path}. Available: {available}"
            )

        raw: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        config = DomainConfig.model_validate(raw)
        if use_cache:
            self._cache[resolved_id] = config
        return config

    @staticmethod
    def expand_abbreviations(text: str, config: DomainConfig) -> str:
        """Expand domain abbreviations in text using word-boundary replacement."""
        if not text or not config.abbreviations:
            return text
        out = text
        # Replace longer abbreviations first to avoid partial overlaps (e.g. HBKKHT before KKHT).
        for abbr, full in sorted(config.abbreviations.items(), key=lambda kv: len(kv[0]), reverse=True):
            pattern = re.compile(rf"(?<!\w){re.escape(abbr)}(?!\w)")
            out = pattern.sub(full, out)
        return out

    @staticmethod
    def is_normative_document(title_or_text: str, config: DomainConfig) -> bool:
        """Classify whether a document title/snippet matches the domain's normative scope."""
        lower = (title_or_text or "").lower()
        if any(noise.lower() in lower for noise in config.noise_keywords):
            return False
        if not config.normative_keywords:
            return True
        return any(kw.lower() in lower for kw in config.normative_keywords)

    @staticmethod
    def normalize_user_profile(
        raw_profile: dict[str, str] | None,
        config: DomainConfig,
    ) -> dict[str, str]:
        """Filter and fill defaults for ``user_profile`` according to the active domain schema."""
        raw = raw_profile or {}
        normalized: dict[str, str] = {}
        for field_name, spec in config.user_profile_schema.items():
            val = str(raw.get(field_name, "")).strip()
            if val:
                normalized[field_name] = val
            elif spec.default:
                normalized[field_name] = spec.default
        return normalized


def load_active_domain(
    domain_id: str | None = None,
    domains_dir: Path = DEFAULT_DOMAINS_DIR,
) -> DomainConfig:
    """Convenience helper to load the currently active domain config."""
    return DomainConfigLoader(domains_dir=domains_dir).load(domain_id=domain_id)
