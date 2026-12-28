"""Configuration loading and path resolution helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProjectConfig:
    """Typed view of project settings loaded from YAML."""

    root: Path
    app_name: str
    app_subtitle: str
    default_threshold: float
    raw_data_path: Path
    model_artifact_path: Path
    metrics_artifact_path: Path
    training: dict[str, Any]
    low_risk_max: float
    moderate_risk_max: float
    top_message_terms: int
    top_global_terms: int


def load_config(config_path: str | Path | None = None) -> ProjectConfig:
    """Load configuration from YAML and resolve relative paths against project root."""
    root = get_project_root()
    resolved_config = Path(config_path) if config_path else root / "config" / "settings.yaml"
    if not resolved_config.is_absolute():
        resolved_config = root / resolved_config

    with resolved_config.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle)

    paths = raw["paths"]
    app = raw["app"]
    tiers = raw["risk_tiers"]
    explain = raw["explainability"]

    def resolve(rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else root / p

    return ProjectConfig(
        root=root,
        app_name=str(app["name"]),
        app_subtitle=str(app["subtitle"]),
        default_threshold=float(app["default_threshold"]),
        raw_data_path=resolve(paths["raw_data"]),
        model_artifact_path=resolve(paths["model_artifact"]),
        metrics_artifact_path=resolve(paths["metrics_artifact"]),
        training=dict(raw["training"]),
        low_risk_max=float(tiers["low_max"]),
        moderate_risk_max=float(tiers["moderate_max"]),
        top_message_terms=int(explain["top_message_terms"]),
        top_global_terms=int(explain["top_global_terms"]),
    )
