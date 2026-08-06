"""Configuration loading and validation for the Obsidian agent."""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel


class Config(BaseModel):
    """Typed view over ``config.yaml``."""

    vault_path: str
    index_dir: str = ".index/chroma"
    model: dict[str, Any] = {}
    embeddings: dict[str, Any] = {}
    retrieval: dict[str, Any] = {}
    crud: dict[str, Any] = {}
    server: dict[str, Any] = {}

    @property
    def vault(self) -> Path:
        """Absolute, resolved path to the Obsidian vault."""
        return Path(self.vault_path).expanduser().resolve()

    @property
    def index_path(self) -> Path:
        """Absolute, resolved path to the Chroma index directory."""
        return Path(self.index_dir).expanduser().resolve()


def load_config(path: str = "config.yaml") -> Config:
    """Load and validate the YAML configuration file."""
    config_file = Path(path).expanduser().resolve()
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")

    with config_file.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not data.get("vault_path"):
        raise ValueError("config.yaml must define a 'vault_path'")

    return Config(**data)
