from pydantic import BaseModel
from pathlib import Path
import yaml


class Config(BaseModel):
    vault_path: str
    index_dir: str = ".index/chroma"
    model: dict
    embeddings: dict
    retrieval: dict
    crud: dict
    server: dict

    @property
    def vault(self) -> Path:
        return Path(self.vault_path).expanduser().resolve()

    @property
    def index_path(self) -> Path:
        return Path(self.index_dir).expanduser().resolve()

def load_config(path: str = "config.yaml") -> Config:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return Config(**data)
