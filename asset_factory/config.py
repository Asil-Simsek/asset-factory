from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path("data")
    model_dir: Path = Path("models/sdxl-base-1.0")
    backend: str = "sdxl"
    offload: str = "model"
    host: str = "127.0.0.1"
    port: int = 7860
    max_attempts: int = 2
    max_pending: int = 200
    poll_seconds: float = 0.8

    @property
    def db_path(self) -> Path:
        return self.data_dir.resolve() / "factory.sqlite3"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir.resolve() / "jobs"

    @property
    def models_registry(self) -> Path:
        return self.data_dir.resolve() / "loras.json"

    @property
    def references_dir(self) -> Path:
        return self.data_dir.resolve() / "references"

    @property
    def profiles_dir(self) -> Path:
        return self.data_dir.resolve() / "art_profiles"

    @property
    def reference_model_dir(self) -> Path:
        return self.model_dir.resolve().parent / "ip-adapter-sdxl"

    def prepare(self) -> None:
        if self.backend not in {"sdxl", "demo"}:
            raise ValueError("backend must be sdxl or demo")
        if self.offload not in {"model", "sequential", "none"}:
            raise ValueError("offload must be model, sequential or none")
        if self.host not in {"127.0.0.1", "localhost"}:
            raise ValueError("V1 is local-only; do not expose it to a network")
        if not 1024 <= self.port <= 65535:
            raise ValueError("port must be between 1024 and 65535")
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
