from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Base settings for project."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    db_path: Path = Field(
        default=Path("jobs.db"),
    )
    worker_count: int = Field(default=2, ge=1)
    max_batch_size: int = Field(default=1000, ge=1)
    log_level: str = Field(default="INFO")
