"""Application configuration loaded from environment variables and YAML files."""

from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL


class Settings(BaseSettings):
    """Runtime settings for database, directories, and logging."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    db_host: str = "shared-mysql"
    db_port: int = 3306
    db_name: str = "boatrace"
    db_user: str = "boatrace_predictor"
    db_password: str = ""
    db_connect_timeout: int = 5
    data_dir: Path = Path("/app/data")
    artifact_dir: Path = Path("/app/artifacts")
    log_level: str = "INFO"

    def build_database_url(self) -> URL:
        """Build a SQLAlchemy MySQL URL using PyMySQL."""
        return URL.create(
            drivername="mysql+pymysql",
            username=self.db_user,
            password=self.db_password,
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
            query={"charset": "utf8mb4"},
        )


def load_yaml_config(path: Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML config: {path}")
    return data
