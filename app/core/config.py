"""
app/core/config.py
──────────────────
Centralised settings loaded from environment / .env file.
All other modules import from here — never read os.environ directly.
"""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # LLM
    llm_provider: str = "gemini"
    gemini_api_key: str = "gemini-placeholder"
    llm_model: str = "gemini-2.5-flash"

    # Database
    sqlite_db_path: str = "./hr_engine.db"

    # Security
    secret_key: str = "dev-secret-key-change-in-production"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60

    # App
    debug: bool = False
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance (instantiated once at startup)."""
    return Settings()
