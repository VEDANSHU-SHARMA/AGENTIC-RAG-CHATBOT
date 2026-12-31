"""Application configuration loaded from environment variables and `.env`."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings for models, chunking, context limits, and storage paths."""

    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    llm_model: str = "qwen3.5:9b"
    embed_model: str = "qwen3-embedding:0.6b"
    alpha_vantage_api_key: str = ""
    chunk_size: int = 1000
    chunk_overlap: int = 200
    history_limit: int = 8000
    num_ctx: int = 8192
    api_url: str = "http://localhost:8000"
    data_dir: Path = ROOT / "data"


settings = Settings()
settings.data_dir.mkdir(exist_ok=True)
