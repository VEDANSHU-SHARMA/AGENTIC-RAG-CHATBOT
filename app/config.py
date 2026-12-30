from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    llm_model: str = "qwen2.5:7b"
    embed_model: str = "nomic-embed-text"
    alpha_vantage_api_key: str = ""
    chunk_size: int = 1000
    chunk_overlap: int = 200
    num_ctx: int = 8192
    data_dir: Path = ROOT / "data"


settings = Settings()
settings.data_dir.mkdir(exist_ok=True)
