"""
Core configuration using Pydantic Settings.
All values are read from environment variables or .env file.
"""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # App
    app_name: str = "AFRIS"
    app_version: str = "1.0.0"
    debug: bool = False
    log_level: str = "INFO"

    # Database
    database_url: str = "postgresql+asyncpg://afris:afris@localhost:5432/afris"
    database_pool_size: int = 10
    database_max_overflow: int = 20

    # Vector Store
    vector_store_type: str = "chroma"           # "chroma" | "faiss"
    chroma_host: str = "localhost"
    chroma_port: int = 8001
    chroma_collection: str = "afris_knowledge"
    faiss_index_path: str = "./data/faiss_index"

    # LLM
    llm_provider: str = "ollama"           # "openai" | "anthropic" | "ollama" | "google" | "huggingface"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-3-5-sonnet-20241022"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    google_api_key: str = ""                    # Google AI Studio API key
    google_model: str = "gemini-2.0-flash"      # or gemini-1.5-pro, gemini-2.5-pro, etc.
    huggingface_api_token: str = ""
    huggingface_model: str = "gpt2"
    huggingface_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 2048

    # External APIs
    opencorporates_api_key: str = ""
    news_api_key: str = ""
    sanctions_csv_path: str = "./data/sanctions.csv"

    # Redis / Celery
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    # MLflow
    mlflow_tracking_uri: str = "http://localhost:5001"
    mlflow_experiment_name: str = "afris-risk-scoring"

    # Security
    secret_key: str = "CHANGE_ME_IN_PRODUCTION"
    api_key_header: str = "X-API-Key"
    allowed_api_keys: list[str] = []

    # Risk Scoring Thresholds
    risk_low_threshold: int = 25
    risk_medium_threshold: int = 50
    risk_high_threshold: int = 75
    high_amount_threshold: float = 100_000.0
    very_high_amount_threshold: float = 1_000_000.0

    @property
    def risk_level_map(self) -> dict:
        return {
            "LOW": (0, self.risk_low_threshold),
            "MEDIUM": (self.risk_low_threshold, self.risk_medium_threshold),
            "HIGH": (self.risk_medium_threshold, self.risk_high_threshold),
            "CRITICAL": (self.risk_high_threshold, 100),
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
