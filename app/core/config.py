from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://card:card@localhost:5432/card"
    db_pool_min_size: int = 1
    db_pool_max_size: int = 10
    db_connection_timeout: float = 2.0


settings = Settings()
