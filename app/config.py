cat << 'EOF' > app/config.py
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    openai_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "all-MiniLM-L6-v2"
    qdrant_url: str = ":memory:"
    similarity_threshold: float = 0.45

    class Config:
        env_file = ".env"

settings = Settings()
EOF
