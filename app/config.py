from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")
    deepseek_api_key: str
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-v4-flash"
    max_agent_steps: int = 8
    rag_base_url: str = "http://127.0.0.1:8001"   # TiDB 文档检索服务（tidb-doc-assistant 的 /search）
    tavily_api_key: str                            # 网页搜索（tavily.com），没有就启动失败（fail fast）
    # PostgreSQL（D4）：docker 里的 agent-pg 容器。格式：驱动://用户名:密码@地址:端口/库名
    database_url: str = "postgresql+asyncpg://agent:agent@127.0.0.1:5432/agent"

@lru_cache
def get_settings() -> Settings:
    return Settings()