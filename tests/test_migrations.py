"""D5 遗留 B：迁移脚本和模型要对得上。

坑：测试库是用 create_all 按【模型】直接建表的，所以只改 models.py、忘了写迁移，其他测试照样全绿，
    真实的 PostgreSQL 却还是旧表，一落库就报 column "reasoning_content" does not exist。
这个测试反过来：只按【迁移脚本】建一个 SQLite 库，再和模型比一比，缺了哪一列就报出来。
"""

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text

from app.models import Base


def run_alembic(tmp_path, monkeypatch, *steps):
    """在一个临时 SQLite 库上执行 alembic 命令。steps 是 (命令, 参数) 或者一个"在两条命令之间做点事"的函数。"""
    url = f"sqlite:///{tmp_path / 'm.db'}"
    # env.py 从 get_settings().database_url 读地址，并且用的是异步引擎，所以给它异步驱动 aiosqlite
    monkeypatch.setenv("DATABASE_URL", url.replace("sqlite://", "sqlite+aiosqlite://"))
    from app.config import get_settings
    get_settings.cache_clear()
    cfg = Config("alembic.ini")
    try:
        for step in steps:
            step(cfg, url) if callable(step) else getattr(command, step[0])(cfg, *step[1:])
    finally:
        get_settings.cache_clear()
    return url


def test_migrations_match_models(tmp_path, monkeypatch):
    url = run_alembic(tmp_path, monkeypatch, ("upgrade", "head"))
    insp = inspect(create_engine(url))
    for table in Base.metadata.sorted_tables:
        in_db = {c["name"] for c in insp.get_columns(table.name)}
        in_model = {c.name for c in table.columns}
        assert in_model <= in_db, f"{table.name} 表缺列 {in_model - in_db}：改了 models.py，记得生成并检查迁移脚本"


def test_autogenerate_ignores_checkpointer_tables(tmp_path, monkeypatch):
    """库里多一张存档员的表时，autogenerate 不应该生成 drop_table（env.py 里的 include_name 过滤器）。
    alembic check：拿模型和库对比，只要还能生成任何迁移操作就报错。"""

    def add_checkpointer_table(cfg, url):
        with create_engine(url).begin() as conn:
            conn.execute(text("CREATE TABLE checkpoints (thread_id TEXT PRIMARY KEY)"))

    run_alembic(tmp_path, monkeypatch, ("upgrade", "head"), add_checkpointer_table, ("check",))
