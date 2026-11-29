import asyncio
from logging.config import fileConfig

from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from alembic import context

# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

# Interpret the config file for Python logging.
# This line sets up loggers basically.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# ── D4 改动（脚手架）────────────────────────────────────────────────
# 1. 告诉 Alembic"表应该长什么样"：读 app/models.py 里所有继承 Base 的类。
#    autogenerate 会拿它和数据库里"现在长什么样"做对比，差多少就生成多少迁移代码。
# 2. 数据库地址不写死在 alembic.ini 里，而是和 app 共用 config.py 的 database_url（只维护一处）。
from app.config import get_settings
from app.models import Base

target_metadata = Base.metadata
config.set_main_option("sqlalchemy.url", get_settings().database_url)
# ────────────────────────────────────────────────────────────────────

# ── D5 遗留 B（脚手架）：只管我们自己的表 ───────────────────────────
# 同一个库里还住着存档员（LangGraph checkpointer）自己建的 4 张表：checkpoints、checkpoint_blobs、
# checkpoint_writes、checkpoint_migrations。它们不在 models.py 里，autogenerate 一对比，
# 会以为"设计图上没有 = 该拆掉"，生成 drop_table，一执行存档就全没了。
# 这个过滤器告诉 Alembic：models.py 里没有的表，当它不存在，既不建也不拆。
def include_name(name, type_, parent_names) -> bool:
    if type_ == "table":
        return name in target_metadata.tables
    return True
# ────────────────────────────────────────────────────────────────────

# other values from the config, defined by the needs of env.py,
# can be acquired:
# my_important_option = config.get_main_option("my_important_option")
# ... etc.


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode.

    This configures the context with just a URL
    and not an Engine, though an Engine is acceptable
    here as well.  By skipping the Engine creation
    we don't even need a DBAPI to be available.

    Calls to context.execute() here emit the given string to the
    script output.

    """
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        include_name=include_name,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata, include_name=include_name)

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """In this scenario we need to create an Engine
    and associate a connection with the context.

    """

    connectable = async_engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""

    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
