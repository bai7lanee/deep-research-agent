"""D12 第 1 步：研究任务的账本（research_tasks 表）。

    uv run pytest tests/test_research_task.py -x

表建好后还要写迁移，否则 tests/test_migrations.py 会红：测试库是按 models.py 直接建的，真实的 PostgreSQL 不是。
"""

import asyncio

import pytest
from sqlalchemy import Text
from sqlalchemy.exc import IntegrityError

from app import models
from tests.db_helpers import make_test_db

COLUMNS = {"id", "question", "status", "report", "error", "created_at"}


@pytest.fixture
def Task():
    if not hasattr(models, "ResearchTask"):
        pytest.fail("app/models.py 里还没有 ResearchTask 这个类")
    return models.ResearchTask


def test_table_and_columns(Task):
    assert Task.__tablename__ == "research_tasks"
    missing = COLUMNS - {c.name for c in Task.__table__.columns}
    assert not missing, f"还缺这几列：{missing}"


def test_new_task_only_needs_question(Task, tmp_path):
    """刚提交的那一刻，手里只有问题。其余的要么有默认值，要么允许为空。"""
    sm = make_test_db(tmp_path / "t.db")

    async def go():
        async with sm() as s:
            a, b = Task(question="问题一"), Task(question="问题二")
            s.add_all([a, b])
            await s.commit()
            ids = a.id, b.id
        async with sm() as s:  # 换一个窗口再读，确认真的写进了库
            return ids, await s.get(Task, ids[0])

    (id_a, id_b), row = asyncio.run(go())
    assert isinstance(id_a, str) and len(id_a) == 32, "id 要由 new_task_id 生成"
    assert id_a != id_b, "两张小票编号一样：default 要给函数名 new_task_id，不要加括号（加了括号只会调用一次）"
    assert row.question == "问题一"
    assert row.status == "running", "刚建好的任务应该是 running"
    assert row.report is None and row.error is None, "还没做完，报告和错误都应该是空的"
    assert row.created_at is not None


def test_which_columns_can_be_empty(Task):
    cols = Task.__table__.columns
    for name in ("question", "status", "created_at"):
        assert not cols[name].nullable, f"{name} 任何时候都应该有值，不该允许为空"
    for name in ("report", "error"):
        assert cols[name].nullable, f"刚提交时 {name} 还没有内容，要允许为空"


def test_columns_are_long_enough(Task):
    """SQLite 不检查长度，PostgreSQL 会：超长直接报错。所以在这里查设计，不靠写入来发现。"""
    cols = Task.__table__.columns
    for name in ("question", "report", "error"):
        assert isinstance(cols[name].type, Text), f"{name} 的长度说不准（D9 的报告有一万多字），用 Text"
    for name, longest in (("id", 32), ("status", len("waiting_confirm"))):
        length = cols[name].type.length
        assert length is None or length >= longest, f"{name} 最长 {longest} 个字符，{length} 放不下"


# ─────────────── 第 7 步（幂等）：idempotency_key 这一列 ───────────────


def save_two(Task, tmp_path, key_a, key_b):
    """先后存两张小票，各自盖章。"""
    sm = make_test_db(tmp_path / "t.db")

    async def go():
        for key in (key_a, key_b):
            async with sm() as s:
                s.add(Task(question="问题", idempotency_key=key))
                await s.commit()

    asyncio.run(go())


def test_key_column(Task):
    cols = Task.__table__.columns
    assert "idempotency_key" in cols, "ResearchTask 还没有 idempotency_key 这一列"
    col = cols["idempotency_key"]
    assert col.nullable, "提交时可以不带编号（比如在 /docs 里手动试），要允许为空"
    assert col.type.length is None or col.type.length >= 36, "常见的编号是 36 位的 UUID，要放得下"


def test_key_same_key_rejected(Task, tmp_path):
    with pytest.raises(IntegrityError):
        save_two(Task, tmp_path, "k1", "k1")


def test_key_different_or_empty_ok(Task, tmp_path):
    save_two(Task, tmp_path, "k1", "k2")
    (tmp_path / "t.db").unlink()
    save_two(Task, tmp_path, None, None)  # 都没带编号：不算重复
