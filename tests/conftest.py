"""pytest 会自动加载这个文件，这里的 fixture 所有测试文件都能用。"""

import pytest
from tenacity import wait_none

from app.tools import TOOLS, rag, web


@pytest.fixture
def clean_tools():
    """TOOLS 是全局花名册：测试里临时登记的工具，测完要撤掉，别影响其他测试。"""
    saved = dict(TOOLS)
    yield
    TOOLS.clear()
    TOOLS.update(saved)


@pytest.fixture(autouse=True)
def fast_retry(monkeypatch):
    """测试里重试不用真的等 0.5 秒、1 秒……把"两次之间等多久"改成不等。"""
    for fn in (rag.fetch_chunks, web.fetch_results):
        monkeypatch.setattr(fn.retry, "wait", wait_none())
