"""pytest 会自动加载这个文件，这里的 fixture 所有测试文件都能用。"""

import pytest

from app.tools import TOOLS


@pytest.fixture
def clean_tools():
    """TOOLS 是全局花名册：测试里临时登记的工具，测完要撤掉，别影响其他测试。"""
    saved = dict(TOOLS)
    yield
    TOOLS.clear()
    TOOLS.update(saved)
