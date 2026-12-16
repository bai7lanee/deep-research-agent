"""D6-2：首页 GET / 把 app/static/index.html 送给浏览器。

    uv run pytest tests/test_frontend.py -v

前端的 JS（handleEvent、conversation_id）没有自动测试，靠真机验收：启动服务器，浏览器里跑多轮对话。
"""

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

INDEX = Path(__file__).resolve().parent.parent / "app" / "static" / "index.html"


def test_home_serves_index_html():
    r = TestClient(app).get("/")
    assert r.status_code == 200, "GET / 要返回页面（还没写这个接口时是 404）"
    assert r.headers["content-type"].startswith("text/html"), "浏览器要知道这是网页"
    assert r.text == INDEX.read_text(encoding="utf-8"), "送出去的就是 app/static/index.html 本身"


def test_home_not_in_api_docs():
    paths = TestClient(app).get("/openapi.json").json()["paths"]
    assert "/" not in paths, "页面不是给程序调用的 API，不要出现在 /docs 里（装饰器加 include_in_schema=False）"
    assert "/chat/stream" in paths
