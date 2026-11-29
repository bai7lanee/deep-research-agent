"""（脚手架）启动 API 服务。D5 遗留 D：解决 Windows 上 psycopg 和事件循环的冲突。

为什么不直接 uv run uvicorn app.main:app？
  D5 在命令行试跑时，我们用 asyncio.run(..., loop_factory=asyncio.SelectorEventLoop) 换掉了 Windows 默认的
  ProactorEventLoop（psycopg 的异步模式在它上面跑不起来）。
  但用 uvicorn 命令启动时，【事件循环是 uvicorn 造的】，不是我们 —— 它在 Windows 上默认造的就是 Proactor，
  存档员一连 Postgres 就报错。
  所以反过来：由我们自己造好 Selector 循环，再把 uvicorn 放进去跑。就像 D5 那样，只是被放进循环里的
  从 _main() 换成了 uvicorn 的 server.serve()。

启动：uv run python -m app.serve          （默认 127.0.0.1:8000，文档页 http://127.0.0.1:8000/docs）
     uv run python -m app.serve --port 8010
（这种启动方式不支持 --reload，改完代码要 Ctrl+C 再重新启动。）
"""

import asyncio
import sys

import uvicorn


def check_event_loop() -> None:
    """在 main.py 的 lifespan 里调用：如果有人还是用 uvicorn 命令启动，给一句看得懂的报错，而不是 psycopg 的那句。"""
    if sys.platform == "win32" and isinstance(asyncio.get_running_loop(), asyncio.ProactorEventLoop):
        raise RuntimeError("Windows 上请用 `uv run python -m app.serve` 启动（psycopg 不能在 ProactorEventLoop 上跑）")


def main() -> None:
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8000
    server = uvicorn.Server(uvicorn.Config("app.main:app", host="127.0.0.1", port=port))
    asyncio.run(server.serve(), loop_factory=asyncio.SelectorEventLoop)


if __name__ == "__main__":
    main()
