"""D11 第 3 步：在命令行里真的停一次、改一次计划，再继续跑。存档用 D5 的 Postgres 存档员。

【故意】分成两条命令：第一条跑到 confirm 就结束，程序退出；第二条是一个全新的程序，靠存档接着跑。

    uv run python -m app.research_confirm start  --thread r1 "TiDB 和 MySQL 在隔离级别、在线 DDL、分区表三方面有什么区别？"
    uv run python -m app.research_confirm resume --thread r1 "1,3"      # 只留第 1、3 个；全部同意就写 ok

你来写三处：parse_reply、start_research、resume_research。其余是脚手架。
测试：uv run pytest tests/test_research_confirm.py -x
"""

import argparse
import asyncio

from langgraph.types import Command  # noqa: F401  resume_research 要用
from openai import AsyncOpenAI

from app.checkpoint import open_checkpointer
from app.research_graph import build_research_graph, initial_research_state  # noqa: F401  后者 start_research 要用


# ═══════════════════════ 你来写 ═══════════════════════


def parse_reply(text: str, plan: list[str]) -> list[str]:
    """TODO ①：把用户敲的字，变成要交给 interrupt 的答复（一个子问题列表）。

    规矩：
      - "ok"（大小写都行，前后有空格也行）→ 原计划不变
      - "1,3" → 留下第 1 个和第 3 个。编号从 1 开始；逗号中英文都行；编号两边可以有空格；重复的编号只算一次
      - 其他情况都 raise ValueError("说清楚哪里不对")：不是数字、编号超出范围、什么都没写

    例子（plan = ["隔离级别", "在线DDL", "分区表"]）：
      " OK "    → ["隔离级别", "在线DDL", "分区表"]
      "1，3"    → ["隔离级别", "分区表"]
      "2,2"     → ["在线DDL"]
      "同意"、"4"、"0"、""、"1,,3"   → ValueError

    提示：
      - 先把中文逗号换成英文逗号，再按逗号切开（字符串的 replace、split）
      - int("同意") 会抛什么异常？int(" 3 ") 呢？（可以在 python 里试一下）
      - 第 1 个子问题在列表里的下标是几？"0" 会变成下标几？Python 里那个下标取得到东西吗？
    """
    cleaned_text = text.lower().strip().replace("，", ",")
    if not cleaned_text:
        raise ValueError("什么都没写")
    if cleaned_text == "ok":
        return plan

    selected = []
    for part in cleaned_text.split(","):
        try:
            number = int(part)
        except ValueError:
            raise ValueError(f"「{part}」不是数字") from None
        if not 1 <= number <= len(plan):
            raise ValueError(f"编号 {number} 超出范围，只能写 1～{len(plan)}")
        sub_question = plan[number - 1]
        if sub_question not in selected:
            selected.append(sub_question)
    return selected


async def start_research(app, question: str, config: dict) -> dict:
    """TODO ②（一行）：第一次 ainvoke。交进去的是开单（initial_research_state），返回 ainvoke 的返回值。"""
    return await app.ainvoke(initial_research_state(question), config)


async def resume_research(app, answer: list[str], config: dict) -> dict:
    """TODO ③（一行）：第二次 ainvoke。交进去的是用户的答复（用 Command 包起来），返回 ainvoke 的返回值。"""
    return await app.ainvoke(Command(resume=answer), config)


# ═══════════════════════ 脚手架：两条命令（Claude 写） ═══════════════════════


def config_for(thread_id: str) -> dict:
    """编号前加 research-：/chat 的会话编号（"1"、"2"……）用的是同一批存档表，不加前缀会撞号。"""
    return {"configurable": {"thread_id": f"research-{thread_id}"}}


async def start_command(app, question: str, thread_id: str) -> None:
    config = config_for(thread_id)
    if (await app.aget_state(config)).values:
        # 不拦的话，新开单会合并到旧托盘上：findings 是"追加"的格子，旧资料会混进新报告
        print(f"编号 {thread_id} 已经用过了，换一个 --thread")
        return
    result = await start_research(app, question, config)
    if "__interrupt__" not in result:
        print("主编只拆出 1 个子问题，不用确认，直接回答：\n")
        print(result["report"])
        return
    print("主编的计划：")
    for i, q in enumerate(result["__interrupt__"][0].value["sub_questions"], start=1):
        print(f"  {i}. {q}")
    print("\n已停下，等你确认。接着跑（全部同意写 ok，只留一部分写编号）：")
    print(f'  uv run python -m app.research_confirm resume --thread {thread_id} "ok"')


async def resume_command(app, text: str, thread_id: str) -> None:
    config = config_for(thread_id)
    snapshot = await app.aget_state(config)
    if not snapshot.interrupts:
        print(f"编号 {thread_id} 没有在等确认：可能编号写错了，或者已经跑完了")
        return
    try:
        answer = parse_reply(text, snapshot.interrupts[0].value["sub_questions"])
    except ValueError as e:
        print(f"没看懂你的答复：{e}")  # 图还停在原处，重新执行一次 resume 就行
        return
    print(f"按这 {len(answer)} 个子问题开工：{answer}\n")
    result = await resume_research(app, answer, config)
    print(result["report"])


async def _main() -> None:
    from app.config import get_settings

    parser = argparse.ArgumentParser(description="编辑部 + 人工确认")
    parser.add_argument("command", choices=["start", "resume"])
    parser.add_argument("text", help="start：要研究的问题；resume：你的答复")
    parser.add_argument(
        "--thread", required=True, help="这次研究的编号，两条命令要一样"
    )
    args = parser.parse_args()

    s = get_settings()
    client = AsyncOpenAI(api_key=s.deepseek_api_key, base_url=s.deepseek_base_url)
    async with open_checkpointer(s.database_url) as cp:
        app = build_research_graph(
            client,
            s.deepseek_model,
            s.max_agent_steps,
            need_confirm=True,
            checkpointer=cp,
        )
        command = start_command if args.command == "start" else resume_command
        await command(app, args.text, args.thread)


if __name__ == "__main__":
    # Windows 上 psycopg 要用 SelectorEventLoop，原因见 app/checkpoint.py 末尾
    asyncio.run(_main(), loop_factory=asyncio.SelectorEventLoop)
