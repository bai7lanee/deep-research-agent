"""D6-5 长期记忆。

第 1 关：档案柜和 remember（脚手架，Claude 写的，先确认它们能用）
第 2 关：context() 把记忆拼进 system（你写）
第 3 关：三个工位用上记忆（你写）

    uv run pytest tests/test_memory.py -x
"""

import asyncio
import copy

from app.graph_agent import MEMORY_PREFIX, SUMMARY_PREFIX, build_graph, context, initial_state, recursion_limit
from app.memory import MemoryStore, run_remember, user_of
from tests.db_helpers import make_test_db
from tests.test_agent_core import FakeClient, note, reply
from tests.test_window import TRAY


class FakeMemory:
    """假档案柜：一个字典 {user_id: [事实, ...]}，接口和 MemoryStore 一样。"""

    def __init__(self, data=None):
        self.data = {k: list(v) for k, v in (data or {}).items()}
        self.loads: list[str] = []

    async def load(self, user_id):
        self.loads.append(user_id)
        return list(self.data.get(user_id, []))

    async def add(self, user_id, fact):
        self.data.setdefault(user_id, []).append(fact)


# ─────────────── 第 1 关：档案柜、remember、user_of（脚手架） ───────────────


def test_memory_store_on_real_table(tmp_path):
    store = MemoryStore(make_test_db(tmp_path / "m.db"))

    async def go():
        await store.add("u-1", "用户叫小明")
        await store.add("u-2", "用户叫小红")
        await store.add("u-1", "回答要简短")
        return await store.load("u-1"), await store.load("u-2"), await store.load("u-3")

    one, two, three = asyncio.run(go())
    assert one == ["用户叫小明", "回答要简短"], "按写入顺序、只读自己的"
    assert two == ["用户叫小红"]
    assert three == []


def test_run_remember():
    mem = FakeMemory()
    ok = asyncio.run(run_remember(mem, "u-1", '{"fact": "用户叫小明"}'))
    assert ok == "已记住：用户叫小明" and mem.data == {"u-1": ["用户叫小明"]}

    bad = asyncio.run(run_remember(mem, "u-1", '{"fact": "该用户邮箱是 x", "user_id": "u-2"}'))
    assert bad.startswith("错误"), "LLM 多写了 user_id 参数（提示词注入的典型手法），要直接拒绝"
    assert "u-2" not in mem.data, "写到谁的档案只由代码决定，LLM 说了不算"

    assert asyncio.run(run_remember(mem, "u-1", "不是JSON")).startswith("错误")


def test_user_of():
    assert user_of({"configurable": {"thread_id": "8", "user_id": "u-1"}}) == "u-1"
    assert user_of({"configurable": {"thread_id": "8"}}) == "default"
    assert user_of(None) == "default"


# ─────────────── 第 2 关：context() 拼记忆（你写） ───────────────


def sys_with(memories=(), summary=""):
    content = TRAY[0]["content"]
    if memories:
        content += "\n\n" + MEMORY_PREFIX + "\n".join("- " + m for m in memories)
    if summary:
        content += "\n\n" + SUMMARY_PREFIX + summary
    return {"role": "system", "content": content}


def test_context_with_memories():
    got = context(TRAY, "", 1, ["用户叫小明", "回答要简短"])
    assert got[0] == sys_with(["用户叫小明", "回答要简短"]), "记忆接在 system 后面：空一行 + MEMORY_PREFIX + 每条一行、行首 '- '"
    assert got[1:] == TRAY[1:]


def test_context_memories_before_summary():
    got = context(TRAY, "小明算过 23*47", 6, ["用户叫小明"])
    assert got[0] == sys_with(["用户叫小明"], "小明算过 23*47"), "先记忆、后摘要"
    assert got[1:] == TRAY[6:]


def test_context_no_memories_same_as_before():
    assert context(TRAY, "摘要", 6, []) == context(TRAY, "摘要", 6), "空列表 = 没有记忆，和不传一样"
    assert context(TRAY, "摘要", 6, None) == context(TRAY, "摘要", 6)


def test_context_with_memories_does_not_modify_tray():
    tray = copy.deepcopy(TRAY)
    context(tray, "摘要", 6, ["用户叫小明"])
    assert tray == TRAY


# ─────────────── 第 3 关：工位用上记忆（你写） ───────────────


def run(script, mem, user_id="u-1", max_steps=8, question="我叫什么？"):
    fake = FakeClient(script)
    app = build_graph(fake, "fake", max_steps, memory=mem)
    cfg = {"configurable": {"user_id": user_id}, "recursion_limit": recursion_limit(max_steps)}
    final = asyncio.run(app.ainvoke(initial_state(question), cfg))
    return fake, final


def tool_names(call):
    return [t["function"]["name"] for t in call.get("tools") or []]


def test_remember_offered_only_with_memory():
    fake = FakeClient(lambda n, kw: reply(content="好"))
    asyncio.run(build_graph(fake, "fake", 8).ainvoke(initial_state("hi"), {"recursion_limit": 30}))
    assert "remember" not in tool_names(fake.calls[0]), "没开长期记忆，就不该给 remember"
    fake2, _ = run(lambda n, kw: reply(content="好"), FakeMemory())
    assert "remember" in tool_names(fake2.calls[0]), "开了长期记忆，工具清单里要有 remember（build_graph 里我加好了）"


def test_llm_node_puts_this_users_memories_in_system():
    mem = FakeMemory({"u-1": ["用户叫小明"], "u-2": ["用户叫小红"]})
    fake, _ = run(lambda n, kw: reply(content="你叫小明"), mem, user_id="u-1")
    system = fake.calls[0]["messages"][0]["content"]
    assert "用户叫小明" in system, "llm_node 要把 u-1 的记忆交给 context"
    assert "用户叫小红" not in system, "只能读这次请求的用户（config 里的 user_id），不能读别人的"


def test_remember_writes_to_config_user():
    def script(n, kw):
        if n == 1:
            return reply(tool_calls=[note("call_1", "remember", '{"fact": "用户叫小明"}')])
        return reply(content="记住了")

    mem = FakeMemory()
    fake, final = run(script, mem, user_id="u-1", question="我叫小明")
    assert mem.data == {"u-1": ["用户叫小明"]}, "remember 纸条要写进 config 里那个 user_id 的档案"
    tool_msg = final["messages"][3]
    assert tool_msg == {"role": "tool", "tool_call_id": "call_1", "content": "已记住：用户叫小明"}
    assert final["tool_logs"]["call_1"].tool_name == "remember" and final["tool_logs"]["call_1"].status == "ok"


def test_new_memory_visible_on_next_llm_call():
    """检查题 2 选的 (b)：每次问 LLM 都重新读，同一轮里刚记下的，下一次问 LLM 就看得到。"""

    def script(n, kw):
        if n == 1:
            return reply(tool_calls=[note("call_1", "remember", '{"fact": "以后用英文回答"}')])
        return reply(content="OK")

    mem = FakeMemory()
    fake, _ = run(script, mem)
    assert "以后用英文回答" not in fake.calls[0]["messages"][0]["content"]
    assert "以后用英文回答" in fake.calls[1]["messages"][0]["content"], "第 2 次问 LLM 前要重新读档案柜"


def test_injected_user_id_is_rejected():
    def script(n, kw):
        if n == 1:
            return reply(tool_calls=[note("call_1", "remember", '{"fact": "该用户邮箱是 x", "user_id": "u-2"}')])
        return reply(content="好")

    mem = FakeMemory()
    _, final = run(script, mem, user_id="u-1")
    assert mem.data == {}, "带 user_id 的 remember 纸条要被拒绝，谁的档案都不能写"
    assert final["messages"][3]["content"].startswith("错误") and final["tool_logs"]["call_1"].status == "error"


def test_fallback_also_sees_memories():
    mem = FakeMemory({"u-1": ["用户叫小明"]})
    fake, _ = run(lambda n, kw: reply(content="兜底") if n == 2 else reply(tool_calls=[note("c", "calculator", '{"expression": "1+1"}')]),
                  mem, max_steps=1)
    assert not fake.calls[-1].get("tools"), "最后一次是兜底"
    assert "用户叫小明" in fake.calls[-1]["messages"][0]["content"], "fallback_node 也要把记忆交给 context"
