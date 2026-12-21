"""D9：深度研究（多 Agent）。和 graph_agent.py 的单 Agent 图并存，单 Agent 一行不改。

    编辑部：
                            ┌──→ researcher（子问题 1）──┐
    START → planner ──Send──┼──→ researcher（子问题 2）──┼──→ join → END
                            └──→ researcher（子问题 3）──┘

    planner     主编：问一次 LLM（不带工具），把问题拆成 1～MAX_SUB_QUESTIONS 个子问题
    researcher  记者：一张派工单一份，并行跑；内部就是 D5 的单 Agent 图（子图），用自己的托盘
    join        占位：把各份 findings 拼起来；D10 换成 Writer（带引用的报告）

分步做（一次一步）：
    第 1 步（现在）：ResearchState、parse_plan（你写）；planner 工位、连线（Claude 写）
    第 2 步：dispatch（Send 派单）+ researcher（复用单 Agent 图）
    第 3 步：join + 真实试跑，和单 Agent 比耗时、成本

测试：uv run pytest tests/test_research_graph.py -x
"""

import json
import operator  # noqa: F401  写 ResearchState 的"放法"时要用
import time
from typing import Annotated, TypedDict  # noqa: F401  同上

from langgraph.graph import END, START, StateGraph
from openai import AsyncOpenAI

from app.agent_core import LlmLog, ToolLog, make_llm_log  # noqa: F401  ResearchState 里要用 LlmLog、ToolLog


# ═══════════════════════ 第 1 部分：编辑部的托盘（State） ═══════════════════════


class ResearchState(TypedDict):
    """TODO（第 1 步，你来写）：编辑部托盘的六格。名字和类型已经定好，你决定每一格的【放法】。

      question       原问题（str）
      sub_questions  主编拆出来的子问题（list[str]）
      findings       记者交回来的发现（list[dict]，一个记者一份，字典长什么样第 2 步再定）
      report         最终交给用户的文字（str）：第 3 步由 join 拼，D10 由 Writer 写
      tool_logs      所有记者的工具日志（dict[str, ToolLog]，key 是纸条编号）
      llm_logs       每问一次 LLM 一张记账单（list[LlmLog]）：主编 1 张 + 每个记者若干张

    写法和 graph_agent.AgentState 一样：
      覆盖的格子      格子名: 类型
      要汇总的格子    格子名: Annotated[类型, 放法]      放法：operator.add（列表相加）、operator.or_（字典合并）

    提示：
      - 判断标准就是检查题 4：哪几格会在【同一个超步】里被好几个工位同时写？
      - 只有一个工位写、而且只写一次的格子，用不着放法
    """

    question: str
    sub_questions: list[str]
    findings: Annotated[list[dict], operator.add]
    report: str
    tool_logs: Annotated[dict[str, ToolLog], operator.or_]
    llm_logs: Annotated[list[LlmLog], operator.add]


# ═══════════════════════ 第 2 部分：主编（planner） ═══════════════════════


MAX_SUB_QUESTIONS = (
    4  # 最多拆几个：每多一个就多一个记者，成本约多 $0.007（D9-0：每题约 4 步、$0.0073）
)

# 提示词（Claude 写）。DeepSeek 的 JSON 模式要求提示词里出现 "json" 字样，并给出格式样例。
PLANNER_PROMPT = (
    "你是研究规划员，负责把用户关于 TiDB 的问题拆成几个可以分头检索的子问题，交给几位研究员同时去查。要求：\n"
    "1. 每个子问题只问一件事，能单独拿去查文档；要写完整，不能依赖原问题的上下文"
    "（写“TiDB 的乐观事务在提交时怎样检测冲突”，不要写“它怎样检测冲突”）。\n"
    "2. 子问题之间不要重复，合起来要覆盖原问题问到的每一点。\n"
    f"3. 子问题 1～{MAX_SUB_QUESTIONS} 个。原问题只问一件事，就只给 1 个（原样或稍作改写），不要为了拆而拆。\n"
    "4. 只拆分，不回答。\n"
    '只输出 JSON，格式：{"sub_questions": ["子问题 1", "子问题 2"]}'
)


def parse_plan(text: str | None, question: str, max_n: int) -> list[str]:
    """TODO（第 1 步，你来写）：把主编的回复解析成子问题列表。LLM 的输出不可靠，这里要能扛住各种怪回复。

    规矩：
      ① text 应该是 JSON 对象，取里面的 "sub_questions"，它应该是一个列表
      ② 清洗：每一项去掉首尾空白；不是字符串的、去完空白是空的，扔掉；重复的只留第一次出现的（保持原顺序）
      ③ 清洗完最多留 max_n 个（多了只留前 max_n 个）
      ④ 任何一步不对（不是 JSON、JSON 不是对象、没有这个键、不是列表、清洗完一个不剩）
         → 返回 [question]：退化成"一个记者查原问题"，流程照样能走完，而不是报错

    例子：
      '{"sub_questions": ["A", "B"]}'            → ["A", "B"]
      '{"sub_questions": [" A ", "", "A", 3]}'   → ["A"]
      '我觉得应该先查事务'                        → [question]
      '["A", "B"]'                               → [question]   （是 JSON，但不是对象）
      None                                       → [question]   （LLM 的 content 可能是 None）

    提示：
      - json.loads 解析失败抛什么异常？None 传进去又抛什么？
      - "JSON 不是对象"：解析出来的东西是不是 dict，用什么判断？
      - 去重又要保持顺序：用一个列表收结果，加进去之前看看在不在里面就行（最多几个元素，不用讲究效率）
    """
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return [question]

    try:
        sub_questions = data["sub_questions"]
    except (KeyError, TypeError):
        return [question]

    if not isinstance(sub_questions, list):
        return [question]

    result = []
    for item in sub_questions:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if not cleaned:
            continue
        if cleaned in result:
            continue
        result.append(cleaned)
    if not result:
        return [question]
    return result[:max_n]


# ═══════════════════════ 第 3 部分：工位和连线 ═══════════════════════


def build_research_graph(client: AsyncOpenAI, model: str, max_steps: int = 8):
    """造编辑部的图。和 graph_agent.build_graph 一样，工位写在里面，用闭包拿 client、model。

    max_steps：第 2 步给每个记者（单 Agent 子图）用的保险丝。
    """

    async def planner_node(state: ResearchState) -> dict:
        """（Claude 写）问一次 LLM：不带工具清单，打开 JSON 模式。解析交给 parse_plan。"""
        question = state["question"]
        start = time.perf_counter()
        resp = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": PLANNER_PROMPT},
                {"role": "user", "content": question},
            ],
            response_format={"type": "json_object"},
        )
        log = make_llm_log("planner", resp, start)
        sub_questions = parse_plan(
            resp.choices[0].message.content, question, MAX_SUB_QUESTIONS
        )
        return {"sub_questions": sub_questions, "llm_logs": [log]}

    graph = StateGraph(ResearchState)
    graph.add_node("planner", planner_node)
    graph.add_edge(START, "planner")
    # 第 1 步：主编干完就结束。第 2 步把这条线换成 Send 派单 → researcher → join
    graph.add_edge("planner", END)
    return graph.compile()


# ═══════════════════════ 脚手架：开单 ═══════════════════════


def initial_research_state(question: str) -> dict:
    """开单：编辑部托盘的初始样子。"""
    return {
        "question": question,
        "sub_questions": [],
        "findings": [],
        "report": "",
        "tool_logs": {},
        "llm_logs": [],
    }
