"""D9～D10：深度研究（多 Agent）。和 graph_agent.py 的单 Agent 图并存，单 Agent 一行不改。

    编辑部：
            ┌──（1 个子问题）──→ single ───────────────────────────→ END
            │
    START → planner
            │                ┌──→ researcher（子问题 1）──┐
            └──（2 个以上）──┼──→ researcher（子问题 2）──┼──→ writer → END
                             └──→ researcher（子问题 3）──┘

    planner     主编：问一次 LLM（不带工具），把问题拆成 1～MAX_SUB_QUESTIONS 个子问题
    single      单 Agent（D10-3）：简单问题走这里，用原问题跑一遍 D5 的图，和 p1 的跑法一样
    researcher  记者：一张派工单一份，并行跑；内部就是 D5 的单 Agent 图（子图），用自己的托盘
    writer      撰稿人（D10-2，替换了 D9 的 join）：资料卡换全局编号 → 问 LLM 写报告 → 代码查编号、附来源表

分步做（一次一步）：
    第 1 步 ✅：ResearchState、parse_plan（你写）；planner 工位、连线（Claude 写）
    第 2 步 ✅：dispatch（Send 派单）+ researcher（复用单 Agent 图）+ 连线（你写）；派工单、记者的问题模板（Claude 写）
    第 3 步 ✅：render_report + 连线（你写）；join 工位、试跑脚本（Claude 写）
    D10-1 ✅：extract_sources（你写）；记者改交资料卡 RESEARCHER_TEMPLATE（Claude 写）
    D10-2 ✅：number_sources、check_citations、split_claims（你写）；cite_card、Writer 工位、内容核对（Claude 写；核对只在评测时用）
    D10-3 ✅：dispatch 二选一 + 连线（你写）；single 工位（Claude 写）

测试：    uv run pytest tests/test_research_graph.py -x
真实试跑：uv run python -m app.research_graph                # 默认题：TiDB 和 MySQL 三方面的区别
          uv run python -m app.research_graph --compare      # 同一道题再跑一遍单 Agent，对比耗时和成本
          （和评测一样，先另开一个 PowerShell 启动 tidb-doc-assistant 的检索服务，端口 8001）
"""

import json
import operator  # noqa: F401  写 ResearchState 的"放法"时要用
import re
import time
from typing import Annotated, TypedDict  # noqa: F401  同上

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt  # noqa: F401  dispatch 用 Send；D11 confirm_node 用 interrupt
from openai import AsyncOpenAI

from app.agent_core import FALLBACK_NOTE, LlmLog, ToolLog, make_llm_log
from app.graph_agent import build_graph, initial_state, recursion_limit  # noqa: F401  第 2 步：记者 = 单 Agent 子图


# ═══════════════════════ 第 1 部分：编辑部的托盘（State） ═══════════════════════


class ResearchState(TypedDict):
    """TODO（第 1 步，你来写）：编辑部托盘的六格。名字和类型已经定好，你决定每一格的【放法】。

      question       原问题（str）
      sub_questions  主编拆出来的子问题（list[str]）
      findings       记者交回来的发现（list[dict]，一个记者一份，字典长什么样第 2 步再定）
      report         最终交给用户的文字（str）：D10 起由 writer 工位写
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
# r1：D9 版，80 道评测题里 66 道被拆；r2：默认不拆；r3：讲清"几个阶段""总称下点名几个部分"也算几个主题
PLANNER_PROMPT_VERSION = "r3"
PLANNER_PROMPT = (
    "你是研究规划员。用户会问一个关于 TiDB 的问题，你先判断它该由一位研究员从头查到尾，还是拆给几位研究员分头查。\n"
    "【先数主题】数一数问题点名了几个相互独立的主题。算几个主题：\n"
    "- 几个不同的功能、工具、组件，各算一个；\n"
    "- 一件大事的几个阶段（准备、实施、验证），各算一个；\n"
    "- 用一个总称（某某体系、某某方案）概括，但点名了下面几个部分，每个部分算一个。\n"
    "只算一个主题：\n"
    "- 围绕同一个功能、参数、工具、报错或具体操作的几个小问"
    "（怎么配置、默认值是多少、有什么限制、不满足会怎样、换个环境或版本行不行）；\n"
    "- 排查、调优、方案咨询：现象、原因、解决办法环环相扣，拆开会丢掉上下文；\n"
    "- 后一问要先知道前一问的答案。\n"
    "【再决定】主题有两个以上，而且每个都要单独查一批资料、内容多到能单独写成一节 → 拆，一个主题一个子问题。"
    "否则不拆：只给 1 个子问题，照抄原问题。不要替用户补充他没问的方面。拿不准就不拆。\n"
    "【例子】\n"
    "- “tidb_mem_quota_query 的默认值是多少？超过后会怎样？”→ 不拆：同一个参数。\n"
    "- “TiDB、TiKV、PD 各自负责什么，出故障时分别怎么恢复？”→ 拆成 3 个：每个组件一个。\n"
    "- “给 TiDB 做一次压测，压测前怎么准备数据和环境、压测时怎么加压、压测后怎么分析瓶颈？”→ 拆成 3 个：每个阶段一个。\n"
    "【拆的时候】每个子问题要写完整，能单独拿去查文档，不依赖原问题的上下文；彼此不重复；"
    f"合起来覆盖原问题问到的每一点；最多 {MAX_SUB_QUESTIONS} 个。只拆分，不回答。\n"
    '只输出 JSON，先用一句话写有几个主题，格式：{"reason": "……", "sub_questions": ["子问题 1"]}'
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


async def ask_planner(
    question: str, client: AsyncOpenAI, model: str, prompt: str = PLANNER_PROMPT
) -> tuple[list[str], LlmLog, str]:
    """（Claude 写）问一次主编：不带工具清单，打开 JSON 模式，解析交给 parse_plan。

    单独拿出来，是为了 eval/route_check.py 能只问主编、不跑后面的流程。第三个返回值是主编的原话（里面有判断理由）。
    """
    start = time.perf_counter()
    resp = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": question},
        ],
        response_format={"type": "json_object"},
    )
    log = make_llm_log("planner", resp, start)
    raw = resp.choices[0].message.content or ""
    return parse_plan(raw, question, MAX_SUB_QUESTIONS), log, raw


# ═══════════════════════ 第 2.5 部分：派工单和稿子（第 2 步，Claude 写） ═══════════════════════


class ResearcherCard(TypedDict):
    """派工单：Send 递给记者的那个小字典。记者只看得到这三项，看不到编辑部的托盘。

    index         第几个子问题，从 1 开始（子问题 1、子问题 2……）。用来给 tool_logs 改编号，D10 统一引用编号也要用
    question      原问题：让记者知道大背景，免得答偏
    sub_question  记者要回答的子问题
    """

    index: int
    question: str
    sub_question: str


class Finding(TypedDict):
    """稿子：一个记者交回 findings 的一份。自带 index 和 sub_question，所以不依赖在列表里的位置。

    ok      True = 子图正常跑完；False = 子图抛了异常（answer 里写失败原因）
    answer  子图托盘里最后一条消息的 content（单 Agent 的最终回答，步数用完时是兜底回答）
    """

    index: int
    sub_question: str
    answer: str
    ok: bool


# 记者收到的问题（Claude 写）。D10-1：交"资料卡"（要点 + 出处），不交成文文章；
# 出处写文档路径 / 网址（全局唯一的"书名"），不写 [n]（每次工具调用都从 [1] 编起，同一个 [n] 有好几个意思）
# D10-2 调优（第一次试跑 111.5 s、$0.0813，记者平均 12.7 次工具、资料卡 5～8 千字）：限轮数、限条数
RESEARCHER_MAX_STEPS = (
    5  # 每个记者最多问几轮 LLM（单 Agent 是 8）。只管编辑部的记者，不影响单 Agent
)
# （提示词里说"最多查 4 轮"，少 1：留最后一轮写资料卡，免得查满了走兜底）
MAX_CARD_POINTS = 10  # 每份资料卡最多几条要点（写在提示词里，是请求，不是保证）

RESEARCHER_TEMPLATE = (
    "背景：用户的原问题是「{question}」，已经拆成几个子问题，分给几位研究员分头查。\n"
    "你负责其中一个子问题，只查这一个，其他部分不用管：\n"
    "{sub_question}\n\n"
    f"最多查 {RESEARCHER_MAX_STEPS - 1} 轮，一轮里可以同时发出几个不同的查询；够回答子问题就停，不要为了求全一直查。\n\n"
    "查完后只交一份资料卡，由编辑统一写成报告，你不用写成文章：\n"
    f"1. 最多 {MAX_CARD_POINTS} 条要点，按重要程度排，只留直接回答子问题的；没问到的版本历史、调优参数、边角限制不写。"
    "每条单独一行，以“- ”开头，一条只说一件事，一两句话写清具体事实。\n"
    "2. 每条末尾用“（出处：…）”注明出处：照抄工具结果里“来源：”后面的文档路径，或“网址：”后面的网址；"
    "一条有几个出处就用“；”隔开。不要写 [1]、[2] 这样的编号。\n"
    "3. 文档里查不到的内容，单独写一条“官方文档中没有找到……”；来自网络的要点，出处写网址。\n"
    "4. 比较两个产品时，两边都要去查。没查到不等于没有：资料里直接说明了，才能写“MySQL 没有”“TiDB 特有”；"
    "只查到一边，就只写这一边，并注明另一边没有查到。MySQL 一侧用 web_search 查，优先采用官方手册（dev.mysql.com）。\n"
    "5. 不写标题、开场白和总结。"
)


def researcher_question(card: ResearcherCard) -> str:
    """把派工单翻成记者（单 Agent）收到的那条 user 消息。"""
    return RESEARCHER_TEMPLATE.format(
        question=card["question"], sub_question=card["sub_question"]
    )


# ═══════════════════════ 第 2.55 部分：抽出处（D10-1） ═══════════════════════


# 出处行：行首的 "[数字] 来源：路径"（文档检索）或 "网址：url"（网页搜索），只取冒号后面那段。
# 编译一次反复用；re.MULTILINE 让 ^ $ 按每一行算
SOURCE_LINE = re.compile(r"^(?:\[\d+\] 来源：|网址：)(.+)$", re.MULTILINE)


def extract_sources(tool_logs: dict[str, ToolLog]) -> list[str]:
    """（D10-1 ✅ 你写的）从所有记者的工具日志里抽出"真的查到过的出处"，D10-2 拿它统一编号。

    工具结果（ToolLog.result）里出处长这样，各占一行：
      文档检索  "[3] 来源：pessimistic-transaction.md"        → 取 "pessimistic-transaction.md"
      网页搜索  "网址：https://dev.mysql.com/doc/..."          → 取 "https://dev.mysql.com/doc/..."
      （文档检索降级成官网搜索时，结果是网页格式，照样按"网址："抽）

    规矩：
      ① 按 tool_logs 的顺序，一条一条看 result；一条 result 里按从上到下的顺序
      ② 只认【行首】的 "[数字] 来源：" 和 "网址："（片段正文里夹着的"来源："不算），只取冒号后面那段，去掉首尾空白
      ③ 去重，保持第一次出现的顺序（同一个文档被两个记者都查到，只留一次）
      ④ 不看 status：报错、"没有检索到……"这类结果里本来就没有出处行，自然抽不出东西
      ⑤ 没有任何出处 → 返回 []；去完空白是空的（如 "网址：   "）扔掉

    例子（D10-1 讲解里那个）：
      记者 1 第 1 次：[1] 来源：A.md / [2] 来源：B.md
      记者 1 第 2 次：[1] 来源：B.md / [2] 来源：C.md
      记者 2：        [1] MySQL 手册 / 网址：https://x
      → ["A.md", "B.md", "C.md", "https://x"]

    提示：
      - 一个正则同时认两种开头（现在提成了上面的常量 SOURCE_LINE）。(?:...) 是"只分组、不捕获"，(.+) 才是要的那段
      - 想让 ^ 和 $ 按【每一行】算（而不是整段文字的开头结尾），要给 re.findall 加哪个标志？
      - 去重保持顺序：和 parse_plan 一样，用一个列表收结果，加之前看看在不在里面
    """
    sources: list[str] = []
    for log in tool_logs.values():
        for raw in SOURCE_LINE.findall(log.result):
            source = raw.strip()
            if source and source not in sources:
                sources.append(source)
    return sources


# ═══════════════════════ 第 2.56 部分：全局引用编号（D10-2） ═══════════════════════


# 正文里的引用编号 [3]：findall 只返回括号里的数字，而且是【字符串】"3"。
# 前面紧跟 $ 的不算（JSON 路径 $[0] 不是引用）
CITATION = re.compile(r"(?<!\$)\[(\d+)\]")


def number_sources(sources: list[str]) -> dict[str, int]:
    """（D10-2 ✅ 你写的）给每个出处发一个全局编号，从 1 开始，按列表顺序。

    sources 是 extract_sources 的结果（已经去重、保持第一次出现的顺序）。

    例子：
      ["B.md", "A.md", "https://x"]  → {"B.md": 1, "A.md": 2, "https://x": 3}
      []                             → {}

    提示：
      - 要同时拿到"第几个"和"是哪个"，而且从 1 数起：dispatch 里你用过那个内置函数
      - 往字典里放一项：字典[key] = value。想想这里谁当 key、谁当 value
        （后面要拿着出处 "A.md" 去查它是几号）
    """
    return {source: number for number, source in enumerate(sources, start=1)}


def check_citations(report: str, n_sources: int) -> list[int]:
    """（D10-2 ✅ 你写的）找出报告里越界的引用编号。总表有 n_sources 条，合法编号是 1～n_sources。

    规矩：
      ① 用上面的常量 CITATION 找出正文里所有编号
      ② 小于 1 或大于 n_sources 的是越界（总表从 1 编起，所以 [0] 也算）
      ③ 返回越界的编号（int），去重，保持第一次出现的顺序；都合法 → 返回 []

    例子（总表 3 条）：
      "默认是悲观事务 [1]，没有间隙锁 [2][5]，详见 [0]。"  → [5, 0]

    提示：
      - findall 返回的是字符串列表 ["1", "2", "5", "0"]，字符串不能和数字比大小，要先转成什么？
      - 去重保持顺序：和 extract_sources 同一个套路
    """
    invalid: list[int] = []
    for raw in CITATION.findall(report):
        number = int(raw)
        if number not in invalid and (number < 1 or number > n_sources):
            invalid.append(number)
    return invalid


# 以下 Claude 写：把资料卡里的"（出处：路径；网址）"换成全局编号

UNVERIFIED = "（出处未核实）"  # 资料卡写了出处，但总表（工具日志）里没有
# 出处里的一个网址或文档路径。直接把它们挑出来，旁边多写的字（"网址："、"MySQL 手册 "、小节名）不影响
SOURCE_NAME = re.compile(r"https?://[^\s；;、，`）]+|[A-Za-z0-9_./-]+\.md")
CARD_SOURCE = re.compile(r"（出处[：:]([^）\n]*)）|\(出处[：:]([^)\n]*)\)")


def cite_card(card: str, numbers: dict[str, int]) -> str:
    """把一份资料卡里的出处换成全局编号，Writer 只看得到换好的版本。

      "- 没有间隙锁（出处：A.md；B.md）"  → "- 没有间隙锁 [1][2]"
      几个出处里有一部分不在总表          → 只留在总表里的那些编号
      一个都不在总表                      → "- …… （出处未核实）"：要点留着，但 Writer 知道它没有依据

    换之前先删掉记者自己写的 [n]：那是某一次工具调用里的局部编号，留着会被当成全局编号，指到别的文档上。
    """

    def to_numbers(match: re.Match) -> str:
        raw = match.group(1) or match.group(2) or ""
        names = [n.rstrip(",.").removeprefix("/") for n in SOURCE_NAME.findall(raw)]
        found = sorted({numbers[name] for name in names if name in numbers})
        return " " + "".join(f"[{n}]" for n in found) if found else UNVERIFIED

    return CARD_SOURCE.sub(to_numbers, CITATION.sub("", card))


# ═══════════════════════ 第 2.6 部分：拼报告（第 3 步） ═══════════════════════


NO_FINDINGS = "（没有检索结果）"


def render_report(findings: list[Finding]) -> str:
    """TODO（第 3 步，你来写）：把各份稿子拼成一份报告。D10 的 Writer 会换成 LLM 写的带引用报告，这里先占位。

    规矩：
      ① 按 index 从小到大排（不依赖收件箱里的顺序）
      ② 每份稿子一段：  "## 子问题 {index}：{sub_question}\n\n{answer}"
      ③ 段和段之间空一行，也就是用 "\n\n" 连起来
      ④ ok=False 的稿子照样列出来（answer 里已经写了失败原因）：读者要知道哪部分没查到，不能悄悄丢掉
      ⑤ findings 是空列表 → 返回 NO_FINDINGS
      ⑥ 不要改传进来的列表（它是托盘里那一份）

    例子：findings = [{index 2, "乙", "B 的答案"}, {index 1, "甲", "A 的答案"}] →
      "## 子问题 1：甲\n\nA 的答案\n\n## 子问题 2：乙\n\nB 的答案"

    提示：
      - 排序有两种：列表.sort() 和 sorted(列表)。哪个会改原列表？（⑥）
      - 按字典里的某个字段排：key=lambda f: ...（测试文件里的 by_index 就是这么写的）
      - 先造出每一段的字符串列表，最后 "\n\n".join(...) 一次拼起来
    """
    if not findings:
        return NO_FINDINGS
    sorted_findings = sorted(findings, key=lambda f: f["index"])
    data = []
    for finding in sorted_findings:
        data.append(
            f"## 子问题 {finding['index']}：{finding['sub_question']}\n\n{finding['answer']}"
        )
    return "\n\n".join(data)


# ═══════════════════════ 第 2.7 部分：撰稿人 Writer（D10-2，Claude 写） ═══════════════════════


WRITER_PROMPT = (
    "你是 TiDB 技术报告的撰稿人。几位研究员已经分头查好资料，交来了资料卡；你把它们写成一份回答用户原问题的报告。"
    "用户最怕拿到错误的答案。要求：\n"
    "1. 只依据资料卡写，不要补充资料卡里没有的事实。资料卡只提到一方时，不能推断另一方没有，"
    "不要自己加“MySQL 没有”“TiDB 特有”这类说法。\n"
    "2. 资料卡里的 [1]、[2] 是全局引用编号，由系统分配。每个事实后面照抄它在资料卡里的编号；"
    "不要自己编号、不要改编号。\n"
    "3. 标了“（出处未核实）”的要点没有依据：不要写成确定的结论；不写会漏掉重要内容时，保留“（出处未核实）”字样。\n"
    "4. 资料卡里写明“官方文档中没有找到”的，报告里也要说明；来源是网络的内容（见“来源类型”），写明来自网络、不是官方文档。\n"
    "5. 围绕原问题组织结构，不必按子问题的顺序；不同资料卡重复的内容合并，互相矛盾的地方指出来。\n"
    "6. 开头先用两三句话直接回答原问题，再分节展开；小节标题用“## ”。"
    "不要在末尾写参考来源列表，系统会自动附上。\n"
    "7. 全文不超过 2500 字；问题问得窄，就写得更短，几百字也可以。挑对回答原问题最重要的写，不用把资料卡的每一条都写进去。\n"
    "8. 读者看不到资料卡：不要提“资料卡”“研究员”“子问题”。"
)

# 编号越界时，让 Writer 重写一次用的提示
REWRITE_TEMPLATE = "报告里的引用编号 {invalid} 不存在，合法编号只有 1～{n}。请对照资料卡改正后，重新输出完整的报告，其他内容不变。"

BAD_CITATION = "（引用编号有误）"  # 重写一次还越界，就把这个编号换成这句话


def source_kind(source: str) -> str:
    """出处是文档路径还是网址：延续 p1 的来源规则，让读者分得清。"""
    return "网络" if source.startswith(("http://", "https://")) else "TiDB 文档"


def writer_input(
    question: str,
    cards: list[Finding],
    numbers: dict[str, int],
    confirmed: list[str] | None = None,
) -> str:
    """Writer 收到的 user 消息：原问题 + 换好编号的资料卡 + 哪些编号是网络来源。

    confirmed（D11）：用户确认过的子问题。不告诉 Writer 的话，它只看到原问题，
    会把用户自己删掉的方面写成"没有检索到资料"。没有人工确认时是 None，消息和 D10 一字不差。
    """
    web = "".join(f"[{n}]" for src, n in numbers.items() if source_kind(src) == "网络")
    scope = ""
    if confirmed is not None:
        items = "\n".join(f"- {q}" for q in confirmed)
        scope = (
            f"这次报告的范围（用户已确认）：\n{items}\n"
            "只写范围里的内容。原问题里提到、但不在范围里的方面，是用户主动去掉的："
            "不要写，也不要说“没有查到”“资料没有涉及”。\n\n"
        )
    return (
        f"用户的原问题：{question}\n\n"
        f"{scope}"
        f"来源类型：{f'{web} 来自网络，其余来自 TiDB 官方文档' if web else '全部来自 TiDB 官方文档'}\n\n"
        f"资料卡：\n\n{render_report(cards)}"
    )


def mark_invalid(report: str, invalid: list[int]) -> str:
    """把越界的编号换成 BAD_CITATION，合法的不动。"""
    return CITATION.sub(
        lambda m: BAD_CITATION if int(m.group(1)) in invalid else m.group(0), report
    )


SOURCES_HEADING = "\n\n## 参考来源\n\n"


def render_sources(report: str, numbers: dict[str, int]) -> str:
    """报告末尾的来源表。只列正文真的引用了的；编号保持原样，所以中间可能跳号。"""
    used = {int(raw) for raw in CITATION.findall(report)}
    lines = [
        f"- [{n}] {source_kind(src)}：{src}" for src, n in numbers.items() if n in used
    ]
    return SOURCES_HEADING + "\n".join(lines) if lines else ""


def render_gaps(findings: list[Finding]) -> str:
    """没查全的部分由代码写明，不指望 Writer 记得提（和 FALLBACK_NOTE 同一个思路）。"""
    lines = []
    for f in sorted(findings, key=lambda f: f["index"]):
        if not f["ok"]:
            lines.append(f"- 「{f['sub_question']}」没有查到资料{f['answer']}")
        elif FALLBACK_NOTE.strip() in f["answer"]:
            lines.append(f"- 「{f['sub_question']}」查找步数用完，资料可能不完整")
    return "\n\n## 未查全的部分\n\n" + "\n".join(lines) if lines else ""


# ═══════════════════════ 第 2.8 部分：内容核对（D10-2） ═══════════════════════
#
# check_citations 只管编号存不存在；这里管"编号对、内容错"：
#   报告切成一段一段（段落 + 它引用的编号） → 每个编号找到当时查到的原文 → 问 LLM：原文能不能支持这段话


def split_claims(report: str) -> list[tuple[str, list[int]]]:
    """（D10-2 ✅ 你写的）把报告切成待核对的段落，每段配上它引用的编号。

    规矩：
      ① 一行算一段（报告里一个段落、一条 "- " 要点都是一行），去掉首尾空白
      ② 没有引用编号的行跳过（标题、空行、过渡句：没有原文可以对）
      ③ 编号是 int，同一段里去重，保持第一次出现的顺序
      ④ 返回列表，每一项是 (这一段的文字, [编号, ...])，按报告里的顺序

    例子：
      "## 分区表\n\n唯一键要包含分区列 [40][41]，见 [40]。\n\n支持 Hash 分区 [41]。"
      → [("唯一键要包含分区列 [40][41]，见 [40]。", [40, 41]),
         ("支持 Hash 分区 [41]。", [41])]

    提示：
      - 按行切：report.splitlines()
      - 找编号：CITATION.findall(一行)，和 check_citations 一样，拿到的是字符串
      - 每一行都要有【自己的】编号列表：这个列表该在循环外面建，还是里面建？
      - 一次放进去两样东西：result.append((文字, 编号列表))，注意是两层括号
    """
    claims = []
    for line in report.splitlines():
        numbers = []
        for raw in CITATION.findall(line):
            number = int(raw)
            if number not in numbers:
                numbers.append(number)
        if not numbers:
            continue
        cleaned_line = line.strip()
        claims.append((cleaned_line, numbers))
    return claims


def source_texts(tool_logs: dict[str, ToolLog]) -> dict[str, str]:
    """（Claude 写）出处 → 当时查到的原文。同一个文档查到过几个不同的片段，就拼在一起。

    出处和 extract_sources 用同一个正则找：从这个出处行往后，到下一个出处行之前，就是它的原文。
    """
    pieces: dict[str, list[str]] = {}
    for log in tool_logs.values():
        matches = list(SOURCE_LINE.finditer(log.result))
        for i, m in enumerate(matches):
            source = m.group(1).strip()
            if not source:
                continue
            end = matches[i + 1].start() if i + 1 < len(matches) else len(log.result)
            text = log.result[m.end() : end]
            # 网页结果的标题在"网址："的上一行：去掉末尾混进来的下一条标题
            text = re.sub(r"\n\n\[\d+\] [^\n]*\n?$", "", text).strip()
            found = pieces.setdefault(source, [])
            if text and text not in found:
                found.append(text)
    return {source: "\n……\n".join(texts) for source, texts in pieces.items()}


CHECK_PROMPT = (
    "你是引用核对员。下面有几篇原文（带编号），和一份报告里的几段话，每段话注明了引用哪几篇原文。"
    "逐段判断：这段话里的每个说法，它引用的原文能不能支持。规则：\n"
    "1. 只看给出的原文，不用你自己的知识。原文没提到，就是不支持，哪怕你知道它是真的。\n"
    "2. 特别注意原文没有的比较和否定：原文只说了 A 有某规则，报告写“B 没有”“A 特有”，就是不支持。\n"
    "3. 换个说法、概括、省略细节，意思不变就算支持，不要报。段落开头的加粗小标题也要核对。\n"
    "4. 报告说明“没有找到”“没有查到”某内容的，不用核对。\n"
    "只输出 JSON，只列不支持的；都支持就给空列表。格式："
    '{"problems": [{"claim": 段号, "quote": "照抄段落里不被支持的那几个字", "reason": "一句话说明原文怎么说"}]}'
)


class Problem(TypedDict):
    """核对员查出的一处问题：第几段、哪几个字、为什么。"""

    claim: int
    quote: str
    reason: str


def check_input(claims: list[tuple[str, list[int]]], texts: dict[int, str]) -> str:
    """核对员收到的 user 消息：被引用到的原文各放一次，再列出每一段。"""
    used = sorted({n for _, numbers in claims for n in numbers})
    docs = "\n\n".join(f"【原文 {n}】\n{texts.get(n) or '（没有原文）'}" for n in used)
    paragraphs = "\n\n".join(
        f"【第 {i} 段，引用原文 {'、'.join(map(str, numbers))}】\n{text}"
        for i, (text, numbers) in enumerate(claims, start=1)
    )
    return f"{docs}\n\n════ 以上是原文，以下是报告的段落 ════\n\n{paragraphs}"


def parse_problems(
    raw: str | None, claims: list[tuple[str, list[int]]]
) -> list[Problem]:
    """解析核对员的回复。段号不存在、quote 不是段落里的原话 → 扔掉（核对员自己也可能编）。

    整个回复不是约定的 JSON → 抛 ValueError：不能当成"没问题"，那等于没查却说查过了。
    """
    try:
        items = json.loads(raw)["problems"]
    except (json.JSONDecodeError, TypeError, KeyError) as e:
        raise ValueError("核对员的回复不是约定的 JSON") from e
    if not isinstance(items, list):
        raise ValueError("核对员的回复里 problems 不是列表")
    problems = []
    for item in items:
        if not isinstance(item, dict):
            continue
        claim, quote = item.get("claim"), item.get("quote")
        if not isinstance(claim, int) or not 1 <= claim <= len(claims):
            continue
        if not isinstance(quote, str) or not quote or quote not in claims[claim - 1][0]:
            continue
        problems.append(
            Problem(claim=claim, quote=quote, reason=str(item.get("reason", "")))
        )
    return problems


async def check_content(
    report: str, texts: dict[int, str], client: AsyncOpenAI, model: str
) -> tuple[list[tuple[str, list[int]]], list[Problem], list[LlmLog]]:
    """内容核对：切段落 → 配上原文 → 问一次 LLM。返回（段落, 问题, 账单）。

    texts 是 编号 → 原文。先只在试跑脚本里用（--check），量过成本和准不准，再决定要不要接进图里。
    """
    claims = split_claims(report.split(SOURCES_HEADING)[0])  # 末尾的来源表不用核对
    if not claims:
        return [], [], []
    start = time.perf_counter()
    resp = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": CHECK_PROMPT},
            {"role": "user", "content": check_input(claims, texts)},
        ],
        response_format={"type": "json_object"},
    )
    log = make_llm_log("checker", resp, start)
    return claims, parse_problems(resp.choices[0].message.content, claims), [log]


# ═══════════════════════ 第 3 部分：工位和连线 ═══════════════════════


def build_research_graph(
    client: AsyncOpenAI,
    model: str,
    max_steps: int = 8,
    planner_prompt: str = PLANNER_PROMPT,
    need_confirm: bool = False,
    checkpointer=None,
):
    """造编辑部的图。和 graph_agent.build_graph 一样，工位写在里面，用闭包拿 client、model。

    planner_prompt：主编的提示词。平时用默认的；只有补充实验（eval/wide_eval.py --force-team）会换。
    max_steps：单 Agent 的保险丝。记者用它和 RESEARCHER_MAX_STEPS 里较小的那个，每个记者各算各的。
    need_confirm（D11）：True 时主编出完计划先停下，等用户确认或修改。默认 False：评测没有人在旁边点确认。
    checkpointer（D11）：存档员。停下以后要靠存档才能继续，所以 need_confirm=True 时必须传。
    """
    if need_confirm and checkpointer is None:
        # 不拦的话：第一次能停下，用户点了确认才报错。早点报（fail fast）
        raise ValueError(
            "need_confirm=True 时必须传 checkpointer，否则停下以后没法继续"
        )

    # 记者用的单 Agent 图：造一次，所有记者共用（没有 checkpointer，图本身不存状态，并行调用互不干扰）
    researcher_steps = min(max_steps, RESEARCHER_MAX_STEPS)
    sub_app = build_graph(client, model, researcher_steps)
    single_app = build_graph(client, model, max_steps)  # D10-3：简单问题走这张图

    async def planner_node(state: ResearchState) -> dict:
        """（Claude 写）主编工位：问一次 LLM，把子问题和账单写进托盘。"""
        sub_questions, log, _ = await ask_planner(
            state["question"], client, model, planner_prompt
        )
        return {"sub_questions": sub_questions, "llm_logs": [log]}

    async def confirm_node(state: ResearchState) -> dict:
        """TODO（D11 第 1 步，你来写）：停下来，把计划给用户看，拿到答复后改托盘。

        两件事：
          ① 用 interrupt(...) 停下。括号里放给用户看的东西：{"sub_questions": 托盘上的子问题列表}
             它的返回值是用户的答复：一个新的子问题列表，例如 ["隔离级别", "分区表"]
          ② 交回改单：把托盘上的 sub_questions 这一格换成用户的答复

        提示：
          - 和 playground/d11_interrupt_demo.py 里的 confirm 几乎一样，差别在格子的名字和 interrupt 括号里的东西
          - 改单是字典，key 是托盘上的格子名
          - interrupt 不用 await

        测试：uv run pytest tests/test_confirm.py -x
        """
        answer = interrupt({"sub_questions": state["sub_questions"]})
        return {"sub_questions": answer}

    def send_team(state: ResearchState) -> list[Send]:
        """派单（D9 你写的，D11 从 dispatch 里原样搬出来）：一个子问题一张派工单，只有 1 个也照样派。

        搬出来是因为两个地方要用：不需要确认时，主编之后直接派；需要确认时，confirm 之后派。
        """
        return [
            Send(
                "researcher",
                ResearcherCard(
                    index=i,
                    question=state["question"],
                    sub_question=sub_question,
                ),
            )
            for i, sub_question in enumerate(state["sub_questions"], start=1)
        ]

    def dispatch(state: ResearchState) -> str | list[Send]:
        """分拣员：接在 planner 后面，看主编拆出了几个子问题。

        只有 1 个     → 工位名 "single"：不进编辑部，单 Agent 直接回答【原问题】（D10-3，你写的）
        2 个及以上    → send_team(state)：派记者

        TODO（D11 第 2 步，你来写）：2 个及以上时，如果 need_confirm 是 True，先去 "confirm" 工位，不直接派记者。
        """
        if len(state["sub_questions"]) == 1:
            return "single"
        if need_confirm:
            return "confirm"
        return send_team(state)

    async def researcher_node(card: ResearcherCard) -> dict:
        """TODO（第 2 步，你来写）：记者。收到的是派工单（不是编辑部托盘），跑一遍单 Agent 子图，翻译成改单交回。

        三件事：
          ① 跑子图：sub_app.ainvoke(单 Agent 的开单, {"recursion_limit": ...})
             开单用 graph_agent 的 initial_state(问题)，问题用 researcher_question(card) 翻出来；
             recursion_limit 用 graph_agent 的 recursion_limit(max_steps)（和 run_graph_detailed 一样）
          ② 翻译成改单（只交这三格，子图托盘里其他格子都留下）：
             findings   [一份 Finding]：answer 取子图托盘 messages 最后一条的 content，ok=True
             tool_logs  子图的 tool_logs，但 key 要改成 f"r{index}:{原来的 key}"
                        （检查题 2：几个记者的纸条编号可能撞车，or_ 合并会悄悄覆盖。ToolLog 本身不动）
             llm_logs   子图的 llm_logs，原样交回
          ③ 子图抛了任何异常（except Exception）：不能让它往外抛 —— 同一超步里一个记者炸了，整个超步都失败，
             其他记者的稿子也全丢。改成交回一份 ok=False 的 Finding，answer 写 f"（检索失败：{异常类名}）"，
             tool_logs、llm_logs 交空的（这个记者的账就丢了，D10 再考虑要不要补）

        提示：
          - 异常的类名：type(e).__name__
          - 改 key：遍历字典的 .items()，造一个新字典（字典推导式一行就够，写 for 循环也行）
          - ③ 的 try 只包住 ① 那一行（上一轮的建议：try 越小越好）
        """
        index, sub_question = card["index"], card["sub_question"]
        try:
            final = await sub_app.ainvoke(
                initial_state(researcher_question(card)),
                {"recursion_limit": recursion_limit(researcher_steps)},
            )
        except Exception as e:
            return {
                "findings": [
                    Finding(
                        index=index,
                        sub_question=sub_question,
                        answer=f"（检索失败：{type(e).__name__}）",
                        ok=False,
                    )
                ],
                "tool_logs": {},
                "llm_logs": [],
            }
        return {
            "findings": [
                Finding(
                    index=index,
                    sub_question=sub_question,
                    answer=final["messages"][-1]["content"],
                    ok=True,
                )
            ],
            "tool_logs": {
                f"r{index}:{key}": value for key, value in final["tool_logs"].items()
            },
            "llm_logs": final["llm_logs"],
        }

    async def single_node(state: ResearchState) -> dict:
        """（Claude 写）D10-3：只有 1 个子问题时走这里。用【原问题】跑一遍单 Agent，回答直接当报告。

        和 p1 的跑法保持一样：原问题、步数上限 max_steps（8，不是记者的 5）、不换编号、不经过 Writer，
        D10-4 才能和 p1 直接比。出错也和单 Agent 一样往外抛：这里没有别的记者会被连累。
        """
        final = await single_app.ainvoke(
            initial_state(state["question"]),
            {"recursion_limit": recursion_limit(max_steps)},
        )
        return {
            "report": final["messages"][-1]["content"],
            "tool_logs": final["tool_logs"],
            "llm_logs": final["llm_logs"],
        }

    async def ask_writer(messages: list[dict], logs: list[LlmLog]) -> str:
        """（Claude 写）问一次 Writer。账单先记进 logs，再检查内容：空回复也花了钱。"""
        start = time.perf_counter()
        resp = await client.chat.completions.create(model=model, messages=messages)
        logs.append(make_llm_log("writer", resp, start))
        text = (resp.choices[0].message.content or "").strip()
        if not text:
            raise ValueError("Writer 返回了空内容")
        return text

    async def writer_node(state: ResearchState) -> dict:
        """（Claude 写）撰稿人。所有记者都交稿后（同一个超步全部结束）才运行，只运行一次。

        ① 编号：工具日志 → 出处清单 → 全局编号；资料卡里的出处换成编号
        ② 写：问一次 LLM。失败 → 原因 + 整理好编号的资料卡，不让已经查到的东西白费
        ③ 查：编号越界 → 只重写【一次】；还越界（或重写失败）→ 换成"（引用编号有误）"
        ④ 附：来源表、没查全的部分，都由代码写
        """
        findings = state["findings"]
        numbers = number_sources(extract_sources(state["tool_logs"]))
        cards = [
            Finding(
                index=f["index"],
                sub_question=f["sub_question"],
                answer=cite_card(f["answer"], numbers),
                ok=f["ok"],
            )
            for f in findings
        ]
        raw_cards = render_report(cards)
        if not any(f["ok"] for f in findings):
            return {"report": raw_cards}  # 一份资料都没有，没什么可写的，不花这次钱

        logs: list[LlmLog] = []
        messages = [
            {"role": "system", "content": WRITER_PROMPT},
            {
                "role": "user",
                "content": writer_input(
                    state["question"],
                    cards,
                    numbers,
                    confirmed=state["sub_questions"] if need_confirm else None,
                ),
            },
        ]
        try:
            report = await ask_writer(messages, logs)
        except Exception as e:
            note = f"（报告撰写失败：{type(e).__name__}。以下是研究员查到的原始资料，未经整理。）"
            return {
                "report": f"{note}\n\n{raw_cards}{render_sources(raw_cards, numbers)}",
                "llm_logs": logs,
            }

        invalid = check_citations(report, len(numbers))
        if invalid:
            hint = REWRITE_TEMPLATE.format(
                invalid="".join(f"[{n}]" for n in invalid), n=len(numbers)
            )
            try:
                report = await ask_writer(
                    messages
                    + [
                        {"role": "assistant", "content": report},
                        {"role": "user", "content": hint},
                    ],
                    logs,
                )
            except Exception:
                pass  # 重写失败：用第一版，下面照样把越界的标出来
            report = mark_invalid(report, check_citations(report, len(numbers)))

        return {
            "report": report + render_gaps(findings) + render_sources(report, numbers),
            "llm_logs": logs,
        }

    graph = StateGraph(ResearchState)
    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("writer", writer_node)
    graph.add_node("single", single_node)
    graph.add_edge(START, "planner")
    graph.add_edge("researcher", "writer")
    graph.add_edge("writer", END)
    graph.add_edge("single", END)
    if need_confirm:
        # TODO（D11 第 2 步，你来写）：改下面后两行连线（add_node 不用动）
        #   ① planner 后面：现在是固定去 confirm。改成由 dispatch 决定，它可能去 "confirm" 或 "single"
        #   ② confirm 后面：现在又走了一遍 dispatch。改成一定派记者（send_team），只可能去 "researcher"
        #   add_conditional_edges(从哪出发, 决定去哪的函数, [可能去的工位])
        graph.add_node("confirm", confirm_node)
        graph.add_conditional_edges("planner", dispatch, ["confirm", "single"])
        graph.add_conditional_edges("confirm", send_team, ["researcher"])
    else:
        graph.add_conditional_edges("planner", dispatch, ["researcher", "single"])
    return graph.compile(checkpointer=checkpointer)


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


async def run_research_detailed(
    question: str,
    client: AsyncOpenAI,
    model: str,
    max_steps: int = 8,
    planner_prompt: str = PLANNER_PROMPT,
) -> dict:
    """（Claude 写）跑一遍编辑部，返回编辑部托盘的最终样子。"""
    app = build_research_graph(client, model, max_steps, planner_prompt)
    return await app.ainvoke(initial_research_state(question))


# ═══════════════════════ 脚手架：真实试跑（Claude 写） ═══════════════════════


DEFAULT_QUESTION = "TiDB 和 MySQL 在事务隔离级别、在线 DDL、分区表三方面有什么区别？"


def _stats(name: str, wall_s: float, llm_logs: list, tool_logs: dict) -> dict:
    """一次运行的账：墙钟耗时、LLM / 工具次数和累计耗时、成本（高峰价，和 D8 评测同一张价目表）。"""
    from eval.metrics import cost
    from eval.run_agent_eval import PRICE

    llm_s = sum(log.duration_ms for log in llm_logs) / 1000
    tool_s = sum(log.duration_ms for log in tool_logs.values()) / 1000
    return {
        "name": name,
        "wall_s": wall_s,
        "llm_calls": len(llm_logs),
        "tool_calls": len(tool_logs),
        "busy_s": llm_s
        + tool_s,  # LLM + 工具的累计耗时；串行时约等于墙钟，并行时比墙钟大
        "cost": sum(cost(log, PRICE) for log in llm_logs),
    }


def _print_stats(rows: list[dict]) -> None:
    print(
        f"\n{'':<8}{'墙钟 s':>8}{'累计 s':>8}{'并行度':>7}{'LLM 次':>7}{'工具次':>7}{'成本 $':>9}"
    )
    for r in rows:
        ratio = r["busy_s"] / r["wall_s"] if r["wall_s"] else 0
        print(
            f"{r['name']:<8}{r['wall_s']:>8.1f}{r['busy_s']:>8.1f}{ratio:>7.2f}"
            f"{r['llm_calls']:>7}{r['tool_calls']:>7}{r['cost']:>9.4f}"
        )
    print("并行度 = 累计 / 墙钟：约 1 是串行；记者越多、越同时在跑，越大于 1")


def _print_by_node(wall_s: float, llm_logs: list) -> None:
    """LLM 的账按工位拆开：钱和时间花在主编、记者（llm / fallback）还是 Writer 身上。

    主编和 Writer 都是单独干活，所以  墙钟 - 主编 - Writer ≈ 最慢的那个记者。
    """
    from eval.metrics import cost
    from eval.run_agent_eval import PRICE

    seconds: dict[str, float] = {}
    print(f"\n{'工位':<10}{'次数':>5}{'累计 s':>8}{'输出 token':>10}{'成本 $':>9}")
    for node in dict.fromkeys(log.node for log in llm_logs):
        logs = [log for log in llm_logs if log.node == node]
        seconds[node] = sum(log.duration_ms for log in logs) / 1000
        tokens = sum(log.completion_tokens for log in logs)
        money = sum(cost(log, PRICE) for log in logs)
        print(f"{node:<10}{len(logs):>5}{seconds[node]:>8.1f}{tokens:>10}{money:>9.4f}")
    slowest = wall_s - seconds.get("planner", 0) - seconds.get("writer", 0)
    print(f"最慢的记者 ≈ 墙钟 - planner - writer = {slowest:.1f} s")


# 核对员的考题：原文摘自 TiDB 文档 partitioned-table.md。第 1 段是 12-22 试跑里真的写错过的话，第 2、3 段是对的
SAMPLE_TEXTS = {
    1: "分区表的每个唯一键，必须包含分区表达式中用到的所有列。使用全局索引时，可以忽略该规则。这里所指的唯一也包含了主键。",
    2: "对于分区表，`select * from t` 的返回结果是分区之间无序的。这跟 MySQL 不同，MySQL 的返回结果是分区之间有序，分区内部无序。",
}
SAMPLE_REPORT = (
    "**唯一键与分区列的约束（MySQL 没有）。** 分区表的每个唯一键必须包含分区表达式中用到的所有列 [1]。\n\n"
    "主键也要遵守这条规则，除非使用全局索引 [1]。\n\n"
    "执行 `select * from t` 时，TiDB 的结果在分区之间无序，MySQL 则在分区之间有序 [2]。"
)


async def _print_check(final: dict, client: AsyncOpenAI, model: str) -> None:
    """先考核对员（答案已知），再让它核对这次的报告。"""
    from eval.metrics import cost
    from eval.run_agent_eval import PRICE

    numbers = number_sources(extract_sources(final["tool_logs"]))
    texts = {
        numbers[src]: text for src, text in source_texts(final["tool_logs"]).items()
    }
    for title, report, table in (
        ("核对员考试（应该只报第 1 段）", SAMPLE_REPORT, SAMPLE_TEXTS),
        ("核对这份报告", final["report"], texts),
    ):
        print(f"\n── {title} ──")
        try:
            claims, problems, logs = await check_content(report, table, client, model)
        except Exception as e:
            print(f"核对失败：{type(e).__name__}: {e}")
            continue
        print(f"共 {len(claims)} 段，有问题 {len(problems)} 处")
        for p in problems:
            print(f"  第 {p['claim']} 段「{p['quote']}」\n      {p['reason']}")
        for log in logs:
            print(
                f"  用时 {log.duration_ms / 1000:.1f} s，输入 {log.prompt_tokens} token，成本 ${cost(log, PRICE):.4f}"
            )


async def _main() -> None:
    import argparse

    from app.config import get_settings
    from app.graph_agent import run_graph_detailed

    parser = argparse.ArgumentParser(description="编辑部试跑")
    parser.add_argument("question", nargs="*", help="要研究的问题，不写就用默认题")
    parser.add_argument(
        "--compare", action="store_true", help="同一道题再跑一遍单 Agent 做对比"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="写完报告后做内容核对（先考核对员，再核对报告）",
    )
    args = parser.parse_args()
    question = " ".join(args.question) or DEFAULT_QUESTION

    s = get_settings()
    client = AsyncOpenAI(api_key=s.deepseek_api_key, base_url=s.deepseek_base_url)
    print(f"问题：{question}")

    start = time.perf_counter()
    final = await run_research_detailed(
        question, client, s.deepseek_model, s.max_agent_steps
    )
    wall = time.perf_counter() - start

    print("\n── 主编拆出的子问题 ──")
    for i, q in enumerate(final["sub_questions"], start=1):
        print(f"  {i}. {q}")
    print("\n── 各记者 ──")
    for f in sorted(final["findings"], key=lambda f: f["index"]):
        n_tools = sum(1 for k in final["tool_logs"] if k.startswith(f"r{f['index']}:"))
        print(
            f"  [{f['index']}] {'ok' if f['ok'] else '失败'}  工具 {n_tools} 次  回答 {len(f['answer'])} 字"
        )
    print("\n── 报告 ──")
    print(final["report"])
    # 资料卡原文：报告写错时，用来分清是记者查错了，还是 Writer 自己加的
    print("\n── 资料卡原文 ──")
    print(render_report(final["findings"]))
    rows = [_stats("多 Agent", wall, final["llm_logs"], final["tool_logs"])]
    _print_by_node(wall, final["llm_logs"])
    if args.check:
        await _print_check(final, client, s.deepseek_model)

    if args.compare:
        print("\n── 单 Agent 跑同一道题 ──")
        start = time.perf_counter()
        run = await run_graph_detailed(
            question, client, s.deepseek_model, s.max_agent_steps
        )
        wall = time.perf_counter() - start
        print(run.answer)
        rows.append(_stats("单 Agent", wall, run.llm_logs, run.tool_logs))

    _print_stats(rows)


if __name__ == "__main__":
    import asyncio

    asyncio.run(_main())
