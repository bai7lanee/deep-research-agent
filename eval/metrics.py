"""D8-4：Agent 评测的指标计算（核心，你来写）。全部是纯函数：不调 LLM、不读文件，给数据、算数字。

测试：uv run pytest tests/test_eval_metrics.py -x
"""

from app.agent_core import LlmLog


def tool_marks(expected: list[str], called: list[str]) -> dict[str, int | None]:
    """一道工具选择题的四个标记。expected 是期望的工具，called 是 Agent 实际调用的工具（按调用顺序，可能重复）。

    规则（只比工具名，不比参数和顺序；同一个工具调了几次都只算一次）：
      E = 期望的工具集合，A = 实际调用的工具集合
      recall    E ⊆ A → 1，否则 0；E 为空时这一项没有意义 → None
      no_extra  A ⊆ E → 1，否则 0
      exact     A == E → 1，否则 0
      no_call   只给 E 为空的题打：A 为空 → 1，否则 0；E 不为空 → None

    返回：{"recall": ..., "no_extra": ..., "exact": ..., "no_call": ...}

    提示：
      - list 怎么变成去重的集合？集合之间"是不是子集"、"相不相等"用什么写？
      - bool 转成 0/1：int(True) == 1
    """
    E = set(expected)
    A = set(called)
    if not E:
        recall = None
        no_call = int(not A)
    else:
        recall = int(E <= A)
        no_call = None

    no_extra = int(A <= E)
    exact = int(A == E)

    return {"recall": recall, "no_extra": no_extra, "exact": exact, "no_call": no_call}


def rate(values: list[int | float | None]) -> float | None:
    """求平均，跳过 None。全是 None（或者列表是空的）→ 返回 None，不要除以 0。

    用途：一列标记（比如 70 道题的 exact）→ 一个比率；也可以给 ok/error 的 0/1 求"工具成功率"。
    """
    total = cnt = 0
    for value in values:
        if value is None:
            continue
        total += value
        cnt += 1
    if cnt == 0:
        return None
    return total / cnt


def percentile(values: list[float], q: float) -> float:
    """第 q 百分位（0 ≤ q ≤ 100），线性插值，和 numpy.percentile 的默认算法一致。

    步骤：排序 → 位置 pos = q / 100 × (n − 1) → 取 pos 左右两个数，按 pos 的小数部分插值。
    例：[2, 3, 3, 4, 4, 5, 5, 6, 9, 30]，P50 = 4.5，P90 = 11.1

    提示：
      - 不要改传进来的列表（排序用 sorted，不用 .sort()）
      - 左边下标是 pos 向下取整；右边下标是左边 + 1，但不能超出最后一个（q = 100 时）
      - 空列表没法算，直接 raise ValueError
    """
    if not set(values):
        raise ValueError(f"错误: values列表不能为空")
    n = len(values)
    sorted_v = sorted(values)
    pos = q / 100 * (n - 1)
    flo = pos - int(pos)
    left, right = sorted_v[int(pos)], sorted_v[min(int(pos - 0) + 1, n - 1)]
    return right * (flo) + left * (1 - flo)


def cost(log: LlmLog, price: dict[str, float]) -> float:
    """一张小票花了多少钱（元）。price 是每百万 token 的单价：
        {"input_miss": 未命中缓存的输入单价, "input_hit": 命中缓存的输入单价, "output": 输出单价}

    注意：log.prompt_tokens 里已经【包含】了 log.cache_hit_tokens，别把命中的部分算两遍。
    例：输入 3500（其中命中 1000），输出 20，单价 2 / 0.2 / 3 → 0.00526 元
    """
    input_miss_tokens = log.prompt_tokens - log.cache_hit_tokens
    total = (
        price["input_miss"] * input_miss_tokens
        + price["input_hit"] * log.cache_hit_tokens
        + price["output"] * log.completion_tokens
    )
    return total / 10**6
