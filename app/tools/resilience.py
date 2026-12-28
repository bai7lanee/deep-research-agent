"""容错工具箱：超时 + 重试（降级写在各个工具里，因为每个工具的"备胎"不一样）。

三件套各管一种情况：
  超时：电话打出去没人接，最多等多久就挂断（不能无限等）→ 写在 make_client 的 timeout 里
  重试：临时性的失败，隔一会儿再拨，最多拨 MAX_ATTEMPTS 次 → 本文件的 http_retry
  降级：重拨也不行，换一条退路，给出"差一点但能用"的结果 → 各工具自己写
都不行，才把错误交回给 LLM（run_tool 的 except）。
"""

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

RAG_TIMEOUT = 10.0  # 秒。实测冷启动 4.12 秒，留出一倍多的余量（httpx 默认只等 5 秒，冷启动时太紧了）
WEB_TIMEOUT = 15.0  # 秒。外部服务，网络更不稳定
MAX_ATTEMPTS = 3  # 最多打几次电话（第 1 次 + 重试 2 次）


class ServiceUnavailable(Exception):
    """D11：通过 MCP 找检索服务没成功（连不上、超时、对方报错）。

    MCP 客户端出错时抛的不是 httpx 的异常（实测：没启动是 RuntimeError，503 是 MCPError），也不告诉我们状态码，
    直接交给 is_retryable 会全部判成"不重试"。所以 rag.py 把它们统一包成这一种。
    检索只是读，重复几次没有副作用，所以一律可以重试。
    """


def is_retryable(exc: BaseException) -> bool:
    """判断这个异常值不值得重试。返回 True / False。

    值得重试（临时性的，过一会儿可能就好了）：
      - 超时：httpx.TimeoutException
      - 连不上：httpx.ConnectError
      - 对方返回 429 或 5xx：httpx.HTTPStatusError，状态码在 exc.response.status_code
    不值得重试（再试多少次都一样）：其他所有情况，比如 401、432、400、422，以及我们自己代码的 bug

    提示：isinstance(exc, 某个异常类) 可以判断异常是不是这一种。
    """
    if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, ServiceUnavailable)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return 500 <= code < 600 or code == 429
    return False


# 给"打一次电话"的 async 函数戴上它，失败时就会按规则重拨。
http_retry = retry(
    retry=retry_if_exception(is_retryable),  # 什么情况下重拨：交给 is_retryable 判断
    stop=stop_after_attempt(MAX_ATTEMPTS),  # 最多拨几次
    wait=wait_exponential(
        multiplier=0.5, max=4
    ),  # 两次之间等多久：0.5 秒、1 秒、2 秒……越等越久
    reraise=True,  # 拨完还失败：抛出最后那个原始异常（不包成 tenacity 的 RetryError）
)
