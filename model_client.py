"""Send one question to DeepSeek Flash and print its answer."""

import os
import sys
from json import JSONDecodeError

from openai import (
    APIConnectionError,
    APIResponseValidationError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
)


_BASE_URL = "https://api.deepseek.com"
_MODEL = "deepseek-flash"
_API_KEY_ENV = "DEEPSEEK_API_KEY"
_STATUS_MESSAGES = {
    400: "DeepSeek 拒绝了请求，请检查模型名称和请求参数。",
    401: "DeepSeek 鉴权失败，请检查 DEEPSEEK_API_KEY。",
    402: "DeepSeek 账户余额不足，请检查账户余额。",
    403: "DeepSeek 拒绝访问，请检查账户权限。",
    422: "DeepSeek 拒绝了请求，请检查模型名称和请求参数。",
    429: "DeepSeek 请求频率过高，请稍后重试。",
}


class DeepSeekConfigurationError(Exception):
    """The local configuration prevents a DeepSeek request."""


class DeepSeekResponseError(Exception):
    """DeepSeek returned an incomplete or unusable answer."""


def ask_deepseek(question: str, api_key: str) -> str:
    """Send one question and return the complete answer as plain text."""
    if os.environ.get("OPENAI_CUSTOM_HEADERS", "").strip():
        raise DeepSeekConfigurationError(
            "检测到 OPENAI_CUSTOM_HEADERS。请在当前终端取消设置该变量后重试，"
            "以免将其他服务的请求头发送给 DeepSeek。"
        )
    if not api_key.isascii() or not api_key.isprintable() or " " in api_key:
        raise DeepSeekConfigurationError("DEEPSEEK_API_KEY 格式无效，请重新设置密钥。")

    with OpenAI(
        api_key=api_key,
        base_url=_BASE_URL,
        timeout=60.0,
        max_retries=0,
    ) as client:
        completion = client.chat.completions.create(
            model=_MODEL,
            messages=[{"role": "user", "content": question}],
            stream=False,
            max_tokens=2048,
            extra_body={"thinking": {"type": "disabled"}},
        )

    choices = getattr(completion, "choices", None)
    if not isinstance(choices, list) or not choices:
        raise DeepSeekResponseError("DeepSeek 没有返回回答，请重试。")
    choice = choices[0]
    finish_reason = getattr(choice, "finish_reason", None)
    if finish_reason == "length":
        raise DeepSeekResponseError("DeepSeek 的回答达到长度上限，请缩小问题范围后重试。")
    if finish_reason != "stop":
        raise DeepSeekResponseError("DeepSeek 未能完成回答，请换个问法或稍后重试。")
    content = getattr(getattr(choice, "message", None), "content", None)
    if not isinstance(content, str) or not content.strip():
        raise DeepSeekResponseError("DeepSeek 返回了空回答，请重试。")
    return content


def main() -> int:
    api_key = os.environ.get(_API_KEY_ENV, "").strip()
    if not api_key:
        print("请先在当前终端设置 DEEPSEEK_API_KEY。", file=sys.stderr)
        return 1

    try:
        question = input("请输入一个问题：").strip()
        if not question:
            print("问题不能为空。", file=sys.stderr)
            return 1
        answer = ask_deepseek(question, api_key)
    except (EOFError, KeyboardInterrupt):
        print("\n已取消。", file=sys.stderr)
        return 1
    except APITimeoutError:
        print("请求 DeepSeek 超时，请稍后重试。", file=sys.stderr)
    except APIConnectionError:
        print("无法连接 DeepSeek，请检查网络后重试。", file=sys.stderr)
    except APIStatusError as error:
        message = _STATUS_MESSAGES.get(error.status_code)
        if message is None:
            if error.status_code >= 500:
                message = f"DeepSeek 服务暂时不可用（HTTP {error.status_code}），请稍后重试。"
            else:
                message = f"DeepSeek 请求失败（HTTP {error.status_code}）。"
        print(message, file=sys.stderr)
    except (APIResponseValidationError, JSONDecodeError):
        print("DeepSeek 响应格式异常，请稍后重试。", file=sys.stderr)
    except (DeepSeekConfigurationError, DeepSeekResponseError) as error:
        print(error, file=sys.stderr)
    else:
        print(answer)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
