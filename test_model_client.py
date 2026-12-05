import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

import httpx
from openai import OpenAI

import model_client


def completion_response(content="这是 DeepSeek 的回答。", finish_reason="stop"):
    return httpx.Response(
        200,
        json={
            "id": "completion-test",
            "object": "chat.completion",
            "created": 0,
            "model": "deepseek-flash",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish_reason,
                    "message": {"role": "assistant", "content": content},
                }
            ],
        },
    )


class ModelClientTests(unittest.TestCase):
    def run_command(
        self,
        responder,
        *,
        question="怎样继续学习？",
        api_key="test-key",
        extra_env=None,
        input_error=None,
    ):
        requests = []
        sdk_options = {}
        stdout = StringIO()
        stderr = StringIO()
        environment = {"DEEPSEEK_API_KEY": api_key, **(extra_env or {})}

        def handle_request(request):
            requests.append(request)
            return responder(request)

        def create_client(**options):
            sdk_options.update(options)
            transport = httpx.MockTransport(handle_request)
            return OpenAI(**options, http_client=httpx.Client(transport=transport))

        with (
            patch.dict(model_client.os.environ, environment, clear=True),
            patch("builtins.input", return_value=question, side_effect=input_error),
            patch.object(model_client, "OpenAI", side_effect=create_client),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            exit_code = model_client.main()

        return exit_code, stdout.getvalue(), stderr.getvalue(), requests, sdk_options

    def test_single_question_uses_deepseek_and_prints_answer(self):
        exit_code, stdout, stderr, requests, options = self.run_command(
            lambda request: completion_response()
        )

        self.assertEqual(exit_code, 0)
        self.assertEqual(stdout, "这是 DeepSeek 的回答。\n")
        self.assertEqual(stderr, "")
        self.assertEqual(len(requests), 1)
        request = requests[0]
        self.assertEqual(str(request.url), "https://api.deepseek.com/chat/completions")
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.headers["Authorization"], "Bearer test-key")
        self.assertEqual(
            json.loads(request.content),
            {
                "model": "deepseek-flash",
                "messages": [{"role": "user", "content": "怎样继续学习？"}],
                "stream": False,
                "max_tokens": 2048,
                "thinking": {"type": "disabled"},
            },
        )
        self.assertEqual(options["timeout"], 60.0)
        self.assertEqual(options["max_retries"], 0)

    def test_missing_key_or_blank_question_skips_the_request(self):
        cases = (("   ", "怎样学习？", "DEEPSEEK_API_KEY"), ("test-key", "  ", "不能为空"))
        for api_key, question, expected_message in cases:
            with self.subTest(question=question):
                exit_code, stdout, stderr, requests, _ = self.run_command(
                    lambda request: completion_response(), question=question, api_key=api_key
                )
                self.assertEqual(exit_code, 1)
                self.assertEqual(stdout, "")
                self.assertIn(expected_message, stderr)
                self.assertEqual(requests, [])

    def test_openai_custom_headers_block_the_request(self):
        exit_code, stdout, stderr, requests, _ = self.run_command(
            lambda request: completion_response(),
            extra_env={"OPENAI_CUSTOM_HEADERS": "authorization: Bearer dummy-other-key"},
        )
        self.assertEqual(exit_code, 1)
        self.assertEqual(stdout, "")
        self.assertIn("OPENAI_CUSTOM_HEADERS", stderr)
        self.assertNotIn("dummy-other-key", stderr)
        self.assertEqual(requests, [])

    def test_invalid_key_format_is_reported_without_sending_a_request(self):
        for invalid_key in ("fake-全角", "fake\nkey", "fake key"):
            with self.subTest(api_key=invalid_key):
                exit_code, stdout, stderr, requests, _ = self.run_command(
                    lambda request: completion_response(), api_key=invalid_key
                )
                self.assertEqual(exit_code, 1)
                self.assertEqual(stdout, "")
                self.assertIn("DEEPSEEK_API_KEY 格式无效", stderr)
                self.assertNotIn(invalid_key, stderr)
                self.assertEqual(requests, [])

    def test_cancelled_input_skips_the_request(self):
        for input_error in (KeyboardInterrupt, EOFError):
            with self.subTest(input_error=input_error):
                exit_code, stdout, stderr, requests, _ = self.run_command(
                    lambda request: completion_response(), input_error=input_error
                )
                self.assertEqual(exit_code, 1)
                self.assertEqual(stdout, "")
                self.assertIn("已取消", stderr)
                self.assertEqual(requests, [])

    def test_http_errors_are_explained_without_exposing_the_response_or_retrying(self):
        cases = {401: "鉴权失败", 402: "余额不足", 429: "频率过高", 503: "服务暂时不可用"}
        for status, expected_message in cases.items():
            with self.subTest(status=status):
                exit_code, stdout, stderr, requests, _ = self.run_command(
                    lambda request: httpx.Response(
                        status, json={"error": {"message": "sensitive server detail"}}
                    )
                )
                self.assertEqual(exit_code, 1)
                self.assertEqual(stdout, "")
                self.assertIn(expected_message, stderr)
                self.assertNotIn("test-key", stderr)
                self.assertNotIn("sensitive server detail", stderr)
                self.assertEqual(len(requests), 1)

    def test_timeout_and_connection_error_do_not_retry(self):
        cases = ((httpx.ReadTimeout, "超时"), (httpx.ConnectError, "无法连接"))
        for error_type, expected_message in cases:
            with self.subTest(error=error_type):
                def fail_request(request):
                    raise error_type("simulated connection problem", request=request)

                exit_code, stdout, stderr, requests, _ = self.run_command(fail_request)
                self.assertEqual(exit_code, 1)
                self.assertEqual(stdout, "")
                self.assertIn(expected_message, stderr)
                self.assertEqual(len(requests), 1)

    def test_blank_or_truncated_answer_is_reported(self):
        cases = (("   ", "stop", "空回答"), ("未完成", "length", "长度上限"))
        for content, finish_reason, expected_message in cases:
            with self.subTest(finish_reason=finish_reason):
                exit_code, stdout, stderr, requests, _ = self.run_command(
                    lambda request: completion_response(content, finish_reason)
                )
                self.assertEqual(exit_code, 1)
                self.assertEqual(stdout, "")
                self.assertIn(expected_message, stderr)
                self.assertEqual(len(requests), 1)

    def test_invalid_http_response_is_reported(self):
        exit_code, stdout, stderr, requests, _ = self.run_command(
            lambda request: httpx.Response(
                200, content=b"{", headers={"Content-Type": "application/json"}
            )
        )
        self.assertEqual(exit_code, 1)
        self.assertEqual(stdout, "")
        self.assertIn("响应格式异常", stderr)
        self.assertEqual(len(requests), 1)


if __name__ == "__main__":
    unittest.main()
