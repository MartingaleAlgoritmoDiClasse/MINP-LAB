import json
import math
import threading
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

import app

from providers import get_provider
from providers.llama_cpp import LlamaCppProvider
from providers.ollama import OllamaProvider
from providers.openai_compat import OpenAICompatProvider


class FakeHTTPResponse:
    """Minimal fake urllib response used by provider tests."""

    def __init__(self, *, body=None, lines=None):
        self._body = body.encode("utf-8") if isinstance(body, str) else (body or b"")
        self._lines = [
            line if isinstance(line, bytes) else line.encode("utf-8")
            for line in (lines or [])
        ]
        self.closed = False

    def read(self):
        return self._body

    def close(self):
        self.closed = True

    def __iter__(self):
        return iter(self._lines)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class ProviderSmokeTests(unittest.TestCase):
    """Focused tests for backend adapters without starting a real HTTP server."""

    def test_get_provider_registry(self):
        self.assertIsInstance(get_provider("llama_cpp", "http://127.0.0.1:8089"), LlamaCppProvider)
        self.assertIsInstance(get_provider("ollama", "http://127.0.0.1:11434"), OllamaProvider)
        self.assertIsInstance(
            get_provider("openai_compat", "http://127.0.0.1:8089/v1"), OpenAICompatProvider
        )
        with self.assertRaises(ValueError):
            get_provider("unknown", "http://127.0.0.1:9999")

    def test_llama_next_token_probs_normalizes_and_sorts(self):
        payload = {
            "completion_probabilities": [
                {
                    "top_logprobs": [
                        {"token": "low", "logprob": -2.0},
                        {"token": "high", "prob": 0.8},
                        {"tok_str": "mid", "id": 7, "prob": 0.5},
                    ]
                }
            ]
        }

        with patch(
            "providers.llama_cpp.urllib.request.urlopen",
            return_value=FakeHTTPResponse(body=json.dumps(payload)),
        ):
            provider = LlamaCppProvider("http://127.0.0.1:8089")
            tokens = provider.next_token_probs(model="demo", prompt="ciao", top_n=3)

        self.assertEqual([token["token"] for token in tokens], ["high", "mid", "low"])
        self.assertAlmostEqual(tokens[0]["logprob"], math.log(0.8), places=6)
        self.assertAlmostEqual(tokens[2]["prob"], math.exp(-2.0), places=6)
        self.assertEqual(tokens[1]["id"], 7)

    def test_llama_generate_stream_builds_xtc_payload_and_parses_sse(self):
        captured = {}
        response = FakeHTTPResponse(lines=[
            'data: {"content":"Hi","reasoning_content":"think","completion_probabilities":[{"top_logprobs":[{"token":"Hi","logprob":-0.1}]}]}\n',
            'data: [DONE]\n',
        ])

        def fake_urlopen(req, timeout=0):
            captured["url"] = req.full_url
            captured["timeout"] = timeout
            captured["payload"] = json.loads(req.data.decode("utf-8"))
            return response

        updates = []
        cancel_handlers = []

        with patch("providers.llama_cpp.urllib.request.urlopen", side_effect=fake_urlopen):
            provider = LlamaCppProvider("http://127.0.0.1:8089")
            provider.generate_stream(
                model="demo",
                prompt="prompt",
                max_tokens=42,
                sampling={
                    "temperature": 0.7,
                    "top_k": 12,
                    "top_p": 0.91,
                    "min_p": 0.05,
                    "repeat_penalty": 1.1,
                    "repeat_last_n": 32,
                    "xtc_probability": 0.25,
                    "xtc_threshold": 0.2,
                    "seed": 123,
                },
                on_update=updates.append,
                top_n=7,
                register_cancel=cancel_handlers.append,
            )

        self.assertEqual(captured["url"], "http://127.0.0.1:8089/completion")
        self.assertEqual(
            captured["payload"]["samplers"],
            ["penalties", "temperature", "top_k", "top_p", "min_p", "xtc"],
        )
        self.assertEqual(captured["payload"]["n_probs"], 7)
        self.assertEqual(captured["payload"]["n_predict"], 42)
        self.assertEqual(captured["payload"]["seed"], 123)
        self.assertEqual(len(updates), 1)
        self.assertEqual(updates[0]["content"], "Hi")
        self.assertEqual(updates[0]["reasoning"], "think")
        self.assertAlmostEqual(updates[0]["alternatives"][0]["prob"], math.exp(-0.1), places=6)
        self.assertEqual(len(cancel_handlers), 1)
        self.assertFalse(response.closed)
        cancel_handlers[0]()
        self.assertTrue(response.closed)

    def test_ollama_generate_stream_clamps_top_logprobs_and_parses_chunks(self):
        captured = {}
        response = FakeHTTPResponse(lines=[
            '{"response":"A","thinking":"B","logprobs":[{"top_logprobs":[{"token":"A","logprob":-0.2},{"token":"B","logprob":-1.5}]}]}\n',
        ])

        def fake_urlopen(req, timeout=0):
            captured["url"] = req.full_url
            captured["timeout"] = timeout
            captured["payload"] = json.loads(req.data.decode("utf-8"))
            return response

        updates = []
        cancel_handlers = []

        with patch("providers.ollama.urllib.request.urlopen", side_effect=fake_urlopen):
            provider = OllamaProvider("http://127.0.0.1:11434")
            provider.generate_stream(
                model="demo",
                prompt="prompt",
                max_tokens=24,
                sampling={"temperature": 0.8, "top_k": 20, "top_p": 0.95, "min_p": 0.02},
                on_update=updates.append,
                top_n=99,
                register_cancel=cancel_handlers.append,
            )

        self.assertEqual(captured["url"], "http://127.0.0.1:11434/api/generate")
        self.assertEqual(captured["payload"]["top_logprobs"], 20)
        self.assertEqual(captured["payload"]["options"]["num_predict"], 24)
        self.assertEqual(len(updates), 1)
        self.assertEqual(updates[0]["content"], "A")
        self.assertEqual(updates[0]["reasoning"], "B")
        self.assertEqual(len(updates[0]["alternatives"]), 2)
        self.assertAlmostEqual(updates[0]["alternatives"][0]["prob"], math.exp(-0.2), places=6)
        self.assertEqual(len(cancel_handlers), 1)
        self.assertFalse(response.closed)
        cancel_handlers[0]()
        self.assertTrue(response.closed)

    def test_llama_prepends_system_prompt_without_chat_markers(self):
        captured = {}
        payload = {"completion_probabilities": []}

        def fake_urlopen(req, timeout=0):
            captured["payload"] = json.loads(req.data.decode("utf-8"))
            return FakeHTTPResponse(body=json.dumps(payload))

        with patch("providers.llama_cpp.urllib.request.urlopen", side_effect=fake_urlopen):
            provider = LlamaCppProvider("http://127.0.0.1:8089")
            provider.next_token_probs(
                model="demo",
                prompt="Write a short tale.",
                system_prompt="You are a fantasy writer.",
                top_n=5,
            )

        self.assertEqual(
            captured["payload"]["prompt"],
            "You are a fantasy writer.\n\nWrite a short tale.",
        )

    def test_ollama_prepends_system_prompt_without_chat_markers(self):
        captured = {}

        def fake_urlopen(req, timeout=0):
            captured["payload"] = json.loads(req.data.decode("utf-8"))
            return FakeHTTPResponse(body=json.dumps({"logprobs": []}))

        with patch("providers.ollama.urllib.request.urlopen", side_effect=fake_urlopen):
            provider = OllamaProvider("http://127.0.0.1:11434")
            provider.next_token_probs(
                model="demo",
                prompt="Write a short tale.",
                system_prompt="You are a fantasy writer.",
                top_n=5,
            )

        self.assertEqual(
            captured["payload"]["prompt"],
            "You are a fantasy writer.\n\nWrite a short tale.",
        )

    def test_openai_compat_capabilities(self):
        provider = OpenAICompatProvider("http://127.0.0.1:8000/v1")
        caps = provider.capabilities()
        self.assertTrue(caps["supports_native_chat"])
        self.assertFalse(caps["supports_native_xtc"])
        self.assertEqual(caps["max_top_logprobs"], 20)
        self.assertTrue(caps.get("beta"))

    def test_openai_compat_list_models(self):
        provider = OpenAICompatProvider("http://127.0.0.1:8000/v1")
        fake_body = json.dumps({"data": [{"id": "model-a"}, {"id": "model-b"}]})

        with patch(
            "providers.openai_compat.urllib.request.urlopen",
            return_value=FakeHTTPResponse(body=fake_body),
        ):
            models = provider.list_models()

        self.assertEqual(
            models,
            [{"id": "model-a", "loaded": True}, {"id": "model-b", "loaded": True}],
        )

    def test_openai_compat_next_token_caps_top_logprobs_and_filters_params(self):
        provider = OpenAICompatProvider("http://127.0.0.1:8000/v1")
        captured = {}

        def fake_urlopen(req, timeout=180):
            captured["url"] = req.full_url
            captured["payload"] = json.loads(req.data.decode("utf-8"))
            resp_data = {
                "choices": [
                    {
                        "logprobs": {
                            "content": [
                                {
                                    "top_logprobs": [
                                        {"token": "the", "logprob": -0.2},
                                        {"token": "a", "logprob": -1.5},
                                    ]
                                }
                            ]
                        }
                    }
                ]
            }
            return FakeHTTPResponse(body=json.dumps(resp_data))

        with patch("providers.openai_compat.urllib.request.urlopen", side_effect=fake_urlopen):
            tokens = provider.next_token_probs("model-a", "Hello", top_n=100)

        payload = captured["payload"]
        self.assertEqual(captured["url"], "http://127.0.0.1:8000/v1/chat/completions")
        self.assertIs(payload.get("logprobs"), True)
        self.assertEqual(payload.get("top_logprobs"), 20)
        for unsupported in ("min_p", "top_k", "repeat_penalty", "xtc_probability", "xtc_threshold"):
            self.assertNotIn(unsupported, payload)
        self.assertEqual(tokens[0]["token"], "the")
        self.assertGreater(tokens[0]["prob"], tokens[1]["prob"])

    def test_openai_compat_generate_stream_filters_unsupported_params(self):
        provider = OpenAICompatProvider("http://127.0.0.1:8000/v1")
        captured = {}
        response = FakeHTTPResponse(lines=[
            'data: {"choices":[{"delta":{"content":" world","reasoning_content":"step"},'
            '"logprobs":{"content":[{"top_logprobs":[{"token":" world","logprob":-0.1}]}]}}]}\n',
            'data: [DONE]\n',
        ])

        def fake_urlopen(req, timeout=600):
            captured["url"] = req.full_url
            captured["payload"] = json.loads(req.data.decode("utf-8"))
            return response

        updates = []
        cancel_handlers = []
        with patch("providers.openai_compat.urllib.request.urlopen", side_effect=fake_urlopen):
            provider.generate_stream(
                model="model-a",
                prompt="Hello",
                max_tokens=16,
                sampling={
                    "temperature": 0.7,
                    "top_p": 0.95,
                    "top_k": 40,
                    "min_p": 0.05,
                    "repeat_penalty": 1.1,
                    "xtc_probability": 0.5,
                    "seed": 42,
                },
                on_update=updates.append,
                top_n=50,
                register_cancel=cancel_handlers.append,
            )

        payload = captured["payload"]
        self.assertEqual(captured["url"], "http://127.0.0.1:8000/v1/chat/completions")
        self.assertIs(payload.get("logprobs"), True)
        self.assertEqual(payload.get("top_logprobs"), 20)
        self.assertEqual(payload.get("seed"), 42)
        for unsupported in ("min_p", "top_k", "repeat_penalty", "xtc_probability", "xtc_threshold"):
            self.assertNotIn(unsupported, payload)
        self.assertEqual(len(updates), 1)
        self.assertEqual(updates[0]["content"], " world")
        self.assertEqual(updates[0]["reasoning"], "step")
        self.assertEqual(len(updates[0]["alternatives"]), 1)
        self.assertAlmostEqual(updates[0]["alternatives"][0]["prob"], math.exp(-0.1), places=6)
        self.assertEqual(len(cancel_handlers), 1)
        self.assertFalse(response.closed)
        cancel_handlers[0]()
        self.assertTrue(response.closed)


class AppHandlerTests(unittest.TestCase):
    """Unit tests for small handler helpers that do not require sockets."""

    def test_read_json_or_400_returns_payload_for_valid_json(self):
        handler = app.AppHandler.__new__(app.AppHandler)
        handler._read_json = lambda: {"ok": True}
        calls = []
        handler._send_json = lambda code, payload: calls.append((code, payload))

        body = handler._read_json_or_400()

        self.assertEqual(body, {"ok": True})
        self.assertEqual(calls, [])

    def test_read_json_or_400_returns_400_for_invalid_json(self):
        handler = app.AppHandler.__new__(app.AppHandler)

        def raise_invalid_json():
            raise json.JSONDecodeError("bad json", "{", 0)

        calls = []
        handler._read_json = raise_invalid_json
        handler._send_json = lambda code, payload: calls.append((code, payload))

        body = handler._read_json_or_400()

        self.assertIsNone(body)
        self.assertEqual(calls, [(400, {"error": "invalid JSON body"})])


class ApiEndpointTests(unittest.TestCase):
    """HTTP-level tests that exercise the stdlib server end to end."""

    @classmethod
    def setUpClass(cls):
        cls.server = app.ThreadingHTTPServer(("127.0.0.1", 0), app.AppHandler)
        cls.base_url = f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def _post_invalid_json(self, path):
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=b"{invalid json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(ctx.exception.code, 400)
        payload = json.loads(ctx.exception.read().decode("utf-8"))
        self.assertEqual(payload, {"error": "invalid JSON body"})

    def test_next_token_returns_400_for_invalid_json(self):
        self._post_invalid_json("/api/next_token")

    def test_stop_returns_400_for_invalid_json(self):
        self._post_invalid_json("/api/stop")

    def test_generate_returns_400_for_invalid_json(self):
        self._post_invalid_json("/api/generate")

    def test_config_returns_limits_and_provider_capabilities(self):
        with urllib.request.urlopen(f"{self.base_url}/api/config", timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        self.assertEqual(payload["limits"]["max_max_tokens"], app.MAX_MAX_TOKENS)
        self.assertIn("llama_cpp", payload["providers"])
        self.assertIn("ollama", payload["providers"])
        self.assertIn("openai_compat", payload["providers"])
        self.assertIn("supports_native_chat", payload["providers"]["llama_cpp"])
        self.assertIn("max_top_logprobs", payload["providers"]["ollama"])


if __name__ == "__main__":
    unittest.main()
