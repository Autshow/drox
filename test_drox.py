#!/usr/bin/env python3
"""Unit tests for drox v1 against a local mock OpenAI-compatible upstream."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import drox


class MockUpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # noqa: N802
        pass

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        self.server.calls.append(body)
        status, ctype, data = self.server.responder(body.get("model"), body)
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def start_upstream(responder):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstreamHandler)
    srv.calls = []
    srv.responder = responder
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def chat_response(model, content="hello", prompt_tokens=12, completion_tokens=5, usage=True):
    obj = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
    }
    if usage:
        obj["usage"] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
    return obj


def sse_chunks(model, prompt_tokens=10, completion_tokens=4):
    lines = [
        b'data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":"Hel"}}]}\n\n',
        b'data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"lo"}}]}\n\n',
        (
            'data: ' + json.dumps({
                "id": "c1",
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }) + "\n\n"
        ).encode(),
        b"data: [DONE]\n\n",
    ]
    return b"".join(lines)


class DroxTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "ledger.db")
        os.environ.pop("DROX_TEST_AUTH", None)
        os.environ["DROX_TEST_PROVIDER_KEY"] = "sk-test"

    def tearDown(self):
        self.tmp.cleanup()

    def make_config(self, upstream_url, models=None, routes=None, **overrides):
        cfg = {
            "host": "127.0.0.1",
            "port": 0,
            "db": self.db,
            "timeout_seconds": 5,
            "api_key_env": "DROX_TEST_AUTH",
            "monthly_budget_usd": 0,
            "providers": {
                "mock": {
                    "base_url": upstream_url + "/v1",
                    "api_key_env": "DROX_TEST_PROVIDER_KEY",
                    "send_stream_options": True,
                }
            },
            "models": models
            or [
                {
                    "id": "m1",
                    "upstream": "mock/fast",
                    "provider": "mock",
                    "pricing": {"in": 1.0, "out": 2.0},
                },
                {
                    "id": "m2",
                    "upstream": "mock/fallback",
                    "provider": "mock",
                    "pricing": {"in": 0, "out": 0},
                },
                {
                    "id": "long1",
                    "upstream": "mock/long",
                    "provider": "mock",
                    "pricing": {"in": 0.5, "out": 0.5},
                },
            ],
            "routes": routes
            or {
                "auto": {
                    "long_context_tokens": 30000,
                    "long_on_image": True,
                    "default": ["m1", "m2"],
                    "long": ["long1", "m1"],
                }
            },
        }
        cfg.update(overrides)
        return cfg

    def start_drox(self, cfg):
        srv = drox.DroxServer(("127.0.0.1", 0), drox.Handler, cfg)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return f"http://127.0.0.1:{srv.server_address[1]}"

    def post(self, base, path, payload, headers=None):
        req = urllib.request.Request(
            base + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", **(headers or {})},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, resp.read(), dict(resp.headers)
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read(), dict(exc.headers)

    def get(self, base, path, headers=None):
        req = urllib.request.Request(base + path, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, resp.read(), dict(resp.headers)
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read(), dict(exc.headers)

    def rows(self):
        return drox.db_query(self.db, "SELECT * FROM requests ORDER BY id")

    # ----------------------------------------------------------------- tests
    def test_non_stream_success_ledger_and_headers(self):
        def responder(model, body):
            data = json.dumps(chat_response(model, "hello world")).encode()
            return 200, "application/json", data

        up = start_upstream(responder)
        self.addCleanup(up.shutdown)
        base = self.start_drox(self.make_config(f"http://127.0.0.1:{up.server_address[1]}"))
        status, body, headers = self.post(
            base, "/v1/chat/completions", {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "hello world")
        self.assertEqual(headers.get("X-Drox-Provider"), "mock")
        self.assertEqual(headers.get("X-Drox-Model"), "mock/fast")
        self.assertEqual(headers.get("X-Drox-Attempts"), "1")
        self.assertEqual(up.calls[0]["model"], "mock/fast")
        rows = self.rows()
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["model"], "mock/fast")
        self.assertEqual(r["prompt_tokens"], 12)
        self.assertEqual(r["completion_tokens"], 5)
        self.assertEqual(r["total_tokens"], 17)
        self.assertEqual(r["usage_source"], "upstream")
        self.assertAlmostEqual(r["cost_usd"], (12 * 1.0 + 5 * 2.0) / 1e6, places=10)
        self.assertEqual(r["attempts"], 1)

    def test_failover_on_500_then_success(self):
        def responder(model, body):
            if model == "mock/fast":
                return 500, "application/json", b'{"error":"boom"}'
            return 200, "application/json", json.dumps(chat_response(model, "from fallback")).encode()

        up = start_upstream(responder)
        self.addCleanup(up.shutdown)
        base = self.start_drox(self.make_config(f"http://127.0.0.1:{up.server_address[1]}"))
        status, body, headers = self.post(
            base, "/v1/chat/completions", {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "from fallback")
        self.assertEqual(headers.get("X-Drox-Attempts"), "2")
        self.assertEqual(headers.get("X-Drox-Model"), "mock/fallback")
        self.assertEqual([c["model"] for c in up.calls], ["mock/fast", "mock/fallback"])
        r = self.rows()[0]
        self.assertEqual(r["model"], "mock/fallback")
        self.assertEqual(r["attempts"], 2)
        self.assertEqual(r["status"], "ok")

    def test_failover_on_429_and_all_fail_records_error(self):
        def responder(model, body):
            if model == "mock/fast":
                return 429, "application/json", b'{"error":"rate limited"}'
            return 503, "application/json", b'{"error":"down"}'

        up = start_upstream(responder)
        self.addCleanup(up.shutdown)
        base = self.start_drox(self.make_config(f"http://127.0.0.1:{up.server_address[1]}"))
        status, body, headers = self.post(
            base, "/v1/chat/completions", {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}
        )
        self.assertEqual(status, 503)
        self.assertEqual(headers.get("X-Drox-Attempts"), "2")
        self.assertIn("error", json.loads(body))
        r = self.rows()[0]
        self.assertEqual(r["status"], "error")
        self.assertEqual(r["http_status"], 503)
        self.assertEqual(r["attempts"], 2)
        self.assertEqual(len(up.calls), 2)

    def test_non_retryable_400_does_not_failover(self):
        def responder(model, body):
            return 400, "application/json", b'{"error":"bad request"}'

        up = start_upstream(responder)
        self.addCleanup(up.shutdown)
        base = self.start_drox(self.make_config(f"http://127.0.0.1:{up.server_address[1]}"))
        status, body, headers = self.post(
            base, "/v1/chat/completions", {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}
        )
        self.assertEqual(status, 400)
        self.assertEqual(len(up.calls), 1)
        self.assertEqual(self.rows()[0]["status"], "error")

    def test_streaming_relays_sse_and_records_usage(self):
        def responder(model, body):
            return 200, "text/event-stream", sse_chunks(model, 10, 4)

        up = start_upstream(responder)
        self.addCleanup(up.shutdown)
        base = self.start_drox(self.make_config(f"http://127.0.0.1:{up.server_address[1]}"))
        status, body, headers = self.post(
            base,
            "/v1/chat/completions",
            {"model": "auto", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(status, 200)
        self.assertTrue(headers.get("Content-Type", "").startswith("text/event-stream"))
        self.assertIn(b"Hel", body)
        self.assertIn(b"[DONE]", body)
        self.assertEqual(up.calls[0]["stream_options"], {"include_usage": True})
        r = self.rows()[0]
        self.assertEqual(r["stream"], 1)
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["prompt_tokens"], 10)
        self.assertEqual(r["completion_tokens"], 4)
        self.assertEqual(r["usage_source"], "upstream")

    def test_streaming_without_usage_estimates_tokens(self):
        def responder(model, body):
            chunks = (
                b'data: {"choices":[{"index":0,"delta":{"content":"abcdefghij"}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            return 200, "text/event-stream", chunks

        up = start_upstream(responder)
        self.addCleanup(up.shutdown)
        base = self.start_drox(self.make_config(f"http://127.0.0.1:{up.server_address[1]}"))
        status, body, _ = self.post(
            base,
            "/v1/chat/completions",
            {"model": "auto", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(status, 200)
        r = self.rows()[0]
        self.assertEqual(r["usage_source"], "estimated")
        self.assertEqual(r["completion_tokens"], 2)  # 10 chars // 4

    def test_long_context_routes_to_long_model(self):
        def responder(model, body):
            return 200, "application/json", json.dumps(chat_response(model)).encode()

        up = start_upstream(responder)
        self.addCleanup(up.shutdown)
        base = self.start_drox(self.make_config(f"http://127.0.0.1:{up.server_address[1]}"))
        big = "x" * 130000  # ~32.5k estimated tokens > 30000 threshold
        status, body, headers = self.post(
            base, "/v1/chat/completions", {"model": "auto", "messages": [{"role": "user", "content": big}]}
        )
        self.assertEqual(status, 200)
        self.assertEqual(up.calls[0]["model"], "mock/long")
        self.assertEqual(headers.get("X-Drox-Model"), "mock/long")

    def test_image_routes_to_long_model(self):
        def responder(model, body):
            return 200, "application/json", json.dumps(chat_response(model)).encode()

        up = start_upstream(responder)
        self.addCleanup(up.shutdown)
        base = self.start_drox(self.make_config(f"http://127.0.0.1:{up.server_address[1]}"))
        status, _, headers = self.post(
            base,
            "/v1/chat/completions",
            {
                "model": "auto",
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": "http://x/y.png"}}],
                    }
                ],
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("X-Drox-Model"), "mock/long")

    def test_explicit_model_alias(self):
        def responder(model, body):
            return 200, "application/json", json.dumps(chat_response(model)).encode()

        up = start_upstream(responder)
        self.addCleanup(up.shutdown)
        base = self.start_drox(self.make_config(f"http://127.0.0.1:{up.server_address[1]}"))
        status, _, headers = self.post(
            base, "/v1/chat/completions", {"model": "m2", "messages": [{"role": "user", "content": "hi"}]}
        )
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("X-Drox-Model"), "mock/fallback")
        status, _, _ = self.post(
            base, "/v1/chat/completions", {"model": "nope", "messages": [{"role": "user", "content": "hi"}]}
        )
        self.assertEqual(status, 400)

    def test_auth_enforced_when_key_set(self):
        def responder(model, body):
            return 200, "application/json", json.dumps(chat_response(model)).encode()

        up = start_upstream(responder)
        self.addCleanup(up.shutdown)
        os.environ["DROX_TEST_AUTH"] = "secret123"
        self.addCleanup(lambda: os.environ.pop("DROX_TEST_AUTH", None))
        base = self.start_drox(self.make_config(f"http://127.0.0.1:{up.server_address[1]}"))
        payload = {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}
        status, _, _ = self.post(base, "/v1/chat/completions", payload)
        self.assertEqual(status, 401)
        status, _, _ = self.post(base, "/v1/chat/completions", payload, {"Authorization": "Bearer wrong"})
        self.assertEqual(status, 401)
        status, _, _ = self.post(
            base, "/v1/chat/completions", payload, {"Authorization": "Bearer secret123"}
        )
        self.assertEqual(status, 200)
        status, _, _ = self.get(base, "/health")
        self.assertEqual(status, 200)
        status, _, _ = self.get(base, "/v1/models")
        self.assertEqual(status, 401)
        status, _, _ = self.get(base, "/v1/models", {"Authorization": "Bearer secret123"})
        self.assertEqual(status, 200)

    def test_models_endpoint(self):
        up = start_upstream(lambda m, b: (200, "application/json", b"{}"))
        self.addCleanup(up.shutdown)
        base = self.start_drox(self.make_config(f"http://127.0.0.1:{up.server_address[1]}"))
        status, body, _ = self.get(base, "/v1/models")
        self.assertEqual(status, 200)
        ids = [m["id"] for m in json.loads(body)["data"]]
        self.assertIn("m1", ids)
        self.assertIn("auto", ids)

    def test_stats_endpoints(self):
        def responder(model, body):
            return 200, "application/json", json.dumps(chat_response(model)).encode()

        up = start_upstream(responder)
        self.addCleanup(up.shutdown)
        base = self.start_drox(self.make_config(f"http://127.0.0.1:{up.server_address[1]}"))
        self.post(base, "/v1/chat/completions", {"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
        status, body, _ = self.get(base, "/stats.json")
        self.assertEqual(status, 200)
        summary = json.loads(body)
        self.assertEqual(summary["totals"]["requests"], 1)
        self.assertEqual(summary["totals"]["tokens"], 17)
        self.assertAlmostEqual(summary["month"]["cost_usd"], (12 + 10) / 1e6, places=10)
        status, body, headers = self.get(base, "/stats")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("Content-Type", ""))
        self.assertIn(b"drox", body)
        self.assertIn(b"mock/fast", body)

    def test_chat_page_is_root(self):
        base = self.start_drox(self.make_config("http://127.0.0.1:9"))
        status, body, headers = self.get(base, "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("Content-Type", ""))
        self.assertIn(b'id="log"', body)
        self.assertIn(b"/v1/chat/completions", body)
        self.assertIn(b"localStorage", body)
        self.assertIn(b'id="new"', body)
        self.assertIn(b"m1", body)
        status, body, _ = self.get(base, "/chat")
        self.assertEqual(status, 200)
        self.assertIn(b"drox", body)
        status, body, _ = self.get(base, "/stats")
        self.assertEqual(status, 200)
        self.assertIn(b'href="/"', body)

    def test_budget_cap_returns_402(self):
        def responder(model, body):
            return 200, "application/json", json.dumps(chat_response(model)).encode()

        up = start_upstream(responder)
        self.addCleanup(up.shutdown)
        cfg = self.make_config(f"http://127.0.0.1:{up.server_address[1]}", monthly_budget_usd=0.000001)
        drox.db_init(self.db)
        drox.db_record(
            self.db,
            {"provider": "mock", "model": "mock/fast", "cost_usd": 0.5, "status": "ok", "http_status": 200},
        )
        base = self.start_drox(cfg)
        status, body, _ = self.post(
            base, "/v1/chat/completions", {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}
        )
        self.assertEqual(status, 402)
        self.assertEqual(json.loads(body)["error"]["code"], "budget_exhausted")
        self.assertEqual(len(up.calls), 0)

    def test_missing_provider_key_fails_cleanly(self):
        up = start_upstream(lambda m, b: (200, "application/json", b"{}"))
        self.addCleanup(up.shutdown)
        os.environ.pop("DROX_TEST_PROVIDER_KEY", None)
        base = self.start_drox(self.make_config(f"http://127.0.0.1:{up.server_address[1]}"))
        status, body, _ = self.post(
            base, "/v1/chat/completions", {"model": "m1", "messages": [{"role": "user", "content": "hi"}]}
        )
        self.assertEqual(status, 500)
        self.assertIn("no API key", json.loads(body)["error"]["message"])
        self.assertEqual(self.rows()[0]["status"], "error")


if __name__ == "__main__":
    unittest.main()
