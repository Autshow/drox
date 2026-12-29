#!/usr/bin/env python3
"""drox v1 -- OpenAI-compatible LLM gateway with routing, failover and a cost ledger.

Zero dependencies: Python stdlib only (http.server + urllib + sqlite3).
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import shutil
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

VERSION = "1.0.0"
CONFIG_DIR = Path.home() / ".config" / "drox"
DEFAULT_CONFIG = CONFIG_DIR / "drox.json"
DEFAULT_DB = Path.home() / ".local" / "share" / "drox" / "ledger.db"
OPENCODE_AUTH = os.environ.get(
    "DROX_OPENCODE_AUTH", str(Path.home() / ".local" / "share" / "opencode" / "auth.json")
)
EXAMPLE_CONFIG = Path(__file__).resolve().with_name("drox.example.json")
RETRY_STATUSES = {408, 409, 425, 429, 500, 502, 503, 504}


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def month_start_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-01T00:00:00Z")


def day_start_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT00:00:00Z")


# --------------------------------------------------------------------------- config


def load_config(path: str | Path | None = None) -> dict:
    candidates = [Path(path).expanduser()] if path else [DEFAULT_CONFIG]
    cfg_path = next((p for p in candidates if p.exists()), None)
    if cfg_path is None:
        raise SystemExit(
            f"drox: no config at {candidates[0]}. Run `drox init` first (or pass --config)."
        )
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    cfg["_path"] = str(cfg_path)
    cfg.setdefault("host", "127.0.0.1")
    cfg.setdefault("port", 8787)
    cfg.setdefault("db", str(DEFAULT_DB))
    cfg["db"] = str(Path(cfg["db"]).expanduser())
    cfg.setdefault("timeout_seconds", 90)
    cfg.setdefault("max_body_bytes", 8 * 1024 * 1024)
    cfg.setdefault("api_key_env", "DROX_API_KEY")
    cfg.setdefault("monthly_budget_usd", 0)
    cfg.setdefault("providers", {})
    cfg.setdefault("models", [])
    cfg.setdefault("routes", {})
    # Validate routing references early so a typo fails at startup, not at 2am.
    ids = {m["id"] for m in cfg["models"]}
    auto = cfg["routes"].get("auto", {})
    for key in ("default", "long"):
        for mid in auto.get(key, []):
            if mid not in ids:
                raise SystemExit(f"drox: routes.auto.{key} references unknown model id {mid!r}")
    for m in cfg["models"]:
        prov = m.get("provider")
        if prov not in cfg["providers"]:
            raise SystemExit(f"drox: model {m.get('id')!r} references unknown provider {prov!r}")
    return cfg


def cmd_init(args) -> int:
    target = Path(args.config).expanduser() if args.config else DEFAULT_CONFIG
    if target.exists() and not args.force:
        print(f"drox: config already exists at {target} (use --force to overwrite)")
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    if EXAMPLE_CONFIG.exists():
        shutil.copyfile(EXAMPLE_CONFIG, target)
    else:
        raise SystemExit("drox: drox.example.json missing next to drox.py")
    print(f"drox: wrote {target}")
    print("Next: set OPENROUTER_API_KEY (or edit provider keys), then run `drox serve`.")
    return 0


# --------------------------------------------------------------------------- ledger


SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    requested_model TEXT,
    provider TEXT,
    model TEXT,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    http_status INTEGER NOT NULL DEFAULT 0,
    stream INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 1,
    usage_source TEXT,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests(ts);
"""


def db_connect(db_path: str) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def db_init(db_path: str) -> None:
    conn = db_connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()


def db_record(db_path: str, row: dict) -> None:
    conn = db_connect(db_path)
    try:
        conn.execute(
            """INSERT INTO requests
               (ts, requested_model, provider, model, prompt_tokens, completion_tokens,
                total_tokens, cost_usd, latency_ms, status, http_status, stream, attempts,
                usage_source, error)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                row.get("ts", now_iso()),
                row.get("requested_model"),
                row.get("provider"),
                row.get("model"),
                int(row.get("prompt_tokens") or 0),
                int(row.get("completion_tokens") or 0),
                int(row.get("total_tokens") or 0),
                float(row.get("cost_usd") or 0),
                int(row.get("latency_ms") or 0),
                row.get("status", "error"),
                int(row.get("http_status") or 0),
                1 if row.get("stream") else 0,
                int(row.get("attempts") or 1),
                row.get("usage_source"),
                row.get("error"),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def db_query(db_path: str, sql: str, params=()):
    if not Path(db_path).exists():
        db_init(db_path)
    conn = db_connect(db_path)
    try:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()


def summarize_ledger(db_path: str, days: int | None = None) -> dict:
    since = ""
    params: list = []
    if days:
        since = " WHERE ts >= datetime('now', ?)"
        params.append(f"-{int(days)} days")
    totals = db_query(
        db_path,
        f"""SELECT COUNT(*) AS requests,
                   COALESCE(SUM(total_tokens),0) AS tokens,
                   COALESCE(SUM(cost_usd),0) AS cost_usd,
                   COALESCE(AVG(latency_ms),0) AS avg_latency_ms,
                   COALESCE(SUM(CASE WHEN status='error' THEN 1 ELSE 0 END),0) AS errors,
                   COALESCE(SUM(attempts - 1),0) AS failovers
            FROM requests{since}""",
        params,
    )[0]
    today = db_query(
        db_path,
        "SELECT COUNT(*) AS requests, COALESCE(SUM(cost_usd),0) AS cost_usd, COALESCE(SUM(total_tokens),0) AS tokens FROM requests WHERE ts >= ?",
        (day_start_iso(),),
    )[0]
    month = db_query(
        db_path,
        "SELECT COUNT(*) AS requests, COALESCE(SUM(cost_usd),0) AS cost_usd, COALESCE(SUM(total_tokens),0) AS tokens FROM requests WHERE ts >= ?",
        (month_start_iso(),),
    )[0]
    per_model = db_query(
        db_path,
        f"""SELECT provider, model, COUNT(*) AS requests,
                   COALESCE(SUM(total_tokens),0) AS tokens,
                   COALESCE(SUM(cost_usd),0) AS cost_usd,
                   COALESCE(AVG(latency_ms),0) AS avg_latency_ms,
                   COALESCE(SUM(CASE WHEN status='error' THEN 1 ELSE 0 END),0) AS errors
            FROM requests{since} GROUP BY provider, model ORDER BY requests DESC""",
        params,
    )
    recent = db_query(
        db_path,
        """SELECT ts, requested_model, provider, model, prompt_tokens, completion_tokens,
                  total_tokens, cost_usd, latency_ms, status, http_status, stream, attempts,
                  usage_source, error
           FROM requests ORDER BY id DESC LIMIT 30""",
    )
    return {
        "totals": totals,
        "today": today,
        "month": month,
        "per_model": per_model,
        "recent": recent,
        "db": db_path,
    }


# --------------------------------------------------------------------------- gateway core


def estimate_prompt_tokens(body: dict) -> int:
    chars = 0
    for msg in body.get("messages", []) or []:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    chars += len(part["text"])
        chars += 8
    if body.get("tools"):
        try:
            chars += len(json.dumps(body["tools"]))
        except (TypeError, ValueError):
            pass
    return max(1, chars // 4)


def has_image_part(body: dict) -> bool:
    for msg in body.get("messages", []) or []:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and (
                    part.get("type") in ("image_url", "input_image", "image") or "image_url" in part
                ):
                    return True
    return False


def resolve_model(config: dict, requested: str) -> dict | None:
    """Map an alias, 'provider/upstream' or upstream slug to a model config entry."""
    wanted = (requested or "").strip()
    for m in config["models"]:
        if wanted in (m["id"], m["upstream"], f"{m['provider']}/{m['upstream']}"):
            return m
    return None


def build_chain(config: dict, requested: str, body: dict) -> list[dict]:
    req = (requested or "auto").strip()
    auto = config["routes"].get("auto", {})
    if req in ("auto", "drox/auto"):
        threshold = int(auto.get("long_context_tokens", 30000))
        long_ctx = estimate_prompt_tokens(body) >= threshold or (
            auto.get("long_on_image", True) and has_image_part(body)
        )
        ids = auto.get("long" if long_ctx else "default", [])
        return [resolve_model(config, mid) for mid in ids if resolve_model(config, mid)]
    model = resolve_model(config, req)
    if model is None:
        return []
    return [model]


def get_api_key(config: dict, entry: dict) -> str | None:
    provider = config["providers"][entry["provider"]]
    env_name = provider.get("api_key_env")
    if env_name and os.environ.get(env_name):
        return os.environ[env_name]
    auth_key = provider.get("auth_file_key")
    if auth_key and Path(OPENCODE_AUTH).exists():
        try:
            data = json.loads(Path(OPENCODE_AUTH).read_text(encoding="utf-8"))
            val = data.get(auth_key, {})
            if isinstance(val, dict) and val.get("key"):
                return val["key"]
        except (OSError, ValueError):
            pass
    return None


def compute_cost(model_cfg: dict, prompt_tokens: int, completion_tokens: int) -> float:
    pricing = model_cfg.get("pricing") or {}
    if not isinstance(pricing, dict):
        return 0.0
    try:
        return round(
            (prompt_tokens * float(pricing.get("in", 0)) + completion_tokens * float(pricing.get("out", 0)))
            / 1_000_000.0,
            8,
        )
    except (TypeError, ValueError):
        return 0.0


def usage_from_response(obj: dict) -> tuple[int, int, str] | None:
    usage = obj.get("usage") if isinstance(obj, dict) else None
    if isinstance(usage, dict) and ("prompt_tokens" in usage or "completion_tokens" in usage):
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        return pt, ct, "upstream"
    return None


def extract_stream_usage(raw_chunks: list[bytes]) -> tuple[int, int] | None:
    found = None
    for line in b"".join(raw_chunks).splitlines():
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            continue
        try:
            obj = json.loads(payload)
        except ValueError:
            continue
        usage = usage_from_response(obj)
        if usage:
            found = (usage[0], usage[1])
    return found


class DroxServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, handler, config: dict):
        super().__init__(addr, handler)
        self.config = config
        db_init(config["db"])
        self.verbose = False


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"drox/{VERSION}"
    server: DroxServer

    # ---- logging
    def log_message(self, fmt, *args):  # noqa: N802
        if getattr(self.server, "verbose", False):
            sys.stderr.write("drox: " + (fmt % args) + "\n")

    # ---- helpers
    def _send_json(self, status: int, obj: dict, headers: dict | None = None):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str, code: str = "drox_error"):
        self._send_json(status, {"error": {"message": message, "type": "drox_error", "code": code}})

    def _authorized(self) -> bool:
        env_name = self.server.config.get("api_key_env", "DROX_API_KEY")
        expected = os.environ.get(env_name, "") if env_name else ""
        if not expected:
            return True
        header = self.headers.get("Authorization", "")
        if not header.startswith("Bearer "):
            return False
        return hmac.compare_digest(header[7:].strip().encode(), expected.encode())

    def _read_json_body(self) -> dict | None:
        limit = int(self.server.config.get("max_body_bytes", 8 * 1024 * 1024))
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._error(400, "invalid Content-Length")
            return None
        if length <= 0:
            self._error(400, "request body required")
            return None
        if length > limit:
            self._error(413, f"request body exceeds {limit} bytes")
            return None
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw)
        except ValueError:
            self._error(400, "request body is not valid JSON")
            return None
        if not isinstance(body, dict):
            self._error(400, "request body must be a JSON object")
            return None
        return body

    # ---- GET
    def do_HEAD(self):  # noqa: N802
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self._send_json(200, {"ok": True, "service": "drox", "version": VERSION})
            return
        if not self._authorized():
            self._error(401, "invalid or missing API key", "unauthorized")
            return
        if path in ("/v1/models", "/models"):
            models = [
                {
                    "id": m["id"],
                    "object": "model",
                    "owned_by": m["provider"],
                    "upstream": m["upstream"],
                    "context": m.get("context"),
                    "tags": m.get("tags", []),
                }
                for m in self.server.config["models"]
            ]
            models.append({"id": "auto", "object": "model", "owned_by": "drox", "upstream": None})
            self._send_json(200, {"object": "list", "data": models})
            return
        if path in ("/stats.json", "/stats/api"):
            self._send_json(200, summarize_ledger(self.server.config["db"]))
            return
        if path in ("/", "/chat"):
            html = render_chat_html(self.server.config)
            data = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if path == "/stats":
            html = render_stats_html(summarize_ledger(self.server.config["db"]), self.server.config)
            data = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self._error(404, "not found")

    # ---- POST
    def do_POST(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        if not self._authorized():
            self._error(401, "invalid or missing API key", "unauthorized")
            return
        if path not in ("/v1/chat/completions", "/chat/completions"):
            self._error(404, "not found")
            return
        body = self._read_json_body()
        if body is None:
            return
        if not isinstance(body.get("messages"), list) or not body["messages"]:
            self._error(400, "'messages' must be a non-empty list")
            return
        cfg = self.server.config
        requested = str(body.get("model") or "auto")
        chain = build_chain(cfg, requested, body)
        if not chain:
            self._error(400, f"unknown model {requested!r}; see GET /v1/models")
            return
        # Budget guard (only blocks when a positive cap is configured).
        budget = float(cfg.get("monthly_budget_usd") or 0)
        if budget > 0:
            spent = db_query(
                cfg["db"],
                "SELECT COALESCE(SUM(cost_usd),0) AS s FROM requests WHERE ts >= ?",
                (month_start_iso(),),
            )[0]["s"]
            if float(spent) >= budget:
                self._error(
                    402,
                    f"monthly budget ${budget:.4f} exhausted (spent ${float(spent):.4f})",
                    "budget_exhausted",
                )
                return
        stream = bool(body.get("stream"))
        prompt_est = estimate_prompt_tokens(body)
        started = time.monotonic()
        attempts = 0
        last_error: tuple[int, str] | None = None

        for entry in chain:
            attempts += 1
            provider_name = entry["provider"]
            provider = cfg["providers"][provider_name]
            api_key = get_api_key(cfg, entry)
            if not api_key:
                last_error = (500, f"no API key configured for provider {provider_name}")
                continue
            payload = dict(body)
            payload["model"] = entry["upstream"]
            if stream:
                so = payload.get("stream_options")
                if so is None and provider.get("send_stream_options", True):
                    payload["stream_options"] = {"include_usage": True}
            url = provider["base_url"].rstrip("/") + "/chat/completions"
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": f"drox/{VERSION}",
            }
            headers.update(provider.get("headers") or {})
            req = urllib.request.Request(
                url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
            )
            try:
                resp = urllib.request.urlopen(req, timeout=float(cfg.get("timeout_seconds", 90)))
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:500]
                except Exception:
                    pass
                last_error = (exc.code, err_body or str(exc))
                if exc.code in RETRY_STATUSES and entry is not chain[-1]:
                    continue
                # Upstream auth failures are a drox config problem -> 502.
                # Deterministic 4xx (bad request, unknown model) pass through as-is.
                if exc.code in (401, 403):
                    status_out = 502
                else:
                    status_out = exc.code
                self._finish_error(cfg, requested, entry, prompt_est, started, attempts, stream, status_out, last_error[1], exc.code)
                return
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = (502, f"upstream connection failed: {exc}")
                if entry is not chain[-1]:
                    continue
                self._finish_error(cfg, requested, entry, prompt_est, started, attempts, stream, 502, last_error[1], 502)
                return

            # Got a 2xx (urlopen raises for non-2xx).
            if stream:
                self._relay_stream(cfg, resp, requested, entry, body, prompt_est, started, attempts)
            else:
                self._relay_json(cfg, resp, requested, entry, body, prompt_est, started, attempts)
            return

        if last_error is None:
            last_error = (502, "no upstream models available")
        entry = chain[-1]
        self._finish_error(cfg, requested, entry, prompt_est, started, attempts, stream, last_error[0], last_error[1], last_error[0])

    def _drox_headers(self, entry: dict, attempts: int, latency_ms: int) -> dict:
        return {
            "X-Drox-Provider": entry["provider"],
            "X-Drox-Model": entry["upstream"],
            "X-Drox-Attempts": attempts,
            "X-Drox-Latency-Ms": latency_ms,
        }

    def _finish_error(
        self, cfg, requested, entry, prompt_est, started, attempts, stream, status_out, error_text, upstream_status
    ):
        latency_ms = int((time.monotonic() - started) * 1000)
        try:
            db_record(
                cfg["db"],
                {
                    "requested_model": requested,
                    "provider": entry["provider"],
                    "model": entry["upstream"],
                    "prompt_tokens": prompt_est,
                    "completion_tokens": 0,
                    "total_tokens": prompt_est,
                    "cost_usd": 0,
                    "latency_ms": latency_ms,
                    "status": "error",
                    "http_status": upstream_status,
                    "stream": stream,
                    "attempts": attempts,
                    "usage_source": "estimated",
                    "error": (error_text or "")[:500],
                },
            )
        except sqlite3.Error:
            pass
        message = error_text if isinstance(error_text, str) else str(error_text)
        try:
            self._send_json(
                status_out,
                {
                    "error": {
                        "message": message,
                        "type": "drox_error",
                        "code": "upstream_error" if status_out != 502 else "bad_gateway",
                        "upstream_status": upstream_status,
                    }
                },
                self._drox_headers(entry, attempts, latency_ms),
            )
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _relay_json(self, cfg, resp, requested, entry, body, prompt_est, started, attempts):
        raw = resp.read()
        latency_ms = int((time.monotonic() - started) * 1000)
        parsed = None
        try:
            parsed = json.loads(raw)
        except ValueError:
            pass
        usage = usage_from_response(parsed) if parsed else None
        if usage:
            pt, ct, source = usage
        else:
            pt, ct, source = prompt_est, max(0, len(raw) // 4), "estimated"
        cost = compute_cost(entry, pt, ct)
        db_record(
            cfg["db"],
            {
                "requested_model": requested,
                "provider": entry["provider"],
                "model": entry["upstream"],
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "total_tokens": pt + ct,
                "cost_usd": cost,
                "latency_ms": latency_ms,
                "status": "ok",
                "http_status": 200,
                "stream": False,
                "attempts": attempts,
                "usage_source": source,
            },
        )
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        for k, v in self._drox_headers(entry, attempts, latency_ms).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _relay_stream(self, cfg, resp, requested, entry, body, prompt_est, started, attempts):
        latency_ms = int((time.monotonic() - started) * 1000)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        for k, v in self._drox_headers(entry, attempts, latency_ms).items():
            self.send_header(k, v)
        self.end_headers()
        collected: list[bytes] = []
        completion_chars = 0
        status = "ok"
        error_text = None
        try:
            while True:
                line = resp.readline()
                if not line:
                    break
                collected.append(line)
                if line.startswith(b"data:"):
                    payload = line[5:].strip()
                    if payload and payload != b"[DONE]":
                        try:
                            obj = json.loads(payload)
                            for choice in obj.get("choices", []) or []:
                                delta = choice.get("delta", {}) if isinstance(choice, dict) else {}
                                if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                                    completion_chars += len(delta["content"])
                        except ValueError:
                            pass
                try:
                    self.wfile.write(line)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    status = "client_disconnect"
                    error_text = "client disconnected during stream"
                    break
        except (TimeoutError, OSError) as exc:
            status = "stream_error"
            error_text = f"stream interrupted: {exc}"
        finally:
            try:
                resp.close()
            except Exception:
                pass
        latency_ms = int((time.monotonic() - started) * 1000)
        usage = extract_stream_usage(collected)
        if usage:
            pt, ct, source = usage[0], usage[1], "upstream"
        else:
            pt, ct, source = prompt_est, max(0, completion_chars // 4), "estimated"
        cost = compute_cost(entry, pt, ct)
        try:
            db_record(
                cfg["db"],
                {
                    "requested_model": requested,
                    "provider": entry["provider"],
                    "model": entry["upstream"],
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": pt + ct,
                    "cost_usd": cost,
                    "latency_ms": latency_ms,
                    "status": status,
                    "http_status": 200,
                    "stream": True,
                    "attempts": attempts,
                    "usage_source": source,
                    "error": error_text,
                },
            )
        except sqlite3.Error:
            pass
        self.close_connection = True


# --------------------------------------------------------------------------- pages

CHAT_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>drox — chat</title>
<style>
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body { font: 14px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace; background:#0d1117; color:#e6edf3; margin:0; height:100vh; display:flex; flex-direction:column; }
header { display:flex; align-items:center; gap:16px; padding:14px 22px; border-bottom:1px solid #21262d; }
header h1 { font-size:18px; margin:0; }
.nav a { color:#58a6ff; text-decoration:none; margin-right:14px; font-size:13px; }
.spacer { flex:1; }
select, textarea, button { font:inherit; background:#161b22; color:#e6edf3; border:1px solid #30363d; border-radius:8px; }
select { padding:6px 8px; }
#log { flex:1; overflow-y:auto; padding:20px 22px; display:flex; flex-direction:column; gap:12px; }
.msg { max-width:78%; padding:10px 14px; border-radius:10px; white-space:pre-wrap; word-wrap:break-word; }
.user { align-self:flex-end; background:#1f6feb33; border:1px solid #1f6feb66; }
.assistant { align-self:flex-start; background:#161b22; border:1px solid #30363d; }
.error { align-self:flex-start; background:#3d1d1d; border:1px solid #7d2b2b; color:#ffb4b4; }
.pending { opacity:.6; }
.meta { display:block; margin-top:6px; font-size:11px; color:#8b949e; }
.empty { margin:auto; color:#8b949e; text-align:center; }
#form { display:flex; gap:10px; padding:14px 22px; border-top:1px solid #21262d; }
#input { flex:1; resize:none; padding:10px 12px; height:52px; }
#send { padding:0 18px; background:#238636; border-color:#2ea043; cursor:pointer; }
#send:disabled { opacity:.5; cursor:default; }
#new { padding:6px 10px; cursor:pointer; }
</style></head><body>
<header>
  <h1>drox <span class="muted">v__VERSION__</span></h1>
  <nav class="nav"><a href="/">Chat</a><a href="/stats" target="_blank" rel="noopener">Stats ↗</a></nav>
  <div class="spacer"></div>
  <button id="new" type="button">New chat</button>
  <label>model <select id="model"><option value="auto">auto</option>__MODEL_OPTIONS__</select></label>
</header>
<div id="log"><div class="empty">Ask anything. Drox routes it to a free model and falls back automatically if one fails.</div></div>
<form id="form">
  <textarea id="input" placeholder="Type a message… (Enter sends, Shift+Enter newline)" autofocus></textarea>
  <button id="send" type="submit">Send</button>
</form>
<script>
const log = document.getElementById('log');
const form = document.getElementById('form');
const input = document.getElementById('input');
const send = document.getElementById('send');
const modelSel = document.getElementById('model');
const newBtn = document.getElementById('new');
const STORAGE_KEY = 'drox.chat.v1';
let history = [];
let ui = [];
function save() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify({history, ui})); } catch (e) {}
}
function emptyNote() {
  const d = document.createElement('div');
  d.className = 'empty';
  d.textContent = 'Ask anything. Drox routes it to a free model and falls back automatically if one fails.';
  log.appendChild(d);
  return d;
}
function render(cls, text, meta) {
  const wrap = document.createElement('div');
  wrap.className = 'msg ' + cls;
  wrap.textContent = text;
  if (meta) { const m = document.createElement('span'); m.className = 'meta'; m.textContent = meta; wrap.appendChild(m); }
  log.appendChild(wrap);
  log.scrollTop = log.scrollHeight;
  return wrap;
}
function add(cls, text, meta) {
  ui.push({cls, text, meta: meta || ''});
  save();
  return render(cls, text, meta);
}
function restore() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    const data = JSON.parse(raw);
    if (Array.isArray(data.history)) history = data.history;
    if (Array.isArray(data.ui)) {
      for (const m of data.ui) render(m.cls, m.text, m.meta);
    }
  } catch (e) {}
}
restore();
if (!log.children.length) emptyNote();
async function submit() {
  const text = input.value.trim();
  if (!text || send.disabled) return;
  const first = log.querySelector('.empty');
  if (first) first.remove();
  input.value = '';
  add('user', text);
  const msgs = history.concat([{role: 'user', content: text}]);
  history = msgs;
  save();
  const pending = render('assistant pending', '…');
  send.disabled = true;
  const t0 = performance.now();
  try {
    const res = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({model: modelSel.value, messages: msgs, stream: false})
    });
    let data = {};
    try { data = await res.json(); } catch (e) {}
    pending.remove();
    if (!res.ok) {
      add('error', (data.error && data.error.message) || ('HTTP ' + res.status));
      return;
    }
    const reply = (data.choices && data.choices[0] && data.choices[0].message && data.choices[0].message.content) || '';
    history.push({role: 'assistant', content: reply});
    const served = [res.headers.get('X-Drox-Provider'), res.headers.get('X-Drox-Model')].filter(Boolean).join('/') || data.model || '';
    const toks = data.usage && data.usage.total_tokens ? data.usage.total_tokens + ' tok' : '';
    add('assistant', reply, [served, toks, Math.round(performance.now() - t0) + ' ms'].filter(Boolean).join(' · '));
  } catch (err) {
    pending.remove();
    add('error', 'Request failed: ' + err);
  } finally {
    send.disabled = false;
    input.focus();
  }
}
newBtn.addEventListener('click', () => {
  if (ui.length && !confirm('Start a new chat? This clears the current conversation.')) return;
  history = [];
  ui = [];
  try { localStorage.removeItem(STORAGE_KEY); } catch (e) {}
  log.innerHTML = '';
  emptyNote();
  input.focus();
});
form.addEventListener('submit', (e) => { e.preventDefault(); submit(); });
input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); submit(); }
});
</script>
</body></html>"""


def render_chat_html(cfg: dict) -> str:
    options = "".join(
        f'<option value="{escape(m["id"])}">{escape(m["id"])}</option>'
        for m in cfg.get("models", [])
    )
    return CHAT_TEMPLATE.replace("__VERSION__", VERSION).replace("__MODEL_OPTIONS__", options)


def render_stats_html(summary: dict, cfg: dict) -> str:
    t = summary["totals"]
    today = summary["today"]
    month = summary["month"]
    budget = float(cfg.get("monthly_budget_usd") or 0)
    budget_line = (
        f" &middot; budget ${budget:.2f} ({min(100.0, (month['cost_usd'] / budget * 100) if budget else 0):.1f}% used)"
        if budget > 0
        else ""
    )
    model_rows = "".join(
        f"<tr><td>{escape(str(r['provider']))}</td><td>{escape(str(r['model']))}</td>"
        f"<td class=num>{r['requests']}</td><td class=num>{r['tokens']:,}</td>"
        f"<td class=num>${r['cost_usd']:.4f}</td><td class=num>{r['avg_latency_ms']:.0f} ms</td>"
        f"<td class=num>{r['errors']}</td></tr>"
        for r in summary["per_model"]
    ) or "<tr><td colspan=7 class=muted>No requests yet.</td></tr>"
    recent_rows = "".join(
        f"<tr><td>{escape(str(r['ts']))}</td><td>{escape(str(r['requested_model']))}</td>"
        f"<td>{escape(str(r['provider']))}/{escape(str(r['model']))}</td>"
        f"<td class=num>{r['prompt_tokens']}/{r['completion_tokens']}</td>"
        f"<td class=num>${r['cost_usd']:.4f}</td><td class=num>{r['latency_ms']} ms</td>"
        f"<td class=num>{r['attempts']}</td>"
        f"<td><span class='tag {escape(str(r['status']))}'>{escape(str(r['status']))}</span>"
        f"{(' ' + escape(str(r['error']))[:60]) if r.get('error') else ''}</td></tr>"
        for r in summary["recent"]
    ) or "<tr><td colspan=8 class=muted>No requests yet.</td></tr>"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="30">
<title>drox — stats</title>
<style>
:root {{ color-scheme: dark; }}
body {{ font: 14px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace; background:#0d1117; color:#e6edf3; margin:0; padding:28px; }}
h1 {{ font-size:20px; margin:0 0 4px; }} h2 {{ font-size:14px; color:#8b949e; margin:26px 0 8px; text-transform:uppercase; letter-spacing:.06em;}}
.cards {{ display:flex; gap:12px; flex-wrap:wrap; margin:18px 0; }}
.card {{ background:#161b22; border:1px solid #30363d; border-radius:8px; padding:12px 16px; min-width:130px; }}
.card .k {{ color:#8b949e; font-size:11px; text-transform:uppercase; letter-spacing:.05em; }}
.card .v {{ font-size:20px; margin-top:2px; }}
table {{ border-collapse:collapse; width:100%; background:#161b22; border:1px solid #30363d; border-radius:8px; overflow:hidden; }}
th, td {{ padding:6px 10px; border-bottom:1px solid #21262d; text-align:left; vertical-align:top; }}
th {{ color:#8b949e; font-weight:500; font-size:12px; }}
.num {{ text-align:right; white-space:nowrap; }} .muted {{ color:#8b949e; }}
.tag {{ padding:1px 6px; border-radius:10px; font-size:11px; background:#1f6f43; }}
.tag.error, .tag.stream_error, .tag.client_disconnect {{ background:#7d2b2b; }}
.wrap {{ overflow-x:auto; }}
.nav a {{ color:#58a6ff; text-decoration:none; }}
</style></head><body>
<div class="nav"><a href="/">← Chat</a></div>
<h1>drox <span class="muted">v{VERSION}</span></h1>
<div class="muted">OpenAI-compatible gateway &middot; cost ledger &middot; auto-refreshes every 30s{budget_line}</div>
<div class="cards">
<div class="card"><div class="k">Requests</div><div class="v">{t['requests']:,}</div></div>
<div class="card"><div class="k">Tokens</div><div class="v">{t['tokens']:,}</div></div>
<div class="card"><div class="k">Spend</div><div class="v">${t['cost_usd']:.4f}</div></div>
<div class="card"><div class="k">Avg latency</div><div class="v">{t['avg_latency_ms']:.0f} ms</div></div>
<div class="card"><div class="k">Errors / failovers</div><div class="v">{t['errors']} / {t['failovers']}</div></div>
<div class="card"><div class="k">Today</div><div class="v">{today['requests']} req</div></div>
<div class="card"><div class="k">This month</div><div class="v">${month['cost_usd']:.4f}</div></div>
</div>
<h2>Per model</h2>
<div class="wrap"><table><thead><tr><th>Provider</th><th>Model</th><th>Requests</th><th>Tokens</th><th>Spend</th><th>Avg latency</th><th>Errors</th></tr></thead>
<tbody>{model_rows}</tbody></table></div>
<h2>Recent requests</h2>
<div class="wrap"><table><thead><tr><th>Time (UTC)</th><th>Requested</th><th>Served by</th><th>In/Out</th><th>Cost</th><th>Latency</th><th>Attempts</th><th>Status</th></tr></thead>
<tbody>{recent_rows}</tbody></table></div>
</body></html>"""


# --------------------------------------------------------------------------- CLI


def cmd_serve(args) -> int:
    cfg = load_config(args.config)
    host = args.host or cfg["host"]
    port = int(args.port or cfg["port"])
    server = DroxServer((host, port), Handler, cfg)
    server.verbose = args.verbose
    print(f"drox {VERSION} listening on http://{host}:{port}  (db: {cfg['db']})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\ndrox: shutting down", flush=True)
    finally:
        server.server_close()
    return 0


def cmd_stats(args) -> int:
    cfg = load_config(args.config)
    summary = summarize_ledger(cfg["db"], args.days)
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0
    t = summary["totals"]
    print(f"drox stats  db={cfg['db']}")
    print(
        f"  requests={t['requests']}  tokens={t['tokens']:,}  spend=${t['cost_usd']:.4f}  "
        f"errors={t['errors']}  failovers={t['failovers']}  avg_latency={t['avg_latency_ms']:.0f}ms"
    )
    print(f"  today={summary['today']['requests']} req / ${summary['today']['cost_usd']:.4f}   "
          f"this_month={summary['month']['requests']} req / ${summary['month']['cost_usd']:.4f}")
    if summary["per_model"]:
        print("\n  provider / model                    reqs     tokens     spend   avg_ms  errors")
        for r in summary["per_model"]:
            name = f"{r['provider']}/{r['model']}"
            print(
                f"  {name[:34]:34} {r['requests']:5} {r['tokens']:9,} ${r['cost_usd']:8.4f} "
                f"{r['avg_latency_ms']:7.0f} {r['errors']:7}"
            )
    return 0


def cmd_models(args) -> int:
    cfg = load_config(args.config)
    auto = cfg["routes"].get("auto", {})
    print(f"auto -> default: {', '.join(auto.get('default', []))}  |  long: {', '.join(auto.get('long', []))}")
    for m in cfg["models"]:
        tags = ",".join(m.get("tags", []))
        print(f"  {m['id']:18} -> {m['provider']}/{m['upstream']}  [{tags}]  ctx={m.get('context')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0].startswith("-") and argv[0] not in ("-h", "--help", "--version"):
        argv.insert(0, "serve")
    if not argv:
        argv = ["serve"]
    parser = argparse.ArgumentParser(prog="drox", description="drox v1 LLM gateway")
    parser.add_argument("--version", action="version", version=f"drox {VERSION}")
    sub = parser.add_subparsers(dest="cmd")

    p_serve = sub.add_parser("serve", help="run the gateway")
    p_serve.add_argument("--config", default=None)
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument("--verbose", action="store_true")
    p_serve.set_defaults(func=cmd_serve)

    p_init = sub.add_parser("init", help="write default config")
    p_init.add_argument("--config", default=None)
    p_init.add_argument("--force", action="store_true")
    p_init.set_defaults(func=cmd_init)

    p_stats = sub.add_parser("stats", help="print ledger summary")
    p_stats.add_argument("--config", default=None)
    p_stats.add_argument("--json", action="store_true")
    p_stats.add_argument("--days", type=int, default=None)
    p_stats.set_defaults(func=cmd_stats)

    p_models = sub.add_parser("models", help="list configured models and routes")
    p_models.add_argument("--config", default=None)
    p_models.set_defaults(func=cmd_models)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
