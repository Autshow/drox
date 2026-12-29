# drox v1

OpenAI-compatible LLM gateway with rule-based routing, automatic failover,
streaming passthrough, and a per-request token/cost ledger. Zero dependencies:
Python 3 standard library only (`http.server` + `urllib` + `sqlite3`).

## What it does

- **One endpoint**: `POST /v1/chat/completions` — drop-in base URL for any
  OpenAI-compatible client (`base_url = http://127.0.0.1:8787/v1`).
- **Model aliases**: call `model: "glm-5.3"` (alias), an upstream slug, or
  `model: "auto"`.
- **Auto routing** (`routes.auto`): short prompts go to the default chain;
  prompts estimated at >= `long_context_tokens` (30k) or containing images go
  to the long-context/vision chain.
- **Failover**: retries the next model in the chain on HTTP 408/409/425/429/5xx
  and connection/timeout errors. Deterministic 4xx responses pass through.
- **Streaming**: relays SSE line by line; asks upstream for
  `stream_options.include_usage` and reads usage from the final chunk.
- **Cost ledger**: every request (success or failure) lands in SQLite with
  provider, model, tokens in/out, latency, attempts, usage source, and computed
  cost from per-model `pricing` (USD per 1M tokens).
- **Budget cap**: set `monthly_budget_usd > 0` to return `402 budget_exhausted`
  once the month's recorded spend reaches the cap.
- **Inbound auth**: set `DROX_API_KEY` in the environment to require
  `Authorization: Bearer <key>` on `/v1/*` and `/stats*`. `/health` stays open.
- **Stats**: `GET /stats` (HTML, auto-refresh) and `GET /stats.json`.
- **CLI**: `drox serve`, `drox init`, `drox stats [--json] [--days N]`,
  `drox models`, `drox --version`.

## Quick start

```bash
drox init                 # writes ~/.config/drox/drox.json
export OPENROUTER_API_KEY=sk-or-v1-...
drox models               # show aliases and routes
drox serve                # http://127.0.0.1:8787 (config default)

curl -s http://127.0.0.1:8787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"hello"}]}'

drox stats                # ledger summary
open http://127.0.0.1:8787/       # browser chat UI
open http://127.0.0.1:8787/stats  # dashboard + cost ledger
```

Responses carry `X-Drox-Provider`, `X-Drox-Model`, `X-Drox-Attempts` and
`X-Drox-Latency-Ms` headers.

## Files

| Path | Purpose |
|---|---|
| `drox.py` | Gateway, ledger, stats page and CLI (stdlib only) |
| `drox.example.json` | Sample config copied by `drox init` |
| `test_drox.py` | 14 unit/integration tests against a mock upstream |
| `~/.config/drox/drox.json` | Live config (`drox init`) |
| `~/.local/share/drox/ledger.db` | SQLite ledger |

Provider keys are resolved from `api_key_env` first, then optionally from
OpenCode's `auth.json` (`auth_file_key`, path overridable via
`DROX_OPENCODE_AUTH`). Keys are never written to the ledger or logs.

## Tests

```bash
cd ~/drox && python3 -m unittest test_drox -v
```

Covers routing, failover on 5xx/429, non-retryable 4xx pass-through, streaming
usage capture, token estimation fallback, auth, budget cap, missing provider
key, `/v1/models`, and `/stats`.

## Config reference (key fields)

- `providers.<name>`: `base_url`, `api_key_env`, optional `headers`,
  `auth_file_key`, `send_stream_options` (default true).
- `models[]`: `id`, `upstream`, `provider`, `context`, `pricing` (`in`/`out` per
  1M tokens), `tags`.
- `routes.auto`: `long_context_tokens`, `long_on_image`, `default[]`, `long[]`.
- `timeout_seconds`, `max_body_bytes`, `host`, `port`, `db`, `api_key_env`,
  `monthly_budget_usd`.

## Roadmap (v2 ideas)

- Cloudflare Worker + D1 deployment
- Semantic/embedding cache and exact-match response cache
- Per-key rate limiting and usage quotas
- Prompt/response logging (opt-in) and OpenTelemetry metrics
