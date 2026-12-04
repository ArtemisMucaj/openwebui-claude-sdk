# openwebui-claude-sdk

Use your Claude subscription in Open WebUI, through the official `claude` CLI. Supports tools, thinking and prompt caching.

## Setup

1. Run `claude setup-token` and give the token to Open WebUI as `CLAUDE_CODE_OAUTH_TOKEN`.
2. Paste `pipe.py` into *Admin Panel → Functions*, or run `scripts/install_function.py`.

To try it in Docker, see `testing/`.

## Tests

```sh
uv venv && uv pip install pydantic pytest pytest-asyncio
.venv/bin/python -m pytest
```
