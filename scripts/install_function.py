#!/usr/bin/env python3
"""Create or update the "Claude (subscription)" function in Open WebUI and enable it.

    OPENWEBUI_URL=http://localhost:3000 OPENWEBUI_API_KEY=sk-... python3 scripts/install_function.py

The API key is an admin's key (Settings -> Account -> API keys). Standard library only.
"""
import json
import os
import sys
import urllib.error
import urllib.request

FUNCTION_ID = os.environ.get("FUNCTION_ID", "subscription")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def call(base, key, method, path, body=None):
    req = urllib.request.Request(
        base.rstrip("/") + path,
        method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def main():
    base = os.environ.get("OPENWEBUI_URL", "http://localhost:3000")
    key = os.environ.get("OPENWEBUI_API_KEY")
    if not key:
        sys.exit("Set OPENWEBUI_API_KEY to an admin API key.")
    with open(os.path.join(ROOT, "pipe.py"), encoding="utf-8") as f:
        content = f.read()
    form = {
        "id": FUNCTION_ID,
        "name": "Claude (subscription)",
        "content": content,
        "meta": {"description": "Use your Claude plan through the official claude CLI."},
    }
    status, existing = call(base, key, "GET", f"/api/v1/functions/id/{FUNCTION_ID}")
    if status == 200:
        status, res = call(base, key, "POST", f"/api/v1/functions/id/{FUNCTION_ID}/update", form)
        action = "updated"
    else:
        status, res = call(base, key, "POST", "/api/v1/functions/create", form)
        action = "created"
    if status != 200:
        sys.exit(f"Failed ({status}): {res}")
    if not (res or {}).get("is_active"):
        status, res = call(base, key, "POST", f"/api/v1/functions/id/{FUNCTION_ID}/toggle")
        if status != 200:
            sys.exit(f"Created but could not enable ({status}): {res}")
    print(f"Function '{FUNCTION_ID}' {action} and enabled.")


if __name__ == "__main__":
    main()
