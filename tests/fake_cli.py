#!/usr/bin/env python3
"""Fake `claude` CLI for tests. Mimics the stream-json protocol of claude 2.1.x.

Behaviour is chosen with FAKE_CLI_SCENARIO (comma-separated):
  ok (default), thinking, tool, rate_limit, auth_failed, refuse_resume, hang, slow,
  tools (built-in tools enabled), crash, signed_out, old_version, api_key,
  garbage_version, max_tokens, refusal, old_history (history turns get answered),
  leak (crash printing a secret), no_thinking_flag (rejects --thinking-display),
  reject_thinking (rejects thinking blocks in history), fork_dir
Every -p invocation appends a JSON record to FAKE_CLI_LOG (args, env, frames...).
The reply is "echo: <last user text> [ctx=<n>]", n = user/assistant entries the model saw.
With --mcp-config, the tool server is started and asked for its tools over MCP.
"""
import json
import os
import re
import subprocess
import sys
import time
import uuid

SCEN = set((os.environ.get("FAKE_CLI_SCENARIO") or "ok").split(","))
LOG = os.environ.get("FAKE_CLI_LOG")
PREFIX = "mcp__owui__"


def out(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def opt(args, name):
    if name in args:
        i = args.index(name)
        return args[i + 1] if i + 1 < len(args) else ""
    return None


def projects_dir():
    base = os.environ.get("CLAUDE_CONFIG_DIR") or os.path.join(os.environ["HOME"], ".claude")
    d = os.path.join(base, "projects", re.sub(r"[^A-Za-z0-9]", "-", os.getcwd()))
    os.makedirs(d, exist_ok=True)
    return d


def list_mcp_tools(config_path):
    """Start each configured stdio server and ask it for its tools, like the CLI does."""
    config = json.load(open(config_path))
    names, servers = [], []
    for name, spec in config["mcpServers"].items():
        p = subprocess.Popen([spec["command"], *spec["args"]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}) + "\n")
        p.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}) + "\n")
        p.stdin.flush()
        init = json.loads(p.stdout.readline())
        listed = json.loads(p.stdout.readline())
        p.stdin.close()
        p.wait(5)
        ok = init["result"]["serverInfo"]["name"] == name
        servers.append({"name": name, "status": "connected" if ok else "failed"})
        names += [f"mcp__{name}__{t['name']}" for t in listed["result"]["tools"]]
    return names, servers


def main():
    args = sys.argv[1:]
    if args == ["--version"]:
        if "garbage_version" in SCEN:
            print("??")
        else:
            print("2.0.1 (Claude Code)" if "old_version" in SCEN else "2.1.316 (Claude Code)")
        return 0
    if args[:2] == ["auth", "status"]:
        print(json.dumps({
            "loggedIn": "signed_out" not in SCEN,
            "authMethod": "oauth_token" if os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") else "claude.ai",
            "apiKeySource": "ANTHROPIC_API_KEY" if "api_key" in SCEN else "none",
        }))
        return 0
    if "-p" not in args:
        print("fake claude: unsupported invocation", file=sys.stderr)
        return 2
    if "no_thinking_flag" in SCEN and "--thinking-display" in args:
        print("error: unknown option '--thinking-display'", file=sys.stderr)
        return 1
    if "crash" in SCEN or "leak" in SCEN:
        secret = " token sk-ant-oat01-abcdefghijklmnop" if "leak" in SCEN else ""
        print("boom: something broke inside the CLI" + secret, file=sys.stderr)
        return 3

    sid = opt(args, "--session-id")
    resume = opt(args, "--resume")
    resume_at = opt(args, "--resume-session-at")
    sys_file = opt(args, "--system-prompt-file")
    mcp_config = opt(args, "--mcp-config")
    tools, servers = list_mcp_tools(mcp_config) if mcp_config else ([], [])
    if "tools" in SCEN:
        tools = ["Bash", *tools]
    record = {
        "pid": os.getpid(),
        "args": args,
        "cwd": os.getcwd(),
        "env": {k: v for k, v in os.environ.items() if k != "FAKE_CLI_LOG"},
        "system": open(sys_file).read() if sys_file else None,
        "tools": tools,
        "mcp_config": json.load(open(mcp_config)) if mcp_config else None,
        "frames": [],
    }

    def log():
        if LOG:
            with open(LOG, "a") as f:
                f.write(json.dumps(record) + "\n")

    entries = []
    pdir = projects_dir()
    if resume:
        src = os.path.join(pdir, resume + ".jsonl")
        if "refuse_resume" in SCEN or not os.path.exists(src):
            log()
            out({"type": "result", "subtype": "error_during_execution", "is_error": True, "num_turns": 0, "session_id": sid})
            print(f"No conversation found with session ID: {resume}", file=sys.stderr)
            return 1
        by_uuid = {}
        for line in open(src):
            o = json.loads(line)
            if "uuid" in o:
                by_uuid[o["uuid"]] = o
        chain, cur = [], resume_at
        while cur:
            o = by_uuid[cur]
            chain.append(o)
            cur = o.get("parentUuid")
        entries = list(reversed(chain))

    path = os.path.join(pdir, sid + ".jsonl")
    if "fork_dir" in SCEN:
        os.makedirs(os.path.join(pdir, sid), exist_ok=True)

    def add(kind, content=None):
        e = {"type": kind, "uuid": str(uuid.uuid4()), "parentUuid": entries[-1]["uuid"] if entries else None}
        if content is not None:
            e["message"] = {"role": kind, "content": content}
        entries.append(e)
        return e

    def flush():
        with open(path, "w") as f:
            for e in entries:
                f.write(json.dumps(e) + "\n")

    def delta(index, d):
        out({"type": "stream_event", "event": {"type": "content_block_delta", "index": index, "delta": d}})

    init = {"type": "system", "subtype": "init", "session_id": sid, "tools": tools, "mcp_servers": servers, "model": opt(args, "--model")}
    resumed_entries = len(entries)
    for line in sys.stdin:
        frame = json.loads(line)
        record["frames"].append(frame)
        kind = frame["type"]
        add(kind, frame["message"]["content"])
        if kind == "assistant":
            continue
        if frame.get("shouldQuery") is False:
            out(init)
            n = 1 if "old_history" in SCEN else 0
            out({"type": "result", "subtype": "success", "is_error": False, "num_turns": n, "result": "", "session_id": sid})
            continue
        # The queried turn.
        add("attachment")
        flush()
        log()
        out(init)
        if "hang" in SCEN:
            time.sleep(3600)
        if "reject_thinking" in SCEN and any(
            b.get("type") == "thinking" for e in entries for b in (e.get("message") or {}).get("content") or [] if isinstance(b, dict)
        ):
            out({"type": "assistant", "uuid": str(uuid.uuid4()), "error": "invalid_request", "message": {"content": [{"type": "text", "text": "API Error"}]}})
            out({"type": "result", "subtype": "success", "is_error": True, "num_turns": 1, "session_id": sid, "usage": {},
                 "result": "API Error: 400 messages.1.content.0: Invalid `signature` in `thinking` block"})
            return 1
        out({"type": "stream_event", "event": {"type": "message_start"}})
        if "rate_limit" in SCEN or "auth_failed" in SCEN:
            err = "rate_limit" if "rate_limit" in SCEN else "authentication_failed"
            if err == "rate_limit":
                out({"type": "rate_limit_event", "rate_limit_info": {"status": "rejected", "resetsAt": 1796428200}})
            out({"type": "assistant", "uuid": str(uuid.uuid4()), "error": err, "message": {"content": [{"type": "text", "text": "API Error"}]}})
            out({"type": "result", "subtype": "success", "is_error": True, "num_turns": 1, "result": "API Error", "session_id": sid, "usage": {}})
            return 1

        content = frame["message"]["content"]
        index = 0
        reply_entries = []
        if "thinking" in SCEN:
            out({"type": "stream_event", "event": {"type": "content_block_start", "index": index, "content_block": {"type": "thinking", "thinking": ""}}})
            summary = "" if "--thinking-display" not in args else "Let me think."
            for t in ([summary[:7], summary[7:]] if summary else []):
                delta(index, {"type": "thinking_delta", "thinking": t})
            sig = f"sig-{uuid.uuid4().hex[:8]}"
            delta(index, {"type": "signature_delta", "signature": sig})
            out({"type": "stream_event", "event": {"type": "content_block_stop", "index": index}})
            e = add("assistant", [{"type": "thinking", "thinking": summary, "signature": sig}])
            reply_entries.append(e)
            out({"type": "assistant", "uuid": e["uuid"], "message": e["message"]})
            index += 1

        results = [b for b in content if b.get("type") == "tool_result"]
        offered = [t for t in tools if t.startswith(PREFIX)]
        if "tool" in SCEN and offered and not results:
            # Call the first offered tool with the user's text, as the CLI would: the call
            # streams, the CLI refuses to run it, then stops at its turn limit.
            texts = [b["text"] for b in content if b.get("type") == "text"]
            call_id = f"toolu_{uuid.uuid4().hex[:12]}"
            out({"type": "stream_event", "event": {"type": "content_block_start", "index": index, "content_block": {"type": "tool_use", "id": call_id, "name": offered[0], "input": {}}}})
            raw = json.dumps({"q": " ".join(texts)})
            for part in (raw[:5], raw[5:]):
                delta(index, {"type": "input_json_delta", "partial_json": part})
            out({"type": "stream_event", "event": {"type": "content_block_stop", "index": index}})
            e = add("assistant", [{"type": "tool_use", "id": call_id, "name": offered[0], "input": json.loads(raw)}])
            reply_entries.append(e)
            out({"type": "assistant", "uuid": e["uuid"], "message": e["message"]})
            refusal = add("user", [{"type": "tool_result", "tool_use_id": call_id, "is_error": True, "content": "Permission denied (dontAsk)"}])
            out({"type": "user", "uuid": refusal["uuid"], "message": refusal["message"]})
            out({"type": "stream_event", "event": {"type": "message_delta", "delta": {"stop_reason": "tool_use"}}})
            flush()
            out({"type": "result", "subtype": "error_max_turns", "is_error": True, "num_turns": 2, "session_id": sid,
                 "usage": {"input_tokens": 3, "cache_read_input_tokens": 10 * resumed_entries, "cache_creation_input_tokens": 5, "output_tokens": 4}})
            return 1

        ctx = sum(1 for e in entries if e["type"] in ("user", "assistant") and e not in reply_entries)
        last = [b["text"] for b in content if b.get("type") == "text"]
        n_img = sum(1 for b in content if b.get("type") == "image")
        if results:
            texts = [c["text"] for r in results for c in r.get("content") or [] if c.get("type") == "text"]
            reply = f"echo: tool results {texts} [ctx={ctx}]"
        else:
            reply = f"echo: {' '.join(last)} [ctx={ctx}]" + (f" [images={n_img}]" if n_img else "")
        chunks = [reply[i:i + 7] for i in range(0, len(reply), 7)]
        if "slow" in SCEN:
            chunks = ["tick "] * 200
        out({"type": "stream_event", "event": {"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}}})
        for c in chunks:
            delta(index, {"type": "text_delta", "text": c})
            if "slow" in SCEN:
                time.sleep(0.1)
        stop = "max_tokens" if "max_tokens" in SCEN else "refusal" if "refusal" in SCEN else "end_turn"
        out({"type": "stream_event", "event": {"type": "message_delta", "delta": {"stop_reason": stop}}})
        a = add("assistant", [{"type": "text", "text": "".join(chunks)}])
        add("attachment")
        flush()
        out({"type": "assistant", "uuid": a["uuid"], "message": a["message"]})
        out({"type": "result", "subtype": "success", "is_error": False, "num_turns": 1, "result": "".join(chunks), "session_id": sid,
             "usage": {"input_tokens": 3, "cache_read_input_tokens": 10 * resumed_entries, "cache_creation_input_tokens": 5, "output_tokens": len(chunks)}})
        return 0
    flush()
    log()
    return 0


if __name__ == "__main__":
    sys.exit(main())
