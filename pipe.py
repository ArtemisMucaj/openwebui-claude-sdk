"""
title: Claude (subscription)
author: Artemis Mucaj
version: 0.2.1
license: MIT
description: Use your Claude plan from Open WebUI. Each turn runs the official `claude` CLI as a bare model (its own tools, settings and MCP servers off); the CLI signs its own requests, this function never reads the token. Supports Open WebUI's native tool calling and keeps Claude's signed thinking across turns.
requirements:
"""

# Paste this whole file into Open WebUI: Admin Panel -> Functions -> "+".
# It only needs the Python standard library and pydantic (shipped with Open WebUI).

import asyncio
import contextlib
import hashlib
import json
import os
import random
import re
import shutil
import signal
import sys
import tempfile
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Awaitable, Callable, Optional

from pydantic import BaseModel, Field

MIN_CLI_VERSION = (2, 1, 280)
SESSION_TTL_S = 70 * 60  # just past the 1h prompt-cache lifetime
MAX_SESSIONS = 100
STDERR_KEEP = 2048
PREFLIGHT_TTL_S = 600
LINE_LIMIT = 64 * 1024 * 1024  # stream-json lines can carry whole images

# Variables copied from Open WebUI's environment into the CLI's. Nothing else
# gets through: in particular no ANTHROPIC_API_KEY, which would bill the key
# instead of the plan.
ENV_KEEP = (
    "PATH", "HOME", "USER", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "TMPDIR",
    "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "no_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS",
)
ENV_FORBIDDEN = re.compile(r"^(ANTHROPIC_|CLAUDE_CODE_USE_|AWS_|GOOGLE_|VERTEX_)")
ENV_FLAGS = {
    "DISABLE_AUTOUPDATER": "1",
    "DISABLE_AUTO_COMPACT": "1",
    "DISABLE_COMPACT": "1",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
    "CLAUDE_CODE_DISABLE_ATTACHMENTS": "1",  # else `@path` in a message reads that file
    "ENABLE_TOOL_SEARCH": "false",  # every tool is listed up front
}

# Open WebUI's tools reach the CLI through a stdio MCP server that only lists them.
# The CLI names them mcp__<server>__<tool>; it is not allowed to run any (dontAsk,
# nothing allowed, one turn), so a call ends the turn and goes back to Open WebUI.
TOOL_SERVER = "owui"
TOOL_PREFIX = f"mcp__{TOOL_SERVER}__"
MCP_RESOURCE_TOOLS = {"ListMcpResourcesTool", "ReadMcpResourceTool"}
INVENTORY_SERVER = r'''
import json, sys
tools = json.load(open(sys.argv[1], encoding="utf-8"))
def send(message):
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
    sys.stdout.flush()
for line in sys.stdin:
    try:
        request = json.loads(line)
    except ValueError:
        continue
    if not isinstance(request, dict) or "id" not in request:
        continue
    rid, method, params = request["id"], request.get("method"), request.get("params") or {}
    if method == "initialize":
        send({"id": rid, "result": {"protocolVersion": params.get("protocolVersion", "2025-06-18"),
              "capabilities": {"tools": {}}, "serverInfo": {"name": "owui", "version": "1"}}})
    elif method == "tools/list":
        send({"id": rid, "result": {"tools": tools}})
    elif method == "tools/call":
        send({"id": rid, "result": {"isError": True, "content": [{"type": "text", "text": "Open WebUI runs its tools itself."}]}})
    elif method == "ping":
        send({"id": rid, "result": {}})
    else:
        send({"id": rid, "error": {"code": -32601, "message": "Method not found"}})
'''

# Signed thinking travels through Open WebUI as OpenRouter-style reasoning_details,
# which it stores and sends back for later turns of the same model.
REASONING_FORMAT = "anthropic-claude-v1"

IMAGE_TYPES = ("image/png", "image/jpeg", "image/gif", "image/webp")
EFFORTS = ("low", "medium", "high", "xhigh", "max")
TOOL_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

ERROR_MESSAGES = {
    "rate_limit": "Claude plan usage limit reached.",
    "authentication_failed": (
        "The claude CLI is not authenticated (or its token expired). "
        "Run `claude setup-token` and update CLAUDE_CODE_OAUTH_TOKEN, or run `claude auth login`."
    ),
    "billing_error": "Claude rejected the request for billing reasons (check your plan).",
    "overloaded": "Claude is overloaded right now. Try again in a moment.",
    "server_error": "Claude returned a server error. Try again in a moment.",
    "invalid_request": "Claude rejected the request as invalid.",
    "model_not_found": "This model is not available on your plan (or the id is wrong). Check the function's `models` valve.",
    "max_output_tokens": "The reply hit the output token limit (valve `max_output_tokens`).",
}

REASONING_RE = re.compile(
    r"<details\b[^>]*type=\"reasoning\"[^>]*>.*?</details>|<think>.*?</think>",
    re.DOTALL | re.IGNORECASE,
)


class CLIError(Exception):
    """An error with a message meant for the chat."""


class ResumeRefused(Exception):
    """The CLI could not resume the cached session; replay instead."""


class Retry(Exception):
    """Run again with an adjusted request (reason in args[0])."""


# ---------------------------------------------------------------------------
# Transcript handling
# ---------------------------------------------------------------------------


def image_block(url: str) -> Optional[dict]:
    m = re.match(r"^data:([^;,]+);base64,(.*)$", url, re.DOTALL)
    if m:
        media_type = m.group(1).lower()
        if media_type == "image/jpg":
            media_type = "image/jpeg"
        if media_type not in IMAGE_TYPES:
            return None
        return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": m.group(2)}}
    if url.startswith(("http://", "https://")):
        return {"type": "image", "source": {"type": "url", "url": url}}
    return None


def content_blocks(content: Any, assistant: bool = False) -> list[dict]:
    """Open WebUI content (string or parts) -> text/image blocks."""
    if content is None:
        return []
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    blocks: list[dict] = []
    for part in content:
        if isinstance(part, str):
            part = {"type": "text", "text": part}
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind in ("text", "input_text", "output_text"):
            text = part.get("text") or ""
            if assistant:
                text = REASONING_RE.sub("", text).strip()
            if text.strip():
                blocks.append({"type": "text", "text": text})
        elif not assistant and kind in ("image_url", "input_image"):
            url = part.get("image_url")
            url = url.get("url") if isinstance(url, dict) else url
            img = image_block(url or "")
            if img:
                blocks.append(img)
        elif not assistant and kind == "image" and isinstance(part.get("source"), dict):
            blocks.append({"type": "image", "source": part["source"]})
    return blocks


def tool_id(raw: Any) -> str:
    """Anthropic tool-use ids allow letters, digits, `_` and `-`, up to 64 characters."""
    raw = str(raw or "")
    return raw if TOOL_ID_RE.match(raw) else "t" + hashlib.sha256(raw.encode()).hexdigest()[:40]


def thinking_blocks(details: Any) -> list[dict]:
    """reasoning_details that this function streamed -> signed thinking blocks."""
    out = []
    for d in details if isinstance(details, list) else []:
        if not isinstance(d, dict) or d.get("format") != REASONING_FORMAT:
            continue
        if d.get("type") == "reasoning.encrypted" and d.get("data"):
            out.append({"type": "redacted_thinking", "data": d["data"]})
        elif d.get("type") == "reasoning.text" and d.get("signature"):
            out.append({"type": "thinking", "thinking": d.get("text") or "", "signature": d["signature"]})
    return out


def assistant_blocks(m: dict) -> list[dict]:
    blocks = thinking_blocks(m.get("reasoning_details")) + content_blocks(m.get("content"), assistant=True)
    for call in m.get("tool_calls") or []:
        fn = call.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                args = {"raw": args}
        if not isinstance(args, dict):
            args = {}
        blocks.append({"type": "tool_use", "id": tool_id(call.get("id")), "name": TOOL_PREFIX + str(fn.get("name") or ""), "input": args})
    return blocks


def tool_result_block(m: dict) -> dict:
    block = {"type": "tool_result", "tool_use_id": tool_id(m.get("tool_call_id"))}
    content = content_blocks(m.get("content"))
    if content:
        block["content"] = content
    return block


def build_transcript(messages: list[dict]) -> tuple[str, list[dict]]:
    """Split Open WebUI messages into (system prompt, alternating user/assistant turns)."""
    system_parts: list[str] = []
    turns: list[dict] = []

    def add(role: str, blocks: list[dict]) -> None:
        if not blocks:
            return
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"].extend(blocks)
        else:
            turns.append({"role": role, "content": list(blocks)})

    for m in messages:
        role = m.get("role")
        if role == "system":
            system_parts.extend(b["text"] for b in content_blocks(m.get("content")) if b["type"] == "text")
        elif role == "assistant":
            add("assistant", assistant_blocks(m))
        elif role == "tool":
            add("user", [tool_result_block(m)])
        elif role == "user":
            blocks = content_blocks(m.get("content"))
            for b in blocks:
                # The CLI would run it as a command, but not after a line break.
                if b["type"] == "text" and b["text"].startswith("/"):
                    b["text"] = "\n" + b["text"]
            add("user", blocks)
    # Tool results first in their user message, as the API requires.
    for t in turns:
        if t["role"] == "user":
            t["content"].sort(key=lambda b: b["type"] != "tool_result")
    if turns and turns[-1]["role"] == "assistant":
        # "Continue response": ask the model to carry on from its last message.
        turns.append({"role": "user", "content": [{"type": "text", "text": "Continue."}]})
    return "\n\n".join(system_parts), turns


def strip_thinking(turns: list[dict]) -> list[dict]:
    return [
        {**t, "content": [b for b in t["content"] if b["type"] not in ("thinking", "redacted_thinking")]}
        for t in turns
    ]


def canonical(turn: dict) -> str:
    """What identifies a turn for session reuse. Ignores thinking (Open WebUI may drop or move it)
    and whitespace (Open WebUI joins and trims text)."""
    text = " ".join(b["text"] for b in turn["content"] if b["type"] == "text")
    out: dict = {"r": turn["role"], "t": " ".join(text.split())}
    for b in turn["content"]:
        if b["type"] == "image":
            out.setdefault("i", []).append(b["source"])
        elif b["type"] == "tool_use":
            out.setdefault("u", []).append([b["id"], b["name"], b["input"]])
        elif b["type"] == "tool_result":
            res = b.get("content") or []
            res_text = " ".join(" ".join(c["text"] for c in res if c["type"] == "text").split())
            out.setdefault("x", []).append([b["tool_use_id"], res_text, [c["source"] for c in res if c["type"] == "image"]])
    return json.dumps(out, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def extend_hash(prev: str, turn: dict) -> str:
    return hashlib.sha256((prev + canonical(turn)).encode()).hexdigest()


def prefix_hashes(seed: str, turns: list[dict]) -> list[str]:
    """hashes[i] = rolling sha256 of seed + turns[0..i]."""
    h = hashlib.sha256(seed.encode()).hexdigest()
    out = []
    for t in turns:
        h = extend_hash(h, t)
        out.append(h)
    return out


def session_seed(model: str, system: str, manifest: list) -> str:
    return json.dumps([model, system, manifest], sort_keys=True, ensure_ascii=False)


def to_frame(turn: dict, query: bool) -> dict:
    frame = {
        "type": turn["role"],
        "message": {"role": turn["role"], "content": turn["content"]},
        "parent_tool_use_id": None,
        "session_id": "",
    }
    if turn["role"] == "user" and not query:
        frame["shouldQuery"] = False
    return frame


def tool_manifest(tools: Any) -> list[dict]:
    """Open WebUI's OpenAI-style tool list -> MCP tool definitions."""
    out, seen = [], set()
    for t in tools if isinstance(tools, list) else []:
        fn = (t or {}).get("function") if isinstance(t, dict) else None
        name = (fn or {}).get("name")
        if not name or name in seen:
            continue
        seen.add(name)
        schema = fn.get("parameters") or {}
        if not isinstance(schema, dict) or schema.get("type") != "object":
            schema = {"type": "object", "properties": {}}
        out.append({"name": name, "description": fn.get("description") or "", "inputSchema": schema})
    return out


# ---------------------------------------------------------------------------
# Session store (prompt-cache reuse)
# ---------------------------------------------------------------------------


@dataclass
class Session:
    session_id: str
    resume_at: str
    path: str  # the session's .jsonl file
    reply: list  # the reply exactly as the CLI produced it (signed thinking included)
    last_used: float = field(default_factory=time.monotonic)


class SessionStore:
    def __init__(self, ttl: float = SESSION_TTL_S, max_entries: int = MAX_SESSIONS):
        self.ttl = ttl
        self.max_entries = max_entries
        self.items: "OrderedDict[str, Session]" = OrderedDict()

    def __len__(self) -> int:
        return len(self.items)

    def get(self, key: str) -> Optional[Session]:
        self.prune()
        s = self.items.get(key)
        if s:
            s.last_used = time.monotonic()
            self.items.move_to_end(key)
        return s

    def put(self, key: str, s: Session) -> None:
        old = self.items.pop(key, None)
        if old and old.path != s.path:
            delete_session_files(old.path)
        self.items[key] = s
        self.prune()

    def pop(self, key: str) -> None:
        s = self.items.pop(key, None)
        if s:
            delete_session_files(s.path)

    def prune(self) -> None:
        now = time.monotonic()
        for k in [k for k, s in self.items.items() if now - s.last_used > self.ttl]:
            self.pop(k)
        while len(self.items) > self.max_entries:
            self.pop(next(iter(self.items)))

    def clear(self) -> None:
        for k in list(self.items):
            self.pop(k)


def delete_session_files(path: str) -> None:
    """Remove <id>.jsonl and its <id>/ sidecar folder."""
    with contextlib.suppress(OSError):
        os.unlink(path)
    shutil.rmtree(path[: -len(".jsonl")], ignore_errors=True)


def find_session_file(projects_root: str, session_id: str) -> Optional[str]:
    try:
        folders = os.listdir(projects_root)
    except OSError:
        return None
    for folder in folders:
        p = os.path.join(projects_root, folder, session_id + ".jsonl")
        if os.path.isfile(p):
            return p
    return None


def find_parent_uuid(path: str, entry_uuid: str) -> Optional[str]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if entry_uuid not in line:
                continue
            with contextlib.suppress(ValueError):
                o = json.loads(line)
                if o.get("uuid") == entry_uuid:
                    return o.get("parentUuid")
    return None


# ---------------------------------------------------------------------------
# One CLI run
# ---------------------------------------------------------------------------


@dataclass
class RunResult:
    session_id: str = ""
    first_uuid: Optional[str] = None
    blocks: dict = field(default_factory=dict)  # CLI block index -> block being built
    produced: bool = False
    usage: dict = field(default_factory=dict)
    error_kind: Optional[str] = None
    stop_reason: Optional[str] = None
    rate_limit: dict = field(default_factory=dict)

    def reply(self) -> list[dict]:
        out = []
        for _, b in sorted(self.blocks.items()):
            b = dict(b)
            if b["type"] == "tool_use":
                b.pop("call_index", None)
                raw = b.pop("partial_json", "")
                try:
                    b["input"] = json.loads(raw) if raw.strip() else (b.get("input") or {})
                except ValueError:
                    b["input"] = {}
            elif b["type"] == "thinking":
                b.pop("detail_index", None)
                if not b.get("signature"):
                    continue
            elif b["type"] == "text" and not b.get("text", "").strip():
                continue
            out.append(b)
        return out


class Pipe:
    class Valves(BaseModel):
        models: str = Field(
            default="opus:Claude Opus,sonnet:Claude Sonnet,haiku:Claude Haiku",
            description="Comma-separated `cli-model-id:Display name` pairs. Aliases (opus/sonnet/haiku) track the latest models.",
        )
        effort: str = Field(default="", description="Default effort: low, medium, high, xhigh, max, or empty for the CLI default. A chat's `reasoning_effort` overrides it.")
        show_thinking: bool = Field(default=True, description="Stream Claude's summarized thinking (shown as reasoning). Off: thinking still happens, unseen.")
        native_tools: bool = Field(default=True, description="Offer Open WebUI's tools to Claude when the chat uses native function calling.")
        max_output_tokens: int = Field(default=32000, description="CLAUDE_CODE_MAX_OUTPUT_TOKENS")
        max_concurrency: int = Field(default=2, ge=1, description="CLI processes allowed at once.")
        idle_timeout_s: int = Field(default=300, ge=5, description="Kill the CLI after this many seconds without output.")
        cli_path: str = Field(default="claude", description="Path to the claude binary.")
        state_dir: str = Field(default=os.path.join(tempfile.gettempdir(), "owui-subscription"), description="Private folder for the CLI's cwd, sessions and temp files.")
        session_cache: bool = Field(default=True, description="Resume CLI sessions so long chats hit the prompt cache.")
        show_usage: bool = Field(default=True, description="Show token usage as a status line under the reply.")
        env_passthrough: str = Field(default="", description="Extra environment variable names to pass to the CLI (comma-separated). ANTHROPIC_* and cloud-provider variables are always refused.")

    def __init__(self):
        self.type = "manifold"
        self.valves = self.Valves()
        self.sessions = SessionStore()
        self.sem: Optional[asyncio.Semaphore] = None
        self.sem_size = 0
        self.preflight_ok_at = 0.0
        self.swept = False
        self.thinking_flag_ok = True  # --thinking-display is undocumented; dropped if refused

    # ---- Open WebUI entry points -------------------------------------------

    def pipes(self) -> list[dict]:
        out = []
        for item in self.valves.models.split(","):
            item = item.strip()
            if not item:
                continue
            mid, _, name = item.partition(":")
            out.append({"id": mid.strip(), "name": (name or mid).strip()})
        return out

    async def pipe(
        self,
        body: dict,
        __metadata__: Optional[dict] = None,
        __event_emitter__: Optional[Callable[[dict], Awaitable[None]]] = None,
        __task__: Optional[str] = None,
    ) -> AsyncGenerator[Any, None]:
        stream = body.get("stream", True)
        is_task = bool(__task__ or (__metadata__ or {}).get("task"))
        model_ref = str(body.get("model", ""))
        try:
            model = model_ref.split(".", 1)[-1]
            system, turns = build_transcript(body.get("messages") or [])
            if not turns:
                raise CLIError("Nothing to send: the conversation has no user message.")
            effort = (body.get("reasoning_effort") or self.valves.effort or "").strip().lower()
            if effort and effort not in EFFORTS:
                effort = ""
            manifest = tool_manifest(body.get("tools")) if (stream and self.valves.native_tools) else []
            await self.preflight()

            result: Optional[RunResult] = None
            async with self.semaphore():
                async with contextlib.aclosing(
                    self.answer(model, system, turns, effort, manifest, cache=self.valves.session_cache and not is_task)
                ) as events:
                    async for kind, value in events:
                        if kind == "text":
                            yield value
                        elif kind == "done":
                            result = value
                        elif stream:
                            yield openai_chunk(model_ref, value)  # reasoning and tool-call deltas
            if result and self.valves.show_usage and __event_emitter__ and not is_task:
                await __event_emitter__({"type": "status", "data": {"description": usage_line(result.usage), "done": True}})
        except CLIError as e:
            yield f"\n\n⚠️ {e}"

    # ---- Orchestration --------------------------------------------------------

    async def answer(self, model: str, system: str, turns: list[dict], effort: str, manifest: list, cache: bool):
        hashes = prefix_hashes(session_seed(model, system, manifest), turns)
        hit_index, hit = None, None
        if cache:
            for i in range(len(turns) - 2, -1, -1):
                if turns[i]["role"] == "assistant":
                    s = self.sessions.get(hashes[i])
                    if s and os.path.isfile(s.path):
                        hit_index, hit = i, s
                        break

        # Attempts, in order: resume the cached session; replay everything; replay without the
        # thinking Open WebUI kept (if Claude rejects it); and each without --thinking-display
        # if this CLI does not know the flag.
        plans: list[tuple[Optional[Session], list[dict]]] = []
        if hit is not None:
            # The reply goes back exactly as the CLI produced it, not as Open WebUI stored it.
            held = [{"role": "assistant", "content": hit.reply}] + turns[hit_index + 1:]
            plans.append((hit, held))
        plans.append((None, turns))
        result = RunResult()
        attempt = 0
        while True:
            resume, frames = plans[attempt]
            result = RunResult()
            yielded = False
            try:
                async with contextlib.aclosing(
                    self.run_cli(result, model, system, frames, effort, manifest, resume)
                ) as gen:
                    async for ev in gen:
                        yielded = True
                        yield ev
                break
            except ResumeRefused:
                self.discard(result)
                self.sessions.pop(hashes[hit_index])
                attempt += 1
            except Retry as r:
                self.discard(result)
                if yielded:
                    raise CLIError("Claude stopped unexpectedly.")
                if r.args[0] == "thinking-flag":
                    self.thinking_flag_ok = False
                elif r.args[0] == "thinking-history":
                    plans[attempt] = (resume, strip_thinking(frames))
            except BaseException:
                self.discard(result)
                raise

        reply = result.reply()
        saved = False
        if cache and reply and result.first_uuid and result.session_id:
            path = find_session_file(self.projects_root(), result.session_id)
            resume_at = path and find_parent_uuid(path, result.first_uuid)
            if path and resume_at:
                key = extend_hash(hashes[-1], {"role": "assistant", "content": reply})
                self.sessions.put(key, Session(result.session_id, resume_at, path, reply))
                saved = True
        if not saved:
            self.discard(result)
        yield ("done", result)

    def discard(self, result: RunResult) -> None:
        if result.session_id:
            path = find_session_file(self.projects_root(), result.session_id)
            if path:
                delete_session_files(path)

    async def run_cli(
        self,
        result: RunResult,
        model: str,
        system: str,
        turns: list[dict],
        effort: str,
        manifest: list,
        resume: Optional[Session],
    ) -> AsyncGenerator[tuple[str, Any], None]:
        result.session_id = str(uuid.uuid4())
        turn_dir = self.new_turn_dir()
        proc: Optional[asyncio.subprocess.Process] = None
        stderr_tail = bytearray()
        stderr_task: Optional[asyncio.Task] = None
        offered = {TOOL_PREFIX + t["name"] for t in manifest}
        thinking_flag = self.valves.show_thinking and self.thinking_flag_ok
        has_thinking_history = any(
            b["type"] in ("thinking", "redacted_thinking") for t in turns for b in t["content"]
        )
        try:
            system_file = write_private(turn_dir, "system.md", system)
            args = [
                self.valves.cli_path, "-p",
                "--input-format", "stream-json", "--output-format", "stream-json",
                "--verbose", "--include-partial-messages",
                "--model", model,
                "--system-prompt-file", system_file,
                "--tools", "", "--strict-mcp-config", "--setting-sources", "",
                "--permission-mode", "dontAsk", "--max-turns", "1",
                "--disable-slash-commands",
                "--session-id", result.session_id,
            ]
            if manifest:
                tools_file = write_private(turn_dir, "tools.json", json.dumps(manifest))
                server = write_private(turn_dir, "inventory.py", INVENTORY_SERVER)
                config = {"mcpServers": {TOOL_SERVER: {"type": "stdio", "command": sys.executable, "args": ["-I", server, tools_file]}}}
                args += ["--mcp-config", write_private(turn_dir, "mcp.json", json.dumps(config))]
            if resume:
                args += ["--resume", resume.session_id, "--fork-session", "--resume-session-at", resume.resume_at]
            if effort:
                args += ["--effort", effort]
            if thinking_flag:
                args += ["--thinking-display", "summarized"]

            proc = await self.spawn(args, turn_dir)
            stderr_task = asyncio.create_task(drain_tail(proc.stderr, stderr_tail))

            async def read_event() -> Optional[dict]:
                while True:
                    try:
                        line = await asyncio.wait_for(proc.stdout.readline(), self.valves.idle_timeout_s)
                    except asyncio.TimeoutError:
                        raise CLIError(f"Claude produced no output for {self.valves.idle_timeout_s}s; stopped.")
                    if not line:
                        return None
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        return json.loads(line)
                    except ValueError:
                        continue

            def fail(ev: Optional[dict]) -> Exception:
                tail = stderr_tail.decode("utf-8", "replace").strip()
                if not result.produced:
                    if thinking_flag and "--thinking-display" in tail:
                        return Retry("thinking-flag")
                    if resume and (
                        "No conversation found" in tail
                        or (ev and ev.get("subtype") == "error_during_execution" and not ev.get("num_turns"))
                    ):
                        return ResumeRefused()
                    detail = f"{(ev or {}).get('result') or ''} {tail}".lower()
                    if has_thinking_history and ("thinking" in detail or "signature" in detail):
                        return Retry("thinking-history")
                if ev is None:
                    return CLIError(f"The claude CLI exited unexpectedly.{tail_note(tail)}")
                return CLIError(error_message(result, ev, tail))

            def check_init(ev: dict) -> None:
                tools = ev.get("tools") or []
                builtin = [t for t in tools if not str(t).startswith(TOOL_PREFIX) and t not in MCP_RESOURCE_TOOLS]
                if builtin:
                    raise CLIError(f"Refusing to run: the CLI enabled its own tools {builtin!r}.")
                if manifest:
                    server = next((s for s in ev.get("mcp_servers") or [] if s.get("name") == TOOL_SERVER), None)
                    if not server or server.get("status") != "connected":
                        raise CLIError("The claude CLI could not load Open WebUI's tools.")

            last = len(turns) - 1
            for i, turn in enumerate(turns):
                frame = to_frame(turn, query=(i == last))
                try:
                    proc.stdin.write((json.dumps(frame, ensure_ascii=False) + "\n").encode())
                    await asyncio.wait_for(proc.stdin.drain(), self.valves.idle_timeout_s)
                except asyncio.TimeoutError:
                    raise CLIError(f"Claude stopped reading its input for {self.valves.idle_timeout_s}s; stopped.")
                except (BrokenPipeError, ConnectionResetError):
                    raise fail(None)
                if turn["role"] == "user" and i != last:
                    # Wait for the CLI to record this turn (a result with num_turns == 0)
                    # before sending the next one, or it reorders the transcript.
                    while True:
                        ev = await read_event()
                        if ev is None:
                            raise fail(None)
                        if ev.get("type") == "system" and ev.get("subtype") == "init":
                            check_init(ev)
                        if ev.get("type") == "result":
                            if ev.get("is_error"):
                                raise fail(ev)
                            if ev.get("num_turns"):
                                raise CLIError("This claude CLI cannot load conversation history. Update it (`claude update`).")
                            break
            proc.stdin.close()

            calls = 0
            while True:
                ev = await read_event()
                if ev is None:
                    raise fail(None)
                t = ev.get("type")
                if t == "stream_event":
                    for out in self.on_stream_event(result, ev.get("event") or {}, offered, calls):
                        if out[0] == "tool_start":
                            calls += 1
                            out = ("tool", out[1])
                        yield out
                elif t == "assistant":
                    if result.first_uuid is None:
                        result.first_uuid = ev.get("uuid")
                    err = ev.get("error") or (ev.get("message") or {}).get("error")
                    if err:
                        result.error_kind = err
                elif t == "system" and ev.get("subtype") == "init":
                    check_init(ev)
                elif t == "rate_limit_event":
                    result.rate_limit = ev.get("rate_limit_info") or {}
                elif t == "result":
                    result.usage = ev.get("usage") or {}
                    # After a tool call the CLI refuses to run it and stops at its turn limit.
                    tool_stop = result.stop_reason == "tool_use" and ev.get("subtype") == "error_max_turns"
                    if (ev.get("is_error") and not tool_stop) or result.error_kind:
                        raise fail(ev)
                    if result.stop_reason in ("max_tokens", "model_context_window_exceeded"):
                        yield ("text", "\n\n⚠️ " + ERROR_MESSAGES["max_output_tokens"])
                    elif result.stop_reason == "refusal":
                        yield ("text", "\n\n⚠️ Claude declined to continue this reply.")
                    elif not result.produced:
                        raise CLIError("Claude finished without a reply.")
                    break

            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(proc.wait(), 10)
        finally:
            if proc is not None:
                await kill_group(proc)
            if stderr_task is not None:
                stderr_task.cancel()
                with contextlib.suppress(BaseException):
                    await stderr_task
            shutil.rmtree(turn_dir, ignore_errors=True)

    def on_stream_event(self, result: RunResult, e: dict, offered: set, calls: int):
        """One Anthropic stream event -> ("text", str) or OpenAI-style deltas for Open WebUI."""
        kind = e.get("type")
        idx = e.get("index")
        if kind == "message_delta":
            result.stop_reason = (e.get("delta") or {}).get("stop_reason") or result.stop_reason
        elif kind == "content_block_start":
            cb = e.get("content_block") or {}
            ctype = cb.get("type")
            if ctype == "text":
                result.blocks[idx] = {"type": "text", "text": ""}
            elif ctype == "thinking":
                # A unique index: Open WebUI merges reasoning details by index across a tool loop.
                result.blocks[idx] = {"type": "thinking", "thinking": "", "signature": "", "detail_index": random.getrandbits(48)}
            elif ctype == "redacted_thinking":
                result.blocks[idx] = {"type": "redacted_thinking", "data": cb.get("data") or ""}
                result.produced = True
                yield ("reasoning", {"reasoning_details": [{
                    "type": "reasoning.encrypted", "data": cb.get("data") or "", "format": REASONING_FORMAT,
                    "index": random.getrandbits(48),
                }]})
            elif ctype == "tool_use":
                name = str(cb.get("name") or "")
                if name in offered:
                    shown = name[len(TOOL_PREFIX):]
                else:
                    # Not one of Open WebUI's tools (e.g. the CLI's MCP resource helpers): a name no
                    # tool has, so Open WebUI answers "not found" and the model can recover.
                    shown = name[len(TOOL_PREFIX):] if name.startswith(TOOL_PREFIX) else name
                    shown = f"{shown[:36]}_not_offered"
                result.blocks[idx] = {"type": "tool_use", "id": cb.get("id") or "", "name": name, "input": {}, "partial_json": "", "call_index": calls}
                result.produced = True
                yield ("tool_start", {"tool_calls": [{
                    "index": calls, "id": cb.get("id") or "", "type": "function",
                    "function": {"name": shown, "arguments": ""},
                }]})
        elif kind == "content_block_delta":
            b = result.blocks.get(idx)
            d = e.get("delta") or {}
            dtype = d.get("type")
            if b is None:
                return
            if dtype == "text_delta" and b["type"] == "text" and d.get("text"):
                b["text"] += d["text"]
                result.produced = True
                yield ("text", d["text"])
            elif dtype == "thinking_delta" and b["type"] == "thinking" and d.get("thinking"):
                b["thinking"] += d["thinking"]
                result.produced = True
                yield ("reasoning", {
                    "reasoning_content": d["thinking"],
                    "reasoning_details": [{"type": "reasoning.text", "text": d["thinking"], "format": REASONING_FORMAT, "index": b["detail_index"]}],
                })
            elif dtype == "signature_delta" and b["type"] == "thinking":
                b["signature"] += d.get("signature") or ""
            elif dtype == "input_json_delta" and b["type"] == "tool_use":
                part = d.get("partial_json") or ""
                b["partial_json"] += part
                if part:
                    yield ("tool", {"tool_calls": [{"index": b["call_index"], "function": {"arguments": part}}]})
        elif kind == "content_block_stop":
            b = result.blocks.get(idx)
            if b and b["type"] == "thinking" and b["signature"]:
                result.produced = True
                detail = {"type": "reasoning.text", "signature": b["signature"], "format": REASONING_FORMAT, "index": b["detail_index"]}
                if not b["thinking"]:
                    # Open WebUI only keeps a reasoning entry that has text or data.
                    detail["data"] = "signed"
                yield ("reasoning", {"reasoning_details": [detail]})

    # ---- Process / environment -------------------------------------------------

    def token_mode(self) -> bool:
        return bool(os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"))

    def state_path(self, *parts: str) -> str:
        path = os.path.join(os.path.expanduser(self.valves.state_dir), *parts)
        os.makedirs(path, mode=0o700, exist_ok=True)
        return path

    def projects_root(self) -> str:
        if self.token_mode():
            return self.state_path("projects")
        base = os.environ.get("CLAUDE_CONFIG_DIR") or os.path.join(os.path.expanduser("~"), ".claude")
        return os.path.join(base, "projects")

    def new_turn_dir(self) -> str:
        os.chmod(self.state_path(), 0o700)
        return tempfile.mkdtemp(prefix="turn-", dir=self.state_path("run"))

    def child_env(self, turn_dir: str) -> dict:
        env = {k: os.environ[k] for k in ENV_KEEP if k in os.environ}
        for name in self.valves.env_passthrough.split(","):
            name = name.strip()
            if name and not ENV_FORBIDDEN.match(name) and name in os.environ:
                env[name] = os.environ[name]
        if self.token_mode():
            # Fresh, empty config dir per turn; projects/ is shared so sessions survive.
            config = os.path.join(turn_dir, "config")
            os.makedirs(config, mode=0o700)
            os.symlink(self.state_path("projects"), os.path.join(config, "projects"))
            env["CLAUDE_CONFIG_DIR"] = config
            env["CLAUDE_CODE_OAUTH_TOKEN"] = os.environ["CLAUDE_CODE_OAUTH_TOKEN"]
        elif os.environ.get("CLAUDE_CONFIG_DIR"):
            env["CLAUDE_CONFIG_DIR"] = os.environ["CLAUDE_CONFIG_DIR"]
        env.update(ENV_FLAGS)
        env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(self.valves.max_output_tokens)
        return env

    async def spawn(self, args: list[str], turn_dir: str, stdin: bool = True) -> asyncio.subprocess.Process:
        try:
            return await asyncio.create_subprocess_exec(
                *args,
                stdin=asyncio.subprocess.PIPE if stdin else asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self.state_path("cwd"),  # stable: the CLI names its cwd in the prompt
                env=self.child_env(turn_dir),
                start_new_session=True,
                limit=LINE_LIMIT,
            )
        except (FileNotFoundError, PermissionError):
            raise CLIError(
                f"The claude CLI was not found at `{self.valves.cli_path}`. "
                "Install it in the Open WebUI container or set the `cli_path` valve."
            )

    async def run_simple(self, *argv: str) -> Optional[str]:
        """stdout of a short CLI subcommand, or None if it timed out."""
        turn_dir = self.new_turn_dir()
        try:
            proc = await self.spawn([self.valves.cli_path, *argv], turn_dir, stdin=False)
            try:
                out = (await asyncio.wait_for(proc.communicate(), 30))[0]
            except asyncio.TimeoutError:
                await kill_group(proc)
                return None
            return out.decode("utf-8", "replace")
        finally:
            shutil.rmtree(turn_dir, ignore_errors=True)

    async def preflight(self) -> None:
        """Block only on a definite problem; a probe that fails oddly lets the CLI report its own error."""
        if time.monotonic() - self.preflight_ok_at < PREFLIGHT_TTL_S:
            return
        if not self.swept:
            self.sweep_orphans()
        out = await self.run_simple("--version")  # raises CLIError if the binary is missing
        m = re.search(r"(\d+)\.(\d+)\.(\d+)", out or "")
        if m and tuple(int(x) for x in m.groups()) < MIN_CLI_VERSION:
            need = ".".join(map(str, MIN_CLI_VERSION))
            raise CLIError(f"claude CLI {m.group(0)} is too old; version {need} or newer is required. Update it (`claude update`).")
        out = await self.run_simple("auth", "status", "--json")
        try:
            status = json.loads(out or "")
        except ValueError:
            status = {}
        if not isinstance(status, dict):
            status = {}
        if status.get("loggedIn") is False:
            raise CLIError(
                "The claude CLI is signed out. Run `claude setup-token` and set CLAUDE_CODE_OAUTH_TOKEN "
                "for Open WebUI (or run `claude auth login` as the user that runs Open WebUI)."
            )
        if status.get("apiKeySource") not in (None, "none") or str(status.get("authMethod", "")).lower() in ("api_key", "apikey"):
            raise CLIError("The claude CLI is using an API key, not your plan. Remove the API key from its config.")
        if m and status.get("loggedIn") is True:
            self.preflight_ok_at = time.monotonic()

    def sweep_orphans(self) -> None:
        """Delete session files left by a previous process (the in-memory map is gone)."""
        self.swept = True
        cutoff = time.time() - SESSION_TTL_S
        folder = os.path.join(self.projects_root(), re.sub(r"[^A-Za-z0-9]", "-", self.state_path("cwd")))
        roots = [self.state_path("projects")] if self.token_mode() else [folder]
        for root in roots:
            for dirpath, dirnames, files in os.walk(root):
                for name in files:
                    if name.endswith(".jsonl"):
                        p = os.path.join(dirpath, name)
                        with contextlib.suppress(OSError):
                            if os.path.getmtime(p) < cutoff:
                                delete_session_files(p)
        shutil.rmtree(os.path.join(self.state_path(), "run"), ignore_errors=True)

    def semaphore(self) -> asyncio.Semaphore:
        if self.sem is None or self.sem_size != self.valves.max_concurrency:
            self.sem = asyncio.Semaphore(self.valves.max_concurrency)
            self.sem_size = self.valves.max_concurrency
        return self.sem


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def write_private(folder: str, name: str, content: str) -> str:
    path = os.path.join(folder, name)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(content)
    return path


def openai_chunk(model: str, delta: dict) -> dict:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": None}],
    }


async def drain_tail(stream: Optional[asyncio.StreamReader], buf: bytearray) -> None:
    if stream is None:
        return
    while True:
        chunk = await stream.read(4096)
        if not chunk:
            return
        buf.extend(chunk)
        if len(buf) > STDERR_KEEP:
            del buf[: len(buf) - STDERR_KEEP]


async def kill_group(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    for sig, wait in ((signal.SIGTERM, 3), (signal.SIGKILL, 3)):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, sig)
        try:
            await asyncio.wait_for(asyncio.shield(proc.wait()), wait)
            return
        except asyncio.TimeoutError:
            continue
        except asyncio.CancelledError:
            # We're being cancelled ourselves: make sure the group is gone, then propagate.
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            raise


SECRET_RE = re.compile(r"(sk-ant-[A-Za-z0-9_\-]+|Bearer\s+[A-Za-z0-9._\-]+|[A-Za-z0-9_\-]{40,})")


def redact(text: str) -> str:
    return SECRET_RE.sub("[redacted]", text)


def tail_note(tail: str) -> str:
    tail = redact(tail.strip())
    return f"\n\n```\n{tail[-STDERR_KEEP:]}\n```" if tail else ""


def error_message(result: RunResult, ev: dict, stderr_tail: str) -> str:
    kind = result.error_kind or ""
    msg = ERROR_MESSAGES.get(kind)
    if kind == "rate_limit":
        resets = result.rate_limit.get("resetsAt")
        if resets:
            msg += " It resets at " + time.strftime("%Y-%m-%d %H:%M %Z", time.localtime(resets)) + "."
    if not msg:
        detail = ev.get("result") or ", ".join(ev.get("errors") or []) or ev.get("subtype") or "unknown error"
        msg = f"Claude error: {redact(str(detail))}"
        if not ev.get("result"):
            msg += tail_note(stderr_tail)
    return msg


def usage_line(usage: dict) -> str:
    fresh = usage.get("input_tokens", 0) or 0
    cached = usage.get("cache_read_input_tokens", 0) or 0
    written = usage.get("cache_creation_input_tokens", 0) or 0
    out = usage.get("output_tokens", 0) or 0
    return f"Tokens: {fresh + cached + written:,} in ({cached:,} cached, {written:,} cache write) · {out:,} out"
