import asyncio
import base64
import glob
import json
import os
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pipe as pipe_module  # noqa: E402
from pipe import Pipe, build_transcript  # noqa: E402

FAKE = os.path.join(ROOT, "tests", "fake_cli.py")


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("FAKE_CLI_LOG", str(log))
    monkeypatch.setenv("FAKE_CLI_SCENARIO", "ok")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-never-reach-the-cli")
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)

    class E:
        pass

    e = E()
    e.home, e.log, e.tmp = home, log, tmp_path

    def calls():
        return [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []

    def scenario(s):
        monkeypatch.setenv("FAKE_CLI_SCENARIO", s)

    e.calls, e.scenario, e.mp = calls, scenario, monkeypatch
    return e


def make_pipe(env, **valves):
    p = Pipe()
    p.valves.cli_path = FAKE
    p.valves.state_dir = str(env.tmp / "state")
    p.valves.env_passthrough = "FAKE_CLI_SCENARIO,FAKE_CLI_LOG,ANTHROPIC_API_KEY"
    for k, v in valves.items():
        setattr(p.valves, k, v)
    return p


async def ask(p, messages, model="subscription.haiku", emitter=None, **body):
    text, _ = await collect(p, messages, model, emitter, **body)
    return text


async def collect(p, messages, model="subscription.haiku", emitter=None, **body):
    """(text, OpenAI-style deltas) the pipe produced."""
    b = {"model": model, "messages": messages, "stream": True, **body}
    text, deltas = "", []
    async for c in p.pipe(b, __event_emitter__=emitter):
        if isinstance(c, str):
            text += c
        else:
            assert c["object"] == "chat.completion.chunk" and c["model"] == model
            deltas.append(c["choices"][0]["delta"])
    return text, deltas


def session_files(env):
    return glob.glob(str(env.home / ".claude" / "projects" / "*" / "*.jsonl"))


# ---------------------------------------------------------------------------
# Transcript conversion (pure)
# ---------------------------------------------------------------------------


def test_transcript_merges_and_strips():
    system, turns = build_transcript([
        {"role": "system", "content": "A"},
        {"role": "system", "content": "B"},
        {"role": "user", "content": "one"},
        {"role": "user", "content": "two"},
        {"role": "assistant", "content": '<details type="reasoning" done="true"><summary>x</summary>secret</details>\nhello  '},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": [{"type": "text", "text": "three"}]},
    ])
    assert system == "A\n\nB"
    assert [t["role"] for t in turns] == ["user", "assistant", "user"]
    assert [b["text"] for b in turns[0]["content"]] == ["one", "two"]
    assert turns[1]["content"] == [{"type": "text", "text": "hello"}]


def test_transcript_continue_and_images():
    png = base64.b64encode(b"\x89PNG fake").decode()
    _, turns = build_transcript([
        {"role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpg;base64,{png}"}},
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
            {"type": "image_url", "image_url": {"url": "data:application/pdf;base64,AAAA"}},
        ]},
        {"role": "assistant", "content": "partial"},
    ])
    imgs = [b for b in turns[0]["content"] if b["type"] == "image"]
    assert imgs[0]["source"] == {"type": "base64", "media_type": "image/jpeg", "data": png}
    assert imgs[1]["source"] == {"type": "url", "url": "https://example.com/a.png"}
    assert len(imgs) == 2
    assert turns[-1] == {"role": "user", "content": [{"type": "text", "text": "Continue."}]}


def test_transcript_keeps_commands_as_text():
    _, turns = build_transcript([
        {"role": "user", "content": "/context"},
        {"role": "assistant", "content": "/ok"},
        {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "text", "text": "/cost"}]},
    ])
    texts = [[b["text"] for b in t["content"]] for t in turns]
    assert texts == [["\n/context"], ["/ok"], ["hi", "\n/cost"]]


# ---------------------------------------------------------------------------
# CLI runs
# ---------------------------------------------------------------------------


async def test_single_turn_flags_and_env(env):
    p = make_pipe(env, effort="high")
    out = await ask(p, [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "hi"}])
    assert out == "echo: hi [ctx=1]"
    (call,) = env.calls()
    a = call["args"]
    for flag in ("--strict-mcp-config", "--disable-slash-commands", "--include-partial-messages", "--verbose"):
        assert flag in a
    assert a[a.index("--tools") + 1] == ""
    assert a[a.index("--setting-sources") + 1] == ""
    assert a[a.index("--max-turns") + 1] == "1"
    assert a[a.index("--permission-mode") + 1] == "dontAsk"
    assert a[a.index("--model") + 1] == "haiku"
    assert a[a.index("--effort") + 1] == "high"
    assert "--resume" not in a
    assert call["system"] == "Be terse."
    assert call["cwd"] == os.path.realpath(env.tmp / "state" / "cwd")
    e = call["env"]
    assert "ANTHROPIC_API_KEY" not in e  # refused even when listed in env_passthrough
    assert e["DISABLE_AUTOUPDATER"] == "1" and e["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] == "1"
    assert e["CLAUDE_CODE_DISABLE_ATTACHMENTS"] == "1"  # `@path` in a message stays text
    assert e["ENABLE_TOOL_SEARCH"] == "false" and e["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "32000"
    # the per-turn temp dir (system prompt) is gone
    assert os.listdir(env.tmp / "state" / "run") == []


async def test_reasoning_effort_from_body_overrides_valve(env):
    p = make_pipe(env, effort="low")
    await ask(p, [{"role": "user", "content": "hi"}], reasoning_effort="max")
    a = env.calls()[0]["args"]
    assert a[a.index("--effort") + 1] == "max"


async def test_multi_turn_replay(env):
    p = make_pipe(env, session_cache=False)
    msgs = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
        {"role": "assistant", "content": "d"},
        {"role": "user", "content": "e"},
    ]
    out = await ask(p, msgs)
    assert out == "echo: e [ctx=5]"
    frames = env.calls()[0]["frames"]
    assert [f["type"] for f in frames] == ["user", "assistant", "user", "assistant", "user"]
    assert [f.get("shouldQuery") for f in frames] == [False, None, False, None, None]
    assert session_files(env) == []  # caching off: nothing kept


async def test_resume_hit_sends_only_the_tail(env):
    p = make_pipe(env)
    statuses = []

    async def emit(e):
        statuses.append(e["data"]["description"])

    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "first"}]
    r1 = await ask(p, msgs, emitter=emit)
    msgs += [{"role": "assistant", "content": r1}, {"role": "user", "content": "second"}]
    r2 = await ask(p, msgs, emitter=emit)
    assert r2 == "echo: second [ctx=3]"
    c1, c2 = env.calls()
    a = c2["args"]
    assert a[a.index("--resume") + 1] == c1["args"][c1["args"].index("--session-id") + 1]
    assert "--fork-session" in a
    # resume point = the entry just before the first reply
    sess_file = glob.glob(str(env.home / ".claude/projects" / "*" / (a[a.index("--resume") + 1] + ".jsonl")))[0]
    entries = [json.loads(l) for l in open(sess_file)]
    reply_entry = [e for e in entries if e["type"] == "assistant"][0]
    assert a[a.index("--resume-session-at") + 1] == reply_entry["parentUuid"]
    assert [f["type"] for f in c2["frames"]] == ["assistant", "user"]
    assert c2["frames"][0]["message"]["content"][0]["text"] == r1
    # cache reads grow (fake reports 10 tokens per resumed entry)
    assert "(0 cached" in statuses[0] and "(20 cached" in statuses[1]

    msgs += [{"role": "assistant", "content": r2}, {"role": "user", "content": "third"}]
    r3 = await ask(p, msgs)
    assert r3 == "echo: third [ctx=5]"
    assert [f["type"] for f in env.calls()[2]["frames"]] == ["assistant", "user"]
    assert len(p.sessions) == 3


async def test_regenerate_reuses_same_session(env):
    p = make_pipe(env)
    msgs = [{"role": "user", "content": "first"}]
    r1 = await ask(p, msgs)
    msgs += [{"role": "assistant", "content": r1}, {"role": "user", "content": "second"}]
    await ask(p, msgs)
    await ask(p, msgs)  # regenerate
    c = env.calls()
    resumed = [x["args"][x["args"].index("--resume") + 1] for x in c[1:]]
    assert resumed[0] == resumed[1]


async def test_edited_reply_misses_cache(env):
    p = make_pipe(env)
    msgs = [{"role": "user", "content": "first"}]
    await ask(p, msgs)
    msgs += [{"role": "assistant", "content": "something else"}, {"role": "user", "content": "second"}]
    assert await ask(p, msgs) == "echo: second [ctx=3]"
    assert "--resume" not in env.calls()[1]["args"]


async def test_different_system_prompt_or_model_misses_cache(env):
    p = make_pipe(env)
    r1 = await ask(p, [{"role": "system", "content": "A"}, {"role": "user", "content": "q"}])
    tail = [{"role": "assistant", "content": r1}, {"role": "user", "content": "q2"}]
    await ask(p, [{"role": "system", "content": "B"}, {"role": "user", "content": "q"}, *tail])
    await ask(p, [{"role": "system", "content": "A"}, {"role": "user", "content": "q"}, *tail], model="subscription.opus")
    assert all("--resume" not in c["args"] for c in env.calls())


async def test_resume_refused_falls_back_to_replay(env):
    p = make_pipe(env)
    msgs = [{"role": "user", "content": "first"}]
    r1 = await ask(p, msgs)
    msgs += [{"role": "assistant", "content": r1}, {"role": "user", "content": "second"}]
    env.scenario("refuse_resume")
    out = await ask(p, msgs)
    assert out == "echo: second [ctx=3]"
    c = env.calls()
    assert "--resume" in c[1]["args"] and "--resume" not in c[2]["args"]
    assert [f["type"] for f in c[2]["frames"]] == ["user", "assistant", "user"]


async def test_images_reach_the_cli(env):
    p = make_pipe(env)
    png = base64.b64encode(b"\x89PNG").decode()
    out = await ask(p, [{"role": "user", "content": [
        {"type": "text", "text": "what is this"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}},
    ]}])
    assert out == "echo: what is this [ctx=1] [images=1]"
    block = env.calls()[0]["frames"][0]["message"]["content"][1]
    assert block == {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}}


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


async def test_rate_limit_message(env):
    p = make_pipe(env)
    env.scenario("rate_limit")
    out = await ask(p, [{"role": "user", "content": "hi"}])
    assert "usage limit reached" in out and "resets at" in out
    assert session_files(env) == []


async def test_auth_failed_message(env):
    p = make_pipe(env)
    env.scenario("auth_failed")
    assert "setup-token" in await ask(p, [{"role": "user", "content": "hi"}])


async def test_cli_missing(env):
    p = make_pipe(env, cli_path=str(env.tmp / "nope" / "claude"))
    assert "not found" in await ask(p, [{"role": "user", "content": "hi"}])


@pytest.mark.parametrize("scenario,needle", [
    ("signed_out", "signed out"),
    ("old_version", "too old"),
    ("api_key", "API key"),
])
async def test_preflight_failures(env, scenario, needle):
    p = make_pipe(env)
    env.scenario(scenario)
    out = await ask(p, [{"role": "user", "content": "hi"}])
    assert needle in out
    assert env.calls() == []  # never got to a model turn


async def test_crash_shows_stderr(env):
    p = make_pipe(env)
    await ask(p, [{"role": "user", "content": "warm up preflight"}])
    env.scenario("crash")
    out = await ask(p, [{"role": "user", "content": "hi"}])
    assert "exited unexpectedly" in out and "boom" in out


async def test_refuses_when_tools_enabled(env):
    p = make_pipe(env)
    env.scenario("tools")
    assert "Refusing to run" in await ask(p, [{"role": "user", "content": "hi"}])


async def test_idle_timeout_kills_process(env):
    p = make_pipe(env)
    p.valves.idle_timeout_s = 1
    env.scenario("hang")
    t = time.monotonic()
    out = await ask(p, [{"role": "user", "content": "hi"}])
    assert "no output" in out and time.monotonic() - t < 10
    pid = env.calls()[0]["pid"]
    assert not alive(pid)


async def test_cancel_mid_stream_kills_process(env):
    p = make_pipe(env)
    env.scenario("slow")
    gen = p.pipe({"model": "x.haiku", "messages": [{"role": "user", "content": "hi"}], "stream": True})
    got = [await gen.__anext__() for _ in range(3)]
    assert got == ["tick "] * 3
    await gen.aclose()
    pid = env.calls()[0]["pid"]
    for _ in range(50):
        if not alive(pid):
            break
        await asyncio.sleep(0.1)
    assert not alive(pid)
    assert session_files(env) == []
    assert os.listdir(env.tmp / "state" / "run") == []


async def test_concurrency_is_limited(env):
    p = make_pipe(env, max_concurrency=2)
    await ask(p, [{"role": "user", "content": "warm"}])  # preflight
    state = {"active": 0, "peak": 0, "runs": 0}
    orig = p.run_cli

    async def tracked(*a, **k):
        state["active"] += 1
        state["runs"] += 1
        state["peak"] = max(state["peak"], state["active"])
        try:
            async for ev in orig(*a, **k):
                yield ev
            await asyncio.sleep(0.2)
        finally:
            state["active"] -= 1

    p.run_cli = tracked
    outs = await asyncio.gather(*(ask(p, [{"role": "user", "content": f"q{i}"}]) for i in range(5)))
    assert outs == [f"echo: q{i} [ctx=1]" for i in range(5)]
    assert state["runs"] == 5 and state["peak"] == 2


# ---------------------------------------------------------------------------
# Session store & token mode
# ---------------------------------------------------------------------------


async def test_ttl_and_max_entries_delete_files(env):
    p = make_pipe(env)
    msgs = [{"role": "user", "content": "first"}]
    await ask(p, msgs)
    assert len(session_files(env)) == 1
    for s in p.sessions.items.values():
        s.last_used -= pipe_module.SESSION_TTL_S + 1
    p.sessions.prune()
    assert len(p.sessions) == 0 and session_files(env) == []

    p.sessions.max_entries = 2
    for i in range(4):
        await ask(p, [{"role": "user", "content": f"q{i}"}])
    assert len(p.sessions) == 2 and len(session_files(env)) == 2


async def test_session_sidecar_folder_deleted(env):
    p = make_pipe(env)
    env.scenario("fork_dir")
    await ask(p, [{"role": "user", "content": "first"}])
    (f,) = session_files(env)
    assert os.path.isdir(f[:-6])
    p.sessions.clear()
    assert not os.path.exists(f) and not os.path.exists(f[:-6])


async def test_token_mode_uses_private_config_dir(env):
    env.mp.setenv("CLAUDE_CODE_OAUTH_TOKEN", "tok-123")
    p = make_pipe(env)
    msgs = [{"role": "user", "content": "first"}]
    r1 = await ask(p, msgs)
    msgs += [{"role": "assistant", "content": r1}, {"role": "user", "content": "second"}]
    assert await ask(p, msgs) == "echo: second [ctx=3]"
    c1, c2 = env.calls()
    for c in (c1, c2):
        cfg = c["env"]["CLAUDE_CONFIG_DIR"]
        assert cfg.startswith(str(env.tmp / "state" / "run"))
        assert c["env"]["CLAUDE_CODE_OAUTH_TOKEN"] == "tok-123"
        assert not os.path.exists(cfg)  # removed after the turn
    assert c1["env"]["CLAUDE_CONFIG_DIR"] != c2["env"]["CLAUDE_CONFIG_DIR"]
    assert "--resume" in c2["args"]
    assert session_files(env) == []  # nothing in ~/.claude
    assert len(glob.glob(str(env.tmp / "state" / "projects" / "*" / "*.jsonl"))) == 2


async def test_sweep_removes_old_orphans(env):
    env.mp.setenv("CLAUDE_CODE_OAUTH_TOKEN", "tok")
    old = env.tmp / "state" / "projects" / "-x" / "old.jsonl"
    new = env.tmp / "state" / "projects" / "-x" / "new.jsonl"
    old.parent.mkdir(parents=True)
    old.write_text("{}")
    new.write_text("{}")
    past = time.time() - pipe_module.SESSION_TTL_S - 10
    os.utime(old, (past, past))
    p = make_pipe(env)
    await ask(p, [{"role": "user", "content": "hi"}])
    assert not old.exists() and new.exists()


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # a zombie still "exists"; check its state
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[1].split()[0] != "Z"
    except OSError:
        return False


async def test_task_cancellation_kills_process(env):
    """Open WebUI's Stop button cancels the asyncio task consuming the pipe."""
    p = make_pipe(env)
    env.scenario("slow")
    got = []

    async def consume():
        async for c in p.pipe({"model": "x.haiku", "messages": [{"role": "user", "content": "hi"}], "stream": True}):
            got.append(c)

    task = asyncio.create_task(consume())
    while len(got) < 3:
        await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    pid = env.calls()[0]["pid"]
    for _ in range(50):
        if not alive(pid):
            break
        await asyncio.sleep(0.1)
    assert not alive(pid)
    assert session_files(env) == []


@pytest.mark.parametrize("scenario,needle", [
    ("max_tokens", "output token limit"),
    ("refusal", "declined"),
])
async def test_stop_reasons_are_reported(env, scenario, needle):
    p = make_pipe(env)
    env.scenario(scenario)
    out = await ask(p, [{"role": "user", "content": "hi"}])
    assert out.startswith("echo: hi") and needle in out


async def test_old_cli_that_answers_history(env):
    p = make_pipe(env, session_cache=False)
    env.scenario("old_history")
    out = await ask(p, [
        {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"},
    ])
    assert "cannot load conversation history" in out


async def test_unreadable_version_does_not_block(env):
    p = make_pipe(env)
    env.scenario("garbage_version")
    assert await ask(p, [{"role": "user", "content": "hi"}]) == "echo: hi [ctx=1]"
    assert p.preflight_ok_at == 0  # not cached: checked again next time


async def test_secrets_are_redacted_from_errors(env):
    p = make_pipe(env)
    await ask(p, [{"role": "user", "content": "warm up preflight"}])
    env.scenario("leak")
    out = await ask(p, [{"role": "user", "content": "hi"}])
    assert "boom" in out and "sk-ant" not in out and "[redacted]" in out


# ---------------------------------------------------------------------------
# Thinking
# ---------------------------------------------------------------------------


def assistant_from_deltas(text, deltas):
    """The assistant message Open WebUI would store and send back: content, tool_calls and
    reasoning_details merged by index."""
    details, calls = {}, {}
    for d in deltas:
        for item in d.get("reasoning_details") or []:
            cur = details.setdefault(item["index"], {})
            for k, v in item.items():
                cur[k] = cur.get(k, "") + v if k == "text" else v
        for tc in d.get("tool_calls") or []:
            cur = calls.setdefault(tc["index"], {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
            cur["id"] = tc.get("id") or cur["id"]
            fn = tc.get("function") or {}
            cur["function"]["name"] = fn.get("name") or cur["function"]["name"]
            cur["function"]["arguments"] += fn.get("arguments") or ""
    m = {"role": "assistant", "content": text or None}
    if details:
        m["reasoning_details"] = list(details.values())
    if calls:
        m["tool_calls"] = [calls[k] for k in sorted(calls)]
    return m


async def test_thinking_streams_as_reasoning(env):
    p = make_pipe(env)
    env.scenario("thinking")
    text, deltas = await collect(p, [{"role": "user", "content": "hi"}])
    assert text == "echo: hi [ctx=1]"
    shown = "".join(d.get("reasoning_content", "") for d in deltas)
    assert shown == "Let me think."
    details = [x for d in deltas for x in d.get("reasoning_details", [])]
    assert {x["format"] for x in details} == {"anthropic-claude-v1"}
    assert len({x["index"] for x in details}) == 1  # one block, one stable index
    assert details[-1]["signature"].startswith("sig-")
    a = env.calls()[0]["args"]
    assert a[a.index("--thinking-display") + 1] == "summarized"
    # non-streaming (task) calls get the text only
    out = "".join([c async for c in p.pipe({"model": "x.haiku", "messages": [{"role": "user", "content": "hi"}], "stream": False})])
    assert out == "echo: hi [ctx=1]"


async def test_thinking_hidden_still_keeps_signature(env):
    p = make_pipe(env, show_thinking=False)
    env.scenario("thinking")
    text, deltas = await collect(p, [{"role": "user", "content": "hi"}])
    assert "--thinking-display" not in env.calls()[0]["args"]
    assert not any(d.get("reasoning_content") for d in deltas)
    (detail,) = [x for d in deltas for x in d.get("reasoning_details", [])]
    assert detail["signature"].startswith("sig-") and detail["data"]  # data: Open WebUI keeps it


async def test_unknown_thinking_flag_is_dropped(env):
    p = make_pipe(env)
    await ask(p, [{"role": "user", "content": "warm up"}])
    env.scenario("no_thinking_flag")
    assert await ask(p, [{"role": "user", "content": "hi"}]) == "echo: hi [ctx=1]"
    assert "--thinking-display" not in env.calls()[-1]["args"]
    await ask(p, [{"role": "user", "content": "again"}])
    assert len(env.calls()) == 3  # remembered: no second failed attempt


async def test_signed_thinking_is_resent_on_resume(env):
    p = make_pipe(env)
    env.scenario("thinking")
    msgs = [{"role": "user", "content": "first"}]
    text, deltas = await collect(p, msgs)
    msgs += [{"role": "assistant", "content": text}, {"role": "user", "content": "second"}]  # Open WebUI dropped it
    assert (await ask(p, msgs)).startswith("echo: second")
    held = env.calls()[1]["frames"][0]["message"]["content"]
    assert "--resume" in env.calls()[1]["args"]
    assert held[0]["type"] == "thinking" and held[0]["signature"].startswith("sig-")
    assert held[1] == {"type": "text", "text": text}


async def test_full_replay_rebuilds_thinking_from_reasoning_details(env):
    p = make_pipe(env, session_cache=False)
    env.scenario("thinking")
    msgs = [{"role": "user", "content": "first"}]
    text, deltas = await collect(p, msgs)
    msgs += [assistant_from_deltas(text, deltas), {"role": "user", "content": "second"}]
    await ask(p, msgs)
    replayed = env.calls()[1]["frames"][1]["message"]["content"]
    assert replayed[0]["type"] == "thinking" and replayed[0]["thinking"] == "Let me think."
    assert replayed[0]["signature"].startswith("sig-")


async def test_rejected_thinking_history_is_dropped(env):
    p = make_pipe(env, session_cache=False)
    env.scenario("thinking")
    msgs = [{"role": "user", "content": "first"}]
    text, deltas = await collect(p, msgs)
    msgs += [assistant_from_deltas(text, deltas), {"role": "user", "content": "second"}]
    env.scenario("reject_thinking")
    assert await ask(p, msgs) == "echo: second [ctx=3]"
    retry = env.calls()[-1]["frames"][1]["message"]["content"]
    assert all(b["type"] != "thinking" for b in retry)


# ---------------------------------------------------------------------------
# Native tools
# ---------------------------------------------------------------------------

TOOLS = [
    {"type": "function", "function": {"name": "search", "description": "Search the web.",
     "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}},
    {"type": "function", "function": {"name": "clock", "description": "Current time."}},
]


async def test_tools_are_listed_through_mcp(env):
    p = make_pipe(env)
    await ask(p, [{"role": "user", "content": "hi"}], tools=TOOLS)
    call = env.calls()[0]
    assert call["tools"] == ["mcp__owui__search", "mcp__owui__clock"]  # listed by the real inventory server
    assert "--strict-mcp-config" in call["args"] and "--mcp-config" in call["args"]
    server = call["mcp_config"]["mcpServers"]["owui"]
    assert server["command"] == sys.executable and server["args"][0] == "-I"


async def test_tools_ignored_without_native_mode_or_stream(env):
    p = make_pipe(env, native_tools=False)
    await ask(p, [{"role": "user", "content": "hi"}], tools=TOOLS)
    p2 = make_pipe(env)
    "".join([c async for c in p2.pipe({"model": "x.haiku", "messages": [{"role": "user", "content": "hi"}], "stream": False, "tools": TOOLS})])
    assert all("--mcp-config" not in c["args"] for c in env.calls())


async def test_tool_call_round_trip(env):
    p = make_pipe(env)
    env.scenario("tool,thinking")
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "weather in Paris?"}]
    text, deltas = await collect(p, msgs, tools=TOOLS)
    assert text == ""  # no error text: a tool stop is a normal end
    calls = [tc for d in deltas for tc in d.get("tool_calls", [])]
    assert calls[0]["function"]["name"] == "search" and calls[0]["id"].startswith("toolu_")
    assert "".join(tc["function"].get("arguments", "") for tc in calls) == '{"q": "weather in Paris?"}'
    assert len(p.sessions) == 1

    # Open WebUI runs the tool and calls again with the call and its result.
    assistant = assistant_from_deltas(text, deltas)
    msgs += [assistant, {"role": "tool", "tool_call_id": assistant["tool_calls"][0]["id"], "content": "Sunny, 24C"}]
    env.scenario("thinking")
    text2, _ = await collect(p, msgs, tools=TOOLS)
    assert text2 == "echo: tool results ['Sunny, 24C'] [ctx=3]"
    second = env.calls()[1]
    assert "--resume" in second["args"]
    held, results = (f["message"]["content"] for f in second["frames"])
    assert [b["type"] for b in held] == ["thinking", "tool_use"]  # exactly as the CLI produced it
    assert held[1]["name"] == "mcp__owui__search"
    assert results == [{"type": "tool_result", "tool_use_id": held[1]["id"], "content": [{"type": "text", "text": "Sunny, 24C"}]}]


async def test_tool_history_replays_in_full(env):
    p = make_pipe(env, session_cache=False)
    msgs = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "Let me look.", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "search", "arguments": '{"q": "x"}'}},
            {"id": "weird id!", "type": "function", "function": {"name": "clock", "arguments": ""}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "found"},
        {"role": "tool", "tool_call_id": "weird id!", "content": "noon"},
        {"role": "user", "content": [{"type": "text", "text": "Here are the images from the tool results above."}]},
    ]
    out = await ask(p, msgs, tools=TOOLS)
    assert out.startswith("echo: tool results ['found', 'noon']")
    frames = env.calls()[0]["frames"]
    assert [f["type"] for f in frames] == ["user", "assistant", "user"]
    uses = [b for b in frames[1]["message"]["content"] if b["type"] == "tool_use"]
    assert [(u["name"], u["input"]) for u in uses] == [("mcp__owui__search", {"q": "x"}), ("mcp__owui__clock", {})]
    assert uses[1]["id"] != "weird id!" and claude_safe(uses[1]["id"])
    results = frames[2]["message"]["content"]
    assert [b["type"] for b in results] == ["tool_result", "tool_result", "text"]
    assert results[1]["tool_use_id"] == uses[1]["id"]


async def test_changed_tool_list_starts_a_new_session(env):
    p = make_pipe(env)
    r1 = await ask(p, [{"role": "user", "content": "q"}], tools=TOOLS)
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": r1}, {"role": "user", "content": "q2"}]
    await ask(p, msgs, tools=TOOLS[:1])
    assert "--resume" not in env.calls()[1]["args"]
    await ask(p, msgs, tools=TOOLS)
    assert "--resume" in env.calls()[2]["args"]


def claude_safe(tool_use_id):
    import re
    return re.fullmatch(r"[A-Za-z0-9_-]{1,64}", tool_use_id) is not None
