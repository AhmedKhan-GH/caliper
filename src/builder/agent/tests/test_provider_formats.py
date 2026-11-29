"""Wire-format verification for every provider preset in presets.json, offline and at zero cost.

Checks all seven presets (anthropic, openai, gemini, openrouter, ollama, lmstudio,
custom) against the fake OpenAI/Ollama server, the stubbed Anthropic transport,
and an in-process httpx2.MockTransport backed by FakeOpenAI's wire encoder.
No real network connection is opened, no real API key is used, and the
CALIPER_AGENT_OFFLINE=1 socket guard remains active throughout.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx2
import pytest
from openai import AsyncOpenAI
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.profiles.openai import OpenAIModelProfile
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider

from conftest import COMMAND_TABLE, FAKE_KEY, AgentProcess, message, message_text, read_requests, text, tool_use
from fake_openai import HYBRID_27B_INFO, FakeOpenAI
from test_probe import CLAUDE_MODELS, _claude_caps, run_probe_cli

from caliper.agent.keyguard import Secret
from caliper.agent.presets import PRESETS, choose
from caliper.agent.probe import ProbeResult, _list_openai_models, _probe_tools, _probe_vision, probe_claude
from caliper.agent.stub_transport import StubTransport
from caliper.agent.tools import derive_tools, load_command_table
from caliper.agent.toolset import CaliperToolset

FAKE_OPENAI_KEY = "sk-proj-TESTONLY-openai-0123456789abcdef"
FAKE_GEMINI_KEY = "AIzaSyTESTONLY0123456789abcdefghijklmnop"
FAKE_OPENROUTER_KEY = "sk-or-v1-" + "0123456789abcdef" * 4
FAKE_CUSTOM_KEY = "sk-custom-TESTONLY-0123456789abcdef"


class _OpenAIMockTransport(httpx2.AsyncBaseTransport):
    """Routes AsyncOpenAI requests for hosted presets into FakeOpenAI's wire logic in memory."""

    def __init__(self, *, expected_host: str, expected_prefix: str, require_key: str | None = None,
                 models: list[dict] | None = None, replies: list[dict] | None = None,
                 refuse_strict: bool = False, refuse_max_completion_tokens: bool = False,
                 reasoning: str | None = None) -> None:
        self.expected_host = expected_host
        self.expected_prefix = expected_prefix.rstrip("/")
        self.require_key = require_key
        self.models = models if models is not None else []
        self.replies = list(replies or [])
        self.refuse_strict = refuse_strict
        self.refuse_max_completion_tokens = refuse_max_completion_tokens
        self.reasoning = reasoning
        self.seen: list[dict[str, Any]] = []
        # Reuse FakeOpenAI's reply/refusal/SSE helpers without binding any port.
        self._encoder = FakeOpenAI.__new__(FakeOpenAI)
        self._encoder.replies = self.replies
        self._encoder.refuse_tools = False
        self._encoder.refuse_images = False
        self._encoder.tool_mode = "call"
        self._encoder.vision_mode = "see"
        self._encoder.refuse_strict = refuse_strict
        self._encoder.refuse_max_completion_tokens = refuse_max_completion_tokens
        self._encoder.args_style = "split"
        self._encoder.reasoning = reasoning
        self._encoder.responder = None
        import threading
        self._encoder._lock = threading.Lock()

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        raw = await request.aread()
        body = json.loads(raw) if raw else None
        auth = request.headers.get("authorization")
        self.seen.append({
            "method": request.method,
            "host": request.url.host,
            "path": request.url.path,
            "url": str(request.url),
            "auth_scheme": auth.split(" ", 1)[0] if auth else None,
            "auth_matched": auth == f"Bearer {self.require_key}" if self.require_key else None,
            "content_type": request.headers.get("content-type"),
            "body": body,
        })
        if request.url.host != self.expected_host:
            return httpx2.Response(400, json={"error": {"message": f"unexpected host {request.url.host}"}},
                                   request=request)
        if self.require_key and auth != f"Bearer {self.require_key}":
            return httpx2.Response(401, json={"error": {"message": "Incorrect API key provided.",
                                                        "type": "invalid_request_error"}}, request=request)
        if request.method == "GET" and request.url.path == f"{self.expected_prefix}/models":
            return httpx2.Response(200, json={"object": "list",
                                              "data": [{"object": "model", "owned_by": "provider", **m}
                                                       for m in self.models]}, request=request)
        if request.method == "POST" and request.url.path == f"{self.expected_prefix}/chat/completions":
            err = self._encoder.refusal(body)
            if err is not None:
                return httpx2.Response(400, json={"error": {"message": err, "type": "invalid_request_error"}},
                                       request=request)
            reply = self._encoder.reply(body)
            lines = [b"data: " + json.dumps(chunk).encode() + b"\n\n"
                     for chunk in self._encoder.chunks(reply, body.get("model", ""))]
            lines.append(b"data: [DONE]\n\n")
            return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                                   content=b"".join(lines), request=request)
        return httpx2.Response(404, json={"error": {"message": f"unexpected path {request.url.path}"}},
                               request=request)


def test_every_preset_id_is_covered():
    assert set(PRESETS) == {"anthropic", "openai", "gemini", "openrouter", "ollama", "lmstudio", "custom"}


def test_anthropic_preset_native_request_headers_and_models_probe(run_agent, caliper):
    steps = [
        message(tool_use("toolu_1", "catalog_list", {"kind": "table"}), stop="tool_use"),
        message(text("Checked.")),
    ]
    agent, record = run_agent(steps, route="anthropic", extra_args=["--preset", "anthropic", "--model", "claude-haiku-5-5",
                                                                     "--effort", "low"])
    sid = agent.start_session()
    response, updates = agent.prompt(sid, "List tables")
    assert response["result"]["stopReason"] == "end_turn"
    assert message_text(updates) == "Checked."
    reqs = read_requests(record)
    assert len(reqs) == 2
    first = reqs[0]
    assert first["host"] == "api.anthropic.com"
    assert first["path"] == "/v1/messages"
    assert first["has_credential"] is True
    assert first["headers"].get("anthropic-version")
    assert "compact-2026-01-12" in first["headers"].get("anthropic-beta", "")
    assert first["body"]["model"] == "claude-haiku-5-5"
    assert first["body"]["output_config"] == {"effort": "low"}
    assert first["body"]["stream"] is True

    # Probe reads GET /v1/models and GET /v1/models/<id> without spending message tokens.
    models = [dict(CLAUDE_MODELS[0], capabilities=_claude_caps(True))]
    stub = StubTransport({"steps": [], "models": models})
    res = asyncio.run(probe_claude("claude-haiku-5-5", Secret(FAKE_KEY), transport=stub))
    assert res.tools.value is True and res.vision.value is True and res.context_length.value == 1000000
    assert [(r["method"], r["path"]) for r in stub.requests] == [
        ("GET", "/v1/models"), ("GET", "/v1/models/claude-haiku-5-5")]


@pytest.mark.parametrize("preset_id,host,prefix,model_id,key,extra_flags,expected_context", [
    ("openai", "api.openai.com", "/v1", "gpt-4.1-mini", FAKE_OPENAI_KEY, {}, None),
    ("gemini", "generativelanguage.googleapis.com", "/v1beta/openai", "models/gemini-2.5-flash",
     FAKE_GEMINI_KEY, {"refuse_strict": True, "refuse_max_completion_tokens": True}, None),
    ("openrouter", "openrouter.ai", "/api/v1", "anthropic/claude-sonnet-4",
     FAKE_OPENROUTER_KEY, {"reasoning": "reasoning"}, 200000),
])
def test_hosted_openai_compatible_presets_wire_format_and_probe(
        preset_id, host, prefix, model_id, key, extra_flags, expected_context):
    choice = choose(preset_id, None, None)
    assert choice.api == "openai-compatible"
    assert choice.warnings() == []

    # 1. Verify probe list + tool + vision wire paths, auth header, and quirk adaptation.
    model_entry = {"id": model_id, **({"context_length": expected_context} if expected_context else {})}
    probe_transport = _OpenAIMockTransport(
        expected_host=host, expected_prefix=prefix, require_key=key,
        models=[model_entry], **extra_flags)

    async def run_probe_steps():
        client = AsyncOpenAI(base_url=choice.base_url, api_key=key, max_retries=0,
                             http_client=httpx2.AsyncClient(transport=probe_transport, trust_env=False))
        try:
            res = ProbeResult("openai-compatible", choice.base_url, model_id)
            entry = await _list_openai_models(client, res)
            await _probe_tools(client, res)
            await _probe_vision(client, res, "blue")
            return res, entry
        finally:
            await client.close()

    res, entry = asyncio.run(run_probe_steps())
    assert res.models == [model_id]
    assert res.tools.value is True and res.vision.value is True
    assert all(r["host"] == host and r["auth_scheme"] == "Bearer" and r["auth_matched"] for r in probe_transport.seen)
    assert probe_transport.seen[0]["method"] == "GET" and probe_transport.seen[0]["path"] == f"{prefix}/models"
    assert all(r["path"] == f"{prefix}/chat/completions" for r in probe_transport.seen[1:])
    if extra_flags.get("refuse_strict"):
        assert res.quirks["strict"] is False
    if extra_flags.get("refuse_max_completion_tokens"):
        assert res.quirks["max_tokens_field"] == "max_tokens"
    if extra_flags.get("reasoning"):
        assert res.quirks["reasoning_field"] == extra_flags["reasoning"]
    if expected_context is not None:
        assert entry["context_length"] == expected_context

    # 2. Verify Pydantic AI OpenAIChatModel + CaliperToolset tool-call round-trip and SSE response format.
    tools = derive_tools(load_command_table(COMMAND_TABLE))
    chat_transport = _OpenAIMockTransport(
        expected_host=host, expected_prefix=prefix, require_key=key,
        replies=[
            {"tool_calls": [{"id": "call_fmt_1", "name": "catalog_list", "arguments": '{"kind": "table"}'}]},
            {"text": "Verified.", "thought": "Checking." if extra_flags.get("reasoning") else None},
        ],
        **extra_flags)

    async def run_chat():
        client = AsyncOpenAI(base_url=choice.base_url, api_key=key, max_retries=0,
                             http_client=httpx2.AsyncClient(transport=chat_transport, trust_env=False))
        try:
            profile = OpenAIModelProfile(supports_image_input=True, supports_tools=True)
            if res.quirks.get("strict") is False:
                profile["openai_supports_strict_tool_definition"] = False
            if res.quirks.get("max_tokens_field") == "max_tokens":
                profile["openai_chat_supports_max_completion_tokens"] = False
            provider = OpenAICompatibleProvider("caliper-openai-compatible", openai_client=client, profile=profile)
            agent = Agent(model=OpenAIChatModel(model_id, provider=provider), instructions="Be brief.",
                          toolsets=[CaliperToolset(tools)])

            class Runner:
                async def run_tool(self, spec, args, call_id):
                    assert spec.command.name == "catalog.list" and args == {"kind": "table"}
                    return '{"entries": [{"id": "table:metrics"}]}'

            class Deps:
                strict = res.quirks.get("strict", True)
                runner = Runner()

            async with agent.iter("List tables", deps=Deps(), model_settings={"max_tokens": 512}) as run:
                async for node in run:
                    if Agent.is_model_request_node(node):
                        async with node.stream(run.ctx) as stream:
                            async for _ in stream:
                                pass
            return run.result.output
        finally:
            await client.close()

    assert asyncio.run(run_chat()) == "Verified."
    assert len(chat_transport.seen) == 2
    req, second = chat_transport.seen
    assert req["method"] == "POST" and req["host"] == host and req["path"] == f"{prefix}/chat/completions"
    assert req["auth_scheme"] == "Bearer" and req["auth_matched"] is True
    body = req["body"]
    assert body["model"] == model_id and body["stream"] is True
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    if res.quirks.get("max_tokens_field") == "max_tokens":
        assert body.get("max_tokens") == 512 and "max_completion_tokens" not in body
    else:
        assert body.get("max_completion_tokens") == 512
    # Second request sends assistant tool_calls and matching role="tool" result.
    second_roles = [m["role"] for m in second["body"]["messages"]]
    assert second_roles == ["system", "user", "assistant", "tool"]
    assert second["body"]["messages"][2]["tool_calls"][0]["id"] == "call_fmt_1"
    assert second["body"]["messages"][3]["tool_call_id"] == "call_fmt_1"
    assert "table:metrics" in second["body"]["messages"][3]["content"]
    # OpenAI strict-mode invariant: every strict tool closes objects and lists all properties in required.
    for t in body["tools"]:
        fn = t["function"]
        if fn.get("strict"):
            params = fn["parameters"]
            assert params.get("additionalProperties") is False
            assert set(params.get("required") or []) == set((params.get("properties") or {}).keys())

    # 3. Verify 401 key rejection is classified as probe.key_rejected without leaking the key.
    bad_key = key + "-wrong"
    bad_transport = _OpenAIMockTransport(expected_host=host, expected_prefix=prefix, require_key=key,
                                         models=[model_entry])

    async def run_bad_key():
        client = AsyncOpenAI(base_url=choice.base_url, api_key=bad_key, max_retries=0,
                             http_client=httpx2.AsyncClient(transport=bad_transport, trust_env=False))
        try:
            r = ProbeResult("openai-compatible", choice.base_url, model_id)
            await _probe_tools(client, r)
            return r
        finally:
            await client.close()

    rejected = asyncio.run(run_bad_key())
    assert rejected.tools.value is None
    assert {e["code"] for e in rejected.errors} == {"probe.key_rejected"}
    assert bad_key not in json.dumps(rejected.as_dict())


@pytest.mark.parametrize("preset_id,model_id", [
    ("openai", "gpt-4.1-mini"),
    ("gemini", "gemini-2.5-flash"),
    ("openrouter", "anthropic/claude-sonnet-4"),
])
def test_hosted_presets_are_refused_offline_with_zero_network(caliper, preset_id, model_id):
    agent = AgentProcess(script=None, api_file=caliper.api_file, key=None,
                         extra_args=["--preset", preset_id, "--model", model_id])
    try:
        init, _ = agent.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        meta = init["result"]["_meta"]["caliper"]["provider"]
        assert meta["preset"] == preset_id and meta["loopback"] is False
        res, _ = agent.request("session/new", {"cwd": "/tmp/caliper-test-workspace", "mcpServers": []})
        assert res["error"]["data"]["code"] == "agent.offline"
    finally:
        agent.close()


def test_local_and_custom_presets_against_fake_loopback_servers(caliper):
    # 1. Ollama preset: /api/chat native path, num_ctx & keep_alive, /v1/models & /api/show, no auth key.
    ollama = FakeOpenAI([{"text": "Ollama ok."}], models=[{"id": "qwen-local"}], show=HYBRID_27B_INFO)
    try:
        code, doc, err = run_probe_cli("--preset", "ollama", "--base-url", ollama.base_url,
                                       "--model", "qwen-local", "--no-vision-probe")
        assert code == 0, err
        assert doc["preset"] == "ollama" and doc["capabilities"]["tools"]["value"] is True
        assert "/api/chat" in ollama.paths and "/api/show" in ollama.paths and "/v1/models" in ollama.paths
        agent = AgentProcess(script=None, api_file=caliper.api_file, key=None,
                             extra_args=["--preset", "ollama", "--base-url", ollama.base_url,
                                         "--model", "qwen-local", "--tools", "catalog.list"])
        try:
            sid = agent.start_session()
            rep, updates = agent.prompt(sid, "Hi")
            assert rep["result"]["stopReason"] == "end_turn" and message_text(updates) == "Ollama ok."
            assert ollama.native_requests[-1]["keep_alive"] == "60s"
        finally:
            agent.close()
    finally:
        ollama.close()

    # 2. LM Studio preset: /v1/chat/completions + /api/v0/models/<id>, no key required.
    lms = FakeOpenAI([{"text": "LM Studio ok."}], models=[{"id": "lms-local"}], lmstudio=32768)
    try:
        code, doc, err = run_probe_cli("--preset", "lmstudio", "--base-url", lms.base_url,
                                       "--model", "lms-local", "--no-vision-probe")
        assert code == 0, err
        assert doc["preset"] == "lmstudio" and doc["capabilities"]["context_length"]["value"] == 32768
        assert "/v1/chat/completions" in lms.paths and "/api/v0/models/lms-local" in lms.paths
    finally:
        lms.close()

    # 3. Custom preset: works with optional CALIPER_MODEL_API_KEY and sends Bearer auth.
    custom = FakeOpenAI([{"text": "Custom ok."}], models=[{"id": "custom-model"}], require_key=FAKE_CUSTOM_KEY)
    try:
        code, doc, err = run_probe_cli("--preset", "custom", "--base-url", custom.base_url,
                                       "--model", "custom-model", "--no-vision-probe",
                                       env_extra={"CALIPER_MODEL_API_KEY": FAKE_CUSTOM_KEY,
                                                  "OPENAI_API_KEY": "sk-must-not-be-used-0123456789"})
        assert code == 0, err
        assert doc["preset"] == "custom" and doc["capabilities"]["tools"]["value"] is True
        assert all(h["authorization"] == f"Bearer {FAKE_CUSTOM_KEY}" for h in custom.headers)
        assert FAKE_CUSTOM_KEY not in json.dumps(doc) and FAKE_CUSTOM_KEY not in err
    finally:
        custom.close()
