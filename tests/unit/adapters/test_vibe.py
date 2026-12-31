"""Unit tests for the Mistral Vibe (vibe) adapter.

The stream fixtures under fixtures/vibe/ are recorded Mistral Vibe 3.2.10
`vibe -p --output streaming` output, with paths and session IDs replaced, ending
with the record the adapter makes from the export of the same run. Invocation
tests put a fake `vibe` first on PATH.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from specular import context_runner
from specular.adapters.utils.event_stream import parse_events, stream_events
from specular.adapters.utils.policy import POLICY_BLOCKED_RC
from specular.adapters.utils.transient import TRANSIENT_FAILURE_RC
from specular.adapters.utils.usage import UsageTotals, accumulate_usage
from specular.context_control import CONFIRMATION_YIELD_RC

REPO_ROOT = Path(__file__).resolve().parents[3]
ADAPTER_SH = REPO_ROOT / "scripts/launch/adapters/vibe.sh"
FIXTURES = Path(__file__).parents[1] / "fixtures/vibe"
RATE_LIMIT_RC = 75
SESSION = "01a2c000-0000-7000-8000-000000000001"


def _lines(name: str) -> list[bytes]:
    return [line.encode() + b"\n" for line in (FIXTURES / name).read_text(encoding="utf-8").splitlines()]


def _message(text: str, outcome: str = "committed") -> dict[str, Any]:
    content = [{"type": "text", "text": text}]
    return {
        "type": "message",
        "role": "assistant",
        "sessionId": SESSION,
        "content": content,
        "outcome": {"type": outcome},
    }


def _effect(state: dict[str, Any], *, tool: str = "file_system.bash", **detail: Any) -> dict[str, Any]:
    detail = {"toolName": tool, "kind": "shell", "input": {"command": "make"}, **detail}
    return {"type": "effect", "sessionId": SESSION, "toolCallId": "t", "detail": detail, "state": state}


def _export(outcome: str = "finished", **fields: Any) -> dict[str, Any]:
    return {"type": "run_export", "sessionId": SESSION, "outcome": outcome, **fields}


def _stream(tmp_path: Path, *records: dict[str, Any]) -> Any:
    lines = [json.dumps(record).encode() + b"\n" for record in records]
    return stream_events("vibe", tmp_path / "a.jsonl", tmp_path / "a.log", lines)


# ── Event stream ────────────────────────────────────────────────────────────


def test_recorded_tool_stream_renders_log_usage_and_session(tmp_path: Path) -> None:
    activity, log = tmp_path / "agent.activity.jsonl", tmp_path / "agent.log"
    status = stream_events("vibe", activity, log, _lines("tools.jsonl"))

    assert status.successful_terminal is True
    assert status.terminal_error is None and status.structured_error is None
    assert status.session_id == SESSION
    assert log.read_text(encoding="utf-8").splitlines() == [
        "I'll read a.txt and run the ls command first, then write b.txt.",
        "reading /work/a.txt",
        "running ls /nonexistent_dir",
        "adapter tool error: file_system.bash: failed",
        'Now writing b.txt with "done".',
        "editing /work/b.txt",
        "FIN",
    ]
    assert status.usage["session_id"] == SESSION
    # The cached tokens are part of Vibe's input count. Its catalog has no prices, so the cost is unknown.
    assert status.usage["total_cost_usd"] is None
    assert status.usage["usage"] == {
        "input_tokens": 26811 - 17408,
        "cached_input_tokens": 17408,
        "cache_write_input_tokens": 0,
        "output_tokens": 248,
        "reasoning_output_tokens": 0,
        "total_tokens": 27059,
    }
    assert UsageTotals.from_payload(status.usage).as_usage() == status.usage["usage"]

    # The prompt and the output of tool calls stay out of the activity sidecar.
    text = activity.read_text(encoding="utf-8")
    assert "Read a.txt, run the shell command" not in text
    records = [json.loads(line) for line in text.splitlines()]
    assert not any({"output", "outputText"} & set(r["state"]) for r in records if r["type"] == "effect")
    assert records[-1]["type"] == "run_export"


def test_concise_progress_shows_messages_and_tools() -> None:
    assert parse_events("vibe", [line.decode() for line in _lines("tools.jsonl")])[-3:] == [
        'Now writing b.txt with "done".',
        "editing /work/b.txt",
        "FIN",
    ]


def test_resumed_stream_counts_the_subagent_it_started(tmp_path: Path) -> None:
    log = tmp_path / "a.log"
    status = stream_events("vibe", tmp_path / "a.jsonl", log, _lines("resume.jsonl"))
    assert status.successful_terminal and status.session_id == SESSION
    lines = log.read_text(encoding="utf-8").splitlines()
    assert any(line.startswith("spawning subagent: ") for line in lines)
    assert "waiting for background work" in lines
    assert not any("search" in line.lower() for line in lines)  # Vibe's own tool lookup
    export = json.loads(_lines("resume.jsonl")[-1])
    (child,) = export["subagents"]
    usage = status.usage["usage"]
    assert isinstance(usage, dict)
    assert usage["total_tokens"] == export["usage"]["total_tokens"] + child["usage"]["total_tokens"]
    assert "usage_complete" not in status.usage


@pytest.mark.parametrize(
    ("state", "line"),
    [
        ({"status": "failed", "error": {"message": "File not found"}}, "adapter tool error: file_system.bash: File not found"),
        ({"status": "cancelled", "reason": "client interrupt"}, "adapter tool error: file_system.bash: client interrupt"),
        ({"status": "skipped", "reason": ""}, "adapter tool error: file_system.bash: skipped"),
        ({"status": "completed", "display": {"success": True}}, None),
    ],
)  # fmt: skip
def test_tool_outcomes(tmp_path: Path, state: dict[str, Any], line: str | None) -> None:
    _stream(tmp_path, _effect(state), _export())
    assert (tmp_path / "a.log").read_text().splitlines() == ["running make", *([line] if line else [])]


def test_a_discarded_message_is_not_part_of_the_answer(tmp_path: Path) -> None:
    status = _stream(tmp_path, _message("VERDICT: REAL", "discarded"), _message("VERDICT: MASKED"), _export())
    assert status.successful_terminal
    assert (tmp_path / "a.last-message.txt").read_text() == "VERDICT: MASKED\n"
    assert "VERDICT: REAL" in (tmp_path / "a.log").read_text()


def test_mcp_tools_and_notices_are_logged(tmp_path: Path) -> None:
    mcp = _effect({"status": "completed"}, tool="mcp_specular_tlc.wait_tlc", kind="tool", input={"task_ids": ["t"]})
    compaction = {"type": "checkpoint", "kind": "compaction", "message": "Context compacted"}
    notice = {"type": "notice", "level": "warning", "message": "A hook failed"}
    _stream(tmp_path, mcp, compaction, notice, _export())
    assert (tmp_path / "a.log").read_text().splitlines() == [
        "using mcp_specular_tlc.wait_tlc",
        "Context compacted",
        "adapter warning: A hook failed",
    ]


def test_agent_text_is_never_classified_as_a_failure(tmp_path: Path) -> None:
    status = _stream(tmp_path, _message("The test expects a 429 rate limit"), _export())
    assert status.successful_terminal and status.rate_limit_error is None and status.transient_error is None


def test_stream_without_an_export_is_an_error(tmp_path: Path) -> None:
    status = stream_events("vibe", tmp_path / "a.jsonl", tmp_path / "a.log", _lines("tools.jsonl")[:-1])
    assert status.successful_terminal is False
    assert status.terminal_error == "Vibe left no run export"


# ── Usage ───────────────────────────────────────────────────────────────────


def _usage(tokens: int, cost: float | None = 0.0, **fields: Any) -> dict[str, Any]:
    usage = {"input_tokens": tokens, "output_tokens": 0, "cached_input_tokens": 0, "total_tokens": tokens}
    return {"usage": usage, "cost_usd": cost, **fields}


def _totals(*records: dict[str, Any]) -> UsageTotals:
    totals = UsageTotals()
    for record in records:
        accumulate_usage("vibe", record, totals)
    return totals


def _spawn(child: str) -> dict[str, Any]:
    return _effect({"status": "completed"}, tool="agents.spawn", kind="subagent", childSessionId=child)


def test_only_subagents_of_this_launch_are_counted() -> None:
    children = [
        _usage(20, session_id="new", parent_session_id=SESSION, steps=1),
        _usage(3, session_id="nested", parent_session_id="new", steps=1),
        _usage(500, session_id="earlier", parent_session_id=SESSION, steps=None),
    ]
    totals = _totals(_spawn("new"), _export(**_usage(100), subagents=children))
    assert totals.input_tokens == 123
    assert "usage_complete" not in totals.as_payload("vibe")

    # Used again, the earlier one has new usage that its lifetime total does not separate.
    children[-1]["steps"] = 2
    totals = _totals(_spawn("new"), _export(**_usage(100), subagents=children))
    assert totals.input_tokens == 123
    assert totals.as_payload("vibe")["usage_complete"] is False


@pytest.mark.parametrize(
    ("cost", "child_cost", "expected"), [(0.5, 0.25, 0.75), (0.5, 0.0, None), (0.0, 0.0, None), (None, 0.1, None)]
)
def test_cost_is_known_only_when_every_part_is_priced(
    cost: float | None, child_cost: float, expected: float | None
) -> None:
    child = _usage(1, child_cost, session_id="c", parent_session_id=SESSION, steps=1)
    assert _totals(_spawn("c"), _export(**_usage(1, cost), subagents=[child])).total_cost_usd == expected


# ── Adapter invocation (fake vibe) ──────────────────────────────────────────


def _fake_cli(bin_dir: Path, body: str, *, name: str = "vibe", version: str = "vibe 3.2.10") -> None:
    """Install a fake CLI; it answers `--version` and otherwise runs ``body``."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    fake = bin_dir / name
    fake.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        f"if sys.argv[1:] == ['--version']:\n    print({version!r}); raise SystemExit(0)\n"
        "def export(**fields):\n"
        "    path = os.path.join(sys.argv[sys.argv.index('--output-dir') + 1], 'export.json')\n"
        "    json.dump({'config': {'secret': 'user-config'}, **fields}, open(path, 'w'))\n"
        f"{body}\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _recording_cli(bin_dir: Path, capture: Path, *, session: str = SESSION, text: str = "DONE_OK") -> None:
    """A fake that records argv/stdin/env and succeeds like Vibe."""
    message = {**_message(text), "sessionId": session}
    _fake_cli(
        bin_dir,
        f"""
json.dump({{
    "argv": sys.argv[1:],
    "stdin": sys.stdin.read(),
    "env": {{k: v for k, v in os.environ.items() if k.startswith(("VIBE_", "MISTRAL_"))}},
}}, open({str(capture)!r}, "w"))
print(json.dumps({message!r}))
export(outcome="finished", error=None, session_id={session!r},
    usage={{"input_tokens": 10, "output_tokens": 2, "cached_input_tokens": 4, "total_tokens": 12}}, cost_usd=0.5)
""",
    )


def _env(tmp_path: Path, bin_dir: Path, **extra: str) -> dict[str, str]:
    dropped = ("VIBE_", "MISTRAL_", "SPECULAR_TLC_TOOL_", "SPECULAR_CONTEXT_", "SPECULAR_PHASE", "SPECULAR_SANDBOX")
    env = {key: value for key, value in os.environ.items() if not key.startswith(dropped)}
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["HOME"] = str(tmp_path / "home")
    env.update(extra)
    return env


def _run(argv: list[str], env: dict[str, str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(ADAPTER_SH), *argv], env=env, cwd=cwd, capture_output=True, text=True, check=False)


def test_invocation_rules_resume_and_usage(tmp_path: Path) -> None:
    bin_dir, capture = tmp_path / "bin", tmp_path / "capture.json"
    _recording_cli(bin_dir, capture)
    rules = tmp_path / "rules.md"
    rules.write_text("NEVER SKIP CHECKS", encoding="utf-8")
    temporary = tmp_path / "tmp"
    temporary.mkdir()
    env = _env(tmp_path, bin_dir, VIBE_MODEL="mistral-large-4-0", VIBE_EFFORT="high", TMPDIR=str(temporary))
    log, state = tmp_path / "phase.log", tmp_path / "resume.json"
    common = [f"--system-prompt-file={rules}", f"--log={log}", f"--resume-state={state}"]

    first = _run(["--prompt=Check invariant", *common], env, tmp_path)
    assert first.returncode == 0, first.stderr
    recorded = json.loads(capture.read_text())
    argv = recorded["argv"]
    assert argv[:4] == ["-p", "--output", "streaming", "--auto-approve"]
    assert argv[argv.index("--model") + 1] == "mistral-large-4-0"
    assert argv[argv.index("--thinking") + 1] == "high"
    # The analyzed repository's own Vibe configuration stays untrusted, and Vibe keeps its system prompt.
    assert not {"--trust", "--resume", "--continue", "-c", "--system-prompt-file"} & set(argv)
    assert not any("Check invariant" in arg for arg in argv)  # the prompt travels on stdin only
    assert recorded["stdin"] == "NEVER SKIP CHECKS\n\n---\n\nCheck invariant"
    assert recorded["env"] == {
        "VIBE_HEADLESS_KEEP_PROCESSES": "false",
        "VIBE_EXPERIMENTAL_SHARED_APP_SERVER": "false",
    }
    assert log.read_text().strip() == "DONE_OK"
    assert json.loads(state.read_text())["session_id"] == SESSION
    usage = json.loads(log.with_suffix(".usage.json").read_text())
    assert usage["agent"] == "vibe" and usage["session_id"] == SESSION and usage["total_cost_usd"] == 0.5
    assert usage["usage"]["input_tokens"] == 6 and usage["usage"]["total_tokens"] == 12

    # A resume continues the exact session. Vibe refuses --model and --thinking there.
    second = _run(["--prompt=NEVER SKIP CHECKS\n\nContinue", *common], env, tmp_path)
    assert second.returncode == 0, second.stderr
    recorded = json.loads(capture.read_text())
    argv = recorded["argv"]
    assert argv[argv.index("--resume") + 1] == SESSION
    assert "--model" not in argv and "--thinking" not in argv
    assert recorded["stdin"].count("NEVER SKIP CHECKS") == 1
    assert not list(temporary.iterdir())  # the export and the staged prompt are removed


def test_run_servers_reach_vibe_through_the_environment(tmp_path: Path) -> None:
    bin_dir, capture = tmp_path / "bin", tmp_path / "capture.json"
    _recording_cli(bin_dir, capture)

    def config(name: str) -> str:
        entry = {"command": "python3", "args": ["s.py"], "env": {"RUN": "r"}, "timeout": 5, "tools": ["*"]}
        return json.dumps({"mcpServers": {name: entry}})

    run = {
        "SPECULAR_TLC_TOOL_JSON": config("specular_tlc"),
        "SPECULAR_CONTEXT_MCP_JSON": config("specular_context"),
        "VIBE_MCP_SERVERS": json.dumps([{"name": "mine", "transport": "stdio", "command": "x"}]),
    }

    def servers(phase: str, **extra: str) -> list[dict[str, Any]]:
        env = _env(tmp_path, bin_dir, SPECULAR_PHASE=phase, **{**run, **extra})
        result = _run(["--prompt=x", f"--log={tmp_path / 'p.log'}"], env, tmp_path)
        assert result.returncode == 0, result.stderr
        listed = json.loads(json.loads(capture.read_text())["env"]["VIBE_MCP_SERVERS"])
        assert isinstance(listed, list)
        return listed

    mine, tlc, context = servers("main")
    assert mine["name"] == "mine"
    assert tlc == {
        "name": "specular_tlc",
        "transport": "stdio",
        "command": "python3",
        "args": ["s.py"],
        "env": {"RUN": "r", "SPECULAR_TLC_TOOL_WAIT_LIMIT": "45"},  # below Vibe's 60 s limit for a call
    }
    assert context["name"] == "specular_context" and context["env"] == {"RUN": "r"}
    assert [server["name"] for server in servers("repair")] == ["mine", "specular_tlc"]
    assert [server["name"] for server in servers("repair", VIBE_MCP_SERVERS="{bad")] == ["specular_tlc"]


@pytest.mark.parametrize("phase", ["main", "incremental"])
def test_compaction_resumes_the_same_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str) -> None:
    bin_dir = tmp_path / "bin"
    _fake_cli(
        bin_dir,
        """
import subprocess
prompt = sys.stdin.read()
if "--resume" in sys.argv:
    assert sys.argv[sys.argv.index("--resume") + 1] == "original"
    assert "handoff.md" in prompt and "completed" in prompt
    text = "DONE"
else:
    response = subprocess.check_output([os.environ["SPECULAR_CONTEXT_PYTHON"],
        os.environ["SPECULAR_ROOT"] + "/tools/context_control/request.py", "handoff.md"])
    text = json.loads(response)["instruction"].split("exactly: ")[-1]
print(json.dumps({"type": "message", "role": "assistant", "sessionId": "original",
    "content": [{"type": "text", "text": text}]}))
export(outcome="finished", session_id="original",
    usage={"input_tokens": 5, "output_tokens": 0, "cached_input_tokens": 0, "total_tokens": 5}, cost_usd=0.0)
""",
    )
    _fake_cli(
        bin_dir,
        """
for line in sys.stdin:
    msg = json.loads(line)
    result = {}
    if msg["method"] == "initialize":
        result = {"agentCapabilities": {"loadSession": True}}
    else:
        assert msg["params"]["sessionId"] == "original"
    if msg["method"] == "session/prompt":
        update = {"sessionUpdate": "tool_call_update", "status": "completed", "title": "Compacted conversation history"}
        print(json.dumps({"method": "session/update", "params": {"sessionId": "original", "update": update}}))
    print(json.dumps({"id": msg["id"], "result": result}), flush=True)
""",
        name="vibe-acp",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("SPECULAR_PHASE", phase)
    monkeypatch.setenv("SPECULAR_ROOT", str(REPO_ROOT))
    monkeypatch.setenv("SPECULAR_WORK_DIR", str(tmp_path))
    monkeypatch.delenv("SPECULAR_SANDBOX", raising=False)
    (tmp_path / "handoff.md").write_text("Next: validate the model.")
    args = ["--prompt=Start", f"--log={tmp_path / 'agent.log'}", f"--resume-state={tmp_path / 'resume.json'}"]
    assert context_runner.run(ADAPTER_SH, args) == (CONFIRMATION_YIELD_RC if phase == "main" else 0)
    assert (tmp_path / "agent.log").read_text().strip() == "DONE"
    usage = json.loads((tmp_path / "agent.usage.json").read_text())
    # The compaction's own usage is unknown, so the total is not shown as complete.
    assert usage["session_id"] == "original" and usage["usage_complete"] is False
    assert usage["observed_usage"]["total_tokens"] == 10


def _state(tmp_path: Path, **fields: str) -> Path:
    state = tmp_path / "resume.json"
    payload = {"version": 1, "adapter": "vibe", "session_id": SESSION, "cwd": os.path.realpath(tmp_path)}
    state.write_text(json.dumps({**payload, "model": "", "effort": "", **fields}))
    return state


def test_resume_into_a_different_session_fails(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    _recording_cli(bin_dir, tmp_path / "capture.json", session="other")
    state = _state(tmp_path)
    argv = ["--prompt=continue", f"--log={tmp_path / 'p.log'}", f"--resume-state={state}"]
    result = _run(argv, _env(tmp_path, bin_dir), tmp_path)
    assert result.returncode == 79
    assert "changed session ID" in result.stderr
    assert json.loads(state.read_text())["session_id"] == SESSION


@pytest.mark.parametrize(
    ("field", "value"), [("adapter", "agy"), ("model", "other"), ("effort", "low"), ("cwd", "/elsewhere")]
)
def test_mismatched_resume_state_is_rejected_before_launch(tmp_path: Path, field: str, value: str) -> None:
    bin_dir, capture = tmp_path / "bin", tmp_path / "capture.json"
    _recording_cli(bin_dir, capture)
    state = _state(tmp_path, **{field: value})
    argv = ["--prompt=x", f"--log={tmp_path / 'p.log'}", f"--resume-state={state}"]
    result = _run(argv, _env(tmp_path, bin_dir), tmp_path)
    assert result.returncode == 1
    assert result.stderr.startswith("vibe adapter:")
    assert not capture.exists()  # Vibe was never started


def test_model_and_effort_options_override_the_environment(tmp_path: Path) -> None:
    bin_dir, capture = tmp_path / "bin", tmp_path / "capture.json"
    _recording_cli(bin_dir, capture)
    env = _env(tmp_path, bin_dir, VIBE_MODEL="env-model", VIBE_EFFORT="env-effort")
    log = tmp_path / "p.log"

    assert _run(["--prompt=x", "--model=cli-model", "--effort=low", f"--log={log}"], env, tmp_path).returncode == 0
    argv = json.loads(capture.read_text())["argv"]
    assert argv[argv.index("--model") + 1] == "cli-model" and argv[argv.index("--thinking") + 1] == "low"

    # An explicit empty value clears the environment fallback.
    assert _run(["--prompt=x", "--model=", "--effort=", f"--log={log}"], env, tmp_path).returncode == 0
    argv = json.loads(capture.read_text())["argv"]
    assert "--model" not in argv and "--thinking" not in argv


def test_a_prompt_larger_than_an_argument_list_arrives_whole(tmp_path: Path) -> None:
    bin_dir, capture = tmp_path / "bin", tmp_path / "capture.json"
    _recording_cli(bin_dir, capture)
    prompt = tmp_path / "prompt.md"
    prompt.write_text("large prompt\n" * 300_000, encoding="utf-8")
    result = _run([f"--prompt-file={prompt}", f"--log={tmp_path / 'p.log'}"], _env(tmp_path, bin_dir), tmp_path)
    assert result.returncode == 0, result.stderr
    assert json.loads(capture.read_text())["stdin"] == prompt.read_text()


def test_options_help_and_errors(tmp_path: Path) -> None:
    env = _env(tmp_path, tmp_path / "bin")
    shown = _run(["--help"], env, tmp_path)
    assert shown.returncode == 0 and "Adapter: vibe" in shown.stdout and "vibe --setup" in shown.stdout
    for argv, message in (
        (["--prompt=x"], "--log is required"),
        (["--prompt=x", f"--log={tmp_path / 'l'}", "--bogus"], "unknown option: --bogus"),
        (["--prompt-file=/nonexistent", f"--log={tmp_path / 'l'}"], "prompt file not found"),
    ):
        result = _run(argv, env, tmp_path)
        assert result.returncode == 1 and result.stderr.startswith("vibe adapter:"), (argv, result.stderr)
        assert message in result.stderr


def test_missing_cli_is_reported(tmp_path: Path) -> None:
    log = tmp_path / "p.log"
    env = _env(tmp_path, tmp_path / "empty-bin")
    env["PATH"] = str(tmp_path / "empty-bin")
    command = [sys.executable, str(REPO_ROOT / "src/specular/adapters/vibe.py"), "--prompt=x", f"--log={log}"]
    result = subprocess.run(command, env=env, cwd=tmp_path, capture_output=True, text=True, check=False)
    assert result.returncode == 127
    assert "failed to launch vibe" in log.read_text()
    assert json.loads(log.with_suffix(".usage.json").read_text())["agent"] == "vibe"


def test_older_cli_version_warns(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    _fake_cli(bin_dir, 'sys.stdin.read(); export(outcome="finished")', version="vibe 3.1.0")
    result = _run(["--prompt=x", f"--log={tmp_path / 'p.log'}"], _env(tmp_path, bin_dir), tmp_path)
    assert result.returncode == 0, result.stderr
    assert "older than the oldest tested version 3.2.10" in result.stderr


def test_the_users_key_and_configuration_are_never_written_to_logs(tmp_path: Path) -> None:
    bin_dir, capture = tmp_path / "bin", tmp_path / "capture.json"
    _recording_cli(bin_dir, capture)
    secret, activity, log = "s3cr3t" * 6, tmp_path / "p.activity.jsonl", tmp_path / "p.log"
    env = _env(tmp_path, bin_dir, MISTRAL_API_KEY=secret, SPECULAR_ACTIVITY_LOG=str(activity))
    assert _run(["--prompt=x", f"--log={log}"], env, tmp_path).returncode == 0
    recorded = json.loads(capture.read_text())
    assert recorded["env"]["MISTRAL_API_KEY"] == secret  # passed to Vibe via env only
    assert secret not in " ".join(recorded["argv"])
    for path in (log, log.with_suffix(".usage.json"), activity):
        assert secret not in path.read_text() and "user-config" not in path.read_text()


# ── Failure classification ──────────────────────────────────────────────────

_URL = "for url 'https://api.mistral.ai/v1/chat/completions'"


@pytest.mark.parametrize(
    ("outcome", "exit_code", "message", "code", "expected_rc"),
    [
        # Recorded from Vibe 3.2.10 against a provider that returned each status.
        ("infrastructure_failure", 2, f"Client error '429 Too Many Requests' {_URL}", "rate_limit", RATE_LIMIT_RC),
        ("infrastructure_failure", 2, "API error occurred: Status 429. Body: {}", "rate_limit", RATE_LIMIT_RC),
        ("infrastructure_failure", 2, "You have reached your usage limit", "model_billing_denied", RATE_LIMIT_RC),
        ("infrastructure_failure", 2, f"Server error '502 Bad Gateway' {_URL}", "backend_error", TRANSIENT_FAILURE_RC),
        ("infrastructure_failure", 2, "API error occurred: Status 500. Body: {}", "backend_error", TRANSIENT_FAILURE_RC),
        ("infrastructure_failure", 2, "All connection attempts failed", "backend_error", TRANSIENT_FAILURE_RC),
        ("config_error", 1, "The model provider refused this request: Request blocked by content policy",
         "invalid_api_key", POLICY_BLOCKED_RC),
        ("config_error", 1, "Invalid API key (from env var MISTRAL_API_KEY).", "invalid_api_key", 1),
        ("usage_error", 1, "Unknown model: nope-1.", None, 1),
        ("usage_error", 1, "Session not found: 1111", None, 1),
        # A request the provider rejects fails the same way again.
        ("infrastructure_failure", 2, f"Client error '422 Unprocessable Entity' {_URL}", "backend_error", 2),
        ("infrastructure_failure", 2, "API error occurred: Status 422. Body: {}", "backend_error", 2),
        ("refusal", 3, None, None, POLICY_BLOCKED_RC),
        ("terminated", 3, None, None, 3),
    ],
)  # fmt: skip
def test_failed_runs_are_classified(
    tmp_path: Path, outcome: str, exit_code: int, message: str | None, code: str | None, expected_rc: int
) -> None:
    bin_dir, log = tmp_path / "bin", tmp_path / "p.log"
    error = None if message is None else {"message": message, "code": code}
    printed = f"Error: {message}" if message else f"Stopped: {outcome}"
    _fake_cli(
        bin_dir,
        f"sys.stdin.read()\nprint({printed!r}, file=sys.stderr)\n"
        f"export(outcome={outcome!r}, error={error!r}, session_id=None)\nraise SystemExit({exit_code})",
    )
    result = _run(["--prompt=x", f"--log={log}"], _env(tmp_path, bin_dir), tmp_path)
    assert result.returncode == expected_rc, result.stderr
    assert (message or outcome) in log.read_text()
    if expected_rc == exit_code:
        assert f"vibe adapter: CLI exited with status {exit_code}: " in result.stderr
        assert (message or f"run ended with outcome '{outcome}'") in result.stderr


@pytest.mark.parametrize("content", [None, "{half", "[]"])
def test_a_run_without_a_readable_export_fails(tmp_path: Path, content: str | None) -> None:
    bin_dir = tmp_path / "bin"
    write = "" if content is None else f"export()\nopen(path(), 'w').write({content!r})"
    path = "path = lambda: os.path.join(sys.argv[sys.argv.index('--output-dir') + 1], 'export.json')\n"
    _fake_cli(bin_dir, f"sys.stdin.read()\n{path}{write}")
    result = _run(["--prompt=x", f"--log={tmp_path / 'p.log'}"], _env(tmp_path, bin_dir), tmp_path)
    assert result.returncode == 1
    assert "Vibe left no run export" in result.stderr
