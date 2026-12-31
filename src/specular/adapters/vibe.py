"""Adapter: vibe (Mistral Vibe CLI).

Options:
  --prompt=...          Task prompt (mutually exclusive with --prompt-file)
  --prompt-file=FILE    Read prompt from file (mutually exclusive with --prompt)
  --max-turns=N         Accepted for launcher compatibility; ignored
  --claude-alias=NAME   Accepted for launcher compatibility; ignored
  --effort=LEVEL        Vibe thinking level, e.g. low, medium, high; the levels
                        depend on the model (default: VIBE_EFFORT)
  --model=NAME          Vibe model alias, e.g. mistral-large-4-0; `/model` in
                        `vibe` lists them (default: VIBE_MODEL)
  --log=FILE            Log file path (required)
  --resume-state=PATH   Persist/resume the exact native Vibe session
  --system-prompt-file=FILE
                        Prepend FILE to the prompt if not already included
  --background          Accepted; caller handles backgrounding
  --help                Show this help

Authenticate first with `vibe --setup` or set MISTRAL_API_KEY.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

if __package__:
    from .utils.json_cli import AdapterArgumentError, AdapterOptions, parse_options, run_json_cli
    from .utils.resume import ResumeStateError, read_session_id
else:
    from utils.json_cli import (  # type: ignore[import-not-found, no-redef]
        AdapterArgumentError,
        AdapterOptions,
        parse_options,
        run_json_cli,
    )
    from utils.resume import ResumeStateError, read_session_id  # type: ignore[import-not-found, no-redef]

HELP = __doc__
# Oldest Vibe build this adapter has been tested with. Older builds are still
# attempted; the adapter only warns.
MIN_TESTED_VERSION = "3.2.10"
_VERSION_RE = re.compile(r"^\s*vibe\s+(\d+)\.(\d+)\.(\d+)\b")


def _warn_if_untested_version(executable: str) -> None:
    try:
        result = subprocess.run([executable, "--version"], capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return  # a missing/hung CLI is reported by the real launch
    match = _VERSION_RE.match(result.stdout)
    minimum = _VERSION_RE.match(f"vibe {MIN_TESTED_VERSION}")
    if match is None or minimum is None:
        return
    if tuple(map(int, match.groups())) < tuple(map(int, minimum.groups())):
        print(
            f"vibe adapter: Mistral Vibe {result.stdout.strip()} is older than the oldest tested version "
            f"{MIN_TESTED_VERSION}; continuing",
            file=sys.stderr,
        )


def _stage_prompt(options: AdapterOptions) -> AdapterOptions:
    """Prepend the pinned rules to the prompt.

    Vibe's own --system-prompt-file replaces its built-in instructions instead
    of adding to them, and AGENTS.md belongs to the analyzed workspace.
    """
    if options.system_prompt_file is None:
        return options
    system_text = options.system_prompt_file.read_text(encoding="utf-8", errors="replace").strip()
    prompt_text = options.prompt_path.read_text(encoding="utf-8", errors="replace")
    if not system_text or system_text in prompt_text:
        return options
    fd, raw_path = tempfile.mkstemp(prefix="specular-vibe-stdin-", suffix=".txt", text=True)
    staged = Path(raw_path)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(f"{system_text}\n\n---\n\n{prompt_text}")
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    return replace(options, prompt_path=staged, temporary_prompt=True)


# The TLC task tools and context tools exist only for one run. Vibe reads any
# setting from a VIBE_* variable and merges mcp_servers by name with the user's
# own, so the run's servers reach it without touching a configuration file.
# server name -> Specular's per-run MCP JSON variable
_MCP_SOURCES = {"specular_tlc": "SPECULAR_TLC_TOOL_JSON", "specular_context": "SPECULAR_CONTEXT_MCP_JSON"}
# Context-control phases (specular.context_control.CONTEXT_CONTROL_PHASES) get the context tools.
_CONTEXT_PHASES = {"incremental", "main"}
# Vibe cancels an MCP tool call after a fixed 60 s, whatever the server's
# tool_timeout_sec; keep each wait_tlc below it.
TLC_WAIT_LIMIT_SECONDS = 45


def _run_servers(env: dict[str, str]) -> list[dict[str, object]]:
    """The Specular MCP server entries this run gets, from Specular's per-run JSON."""
    servers: list[dict[str, object]] = []
    for server, source in _MCP_SOURCES.items():
        if server == "specular_context" and env.get("SPECULAR_PHASE") not in _CONTEXT_PHASES:
            continue
        try:
            source_entry = json.loads(env.get(source) or "null")["mcpServers"][server]
            entry = {key: source_entry[key] for key in ("command", "args", "env") if key in source_entry}
        except (ValueError, KeyError, TypeError):
            continue
        if server == "specular_tlc":
            server_env = entry.get("env")
            entry["env"] = {
                **(server_env if isinstance(server_env, dict) else {}),
                "SPECULAR_TLC_TOOL_WAIT_LIMIT": str(TLC_WAIT_LIMIT_SECONDS),
            }
        servers.append({"name": server, "transport": "stdio", **entry})
    return servers


def _configure(env: dict[str, str]) -> None:
    """Set the Vibe settings this launch needs, in its environment only."""
    servers = _run_servers(env)
    if servers:
        try:
            configured = json.loads(env.get("VIBE_MCP_SERVERS") or "[]")
        except ValueError:
            configured = []  # Vibe ignores an unparseable value too
        own = configured if isinstance(configured, list) else []
        env["VIBE_MCP_SERVERS"] = json.dumps([*own, *servers])
    # By default a successful headless run leaves its background processes running.
    env["VIBE_HEADLESS_KEEP_PROCESSES"] = "false"
    # An opt-in experiment runs sessions in one server process that outlives the
    # launch. Specular stops an agent by stopping the processes it started.
    env["VIBE_EXPERIMENTAL_SHARED_APP_SERVER"] = "false"


def _export_location(env: dict[str, str]) -> str | None:
    """The run's TLC tool directory when it exists, else the system temporary directory.

    Specular stops an interrupted agent with SIGKILL after a short grace period,
    before the adapter can remove the export, which then stays inside the run.
    """
    config = env.get("SPECULAR_TLC_TOOL_CONFIG", "")
    if config and Path(config).parent.is_dir():
        return str(Path(config).parent)
    return None


_EXPORT_FIELDS = ("outcome", "stop_reason", "error", "usage", "cost_usd", "steps", "subagents", "vibe_version")


def _run_export(directory: Path) -> dict[str, object] | None:
    """The record that ends the stream, from the export Vibe writes on every exit.

    Vibe's stream carries only the conversation. How the run ended, and what it
    used, are in the export alone. Its copy of the user's configuration is left out.
    """
    try:
        export = json.loads((directory / "export.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None  # the stream then ends without a terminal record, which is a failure
    if not isinstance(export, dict):
        return None
    fields = {key: export[key] for key in _EXPORT_FIELDS if export.get(key) is not None}
    return {"type": "run_export", "sessionId": export.get("session_id"), **fields}


def main(argv: list[str]) -> int:
    if len(argv) == 1 and argv[0] in {"--help", "-h"}:
        print(HELP)
        return 0
    try:
        options = parse_options(
            argv,
            adapter_name="vibe",
            model_env="VIBE_MODEL",
            effort_env="VIBE_EFFORT",
        )
    except AdapterArgumentError as exc:
        print(exc, file=sys.stderr)
        return 1

    try:
        session_id = read_session_id(
            options.resume_state,
            adapter="vibe",
            cwd=os.getcwd(),
            model=options.model,
            effort=options.effort,
        )
    except ResumeStateError as exc:
        options.cleanup()
        print(f"vibe adapter: {exc}", file=sys.stderr)
        return 1

    executable = "vibe"
    _warn_if_untested_version(executable)

    # -p without a value: headless, with the prompt on stdin.
    # --auto-approve: there is nobody to approve a tool call.
    # No --trust: without it Vibe ignores the configuration, hooks and AGENTS.md
    # that the analyzed repository ships, unless the user trusted the directory.
    command = [executable, "-p", "--output", "streaming", "--auto-approve"]
    if session_id is not None:
        # The exact session ID captured from this logical turn; never --continue.
        # Vibe refuses an unknown ID. It also refuses --model and --thinking here:
        # the session keeps those it started with, which the resume state has checked.
        command += ["--resume", session_id]
    else:
        if options.model:
            command += ["--model", options.model]
        if options.effort:
            command += ["--thinking", options.effort]

    child_env = os.environ.copy()
    _configure(child_env)
    try:
        stream_options = _stage_prompt(options)
    except OSError as exc:
        options.cleanup()
        print(f"vibe adapter: failed to stage prompt: {exc}", file=sys.stderr)
        return 1
    export_dir: Path | None = None
    try:
        export_dir = Path(tempfile.mkdtemp(prefix="vibe-export-", dir=_export_location(child_env)))
        directory = export_dir
        command += ["--output-dir", str(directory)]
        return run_json_cli(
            "vibe", command, stream_options, child_env=child_env, final_record=lambda: _run_export(directory)
        )
    finally:
        options.cleanup()
        stream_options.cleanup()
        if export_dir is not None:
            shutil.rmtree(export_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
