# Mistral Vibe

Mistral Vibe (`--agent=vibe`) ends every MCP tool call after 60 seconds; see [Other notes](#other-notes). It reports no cost for Mistral's own models.

## Setup

Install the CLI with `curl -LsSf https://mistral.ai/vibe/install.sh | bash` or `uv tool install --python 3.14 mistral-vibe`; the [Mistral Vibe README](https://github.com/mistralai/mistral-vibe#readme) has the details. Then sign in once with `vibe --setup`, or set `MISTRAL_API_KEY`. Specular prints a warning when the CLI is older than the builds it has been used with; older builds still run.

The skills go to `~/.vibe/skills`, and the MCP servers are registered in `~/.vibe/config.toml` with `vibe mcp add`. Both follow `VIBE_HOME` when it is set. A skill in `~/.vibe/skills` wins over one with the same name in `~/.agents/skills`.

## Models and accounts

Specular's Vibe adapter also reads `VIBE_MODEL` and `VIBE_EFFORT`. `/model` in an interactive `vibe` session lists the models your account can use, for example `mistral-large-4-0`. Vibe calls the effort the thinking level, and which levels exist depends on the model. Vibe runs a model without a thinking level when it does not know the one you chose, and says so in the log.

## Sandbox

Vibe does not run in the sandbox. With `SPECULAR_SANDBOX=on`, Specular prints a warning and runs Vibe without it.

## Resource monitoring

Vibe reports the tokens of each launch, including its sub-agents. It reports a cost only for models with a price in your Vibe configuration, and Mistral's own models have none there, so the summary leaves their cost empty. When a resumed session uses a sub-agent again that an earlier launch started, Specular marks the usage as incomplete, because Vibe reports only that sub-agent's total.

Specular cannot read the Vibe account's usage, so it waits one hour after a rate limit.

## Other notes

Vibe ends an MCP tool call after 60 seconds, and no setting changes that. Model checking is not affected, because TLC keeps running between calls. A call to one of the servers that `specular setup` registers, such as a long trace debugging run, can reach the limit.

Vibe ignores the configuration, hooks and `AGENTS.md` of the analyzed repository unless you marked its directory as trusted in Vibe. Your own settings and MCP servers in `~/.vibe`, and the connectors of your Mistral account, apply to every run. If you turned off `enable_auto_approve`, Vibe cannot run the tools a phase needs.

Context compaction needs `vibe-acp` on your `PATH`; it is installed with `vibe`. Vibe does not report what the summary itself used, so Specular marks the usage of such a run as incomplete.
