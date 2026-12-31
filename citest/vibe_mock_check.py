"""Drive the real Vibe CLI through the Specular adapter against a local mock model. No account needed."""

import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODE = {"status": 200}
SEEN = []


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_GET(self):
        self.send_error(404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        SEEN.append(json.dumps(body.get("messages", "")))
        if MODE["status"] != 200:
            data = json.dumps({"error": {"message": "Rate limit exceeded", "type": "rate_limited"}}).encode()
            self.send_response(MODE["status"])
            kind = "application/json"
        else:
            base = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "mock"}
            first = {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "MOCK_OK"}, "finish_reason": None}]}
            last = {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14}}
            data = "".join(f"data: {json.dumps(c)}\n\n" for c in (first, last)).encode() + b"data: [DONE]\n\n"
            self.send_response(200)
            kind = "text/event-stream"
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
base = Path(tempfile.mkdtemp()).resolve()
home, work = base / "vibe home", base / "work"
home.mkdir()
work.mkdir()
(home / "config.toml").write_text(
    'active_model = "mock"\nenable_builtin_models = false\nenable_model_catalog = false\nenable_connectors = false\n'
    f'[[providers]]\nname = "p"\napi_base = "http://127.0.0.1:{server.server_port}/v1"\napi_key_env_var = "MOCK_KEY"\n'
    'api_style = "openai"\nbackend = "generic"\n[[models]]\nname = "mock"\nprovider = "p"\nalias = "mock"\n'
)
env = {**os.environ, "VIBE_HOME": str(home), "MOCK_KEY": "x", "VIBE_API_RETRY_MAX_ELAPSED_TIME": "3"}
log, state = base / "a.log", base / "state.json"


def turn(prompt):
    argv = [f"--prompt={prompt}", f"--log={log}", f"--resume-state={state}"]
    command = [str(ROOT / "scripts/launch/adapters/vibe.sh"), *argv]
    result = subprocess.run(command, cwd=work, env=env, capture_output=True, text=True, timeout=120)
    usage = json.loads(log.with_suffix(".usage.json").read_text())
    print(prompt, "rc", result.returncode, result.stderr.strip()[-300:], "|", log.read_text().strip()[-300:], "|", usage)
    return result.returncode, usage


print(subprocess.run(["vibe", "--version"], capture_output=True, text=True).stdout.strip(), sys.platform)
code, usage = turn("FIRST-PROMPT")
assert code == 0 and (base / "a.last-message.txt").read_text() == "MOCK_OK\n"
assert usage["usage"]["total_tokens"] == 14
session = json.loads(state.read_text())["session_id"]
code, usage = turn("SECOND-PROMPT")
assert code == 0 and usage["session_id"] == session
assert any("FIRST-PROMPT" in seen and "SECOND-PROMPT" in seen for seen in SEEN), "the resumed session lost its history"
sys.path.insert(0, str(ROOT / "src"))
receipt = base / "compact.json"
subprocess.run([sys.executable, "-m", "specular.native_compaction", str(state), str(receipt), ""],
               cwd=ROOT / "src", env=env, timeout=120, check=True)
print("compaction", receipt.read_text())
MODE["status"] = 429
assert turn("THIRD-PROMPT")[0] == 75, "a 429 must be reported as a rate limit"
print("PASS")
