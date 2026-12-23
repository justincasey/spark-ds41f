"""Offline tests for the site model toggle (stock <-> DERISKED) and its profiles."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/site/switch_model.sh"


class ProfileConfigTests(unittest.TestCase):
    def test_stock_and_derisked_profiles_resolve_cleanly(self):
        sys.path.insert(0, str(ROOT))
        from scripts import recipe

        base = json.loads((ROOT / "config/cluster.json").read_text())
        self.assertEqual(base["model"], "v41-flash-1214")
        self.assertNotIn("v41-flash-1017", base["models"])
        self.assertEqual(
            base["models"]["v41-flash-1214-derisked"]["snapshot"],
            "DeepSeek-V4.1-Flash-1214-DERISKED-FP8",
        )
        resolved = recipe.overlay(
            json.loads((ROOT / "config/cluster-derisked.json").read_text()),
            recipe.resolve(base, "tp4-switched"),
        )
        self.assertEqual(resolved["model"], "v41-flash-1214-derisked")
        self.assertEqual(resolved["serve_args"][0], "/hub/DeepSeek-V4.1-Flash-1214-DERISKED-FP8")
        names = resolved["serve_args"][resolved["serve_args"].index("--served-model-name") + 1:]
        names_cut = []
        for name in names:
            if name.startswith("--"):
                break
            names_cut.append(name)
        self.assertEqual(names_cut, ["deepseek-v4.1-flash"])
        for feature in ("glp", "lite", "lora", "ultra"):
            self.assertNotIn(feature, resolved)
        self.assertNotIn("kv_offload", resolved)
        self.assertNotIn("--kv-transfer-config", resolved["serve_args"])


class MockVLLM(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _json(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
            return
        if self.path == "/v1/models":
            self._json({"object": "list", "data": [{
                "id": "deepseek-v4.1-flash",
                "root": f"/hub/{self.server.root}",
                "max_model_len": 1048576,
            }]})
            return
        self.send_error(404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        request = json.loads(self.rfile.read(length) or b"{}")
        if request.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
                             b"data: [DONE]\n\n")
            return
        if request.get("tools"):
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris"})},
            }]}
            self._json({"choices": [{"message": message, "finish_reason": "stop"}]})
            return
        content = request["messages"][0]["content"]
        if "alpha " in content:
            self._json({"choices": [{"message": {"role": "assistant", "content": "x"},
                                     "finish_reason": "length"}],
                        "usage": {"prompt_tokens": content.count("alpha ") + 10}})
            return
        self._json({"choices": [{"message": {"role": "assistant", "content": "42"},
                                 "finish_reason": "stop"}]})


class MockServerMixin:
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), MockVLLM)
        cls.server.root = "DeepSeek-V4.1-Flash-1214"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()


class SwitchScriptTests(MockServerMixin, unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.root = base / "repo"
        (self.root / "config").mkdir(parents=True)
        (self.root / "config/site.json").write_text(json.dumps({"shape": "tp4-switched"}))
        for name in ("cluster.json", "cluster-derisked.json"):
            (self.root / "config" / name).write_text((ROOT / "config" / name).read_text())
        self.logdir = base / "run"
        self.logdir.mkdir()
        self.server.root = "DeepSeek-V4.1-Flash-1214"

    def bash(self, body: str, check: bool = True, extra_env: dict | None = None):
        env = dict(os.environ)
        env.update({
            "REPO": str(ROOT),
            "TEST_ROOT": str(self.root),
            "LOG_DIR": str(self.logdir),
            "PORT": str(self.port),
            "PREFILL_PROBE_TOKENS": "4",
            "SKIP_IDLE_CHECK": "1",
        })
        if extra_env:
            env.update(extra_env)
        script = f"""
set -euo pipefail
source "$REPO/scripts/site/switch_model.sh"
ROOT="$TEST_ROOT"
HOLD="$LOG_DIR/hold.json"
HOLDER=justin
LOG_ROOT="$LOG_DIR/logs"
CONFIG=config/cluster.json
API="http://127.0.0.1:$PORT"
SERVED_MODEL=deepseek-v4.1-flash
CONTAINER=spark-ds41f

profile_read() {{
  case "$1" in
    config/cluster.json)
      printf 'spark-ds41f\\tspark-ds41f:1221\\thttp://127.0.0.1:%s\\t%s/models\\tDeepSeek-V4.1-Flash-1214\\t%s/models/DeepSeek-V4.1-Flash-1214\\tdeepseek-v4.1-flash\\t1048576\\t/hub/DeepSeek-V4.1-Flash-1214\\n' "$PORT" "$TEST_ROOT" "$TEST_ROOT" ;;
    config/cluster-derisked.json)
      printf 'spark-ds41f\\tspark-ds41f:1221\\thttp://127.0.0.1:%s\\t%s/models\\tDeepSeek-V4.1-Flash-1214-DERISKED-FP8\\t%s/models/DeepSeek-V4.1-Flash-1214-DERISKED-FP8\\tdeepseek-v4.1-flash\\t1048576\\t/hub/DeepSeek-V4.1-Flash-1214-DERISKED-FP8\\n' "$PORT" "$TEST_ROOT" "$TEST_ROOT" ;;
  esac
}}
node_rows() {{ printf '0\\thead\\t1\\n1\\tn1\\t0\\n2\\tn2\\t0\\n3\\tn3\\t0\\n'; }}
shape_sizing() {{ echo 1048576; }}
git() {{
  case "$*" in
    *"rev-parse --abbrev-ref HEAD"*) echo site-1221 ;;
    *"rev-parse HEAD"*) echo deadbeef ;;
    *"rev-parse origin/site-1221"*) echo deadbeef ;;
    *"status --porcelain"*) echo "" ;;
    *"ls-files"*) return 0 ;;
    *) return 0 ;;
  esac
}}
spark() {{
  printf 'CONFIG=%s spark %s\\n' "$CONFIG" "$*" >> "$LOG_DIR/commands.log"
  case "$*" in
    doctor*--live*) echo "WARN: 192.168.1.121: same warning"; return 0 ;;
    doctor*) return 0 ;;
    render*) echo "docker run /hub/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 --served-model-name deepseek-v4.1-flash --host 0.0.0.0" ;;
    status) printf '192.168.1.121\\tspark-ds41f|spark-ds41f:1221|Up 1h\\n192.168.1.122\\tspark-ds41f|spark-ds41f:1221|Up 1h\\n192.168.1.123\\tspark-ds41f|spark-ds41f:1221|Up 1h\\n192.168.1.18\\tspark-ds41f|spark-ds41f:1221|Up 1h\\n' ;;
    *) return 0 ;;
  esac
}}
docker() {{
  case "$*" in
    *"image inspect"*"{{.Id}}"*) echo "sha256:sim" ;;
    *) return 1 ;;
  esac
}}
ssh_node() {{
  local node=$1; shift
  local cmd="$*"
  case "$cmd" in
    *"python3 -"*) cat >/dev/null 2>&1 || true; echo '{{"config":true,"index":true,"bad_index":null,"shards":48,"dangling":[],"absent":[],"incomplete":[]}}' ;;
    *"Config.Labels"*) echo "${{LIVE_PROFILE:-config/cluster.json}}" ;;
    *"Config.Cmd"*) echo '["vllm","serve","/hub/DeepSeek-V4.1-Flash-1214"]' ;;
    *"docker inspect"*) echo "running 0 false sha256:sim" ;;
    *"ls -1 "*engram*)
      local rank=0
      case "$node" in n1) rank=1 ;; n2) rank=2 ;; n3) rank=3 ;; esac
      echo "engram-layer1-tp4-rank${{rank}}-0123456789abcdef.packed"
      echo "engram-layer14-tp4-rank${{rank}}-0123456789abcdef.packed" ;;
    *"docker logs"*) echo "" ;;
    *"/proc/meminfo"*|*"nvidia-smi"*) echo "1.50 0.00 60,30,2400" ;;
    *) echo "" ;;
  esac
}}
{body}
"""
        return subprocess.run(["bash", "-c", script], env=env, text=True,
                              capture_output=True, check=check)

    def probes(self) -> list[list[str]]:
        path = self.logdir / "probes.log"
        if not path.exists():
            return []
        return [line.split("\t") for line in path.read_text().splitlines() if line]

    def test_status_reports_active_profile(self):
        result = self.bash("status_command")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("active profile: config/cluster.json (stock)", result.stdout)

    def test_use_command_logs_switches_and_releases_hold(self):
        result = self.bash("""
verify_mode() { echo "VERIFY:$1" >> "$LOG_DIR/verify.log"; return 0; }
use_command derisked --apply
""")
        self.assertEqual(result.returncode, 0, result.stderr)
        latest = (self.logdir / "logs/latest").resolve()
        self.assertTrue((latest / "state").read_text().strip().endswith("OK"))
        self.assertIn("VERIFY:config/cluster-derisked.json", (latest / "verify.log").read_text())
        self.assertFalse((self.logdir / "hold.json").exists())
        commands = (latest / "commands.log").read_text()
        self.assertIn("CONFIG=config/cluster.json spark cluster stop --apply", commands)
        self.assertIn("CONFIG=config/cluster-derisked.json spark cluster sync --apply", commands)
        self.assertIn("CONFIG=config/cluster-derisked.json spark cluster start --replace --apply", commands)

    def test_preflight_derisked_passes_with_staged_weights(self):
        result = self.bash("preflight_command derisked")
        self.assertEqual(result.returncode, 0, result.stderr)
        statuses = {row[2]: row[1] for row in self.probes()}
        for name in ("node-0", "node-1", "node-2", "node-3", "doctor-config",
                     "kv-offload-config", "live-before", "api", "preflight"):
            self.assertEqual(statuses.get(name), "PASS", name)

    def test_switch_all_enters_derisked_profile_and_verifies(self):
        self.server.root = "DeepSeek-V4.1-Flash-1214-DERISKED-FP8"
        result = self.bash("""
CURRENT_PROFILE=config/cluster.json
CURRENT_MODE=stock
CURRENT_DIR=DeepSeek-V4.1-Flash-1214
CURRENT_IMAGE=spark-ds41f:1221
CURRENT_SERVED=deepseek-v4.1-flash
CURRENT_API="http://127.0.0.1:$PORT"
TARGET_PROFILE=config/cluster-derisked.json
TARGET_MODE=derisked
TARGET_DIR=DeepSeek-V4.1-Flash-1214-DERISKED-FP8
TARGET_IMAGE=spark-ds41f:1221
TARGET_SERVED=deepseek-v4.1-flash
TARGET_API="http://127.0.0.1:$PORT"
API="$TARGET_API"; SERVED_MODEL="$TARGET_SERVED"
CONFIG="$TARGET_PROFILE"
CONTAINER=spark-ds41f
NODE_NAMES=(head n1 n2 n3); NODE_RANKS=(0 1 2 3); HEAD_NODE=head
trap on_exit EXIT
switch_all
""")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.logdir / "state").read_text().strip().endswith("OK"))
        commands = (self.logdir / "commands.log").read_text()
        stop_at = commands.index("CONFIG=config/cluster.json spark cluster stop --apply")
        sync_at = commands.index("CONFIG=config/cluster-derisked.json spark cluster sync --apply")
        start_at = commands.index("CONFIG=config/cluster-derisked.json spark cluster start --replace --apply")
        self.assertLess(stop_at, sync_at)
        self.assertLess(sync_at, start_at)
        statuses = {row[2]: row[1] for row in self.probes()}
        for name in ("containers", "kv-offload", "api", "arithmetic", "streaming",
                     "tool-call", "prefill", "engram", "logs", "doctor"):
            self.assertEqual(statuses.get(name), "PASS", name)

    def test_switch_failure_rolls_back_to_previous_profile(self):
        result = self.bash("""
CURRENT_PROFILE=config/cluster.json
CURRENT_MODE=stock
CURRENT_DIR=DeepSeek-V4.1-Flash-1214
CURRENT_IMAGE=spark-ds41f:1221
CURRENT_SERVED=deepseek-v4.1-flash
CURRENT_API="http://127.0.0.1:$PORT"
TARGET_PROFILE=config/cluster-derisked.json
TARGET_MODE=derisked
TARGET_DIR=DeepSeek-V4.1-Flash-1214-DERISKED-FP8
TARGET_IMAGE=spark-ds41f:1221
TARGET_SERVED=deepseek-v4.1-flash
TARGET_API="http://127.0.0.1:$PORT"
API="$TARGET_API"; SERVED_MODEL="$TARGET_SERVED"
CONFIG="$TARGET_PROFILE"
CONTAINER=spark-ds41f
NODE_NAMES=(head n1 n2 n3); NODE_RANKS=(0 1 2 3); HEAD_NODE=head
trap on_exit EXIT
switch_all
""", check=False)
        self.assertNotEqual(result.returncode, 0)
        state = (self.logdir / "state").read_text().strip()
        self.assertTrue(state.endswith("ROLLED_BACK"), state)
        commands = (self.logdir / "commands.log").read_text()
        self.assertIn("CONFIG=config/cluster-derisked.json spark cluster start --replace --apply", commands)
        self.assertIn("CONFIG=config/cluster.json spark cluster start --replace --apply", commands)
        self.assertFalse((self.logdir / "hold.json").exists())


if __name__ == "__main__":
    unittest.main()
