"""Offline simulation tests for the site upgrade workflow and dashboard.

No engine, cluster, SSH, Docker or network outside a local mock HTTP server is
touched. The Bash tests source scripts/site/upgrade_1221.sh and replace the
cluster-facing functions with fixtures.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/site/upgrade_1221.sh"
DASHBOARD = ROOT / "scripts/site/upgrade_dashboard.py"


def load_dashboard():
    spec = importlib.util.spec_from_file_location("upgrade_dashboard", DASHBOARD)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class MockVLLM(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _json(self, payload, code=200):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            body = b"ok"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/v1/models":
            self._json({"object": "list", "data": [
                {
                    "id": "deepseek-v4.1-flash-lite",
                    "root": "/hub/DeepSeek-V4.1-Flash-1214",
                    "max_model_len": self.server.max_model_len,
                },
                {
                    "id": "deepseek-v4.1-flash",
                    "root": "/hub/DeepSeek-V4.1-Flash-1214",
                    "max_model_len": self.server.max_model_len,
                },
            ]})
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
            self.wfile.write(
                b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            return
        if request.get("tools"):
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": json.dumps({"city": "Paris"}),
                    },
                }],
            }
        else:
            content = request["messages"][0]["content"]
            if "alpha " in content:
                usage = {"prompt_tokens": content.count("alpha ") + 10}
                message = {"role": "assistant", "content": "x"}
                self._json({"choices": [{"message": message, "finish_reason": "length"}], "usage": usage})
                return
            message = {
                "role": "assistant",
                "content": "41" if self.server.fail_arithmetic else "42",
            }
        self._json({"choices": [{"message": message, "finish_reason": "stop"}]})


class MockServerMixin:
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), MockVLLM)
        cls.server.max_model_len = 1048576
        cls.server.fail_arithmetic = False
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()


class BashProbeTests(MockServerMixin, unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.root = base / "repo"
        (self.root / "config").mkdir(parents=True)
        (self.root / "config/site.json").write_text(json.dumps({"shape": "tp4-switched"}))
        (self.root / "config/cluster.json").write_text((ROOT / "config/cluster.json").read_text())
        self.logdir = base / "run"
        self.logdir.mkdir()
        self.server.fail_arithmetic = False
        self.server.max_model_len = 1048576

    def bash(self, body: str, check: bool = True, extra_env: dict | None = None):
        env = dict(os.environ)
        env.update({
            "REPO": str(ROOT),
            "TEST_ROOT": str(self.root),
            "LOG_DIR": str(self.logdir),
            "PORT": str(self.port),
            "PREFILL_PROBE_TOKENS": "4",
        })
        if extra_env:
            env.update(extra_env)
        script = f"""
set -euo pipefail
source "$REPO/scripts/site/upgrade_1221.sh"
ROOT="$TEST_ROOT"
CONFIG=config/cluster.json
CONTAINER=spark-ds41f
SERVED_MODEL=deepseek-v4.1-flash
API="http://127.0.0.1:$PORT"
{body}
"""
        return subprocess.run(["bash", "-c", script], env=env, text=True, capture_output=True, check=check)

    def probes(self) -> list[list[str]]:
        path = self.logdir / "probes.log"
        if not path.exists():
            return []
        return [line.split("\t") for line in path.read_text().splitlines() if line]

    def test_http_probes_pass_against_mock_vllm(self):
        result = self.bash("""
assert_health
assert_api DeepSeek-V4.1-Flash-1214
assert_arithmetic
assert_streaming
assert_tool_call
assert_prefill
""")
        self.assertEqual(result.returncode, 0, result.stderr)
        statuses = {row[2]: row[1] for row in self.probes()}
        for name in ("health", "api", "arithmetic", "streaming", "tool-call", "prefill"):
            self.assertEqual(statuses.get(name), "PASS", name)

    def test_kv_offload_probe_rejects_transfer_config_on_a_rank(self):
        result = self.bash("""
NODE_NAMES=(head)
ssh_node() { echo '["vllm","serve","--kv-transfer-config","{}"]'; }
assert_no_kv_offload
""", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(["FAIL", "kv-offload"], [[row[1], row[2]] for row in self.probes()])

    def test_config_read_uses_the_shared_1214_weights_for_both_sides(self):
        result = self.bash("""
read -r CONTAINER IMAGE API WEIGHTS_ROOT OLD_DIR NEW_DIR < <(config_read)
printf '%s|%s|%s|%s|%s|%s\\n' "$CONTAINER" "$IMAGE" "$API" "$WEIGHTS_ROOT" "$OLD_DIR" "$NEW_DIR"
""")
        fields = result.stdout.strip().split("|")
        self.assertEqual(fields[0], "spark-ds41f")
        self.assertEqual(fields[1], "spark-ds41f:1221")
        self.assertEqual(fields[2], "http://127.0.0.1:8000")
        self.assertTrue(fields[3].endswith("/models"), fields[3])
        self.assertEqual(fields[4], "DeepSeek-V4.1-Flash-1214")
        self.assertEqual(fields[5], "DeepSeek-V4.1-Flash-1214")

    def test_doctor_baseline_keeps_warnings_when_old_release_drifts(self):
        result = self.bash("""
spark() {
  echo "WARN: 192.168.1.121: host warning"
  echo "ERROR: 192.168.1.121: image tag 'spark-ds41f:1214' differs"
  return 1
}
doctor_baseline
""")
        self.assertEqual(result.returncode, 0, result.stderr)
        saved = (self.logdir / "doctor-before.txt").read_text()
        self.assertIn("WARN: 192.168.1.121: host warning", saved)
        self.assertIn(["PASS", "doctor-before"], [[row[1], row[2]] for row in self.probes()])

    def test_prefill_probe_sends_large_payload_without_argument_list_limit(self):
        result = self.bash("assert_prefill", extra_env={"PREFILL_PROBE_TOKENS": "32768"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(["PASS", "prefill"], [[row[1], row[2]] for row in self.probes()])

    def test_arithmetic_probe_records_fail_and_exits_nonzero(self):
        self.server.fail_arithmetic = True
        result = self.bash("assert_arithmetic", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(["FAIL", "arithmetic"], [[row[1], row[2]] for row in self.probes()])

    def test_api_probe_rejects_wrong_context_length(self):
        self.server.max_model_len = 131072
        result = self.bash("assert_api DeepSeek-V4.1-Flash-1214", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("max_model_len", result.stdout + result.stderr)
        self.assertIn(["FAIL", "api"], [[row[1], row[2]] for row in self.probes()])

    def test_exit_trap_rolls_back_only_unfinished_swaps(self):
        failure = self.bash("""
rollback_internal() { echo ROLLBACK_CALLED; }
hold_remove() { echo HOLD_REMOVED; }
trap on_exit EXIT
SWAP_ACTIVE=1; SWAP_DONE=0
exit 7
""", check=False)
        self.assertEqual(failure.returncode, 7)
        self.assertIn("ROLLBACK_CALLED", failure.stdout)
        success = self.bash("""
rollback_internal() { echo ROLLBACK_CALLED; }
hold_remove() { echo HOLD_REMOVED; }
trap on_exit EXIT
SWAP_ACTIVE=1; SWAP_DONE=1; HOLD_TAKEN=0
exit 0
""", check=False)
        self.assertEqual(success.returncode, 0)
        self.assertNotIn("ROLLBACK_CALLED", success.stdout)
        preflight = self.bash("""
rollback_internal() { echo ROLLBACK_CALLED; }
hold_remove() { echo HOLD_REMOVED; }
trap on_exit EXIT
SWAP_ACTIVE=0; HOLD_TAKEN=1
exit 3
""", check=False)
        self.assertEqual(preflight.returncode, 3)
        self.assertIn("HOLD_REMOVED", preflight.stdout)
        self.assertNotIn("ROLLBACK_CALLED", preflight.stdout)

    def test_doctor_diff_normalizes_node_ips_and_rejects_new_warning(self):
        (self.logdir / "doctor-before.txt").write_text(
            "WARN: 192.168.1.121: boots to graphical.target, expected multi-user.target\n"
        )
        (self.logdir / "doctor-live.txt").write_text(
            "WARN: 192.168.1.122: boots to graphical.target, expected multi-user.target\n"
        )
        self.bash("doctor_diff")
        self.assertIn(["PASS", "doctor-diff"], [[row[1], row[2]] for row in self.probes()])
        (self.logdir / "doctor-live.txt").write_text(
            "WARN: 192.168.1.122: boots to graphical.target, expected multi-user.target\n"
            "WARN: 192.168.1.122: a new host finding\n"
        )
        result = self.bash("doctor_diff", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(["FAIL", "doctor-diff"], [[row[1], row[2]] for row in self.probes()])

    def test_doctor_diff_ignores_preexisting_weight_fragmentation_findings(self):
        (self.logdir / "doctor-before.txt").write_text(
            "WARN: 192.168.1.121: boots to graphical.target, expected multi-user.target\n"
        )
        (self.logdir / "doctor-live.txt").write_text(
            "WARN: 192.168.1.122: boots to graphical.target, expected multi-user.target\n"
            "WARN: 192.168.1.121: 28/48 weight shards are not at ext4's best extent count "
            "(4185 current / 1365 best across the checkpoint)\n"
            "WARN: recommend: defragment model weight shards (192.168.1.121) -> "
            "run: bin/spark doctor --fragmentation-commands\n"
            "WARN: weight fragmentation: use doctor --fragmentation-commands to print targeted "
            "correction commands; no defragmentation is performed by doctor\n"
        )
        self.bash("doctor_diff")
        self.assertIn(["PASS", "doctor-diff"], [[row[1], row[2]] for row in self.probes()])

    def test_swap_all_simulation_reaches_ok_with_probes_and_state(self):
        result = self.bash("""
HOLD="$LOG_DIR/hold.json"
printf '{"holder":"justin"}\\n' > "$HOLD"
HOLDER=justin
NODE_NAMES=(head n1 n2 n3)
NODE_RANKS=(0 1 2 3)
CONTAINER=spark-ds41f
NEW_IMAGE=spark-ds41f:1221
NEW_DIR=DeepSeek-V4.1-Flash-1214
OLD_IMAGE=spark-ds41f:1214
OLD_DIR=DeepSeek-V4.1-Flash-1214
PREFILL_PROBE_TOKENS=4
EXPECTED_LABELS=$(python3 - "$ROOT/config/cluster.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(json.dumps(d["container"]["expected_labels"]))
PY
)
spark() {
  printf 'spark %s\\n' "$*" >> "$LOG_DIR/commands.log"
  case "$1" in
    doctor)
      if [ "$2" = --live ]; then
        echo "WARN: 192.168.1.121: same warning"
      fi
      return 0 ;;
    build|cluster|bench) return 0 ;;
    *) return 0 ;;
  esac
}
docker() {
  case "$*" in
    *"image inspect"*"{{.Id}}"*) echo "sha256:sim" ;;
    *"image inspect"*"{{json .Config.Labels}}"*) printf '%s\\n' "$EXPECTED_LABELS" ;;
    *) return 1 ;;
  esac
}
ssh_node() {
  local node=$1; shift
  local cmd="$*"
  case "$cmd" in
    *"Config.Cmd"*) echo '["vllm","serve","/hub/DeepSeek-V4.1-Flash-1214"]' ;;
    *"docker inspect"*) echo "running 0 false sha256:sim" ;;
    *"ls -1 "*engram*)
      local rank=0
      case "$node" in n1) rank=1 ;; n2) rank=2 ;; n3) rank=3 ;; esac
      echo "engram-layer1-tp4-rank${rank}-0123456789abcdef.packed"
      echo "engram-layer14-tp4-rank${rank}-0123456789abcdef.packed" ;;
    *"docker logs"*) echo "" ;;
    *"/proc/meminfo"*|*"nvidia-smi"*) echo "1.50 0.00 60,30,2400" ;;
    *) echo "" ;;
  esac
}
trap on_exit EXIT
doctor_baseline
collect_metrics before
swap_all
""")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.logdir / "state").read_text().strip().split()[-1], "OK")
        self.assertTrue((self.logdir / "bench-status.txt").exists())
        self.assertTrue((self.logdir / "doctor-before.txt").exists())
        self.assertTrue((self.logdir / "doctor-live.txt").exists())
        self.assertTrue((self.logdir / "metrics-after.log").exists())
        states = (self.logdir / "states.log").read_text()
        for expected in ("STOPPING", "BUILDING", "SYNCING", "STARTING", "VERIFYING", "OK"):
            self.assertIn(expected, states)
        statuses = {row[2]: row[1] for row in self.probes()}
        for name in ("health", "api", "arithmetic", "streaming", "tool-call", "prefill",
                     "kv-offload", "engram", "logs", "doctor", "doctor-diff", "metrics-after", "core"):
            self.assertEqual(statuses.get(name), "PASS", name)
        self.assertFalse((self.logdir / "hold.json").exists())
        commands = (self.logdir / "commands.log").read_text()
        self.assertIn("cluster stop --apply", commands)
        self.assertIn("build image --apply", commands)
        self.assertIn("cluster sync --apply", commands)
        self.assertIn("cluster start --replace --apply", commands)

    def test_swap_all_failure_simulation_invokes_rollback(self):
        result = self.bash("""
HOLD="$LOG_DIR/hold.json"
printf '{"holder":"justin"}\\n' > "$HOLD"
HOLDER=justin
NODE_NAMES=(head)
NODE_RANKS=(0)
CONTAINER=spark-ds41f
NEW_IMAGE=spark-ds41f:1221
NEW_DIR=DeepSeek-V4.1-Flash-1214
OLD_IMAGE=spark-ds41f:1214
OLD_DIR=DeepSeek-V4.1-Flash-1214
spark() {
  case "$1" in
    build) return 1 ;;
    *) return 0 ;;
  esac
}
rollback_internal() { echo ROLLBACK_CALLED; return 0; }
trap on_exit EXIT
swap_all
""", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ROLLBACK_CALLED", result.stdout)
        self.assertIn("FAILED", (self.logdir / "states.log").read_text())

    def test_metrics_and_log_scan_use_injected_ssh(self):
        result = self.bash("""
NODE_NAMES=(192.168.1.121 192.168.1.122)
ssh_node() { echo "1.50 0.00 60,30.5,2400"; }
collect_metrics after
ssh_node() { echo ""; }
assert_no_log_errors
""")
        self.assertEqual(result.returncode, 0, result.stderr)
        metrics = (self.logdir / "metrics-after.log").read_text().splitlines()
        self.assertEqual(len(metrics), 2)
        self.assertIn("\tafter\t192.168.1.121\t1.50\t0.00\t60,30.5,2400", metrics[0])
        statuses = {row[2]: row[1] for row in self.probes()}
        self.assertEqual(statuses.get("metrics-after"), "PASS")
        self.assertEqual(statuses.get("logs"), "PASS")


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.dash = load_dashboard()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = self.root / "results/private/upgrade-1221/20261214T230127Z"
        self.run.mkdir(parents=True)
        (self.run / "state").write_text("2026-12-15T00:03:43Z OK\n")
        (self.run / "states.log").write_text(
            "2026-12-14T23:03:08Z STOPPING\n2026-12-15T00:03:43Z OK\n"
        )
        (self.run / "swap.log").write_text(
            "2026-12-14T23:01:27Z log: test\n"
            "2026-12-14T23:03:08Z preflight passed\n"
            "2026-12-15T00:03:43Z swap complete: spark-ds41f:1221\n"
            "<script>alert(1)</script>\n"
        )
        (self.run / "probes.log").write_text(
            "2026-12-14T23:03:08Z\tPASS\tapi\tserving 1214\n"
            "2026-12-14T23:58:10Z\tPASS\tengram\tdigest packs\n"
        )
        (self.run / "metrics-after.log").write_text(
            "2026-12-14T23:58:00Z\tafter\t192.168.1.121\t15.11\t0.00\t64,29.31,2400\n"
        )
        (self.run / "doctor-before.txt").write_text("WARN: old\nWARN: old2\n")
        (self.run / "doctor-live.txt").write_text("WARN: new\n")
        (self.run / "bench-status.txt").write_text("passed-uncompared suite\n")
        (self.root / "results/private/upgrade-1221/latest").symlink_to(self.run)

    def snapshot(self):
        with mock.patch.object(self.dash, "cluster_status", return_value={"ok": True, "lines": ["node status"]}), \
             mock.patch.object(self.dash, "model_status", return_value={"ok": True, "id": "deepseek-v4.1-flash", "root": "/hub/DeepSeek-V4.1-Flash-1214"}), \
             mock.patch.object(self.dash, "git_status", return_value={"ok": True, "head": "abc123", "branch": "site-1221"}), \
             mock.patch.object(self.dash, "hold_status", return_value=None):
            return self.dash.build_snapshot(self.root, "http://127.0.0.1:1/v1/models", self.root / "hold.json", self.run)

    def test_discover_runs_deduplicates_latest_symlink(self):
        runs = self.dash.discover_runs(self.root)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0], self.run.resolve())

    def test_snapshot_parses_probes_metrics_doctor_and_bench(self):
        snap = self.snapshot()
        run = snap["run"]
        self.assertEqual(run["state"], "OK")
        self.assertEqual(run["elapsed_seconds"], 3736)
        self.assertEqual(len(run["probes"]), 2)
        self.assertEqual(len(run["metrics"]), 1)
        self.assertEqual(run["doctor_before_warnings"], 2)
        self.assertEqual(run["doctor_warnings"], 1)
        self.assertEqual(run["bench_status"], "passed-uncompared suite")

    def test_render_html_escapes_log_and_shows_probes_metrics(self):
        snap = self.snapshot()
        html_out = self.dash.render_html(snap, [self.run.resolve()], self.dash.run_key(self.run.resolve()), 5)
        self.assertIn("Spark Upgrade Dashboard", html_out)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html_out)
        self.assertNotIn("<script>alert(1)</script>", html_out)
        self.assertIn("PASS", html_out)
        self.assertIn("engram", html_out)
        self.assertIn("15.11", html_out)
        self.assertIn("64", html_out)
        self.assertIn("passed-uncompared suite", html_out)
        self.assertIn("20261214T230127Z", html_out)

    def test_empty_root_renders_safely(self):
        with tempfile.TemporaryDirectory() as empty:
            root = Path(empty)
            with mock.patch.object(self.dash, "cluster_status", return_value={"ok": False, "lines": ["down"]}), \
                 mock.patch.object(self.dash, "model_status", return_value={"ok": False, "error": "down"}), \
                 mock.patch.object(self.dash, "git_status", return_value={"ok": False, "head": "", "branch": ""}), \
                 mock.patch.object(self.dash, "hold_status", return_value=None):
                snap = self.dash.build_snapshot(root, "http://127.0.0.1:1/v1/models", root / "hold.json", None)
            html_out = self.dash.render_html(snap, [], "", 5)
            self.assertIn("NO RUN", html_out)
            self.assertIn("API DOWN", html_out)


if __name__ == "__main__":
    unittest.main()
