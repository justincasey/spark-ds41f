#!/usr/bin/env python3
"""Read-only HTML dashboard for spark-ds41f upgrade and feature-change runs.

It watches the same artifacts the upgrade orchestrator writes:

    results/private/upgrade-*/<run>/state
    results/private/upgrade-*/<run>/states.log
    results/private/upgrade-*/<run>/swap.log
    results/private/upgrade-*/<run>/doctor-live.txt
    results/private/upgrade-*/<run>/bench-status.txt
    results/private/deploy-*/<run>/state          (future feature-change runs)

The page is plain HTML with a five-second refresh and survives the model being
down because it runs on the head node and only reads local files plus the
cluster status and /v1/models checks. Standard library only.

    python3 scripts/site/upgrade_dashboard.py --port 8090
    python3 scripts/site/upgrade_dashboard.py --once
"""
from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import threading
import time
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)\s+(.*)$")
TERMINAL = {"OK", "ROLLED_BACK", "FAILED", "ROLLBACK_FAILED"}
RUN_PATTERNS = (
    "results/private/upgrade-*/*/state",
    "results/private/deploy-*/*/state",
)
NO_REF = "—"


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_ts(text: str | None) -> datetime | None:
    if not text:
        return None
    try:
        return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def run_key(run_dir: Path) -> str:
    return f"{run_dir.parent.name}/{run_dir.name}"


def discover_runs(root: Path) -> list[Path]:
    seen: dict[Path, float] = {}
    for pattern in RUN_PATTERNS:
        for state in root.glob(pattern):
            try:
                run_dir = state.parent.resolve()
                if (run_dir / "state").is_file():
                    seen[run_dir] = (run_dir / "state").stat().st_mtime
            except OSError:
                pass
    for pattern in ("results/private/upgrade-*/latest", "results/private/deploy-*/latest"):
        for latest in root.glob(pattern):
            try:
                target = latest.resolve()
                if (target / "state").is_file():
                    seen[target] = (target / "state").stat().st_mtime
            except OSError:
                pass
    return sorted(seen, key=lambda p: seen[p], reverse=True)


def read_text(path: Path, limit: int | None = None) -> str:
    try:
        data = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    if limit and len(data) > limit:
        return data[-limit:]
    return data


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def read_state(run_dir: Path) -> tuple[str, str]:
    raw = read_text(run_dir / "state").strip()
    line = raw.splitlines()[-1] if raw else ""
    match = TS_RE.match(line)
    if match:
        return match.group(1), match.group(2)
    return "", line or "unknown"


def read_states(run_dir: Path) -> list[tuple[str, str]]:
    raw = read_text(run_dir / "states.log").strip()
    if raw:
        out = []
        for line in raw.splitlines():
            match = TS_RE.match(line.strip())
            if match:
                out.append((match.group(1), match.group(2)))
        if out:
            return out
    ts, state = read_state(run_dir)
    return [(ts, state)] if ts or state else []


def tail_lines(path: Path, count: int = 160) -> str:
    raw = read_text(path, limit=400_000)
    lines = strip_ansi(raw).splitlines()
    return "\n".join(lines[-count:])


def first_log_ts(log_text: str) -> str:
    for line in log_text.splitlines():
        match = TS_RE.match(line)
        if match:
            return match.group(1)
    return ""


def run_cmd(argv: list[str], cwd: Path, timeout: float) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            argv, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False
        )
        return proc.returncode, (proc.stdout + proc.stderr).strip()
    except Exception as exc:  # noqa: BLE001 - dashboard should show any failure
        return 127, str(exc)


def cluster_status(root: Path) -> dict:
    rc, out = run_cmd(
        ["bin/spark", "--cluster-config", "config/cluster.json", "status"],
        root,
        timeout=12,
    )
    return {"ok": rc == 0, "lines": out.splitlines() if out else [f"status exited {rc}"]}


def model_status(url: str) -> dict:
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
        models = payload.get("data") or []
        if not models:
            return {"ok": False, "error": "no models in /v1/models"}
        item = models[0]
        return {"ok": True, "id": item.get("id"), "root": item.get("root")}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


def hold_status(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return None


def git_status(root: Path) -> dict:
    rc, head = run_cmd(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], root, 3)
    rc2, branch = run_cmd(["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"], root, 3)
    return {
        "ok": rc == 0 and rc2 == 0,
        "head": head.splitlines()[-1] if rc == 0 and head else "",
        "branch": branch.splitlines()[-1] if rc2 == 0 and branch else "",
    }


def build_snapshot(root: Path, model_url: str, hold_path: Path, run_dir: Path | None) -> dict:
    snap = {
        "generated": now_utc(),
        "run": None,
        "hold": hold_status(hold_path),
        "cluster": cluster_status(root),
        "model": model_status(model_url),
        "git": git_status(root),
    }
    if run_dir is None:
        return snap
    log_text = read_text(run_dir / "swap.log", limit=800_000)
    state_ts, state = read_state(run_dir)
    states = read_states(run_dir)
    first_ts = first_log_ts(log_text)
    start = parse_ts(first_ts)
    end = parse_ts(state_ts) if state in TERMINAL else None
    elapsed = None
    if start:
        elapsed = int(((end or datetime.now(timezone.utc)) - start).total_seconds())
    doctor = read_text(run_dir / "doctor-live.txt")
    doctor_before = read_text(run_dir / "doctor-before.txt")
    bench_status = read_text(run_dir / "bench-status.txt").strip()
    if not bench_status:
        bench_status = "passed (see log)" if "bench passed" in log_text[-20_000:] else ""
    probes = []
    for line in read_text(run_dir / "probes.log").splitlines():
        parts = line.split("\t")
        if len(parts) >= 4:
            probes.append({
                "ts": parts[0],
                "status": parts[1],
                "name": parts[2],
                "detail": "\t".join(parts[3:]),
            })
    metrics = []
    metrics_phase = ""
    for filename, phase in (("metrics-after.log", "after"), ("metrics-before.log", "before")):
        raw = read_text(run_dir / filename).strip()
        if not raw:
            continue
        for line in raw.splitlines():
            parts = line.split("\t")
            if len(parts) >= 6:
                metrics.append({
                    "ts": parts[0],
                    "phase": parts[1],
                    "node": parts[2],
                    "mem_available_gib": parts[3],
                    "swap_used_gib": parts[4],
                    "gpu": parts[5],
                })
        metrics_phase = phase
        break
    snap["run"] = {
        "key": run_key(run_dir),
        "name": run_dir.parent.name,
        "id": run_dir.name,
        "state": state,
        "state_ts": state_ts,
        "states": states,
        "elapsed_seconds": elapsed,
        "log_tail": "\n".join(strip_ansi(log_text).splitlines()[-160:]),
        "log_bytes": len(log_text),
        "log_mtime": datetime.fromtimestamp((run_dir / "swap.log").stat().st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if (run_dir / "swap.log").exists() else "",
        "doctor_warnings": sum(1 for line in doctor.splitlines() if line.startswith("WARN")),
        "doctor_errors": sum(1 for line in doctor.splitlines() if line.startswith("ERROR")),
        "doctor_before_warnings": sum(1 for line in doctor_before.splitlines() if line.startswith("WARN")),
        "bench_status": bench_status,
        "has_doctor": bool(doctor),
        "probes": probes,
        "metrics": metrics,
        "metrics_phase": metrics_phase,
    }
    return snap


# -- rendering -------------------------------------------------------------

def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def fmt_elapsed(seconds: int | None) -> str:
    if seconds is None:
        return NO_REF
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {s:02d}s"


def badge_class(state: str) -> str:
    if state == "OK":
        return "ok"
    if state in {"ROLLED_BACK", "FAILED"}:
        return "warn"
    if state == "ROLLBACK_FAILED":
        return "err"
    return "active"


def render_html(snap: dict, runs: list[Path], selected: str, refresh: int) -> str:
    run = snap.get("run")
    model = snap.get("model") or {}
    hold = snap.get("hold")
    cluster = snap.get("cluster") or {}
    git = snap.get("git") or {}

    if run:
        state = run["state"]
        state_html = f'<span class="badge {badge_class(state)}">{esc(state)}</span>'
        title = f'{esc(run["name"])} / {esc(run["id"])}'
        elapsed = fmt_elapsed(run["elapsed_seconds"])
        log_html = esc(run["log_tail"] or "(no log yet)")
        timeline = "".join(
            f'<tr><td class="mono">{esc(ts)}</td><td>{esc(st)}</td></tr>'
            for ts, st in run["states"]
        ) or '<tr><td colspan="2">no state transitions recorded</td></tr>'
        doctor_html = (
            f'{esc(run["doctor_warnings"])} warnings after, {esc(run.get("doctor_before_warnings", 0))} before'
            if run["has_doctor"] else "not recorded"
        )
        bench_html = esc(run["bench_status"] or "not recorded")
        probes = run.get("probes") or []
        if probes:
            probe_rows = []
            for p in probes:
                cls = {"PASS": "ok", "FAIL": "err"}.get(p["status"], "warn")
                probe_rows.append(
                    f'<tr><td><span class="badge {cls}">{esc(p["status"])}</span></td>'
                    f'<td class="mono">{esc(p["name"])}</td><td>{esc(p["detail"])}</td></tr>'
                )
            probes_html = (
                '<div class="scroll"><table><thead><tr><th>Status</th><th>Probe</th><th>Detail</th></tr></thead>'
                f'<tbody>{"".join(probe_rows)}</tbody></table></div>'
            )
        else:
            probes_html = '<div class="muted">no probes recorded</div>'
        latest_metrics = {}
        for item in run.get("metrics") or []:
            latest_metrics[item["node"]] = item
        if latest_metrics:
            metric_rows = []
            for node, item in latest_metrics.items():
                gpu = (item.get("gpu") or "").split(",")
                temp = gpu[0] if len(gpu) > 0 and gpu[0] not in ("", "na") else NO_REF
                power = gpu[1] if len(gpu) > 1 and gpu[1] != "na" else NO_REF
                clock = gpu[2] if len(gpu) > 2 and gpu[2] != "na" else NO_REF
                metric_rows.append(
                    f'<tr><td class="mono">{esc(node)}</td>'
                    f'<td>{esc(item.get("mem_available_gib", NO_REF))}</td>'
                    f'<td>{esc(item.get("swap_used_gib", NO_REF))}</td>'
                    f'<td>{esc(temp)}</td><td>{esc(power)}</td><td>{esc(clock)}</td></tr>'
                )
            metrics_html = (
                '<div class="scroll"><table><thead><tr><th>Node</th><th>Mem avail GiB</th><th>Swap GiB</th>'
                '<th>GPU C</th><th>Power W</th><th>SM MHz</th></tr></thead>'
                f'<tbody>{"".join(metric_rows)}</tbody></table></div>'
            )
            metrics_title = f'Metrics ({run.get("metrics_phase", "latest")})'
        else:
            metrics_html = '<div class="muted">no metrics recorded</div>'
            metrics_title = "Metrics"
    else:
        state = "unknown"
        state_html = '<span class="badge err">NO RUN</span>'
        title = "no upgrade or feature-change run found"
        elapsed = NO_REF
        log_html = "(no run artifacts under results/private/upgrade-* or deploy-*)"
        timeline = '<tr><td colspan="2">no run selected</td></tr>'
        doctor_html = NO_REF
        bench_html = NO_REF
        probes_html = '<div class="muted">no run selected</div>'
        metrics_html = '<div class="muted">no run selected</div>'
        metrics_title = "Metrics"

    if model.get("ok"):
        model_html = f'<div class="mono">{esc(model.get("id"))}</div><div class="muted">{esc(model.get("root"))}</div>'
    else:
        model_html = f'<div class="badge err">API DOWN</div><div class="muted">{esc(model.get("error", ""))}</div>'

    if hold:
        hold_html = (
            f'<div>holder <b>{esc(hold.get("holder", "?"))}</b></div>'
            f'<div class="muted">since {esc(hold.get("since", "?"))} · expected end {esc(hold.get("expected_end", "?"))}</div>'
            f'<div class="muted">heartbeat {esc(hold.get("heartbeat", "?"))}</div>'
        )
    else:
        hold_html = '<div class="muted">no hold file</div>'

    cluster_rows = "".join(
        f'<div class="mono">{esc(line)}</div>' for line in (cluster.get("lines") or ["no status"])
    )

    run_links = []
    for path in runs[:12]:
        key = run_key(path)
        _, st = read_state(path)
        cls = "selected" if key == selected else ""
        run_links.append(
            f'<a class="{cls}" href="/?run={quote(key)}"><span>{esc(key)}</span>'
            f'<span class="badge {badge_class(st)}">{esc(st)}</span></a>'
        )
    runs_html = "".join(run_links) or '<div class="muted">no runs</div>'

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="{refresh}">
<title>Spark Upgrade Dashboard</title>
<style>
:root {{
  color-scheme: light dark;
  --bg: #f6f7f9; --card: #ffffff; --fg: #111827; --muted: #6b7280;
  --border: #e5e7eb; --accent: #2563eb; --ok: #15803d; --warn: #b45309;
  --err: #b91c1c; --code: #f3f4f6;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg: #0b1020; --card: #121a2c; --fg: #e5e7eb; --muted: #94a3b8;
    --border: #263248; --accent: #60a5fa; --ok: #4ade80; --warn: #fbbf24;
    --err: #f87171; --code: #0f172a;
  }}
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; padding: 20px; background: var(--bg); color: var(--fg);
  font: 14px/1.45 ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif; }}
h1 {{ font-size: 20px; margin: 0 0 2px; }}
h2 {{ font-size: 13px; text-transform: uppercase; letter-spacing: .06em;
  color: var(--muted); margin: 0 0 10px; }}
a {{ color: var(--accent); text-decoration: none; }}
.top {{ display: flex; flex-wrap: wrap; gap: 12px; justify-content: space-between;
  align-items: flex-end; margin-bottom: 16px; }}
.muted {{ color: var(--muted); }}
.mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; }}
.card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px;
  padding: 14px 16px; min-width: 0; }}
.badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px;
  font-weight: 600; border: 1px solid transparent; }}
.badge.ok {{ color: var(--ok); border-color: var(--ok); }}
.badge.warn {{ color: var(--warn); border-color: var(--warn); }}
.badge.err {{ color: var(--err); border-color: var(--err); }}
.badge.active {{ color: var(--accent); border-color: var(--accent); }}
pre {{ background: var(--code); border: 1px solid var(--border); border-radius: 8px;
  padding: 12px; overflow: auto; max-height: 460px; margin: 0; white-space: pre-wrap;
  word-break: break-word; font: 12px/1.4 ui-monospace, SFMono-Regular, Menlo, monospace; }}
table {{ width: 100%; border-collapse: collapse; }}
td, th {{ padding: 5px 6px; border-bottom: 1px solid var(--border); text-align: left;
  vertical-align: top; }}
th {{ color: var(--muted); font-size: 11px; text-transform: uppercase; }}
.runs a {{ display: flex; justify-content: space-between; gap: 8px; padding: 6px 0;
  border-bottom: 1px solid var(--border); color: var(--fg); }}
.runs a.selected {{ color: var(--accent); font-weight: 600; }}
.stack {{ display: flex; flex-direction: column; gap: 8px; }}
.scroll {{ max-height: 360px; overflow: auto; }}
</style>
</head>
<body>
<div class="top">
  <div>
    <h1>Spark Upgrade Dashboard</h1>
    <div class="muted">{title}</div>
  </div>
  <div class="muted">{esc(snap.get("generated", ""))} UTC · refresh {refresh}s</div>
</div>

<div class="grid">
  <section class="card">
    <h2>Run state</h2>
    <div class="stack">
      <div>{state_html}</div>
      <div>elapsed <b>{esc(elapsed)}</b></div>
      <div class="muted">branch {esc(git.get("branch", "?"))} · commit {esc(git.get("head", "?"))}</div>
    </div>
  </section>
  <section class="card">
    <h2>Model API</h2>
    {model_html}
  </section>
  <section class="card">
    <h2>Hold</h2>
    {hold_html}
  </section>
  <section class="card">
    <h2>Checks</h2>
    <div class="stack">
      <div>doctor: {doctor_html}</div>
      <div>bench: {bench_html}</div>
    </div>
  </section>
</div>

<div class="grid" style="margin-top:14px">
  <section class="card">
    <h2>Timeline</h2>
    <table><thead><tr><th>UTC</th><th>State</th></tr></thead><tbody>{timeline}</tbody></table>
  </section>
  <section class="card">
    <h2>Cluster</h2>
    <div class="stack">{cluster_rows}</div>
  </section>
  <section class="card">
    <h2>Recent runs</h2>
    <div class="runs">{runs_html}</div>
  </section>
</div>

<div class="grid" style="margin-top:14px">
  <section class="card">
    <h2>Probes</h2>
    {probes_html}
  </section>
  <section class="card">
    <h2>{esc(metrics_title)}</h2>
    {metrics_html}
  </section>
</div>

<section class="card" style="margin-top:14px">
  <h2>Latest log</h2>
  <pre id="log">{log_html}</pre>
</section>
<script>const log = document.getElementById("log"); log.scrollTop = log.scrollHeight;</script>
</body>
</html>
"""


def render_json(snap: dict) -> str:
    return json.dumps(snap, indent=2, sort_keys=True)


class Dashboard:
    def __init__(self, root: Path, model_url: str, hold_path: Path, refresh: int):
        self.root = root
        self.model_url = model_url
        self.hold_path = hold_path
        self.refresh = refresh
        self.lock = threading.Lock()
        self.cache: dict[str, tuple[float, dict]] = {}

    def snapshot(self, run_dir: Path | None, force: bool = False) -> dict:
        key = run_key(run_dir) if run_dir else "__none__"
        now = time.time()
        with self.lock:
            cached = self.cache.get(key)
            if cached and not force and now - cached[0] < self.refresh:
                return cached[1]
        snap = build_snapshot(self.root, self.model_url, self.hold_path, run_dir)
        with self.lock:
            self.cache[key] = (now, snap)
        return snap

    def selected_run(self, key: str | None) -> tuple[list[Path], Path | None, str]:
        runs = discover_runs(self.root)
        if not runs:
            return runs, None, key or ""
        if key:
            for path in runs:
                if run_key(path) == key:
                    return runs, path, key
        return runs, runs[0], run_key(runs[0])

    def refresher(self) -> None:
        while True:
            try:
                runs = discover_runs(self.root)
                if runs:
                    self.snapshot(runs[0], force=True)
            except Exception:  # noqa: BLE001 - keep serving
                pass
            time.sleep(self.refresh)


def make_handler(dashboard: Dashboard):
    class Handler(BaseHTTPRequestHandler):
        server_version = "SparkUpgradeDashboard/1"

        def log_message(self, fmt: str, *args: object) -> None:
            # Keep the service log small; only report unexpected requests.
            if not fmt.startswith('"GET /'):
                super().log_message(fmt, *args)

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/healthz":
                self._send(200, b"ok\n", "text/plain; charset=utf-8")
                return
            query = parse_qs(parsed.query)
            key = query.get("run", [None])[0]
            runs, run_dir, selected = dashboard.selected_run(key)
            if parsed.path == "/api/status":
                snap = dashboard.snapshot(run_dir)
                self._send(200, render_json(snap).encode("utf-8"), "application/json")
                return
            if parsed.path != "/":
                self._send(404, b"not found\n", "text/plain; charset=utf-8")
                return
            snap = dashboard.snapshot(run_dir)
            body = render_html(snap, runs, selected, dashboard.refresh).encode("utf-8")
            self._send(200, body, "text/html; charset=utf-8")

    return Handler


def default_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "bin" / "spark").is_file():
            return parent
    return here.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=default_root())
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--refresh", type=int, default=5)
    parser.add_argument("--model-url", default="http://127.0.0.1:8000/v1/models")
    parser.add_argument("--hold", type=Path, default=Path.home() / "spark-hold.json")
    parser.add_argument("--once", action="store_true", help="render the latest run once and exit")
    parser.add_argument("--json", action="store_true", help="with --once, print JSON instead of HTML")
    args = parser.parse_args()

    root = args.root.resolve()
    dashboard = Dashboard(root, args.model_url, args.hold, max(1, args.refresh))
    if args.once:
        runs, run_dir, selected = dashboard.selected_run(None)
        snap = dashboard.snapshot(run_dir, force=True)
        if args.json:
            print(render_json(snap))
        else:
            print(render_html(snap, runs, selected, dashboard.refresh))
        return

    thread = threading.Thread(target=dashboard.refresher, daemon=True)
    thread.start()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(dashboard))
    print(f"Spark upgrade dashboard on http://{args.host}:{args.port}/ (root {root})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
