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


def cluster_rows_html(cluster: dict) -> str:
    lines = cluster.get("lines") or ["no status"]
    rows = []
    for line in lines:
        parts = line.split("\t")
        if len(parts) >= 2:
            node = parts[0]
            fields = parts[1].split("|")
            container = fields[0] if fields else ""
            image = fields[1] if len(fields) > 1 else ""
            status = fields[2] if len(fields) > 2 else ""
            guard = parts[2] if len(parts) > 2 else ""
            guard_text = guard.replace("=", " ")
            rows.append(
                '<div class="node-row">'
                f'<span class="mono node-name">{esc(node)}</span>'
                '<span class="node-detail">'
                f'<span class="mono">{esc(container)}</span>'
                f'<span class="mono muted">{esc(image)}</span>'
                f'<span class="node-status">{esc(status)}</span>'
                '</span>'
                f'<span class="node-guard">{esc(guard_text)}</span>'
                '</div>'
            )
        else:
            rows.append(f'<div class="mono muted raw-line">{esc(line)}</div>')
    return "".join(rows)


def timeline_html(states: list[tuple[str, str]]) -> str:
    if not states:
        return '<li class="timeline-empty">no state transitions recorded</li>'
    items = []
    last = len(states) - 1
    for index, (ts, state) in enumerate(states):
        current = " current" if index == last else ""
        dot = f'<span class="dot {badge_class(state)}" aria-hidden="true"></span>' if index == last else '<span class="dot past" aria-hidden="true"></span>'
        items.append(
            f'<li class="timeline-item{current}">'
            f'<time class="mono timeline-time" datetime="{esc(ts)}">{esc(ts)}</time>'
            f'{dot}'
            f'<span class="timeline-state">{esc(state)}</span>'
            '</li>'
        )
    return "".join(items)


def render_html(snap: dict, runs: list[Path], selected: str, refresh: int) -> str:
    run = snap.get("run")
    model = snap.get("model") or {}
    hold = snap.get("hold")
    cluster = snap.get("cluster") or {}
    git = snap.get("git") or {}

    if run:
        state = run["state"]
        state_text = state
        state_cls = badge_class(state)
        title = f'{esc(run["name"])} / {esc(run["id"])}'
        elapsed = fmt_elapsed(run["elapsed_seconds"])
        log_html = esc(run["log_tail"] or "(no log yet)")
        timeline = timeline_html(run["states"])
        stages_meta = f'{len(run["states"])} stages' if run["states"] else ""
        log_meta = f'{len(run["log_tail"].splitlines())} lines' if run["log_tail"] else ""
        doctor_html = (
            f'{esc(run["doctor_warnings"])} warnings after, {esc(run.get("doctor_before_warnings", 0))} before'
            if run["has_doctor"] else "not recorded"
        )
        bench_html = esc(run["bench_status"] or "not recorded")
        probes = run.get("probes") or []
        if probes:
            passed = sum(1 for p in probes if p["status"] == "PASS")
            failed = sum(1 for p in probes if p["status"] == "FAIL")
            skipped = sum(1 for p in probes if p["status"] == "SKIP")
            parts = [f"{len(probes)} probes", f"{passed} passed"]
            if failed:
                parts.append(f"{failed} failed")
            if skipped:
                parts.append(f"{skipped} skipped")
            probe_meta = " · ".join(parts)
            probe_rows = []
            for p in probes:
                cls = {"PASS": "ok", "FAIL": "err"}.get(p["status"], "warn")
                probe_rows.append(
                    f'<tr><td class="status-cell"><span class="dot {cls}" aria-hidden="true"></span>'
                    f'<span class="status-text">{esc(p["status"])}</span></td>'
                    f'<td class="mono probe-name">{esc(p["name"])}</td>'
                    f'<td class="probe-detail">{esc(p["detail"])}</td></tr>'
                )
            probes_html = (
                '<div class="table-wrap"><table class="data-table probes-table">'
                '<thead><tr><th scope="col">Status</th><th scope="col">Probe</th><th scope="col">Detail</th></tr></thead>'
                f'<tbody>{"".join(probe_rows)}</tbody></table></div>'
            )
        else:
            probe_meta = "0 probes"
            probes_html = '<div class="empty-state">no probes recorded</div>'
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
                    f'<td class="num" data-label="Mem avail GiB">{esc(item.get("mem_available_gib", NO_REF))}</td>'
                    f'<td class="num" data-label="Swap GiB">{esc(item.get("swap_used_gib", NO_REF))}</td>'
                    f'<td class="num" data-label="GPU C">{esc(temp)}</td>'
                    f'<td class="num" data-label="Power W">{esc(power)}</td>'
                    f'<td class="num" data-label="SM MHz">{esc(clock)}</td></tr>'
                )
            metrics_html = (
                '<div class="table-wrap"><table class="data-table metrics-table">'
                '<thead><tr><th scope="col">Node</th><th scope="col" class="num">Mem avail GiB</th><th scope="col" class="num">Swap GiB</th>'
                '<th scope="col" class="num">GPU C</th><th scope="col" class="num">Power W</th><th scope="col" class="num">SM MHz</th></tr></thead>'
                f'<tbody>{"".join(metric_rows)}</tbody></table></div>'
            )
            metrics_title = f'Metrics ({run.get("metrics_phase", "latest")})'
        else:
            metrics_html = '<div class="empty-state">no metrics recorded</div>'
            metrics_title = "Metrics"
    else:
        state = "NO RUN"
        state_text = "NO RUN"
        state_cls = "err"
        title = "no upgrade or feature-change run found"
        elapsed = NO_REF
        log_html = "(no run artifacts under results/private/upgrade-* or deploy-*)"
        timeline = '<li class="timeline-empty">no run selected</li>'
        stages_meta = ""
        log_meta = ""
        doctor_html = NO_REF
        bench_html = NO_REF
        probes_html = '<div class="empty-state">no run selected</div>'
        probe_meta = ""
        metrics_html = '<div class="empty-state">no run selected</div>'
        metrics_title = "Metrics"

    if model.get("ok"):
        model_html = (
            '<div class="kv-main"><span class="dot ok" aria-hidden="true"></span>'
            f'<span class="mono">{esc(model.get("id"))}</span></div>'
            f'<div class="model-root mono">{esc(model.get("root"))}</div>'
        )
    else:
        model_html = (
            '<div class="kv-main"><span class="dot err" aria-hidden="true"></span>'
            '<span class="status-text">API DOWN</span></div>'
            f'<div class="model-root mono">{esc(model.get("error", ""))}</div>'
        )

    if hold:
        hold_html = (
            '<dl class="field-list">'
            f'<div><dt>holder</dt><dd><b>{esc(hold.get("holder", "?"))}</b></dd></div>'
            f'<div><dt>since</dt><dd class="mono">{esc(hold.get("since", "?"))}</dd></div>'
            f'<div><dt>expected end</dt><dd class="mono">{esc(hold.get("expected_end", "?"))}</dd></div>'
            f'<div><dt>heartbeat</dt><dd class="mono">{esc(hold.get("heartbeat", "?"))}</dd></div>'
            '</dl>'
        )
    else:
        hold_html = '<div class="empty-state">no hold file</div>'

    cluster_html = cluster_rows_html(cluster)

    run_links = []
    for path in runs[:12]:
        key = run_key(path)
        _, st = read_state(path)
        cls = " selected" if key == selected else ""
        run_links.append(
            f'<a class="run-row{cls}" href="/?run={quote(key)}">'
            f'<span class="run-key">{esc(key)}</span>'
            f'<span class="run-state"><span class="dot {badge_class(st)}" aria-hidden="true"></span>{esc(st)}</span>'
            '</a>'
        )
    runs_html = "".join(run_links) or '<div class="empty-state">no runs</div>'

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="{refresh}">
<title>Spark Upgrade Dashboard</title>
<style>
:root {{
  color-scheme: dark;
  --bg: #070b10;
  --surface: #0d141c;
  --surface-2: #111a24;
  --surface-3: #0a1017;
  --border: #1b2835;
  --border-strong: #2b3d4f;
  --fg: #e8eff6;
  --muted: #8ea2b5;
  --accent: #70b8ff;
  --ok: #63d6a2;
  --warn: #eab55e;
  --err: #ff8585;
  --selection: #1f3b54;
  --sans: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  --mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
}}
@media (prefers-color-scheme: light) {{
  :root {{
    color-scheme: light;
    --bg: #f3f5f8;
    --surface: #ffffff;
    --surface-2: #f7f9fc;
    --surface-3: #f1f5f9;
    --border: #dce4ed;
    --border-strong: #c3cfdb;
    --fg: #101820;
    --muted: #556577;
    --accent: #1b5fbf;
    --ok: #0e7654;
    --warn: #855500;
    --err: #b3261e;
    --selection: #cfe2ff;
  }}
}}
* {{ box-sizing: border-box; }}
html {{ -webkit-text-size-adjust: 100%; }}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--fg);
  font: 14px/1.5 var(--sans);
  font-variant-numeric: tabular-nums;
  -webkit-font-smoothing: antialiased;
}}
::selection {{ background: var(--selection); color: var(--fg); }}
a {{ color: var(--accent); text-decoration: none; }}
a:hover {{ text-decoration: underline; text-underline-offset: 3px; }}
a:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; border-radius: 4px; }}
h1 {{ margin: 0; font-size: 18px; line-height: 1.25; font-weight: 650; letter-spacing: -0.015em; }}
h2 {{ margin: 0; font-size: 13px; line-height: 1.3; font-weight: 600; letter-spacing: 0; }}
.sr-only {{
  position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
  overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0;
}}
.page {{ max-width: 1480px; margin: 0 auto; padding: 24px 24px 36px; }}
.topbar {{
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
  gap: 10px 24px; margin-bottom: 16px;
}}
.identity {{ min-width: 0; }}
.run-line {{
  margin-top: 4px; color: var(--muted); font: 12.5px/1.4 var(--mono);
  overflow-wrap: anywhere;
}}
.meta {{
  display: flex; flex-wrap: wrap; align-items: center; gap: 8px 16px;
  color: var(--muted); font-size: 12px;
}}
.meta-item {{ display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }}
.status-band {{
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 14px 24px; padding: 16px 18px; margin-bottom: 16px;
  background: var(--surface-2); border: 1px solid var(--border); border-radius: 14px;
}}
.state-block {{ display: flex; align-items: center; gap: 12px; min-width: 0; }}
.state-word {{
  font-size: 22px; line-height: 1.15; font-weight: 650; letter-spacing: -0.02em;
  overflow-wrap: anywhere;
}}
.dot {{
  display: inline-block; width: 8px; height: 8px; border-radius: 50%;
  flex: 0 0 auto; background: var(--muted);
}}
.dot.ok {{ background: var(--ok); }}
.dot.warn {{ background: var(--warn); }}
.dot.err {{ background: var(--err); }}
.dot.active {{ background: var(--accent); }}
.dot.past {{ background: var(--border-strong); }}
.state-dot {{ width: 10px; height: 10px; }}
.state-dot.active {{ animation: breathe 2.8s ease-in-out infinite; }}
@keyframes breathe {{ 0%, 100% {{ opacity: 1; }} 50% {{ opacity: 0.45; }} }}
.facts {{ display: flex; flex-wrap: wrap; gap: 10px 28px; margin: 0; }}
.facts div {{ display: flex; flex-direction: column; gap: 2px; }}
dt {{ color: var(--muted); font-size: 11.5px; line-height: 1.3; }}
dd {{ margin: 0; font-size: 13px; line-height: 1.4; }}
.layout {{
  display: grid; grid-template-columns: minmax(0, 1.6fr) minmax(320px, 1fr);
  grid-template-areas:
    "timeline side"
    "probes side"
    "probes metrics"
    "probes cluster"
    "log log";
  gap: 16px; align-items: start;
}}
.timeline-panel {{ grid-area: timeline; }}
.side-panel {{ grid-area: side; }}
.probes-panel {{ grid-area: probes; }}
.metrics-panel {{ grid-area: metrics; }}
.cluster-panel {{ grid-area: cluster; }}
.log-panel {{ grid-area: log; }}
.panel {{
  min-width: 0; padding: 16px 18px; background: var(--surface);
  border: 1px solid var(--border); border-radius: 14px;
}}
.panel-head {{
  display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between;
  gap: 6px 12px; margin-bottom: 12px;
}}
.panel-meta {{ color: var(--muted); font-size: 11.5px; line-height: 1.3; }}
.side-panel {{ padding: 0; }}
.side-section {{ padding: 15px 18px; }}
.side-section + .side-section {{ border-top: 1px solid var(--border); }}
.side-section .panel-head {{ margin-bottom: 10px; }}
.kv-main {{ display: flex; align-items: center; gap: 8px; }}
.model-root {{
  margin-top: 6px; color: var(--muted); font-size: 11.5px; line-height: 1.45;
  overflow-wrap: anywhere;
}}
.field-list {{ margin: 0; display: flex; flex-direction: column; gap: 8px; }}
.field-list div {{
  display: flex; flex-wrap: wrap; justify-content: space-between; gap: 4px 16px;
  align-items: baseline;
}}
.field-list dd {{ font-size: 12.5px; text-align: right; overflow-wrap: anywhere; }}
.timeline {{ list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; }}
.timeline-item {{
  display: grid; grid-template-columns: minmax(0, 9.5rem) 8px minmax(0, 1fr);
  gap: 10px; align-items: center; padding: 8px 0;
  border-bottom: 1px solid var(--border);
}}
.timeline-item:last-child {{ border-bottom: 0; }}
.timeline-time {{ color: var(--muted); font-size: 11px; }}
.timeline-state {{ font-size: 12.5px; color: var(--muted); overflow-wrap: anywhere; }}
.timeline-item.current .timeline-state {{ color: var(--fg); font-weight: 650; }}
.timeline-empty {{ color: var(--muted); font-size: 12.5px; padding: 8px 0; }}
.table-wrap {{
  max-width: 100%; overflow: auto; scrollbar-width: thin;
  scrollbar-color: var(--border-strong) transparent;
}}
.probes-panel .table-wrap {{ max-height: 430px; }}
table {{ width: 100%; border-collapse: collapse; }}
.data-table th {{
  position: sticky; top: 0; z-index: 1; padding: 0 8px 8px;
  background: var(--surface); border-bottom: 1px solid var(--border-strong);
  color: var(--muted); font-size: 11.5px; font-weight: 500; text-align: left;
  white-space: nowrap;
}}
.data-table td {{
  padding: 9px 8px; border-bottom: 1px solid var(--border);
  vertical-align: top; font-size: 12px; line-height: 1.45;
}}
.data-table tbody tr:last-child td {{ border-bottom: 0; }}
.data-table th:first-child, .data-table td:first-child {{ padding-left: 0; }}
.data-table th:last-child, .data-table td:last-child {{ padding-right: 0; }}
.data-table .num {{ text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }}
.status-cell {{ white-space: nowrap; }}
.status-cell .dot {{ margin-right: 6px; vertical-align: 1px; }}
.status-text {{ font-size: 12px; }}
.probe-name {{ color: var(--muted); white-space: nowrap; }}
.probe-detail {{ color: var(--fg); overflow-wrap: anywhere; }}
.node-list {{ display: flex; flex-direction: column; }}
.node-row {{
  display: grid; grid-template-columns: minmax(7.2rem, auto) minmax(0, 1fr) auto;
  gap: 8px 14px; align-items: baseline; padding: 9px 0;
  border-bottom: 1px solid var(--border);
}}
.node-row:last-child {{ border-bottom: 0; }}
.node-name {{ color: var(--fg); white-space: nowrap; }}
.node-detail {{ display: flex; flex-wrap: wrap; gap: 4px 10px; align-items: baseline; min-width: 0; }}
.node-status {{ color: var(--muted); font-size: 12px; white-space: nowrap; }}
.node-guard {{ color: var(--muted); font-size: 11.5px; white-space: nowrap; }}
.raw-line {{ padding: 6px 0; overflow-wrap: anywhere; }}
.runs {{ display: flex; flex-direction: column; gap: 2px; }}
.run-row {{
  display: flex; justify-content: space-between; align-items: center; gap: 10px;
  padding: 8px 10px; margin: 0 -10px; border-radius: 8px; color: var(--fg);
  text-decoration: none;
}}
.run-row:hover {{ background: var(--surface-2); text-decoration: none; }}
.run-row.selected {{ background: var(--surface-2); color: var(--accent); }}
.run-key {{ font-family: var(--mono); font-size: 11.5px; overflow-wrap: anywhere; }}
.run-state {{
  display: inline-flex; align-items: center; gap: 6px; color: var(--muted);
  font-size: 11.5px; white-space: nowrap;
}}
.muted {{ color: var(--muted); }}
.mono {{ font-family: var(--mono); }}
.empty-state {{ color: var(--muted); font-size: 12.5px; padding: 4px 0; }}
.log-panel pre {{
  margin: 0; padding: 14px 16px; max-height: 460px; overflow: auto;
  background: var(--surface-3); border: 1px solid var(--border); border-radius: 10px;
  white-space: pre-wrap; word-break: break-word; font: 12px/1.55 var(--mono);
  color: var(--fg); scrollbar-width: thin; scrollbar-color: var(--border-strong) transparent;
}}
pre::-webkit-scrollbar, .table-wrap::-webkit-scrollbar {{ width: 8px; height: 8px; }}
pre::-webkit-scrollbar-thumb, .table-wrap::-webkit-scrollbar-thumb {{
  background: var(--border-strong); border-radius: 4px;
}}
pre::-webkit-scrollbar-track, .table-wrap::-webkit-scrollbar-track {{ background: transparent; }}
@media (max-width: 1100px) {{
  .layout {{
    grid-template-columns: minmax(0, 1fr);
    grid-template-areas: "timeline" "side" "probes" "metrics" "cluster" "log";
  }}
}}
@media (max-width: 640px) {{
  .page {{ padding: 16px 14px 28px; }}
  .status-band {{ padding: 14px; }}
  .state-word {{ font-size: 20px; }}
  .facts {{ gap: 8px 18px; }}
  .node-row {{ grid-template-columns: minmax(0, 1fr); gap: 3px; }}
  .node-guard {{ white-space: normal; }}
  .field-list dd {{ text-align: left; }}
  .probes-table thead {{ display: none; }}
  .probes-table, .probes-table tbody, .probes-table tr, .probes-table td {{ display: block; }}
  .probes-table tr {{
    display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 3px 10px;
    padding: 10px 0; border-bottom: 1px solid var(--border);
  }}
  .probes-table tr:last-child {{ border-bottom: 0; }}
  .probes-table td {{ border: 0; padding: 0; }}
  .probes-table .status-cell {{ grid-column: 1; }}
  .probes-table .probe-name {{ grid-column: 2; white-space: normal; }}
  .probes-table .probe-detail {{ grid-column: 1 / -1; color: var(--muted); padding-top: 2px; }}
  .metrics-table thead {{ display: none; }}
  .metrics-table, .metrics-table tbody, .metrics-table tr, .metrics-table td {{ display: block; }}
  .metrics-table tr {{
    display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 3px 14px;
    padding: 10px 0; border-bottom: 1px solid var(--border);
  }}
  .metrics-table tr:last-child {{ border-bottom: 0; }}
  .metrics-table td {{ border: 0; padding: 0; }}
  .metrics-table td:first-child {{ grid-column: 1 / -1; color: var(--muted); }}
  .metrics-table td.num {{ text-align: left; white-space: normal; }}
  .metrics-table td.num::before {{
    content: attr(data-label) " "; color: var(--muted); font-size: 11.5px;
  }}
}}
@media (prefers-reduced-motion: reduce) {{
  .state-dot.active {{ animation: none; }}
}}
</style>
</head>
<body>
<div class="page">
  <header class="topbar">
    <div class="identity">
      <h1>Spark Upgrade Dashboard</h1>
      <div class="run-line">{title}</div>
    </div>
    <div class="meta" aria-label="Refresh status">
      <span class="meta-item"><span class="dot ok" aria-hidden="true"></span>auto-refresh {refresh}s</span>
      <span class="meta-item mono">{esc(snap.get("generated", ""))} UTC</span>
    </div>
  </header>

  <section class="status-band" aria-label="Run status">
    <h2 class="sr-only">Run state</h2>
    <div class="state-block">
      <span class="dot state-dot {state_cls}" aria-hidden="true"></span>
      <span class="state-word">{esc(state_text)}</span>
    </div>
    <dl class="facts">
      <div><dt>elapsed</dt><dd>{esc(elapsed)}</dd></div>
      <div><dt>branch</dt><dd class="mono">{esc(git.get("branch", "?"))}</dd></div>
      <div><dt>commit</dt><dd class="mono">{esc(git.get("head", "?"))}</dd></div>
    </dl>
  </section>

  <main class="layout">
    <section class="panel timeline-panel">
      <div class="panel-head"><h2>Timeline</h2><span class="panel-meta">{stages_meta}</span></div>
      <ol class="timeline">{timeline}</ol>
    </section>

    <aside class="panel side-panel" aria-label="Run context">
      <section class="side-section">
        <div class="panel-head"><h2>Model API</h2></div>
        {model_html}
      </section>
      <section class="side-section">
        <div class="panel-head"><h2>Hold</h2></div>
        {hold_html}
      </section>
      <section class="side-section">
        <div class="panel-head"><h2>Checks</h2></div>
        <dl class="field-list">
          <div><dt>doctor</dt><dd>{doctor_html}</dd></div>
          <div><dt>bench</dt><dd>{bench_html}</dd></div>
        </dl>
      </section>
      <section class="side-section">
        <div class="panel-head"><h2>Recent runs</h2></div>
        <nav class="runs" aria-label="Recent runs">{runs_html}</nav>
      </section>
    </aside>

    <section class="panel probes-panel">
      <div class="panel-head"><h2>Probes</h2><span class="panel-meta">{probe_meta}</span></div>
      {probes_html}
    </section>

    <section class="panel metrics-panel">
      <div class="panel-head"><h2>{esc(metrics_title)}</h2><span class="panel-meta">latest sample</span></div>
      {metrics_html}
    </section>

    <section class="panel cluster-panel">
      <div class="panel-head"><h2>Cluster</h2></div>
      <div class="node-list">{cluster_html}</div>
    </section>

    <section class="panel log-panel">
      <div class="panel-head"><h2>Latest log</h2><span class="panel-meta">{log_meta}</span></div>
      <pre id="log" aria-label="Latest log output">{log_html}</pre>
    </section>
  </main>
</div>
<script>const log = document.getElementById("log"); if (log) log.scrollTop = log.scrollHeight;</script>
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
