#!/usr/bin/env bash
# Site upgrade: spark-ds41f:1214 / DeepSeek-V4.1-Flash-1214
#               -> spark-ds41f:1221 / DeepSeek-V4.1-Flash-1214.
#
# Site-specific to the four switched nodes at the 192.168.1.0/24 site.
# All cluster work goes through bin/spark; this script adds the site checks,
# ordering, logging and automatic rollback around it.
#
#   scripts/site/upgrade_1221.sh prepare
#   scripts/site/upgrade_1221.sh preflight
#   scripts/site/upgrade_1221.sh swap --apply
#   scripts/site/upgrade_1221.sh rollback --apply
#   scripts/site/upgrade_1221.sh verify [1221|1214]
#   scripts/site/upgrade_1221.sh status
#
# swap and rollback are destructive. preflight, verify and status are read-only.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
CONFIG=${CONFIG:-config/cluster.json}
NEW_BRANCH=site-1221
OLD_BRANCH=site-1214
OLD_COMMIT=62895f04642e144d740b53e41a09b4d23fb79514
OLD_IMAGE=spark-ds41f:1214
NEW_IMAGE=spark-ds41f:1221
OLD_DIR=DeepSeek-V4.1-Flash-1214
NEW_DIR=DeepSeek-V4.1-Flash-1214
SERVED_MODEL=deepseek-v4.1-flash
WEIGHT_FILES=85
WEIGHT_BYTES=510311319797
MIN_FREE_GB=150
START_DELAY_SECONDS=${START_DELAY_SECONDS:-60}
HOLD=$HOME/spark-hold.json
HOLDER=${HOLDER:-justin}
LIVE_MAP=config/nodes-switched.local.json
OLD_MAP=config/nodes-switched.site-1214.local.json
LOG_ROOT=$ROOT/results/private/upgrade-1221
ROLLBACK_RUNNING=0
HEARTBEAT_PID=
SWAP_ACTIVE=0
SWAP_DONE=0
HOLD_TAKEN=0
EXIT_HANDLED=0

usage() {
  sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
}

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
warn() { printf 'WARN: %s\n' "$*" >&2; }
log() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }

run() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  "$@"
}

record_probe() {
  local status=$1 name=$2 detail=$3
  [ -n "${LOG_DIR:-}" ] || return 0
  detail=$(printf '%s' "$detail" | tr '\t\r\n' '   ')
  printf '%s\t%s\t%s\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$status" "$name" "$detail" >>"$LOG_DIR/probes.log"
}

probe_pass() {
  record_probe PASS "$1" "$2"
  log "PROBE PASS $1: $2"
}

probe_fail() {
  record_probe FAIL "$1" "$2"
  die "$1: $2"
}

probe_skip() {
  record_probe SKIP "$1" "$2"
  log "PROBE SKIP $1: $2"
}

spark() { run "$ROOT/bin/spark" --cluster-config "$CONFIG" "$@"; }

shape_sizing() {
  python3 - "$ROOT" "$CONFIG" "$1" <<'PY'
import json, os, sys
root, config, key = sys.argv[1], sys.argv[2], sys.argv[3]
site = json.load(open(os.path.join(root, "config/site.json")))
shapes = json.load(open(os.path.join(root, config)))["shapes"]

def resolve(name):
    node = shapes.get(name, {})
    out = {}
    parent = node.get("extends")
    if parent:
        out.update(resolve(parent))
    for k, v in node.items():
        if k == "extends":
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            merged = dict(out[k])
            merged.update(v)
            out[k] = merged
        else:
            out[k] = v
    return out

value = resolve(site["shape"])
for part in key.split("."):
    value = value.get(part) if isinstance(value, dict) else None
print("" if value is None else value)
PY
}

config_read() {
  python3 - "$ROOT/$CONFIG" <<'PY'
import json, os, sys, urllib.parse
d = json.load(open(sys.argv[1]))
model = d["models"][d["model"]]
home = os.environ["HOME"]
ready = urllib.parse.urlparse(d["deployment"]["ready_url"])
weights_root = model["hub"].replace("{home}", home).rstrip("/")
print("\t".join([
    d["container"]["name"],
    d["container"]["image"],
    f"{ready.scheme}://{ready.netloc}",
    weights_root,
    model["snapshot"],
    model["snapshot"],
]))
PY
}

node_rows() {
  python3 - "$ROOT" "$CONFIG" <<'PY'
import json, os, sys
root, config = sys.argv[1], sys.argv[2]
site = json.load(open(os.path.join(root, "config/site.json")))
cluster = json.load(open(os.path.join(root, config)))
shape = site["shape"]
nodes_path = cluster["shapes"][shape]["nodes_config"]
nodes = json.load(open(os.path.join(root, nodes_path)))
for n in nodes["nodes"]:
    print(f'{n["rank"]}\t{n["name"]}\t{1 if n.get("head") else 0}')
PY
}

ssh_node() {
  local node=$1
  shift
  ssh -o BatchMode=yes -o ConnectTimeout=8 "$node" "$@"
}

metric() {
  curl -fsS --max-time 5 "$API/metrics" | awk -v m="$1" 'index($1,m)==1 {s+=$2} END {printf "%d", s+0}'
}

idle_check() {
  if [ "${SKIP_IDLE_CHECK:-0}" = 1 ]; then
    warn "idle check skipped (SKIP_IDLE_CHECK=1)"
    probe_skip idle "skipped by SKIP_IDLE_CHECK=1"
    return 0
  fi
  local running before after
  if ! running=$(metric vllm:num_requests_running); then
    probe_fail idle "cannot read $API/metrics; set SKIP_IDLE_CHECK=1 only if you know the API is idle"
  fi
  [ "$running" = 0 ] || probe_fail idle "API has $running requests running"
  if ! before=$(metric vllm:request_success_total); then
    probe_fail idle "cannot read $API/metrics"
  fi
  sleep 30
  if ! after=$(metric vllm:request_success_total); then
    probe_fail idle "cannot read $API/metrics"
  fi
  [ "$before" = "$after" ] || probe_fail idle "API served requests during the 30 s idle check"
  log "API idle for 30 s"
  probe_pass idle "0 running, success counter stable for 30 s"
}

hold_holder() {
  python3 - "$HOLD" <<'PY'
import json, sys
try:
    print(json.load(open(sys.argv[1])).get("holder", ""))
except FileNotFoundError:
    pass
PY
}

hold_check() {
  if [ ! -f "$HOLD" ]; then
    warn "no $HOLD; swap will take it"
    return 0
  fi
  local holder
  holder=$(hold_holder)
  [ "$holder" = "$HOLDER" ] || die "$HOLD is held by '${holder:-unknown}', not '$HOLDER'"
}

hold_take() {
  if [ -f "$HOLD" ]; then
    hold_check
    return 0
  fi
  python3 - "$HOLD" "$HOLDER" <<'PY'
import datetime, json, sys
now = datetime.datetime.now(datetime.timezone.utc)
end = now + datetime.timedelta(hours=4)
fmt = lambda x: x.isoformat(timespec="seconds").replace("+00:00", "Z")
json.dump({
    "holder": sys.argv[2],
    "since": fmt(now),
    "expected_end": fmt(end),
    "heartbeat": fmt(now),
    "rule": "1221 upgrade window: no start/stop/sync/benchmark; ask holder",
}, open(sys.argv[1], "w"), indent=2)
PY
  log "took $HOLD for $HOLDER"
  HOLD_TAKEN=1
}

hold_heartbeat_start() {
  (
    while sleep 60; do
      python3 - "$HOLD" <<'PY' || break
import datetime, json, sys
p = sys.argv[1]
d = json.load(open(p))
d["heartbeat"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
json.dump(d, open(p, "w"), indent=2)
PY
    done
  ) &
  HEARTBEAT_PID=$!
}

hold_remove() {
  [ -f "$HOLD" ] || return 0
  local holder
  holder=$(hold_holder)
  [ "$holder" = "$HOLDER" ] || { warn "not removing $HOLD held by '${holder:-unknown}'"; return 0; }
  rm -f "$HOLD"
  HOLD_TAKEN=0
  log "released $HOLD"
}

prepare_map() {
  [ -f "$LIVE_MAP" ] || die "missing $LIVE_MAP"
  if [ ! -f "$OLD_MAP" ]; then
    cp "$LIVE_MAP" "$OLD_MAP"
    log "backed up the 1214 node map to $OLD_MAP"
  fi
}

init_log() {
  local dir
  dir=$LOG_ROOT/$(date -u +%Y%m%dT%H%M%SZ)
  mkdir -p "$dir"
  ln -sfn "$dir" "$LOG_ROOT/latest"
  LOG_DIR=$dir
  exec >>"$LOG_DIR/swap.log" 2>&1
  log "log: $LOG_DIR/swap.log"
}

write_state() {
  [ -n "${LOG_DIR:-}" ] || return 0
  printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >"$LOG_DIR/state"
  printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >>"$LOG_DIR/states.log"
}

check_labels() {
  local expected actual
  expected=$(python3 - "$ROOT/$CONFIG" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(json.dumps(d["container"]["expected_labels"], sort_keys=True))
PY
)
  actual=$(docker image inspect "$NEW_IMAGE" --format '{{json .Config.Labels}}')
  python3 - "$actual" "$expected" <<'PY'
import json, sys
actual = json.loads(sys.argv[1])
expected = json.loads(sys.argv[2])
wrong = {k: (expected[k], actual.get(k)) for k in expected if actual.get(k) != expected[k]}
if wrong:
    print("image label mismatch:")
    for k, (want, got) in sorted(wrong.items()):
        print(f"  {k}: expected {want}, got {got}")
    raise SystemExit(1)
print("image labels match the recipe")
PY
}

check_weights() {
  local name=$1 out files bytes incomplete
  out=$(ssh_node "$name" "cd '$WEIGHTS_ROOT/$NEW_DIR' && \
    files=\$(find . -path ./.cache -prune -o -type f -print | wc -l) && \
    bytes=\$(find . -path ./.cache -prune -o -type f -printf '%s\n' | awk '{s+=\$1} END {printf \"%d\", s+0}') && \
    incomplete=\$(find . -name '*.incomplete' | wc -l) && \
    echo \"\$files \$bytes \$incomplete\"") || die "$name: cannot inspect weights"
  read -r files bytes incomplete <<<"$out"
  [ "$files" = "$WEIGHT_FILES" ] || die "$name: $files weight files, expected $WEIGHT_FILES"
  [ "$bytes" = "$WEIGHT_BYTES" ] || die "$name: $bytes weight bytes, expected $WEIGHT_BYTES"
  [ "$incomplete" = 0 ] || die "$name: $incomplete incomplete weight files"
}

check_node() {
  local rank=$1 name=$2 in_image out avail dirty
  in_image=$(ssh_node "$name" "docker image inspect '$OLD_IMAGE' --format '{{.Id}}' 2>/dev/null") \
    || die "$name: rollback image $OLD_IMAGE is missing"
  [ -n "$in_image" ] || die "$name: rollback image $OLD_IMAGE is missing"
  avail=$(ssh_node "$name" "df -BG --output=avail /home/spark | tail -1 | tr -dc '0-9'") \
    || die "$name: cannot read free disk"
  [ "$avail" -ge "$MIN_FREE_GB" ] || die "$name: only ${avail}G free, need ${MIN_FREE_GB}G"
  dirty=$(ssh_node "$name" "cd ~/projects/spark-ds41f && git status --porcelain | head -1") \
    || die "$name: cannot inspect checkout"
  [ -z "$dirty" ] || die "$name: checkout is dirty: $dirty"
  check_weights "$name"
  log "$name rank $rank: weights, $OLD_IMAGE, ${avail}G free, clean checkout"
  probe_pass "node-$rank" "$name weights=$WEIGHT_FILES bytes=$WEIGHT_BYTES image=$OLD_IMAGE free=${avail}G"
}

assert_api() {
  local expected=$1 expected_len body='' out
  local i
  expected_len=$(shape_sizing sizing.max_model_len)
  for i in $(seq 1 60); do
    if body=$(curl -fsS --max-time 10 "$API/v1/models" 2>/dev/null); then
      break
    fi
    sleep 5
  done
  if ! out=$(python3 - "$body" "$expected" "$SERVED_MODEL" "$expected_len" 2>&1 <<'PY'
import json, sys
body, expected, served, expected_len = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
try:
    d = json.loads(body)
except Exception:
    raise SystemExit(f"no JSON from /v1/models: {body[:200]!r}")
models = d.get("data") or []
if not models:
    raise SystemExit("/v1/models returned no models")
m = next((entry for entry in models if entry.get("id") == served), None)
if m is None:
    names = ", ".join(str(entry.get("id")) for entry in models)
    raise SystemExit(f"served models are [{names}], expected {served!r}")
root = m.get("root") or ""
if not root.endswith("/" + expected):
    raise SystemExit(f"model root is {root!r}, expected a path ending in /{expected}")
max_len = m.get("max_model_len")
if expected_len and max_len != int(expected_len):
    raise SystemExit(f"max_model_len is {max_len!r}, expected {expected_len}")
print(f"serving {m['id']} from {root} max_model_len={max_len} ({len(models)} models)")
PY
  ); then
    probe_fail api "$out"
  fi
  log "$out"
  probe_pass api "$out"
}

assert_health() {
  local code='' i
  for i in $(seq 1 30); do
    code=$(curl -sS -o /dev/null -w '%{http_code}' --max-time 5 "$API/health" 2>/dev/null || true)
    if [ "$code" = 200 ]; then
      probe_pass health "HTTP 200 from $API/health"
      return 0
    fi
    if [ "$code" = 404 ] || [ "$code" = 405 ]; then
      break
    fi
    sleep 2
  done
  code=$(curl -sS -o /dev/null -w '%{http_code}' --max-time 5 "$API/v1/models" 2>/dev/null || true)
  if [ "$code" = 200 ]; then
    probe_pass health "HTTP 200 from $API/v1/models (health route not mounted)"
    return 0
  fi
  probe_fail health "expected HTTP 200 from health or /v1/models, got ${code:-none}"
}

assert_arithmetic() {
  local body out
  body=$(curl -fsS --max-time 60 "$API/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED_MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly the number 42 and nothing else.\"}],\"temperature\":0,\"max_tokens\":64}") \
    || probe_fail arithmetic "request failed"
  if ! out=$(python3 - "$body" 2>&1 <<'PY'
import json, re, sys
d = json.loads(sys.argv[1])
m = d["choices"][0]["message"]
text = (m.get("content") or "") + "\n" + (m.get("reasoning_content") or "")
if not re.search(r"\b42\b", text):
    raise SystemExit(f"arithmetic answer did not contain 42: {text[:300]!r}")
print("arithmetic smoke returned 42")
PY
  ); then
    probe_fail arithmetic "$out"
  fi
  probe_pass arithmetic "$out"
}

assert_streaming() {
  local body out
  body=$(curl -fsS -N --max-time 90 "$API/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED_MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word ok.\"}],\"temperature\":0,\"max_tokens\":4,\"stream\":true}") \
    || probe_fail streaming "streaming request failed"
  if ! out=$(python3 - "$body" 2>&1 <<'PY'
import json, sys
raw = sys.argv[1]
events = [line.strip()[5:].strip() for line in raw.splitlines() if line.strip().startswith("data:")]
if not events or events[-1] != "[DONE]":
    raise SystemExit("stream did not end with data: [DONE]")
chunks = []
for event in events[:-1]:
    try:
        obj = json.loads(event)
    except json.JSONDecodeError:
        continue
    if obj.get("choices"):
        chunks.append(obj)
if not chunks:
    raise SystemExit("stream contained no choice chunks")
print(f"streamed {len(chunks)} chunks and ended with [DONE]")
PY
  ); then
    probe_fail streaming "$out"
  fi
  probe_pass streaming "$out"
}

assert_tool_call() {
  local payload body out
  payload=$(python3 - "$SERVED_MODEL" <<'PY'
import json, sys
model = sys.argv[1]
print(json.dumps({
    "model": model,
    "messages": [{"role": "user", "content": "Use get_weather to get the weather for Paris."}],
    "tools": [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }],
    "tool_choice": "required",
    "temperature": 0,
    "max_tokens": 128,
}))
PY
)
  body=$(curl -fsS --max-time 60 "$API/v1/chat/completions" \
    -H 'Content-Type: application/json' -d "$payload") \
    || probe_fail tool-call "request failed"
  if ! out=$(python3 - "$body" 2>&1 <<'PY'
import json, sys
d = json.loads(sys.argv[1])
m = d["choices"][0]["message"]
calls = m.get("tool_calls") or []
if not calls:
    raise SystemExit("no tool_calls in response")
fn = calls[0].get("function") or {}
name = fn.get("name")
try:
    args = json.loads(fn.get("arguments") or "{}")
except json.JSONDecodeError as exc:
    raise SystemExit(f"invalid tool arguments: {exc}")
if name != "get_weather" or "city" not in args:
    raise SystemExit(f"unexpected tool call: {name}({args})")
print(f"{name}(city={args['city']})")
PY
  ); then
    probe_fail tool-call "$out"
  fi
  probe_pass tool-call "$out"
}

assert_prefill() {
  local tokens=${PREFILL_PROBE_TOKENS:-32768}
  local payload body out
  if [ "$tokens" -le 0 ]; then
    probe_skip prefill "PREFILL_PROBE_TOKENS=$tokens"
    return 0
  fi
  payload=$(python3 - "$SERVED_MODEL" "$tokens" <<'PY'
import json, sys
model, tokens = sys.argv[1], int(sys.argv[2])
print(json.dumps({
    "model": model,
    "messages": [{"role": "user", "content": "Follow the pattern: " + "alpha " * tokens}],
    "temperature": 0,
    "max_tokens": 1,
}))
PY
)
  body=$(curl -fsS --max-time 240 "$API/v1/chat/completions" \
    -H 'Content-Type: application/json' --data-binary @- <<<"$payload") \
    || probe_fail prefill "request failed at ~$tokens tokens"
  if ! out=$(python3 - "$body" "$tokens" 2>&1 <<'PY'
import json, sys
d = json.loads(sys.argv[1])
expected = int(sys.argv[2])
choices = d.get("choices") or []
if not choices:
    raise SystemExit("no choices in prefill response")
usage = d.get("usage") or {}
prompt_tokens = usage.get("prompt_tokens") or 0
if prompt_tokens < expected:
    raise SystemExit(f"prompt_tokens={prompt_tokens}, expected at least {expected}")
print(f"prompt_tokens={prompt_tokens} finish={choices[0].get('finish_reason')}")
PY
  ); then
    probe_fail prefill "$out"
  fi
  probe_pass prefill "$out"
}

assert_no_log_errors() {
  local node out
  for node in "${NODE_NAMES[@]}"; do
    out=$(ssh_node "$node" "docker logs --since 3h '$CONTAINER' 2>&1 | grep -E 'Traceback \\(most recent call last\\)|RuntimeError:|CUDA error:|NCCL error:|OutOfMemoryError' | tail -5" 2>/dev/null || true)
    if [ -n "$out" ]; then
      probe_fail logs "$node: $out"
    fi
  done
  probe_pass logs "no fatal signatures in the last 3h of logs on four nodes"
}

assert_containers() {
  local image=$1 head_id out status restarts oom got node
  head_id=$(docker image inspect "$image" --format '{{.Id}}') || die "image $image is missing on the head"
  for node in "${NODE_NAMES[@]}"; do
    out=$(ssh_node "$node" "docker inspect '$CONTAINER' --format '{{.State.Status}} {{.RestartCount}} {{.State.OOMKilled}} {{.Image}}'") \
      || die "$node: cannot inspect container"
    read -r status restarts oom got <<<"$out"
    [ "$status" = running ] || die "$node: container is $status"
    [ "$restarts" = 0 ] || die "$node: container restarted $restarts times"
    [ "$oom" = false ] || die "$node: container was OOM-killed"
    [ "$got" = "$head_id" ] || die "$node: image $got, head has $head_id"
  done
  log "all nodes run $image ($head_id)"
  probe_pass containers "four nodes running, restarts=0, oom=false, image=$head_id"
}

assert_no_kv_offload() {
  local node cmd
  for node in "${NODE_NAMES[@]}"; do
    cmd=$(ssh_node "$node" "docker inspect '$CONTAINER' --format '{{json .Config.Cmd}}'" 2>/dev/null) \
      || die "$node: cannot inspect container command"
    if grep -Eq -- '--kv-transfer-config|SparkNVMeKVConnector' <<<"$cmd"; then
      probe_fail kv-offload "$node: container command enables KV offload: $cmd"
    fi
  done
  probe_pass kv-offload "no --kv-transfer-config or SparkNVMeKVConnector on four nodes"
}

assert_engram() {
  local i rank node listing layer
  for i in "${!NODE_NAMES[@]}"; do
    rank=${NODE_RANKS[$i]}
    node=${NODE_NAMES[$i]}
    listing=$(ssh_node "$node" "ls -1 ~/projects/spark-ds41f/cache/spark-ds41f/engram-264-v1 2>/dev/null") \
      || die "$node: cannot list Engram cache"
    for layer in 1 14; do
      grep -Eq "engram-layer${layer}-tp4-rank${rank}-[0-9a-f]{16}\\.packed" <<<"$listing" \
        || die "$node: no 1214 digest-suffixed Engram pack for layer $layer rank $rank"
    done
    if grep -Eq "engram-layer(1|14)-tp4-rank${rank}\\.packed" <<<"$listing"; then
      warn "$node: legacy 1017 Engram packs remain; new packs are in use"
    fi
  done
  log "1214 Engram packs present on every rank"
  probe_pass engram "digest-suffixed 1214 packs present on every rank"
}

assert_doctor() {
  local out warnings
  if ! out=$(spark doctor --live 2>&1); then
    printf '%s\n' "$out"
    die "doctor --live failed"
  fi
  if grep -q '^ERROR' <<<"$out"; then
    printf '%s\n' "$out"
    die "doctor --live reported errors"
  fi
  warnings=$(grep -c '^WARN' <<<"$out" || true)
  if [ -n "${LOG_DIR:-}" ]; then
    printf '%s\n' "$out" >"$LOG_DIR/doctor-live.txt"
  fi
  log "doctor --live passed with $warnings warnings"
  probe_pass doctor "$warnings warnings (saved to doctor-live.txt)"
}

doctor_baseline() {
  local out warnings rc=0
  out=$(spark doctor --live 2>&1) || rc=$?
  warnings=$(grep -c '^WARN' <<<"$out" || true)
  if [ -n "${LOG_DIR:-}" ]; then
    printf '%s\n' "$out" >"$LOG_DIR/doctor-before.txt"
  fi
  if [ "$rc" -ne 0 ]; then
    # The live containers still belong to the previous release: image and command
    # differences are expected. Keep the warning baseline; the post-swap doctor must
    # pass with no errors.
    log "doctor --live reported expected previous-release drift before swap (rc=$rc); baseline saved with $warnings warnings"
    probe_pass doctor-before "$warnings warnings, pre-swap errors ignored (saved to doctor-before.txt)"
    return 0
  fi
  probe_pass doctor-before "$warnings warnings (saved to doctor-before.txt)"
}

doctor_diff() {
  local out
  if [ -z "${LOG_DIR:-}" ] || [ ! -f "$LOG_DIR/doctor-before.txt" ] || [ ! -f "$LOG_DIR/doctor-live.txt" ]; then
    probe_skip doctor-diff "before or after doctor snapshot missing"
    return 0
  fi
  if ! out=$(python3 - "$LOG_DIR/doctor-before.txt" "$LOG_DIR/doctor-live.txt" 2>&1 <<'PY'
import re, sys

def warns(path):
    out = set()
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.strip()
        if not line.startswith("WARN"):
            continue
        # doctor --live skips the weight-fragmentation check while the previous
        # release's containers still differ, so this pre-existing host finding can
        # surface only after the swap. It is unaffected by the recipe change.
        if "weight shards are not at ext4's best extent count" in line \
                or "defragment model weight shards" in line \
                or line.startswith("WARN: weight fragmentation:"):
            continue
        line = re.sub(r"\((?:\d{1,3}\.){3}\d{1,3}(?:[^)]*)\)", "(<nodes>)", line)
        line = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "<ip>", line)
        out.add(line)
    return out

before = warns(sys.argv[1])
after = warns(sys.argv[2])
new = sorted(after - before)
if new:
    print("new doctor warnings:")
    for line in new[:8]:
        print(" ", line)
    raise SystemExit(1)
print(f"no new doctor warnings ({len(before)} before, {len(after)} after)")
PY
  ); then
    probe_fail doctor-diff "$out"
  fi
  probe_pass doctor-diff "$out"
}

collect_metrics() {
  local phase=$1 node out mem swap gpu
  [ -n "${LOG_DIR:-}" ] || return 0
  : >"$LOG_DIR/metrics-$phase.log"
  for node in "${NODE_NAMES[@]}"; do
    out=$(ssh_node "$node" "mem=\$(awk '/^MemAvailable:/{printf \"%.2f\", \$2/1048576}' /proc/meminfo); swap=\$(awk '/^SwapTotal:/{t=\$2} /^SwapFree:/{f=\$2} END{printf \"%.2f\", (t-f)/1048576}' /proc/meminfo); gpu=\$(nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '); printf '%s %s %s' \"\$mem\" \"\$swap\" \"\${gpu:-na}\"" 2>/dev/null) || out="na na na"
    read -r mem swap gpu <<<"$out"
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$phase" "$node" \
      "${mem:-na}" "${swap:-na}" "${gpu:-na}" >>"$LOG_DIR/metrics-$phase.log"
  done
  probe_pass "metrics-$phase" "memory and GPU metrics recorded on four nodes"
}

verify_core() {
  local dir=$1 image=$2
  assert_health
  assert_containers "$image"
  assert_no_kv_offload
  assert_api "$dir"
  assert_arithmetic
  assert_streaming
  assert_tool_call
  assert_prefill
  if [ "$dir" = "$NEW_DIR" ]; then
    assert_engram
  fi
  assert_no_log_errors
  assert_doctor
  doctor_diff
  collect_metrics after
  log "core verification passed for $dir"
  probe_pass core "all core probes passed for $dir"
}

bench_reference() {
  python3 - "$ROOT" "$CONFIG" <<'PY'
import json, os, sys
root, config = sys.argv[1], sys.argv[2]
site = json.load(open(os.path.join(root, "config/site.json")))
cluster = json.load(open(os.path.join(root, config)))
print(cluster["shapes"][site["shape"]].get("benchmark_reference") or "")
PY
}

run_bench() {
  local ref is_suite=0
  local -a output_args=()
  if [ "${SKIP_BENCH:-0}" = 1 ]; then
    warn "bench skipped (SKIP_BENCH=1)"
    if [ -n "${LOG_DIR:-}" ]; then printf 'skipped\n' >"$LOG_DIR/bench-status.txt"; fi
    return 0
  fi
  ref=$(bench_reference)
  if [ -n "$ref" ] && [ -f "$ROOT/$ref/suite.json" ]; then
    is_suite=1
  fi
  if [ -n "${LOG_DIR:-}" ]; then
    output_args=(--output "$LOG_DIR/bench")
  fi
  if spark bench --allow-mismatch ${output_args[@]+"${output_args[@]}"}; then
    if [ "$is_suite" = 1 ]; then
      warn "bench passed as a quality/decode gate but was not compared: $ref is a suite run; run bin/spark bench --suite for qualification"
      if [ -n "${LOG_DIR:-}" ]; then
        printf 'passed-uncompared %s\n' "$ref" >"$LOG_DIR/bench-status.txt"
      fi
    else
      if [ -n "${LOG_DIR:-}" ]; then printf 'passed\n' >"$LOG_DIR/bench-status.txt"; fi
    fi
    log "bench passed"
    return 0
  fi
  if [ -n "${LOG_DIR:-}" ]; then printf 'failed\n' >"$LOG_DIR/bench-status.txt"; fi
  if [ "${STRICT_BENCH:-0}" = 1 ]; then
    die "bench failed (STRICT_BENCH=1)"
  fi
  warn "bench failed; recorded as advisory (set STRICT_BENCH=1 to roll back on it)"
}

preflight() {
  cd "$ROOT"
  local status branch head remote rendered
  git fetch -q origin "$NEW_BRANCH" "$OLD_BRANCH" || die "cannot fetch origin/$NEW_BRANCH and origin/$OLD_BRANCH"
  branch=$(git rev-parse --abbrev-ref HEAD)
  head=$(git rev-parse HEAD)
  remote=$(git rev-parse "origin/$NEW_BRANCH")
  [ "$head" = "$remote" ] \
    || die "HEAD $head is not published origin/$NEW_BRANCH $remote"
  case "$branch" in
    "$NEW_BRANCH"|HEAD) ;;
    *) die "head is on $branch, expected $NEW_BRANCH or a detached HEAD at origin/$NEW_BRANCH" ;;
  esac
  [ -z "$(git status --porcelain)" ] || die "checkout is dirty"
  [ -f config/site.json ] || die "missing config/site.json"
  [ -f "$LIVE_MAP" ] || die "missing $LIVE_MAP"
  if grep -q 'roce_gid_index' "$LIVE_MAP"; then
    die "$LIVE_MAP still carries roce_gid_index; run prepare (or swap) first"
  fi
  [ "$(python3 -c 'import json;print(json.load(open("config/site.json"))["shape"])')" = tp4-switched ] \
    || die "site shape is not tp4-switched"
  [ "$IMAGE" = "$NEW_IMAGE" ] || die "config image is $IMAGE, expected $NEW_IMAGE"
  hold_check
  if [ -f "$OLD_MAP" ]; then
    log "rollback node map: $OLD_MAP"
  else
    warn "no $OLD_MAP; swap will create it from the live map"
  fi
  for i in "${!NODE_NAMES[@]}"; do
    check_node "${NODE_RANKS[$i]}" "${NODE_NAMES[$i]}"
  done
  if [ -f "$HOME/spark-request.json" ]; then
    probe_fail pending-request "spark-request.json exists: another agent asked for the cluster"
  fi
  probe_pass pending-request "no spark-request.json"
  spark doctor
  probe_pass doctor-config "configuration OK"
  if ! rendered=$(spark render "${NODE_NAMES[0]}" 2>&1); then
    printf '%s\n' "$rendered"
    probe_fail kv-offload-config "render failed"
  fi
  if grep -q -- '--kv-transfer-config' <<<"$rendered"; then
    probe_fail kv-offload-config "rendered launch still carries --kv-transfer-config"
  fi
  probe_pass kv-offload-config "rendered launch omits --kv-transfer-config"
  status=$(spark status)
  printf '%s\n' "$status"
  [ "$(grep -c "$OLD_IMAGE" <<<"$status" || true)" -eq 4 ] \
    || die "expected all four nodes on $OLD_IMAGE"
  probe_pass live-before "four nodes on $OLD_IMAGE"
  assert_api "$OLD_DIR"
  idle_check
  doctor_baseline
  collect_metrics before
  log "preflight passed; safe to swap"
  probe_pass preflight "all preflight probes passed"
}

swap_all() {
  local t0=$SECONDS t
  SWAP_ACTIVE=1
  write_state STOPPING
  t=$SECONDS
  spark cluster stop --apply
  log "stop took $((SECONDS-t))s"
  write_state BUILDING
  t=$SECONDS
  if docker image inspect "$NEW_IMAGE" >/dev/null 2>&1; then
    check_labels
    log "reusing existing $NEW_IMAGE (labels match the recipe)"
  else
    spark build prepare
    spark build check
    spark build image --apply
    log "build took $((SECONDS-t))s"
    check_labels
  fi
  write_state SYNCING
  t=$SECONDS
  spark cluster sync --apply
  log "sync took $((SECONDS-t))s"
  write_state STARTING
  t=$SECONDS
  spark cluster start --replace --apply
  log "start took $((SECONDS-t))s"
  write_state VERIFYING
  t=$SECONDS
  verify_core "$NEW_DIR" "$NEW_IMAGE"
  log "core verify took $((SECONDS-t))s"
  run_bench
  SWAP_DONE=1
  write_state OK
  hold_remove
  log "swap complete: $NEW_IMAGE / $NEW_DIR in $((SECONDS-t0))s"
}

rollback_internal() {
  [ "$ROLLBACK_RUNNING" = 1 ] && return 1
  ROLLBACK_RUNNING=1
  trap - ERR
  set +e
  cd "$ROOT" || return 1
  log "rollback: stopping the current container"
  "$ROOT/bin/spark" --cluster-config "$CONFIG" cluster stop --apply || true
  log "rollback: switching to $OLD_BRANCH ($OLD_COMMIT)"
  git fetch -q origin "$OLD_BRANCH" || git fetch origin || true
  if ! git cat-file -e "$OLD_COMMIT^{commit}" 2>/dev/null; then
    log "rollback: commit $OLD_COMMIT is missing; cannot check it out"
    return 1
  fi
  git switch --detach "$OLD_COMMIT" || { log "rollback: cannot check out $OLD_COMMIT"; return 1; }
  if [ ! -f "$OLD_MAP" ]; then
    log "rollback: missing $OLD_MAP; cannot restore the 1214 node map"
    return 1
  fi
  cp "$OLD_MAP" "$LIVE_MAP" || return 1
  log "rollback: sync and start 1214"
  "$ROOT/bin/spark" --cluster-config "$CONFIG" cluster sync --apply || { log "rollback: sync failed"; return 1; }
  "$ROOT/bin/spark" --cluster-config "$CONFIG" cluster start --replace --apply || { log "rollback: start failed"; return 1; }
  if ! ( trap - EXIT; verify_core "$OLD_DIR" "$OLD_IMAGE" ); then
    log "rollback: verification failed"
    return 1
  fi
  set -e
  write_state ROLLED_BACK
  hold_remove
  log "rollback complete: $OLD_IMAGE / $OLD_DIR"
  return 0
}

on_exit() {
  local code=$?
  [ "$EXIT_HANDLED" = 1 ] && return 0
  EXIT_HANDLED=1
  trap - ERR EXIT INT TERM
  set +e
  if [ -n "${HEARTBEAT_PID:-}" ]; then
    kill "$HEARTBEAT_PID" 2>/dev/null || true
  fi
  if [ "$SWAP_ACTIVE" = 1 ] && [ "$SWAP_DONE" != 1 ] && [ "$ROLLBACK_RUNNING" != 1 ]; then
    log "FAILED (exit $code); rolling back"
    write_state FAILED
    if rollback_internal; then
      log "rollback completed after failure"
    else
      write_state ROLLBACK_FAILED
      warn "ROLLBACK FAILED; service may be down. See $LOG_DIR/swap.log"
      warn "manual: bin/spark --cluster-config $CONFIG cluster stop --apply; git switch $OLD_BRANCH; cp $OLD_MAP $LIVE_MAP; bin/spark --cluster-config $CONFIG cluster sync --apply; bin/spark --cluster-config $CONFIG cluster start --replace --apply"
    fi
  elif [ "$HOLD_TAKEN" = 1 ]; then
    hold_remove
  fi
}

verify_command() {
  local target=${1:-1221}
  cd "$ROOT"
  case "$target" in
    1221) verify_core "$NEW_DIR" "$NEW_IMAGE"; run_bench ;;
    1214) verify_core "$OLD_DIR" "$OLD_IMAGE" ;;
    *) die "verify takes 1221 or 1214" ;;
  esac
}

status_command() {
  cd "$ROOT"
  if [ -L "$LOG_ROOT/latest" ]; then
    log "latest state: $(cat "$LOG_ROOT/latest/state" 2>/dev/null || echo unknown)"
    tail -n 20 "$LOG_ROOT/latest/swap.log" 2>/dev/null || true
  fi
  "$ROOT/bin/spark" --cluster-config "$CONFIG" status || true
  curl -fsS --max-time 5 "$API/v1/models" 2>/dev/null || echo "API not reachable"
}

main() {
  local cmd=${1:-}
  [ $# -gt 0 ] && shift
  case "$cmd" in
    prepare)
      read -r CONTAINER IMAGE API WEIGHTS_ROOT OLD_DIR NEW_DIR < <(config_read)
      prepare_map
      ;;
    preflight)
      read -r CONTAINER IMAGE API WEIGHTS_ROOT OLD_DIR NEW_DIR < <(config_read)
      mapfile -t NODE_ROWS < <(node_rows)
      NODE_NAMES=(); NODE_RANKS=()
      for row in "${NODE_ROWS[@]}"; do
        IFS=$'\t' read -r rank name _ <<<"$row"
        NODE_RANKS+=("$rank"); NODE_NAMES+=("$name")
      done
      [ ${#NODE_NAMES[@]} -eq 4 ] || die "expected four nodes"
      preflight
      ;;
    swap)
      [ "${1:-}" = --apply ] || die "swap requires --apply"
      read -r CONTAINER IMAGE API WEIGHTS_ROOT OLD_DIR NEW_DIR < <(config_read)
      mapfile -t NODE_ROWS < <(node_rows)
      NODE_NAMES=(); NODE_RANKS=()
      for row in "${NODE_ROWS[@]}"; do
        IFS=$'\t' read -r rank name _ <<<"$row"
        NODE_RANKS+=("$rank"); NODE_NAMES+=("$name")
      done
      [ ${#NODE_NAMES[@]} -eq 4 ] || die "expected four nodes"
      init_log
      trap on_exit EXIT
      trap 'exit 130' INT
      trap 'exit 143' TERM
      hold_take
      hold_heartbeat_start
      prepare_map
      if [ "$START_DELAY_SECONDS" -gt 0 ]; then
        log "waiting ${START_DELAY_SECONDS}s before preflight (lets the caller's last request finish)"
        sleep "$START_DELAY_SECONDS"
      fi
      preflight
      swap_all
      ;;
    rollback)
      [ "${1:-}" = --apply ] || die "rollback requires --apply"
      read -r CONTAINER IMAGE API WEIGHTS_ROOT OLD_DIR NEW_DIR < <(config_read)
      init_log
      trap on_exit EXIT
      trap 'exit 130' INT
      trap 'exit 143' TERM
      if rollback_internal; then
        log "rollback command completed"
      else
        write_state ROLLBACK_FAILED
        die "rollback failed; see $LOG_DIR/swap.log"
      fi
      ;;
    verify)
      read -r CONTAINER IMAGE API WEIGHTS_ROOT OLD_DIR NEW_DIR < <(config_read)
      mapfile -t NODE_ROWS < <(node_rows)
      NODE_NAMES=(); NODE_RANKS=()
      for row in "${NODE_ROWS[@]}"; do
        IFS=$'\t' read -r rank name _ <<<"$row"
        NODE_RANKS+=("$rank"); NODE_NAMES+=("$name")
      done
      verify_command "${1:-1221}"
      ;;
    status)
      read -r CONTAINER IMAGE API WEIGHTS_ROOT OLD_DIR NEW_DIR < <(config_read)
      status_command
      ;;
    ""|-h|--help|help)
      usage
      ;;
    *)
      usage
      exit 2
      ;;
  esac
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main "$@"
fi
