#!/usr/bin/env bash
# Site model toggle: stock 1214 weights <-> Blackfrost DERISKED-FP8 weights.
#
# Both profiles live in this checkout and use the same spark-ds41f:1221 image:
#   stock    config/cluster.json           (v41-flash-1214, stock + lite/ultra)
#   derisked config/cluster-derisked.json  (v41-flash-1214-derisked, stock only)
#
# Run from the head node on a published checkout:
#   scripts/site/switch_model.sh status
#   scripts/site/switch_model.sh preflight stock|derisked
#   scripts/site/switch_model.sh use stock|derisked --apply
#
# status and preflight are read-only. use --apply stops the serving cluster,
# syncs the checkout, starts the chosen profile and verifies it; any failure
# rolls back to the previously active profile. Set BENCH=1 to run the advisory
# benchmark after a successful switch.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
START_DELAY_SECONDS=${START_DELAY_SECONDS:-0}
# Shared site probes, doctor helpers and hold handling.
source "$ROOT/scripts/site/upgrade_1221.sh"

PROFILE_STOCK=config/cluster.json
PROFILE_DERISKED=config/cluster-derisked.json
DEPLOY_BRANCH=site-1221
LOG_ROOT=$ROOT/results/private/deploy-model
BENCH=${BENCH:-0}

CURRENT_PROFILE=
CURRENT_MODE=
CURRENT_DIR=
CURRENT_IMAGE=
CURRENT_SERVED=
CURRENT_API=
TARGET_PROFILE=
TARGET_MODE=
TARGET_DIR=
TARGET_IMAGE=
TARGET_SERVED=
TARGET_API=
TARGET_WEIGHTS_ROOT=
SWAP_ACTIVE=0
SWAP_DONE=0
ROLLBACK_RUNNING=0
HOLD_TAKEN=0
EXIT_HANDLED=0

usage() {
  sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
}

mode_for_profile() {
  case "$1" in
    "$PROFILE_STOCK") echo stock ;;
    "$PROFILE_DERISKED") echo derisked ;;
    *) echo "" ;;
  esac
}

profile_for_mode() {
  case "$1" in
    stock) echo "$PROFILE_STOCK" ;;
    derisked) echo "$PROFILE_DERISKED" ;;
    *) die "mode must be stock or derisked, got '$1'" ;;
  esac
}

profile_read() {
  local profile=$1
  python3 - "$ROOT" "$profile" <<'PY'
import os, sys, urllib.parse
root, profile = sys.argv[1], sys.argv[2]
sys.path.insert(0, root)
os.chdir(root)
from spark_ds41f import config as cfg
recipe = cfg.cluster_recipe

class Args:
    cluster_config = profile
    shape = None
    nodes_config = None

cluster, nodes, upstreams = cfg.configuration(Args())
model_key = cluster.get("model")
models = cluster.get("models", {})
if model_key not in models:
    raise SystemExit(f"{profile}: unknown model {model_key!r}")
model = models[model_key]
home = os.environ["HOME"]
snapshot = recipe.model_snapshot(cluster).replace("{home}", home)
hub = str(model.get("hub", "")).replace("{home}", home).rstrip("/")
if hub and snapshot.startswith(hub + "/"):
    model_dir = snapshot[len(hub) + 1:]
else:
    model_dir = os.path.basename(snapshot)
ready = urllib.parse.urlparse(cluster["deployment"]["ready_url"])
args = cluster.get("serve_args", [])
served = ""
if "--served-model-name" in args:
    at = args.index("--served-model-name") + 1
    if at < len(args) and not args[at].startswith("--"):
        served = args[at]
max_len = ""
if "--max-model-len" in args:
    at = args.index("--max-model-len") + 1
    if at < len(args):
        max_len = args[at]
container_path = recipe.model_mounts(cluster)[1]
print("\t".join([
    cluster["container"]["name"],
    cluster["container"]["image"],
    f"{ready.scheme}://{ready.netloc}",
    hub,
    model_dir,
    snapshot,
    served,
    max_len,
    container_path,
]))
PY
}

node_rows() {
  python3 - "$ROOT" "$CONFIG" <<'PY'
import os, sys
root, profile = sys.argv[1], sys.argv[2]
sys.path.insert(0, root)
os.chdir(root)
from spark_ds41f import config as cfg

class Args:
    cluster_config = profile
    shape = None
    nodes_config = None

_, nodes, _ = cfg.configuration(Args())
for node in nodes["nodes"]:
    print(f'{node["rank"]}\t{node["name"]}\t{1 if node.get("head") else 0}')
PY
}

shape_sizing() {
  local key=$1
  python3 - "$ROOT" "$CONFIG" "$key" <<'PY'
import os, sys
root, profile, key = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, root)
os.chdir(root)
from spark_ds41f import config as cfg

class Args:
    cluster_config = profile
    shape = None
    nodes_config = None

cluster, _, _ = cfg.configuration(Args())
value = ""
if key == "sizing.max_model_len":
    args = cluster.get("serve_args", [])
    if "--max-model-len" in args:
        at = args.index("--max-model-len") + 1
        if at < len(args):
            value = args[at]
print(value)
PY
}

bench_reference() {
  # Toggle switches weights under the same image/shape; a comparison is opt-in.
  printf '\n'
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
    "rule": "model switch window: no start/stop/sync/benchmark; ask holder",
}, open(sys.argv[1], "w"), indent=2)
PY
  log "took $HOLD for $HOLDER"
  HOLD_TAKEN=1
}

load_nodes() {
  local profile=$1
  CONFIG=$profile
  mapfile -t NODE_ROWS < <(node_rows)
  NODE_NAMES=(); NODE_RANKS=(); HEAD_NODE=
  for row in "${NODE_ROWS[@]}"; do
    [ -n "$row" ] || continue
    IFS=$'\t' read -r rank name is_head <<<"$row"
    NODE_RANKS+=("$rank"); NODE_NAMES+=("$name")
    [ "$is_head" = 1 ] && HEAD_NODE=$name
  done
  [ ${#NODE_NAMES[@]} -eq 4 ] || die "expected four nodes"
  [ -n "$HEAD_NODE" ] || HEAD_NODE=${NODE_NAMES[0]}
}

live_profile_label() {
  ssh_node "$HEAD_NODE" "docker inspect '$CONTAINER' --format '{{index .Config.Labels \"spark.cluster-config\"}}' 2>/dev/null || true" \
    | tr -d '\r\n'
}

check_model_node() {
  local rank=$1 node=$2 weights_root=$3 dir=$4 report summary
  report=$(ssh_node "$node" python3 - "$weights_root/$dir" <<'PY'
import json, os, sys
root = sys.argv[1]
if not os.path.isdir(root):
    print(json.dumps({"missing": root})); raise SystemExit(0)
names = sorted(os.listdir(root))
dangling = [n for n in names if os.path.islink(os.path.join(root, n)) and not os.path.exists(os.path.join(root, n))]
shards = [n for n in names if n.endswith(".safetensors") and os.path.isfile(os.path.join(root, n)) and os.path.getsize(os.path.join(root, n)) > 0]
index = os.path.join(root, "model.safetensors.index.json")
listed = []
bad_index = None
if os.path.isfile(index):
    try:
        listed = sorted(set(json.load(open(index, encoding="utf-8")).get("weight_map", {}).values()))
    except Exception as exc:
        bad_index = str(exc)
incomplete = []
for base, _, files in os.walk(root):
    for name in files:
        if name.endswith(".incomplete"):
            incomplete.append(os.path.relpath(os.path.join(base, name), root))
print(json.dumps({
    "config": os.path.isfile(os.path.join(root, "config.json")),
    "index": os.path.isfile(index),
    "bad_index": bad_index,
    "shards": len(shards),
    "dangling": dangling,
    "absent": [n for n in listed if n not in shards],
    "incomplete": incomplete[:3],
}))
PY
) || probe_fail "node-$rank" "$node: cannot inspect $weights_root/$dir"
  if ! summary=$(python3 - "$node" "$report" 2>&1 <<'PY'
import json, sys
node = sys.argv[1]
try:
    r = json.loads(sys.argv[2])
except Exception as exc:
    raise SystemExit(f"{node}: invalid model report: {exc}")
if "missing" in r:
    raise SystemExit(f"{node}: model snapshot missing: {r['missing']}")
problems = []
if not r.get("config"):
    problems.append("no config.json")
if not r.get("index"):
    problems.append("no model.safetensors.index.json")
if r.get("bad_index"):
    problems.append(f"bad index: {r['bad_index']}")
if r.get("dangling"):
    problems.append(f"dangling links: {', '.join(r['dangling'][:3])}")
if r.get("absent"):
    problems.append(f"missing indexed shards: {', '.join(r['absent'][:3])}")
if r.get("incomplete"):
    problems.append(f"incomplete files: {', '.join(r['incomplete'])}")
if not r.get("shards"):
    problems.append("no safetensors shards")
if problems:
    raise SystemExit(f"{node}: " + "; ".join(problems))
print(f"{node}: weights OK ({r['shards']} shards)")
PY
  ); then
    probe_fail "node-$rank" "$summary"
  fi
  probe_pass "node-$rank" "$summary"
}

verify_mode() {
  local profile=$1 dir=$2 image=$3 diff=$4
  CONFIG=$profile
  NEW_DIR=$dir
  NEW_IMAGE=$image
  assert_health
  assert_containers "$image"
  assert_no_kv_offload
  assert_api "$dir"
  assert_arithmetic
  assert_streaming
  assert_tool_call
  assert_prefill
  assert_engram
  assert_no_log_errors
  assert_doctor
  if [ "$diff" = 1 ]; then
    doctor_diff
  fi
  collect_metrics after
  probe_pass core "all core probes passed for $dir"
}

preflight_target() {
  local mode=$1 target_profile current_profile branch head remote rendered status live_label
  local T_CONTAINER T_IMAGE T_API T_WR T_DIR T_SNAP T_SERVED T_MAXLEN T_PATH
  local C_CONTAINER C_IMAGE C_API C_WR C_DIR C_SNAP C_SERVED C_MAXLEN C_PATH
  cd "$ROOT"
  target_profile=$(profile_for_mode "$mode")
  [ -f "$ROOT/$target_profile" ] || die "missing $target_profile"
  git fetch -q origin "$DEPLOY_BRANCH" || die "cannot fetch origin/$DEPLOY_BRANCH"
  branch=$(git rev-parse --abbrev-ref HEAD)
  head=$(git rev-parse HEAD)
  remote=$(git rev-parse "origin/$DEPLOY_BRANCH")
  [ "$head" = "$remote" ] \
    || die "HEAD $head is not published origin/$DEPLOY_BRANCH $remote"
  case "$branch" in
    "$DEPLOY_BRANCH"|HEAD) ;;
    *) die "head is on $branch, expected $DEPLOY_BRANCH or a detached HEAD at origin/$DEPLOY_BRANCH" ;;
  esac
  [ -z "$(git status --porcelain)" ] || die "checkout is dirty"
  git ls-files --error-unmatch "$target_profile" >/dev/null 2>&1 \
    || die "$target_profile is not committed"
  [ -f config/site.json ] || die "missing config/site.json"
  [ "$(python3 -c 'import json;print(json.load(open("config/site.json"))["shape"])')" = tp4-switched ] \
    || die "site shape is not tp4-switched"

  read -r T_CONTAINER T_IMAGE T_API T_WR T_DIR T_SNAP T_SERVED T_MAXLEN T_PATH < <(profile_read "$target_profile")
  [ -n "$T_DIR" ] || die "cannot resolve $target_profile model directory"
  [ -n "$T_SERVED" ] || die "$target_profile has no served model name"
  TARGET_PROFILE=$target_profile
  TARGET_MODE=$mode
  TARGET_DIR=$T_DIR
  TARGET_IMAGE=$T_IMAGE
  TARGET_SERVED=$T_SERVED
  TARGET_API=$T_API
  TARGET_WEIGHTS_ROOT=$T_WR
  CONTAINER=$T_CONTAINER
  load_nodes "$target_profile"

  live_label=$(live_profile_label)
  [ -n "$live_label" ] || die "no live container profile label (is the cluster running?)"
  case "$live_label" in
    "$PROFILE_STOCK"|"$PROFILE_DERISKED") current_profile=$live_label ;;
    *) die "live container uses unknown profile '$live_label'" ;;
  esac
  read -r C_CONTAINER C_IMAGE C_API C_WR C_DIR C_SNAP C_SERVED C_MAXLEN C_PATH < <(profile_read "$current_profile")
  CURRENT_PROFILE=$current_profile
  CURRENT_MODE=$(mode_for_profile "$current_profile")
  CURRENT_DIR=$C_DIR
  CURRENT_IMAGE=$C_IMAGE
  CURRENT_SERVED=$C_SERVED
  CURRENT_API=$C_API

  for i in "${!NODE_NAMES[@]}"; do
    check_model_node "${NODE_RANKS[$i]}" "${NODE_NAMES[$i]}" "$T_WR" "$T_DIR"
  done
  if [ -f "$HOME/spark-request.json" ]; then
    probe_fail pending-request "spark-request.json exists: another agent asked for the cluster"
  fi
  probe_pass pending-request "no spark-request.json"

  CONFIG=$target_profile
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

  CONFIG=$current_profile
  status=$(spark status)
  printf '%s\n' "$status"
  [ "$(grep -cF "$CURRENT_IMAGE" <<<"$status" || true)" -eq 4 ] \
    || die "expected all four nodes on $CURRENT_IMAGE"
  probe_pass live-before "four nodes on $CURRENT_IMAGE ($CURRENT_MODE)"
  API=$CURRENT_API
  SERVED_MODEL=$CURRENT_SERVED
  assert_api "$CURRENT_DIR"
  idle_check

  CONFIG=$target_profile
  API=$TARGET_API
  SERVED_MODEL=$TARGET_SERVED
  doctor_baseline
  collect_metrics before
  log "preflight passed for $mode; safe to switch"
  probe_pass preflight "all preflight probes passed for $mode"
}

switch_all() {
  local t0=$SECONDS t
  SWAP_ACTIVE=1
  write_state STOPPING
  t=$SECONDS
  CONFIG=$CURRENT_PROFILE
  spark cluster stop --apply
  log "stop took $((SECONDS-t))s"

  write_state SYNCING
  CONFIG=$TARGET_PROFILE
  spark cluster sync --apply
  log "sync took $((SECONDS-t))s"

  write_state STARTING
  spark cluster start --replace --apply
  log "start took $((SECONDS-t))s"

  write_state VERIFYING
  t=$SECONDS
  CONFIG=$TARGET_PROFILE
  API=$TARGET_API
  SERVED_MODEL=$TARGET_SERVED
  verify_mode "$TARGET_PROFILE" "$TARGET_DIR" "$TARGET_IMAGE" 1
  log "verify took $((SECONDS-t))s"
  if [ "$BENCH" = 1 ]; then
    CONFIG=$TARGET_PROFILE
    run_bench
  fi
  SWAP_DONE=1
  write_state OK
  hold_remove
  log "model switch complete: $CURRENT_MODE -> $TARGET_MODE ($TARGET_DIR) in $((SECONDS-t0))s"
}

rollback_internal() {
  [ "$ROLLBACK_RUNNING" = 1 ] && return 1
  ROLLBACK_RUNNING=1
  trap - ERR
  set +e
  cd "$ROOT" || return 1
  log "rollback: stopping $TARGET_MODE"
  CONFIG=$TARGET_PROFILE
  spark cluster stop --apply || true
  log "rollback: sync and start $CURRENT_MODE"
  CONFIG=$CURRENT_PROFILE
  spark cluster sync --apply || { log "rollback: sync failed"; return 1; }
  spark cluster start --replace --apply || { log "rollback: start failed"; return 1; }
  CONFIG=$CURRENT_PROFILE
  API=$CURRENT_API
  SERVED_MODEL=$CURRENT_SERVED
  if ! ( trap - EXIT; verify_mode "$CURRENT_PROFILE" "$CURRENT_DIR" "$CURRENT_IMAGE" 0 ); then
    log "rollback: verification failed"
    return 1
  fi
  set -e
  write_state ROLLED_BACK
  hold_remove
  log "rollback complete: $CURRENT_MODE ($CURRENT_DIR)"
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
      warn "manual: bin/spark --cluster-config $CURRENT_PROFILE cluster stop --apply; bin/spark --cluster-config $CURRENT_PROFILE cluster sync --apply; bin/spark --cluster-config $CURRENT_PROFILE cluster start --replace --apply"
    fi
  elif [ "$HOLD_TAKEN" = 1 ]; then
    hold_remove
  fi
}

use_command() {
  local mode=$1
  [ "${2:-}" = --apply ] || die "use requires --apply"
  [ $# -eq 2 ] || die "usage: switch_model.sh use stock|derisked --apply"
  case "$mode" in stock|derisked) ;; *) die "mode must be stock or derisked" ;; esac
  init_log
  trap on_exit EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  hold_take
  hold_heartbeat_start
  if [ "$START_DELAY_SECONDS" -gt 0 ]; then
    log "waiting ${START_DELAY_SECONDS}s before preflight"
    sleep "$START_DELAY_SECONDS"
  fi
  preflight_target "$mode"
  if [ "$CURRENT_PROFILE" = "$TARGET_PROFILE" ]; then
    log "already serving $mode ($TARGET_PROFILE); no change"
    SWAP_DONE=1
    write_state OK
    hold_remove
    return 0
  fi
  switch_all
}

preflight_command() {
  [ $# -eq 1 ] || die "usage: switch_model.sh preflight stock|derisked"
  preflight_target "$1"
}

status_command() {
  cd "$ROOT"
  CONFIG=$PROFILE_STOCK
  load_nodes "$PROFILE_STOCK"
  read -r CONTAINER IMAGE API WEIGHTS_ROOT SNAP_DIR SNAP_PATH SERVED MAX_LEN MODEL_PATH < <(profile_read "$PROFILE_STOCK")
  local label mode
  label=$(live_profile_label)
  mode=$(mode_for_profile "$label")
  printf 'active profile: %s (%s)\n' "${label:-none}" "${mode:-unknown}"
  printf 'profiles: stock=%s derisked=%s\n' "$PROFILE_STOCK" "$PROFILE_DERISKED"
  "$ROOT/bin/spark" --cluster-config "$PROFILE_STOCK" status || true
  if curl -fsS --max-time 5 "$API/v1/models" 2>/dev/null; then
    echo
  else
    echo "API not reachable"
  fi
}

main() {
  local cmd=${1:-}
  [ $# -gt 0 ] && shift
  case "$cmd" in
    status) status_command ;;
    preflight) preflight_command "$@" ;;
    use) use_command "$@" ;;
    ""|-h|--help|help) usage ;;
    *) usage; exit 2 ;;
  esac
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main "$@"
fi
