#!/bin/bash
# RPMB-Spec Colab Qwen3.8-27B 双模服务端启动脚本（standard 272k 原生自动压缩 + rolling bridge 真实前缀缓存 + Bearer 鉴权 + VM loopback）
set -euo pipefail
unset PYTORCH_CUDA_ALLOC_CONF
export NVIDIA_TF32_OVERRIDE=0

MODEL_DIR="${MODEL_DIR:-/content/models/Qwen3.8-27B}"
CAL_DIR="${CAL_DIR:-/content/ckpt/provider_cal_27b_v10}"
HYPER_ARTIFACT_PATH="${HYPER_ARTIFACT_PATH:-}"
PORT="${PORT:-8000}"
MAX_CONTEXT_TOKENS="${MAX_CONTEXT_TOKENS:-272000}"
MAX_WALL_SECONDS="${MAX_WALL_SECONDS:-9300}"
BENCH_MODE="${BENCH_MODE:-server}"
DSH_RUNTIME_DIR="${DSH_RUNTIME_DIR:-/content/dsh-runtime}"
COMPACTION_TURNS="${COMPACTION_TURNS:-3,5,7,9,11,13,15,17,19,21,23,25}"
STOP_FILE="${STOP_FILE:-/content/stop_server}"
READY_FILE="${READY_FILE:-/content/out/server_ready.json}"
LIVE_SERVER_LOG="${LIVE_SERVER_LOG:-/content/server_live.log}"
OUT_SERVER_LOG="${OUT_SERVER_LOG:-/content/out/server.log}"
PY="${PY:-/content/qwen27b/bin/python}"

mkdir -p /content/out /content/ckpt /content/.trash /content/models "$CAL_DIR"
exec > >(tee -a /content/out/entry.log) 2>&1

archive_if_exists() {
  local target="$1"
  if [ -e "$target" ]; then
    local stamp
    stamp=$(date +%Y%m%d%H%M%S)
    mv "$target" "/content/.trash/$(basename "$target").${stamp}.$$"
  fi
}

SETUP_SCRIPT="$PWD/setup_27b.sh"
FETCH_SCRIPT="$PWD/fetch_27b.py"

if [ ! -f "$SETUP_SCRIPT" ]; then
  echo "[dsh-27b] ERROR: missing sealed setup helper: $SETUP_SCRIPT" >&2
  exit 1
fi
echo "[dsh-27b] $(date -Iseconds) stage 0: setup Qwen3.8-27B runtime via $SETUP_SCRIPT"
timeout -k 15 1800 bash "$SETUP_SCRIPT"

if [ ! -f "$MODEL_DIR/.fetch_complete_37561816e66b" ]; then
  if [ ! -f "$FETCH_SCRIPT" ]; then
    echo "[dsh-27b] ERROR: missing sealed fetch helper: $FETCH_SCRIPT" >&2
    exit 1
  fi
  echo "[dsh-27b] $(date -Iseconds) stage 1: fetch Qwen3.8-27B weights via $FETCH_SCRIPT"
  timeout -k 15 1800 "$PY" "$FETCH_SCRIPT" qwen_only
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD"

nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true

if [ ! -f "$CAL_DIR/provider_cal_manifest.json" ] && [ -f /content/ckpt/provider_cal_27b_v10.pt ] && [ -f /content/ckpt/provider_cal_27b_v10_manifest.json ]; then
  echo "[dsh-27b] $(date -Iseconds) stage 2: restoring provider calibration v10 from /content/ckpt"
  cp /content/ckpt/provider_cal_27b_v10.pt "$CAL_DIR/provider_cal.pt"
  cp /content/ckpt/provider_cal_27b_v10_manifest.json "$CAL_DIR/provider_cal_manifest.json"
fi

if [ ! -f "$CAL_DIR/provider_cal_manifest.json" ]; then
  echo "[dsh-27b] $(date -Iseconds) stage 2: running provider_calibrator on Qwen3.8-27B"
  timeout -k 15 2400 "$PY" -B -m rolling.provider_calibrator \
    --model-dir "$MODEL_DIR" \
    --out-dir "$CAL_DIR" \
    --cuda-memory-fraction 0.95
fi
cp "$CAL_DIR/provider_cal_manifest.json" /content/out/provider_cal_manifest.json

if [ -z "${DSH_BRIDGE_TOKEN:-}" ]; then
  DSH_BRIDGE_TOKEN=$("$PY" -c "import secrets; print(secrets.token_urlsafe(32))")
fi
export DSH_BRIDGE_TOKEN

SERVER_PID=""
cleanup() {
  set +e
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 10); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  if [ -f "$LIVE_SERVER_LOG" ]; then
    cp "$LIVE_SERVER_LOG" "$OUT_SERVER_LOG" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

archive_if_exists "$LIVE_SERVER_LOG"
archive_if_exists "$READY_FILE"
archive_if_exists "$STOP_FILE"

echo "[dsh-27b] $(date -Iseconds) stage 3: launching dsh_bridge.colab_server on 127.0.0.1:${PORT} (Bearer auth via env)"
SERVER_ARGS=(
  --model-dir "$MODEL_DIR"
  --provider-cal-path "$CAL_DIR/provider_cal.pt"
  --host 127.0.0.1
  --port "$PORT"
  --max-context-tokens "$MAX_CONTEXT_TOKENS"
  --cuda-memory-fraction 0.98
)
if [ -n "$HYPER_ARTIFACT_PATH" ]; then
  if [ ! -f "$HYPER_ARTIFACT_PATH" ]; then
    echo "[dsh-27b] ERROR: missing HYPER_ARTIFACT_PATH=$HYPER_ARTIFACT_PATH" >&2
    exit 1
  fi
  SERVER_ARGS+=(--hyper-artifact-path "$HYPER_ARTIFACT_PATH")
fi
"$PY" -B -m dsh_bridge.colab_server "${SERVER_ARGS[@]}" >"$LIVE_SERVER_LOG" 2>&1 &
SERVER_PID=$!

HEALTH_JSON=""
for _ in $(seq 1 450); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    cp "$LIVE_SERVER_LOG" "$OUT_SERVER_LOG" 2>/dev/null || true
    echo "[dsh-27b] ERROR: colab_server exited prematurely; tail log:" >&2
    tail -n 60 "$LIVE_SERVER_LOG" >&2 || true
    exit 1
  fi
  if HEALTH_JSON=$(curl -fsS --max-time 3 -H "Authorization: Bearer ${DSH_BRIDGE_TOKEN}" "http://127.0.0.1:${PORT}/health" 2>/dev/null); then
    echo "[dsh-27b] $(date -Iseconds) local server healthy: ${HEALTH_JSON}"
    break
  fi
  sleep 2
done

if [ -z "$HEALTH_JSON" ]; then
  cp "$LIVE_SERVER_LOG" "$OUT_SERVER_LOG" 2>/dev/null || true
  echo "[dsh-27b] ERROR: /health timed out on port ${PORT}" >&2
  exit 1
fi

if [ "$BENCH_MODE" != "server" ]; then
  export PATH="/content/node24/bin:$PATH"
  echo "[dsh-27b] $(date -Iseconds) stage 4 (${BENCH_MODE}): executing in-VM loopback 272k benchmark on http://127.0.0.1:${PORT}"
  BENCH_ARGS=(
    --server-url "http://127.0.0.1:${PORT}"
    --dsh-runtime "$DSH_RUNTIME_DIR"
    --out-dir /content/out/bench_out
    --context-limit "$MAX_CONTEXT_TOKENS"
    --target-compactions 12
    --timeout-s 900
  )
  case "$BENCH_MODE" in
    longmem_standard)
      BENCH_ARGS+=(--arm standard)
      ;;
    longmem_bridge)
      BENCH_ARGS+=(--arm bridge --compaction-turns "$COMPACTION_TURNS")
      ;;
    longmem_all)
      BENCH_ARGS+=(--arm all)
      ;;
    *)
      echo "[dsh-27b] ERROR: unknown BENCH_MODE=${BENCH_MODE}" >&2
      exit 2
      ;;
  esac
  set +e
  "$PY" -B -m dsh_bridge.longmem_272k_bench "${BENCH_ARGS[@]}"
  BENCH_RC=$?
  set -e
  cp "$LIVE_SERVER_LOG" "$OUT_SERVER_LOG" 2>/dev/null || true
  echo "[dsh-27b] $(date -Iseconds) loopback benchmark (${BENCH_MODE}) exited with rc=${BENCH_RC}"
  exit "$BENCH_RC"
fi

echo "[dsh-27b] $(date -Iseconds) stage 4: recording in-VM loopback server"
"$PY" -B -c "
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
port, model_dir, cal_dir, health_raw, ready_path = sys.argv[1:6]
payload = {
    'url': f'http://127.0.0.1:{port}',
    'port': int(port),
    'model_dir': model_dir,
    'cal_dir': cal_dir,
    'auth_enabled': bool(json.loads(health_raw).get('auth_enabled', False)),
    'hyper_artifact_sha256': json.loads(health_raw).get('hyper_artifact_sha256', ''),
    'started_at': datetime.now(timezone.utc).isoformat(),
    'health': json.loads(health_raw),
}
tmp = Path(ready_path + '.tmp')
tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
os.chmod(tmp, 0o600)
tmp.replace(Path(ready_path))
" "$PORT" "$MODEL_DIR" "$CAL_DIR" "$HEALTH_JSON" "$READY_FILE"

echo "[DSH_SERVER_READY] http://127.0.0.1:${PORT}"

STARTED_EPOCH=$(date +%s)
while true; do
  if [ -f "$LIVE_SERVER_LOG" ]; then
    cp "$LIVE_SERVER_LOG" "$OUT_SERVER_LOG" 2>/dev/null || true
  fi
  if [ -f "$STOP_FILE" ]; then
    echo "[dsh-27b] $(date -Iseconds) detected ${STOP_FILE}; shutting down gracefully"
    exit 0
  fi
  NOW_EPOCH=$(date +%s)
  ELAPSED=$((NOW_EPOCH - STARTED_EPOCH))
  if [ "$ELAPSED" -ge "$MAX_WALL_SECONDS" ]; then
    echo "[dsh-27b] $(date -Iseconds) reached MAX_WALL_SECONDS=${MAX_WALL_SECONDS}; shutting down gracefully"
    exit 0
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[dsh-27b] ERROR: colab_server process died unexpectedly" >&2
    exit 1
  fi
  sleep 5
done
