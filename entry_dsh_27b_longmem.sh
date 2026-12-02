#!/bin/bash
# Rolling Parametric Memory Bridge v2.0 in-VM loopback DeepSeek Harness 272k x 12 compactions & value-flip suite on Qwen3.8-27B
set -euo pipefail
unset PYTORCH_CUDA_ALLOC_CONF
export NVIDIA_TF32_OVERRIDE=0

MODEL_DIR="/content/models/Qwen3.8-27B"
CAL_DIR="/content/ckpt/provider_cal_27b_v10"
PORT=8000
MAX_CONTEXT_TOKENS=272000
DSH_RUNTIME_DIR="/content/dsh-runtime"
LIVE_SERVER_LOG="/content/server_live.log"
OUT_SERVER_LOG="/content/out/server.log"
PY="/content/qwen27b/bin/python"

mkdir -p /content/out /content/ckpt /content/.trash /content/models "$CAL_DIR"
exec > >(tee -a /content/out/entry.log) 2>&1

timeout -k 15 1800 bash "$PWD/setup_27b.sh"

if [ ! -f "$MODEL_DIR/.fetch_complete_37561816e66b" ]; then
  timeout -k 15 1800 "$PY" "$PWD/fetch_27b.py" qwen_only
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD"
export PATH="/content/node24/bin:$PATH"

if [ ! -f "$CAL_DIR/provider_cal_manifest.json" ]; then
  timeout -k 15 2400 "$PY" -B -m rolling.provider_calibrator \
    --model-dir "$MODEL_DIR" \
    --out-dir "$CAL_DIR" \
    --cuda-memory-fraction 0.95
fi
cp "$CAL_DIR/provider_cal_manifest.json" /content/out/provider_cal_27b_v10_manifest.json

DSH_BRIDGE_TOKEN=$("$PY" -c "import secrets; print(secrets.token_urlsafe(32))")
export DSH_BRIDGE_TOKEN

SERVER_PID=""
cleanup() {
  set +e
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    sleep 2
    kill -KILL "$SERVER_PID" 2>/dev/null || true
  fi
  [ -f "$LIVE_SERVER_LOG" ] && cp "$LIVE_SERVER_LOG" "$OUT_SERVER_LOG" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

"$PY" -B -m dsh_bridge.colab_server \
  --model-dir "$MODEL_DIR" \
  --provider-cal-path "$CAL_DIR/provider_cal.pt" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --max-context-tokens "$MAX_CONTEXT_TOKENS" \
  --cuda-memory-fraction 0.98 \
  >"$LIVE_SERVER_LOG" 2>&1 &
SERVER_PID=$!

HEALTH_JSON=""
for _ in $(seq 1 450); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    cp "$LIVE_SERVER_LOG" "$OUT_SERVER_LOG" 2>/dev/null || true
    tail -n 60 "$LIVE_SERVER_LOG" >&2 || true
    exit 1
  fi
  if HEALTH_JSON=$(curl -fsS --max-time 3 -H "Authorization: Bearer ${DSH_BRIDGE_TOKEN}" "http://127.0.0.1:${PORT}/health" 2>/dev/null); then
    echo "[dsh-longmem] server healthy: ${HEALTH_JSON}"
    break
  fi
  sleep 2
done
[ -n "$HEALTH_JSON" ] || exit 1

LONGMEM_ARM="${LONGMEM_ARMS:-standard,bridge}"
[ "$LONGMEM_ARM" = "standard,bridge" ] && LONGMEM_ARM="all"
EXTRA_LM_ARGS=()
if [ "$LONGMEM_ARM" = "bridge" ]; then
  EXTRA_LM_ARGS+=(--compaction-turns "${COMPACTION_TURNS:-3,5,7,9,11,13,15,17,19,21,23,25}")
fi

set +e
"$PY" -B -m dsh_bridge.longmem_272k_bench \
  --server-url "http://127.0.0.1:${PORT}" \
  --dsh-runtime "$DSH_RUNTIME_DIR" \
  --plugin-path "$PWD/dsh_bridge/dsh_plugin/index.mjs" \
  --out-dir /content/out/longmem_272k_27b \
  --arm "$LONGMEM_ARM" \
  "${EXTRA_LM_ARGS[@]}" \
  --context-limit "$MAX_CONTEXT_TOKENS" \
  --target-compactions 12 \
  --paraphrase-probes "$PWD/paraphrase_blind_272k.json" \
  --verify-value-flip \
  --timeout-s 900
RC2=$?
set -e
cp "$LIVE_SERVER_LOG" "$OUT_SERVER_LOG" 2>/dev/null || true
echo "[dsh-longmem] finished rc=${RC2}"
exit "$RC2"
