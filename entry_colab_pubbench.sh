#!/bin/bash
# Rolling Parametric Memory Bridge v2.0 Colab in-VM loopback entry for provider calibration v10, optional RollingArena + H1/H2 GPU probe,
# and 6-arm public memory + Otome high-chatter benchmarks (Qwen3-4B-Instruct-2507 & Qwen3.8-27B).
set -euo pipefail
unset PYTORCH_CUDA_ALLOC_CONF
export NVIDIA_TF32_OVERRIDE=0

PUB_MODEL="${PUB_MODEL:-4b}"
PUB_BENCH="${PUB_BENCH:-locomo}"
PUB_ARMS="${PUB_ARMS-base,native,bm25,t4,bridge,bridge_notebook}"
SHARD_INDEX="${SHARD_INDEX:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"
PUB_LIMIT_CORPORA="${PUB_LIMIT_CORPORA:-}"
RUN_ARENA="${RUN_ARENA:-0}"
PORT="${PORT:-8000}"
PUBDATA_DIR="${PUBDATA_DIR:-/content/pubdata}"
ASSETS_DIR="${ASSETS_DIR:-$PWD/pubbench_assets}"
LIVE_SERVER_LOG="${LIVE_SERVER_LOG:-/content/server_live.log}"
OUT_SERVER_LOG="${OUT_SERVER_LOG:-/content/out/server.log}"
PY="${PY:-/content/qwen27b/bin/python}"
CUDA_MEM_FRACTION="${CUDA_MEM_FRACTION:-0.96}"
CAL_MEM_FRACTION="${CAL_MEM_FRACTION:-0.95}"

case "$PUB_MODEL" in
  4b|Qwen3-4B|Qwen3-4B-Instruct-2507|Qwen/Qwen3-4B-Instruct-2507)
    MODEL_TAG="4b"
    HF_MODEL_REPO="Qwen/Qwen3-4B-Instruct-2507"
    HF_MODEL_REV="cdbee75f17c01a7cc42f958dc650907174af0554"
    MODEL_SENTINEL=".fetch_complete_cdbee75f17c0"
    MODEL_DIR="${MODEL_DIR:-/content/models/Qwen3-4B-Instruct-2507}"
    CAL_DIR="${CAL_DIR:-/content/ckpt/provider_cal_4b_v10}"
    MAX_CONTEXT_TOKENS="${MAX_CONTEXT_TOKENS:-262144}"
    MIN_VRAM_MIB=36000
    ;;
  27b|Qwen3.8-27B|Qwen/Qwen3.8-27B)
    MODEL_TAG="27b"
    HF_MODEL_REPO="Qwen/Qwen3.8-27B"
    HF_MODEL_REV="37561816e66b5b9153b1b64c10968c18c1e6f4a0"
    MODEL_SENTINEL=".fetch_complete_37561816e66b"
    MODEL_DIR="${MODEL_DIR:-/content/models/Qwen3.8-27B}"
    CAL_DIR="${CAL_DIR:-/content/ckpt/provider_cal_27b_v10}"
    MAX_CONTEXT_TOKENS="${MAX_CONTEXT_TOKENS:-272000}"
    MIN_VRAM_MIB=70000
    ;;
  *)
    echo "[pubbench] ERROR: unsupported PUB_MODEL=${PUB_MODEL} (expected 4b or 27b)" >&2
    exit 2
    ;;
esac

case "$PUB_BENCH" in
  otome_chatter)
    CLI_BENCH="otome_chatter"
    DATA_PATH=""
    SUBSET_PATH="${PUB_SUBSET_IDS:-}"
    FETCH_TARGET=""
    ;;
  locomo)
    CLI_BENCH="locomo"
    DATA_PATH="${PUB_DATA_PATH:-$ASSETS_DIR/locomo10.json}"
    SUBSET_PATH="${PUB_SUBSET_IDS:-}"
    FETCH_TARGET=""
    ;;
  mab_cr)
    CLI_BENCH="memory_agent_bench"
    DATA_PATH="${PUB_DATA_PATH:-$PUBDATA_DIR/mab_cr.jsonl}"
    SUBSET_PATH="${PUB_SUBSET_IDS:-}"
    FETCH_TARGET="mab_cr"
    ;;
  mab_ar_lme)
    CLI_BENCH="memory_agent_bench"
    DATA_PATH="${PUB_DATA_PATH:-$PUBDATA_DIR/mab_ar_lme.jsonl}"
    SUBSET_PATH="${PUB_SUBSET_IDS:-}"
    FETCH_TARGET="mab_ar_lme"
    ;;
  memory_agent_bench)
    CLI_BENCH="memory_agent_bench"
    DATA_PATH="${PUB_DATA_PATH:-$PUBDATA_DIR/mab_cr.jsonl}"
    SUBSET_PATH="${PUB_SUBSET_IDS:-}"
    case "$DATA_PATH" in
      *mab_ar_lme.jsonl) FETCH_TARGET="mab_ar_lme" ;;
      *) FETCH_TARGET="mab_cr" ;;
    esac
    ;;
  longmemeval_s)
    CLI_BENCH="longmemeval_s"
    DATA_PATH="${PUB_DATA_PATH:-$PUBDATA_DIR/longmemeval_s_cleaned.json}"
    SUBSET_PATH="${PUB_SUBSET_IDS-$ASSETS_DIR/subset_longmemeval_s_sub100.json}"
    FETCH_TARGET="longmemeval_s"
    ;;
  personamem_v2)
    CLI_BENCH="personamem_v2"
    DATA_PATH="${PUB_DATA_PATH:-$PUBDATA_DIR/personamem_v2}"
    SUBSET_PATH="${PUB_SUBSET_IDS-$ASSETS_DIR/subset_persona_mem_v2_128k_40.json}"
    FETCH_TARGET="personamem_v2"
    ;;
  *)
    echo "[pubbench] ERROR: unsupported PUB_BENCH=${PUB_BENCH}" >&2
    exit 2
    ;;
esac

OUT_BENCH_DIR="${OUT_BENCH_DIR:-/content/out/pubbench_${PUB_BENCH}_${MODEL_TAG}_s${SHARD_INDEX}of${NUM_SHARDS}}"
mkdir -p /content/out /content/ckpt /content/.trash /content/models "$PUBDATA_DIR" "$CAL_DIR" "$OUT_BENCH_DIR"
exec > >(tee -a /content/out/entry.log) 2>&1

archive_if_exists() {
  local target="$1"
  if [ -e "$target" ] || [ -L "$target" ]; then
    mv "$target" "/content/.trash/$(basename "$target").$(date +%Y%m%d%H%M%S).$$"
  fi
}

echo "[pubbench] $(date -Iseconds) config: model=${HF_MODEL_REPO} (${MODEL_TAG}) bench=${PUB_BENCH} arms=${PUB_ARMS} shard=${SHARD_INDEX}/${NUM_SHARDS} run_arena=${RUN_ARENA} ctx=${MAX_CONTEXT_TOKENS}"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
  GPU_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)
  case "$GPU_MIB" in
    ''|*[!0-9]*) ;;
    *)
      if [ "$GPU_MIB" -lt "$MIN_VRAM_MIB" ]; then
        echo "[pubbench] ERROR: GPU VRAM ${GPU_MIB} MiB < required ${MIN_VRAM_MIB} MiB for ${HF_MODEL_REPO}" >&2
        exit 2
      fi
      ;;
  esac
fi

echo "[pubbench] $(date -Iseconds) stage 0: ensuring Python 3.11 + torch 2.8.0 + transformers 5.22.2 + pyarrow"
if [ ! -x "$PY" ] || ! "$PY" -c "import torch, transformers, sentencepiece; assert tuple(map(int, transformers.__version__.split('.')[:2])) >= (5, 22)" >/dev/null 2>&1; then
  pip -q install uv
  archive_if_exists /content/qwen27b
  uv venv -q -p 3.11 /content/qwen27b
  uv pip install --python "$PY" -q --only-binary :all: torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python "$PY" -q --only-binary :all: \
    transformers==5.22.2 accelerate safetensors tokenizers huggingface_hub hf_transfer sentencepiece pyyaml einops pyarrow
elif ! "$PY" -c "import pyarrow" >/dev/null 2>&1; then
  command -v uv >/dev/null 2>&1 || pip -q install uv
  uv pip install --python "$PY" -q --only-binary :all: pyarrow
fi
if [ "$MODEL_TAG" = "27b" ]; then
  uv pip install --python "$PY" -q flash-linear-attention fla-core >/dev/null 2>&1 || true
fi
"$PY" -c "import torch, transformers, pyarrow; print('[pubbench] py ready', torch.__version__, transformers.__version__, pyarrow.__version__)"

if [ ! -f "$MODEL_DIR/$MODEL_SENTINEL" ]; then
  echo "[pubbench] $(date -Iseconds) stage 1a: fetching ${HF_MODEL_REPO}@${HF_MODEL_REV}"
  timeout -k 15 1800 "$PY" -B -c "
import importlib.util, os, sys
from pathlib import Path
from huggingface_hub import snapshot_download
if importlib.util.find_spec('hf_transfer') is not None:
    os.environ.setdefault('HF_HUB_ENABLE_HF_TRANSFER', '1')
repo, rev, dst, sentinel = sys.argv[1:5]
d = Path(dst)
snapshot_download(repo, revision=rev, local_dir=str(d))
(d / sentinel).write_text(rev + '\n', encoding='utf-8')
" "$HF_MODEL_REPO" "$HF_MODEL_REV" "$MODEL_DIR" "$MODEL_SENTINEL"
fi

BGE_DIR="/content/models/bge-m3"
if [ "$RUN_ARENA" = "1" ] && [ ! -f "$BGE_DIR/.fetch_complete_5617a9f61b02" ]; then
  echo "[pubbench] $(date -Iseconds) stage 1a-bge: fetching BAAI/bge-m3@5617a9f61b02"
  timeout -k 15 900 "$PY" -B -c "
import os
from pathlib import Path
from huggingface_hub import snapshot_download
os.environ.setdefault('HF_HUB_ENABLE_HF_TRANSFER', '1')
d = Path('/content/models/bge-m3')
snapshot_download('BAAI/bge-m3', revision='5617a9f61b028005a4858fdac845db406aefb181', local_dir=str(d),
                  allow_patterns=['*.json', 'pytorch_model.bin', 'sentencepiece.bpe.model', 'colbert_linear.pt', 'sparse_linear.pt', 'tokenizer*'])
(d / '.fetch_complete_5617a9f61b02').write_text('5617a9f61b028005a4858fdac845db406aefb181\n', encoding='utf-8')
"
fi

PUB_MAX_TOKENS="${PUB_MAX_TOKENS:-256}"
PUB_MAX_CONTEXT_CHARS="${PUB_MAX_CONTEXT_CHARS:-800000}"
PUB_FETCH_TARGETS="${PUB_FETCH_TARGETS:-$FETCH_TARGET}"

if [ -n "$PUB_FETCH_TARGETS" ]; then
  PERSONA_SUBSET_ARG="$ASSETS_DIR/subset_persona_mem_v2_128k_40.json"
  if [ "$PUB_BENCH" = "personamem_v2" ] && [ -n "$SUBSET_PATH" ]; then
    PERSONA_SUBSET_ARG="$SUBSET_PATH"
  fi
  echo "[pubbench] $(date -Iseconds) stage 1b: fetching public benchmark targets=${PUB_FETCH_TARGETS}"
  # shellcheck disable=SC2086
  timeout -k 15 1200 "$PY" -B "$PWD/fetch_public_benchmarks.py" \
    --out-dir "$PUBDATA_DIR" \
    --persona-subset "$PERSONA_SUBSET_ARG" \
    $PUB_FETCH_TARGETS
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD"

if [ ! -f "$CAL_DIR/provider_cal.pt" ] || [ ! -f "$CAL_DIR/provider_cal_manifest.json" ]; then
  echo "[pubbench] $(date -Iseconds) stage 2: calibrating ${HF_MODEL_REPO} v10 -> ${CAL_DIR}"
  timeout -k 15 2400 "$PY" -B -m rolling.provider_calibrator \
    --model-dir "$MODEL_DIR" \
    --out-dir "$CAL_DIR" \
    --cuda-memory-fraction "$CAL_MEM_FRACTION"
fi
cp "$CAL_DIR/provider_cal.pt" "/content/out/provider_cal_${MODEL_TAG}_v10.pt"
cp "$CAL_DIR/provider_cal_manifest.json" "/content/out/provider_cal_${MODEL_TAG}_v10_manifest.json"

if [ "$RUN_ARENA" = "1" ]; then
  echo "[pubbench] $(date -Iseconds) stage 2b: running H1 edge-swap & H2 500-chatter conformal probe on ${MODEL_TAG}"
  "$PY" -B - "$MODEL_DIR" "$CAL_DIR/provider_cal.pt" "/content/out/h1_h2_gpu_probe_${MODEL_TAG}.json" <<'PYPROBE'
import json, sys, torch
from pathlib import Path
from rolling import BaseAdapterConfig
from rolling.base_adapter import QwenRollingAdapter
from rolling.ec_gate import ECGate, GateCalibrationConfig, GateLatchState
from rolling.provider_calibrator import ROLLING_HEADER, load_calibration_artifact
from rolling.value_routes import PrefixCursorState, RouteSpec, build_provider_shared_basis, compile_unit, compute_layer_delta_step

model_dir, cal_path, out_path = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
adapter = QwenRollingAdapter.from_pretrained(BaseAdapterConfig(model_dir, cuda_memory_fraction=0.95))
cal = load_calibration_artifact(cal_path, adapter.geometry, adapter.config)
basis = build_provider_shared_basis(adapter.geometry, adapter.config.zone2_layers, adapter.config.lex_layers, calibration=cal)
spec = RouteSpec('D', uass_cap=0.12)

u_zh_a = {'unit_id': 'zh_a', 'claim_text': '仅当断电才禁止开盖', 'rendered_text': '仅当断电才禁止开盖', 'weight': 1.0,
          'value_form': 'causal_clause_graph', 'clauses': [{'edge_role': 'ONLY_IF', 'text': '设备已完全断电'}, {'edge_role': 'PROHIBIT', 'text': '开启舱盖'}]}
u_zh_b = {'unit_id': 'zh_b', 'claim_text': '仅当开盖才禁止断电', 'rendered_text': '仅当开盖才禁止断电', 'weight': 1.0,
          'value_form': 'causal_clause_graph', 'clauses': [{'edge_role': 'ONLY_IF', 'text': '开启舱盖'}, {'edge_role': 'PROHIBIT', 'text': '设备已完全断电'}]}
u_en_a = {'unit_id': 'en_a', 'claim_text': 'If power is off prohibit opening cover', 'rendered_text': 'If power is off prohibit opening cover', 'weight': 1.0,
          'value_form': 'causal_clause_graph', 'clauses': [{'edge_role': 'IF', 'text': 'power is disconnected'}, {'edge_role': 'PROHIBIT', 'text': 'opening the chamber cover'}]}
u_en_b = {'unit_id': 'en_b', 'claim_text': 'If cover is opened prohibit cutting power', 'rendered_text': 'If cover is opened prohibit cutting power', 'weight': 1.0,
          'value_form': 'causal_clause_graph', 'clauses': [{'edge_role': 'IF', 'text': 'opening the chamber cover'}, {'edge_role': 'PROHIBIT', 'text': 'power is disconnected'}]}

compiled = {u['unit_id']: compile_unit(u, adapter.geometry, spec=spec, shared_basis=basis, tokenizer=adapter.tokenizer)
            for u in (u_zh_a, u_zh_b, u_en_a, u_en_b)}
layer = adapter.config.zone2_layers[len(adapter.config.zone2_layers) // 2]
x_in = torch.ones((1, 1, adapter.geometry.intermediate_size), device=adapter.device, dtype=adapter.geometry.embed_weight.dtype)
d_zh_a, _, _ = compute_layer_delta_step(layer, x_in, {'zh_a': 0.8}, compiled, PrefixCursorState({}), shared_basis=basis, spec=spec)
d_zh_b, _, _ = compute_layer_delta_step(layer, x_in, {'zh_b': 0.8}, compiled, PrefixCursorState({}), shared_basis=basis, spec=spec)
d_en_a, _, _ = compute_layer_delta_step(layer, x_in, {'en_a': 0.8}, compiled, PrefixCursorState({}), shared_basis=basis, spec=spec)
d_en_b, _, _ = compute_layer_delta_step(layer, x_in, {'en_b': 0.8}, compiled, PrefixCursorState({}), shared_basis=basis, spec=spec)

zh_rel_diff = float((d_zh_a.float() - d_zh_b.float()).norm() / d_zh_a.float().norm().clamp_min(1e-12))
en_rel_diff = float((d_en_a.float() - d_en_b.float()).norm() / d_en_a.float().norm().clamp_min(1e-12))
zh_cos = float(torch.nn.functional.cosine_similarity(d_zh_a.float().flatten(), d_zh_b.float().flatten(), dim=0))
en_cos = float(torch.nn.functional.cosine_similarity(d_en_a.float().flatten(), d_en_b.float().flatten(), dim=0))

# H2: 500 casual slots invariance on real GPU hidden states
gate = ECGate(GateCalibrationConfig(deadzone_beta=12.0))
trajs = []
for q, r in (('Format the date string in UTC.', 'format_date --zone utc'),
             ('Sort visible tags by name.', 'list_tags --sort name'),
             ('Show a compact metadata summary.', 'show_metadata --view short'),
             ('Check the schema for the JSON report.', 'check_schema --format json'),
             ('View the manifest differences.', 'read_manifest --view diff'),
             ('Report progress grouped by queue.', 'show_progress --group queue'),
             ('Show the archive size in bytes.', 'report_size --unit bytes'),
             ('List visible endpoints for the west region.', 'list_endpoints --region west'),
             ('View the most recent trace.', 'view_trace --range latest'),
             ('Print a text preview of the layout.', 'preview_layout --format text'),
             ('以表格查看现有权限。', 'view_access --format table'),
             ('查看东区运行统计。', 'read_stats --region east'),
             ('按名称列出有效配置版本。', 'list_versions --sort name'),
             ('查看导入服务的状态。', 'view_service --name import'),
             ('读取默认报告模板。', 'read_template --name default'),
             ('显示汇总记录数，按类别分组。', 'count_records --group category'),
             ('只显示诊断的摘要。', 'view_diagnostics --view summary'),
             ('查看静态资源加载耗时统计。', 'read_timing --scope static'),
             ('显示本周值班交接摘要。', 'show_handoff --range week'),
             ('确认本地索引文件可读。', 'check_index --mode read')):
    h = torch.stack([adapter.probe_text(q, header=ROLLING_HEADER, assistant_prefix=p) for p in ('', r)])
    u = adapter.probe_text(q, header=ROLLING_HEADER, pool='tokens')
    trajs.append((h, u, [set(), set()]))
feats = torch.cat([h for h, _, _ in trajs])
gate.fit_base(feats, feats.new_tensor([0., 1.] * len(trajs)),
              hidden_user=torch.stack([u.mean(0) for _, u, _ in trajs]), provider_params=cal.gate_params)
core_unit = {'unit_id': 'core', 'claim_text': '主色调配置为 #0f766e', 'rendered_text': '主色调配置为 #0f766e',
             'weight': 0.95, 'value_form': 'verbatim_symbol', 'canonical_value': '#0f766e',
             'concept_views': ['页面品牌主色调色号', '界面主视觉配色变量']}
enc_last = lambda t: adapter.probe_text(t, header=ROLLING_HEADER, pool='last')
enc_user = lambda t: adapter.probe_text(t, header=ROLLING_HEADER, pool='user')
bank_small = gate.compile_bank([core_unit], enc_last, adapter.tokenizer, encode_user=enc_user)
th_small = gate.calibrate_conformal(trajs, bank_small)
chatter_vec_last = enc_last('今天天气不错，随意聊聊家常。')
chatter_vec_user = enc_user('今天天气不错，随意聊聊家常。')
chatter_units = [{'unit_id': f'chat_{i}', 'claim_text': f'闲聊记录编号 {i}', 'rendered_text': f'闲聊记录编号 {i}',
                  'weight': 0.5, 'value_form': 'persona_register', 'concept_views': [f'日常寒暄话题 {i}']} for i in range(500)]
def enc_cached_last(t):
    return enc_last(t) if '闲聊' not in t and '寒暄' not in t else chatter_vec_last
def enc_cached_user(t):
    return enc_user(t) if '闲聊' not in t and '寒暄' not in t else chatter_vec_user
bank_501 = gate.compile_bank([core_unit, *chatter_units], enc_cached_last, adapter.tokenizer, encode_user=enc_cached_user)
th_501 = gate.calibrate_conformal(trajs, bank_501)
query_seq = adapter.probe_text('前序五百句日常铺垫。' * 40 + '请问当前页面品牌主色调色号是多少？', header=ROLLING_HEADER, pool='tokens')
query_h = adapter.probe_text('请问当前页面品牌主色调色号是多少？', header=ROLLING_HEADER, pool='last')
dec_small = gate.step_gate(query_h, GateLatchState({}), (), {}, bank=bank_small, threshold=th_small, h_user_seq=query_seq)
dec_501 = gate.step_gate(query_h, GateLatchState({}), (), {}, bank=bank_501, threshold=th_501, h_user_seq=query_seq)

out_path.write_text(json.dumps({
    'model_tag': model_dir.split('/')[-1],
    'calibration_sha256': cal.sha256,
    'h1_edge_swap': {
        'zh_l2_relative_diff': zh_rel_diff,
        'en_l2_relative_diff': en_rel_diff,
        'zh_cosine_similarity': zh_cos,
        'en_cosine_similarity': en_cos,
        'non_commutative_verified': zh_rel_diff > 0.2 and en_rel_diff > 0.2,
    },
    'h2_500_chatter_and_long_prompt': {
        'gamma_core_1_slot': th_small.gamma_by_uid['core'],
        'gamma_core_501_slots': th_501.gamma_by_uid['core'],
        'gamma_shift_abs': abs(th_501.gamma_by_uid['core'] - th_small.gamma_by_uid['core']),
        'gain_core_1_slot': dec_small.active_gains.get('core', 0.0),
        'gain_core_501_slots': dec_501.active_gains.get('core', 0.0),
        'false_chatter_activations_out_of_500': sum(1 for k in dec_501.active_gains if k.startswith('chat_')),
    },
}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print('[h1_h2_probe] saved', out_path, flush=True)
PYPROBE

  ARENA_ARMS="${ARENA_ARMS:-Bridge-D Agent-T4-Full Agent-Full Agent-Compact Agent-RAG Base-SingleTurn Arm-4c}"
  echo "[pubbench] $(date -Iseconds) stage 2c: running RollingArena builtin (112-turn Dev + Dim-2) on ${MODEL_TAG}"
  # shellcheck disable=SC2086
  "$PY" -B -m rolling.agent_arena run \
    --model-dir "$MODEL_DIR" \
    --bge-dir "$BGE_DIR" \
    --provider-cal-path "$CAL_DIR/provider_cal.pt" \
    --arms $ARENA_ARMS \
    --out-dir "/content/out/arena_builtin_${MODEL_TAG}" \
    --cuda-memory-fraction "$CUDA_MEM_FRACTION" \
    --resume
  [ "${ARENA_ONLY:-0}" = "1" ] && exit 0

  echo "[pubbench] $(date -Iseconds) stage 2d: running RollingArena fresh blind suite (96 D1 + 24 D2) on ${MODEL_TAG}"
  # shellcheck disable=SC2086
  "$PY" -B -m rolling.agent_arena run \
    --model-dir "$MODEL_DIR" \
    --bge-dir "$BGE_DIR" \
    --provider-cal-path "$CAL_DIR/provider_cal.pt" \
    --suite-dir "$PWD/data/weekly-1119-native-mac/fresh-rolling-20261129" \
    --arms $ARENA_ARMS \
    --out-dir "/content/out/arena_fresh_${MODEL_TAG}" \
    --cuda-memory-fraction "$CUDA_MEM_FRACTION" \
    --resume
fi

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

echo "[pubbench] $(date -Iseconds) stage 3: launching dsh_bridge.colab_server on 127.0.0.1:${PORT}"
"$PY" -B -m dsh_bridge.colab_server \
  --model-dir "$MODEL_DIR" \
  --provider-cal-path "$CAL_DIR/provider_cal.pt" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --max-context-tokens "$MAX_CONTEXT_TOKENS" \
  --cuda-memory-fraction "$CUDA_MEM_FRACTION" \
  >"$LIVE_SERVER_LOG" 2>&1 &
SERVER_PID=$!

HEALTH_JSON=""
for _ in $(seq 1 450); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    cp "$LIVE_SERVER_LOG" "$OUT_SERVER_LOG" 2>/dev/null || true
    echo "[pubbench] ERROR: colab_server exited prematurely; tail log:" >&2
    tail -n 60 "$LIVE_SERVER_LOG" >&2 || true
    exit 1
  fi
  if HEALTH_JSON=$(curl -fsS --max-time 3 -H "Authorization: Bearer ${DSH_BRIDGE_TOKEN}" "http://127.0.0.1:${PORT}/health" 2>/dev/null); then
    echo "[pubbench] $(date -Iseconds) local server healthy: ${HEALTH_JSON}"
    break
  fi
  sleep 2
done

if [ -z "$HEALTH_JSON" ]; then
  cp "$LIVE_SERVER_LOG" "$OUT_SERVER_LOG" 2>/dev/null || true
  echo "[pubbench] ERROR: /health timed out on port ${PORT}" >&2
  exit 1
fi

run_one_bench() {
  local t_tag="$1" t_cli="$2" t_data="$3" t_sub="$4" t_lim="$5" t_max_tok="$6" t_sidx="${7:-$SHARD_INDEX}" t_nshards="${8:-$NUM_SHARDS}"
  local t_out="/content/out/pubbench_${t_tag}_${MODEL_TAG}_s${t_sidx}of${t_nshards}"
  mkdir -p "$t_out"
  local args=(
    --bench "$t_cli"
    --server-url "http://127.0.0.1:${PORT}"
    --out-dir "$t_out"
    --arms "$PUB_ARMS"
    --shard-index "$t_sidx"
    --num-shards "$t_nshards"
    --max-tokens "$t_max_tok"
    --max-context-chars "$PUB_MAX_CONTEXT_CHARS"
  )
  if [ -n "$t_data" ]; then
    args+=(--data-path "$t_data")
  fi
  if [ -n "$t_sub" ]; then
    args+=(--subset-ids "$t_sub")
  fi
  if [ -n "$t_lim" ]; then
    args+=(--limit-corpora "$t_lim")
  fi
  echo "[pubbench] $(date -Iseconds) stage 4: running ${t_tag} (${t_cli}, shard ${t_sidx}/${t_nshards}) -> ${t_out}"
  "$PY" -B -m dsh_bridge.public_mem_bench "${args[@]}"
}

set +e
BENCH_RC=0
if [ -n "${PUB_TASKS:-}" ]; then
  IFS=';' read -r -a TASK_ARR <<< "$PUB_TASKS"
  for spec in "${TASK_ARR[@]}"; do
    [ -z "$spec" ] && continue
    IFS='|' read -r t_tag t_cli t_data t_sub t_lim t_max_tok t_sidx t_nshards <<< "$spec"
    run_one_bench "$t_tag" "$t_cli" "$t_data" "$t_sub" "$t_lim" "${t_max_tok:-$PUB_MAX_TOKENS}" "${t_sidx:-$SHARD_INDEX}" "${t_nshards:-$NUM_SHARDS}"
    rc=$?
    if [ "$rc" -ne 0 ]; then
      BENCH_RC="$rc"
      break
    fi
  done
else
  run_one_bench "$PUB_BENCH" "$CLI_BENCH" "$DATA_PATH" "$SUBSET_PATH" "$PUB_LIMIT_CORPORA" "$PUB_MAX_TOKENS" "$SHARD_INDEX" "$NUM_SHARDS"
  BENCH_RC=$?
fi
set -e
cp "$LIVE_SERVER_LOG" "$OUT_SERVER_LOG" 2>/dev/null || true
echo "[pubbench] $(date -Iseconds) public_mem_bench finished with rc=${BENCH_RC}"
exit "$BENCH_RC"
