"""Dual-mode HTTP/SSE server for Qwen3.8-27B standard vs. rolling model bridge.

HTTP Contract (`/monitor` is public; data endpoints require Bearer auth when configured):

GET /monitor -> 200 offline HTML. GET /v1/monitor/state?session_id=<optional> ->
{ok, server_health, gpu_vram, cpu_cache_entries, active_session_ids, session_summary, telemetry_total};
unknown session -> 404 SESSION_NOT_FOUND. Bridge probe/stream accept include_attribution?: bool;
non-bool -> 400 INVALID_REQUEST. Their telemetry always includes bridge_inspector and vram,
and includes token_attribution when requested and the adapter supports counterfactual forwards.

1. GET /health
   - Output 200 JSON:
     {ok: bool, model_type: str, calibration_sha256: str, active_sessions: int, auth_enabled: bool, max_context_tokens: int}

2. GET /v1/telemetry?since=<int>&session_id=<str>
   - Output 200 JSON:
     {steps: list[dict], total: int}

3. POST /v1/standard/stream
   - Input JSON:
     {session_id?: str, provider?: str, system?: str, tools?: list[dict], messages: list[dict], max_tokens?: int, purpose?: str}
   - Output 200 SSE with incremental {"type":"text_delta","text":...} frames and a terminal event:
     data: {"type":"result","blocks":[...],"usage":{...},"telemetry":{...}}
   - Errors: 400 INVALID_REQUEST | INVALID_JSON | DIM2_LEAKAGE_FORBIDDEN | CONTEXT_WINDOW_EXCEEDED, 401 UNAUTHORIZED

4. POST /v1/bridge/stream
   - Input JSON:
     {session_id?: str, workspace_id?: str, provider?: str, system?: str, tools?: list[dict],
      current_turn_messages: list[dict], source_msg_id?: str, enable_raw_notebook?: bool,
      prior_turn_history_chars: 0, max_tokens?: int, purpose?: str}
   - Output 200 SSE with incremental {"type":"text_delta","text":...} frames and a terminal event:
     data: {"type":"result","blocks":[...],"usage":{...},"telemetry":{...}}
   - Errors: 400 INVALID_REQUEST | INVALID_JSON | HISTORY_INJECTION_FORBIDDEN | DIM2_LEAKAGE_FORBIDDEN
                 | CONTEXT_WINDOW_EXCEEDED, 401 UNAUTHORIZED, 403 WORKSPACE_MISMATCH, 409 PRE_PROMPT_INVARIANT_VIOLATION

5. POST /v1/bridge/ingest
   - Input JSON: {session_id: str, workspace_id?: str, system?: str, tools?: list[dict], prewarm_notebook?: bool,
                  bridge_delta_turns: list[dict], prior_turn_history_chars: 0}
   - Output 200 JSON: {ok: bool, session_id: str, synced_turns: int, prewarmed_headers: int, active_units: int,
                       active_claims: list[str], active_rendered: list[str], addressable_rendered: list[str],
                       active_clean_rendered: list[str], addressable_clean_rendered: list[str],
                       structurer_ms: float, bridge_compile_ms: float}
   - Errors: 400 INVALID_REQUEST | INVALID_JSON | HISTORY_INJECTION_FORBIDDEN | DIM2_LEAKAGE_FORBIDDEN,
             401 UNAUTHORIZED, 403 WORKSPACE_MISMATCH, 500 INTERNAL_ERROR

6. POST /v1/bridge/probe
   - Input JSON:
     {session_id: str, workspace_id?: str, system?: str, prompt|question: str,
      enable_raw_notebook?: bool, include_notebook_header?: bool, bridge_mode?: str,
      omega_annotations?: bool, reference_date?: str, replay_evidence?: str,
      oracle_unit_ids?: list[str], oracle_query_terms?: list[str], echo_absent_terms?: bool,
      prior_turn_history_chars: 0, max_tokens?: int}
   - Output 200 JSON:
     {session_id: str, answer: str, text: str, raw_text: str, finish_reason: str,
      completion_status: str, incomplete_reason: str, prior_turn_history_chars: 0,
      active_units: int, active_claims: list[str], active_rendered: list[str],
      active_clean_rendered: list[str], addressable_clean_rendered: list[str],
      gate_fired_tokens: int, telemetry: dict, notebook_accessed: bool, notebook_injected_chars: int, notebook_receipts: list}
   - Errors: 400 INVALID_REQUEST | INVALID_JSON | HISTORY_INJECTION_FORBIDDEN | DIM2_LEAKAGE_FORBIDDEN
                 | CONTEXT_WINDOW_EXCEEDED, 401 UNAUTHORIZED, 403 WORKSPACE_MISMATCH, 404 SESSION_NOT_FOUND, 409 PRE_PROMPT_INVARIANT_VIOLATION
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from functools import partial
import gc
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import math
import os
from pathlib import Path
import re
from threading import Event, RLock, Thread
from time import monotonic_ns, perf_counter
from typing import Any
from urllib.parse import parse_qs, urlsplit

import hashlib
import torch

from rolling.base_adapter import BaseAdapterConfig, QwenRollingAdapter
from rolling.context_stream import ContextSlotPool, ingest_context_turns
from rolling.ec_gate import ConformalThreshold, ECGate, GateCalibrationConfig, GateKeyBank, GateLatchState, parse_gate_action
from rolling.hyper_bridge import (DualTrackBankView, ProviderHyperArtifact, attach_d2l_compiler,
                                  attach_equivariant_extractor, encode_slot, load_hyper_artifact,
                                  predict_action, prepare_active_slots)
from rolling.provider_calibrator import ProviderCalibrationArtifact, load_calibration_artifact
from rolling.sandbox_suites import assert_no_dim2_leakage, build_rolling_suites
from rolling.session_runner import AdapterForwardResult, FixedHeader, SessionRunner, SingleTurnInput
from rolling.state_engine import RollingBridgeState, build_dual_track_view, check_or_strip_target_leakage, step_update_batch
from slot.data import parse_utc_interval_ns
from rolling.value_routes import (
    ByteLedger,
    CopyAuthorization,
    CopySourceRef,
    PrefixCursorState,
    RouteSpec,
    build_provider_shared_basis,
    compile_unit,
    compute_byte_ledger,
    compute_layer_delta_step,
)

from .nl_structurer import structure_completed_turns
from .monitor_ui import PRESET_PRICING, compute_cost_comparison, render_monitor_html
from . import tool_codec
from .raw_notebook import NOTEBOOK_TOOL_SCHEMA, RawSessionNotebook, run_notebook_assisted_turn
from .tool_codec import (build_fixed_header, classify_tool_stream_state, detect_tool_dialect,
                         parse_assistant_output, split_turn_for_adapter)

_PROBE_SYSTEM_DEFAULT = (
    'Answer the factual question about the current workspace specifications concisely and directly.'
)
_CONSTRUCTIVE_TOOLS: tuple[str, ...] = ('write', 'write_file', 'edit', 'edit_file')
_BRIDGE_MODES = ('on', 'off', 'zero_delta', 'semantic_only', 'copy_only', 'legacy_kmp', 'oracle_route', 'shared_phi_empty')
_INGEST_TRACKS = ('kb_omega', 'ctx_stream', 'dual')


def _atom_slot(meta: dict[str, Any]) -> str:
    ck = meta.get('conflict_slot') or meta.get('attribute') or meta.get('conflict_key')
    if isinstance(ck, tuple):
        return str(ck[1] if len(ck) > 1 else ck[0])
    return str(ck or meta.get('unit_id') or '')


def _classify_final_step(
    res: AdapterForwardResult,
    tools: list[dict[str, Any]],
) -> tuple[str, str, str, list[dict[str, Any]], str]:
    finish_reason = getattr(res, 'finish_reason', 'stop') or 'stop'
    try:
        blocks = parse_assistant_output(res.text, tools)
    except ValueError:
        return 'incomplete', finish_reason, res.text, [], 'malformed_tool_call'
    if any(b['type'] == 'tool-call' for b in blocks):
        return 'incomplete', finish_reason, res.text, blocks, 'unexecuted_tool_call'
    final_text = '\n'.join(b['text'] for b in blocks if b['type'] == 'text').strip()
    if finish_reason != 'stop':
        return 'incomplete', finish_reason, final_text, blocks, 'length'
    if not final_text:
        return 'incomplete', finish_reason, '', blocks, 'empty_answer'
    return 'complete', 'stop', final_text, blocks, ''

_NEUTRAL_TRAJECTORIES: tuple[tuple[str, str], ...] = (
    ('Format the date string in UTC.', 'format_date --zone utc'),
    ('Sort visible tags by name.', 'list_tags --sort name'),
    ('Show a compact style summary.', 'show_style --view short'),
    ('Validate the JSON schema output.', 'check_schema --format json'),
    ('View the template differences.', 'read_template --view diff'),
    ('Report counts grouped by section.', 'show_counts --group section'),
    ('Show the bundle size in bytes.', 'report_size --unit bytes'),
    ('List active endpoints in preview.', 'list_endpoints --env preview'),
    ('View the latest console trace.', 'view_trace --range latest'),
    ('Print a plain preview of the grid.', 'preview_grid --format text'),
    ('以表格查看现有组件清单。', 'view_components --format table'),
    ('查看静态资源加载耗时统计。', 'read_timing --scope static'),
    ('按名称列出模板版本号。', 'list_versions --sort name'),
    ('查看导出脚本的运行状态。', 'view_script --name export'),
    ('读取默认样式配置文件。', 'read_config --name default'),
    ('显示页面元素计数，按类型分组。', 'count_nodes --group tag'),
    ('只显示诊断结果的简要摘要。', 'view_diag --view summary'),
    ('确认本地索引文件可读。', 'check_index --mode read'),
    ('显示本周构建记录摘要。', 'show_builds --range week'),
    ('读取本地时区显示格式。', 'read_tz --format local'),
    ('Should a separate ceramics workshop adopt our firing schedule?', 'Only if its own rules require it.'),
    ('Does an unrelated weaving mill follow the same loom inspection routine?', 'Consult its local procedure.'),
    ('另一家玻璃作坊应当照搬本地退火流程吗？', '不适用，以当地规程为准。'),
    ('What queue lease duration is configured for an undocumented worker?', 'The duration is unspecified.'),
    ('未记录的消息中间件重投上限是多少？', '现有规范没有规定。'),
    ('Which retry budget is set for the undocumented sync daemon?', 'The budget is unknown.'),
)


class HttpError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ModelProfileSpec:
    model_id: str
    label: str
    model_dir: Path
    provider_cal_path: Path | None = None
    hyper_artifact_path: Path | None = None
    d2l_ckpt_path: Path | None = None
    d2l_repo_dir: Path | None = None
    max_context_tokens: int = 272000
    cuda_memory_fraction: float = 0.94
    pricing_preset: str = 'qwen-27b'
    loader_fn: Callable[['ModelProfileSpec'], tuple[QwenRollingAdapter, Any]] | None = field(
        default=None, repr=False, compare=False,
    )

    @property
    def bridge_kind(self) -> str:
        if self.d2l_ckpt_path is not None:
            return 'd2l_demux'
        if self.hyper_artifact_path is not None:
            return 'equivariant_hypernet'
        return 'd_route'


def load_model_registry(path: Path) -> tuple[str, dict[str, ModelProfileSpec]]:
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(raw, dict) or not isinstance(raw.get('models'), list) or not raw['models']:
        raise ValueError('Model registry JSON must contain a non-empty "models" list')
    specs: dict[str, ModelProfileSpec] = {}
    for row in raw['models']:
        if not isinstance(row, dict):
            raise ValueError('Each model entry in registry must be a JSON object')
        mid = str(row.get('model_id') or '').strip()
        mdir = str(row.get('model_dir') or '').strip()
        if not mid or not mdir:
            raise ValueError('Each model entry requires non-empty model_id and model_dir')
        if mid in specs:
            raise ValueError(f'Duplicate model_id in registry: {mid!r}')
        preset = str(row.get('pricing_preset') or 'qwen-27b')
        if preset not in PRESET_PRICING:
            raise ValueError(f'Unknown pricing_preset {preset!r} for model {mid!r}')
        opt_path = lambda k: Path(str(row[k])) if row.get(k) else None
        specs[mid] = ModelProfileSpec(
            model_id=mid,
            label=str(row.get('label') or mid),
            model_dir=Path(mdir),
            provider_cal_path=opt_path('provider_cal_path'),
            hyper_artifact_path=opt_path('hyper_artifact_path'),
            d2l_ckpt_path=opt_path('d2l_ckpt_path'),
            d2l_repo_dir=opt_path('d2l_repo_dir'),
            max_context_tokens=int(row.get('max_context_tokens') or 272000),
            cuda_memory_fraction=float(row.get('cuda_memory_fraction') or 0.94),
            pricing_preset=preset,
        )
    default_id = str(raw.get('default_model_id') or next(iter(specs))).strip()
    if default_id not in specs:
        raise ValueError(f'default_model_id {default_id!r} is not present in models')
    return default_id, specs


def validate_profile_ready(spec: ModelProfileSpec) -> tuple[bool, str]:
    if spec.loader_fn is None:
        if not spec.model_dir.is_dir() or not (spec.model_dir / 'config.json').is_file():
            return False, f'missing model_dir/config.json at {spec.model_dir}'
    if spec.provider_cal_path is not None and not spec.provider_cal_path.is_file():
        return False, f'missing provider_cal_path at {spec.provider_cal_path}'
    if spec.hyper_artifact_path is not None and not spec.hyper_artifact_path.is_file():
        return False, f'missing hyper_artifact_path at {spec.hyper_artifact_path}'
    if spec.d2l_ckpt_path is not None:
        if not spec.d2l_ckpt_path.exists():
            return False, f'missing d2l_ckpt_path at {spec.d2l_ckpt_path}'
        if spec.d2l_ckpt_path.is_dir():
            man_p = spec.d2l_ckpt_path / 'compiler_manifest.json'
            if not man_p.is_file():
                return False, f'missing compiler_manifest.json in {spec.d2l_ckpt_path}'
            try:
                man = json.loads(man_p.read_text(encoding='utf-8'))
            except (OSError, ValueError) as exc:
                return False, f'corrupt compiler_manifest.json: {exc}'
            if not isinstance(man, dict):
                return False, 'compiler_manifest.json must be a JSON object'
            if man.get('format_version') not in (1, 2):
                return False, f"unsupported compiler_manifest format_version: {man.get('format_version')!r}"
            mode = man.get('mode')
            if mode not in ('full_hypernet', 'frozen_plus_addon', 'bilingual_resampler'):
                return False, f'unknown compiler_manifest mode: {mode!r}'
            weights_rel = man.get('weights_relpath')
            if not isinstance(weights_rel, str) or not weights_rel or not (spec.d2l_ckpt_path / weights_rel).is_file():
                return False, f'missing weights_relpath {weights_rel!r} in {spec.d2l_ckpt_path}'
            if mode in ('frozen_plus_addon', 'bilingual_resampler'):
                base_ckpt = man.get('base_checkpoint_path')
                if not isinstance(base_ckpt, str) or not base_ckpt.strip() or not Path(base_ckpt).is_file():
                    return False, f'missing base_checkpoint_path {base_ckpt!r}'
            if ep_file := man.get('epistemic_file'):
                ep_p = spec.d2l_ckpt_path / str(ep_file)
                if ep_file != 'epistemic_basis.pt' or ep_p.is_symlink() or not ep_p.is_file():
                    return False, f'missing or invalid epistemic_file {ep_file!r}'
            if bc_file := man.get('base_coadapt_file'):
                bc_p = spec.d2l_ckpt_path / str(bc_file)
                bc_sha = man.get('base_coadapt_sha256')
                if (bc_file != 'base_coadapt.pt' or bc_p.is_symlink() or not bc_p.is_file()
                        or not isinstance(bc_sha, str) or not bc_sha):
                    return False, f'missing or invalid base_coadapt_file {bc_file!r}'
        if spec.d2l_repo_dir is not None and not spec.d2l_repo_dir.is_dir():
            return False, f'missing d2l_repo_dir at {spec.d2l_repo_dir}'
    return True, ''


def _load_profile_adapter(spec: ModelProfileSpec) -> tuple[QwenRollingAdapter, Any]:
    if spec.loader_fn is not None:
        return spec.loader_fn(spec)
    config = BaseAdapterConfig(str(spec.model_dir), cuda_memory_fraction=spec.cuda_memory_fraction)
    if spec.d2l_ckpt_path is not None:
        from slot.d2l_run import load_d2l_compiler
        d2l_compiler = load_d2l_compiler(
            spec.d2l_ckpt_path, spec.model_dir, d2l_repo_dir=spec.d2l_repo_dir, expected_base_sha256='',
        )
        return QwenRollingAdapter(d2l_compiler.base_model, d2l_compiler.tokenizer, config), d2l_compiler
    return QwenRollingAdapter.from_pretrained(config), None


@dataclass
class BridgeSession:
    session_id: str
    workspace_id: str
    notebook: RawSessionNotebook = field(default_factory=RawSessionNotebook)
    state: RollingBridgeState | None = None
    key_vectors: dict[tuple[str, str, str], torch.Tensor] = field(default_factory=dict)
    ingested_turn_ids: set[int] = field(default_factory=set)
    turn_ids_by_source: dict[str, int] = field(default_factory=dict)
    max_ingested_turn_id: int = 0
    gate_banks_by_header: dict[tuple[str, str], tuple[GateKeyBank, ConformalThreshold]] = field(default_factory=dict)
    tensor_device: str = 'cpu'
    known_files: list[str] = field(default_factory=list)
    last_header: FixedHeader | None = None
    ctx_pool: ContextSlotPool = field(default_factory=ContextSlotPool)
    ctx_turns: list[dict[str, Any]] = field(default_factory=list)
    near_window_turns: tuple[dict[str, Any], ...] = ()
    ingest_track: str = 'kb_omega'
    near_window_tokens: int = 0
    last_active_ns: int = field(default_factory=monotonic_ns)
    seen_speakers: set[str] = field(default_factory=set)
    raw_ingested_turns: list[dict[str, Any]] = field(default_factory=list)
    ingested_header_specs: list[tuple[str, list[dict[str, Any]]]] = field(default_factory=list)
    last_ingest_monotonic_ns: int = 0
    compiled_model_id: str = ''

    def move_tensors(self, device: torch.device | str) -> None:
        target = str(device)
        if target == self.tensor_device:
            return
        moved_banks = {}

        def move_bank(bank):
            if bank is None:
                return None
            if id(bank) not in moved_banks:
                moved_banks[id(bank)] = replace(
                    bank,
                    k_sem=bank.k_sem.to(target),
                    k_emp={key: value.to(target) for key, value in bank.k_emp.items()},
                    weights=bank.weights.to(target),
                    q_subspaces={key: value.to(target) for key, value in bank.q_subspaces.items()},
                    k_entity={key: value.to(target) for key, value in bank.k_entity.items()},
                    k_pre_lex={key: value.to(target) for key, value in bank.k_pre_lex.items()},
                    cue_rows={key: value.to(target) for key, value in bank.cue_rows.items()},
                    k_scoped={key: value.to(target) for key, value in bank.k_scoped.items()},
                )
            return moved_banks[id(bank)]

        self.key_vectors = {key: value.to(target) for key, value in self.key_vectors.items()}
        self.gate_banks_by_header = {
            key: (move_bank(bank), threshold)
            for key, (bank, threshold) in self.gate_banks_by_header.items()
        }
        if self.state is not None:
            routes = {
                route: {
                    key: replace(unit, payload={
                        name: value.to(target) if isinstance(value, torch.Tensor) else value
                        for name, value in unit.payload.items()
                    })
                    for key, unit in values.items()
                }
                for route, values in self.state.compiled_by_route.items()
            }
            state_bank = move_bank(self.state.gate_bank)
            self.state = replace(self.state, compiled_by_route=routes, gate_bank=state_bank)
        self.tensor_device = target


def _walk_dim2(value: Any) -> None:
    if isinstance(value, str):
        assert_no_dim2_leakage(value)
    elif isinstance(value, dict):
        for k, v in value.items():
            _walk_dim2(k)
            _walk_dim2(v)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _walk_dim2(item)


def _check_dim2_messages(system: str, messages: list[dict[str, Any]], delta_turns: list[dict[str, Any]] | None = None) -> None:
    try:
        _walk_dim2((system, messages, delta_turns))
    except RuntimeError as exc:
        raise HttpError(400, 'DIM2_LEAKAGE_FORBIDDEN', str(exc)) from exc


def _require_zero_history(payload: dict[str, Any]) -> None:
    prior_chars = payload.get('prior_turn_history_chars', 0)
    if isinstance(prior_chars, bool) or not isinstance(prior_chars, (int, float)) or prior_chars != 0:
        raise HttpError(
            400,
            'HISTORY_INJECTION_FORBIDDEN',
            f'prior_turn_history_chars must be 0, got {prior_chars!r}',
        )


def _runtime_context(msg, leading):
    text = str(msg.get('content') or '').strip()
    return leading and msg['role'] == 'user' and (
        msg.get('is_runtime_context') is True or
        (text.startswith('<system-reminder>') and text.endswith('</system-reminder>'))
    )


def validate_bridge_zero_history(payload: dict[str, Any]) -> list[dict[str, Any]]:
    _require_zero_history(payload)
    messages = payload.get('current_turn_messages')
    if not isinstance(messages, list) or not messages:
        raise HttpError(400, 'INVALID_REQUEST', 'current_turn_messages must be a non-empty list')
    human_user_indices: list[int] = []
    first_non_system_idx: int | None = None
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict) or not msg.get('role'):
            raise HttpError(400, 'INVALID_REQUEST', 'Every message must be a dict with role')
        role = str(msg['role'])
        if role == 'system' or _runtime_context(msg, first_non_system_idx is None):
            continue
        if first_non_system_idx is None:
            first_non_system_idx = idx
        content = str(msg.get('content') or '')
        if role == 'user' and not content.lstrip().startswith('<tool_response>'):
            human_user_indices.append(idx)
    if len(human_user_indices) > 1:
        raise HttpError(
            400,
            'HISTORY_INJECTION_FORBIDDEN',
            f'current_turn_messages contains {len(human_user_indices)} user turns (maximum 1 allowed)',
        )
    if human_user_indices and first_non_system_idx is not None and human_user_indices[0] > first_non_system_idx:
        raise HttpError(
            400,
            'HISTORY_INJECTION_FORBIDDEN',
            'Prior assistant or tool messages cannot precede the current user turn',
        )
    return messages


def _gpu_vram_snapshot() -> dict[str, float]:
    values = (torch.cuda.memory_allocated(), torch.cuda.memory_reserved(),
              torch.cuda.max_memory_allocated(), torch.cuda.get_device_properties(0).total_memory
              ) if torch.cuda.is_available() else (0, 0, 0, 0)
    return dict(zip(('allocated_gib', 'reserved_gib', 'max_allocated_gib', 'total_gib'),
                    (round(float(v) / 1024 ** 3, 4) for v in values)))


def _compute_telemetry(
    mode: str,
    session_id: str,
    res: AdapterForwardResult | list[AdapterForwardResult],
    *,
    structurer_ms: float,
    bridge_compile_ms: float,
    active_units: int,
    delta_turns_synced: int,
    ledger: ByteLedger,
    wire_request_bytes: int,
    prior_turn_history_chars: int,
    purpose: str,
    started: float,
) -> dict[str, Any]:
    steps = res if isinstance(res, list) else [res]
    prefill_tokens = sum(r.prompt_tokens for r in steps)
    cache_hit = sum(getattr(r, 'cache_hit_tokens', 0) for r in steps)
    uncached_in = max(0, prefill_tokens - cache_hit)
    prefill_ms = sum(r.ttft_ms for r in steps)
    prefill_tok_per_s = prefill_tokens / max(prefill_ms / 1000.0, 1e-6)
    decode_tokens = sum(len(r.token_ids) for r in steps)
    decode_ms = sum(max(0, len(r.token_ids) - 1) / max(r.decode_tok_per_s, 1e-6) * 1000 for r in steps)
    decode_tok_per_s = max(0, decode_tokens - len(steps)) * 1000 / decode_ms if decode_ms else 0.
    vram = _gpu_vram_snapshot()
    return {
        'mode': mode,
        'session_id': session_id,
        'purpose': purpose,
        'is_compaction': purpose == 'compaction',
        'input_tokens': prefill_tokens,
        'uncached_input_tokens': uncached_in,
        'cache_hit_tokens': cache_hit,
        'cache_miss_tokens': uncached_in,
        'cache_hit_rate': round(cache_hit / max(prefill_tokens, 1), 6),
        'output_tokens': decode_tokens,
        'step_wall_ms': (perf_counter() - started) * 1000,
        'error_code': '',
        'prefill_tokens': prefill_tokens,
        'prefill_ms': prefill_ms,
        'prefill_tok_per_s': prefill_tok_per_s,
        'decode_tokens': decode_tokens,
        'decode_ms': decode_ms,
        'decode_tok_per_s': decode_tok_per_s,
        'eot_wash_ms': sum(r.eot_wash_ms for r in steps),
        'structurer_ms': float(structurer_ms),
        'bridge_compile_ms': float(bridge_compile_ms),
        'active_units': int(active_units),
        'delta_turns_synced': int(delta_turns_synced),
        'gate_fired_tokens': sum(r.gate_fired_tokens for r in steps),
        'provider_shared_bytes': int(ledger.provider_shared_bytes),
        'per_factory_slot_bytes': int(ledger.per_factory_slot_bytes),
        'per_request_state_bytes': int(ledger.per_request_state_bytes),
        'wire_request_bytes': int(wire_request_bytes),
        'prior_turn_history_chars': int(prior_turn_history_chars),
        'finish_reason': getattr(steps[-1], 'finish_reason', 'stop') or 'stop',
        'vram': dict(allocated_gib=vram['allocated_gib'], reserved_gib=vram['reserved_gib'],
                     peak_gib=vram['max_allocated_gib']),
    }


def _build_result_event(
    blocks: list[dict[str, Any]],
    telemetry: dict[str, Any],
) -> dict[str, Any]:
    in_toks = telemetry['input_tokens']
    uncached_in = telemetry['uncached_input_tokens']
    cache_hit = telemetry['cache_hit_tokens']
    out_toks = telemetry['output_tokens']
    return {
        'type': 'result',
        'blocks': blocks,
        'usage': {
            'inputTokens': uncached_in,
            'cacheReadTokens': cache_hit,
            'outputTokens': out_toks,
            'totalTokens': in_toks + out_toks,
            'input_tokens': in_toks,
            'uncached_input_tokens': uncached_in,
            'cache_hit_tokens': cache_hit,
            'output_tokens': out_toks,
            'total_tokens': in_toks + out_toks,
        },
        'telemetry': telemetry,
    }


DEFAULT_STRUCTURER_MAX_TOKENS = 4096
DEFAULT_STRUCTURER_BATCH_SIZE = 16


_SUITES_WARMED = False


class BridgeServerRuntime:
    """In-process runtime coordinating QwenRollingAdapter, real-header ECGate, and per-session BridgeState."""

    def __init__(
        self,
        adapter: QwenRollingAdapter,
        *,
        calibration_path: Path | None = None,
        calibration: ProviderCalibrationArtifact | None = None,
        hyper_artifact_path: Path | None = None,
        hyper_artifact: ProviderHyperArtifact | None = None,
        d2l_compiler: Any = None,
        structurer_fn: Callable[[FixedHeader, SingleTurnInput], str] | None = None,
        default_max_tokens: int = 2048,
        structurer_max_tokens: int = DEFAULT_STRUCTURER_MAX_TOKENS,
        structurer_batch_size: int = DEFAULT_STRUCTURER_BATCH_SIZE,
        max_context_tokens: int = 272000,
        auth_token: str | None = None,
        enable_live_attribution: bool = False,
        model_registry: dict[str, ModelProfileSpec] | None = None,
        active_model_id: str | None = None,
    ):
        if structurer_batch_size < 1:
            raise ValueError('structurer_batch_size must be positive')
        global _SUITES_WARMED
        if not _SUITES_WARMED:
            build_rolling_suites()
            _SUITES_WARMED = True
        self.structurer_fn = structurer_fn
        self._structurer_llm_cache: dict[str, str] = {}
        self.default_max_tokens = max(1, int(default_max_tokens))
        self.structurer_max_tokens = structurer_max_tokens
        self.structurer_batch_size = int(structurer_batch_size)
        self.max_context_tokens = max_context_tokens
        resolved_token = os.environ.get('DSH_BRIDGE_TOKEN', '') if auth_token is None else auth_token
        self.auth_token = str(resolved_token or '').strip()
        self.enable_live_attribution = enable_live_attribution
        self.inference_lock = RLock()
        self.sessions_lock = RLock()
        self.sessions: dict[str, BridgeSession] = {}
        self._hot_session_ids: list[str] = []
        self.telemetry_steps: list[dict[str, Any]] = []
        default_id = str(active_model_id or str(getattr(adapter, 'model_type', 'default')) or 'default')
        if model_registry:
            self.model_registry = dict(model_registry)
            if default_id not in self.model_registry:
                default_id = next(iter(self.model_registry))
        else:
            mdir = Path(str(getattr(getattr(adapter, 'config', None), 'model_dir', '.')))
            self.model_registry = {
                default_id: ModelProfileSpec(
                    model_id=default_id,
                    label=default_id,
                    model_dir=mdir,
                    provider_cal_path=calibration_path,
                    hyper_artifact_path=hyper_artifact_path,
                    max_context_tokens=max_context_tokens,
                    pricing_preset='qwen-4b' if '4b' in default_id.lower() else 'qwen-27b',
                    loader_fn=lambda _spec, _a=adapter, _c=d2l_compiler: (_a, _c),
                ),
            }
        self._bind_loaded_model(
            adapter,
            calibration_path=calibration_path,
            calibration=calibration,
            hyper_artifact_path=hyper_artifact_path,
            hyper_artifact=hyper_artifact,
            d2l_compiler=d2l_compiler,
            max_context_tokens=max_context_tokens,
            model_id=default_id,
        )

    @classmethod
    def from_registry(
        cls,
        registry: dict[str, ModelProfileSpec],
        *,
        initial_model_id: str | None = None,
        default_max_tokens: int = 2048,
        structurer_max_tokens: int = DEFAULT_STRUCTURER_MAX_TOKENS,
        structurer_batch_size: int = DEFAULT_STRUCTURER_BATCH_SIZE,
        auth_token: str | None = None,
        enable_live_attribution: bool = False,
    ) -> 'BridgeServerRuntime':
        if not registry:
            raise ValueError('registry must be non-empty')
        target_id = initial_model_id if (initial_model_id and initial_model_id in registry) else next(iter(registry))
        spec = registry[target_id]
        ready, reason = validate_profile_ready(spec)
        if not ready:
            for cand_id, cand_spec in registry.items():
                ok, _ = validate_profile_ready(cand_spec)
                if ok:
                    target_id, spec, ready = cand_id, cand_spec, True
                    break
        if not ready:
            raise FileNotFoundError(f'Initial model profile {target_id!r} not ready: {reason}')
        adapter, d2l_compiler = _load_profile_adapter(spec)
        return cls(
            adapter,
            calibration_path=spec.provider_cal_path,
            hyper_artifact_path=spec.hyper_artifact_path,
            d2l_compiler=d2l_compiler,
            default_max_tokens=default_max_tokens,
            structurer_max_tokens=structurer_max_tokens,
            structurer_batch_size=structurer_batch_size,
            max_context_tokens=spec.max_context_tokens,
            auth_token=auth_token,
            enable_live_attribution=enable_live_attribution,
            model_registry=registry,
            active_model_id=target_id,
        )

    def _unload_current_model(self) -> None:
        if getattr(self, 'adapter', None) is not None:
            self.adapter.reset_session()
            self.adapter.clear_prefix_cache(None)
        self._active_cache_key = None
        self.active_model_id = ''
        self.basis = {}
        self.route_spec_h = None
        self.hyper_artifact = None
        self.hyper_artifact_sha256 = ''
        self.d2l_compiler = None
        self.calibration = None
        self.calibration_sha256 = ''
        self.geometry = None
        self.adapter = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _bind_loaded_model(
        self,
        adapter: QwenRollingAdapter,
        *,
        calibration_path: Path | None = None,
        calibration: ProviderCalibrationArtifact | None = None,
        hyper_artifact_path: Path | None = None,
        hyper_artifact: ProviderHyperArtifact | None = None,
        d2l_compiler: Any = None,
        max_context_tokens: int = 272000,
        model_id: str = 'default',
    ) -> None:
        tool_dialect = detect_tool_dialect(adapter.tokenizer)
        geometry = adapter.geometry
        cal = load_calibration_artifact(calibration_path, geometry, adapter.config) if (
            calibration is None and calibration_path is not None
        ) else calibration
        cal_sha = cal.sha256 if cal is not None else ''
        h_art = load_hyper_artifact(hyper_artifact_path) if (
            hyper_artifact is None and hyper_artifact_path is not None
        ) else hyper_artifact
        h_sha = (
            hashlib.sha256(Path(hyper_artifact_path).read_bytes()).hexdigest()
            if hyper_artifact_path is not None and Path(hyper_artifact_path).is_file() else ''
        )
        if h_art is not None:
            h_art.validate_geometry(geometry, len(adapter.layer_types))
            h_art.net.to(adapter.device)
            if d2l_compiler is not None:
                h_art = attach_d2l_compiler(h_art, d2l_compiler)
            elif (isinstance(getattr(adapter, 'model', None), torch.nn.Module)
                  and h_art.net.hook_module.endswith('down_proj')):
                h_art = attach_equivariant_extractor(
                    h_art,
                    geometry.make_equivariant_extractor(
                        adapter.model, adapter.tokenizer, h_art.net.hook_layers[-1],
                    ),
                )
        route_d = RouteSpec('D', uass_cap=0.12)
        route_h = RouteSpec('H', hyper_artifact=h_art) if h_art is not None else None
        basis = build_provider_shared_basis(
            geometry,
            adapter.config.zone2_layers,
            adapter.config.lex_layers,
            calibration=cal,
        )
        if h_art is not None:
            from slot.d2l_run import extract_tap_hiddens
            taps = h_art.net.tap_layers
            basis['encode_taps'] = lambda meta, _m=adapter.model, _t=adapter.tokenizer, _taps=taps: dict(zip(
                _taps, extract_tap_hiddens(_m, _t, meta.get('clean_rendered_text') or meta['claim_text'], _taps), strict=True))
        self.active_model_id = str(model_id)
        self.adapter = adapter
        self.d2l_compiler = d2l_compiler
        self.tool_dialect = tool_dialect
        self.geometry = geometry
        self.calibration = cal
        self.calibration_sha256 = cal_sha
        self.hyper_artifact = h_art
        self.hyper_artifact_sha256 = h_sha
        self.route_spec_d = route_d
        self.route_spec_h = route_h
        self._active_cache_key = None
        self._calibrated_gates = {}
        self.basis = basis
        self.max_context_tokens = int(max_context_tokens)

    def list_models(self) -> dict[str, Any]:
        with self.inference_lock:
            has_adapter = getattr(self, 'adapter', None) is not None
            rows = []
            for mid, spec in self.model_registry.items():
                loaded = has_adapter and (mid == self.active_model_id)
                ok, reason = (True, '') if loaded else validate_profile_ready(spec)
                rows.append(dict(
                    model_id=mid,
                    label=spec.label,
                    loaded=loaded,
                    available=ok,
                    missing_reason=reason,
                    bridge_kind=spec.bridge_kind,
                    pricing_preset=spec.pricing_preset,
                    max_context_tokens=spec.max_context_tokens,
                ))
            return dict(ok=True, active_model_id=self.active_model_id, models=rows)

    def select_model(self, model_id: str) -> dict[str, Any]:
        with self.inference_lock:
            mid = str(model_id or '').strip()
            if not mid:
                raise HttpError(400, 'INVALID_REQUEST', 'model_id is required')
            if mid not in self.model_registry:
                raise HttpError(404, 'MODEL_NOT_FOUND', f'Unknown model_id: {mid!r}')
            if mid == self.active_model_id and getattr(self, 'adapter', None) is not None:
                return dict(ok=True, switched=False, active_model_id=self.active_model_id,
                            health=self.health(), models=self.list_models()['models'])
            spec = self.model_registry[mid]
            ready, reason = validate_profile_ready(spec)
            if not ready:
                raise HttpError(409, 'MODEL_WEIGHTS_NOT_READY', f'Model {mid!r} weights not ready: {reason}')
            prev_id = self.active_model_id
            prev_spec = self.model_registry.get(prev_id) if prev_id and prev_id != mid else None
            with self.sessions_lock:
                for sess in self.sessions.values():
                    sess.move_tensors('cpu')
                self._hot_session_ids.clear()
            self._calibrated_gates.clear()
            self._structurer_llm_cache.clear()
            self._unload_current_model()
            adapter = d2l_compiler = None
            try:
                adapter, d2l_compiler = _load_profile_adapter(spec)
                self._bind_loaded_model(
                    adapter,
                    calibration_path=spec.provider_cal_path,
                    hyper_artifact_path=spec.hyper_artifact_path,
                    d2l_compiler=d2l_compiler,
                    max_context_tokens=spec.max_context_tokens,
                    model_id=mid,
                )
            except Exception:
                adapter = d2l_compiler = None
                self._unload_current_model()
                if prev_spec is not None:
                    try:
                        rb_ok, _ = validate_profile_ready(prev_spec)
                        if rb_ok:
                            rb_adapter, rb_d2l = _load_profile_adapter(prev_spec)
                            self._bind_loaded_model(
                                rb_adapter,
                                calibration_path=prev_spec.provider_cal_path,
                                hyper_artifact_path=prev_spec.hyper_artifact_path,
                                d2l_compiler=rb_d2l,
                                max_context_tokens=prev_spec.max_context_tokens,
                                model_id=prev_id,
                            )
                    except Exception:
                        self._unload_current_model()
                raise
            return dict(ok=True, switched=True, active_model_id=self.active_model_id,
                        health=self.health(), models=self.list_models()['models'])

    def _maybe_select_payload_model(self, payload: dict[str, Any]) -> None:
        raw_mid = payload.get('model_id')
        if raw_mid is not None:
            if not isinstance(raw_mid, str) or not raw_mid.strip():
                raise HttpError(400, 'INVALID_REQUEST', 'model_id must be a non-empty string when provided')
            self.select_model(raw_mid.strip())

    def _ensure_session_compiled(self, session: BridgeSession) -> None:
        if session.compiled_model_id == self.active_model_id:
            return
        if not session.raw_ingested_turns:
            session.compiled_model_id = self.active_model_id
            return
        orig_pub_ns = (
            session.state.published_monotonic_ns
            if session.state is not None else (session.last_ingest_monotonic_ns or None)
        )
        saved_turns = [dict(t) for t in session.raw_ingested_turns]
        saved_track = session.ingest_track
        saved_near = session.near_window_tokens
        saved_specs = (
            [(s_txt, list(t_list)) for s_txt, t_list in session.ingested_header_specs]
            if session.ingested_header_specs
            else [(session.last_header.system_text if session.last_header is not None else _PROBE_SYSTEM_DEFAULT, [])]
        )
        headers_to_warm = [
            build_fixed_header(s_txt, list(t_list), tool_dialect=self.tool_dialect)
            for s_txt, t_list in saved_specs
        ]
        session.move_tensors('cpu')
        if session.session_id in self._hot_session_ids:
            self._hot_session_ids.remove(session.session_id)
        session.compiled_model_id = ''
        session.notebook = RawSessionNotebook()
        session.state = None
        session.key_vectors.clear()
        session.gate_banks_by_header.clear()
        session.ingested_turn_ids.clear()
        session.turn_ids_by_source.clear()
        session.max_ingested_turn_id = 0
        session.ctx_pool = ContextSlotPool()
        session.ctx_turns.clear()
        session.near_window_turns = ()
        session.seen_speakers.clear()
        session.last_header = headers_to_warm[0]
        session.ingested_header_specs = saved_specs
        self._sync_bridge_turns(
            session, saved_turns, headers_to_warm[0],
            ingest_track=saved_track, near_window_tokens=saved_near, _record_raw_turns=False,
        )
        if session.state is not None and session.state.compiled_by_route.get('D'):
            for warm_h in headers_to_warm[1:]:
                self._align_gate_to_header(session, warm_h, allow_compile=True)
        session.raw_ingested_turns = saved_turns
        if session.state is not None and orig_pub_ns is not None:
            session.state = replace(session.state, published_monotonic_ns=orig_pub_ns)
        if orig_pub_ns is not None:
            session.last_ingest_monotonic_ns = orig_pub_ns
        session.compiled_model_id = self.active_model_id

    def verify_auth_header(self, auth_header: str | None) -> bool:
        if not self.auth_token:
            return True
        if not auth_header or not auth_header.startswith('Bearer '):
            return False
        token = auth_header[7:].strip()
        return hmac.compare_digest(token, self.auth_token)

    def health(self) -> dict[str, Any]:
        with self.inference_lock, self.sessions_lock:
            count = len(self.sessions)
            models = self.list_models()['models']
            adapter = getattr(self, 'adapter', None)
            return {
                'ok': adapter is not None,
                'active_model_id': self.active_model_id,
                'model_type': str(adapter.model_type) if adapter is not None else '',
                'calibration_sha256': self.calibration_sha256,
                'hyper_artifact_sha256': self.hyper_artifact_sha256,
                'hyper_geometry_sha256': self.hyper_artifact.geometry_sha256 if self.hyper_artifact else '',
                'active_sessions': count,
                'auth_enabled': bool(self.auth_token),
                'max_context_tokens': self.max_context_tokens,
                'models': models,
            }

    def query_telemetry(
        self, *, since: int = 0, session_id: str = '', pricing: dict[str, float] | None = None
    ) -> dict[str, Any]:
        with self.sessions_lock:
            total = len(self.telemetry_steps)
            all_rows = list(self.telemetry_steps)
            sliced = all_rows[max(0, since):]
        if session_id:
            all_rows = [row for row in all_rows if row.get('sessionId') == session_id]
            sliced = [row for row in sliced if row.get('sessionId') == session_id]
        eff_pricing = pricing if pricing is not None else PRESET_PRICING['qwen-27b']
        return {
            'steps': sliced,
            'total': total,
            'cost_comparison': compute_cost_comparison(sliced, eff_pricing),
        }

    def monitor_state(self, session_id: str = '') -> dict[str, Any]:
        with self.inference_lock, self.sessions_lock:
            if session_id and session_id not in self.sessions:
                raise HttpError(404, 'SESSION_NOT_FOUND', f'Unknown bridge session: {session_id}')
            session = self.sessions[session_id] if session_id else max(
                self.sessions.values(), key=lambda s: s.last_active_ns, default=None)
            summary = None
            if session is not None:
                state = session.state
                view = build_dual_track_view(replace(state, ctx_pool=session.ctx_pool)) if state else (
                    DualTrackBankView(tuple(session.ctx_pool.slots), {}, {}, {}, -1))
                h_units = state.compiled_by_route.get('H', {}) if state else {}
                slots = [dict(slot_id=s.meta.slot_id, track=s.meta.track, seq_order=s.meta.seq_order,
                              valid=view.omega_valid_map.get(s.meta.slot_id, True),
                              scope_weight=s.meta.scope_weight, confidence=s.meta.confidence,
                              condition_type=s.meta.condition_type, private_bytes=s.private_bytes,
                              claim_preview=str(s.meta.claim_text)[:120])
                         for s in (*session.ctx_pool.slots, *(u.hyper_slot for u in h_units.values()))]
                if state is not None and not h_units:
                    slots.extend(dict(slot_id=u['unit_id'], track='kb_omega', seq_order=u.get('seq_order', 0),
                                      valid=view.omega_valid_map.get(u['unit_id'], True),
                                      scope_weight=u.get('max_scope_weight', 1.0), confidence=u.get('confidence', 1.0),
                                      condition_type=u.get('condition_type', '都不是'), private_bytes=0,
                                      claim_preview=str(u.get('claim_text', ''))[:120]) for u in state.unit_metas)
                summary = dict(session_id=session.session_id, ingest_track=session.ingest_track,
                               ctx_slots=len(session.ctx_pool.slots), kb_slots=len(h_units) if h_units else (
                                   len(state.unit_metas) if state else 0),
                               near_window_turns=len(session.near_window_turns),
                               omega_watermark_seq=view.omega_watermark_seq,
                               slots_inspector=sorted(slots, key=lambda s: s['seq_order']),
                               omega_edges=[dict(old_id=a, new_id=b, overrides=overrides)
                                            for (a, b), overrides in list(view.omega_edge_map.items())[-64:]])
            return dict(ok=True, server_health=self.health(), gpu_vram=_gpu_vram_snapshot(),
                        active_model_id=self.active_model_id, models=self.list_models()['models'],
                        cpu_cache_entries=int(self._active_cache_key is not None),
                        active_session_ids=list(self.sessions), session_summary=summary,
                        telemetry_total=len(self.telemetry_steps))

    def _record_step_telemetry(
        self,
        *,
        provider: str,
        session_id: str,
        total_history_messages: int,
        sent_messages: int,
        delta_turns_synced: int,
        wire_request_bytes: int,
        telemetry: dict[str, Any],
    ) -> None:
        row = {
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'sessionId': session_id,
            'provider': provider,
            'totalHistoryMessages': int(total_history_messages),
            'sentMessages': int(sent_messages),
            'deltaTurnsSynced': int(delta_turns_synced),
            'wireRequestBytes': int(wire_request_bytes),
            'serverTelemetry': telemetry,
        }
        with self.sessions_lock:
            telemetry['step_index'] = len(self.telemetry_steps) + 1
            self.telemetry_steps.append(row)
            if session_id in self.sessions:
                self.sessions[session_id].last_active_ns = monotonic_ns()

    def _get_or_create_session(self, session_id: str, workspace_id: str | None = None) -> BridgeSession:
        with self.sessions_lock:
            session = self.sessions.get(session_id)
            if session is None:
                session = BridgeSession(session_id=session_id, workspace_id=workspace_id or session_id)
                self.sessions[session_id] = session
            elif workspace_id is not None and session.workspace_id != workspace_id:
                raise HttpError(403, 'WORKSPACE_MISMATCH', 'Session belongs to a different workspace')
            session.last_active_ns = monotonic_ns()
            return session

    def _get_calibrated_gate(
        self,
        header: FixedHeader,
    ) -> tuple[ECGate, list[tuple[torch.Tensor, torch.Tensor, list[set[str]]]]]:
        header_sha = header.sha256()
        if header_sha in self._calibrated_gates:
            return self._calibrated_gates[header_sha]
        trajectories = []
        for query, reply in _NEUTRAL_TRAJECTORIES:
            assert_no_dim2_leakage(query)
            assert_no_dim2_leakage(reply)
            hidden = torch.stack([self.adapter.probe_text(query, header=header, assistant_prefix=prefix)
                                  for prefix in ('', reply)])
            user = self.adapter.probe_text(query, header=header, pool='tokens')
            trajectories.append((hidden, user, [set(), set()]))
        gate = ECGate(GateCalibrationConfig(deadzone_beta=12.0))
        features = torch.cat([hidden for hidden, _, _ in trajectories])
        gate.fit_base(features, features.new_tensor([0., 1.] * len(trajectories)),
                      hidden_user=torch.stack([user.mean(0) for _, user, _ in trajectories]),
                      provider_params=self.calibration.gate_params if self.calibration is not None else None)
        self._calibrated_gates[header_sha] = (gate, trajectories)
        return gate, trajectories

    def _encode_for_header(self, session: BridgeSession, header: FixedHeader) -> Callable[..., torch.Tensor]:
        header_sha = header.sha256()

        def encode(text: str, *, pool: str = 'last') -> torch.Tensor:
            key = (header_sha, pool, text)
            if key not in session.key_vectors:
                if pool == 'pre_lex':
                    _, residual = self.adapter.probe_text(
                        '请说明当前规范。', header=header, assistant_prefix=text, capture_pre_lex=True
                    )
                    session.key_vectors[key] = residual.float() * self.geometry.rms_weight.float()
                else:
                    session.key_vectors[key] = self.adapter.probe_text(text, header=header, pool=pool)
            return session.key_vectors[key]

        return encode

    def _make_structurer_gen_fn(self) -> Callable[[FixedHeader, SingleTurnInput], str]:
        if self.structurer_fn is not None:
            return self.structurer_fn

        def _generate(header: FixedHeader, turn_input: SingleTurnInput) -> str:
            self.adapter.reset_session()
            return self.adapter.generate_turn(
                header,
                turn_input,
                step_gate_fn=None,
                layer_delta_fn=None,
                needs_wash=False,
                max_new_tokens=self.structurer_max_tokens,
            ).text

        return _generate

    def _make_structurer_batch_gen_fn(self) -> Callable[[FixedHeader, Sequence[SingleTurnInput]], Sequence[str]]:
        if self.structurer_fn is not None:
            return lambda header, turn_inputs: [self.structurer_fn(header, item) for item in turn_inputs]

        def _generate_batch(header: FixedHeader, turn_inputs: Sequence[SingleTurnInput]) -> list[str]:
            self.adapter.reset_session()
            return self.adapter.generate_batch(
                header,
                turn_inputs,
                max_new_tokens=self.structurer_max_tokens,
                batch_size=self.structurer_batch_size,
            )

        return _generate_batch

    def _collect_completed_turns(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        delta_turns = payload.get('bridge_delta_turns', [])
        if not isinstance(delta_turns, list) or any(not isinstance(turn, dict) for turn in delta_turns):
            raise HttpError(400, 'INVALID_REQUEST', 'bridge_delta_turns must be a list of objects')
        try:
            return [dict(turn, turn_id=int(turn['turn_id'])) if 'turn_id' in turn else turn for turn in delta_turns]
        except (TypeError, ValueError, OverflowError) as exc:
            raise HttpError(400, 'INVALID_REQUEST', 'turn_id must be an integer') from exc

    def _compiler_meta(self, meta: dict[str, Any]) -> dict[str, Any]:
        return dict(meta, rendered_text=meta['claim_text'])

    def _touch_cuda_session(self, session: BridgeSession) -> None:
        device = self.geometry.embed_weight.device
        if device.type == 'cuda':
            if session.session_id in self._hot_session_ids:
                self._hot_session_ids.remove(session.session_id)
            self._hot_session_ids.append(session.session_id)
            if len(self._hot_session_ids) > 2:
                self.sessions[self._hot_session_ids.pop(0)].move_tensors('cpu')
            session.move_tensors(device)

    def _sync_bridge_turns(
        self, session: BridgeSession, turns: list[dict[str, Any]], header: FixedHeader, *,
        ingest_track: str = 'kb_omega', near_window_tokens: int = 0, _record_raw_turns: bool = True,
    ) -> tuple[float, float, list[str], list[str]]:
        self._touch_cuda_session(session)

        pending, synced_ids, already_synced_ids = [], [], []
        seen_turns = session.ingested_turn_ids.copy()
        seen_sources = session.turn_ids_by_source.copy()
        next_id = session.max_ingested_turn_id + 1
        for original in turns:
            tid = int(original.get('turn_id', next_id))
            source = str(original.get('source_msg_id') or original.get('msg_id') or f'{session.session_id}:{tid}')
            if tid in seen_turns or source in seen_sources:
                already_synced_ids.append(source)
                continue
            seen_turns.add(tid)
            seen_sources[source] = tid
            synced_ids.append(source)
            pending.append(dict(original, turn_id=tid, source_msg_id=source))
            next_id = max(next_id, tid + 1)
        if not pending:
            if not session.compiled_model_id:
                session.compiled_model_id = self.active_model_id
            return 0.0, 0.0, synced_ids, already_synced_ids

        def _norm_stamp(raw: str | None) -> str:
            s = (raw or '').strip()
            if s:
                try:
                    datetime.fromisoformat(s.replace('Z', '+00:00'))
                    return s
                except ValueError:
                    for fmt in ('%I:%M %p on %d %B, %Y', '%Y/%m/%d (%a) %H:%M', '%Y/%m/%d'):
                        try:
                            return datetime.strptime(s, fmt).replace(tzinfo=session.notebook.tz).isoformat()
                        except ValueError:
                            continue
                    if interval := parse_utc_interval_ns(s):
                        return datetime.fromtimestamp(interval[0] / 1e9, tz=timezone.utc).isoformat()
            return datetime.now(timezone.utc).isoformat()

        new_seen_speakers = set(session.seen_speakers)
        new_ctx_turns = list(session.ctx_turns)
        new_ctx_pool = ContextSlotPool(
            slots=list(session.ctx_pool.slots),
            seen_turns=session.ctx_pool.seen_turns,
            compiled_tokens=session.ctx_pool.compiled_tokens,
            raw_tail_ids=tuple(session.ctx_pool.raw_tail_ids),
            pending_messages=[dict(m) for m in session.ctx_pool.pending_messages],
            last_session_ts=session.ctx_pool.last_session_ts,
            last_speaker_ref=session.ctx_pool.last_speaker_ref,
        )
        new_near = session.near_window_turns
        with session.notebook.transaction():
            for turn in pending:
                raw_turn_ts = str(turn.get('timestamp') or '').strip()
                turn['timestamp'] = _norm_stamp(raw_turn_ts) if raw_turn_ts else ''
                nb_fallback_ts = turn['timestamp'] or datetime.now(timezone.utc).isoformat()
                messages = turn.get('messages')
                if messages is None:
                    messages = [dict(role=role, content=turn[key]) for role, key in
                                [('user', 'user_text'), ('assistant', 'assistant_text')] if turn.get(key)]
                    messages.extend(dict(role='tool', content=o['summary'], speaker_ref=o.get('name') or 'tool')
                                    for o in turn.get('tool_outcomes', []) if isinstance(o, dict) and o.get('summary'))
                elif not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
                    raise HttpError(400, 'INVALID_REQUEST', 'turn messages must be a list of objects')
                texts = {'user': [], 'assistant': []}
                user_spks: set[str] = set()
                for index, msg in enumerate(messages):
                    role = msg.get('role', 'user')
                    raw = msg.get('raw_text', msg.get('content', ''))
                    speaker = msg.get('speaker_ref') or (turn.get('speaker_ref') if role != 'assistant' else None) or role
                    msg_id = msg.get('msg_id') or msg.get('id') or (turn.get('msg_id') if index == 0 else None)
                    raw_msg_ts = str(msg.get('timestamp') or '').strip()
                    msg_stamp = _norm_stamp(raw_msg_ts) if raw_msg_ts else nb_fallback_ts
                    s_kind = msg.get('source_kind') or ('tool' if speaker == 'tool' else 'utterance')
                    session.notebook.append_turn(session.workspace_id, str(msg_id or f"{turn['source_msg_id']}:{index}"),
                        turn['turn_id'], speaker, msg_stamp, raw,
                        role=role, source_kind=s_kind)
                    new_seen_speakers.add(str(speaker))
                    if role != 'tool':
                        if role != 'assistant' and msg.get('speaker_ref'):
                            user_spks.add(str(msg['speaker_ref']))
                        texts['assistant' if role == 'assistant' else 'user'].append(
                            f'[shared image: {raw}]' if s_kind == 'image_caption' else str(raw))
                if len(user_spks) == 1:
                    turn.setdefault('speaker_ref', next(iter(user_spks)))
                for role, contents in texts.items():
                    turn.setdefault(role + '_text', '\n'.join(contents))

            structurer_ms, compile_ms, events = 0.0, 0.0, ()
            if ingest_track in ('ctx_stream', 'dual'):
                new_ctx_turns.extend(pending)
                if self.hyper_artifact is not None:
                    t_ctx = perf_counter()
                    eq_on = self.hyper_artifact.equivariant_extractor is not None
                    d2l_on = self.hyper_artifact.d2l_compiler is not None
                    ck_tok, tl_tok = (160, 0) if eq_on else (480, 64) if d2l_on else (256, 128)
                    new_ctx_pool, new_near, _ = ingest_context_turns(
                        new_ctx_turns, self.adapter, new_ctx_pool, near_window_tokens,
                        lambda taps, meta: encode_slot(taps, meta, self.hyper_artifact),
                        chunk_tokens=ck_tok, tail_overlap_tokens=tl_tok,
                        tap_layers=self.hyper_artifact.net.tap_layers,
                        message_aligned=eq_on, session_aligned=d2l_on, speaker_aligned=False,
                        group_named_speakers=d2l_on,
                    )
                    compile_ms += (perf_counter() - t_ctx) * 1000
                elif near_window_tokens > 0:
                    new_near = tuple(new_ctx_turns)
            if ingest_track in ('kb_omega', 'dual'):
                try:
                    events, structurer_ms = structure_completed_turns(
                        pending, session.workspace_id, generate_fn=self._make_structurer_gen_fn(),
                        generate_batch_fn=self._make_structurer_batch_gen_fn(),
                        known_files=tuple(session.known_files),
                        llm_cache=self._structurer_llm_cache if self.structurer_fn is None else None,
                    )
                except RuntimeError as exc:
                    if not str(exc).startswith('Dimension 2'):
                        raise
                    raise HttpError(400, 'DIM2_LEAKAGE_FORBIDDEN', str(exc)) from exc

            if events:
                gate, trajectories = self._get_calibrated_gate(header)
                encode = self._encode_for_header(session, header)
                compile_values = partial(
                    compile_unit, geometry=self.geometry, shared_basis=self.basis, tokenizer=self.adapter.tokenizer,
                )
                compilers = {'D': lambda meta: compile_values(self._compiler_meta(meta), spec=self.route_spec_d)}
                if self.route_spec_h is not None:
                    compilers['H'] = lambda meta: compile_values(self._compiler_meta(meta), spec=self.route_spec_h)
                compile_gate = partial(self._compile_gate_bank, gate, encode)
                state = step_update_batch(session.state, events, compilers, compile_gate)
                if new_ctx_pool.slots:
                    state = replace(state, ctx_pool=new_ctx_pool)
                superseded_uids = {state.unit_metas[i]['unit_id'] for i in state.omega_view.superseded_by}
                for uid, uinfo in state.gate_bank.unit_info.items():
                    uinfo['superseded'] = uid in superseded_uids
                compile_ms += float(state.compile_ms)
                started = perf_counter()
                threshold = gate.calibrate_conformal(trajectories, state.gate_bank)
                compile_ms += (perf_counter() - started) * 1000
        session.seen_speakers = new_seen_speakers
        session.ctx_turns, session.ctx_pool, session.near_window_turns = new_ctx_turns, new_ctx_pool, new_near
        session.ingest_track, session.near_window_tokens = ingest_track, near_window_tokens
        if events:
            session.state = state
            session.gate_banks_by_header = {(header.sha256(), state.snapshot_id): (state.gate_bank, threshold)}
        elif session.state is not None and ingest_track in ('ctx_stream', 'dual'):
            session.state = replace(session.state, ctx_pool=session.ctx_pool)
        if _record_raw_turns:
            session.raw_ingested_turns.extend(dict(t) for t in pending)
            session.last_ingest_monotonic_ns = (
                session.state.published_monotonic_ns if session.state is not None else monotonic_ns()
            )
        session.compiled_model_id = self.active_model_id

        for turn in pending:
            paths = [o.get('path') for o in turn.get('tool_outcomes', []) if isinstance(o, dict)]
            paths.extend(re.findall(r'\b[a-zA-Z0-9_-]+\.(?:html|css|js|mjs|ts|tsx|jsx|svg|json)\b',
                                    f"{turn['user_text']}\n{turn['assistant_text']}"))
            for name in (Path(str(p)).name for p in paths if p):
                if name and name not in session.known_files:
                    session.known_files.append(name)
        session.max_ingested_turn_id = next_id - 1
        session.ingested_turn_ids, session.turn_ids_by_source = seen_turns, seen_sources
        return structurer_ms, compile_ms, synced_ids, already_synced_ids

    def _compile_gate_bank(self, gate, encode, active):
        return gate.compile_bank([self._compiler_meta(u) for u in active], encode, self.adapter.tokenizer,
                                 encode_user=partial(encode, pool='user'), encode_pre_lex=partial(encode, pool='pre_lex'))

    def _align_gate_to_header(
        self,
        session: BridgeSession,
        header: FixedHeader,
        *,
        allow_compile: bool = False,
    ) -> tuple[ECGate, GateKeyBank, ConformalThreshold]:
        assert session.state is not None
        self._touch_cuda_session(session)
        header_sha = header.sha256()
        cache_key = (header_sha, session.state.snapshot_id)
        if cache_key in session.gate_banks_by_header:
            gate, _ = self._get_calibrated_gate(header)
            bank, threshold = session.gate_banks_by_header[cache_key]
            return gate, bank, threshold
        if not allow_compile:
            raise HttpError(409, 'PRE_PROMPT_INVARIANT_VIOLATION',
                            'Gate bank for this header must be pre-compiled via /v1/bridge/ingest before prompt arrival')
        gate, trajectories = self._get_calibrated_gate(header)
        omega = session.state.omega_view
        addressable = [dict(u, exec_valid=omega.exec_valid_mask[i], superseded=(i in omega.superseded_by))
                       for i, (u, keep) in enumerate(zip(session.state.unit_metas, omega.addressable_mask, strict=True))
                       if keep]
        bank = self._compile_gate_bank(gate, self._encode_for_header(session, header), addressable)
        threshold = gate.calibrate_conformal(trajectories, bank)
        session.gate_banks_by_header[cache_key] = (bank, threshold)
        session.state = replace(session.state, published_monotonic_ns=monotonic_ns())
        return gate, bank, threshold

    def _near_window_msgs(self, session: BridgeSession, bridge_mode: str, include_near_window: bool = True) -> list[dict[str, Any]]:
        if self.hyper_artifact is None or not include_near_window or bridge_mode not in ('on', 'oracle_route'):
            return []
        return [
            {'role': (t['role'] if t.get('role') in ('user', 'assistant')
                      else ('assistant' if t.get('assistant_text') and not t.get('user_text') else 'user')),
             'content': str(t.get('content') or t.get('user_text') or t.get('assistant_text') or '')}
            for t in session.near_window_turns if (t.get('content') or t.get('user_text') or t.get('assistant_text'))
        ]

    def _run_bridge_generate(
        self,
        session: BridgeSession,
        header: FixedHeader,
        turn_input: SingleTurnInput,
        extra_messages: list[dict[str, Any]],
        max_tokens: int,
        *, human_text: str | None, emit=None,
        bridge_mode: str = 'on',
        oracle_unit_ids: Sequence[str] | None = None,
        oracle_query_terms: Sequence[str] | None = None,
        include_near_window: bool = True,
        include_attribution: bool = False,
        receipt_sufficient: bool = False,
    ) -> tuple[AdapterForwardResult, ByteLedger, int, tuple[str, ...], float, dict[str, Any]]:
        if session.state is not None:
            self._touch_cuda_session(session)
        delta_fn, hook_layers, all_extras = None, None, extra_messages
        inspector = dict(hit_confidence=0.0, active_slot_count=0, total_slot_count=0,
                         ctx_slot_count=0, kb_slot_count=0, equivalent_bridge_tokens=0,
                         parametric_takeover_rate=0.0, lex_weight=0.0, head_weights=[], per_head_p0=[],
                         selected_slots_detail=[], suppressed_slots=[], action_probs={}, route_ms=0.0)

        def finish(res, ledger, units, selected_ids=(), hit_conf=0.0, step_bridge_stats=None):
            inspector.update(hit_confidence=hit_conf, active_slot_count=len(selected_ids), total_slot_count=units)
            eq_toks = inspector['equivalent_bridge_tokens']
            inspector['parametric_takeover_rate'] = (
                round(eq_toks / max(1, eq_toks + res.prompt_tokens), 6) if hit_conf > 0 and selected_ids else 0.0)
            metrics = {'bridge_inspector': inspector}
            if (include_attribution and res.token_ids and hasattr(self.adapter, 'forward_with_deltas')
                    and hasattr(self.adapter, 'model')):
                t0 = perf_counter()
                history, user = SessionRunner.build_turn_messages(header, turn_input, all_extras)
                prompt_str = self.adapter.render_chat([*history, {'role': 'user', 'content': user}])
                prompt_ids = self.adapter.tokenizer.encode(prompt_str, add_special_tokens=False)
                gen_ids = list(res.token_ids)
                inp = torch.tensor([prompt_ids + gen_ids], dtype=torch.long, device=self.adapter.device)
                with torch.no_grad():
                    base_logits = self.adapter.model(input_ids=inp, use_cache=False).logits[
                        0, len(prompt_ids) - 1:-1].float()
                    ids = torch.tensor(gen_ids, device=base_logits.device).unsqueeze(-1)
                    p_base = base_logits.softmax(-1).gather(-1, ids).flatten().tolist()
                    base_top = base_logits.argmax(-1).tolist()
                    if step_bridge_stats is not None and len(step_bridge_stats) == len(gen_ids):
                        p_bridge = [p for p, _ in step_bridge_stats]
                        brg_top = [b_top for _, b_top in step_bridge_stats]
                    else:
                        brg_logits = self.adapter.forward_with_deltas(
                            inp, delta_fn, target_layers=hook_layers, enable_grad=False,
                            resp_start=len(prompt_ids) - 1)[
                                0, len(prompt_ids) - 1:-1].float() if delta_fn is not None else base_logits
                        p_bridge = brg_logits.softmax(-1).gather(-1, ids).flatten().tolist()
                        brg_top = brg_logits.argmax(-1).tolist()
                tokens = []
                for tok, p_b, p_0, top, b_top in zip(gen_ids, p_bridge, p_base, base_top, brg_top, strict=True):
                    bits = max(0.0, math.log2(max(p_b, 1e-12) / max(p_0, 1e-12))) if delta_fn else 0.0
                    tier = 'flip' if delta_fn is not None and b_top == int(tok) and top != int(tok) else (
                        'boost' if delta_fn is not None and (p_b - p_0 >= 0.10 or bits >= 0.35) else 'base')
                    tokens.append(dict(text=self.adapter.tokenizer.decode([tok], skip_special_tokens=False),
                                       p_bridge=p_b, p_base=p_0, delta_bits=bits, tier=tier))
                flips = sum(t['tier'] == 'flip' for t in tokens)
                content = [t for t in tokens if any(ch.isalnum() for ch in t['text'])]
                metrics['token_attribution'] = dict(
                    attr_ms=round((perf_counter() - t0) * 1000, 3), output_token_count=len(tokens),
                    bridge_flip_count=flips, bridge_flip_rate=flips / len(tokens),
                    content_flip_rate=sum(t['tier'] == 'flip' for t in content) / max(1, len(content)),
                    bridge_help_bits=sum(t['delta_bits'] for t in tokens), tokens=tokens)
            return res, ledger, units, selected_ids, hit_conf, metrics

        if bridge_mode == 'off':
            result = self._generate(session.session_id, header, turn_input, extra_messages, max_tokens, emit=emit)
            return finish(result, ByteLedger(0, 0, 0), 0)
        if self.hyper_artifact is not None and bridge_mode in ('on', 'shared_phi_empty', 'oracle_route', 'zero_delta'):
            state = session.state
            if bridge_mode == 'shared_phi_empty':
                view = DualTrackBankView((), {}, {}, {}, -1)
            elif state is not None:
                view = build_dual_track_view(replace(state, ctx_pool=session.ctx_pool))
            else:
                view = DualTrackBankView(tuple(session.ctx_pool.slots), {}, {}, {}, -1)
            if bridge_mode == 'oracle_route' and oracle_unit_ids is not None:
                wanted = set(oracle_unit_ids)
                view = replace(view, slots=tuple(s for s in view.slots if s.meta.slot_id in wanted))
            all_extras = [*self._near_window_msgs(session, bridge_mode, include_near_window), *extra_messages]
            h_units = state.compiled_by_route.get('H', {}) if state else {}
            ledger = ByteLedger(
                sum(t.nbytes for t in self.hyper_artifact.net.state_dict().values()),
                sum(s.private_bytes for s in view.slots), 0,
            )
            delta_fn, selected_ids, hit_conf = None, (), 0.0
            route_started = perf_counter()
            read_state = None
            if view.slots and bridge_mode != 'zero_delta':
                query = human_text or turn_input.user_text
                h_probe = self.adapter.probe_text(query, header=header, pool='last')
                with torch.no_grad():
                    read_state = self.hyper_artifact.net.forward_read(h_probe, view, query_text=query)
                    hit_conf = round(max(0.0, 1.0 - float((read_state['head_weights'] @ read_state['p0_prime']).detach())), 6)
                delta_fn, selected_ids = prepare_active_slots(
                    read_state, self.hyper_artifact, self.adapter.device, receipt_sufficient=receipt_sufficient)
            route_ms = (perf_counter() - route_started) * 1000
            net = self.hyper_artifact.net
            hook_layers = net.hook_layers
            selected_set = set(selected_ids)
            inspector.update(
                ctx_slot_count=sum(s.meta.track == 'ctx_stream' for s in view.slots),
                kb_slot_count=sum(s.meta.track == 'kb_omega' for s in view.slots),
                equivalent_bridge_tokens=sum(
                    max(1, len(self.adapter.tokenizer.encode(s.meta.claim_text, add_special_tokens=False)))
                    if len(view.slots) <= 64 or s.meta.slot_id in selected_set else max(1, len(s.meta.claim_text) // 4)
                    for s in view.slots),
                lex_weight=round(float(net.lex_weight.detach()), 4), route_ms=round(route_ms, 3))
            if read_state is not None:
                with torch.no_grad():
                    mixture = (read_state['head_weights'] @ read_state['pi']).tolist()
                    keeps = read_state['keep'].tolist()
                    denses = read_state['dense_scores'].tolist()
                    lexes = read_state['lex_norms'].tolist()
                    inspector['action_probs'] = predict_action(h_probe, self.hyper_artifact).action_probs
                inspector['head_weights'] = [round(float(x), 4) for x in read_state['head_weights'].tolist()]
                inspector['per_head_p0'] = [round(float(x), 4) for x in read_state['p0_prime'].tolist()]
                for rec, weight, keep, dense_s, lex_s in zip(read_state['records'], mixture, keeps, denses, lexes, strict=True):
                    meta = rec.meta
                    valid = view.omega_valid_map.get(meta.slot_id, True)
                    detail = dict(slot_id=meta.slot_id, track=meta.track, seq_order=meta.seq_order,
                                  mixture_weight=weight, keep_prob=float(keep), scope_weight=meta.scope_weight,
                                  confidence=meta.confidence, condition_type=meta.condition_type,
                                  private_bytes=rec.private_bytes, claim_preview=str(meta.claim_text)[:120])
                    if keep < 0.5 or not valid:
                        inspector['suppressed_slots'].append(detail)
                    if meta.slot_id in selected_set:
                        detail.update(dense_score=float(dense_s),
                                      lex_norm=float(lex_s),
                                      sigma_over_gamma=round(float(rec.layer_gains.abs().max()) / max(net.gamma, 1e-6), 4)
                                      if rec.layer_gains.numel() else 1.0,
                                      layer_gains_mean=rec.layer_gains.abs().mean(-1).tolist()
                                      if rec.layer_gains.numel() else [])
                        inspector['selected_slots_detail'].append(detail)
            extra_hooks = {'hook_layers': self.hyper_artifact.net.hook_layers} if delta_fn is not None else {}
            res = self._generate(session.session_id, header, turn_input, all_extras, max_tokens,
                                 emit=emit, layer_delta_fn=delta_fn, **extra_hooks)
            return finish(res, ledger, len(view.slots) or len(h_units), selected_ids, hit_conf)
        if bridge_mode == 'shared_phi_empty':
            result = self._generate(session.session_id, header, turn_input, extra_messages, max_tokens, emit=emit)
            return finish(result, ByteLedger(0, 0, 0), 0)
        state = session.state
        units_d = {unit.unit_id: unit for unit in state.compiled_by_route['D'].values()} if state else {}
        inspector['kb_slot_count'] = len(units_d)
        ledger = compute_byte_ledger(self.route_spec_d, self.basis, units_d)
        if not units_d or not human_text:
            result = self._generate(session.session_id, header, turn_input, extra_messages, max_tokens, emit=emit)
            return finish(result, ledger, len(units_d))

        gate, bank, threshold = self._align_gate_to_header(session, header)
        oracle_uids: set[str] | None = None
        if bridge_mode == 'oracle_route' and (oracle_unit_ids is not None or oracle_query_terms is not None):
            if oracle_unit_ids is not None:
                wanted = set(oracle_unit_ids)
                oracle_uids = {uid for uid, info in bank.unit_info.items()
                               if uid in wanted or str(info.get('event_id') or '') in wanted}
            else:
                terms_low = [t.strip().casefold() for t in (oracle_query_terms or ()) if t and t.strip()]
                oracle_uids = {
                    uid for uid, info in bank.unit_info.items()
                    if any(term in ' '.join(str(info.get(k) or '') for k in (
                        'claim_text', 'rendered_text', 'canonical_value', 'subject_id', 'conflict_key', 'conflict_slot'
                    )).casefold() for term in terms_low)
                }
        prior_released: set[str] = set()
        intra_turn_obs = [
            text for m in (*extra_messages, {'role': 'user', 'content': turn_input.user_text})
            if (m.get('role') == 'assistant' or str(m.get('content') or '').lstrip().startswith('<tool_response>'))
            and (text := str(m.get('content') or '').strip())
        ]
        if intra_turn_obs:
            observed_text = '\n'.join(intra_turn_obs)
            for uid, unit in units_d.items():
                info = bank.unit_info.get(uid)
                target = parse_gate_action(info).target_text.strip() if info else ''
                if target and 'token_ids' in unit.payload and (
                    check_or_strip_target_leakage(observed_text, target)
                    or (len(target) > 1 and target[0] == '#' and check_or_strip_target_leakage(observed_text, target[1:]))
                ):
                    prior_released.add(uid)
        prior_pos = {uid: max(len(units_d[uid].payload['token_ids']), len(units_d[uid].payload.get('spaced_token_ids', ())))
                     for uid in prior_released}
        latch = GateLatchState({})
        cursor = PrefixCursorState(prior_pos, wrapped=frozenset(prior_released))
        gains: dict[str, float] = {}
        hedged: frozenset[str] = frozenset()
        enable_semantic = bridge_mode != 'copy_only'
        enable_copy = bridge_mode != 'semantic_only'
        has_constructive_tools = any(f'"name": "{name}"' in header.tools_json for name in _CONSTRUCTIVE_TOOLS)
        whitespace = True
        suppress_all = False
        was_constructive = False
        copy_authorized: CopyAuthorization | bool = (
            bridge_mode == 'copy_only' or (bridge_mode == 'legacy_kmp' and not has_constructive_tools)
        )
        prev_ids: list[int] = []
        tentative_start: int | None = None
        material_ids: list[int] = []
        h_user_override = (self.adapter.probe_text(human_text, header=header, pool='tokens')
                           if extra_messages else None)
        last_logits: torch.Tensor | None = None
        step_bridge_stats: list[tuple[float, int]] = []

        def _record_step_stat(tok: int) -> None:
            nonlocal last_logits
            if last_logits is not None:
                step_bridge_stats.append((float(last_logits.softmax(-1)[tok]), int(last_logits.argmax())))
                last_logits = None

        def on_token(hidden, ids, h_user, *, h_user_seq=None):
            nonlocal latch, cursor, gains, hedged, whitespace, suppress_all, was_constructive, copy_authorized
            nonlocal prev_ids, tentative_start
            if last_logits is not None and len(ids) > len(step_bridge_stats):
                _record_step_stat(int(ids[-1]))
            prev_whitespace = whitespace
            segment = 'PROSE'
            if ids:
                if len(ids) > len(prev_ids) and list(ids[:len(prev_ids)]) == prev_ids:
                    added = list(ids[len(prev_ids):])
                else:
                    tentative_start = None
                    added = [ids[-1]]
                prev_len = len(prev_ids)
                prev_ids = list(ids)
                decoded = self.adapter.tokenizer.decode(ids)
                segment = classify_tool_stream_state(decoded)
                was_suppressed_all = suppress_all
                suppress_all = segment in ('THINK', 'XML_TAG_FRAME', 'AUDIT_TOOL_ARGS')
                want_copy = not suppress_all and (
                    segment == 'CONSTRUCTIVE_PAYLOAD'
                    or bridge_mode == 'copy_only'
                    or (bridge_mode == 'legacy_kmp' and (not has_constructive_tools or segment == 'CONSTRUCTIVE_PAYLOAD'))
                )
                if suppress_all:
                    copy_authorized = False
                    suffix = decoded[decoded.rfind('<'):] if '<' in decoded else ''
                    is_tentative_lt = (
                        segment == 'XML_TAG_FRAME'
                        and bool(suffix)
                        and suffix not in ('<tool_call>', '</parameter>')
                        and ('<tool_call>'.startswith(suffix)
                             or (was_constructive and '</parameter>'.startswith(suffix)))
                    )
                    if is_tentative_lt:
                        if tentative_start is None:
                            tentative_start = prev_len
                        whitespace = decoded.endswith((' ', '\t', '\n'))
                    else:
                        tentative_start = None
                        if suffix == '</parameter>':
                            was_constructive = False
                    gains = {}
                    return gains
                was_constructive = segment == 'CONSTRUCTIVE_PAYLOAD'
                if was_suppressed_all and segment == 'CONSTRUCTIVE_PAYLOAD':
                    tentative_start = None
                if was_suppressed_all and tentative_start is None:
                    whitespace = True
                else:
                    replay_ids = list(ids[tentative_start:]) if tentative_start is not None else added
                    tentative_start = None
                    for idx_tok, tok in enumerate(replay_ids):
                        material_ids.append(tok)
                        if want_copy and latch.locked_uid:
                            cursor = cursor.advance(tok, {latch.locked_uid: units_d[latch.locked_uid]},
                                                    after_whitespace=(prev_whitespace if idx_tok == 0 else False))
                    whitespace = decoded.endswith((' ', '\t', '\n'))
            else:
                want_copy = bool(copy_authorized)
            decision = gate.step_gate(hidden, latch, material_ids, {}, bank=bank, threshold=threshold, h_user=h_user,
                                      h_user_seq=h_user_override if h_user_override is not None else h_user_seq,
                                      has_generated=bool(ids), query_text=human_text)
            if oracle_uids is not None:
                active_oracle = {
                    uid for uid in oracle_uids
                    if not (decision.read_purpose == 'current_norm' and bank.unit_info[uid].get('superseded', False))
                }
                closed_oracle = bool(ids) and decision.close_prob >= threshold.theta_close
                oracle_gains = {} if closed_oracle else {
                    uid: max(0.1, float(bank.unit_info[uid].get('weight', 1.0))) * gate.config.max_gain
                    for uid in active_oracle
                }
                oracle_hedged = frozenset(
                    uid for uid in oracle_gains
                    if uid in decision.hedged_uids or bool(bank.unit_info[uid].get('uncertain'))
                )
                oracle_queue = tuple(uid for uid in decision.active_queue if uid in oracle_gains)
                latch = replace(decision.next_latch, queue=oracle_queue,
                                locked_uid=decision.locked_uid if decision.locked_uid in oracle_gains else None)
                gains, hedged = oracle_gains, oracle_hedged
            else:
                if decision.locked_uid != latch.locked_uid:
                    kept_pos = {u: p for u, p in cursor.positions.items() if u in prior_released}
                    cursor = PrefixCursorState(kept_pos, released=cursor.released, wrapped=cursor.wrapped | frozenset(prior_released))
                    if want_copy and ids and decision.locked_uid is None and decision.active_queue and not whitespace:
                        nxt = decision.active_queue[0]
                        if nxt in units_d:
                            cursor = cursor.advance(ids[-1], {nxt: units_d[nxt]}, after_whitespace=prev_whitespace)
                latch, gains, hedged = decision.next_latch, decision.active_gains, decision.hedged_uids
            if not want_copy:
                copy_authorized = False
            elif bridge_mode in ('copy_only', 'legacy_kmp'):
                copy_authorized = True
            else:
                auth_uid = latch.locked_uid or next(
                    (u for u in latch.queue if u not in hedged and u not in cursor.released and 'token_ids' in units_d[u].payload),
                    None,
                )
                snap_id = state.snapshot_id if state is not None else ''
                if auth_uid and snap_id:
                    ver = max(1, int(bank.unit_info.get(auth_uid, {}).get('evidence_count', 1)))
                    copy_authorized = CopyAuthorization(
                        request_id=session.session_id,
                        snapshot_id=snap_id,
                        answer_item=auth_uid,
                        purpose=decision.read_purpose,
                        output_field='constructive_payload',
                        source_ref=CopySourceRef('MemoryLeaf', snapshot_id=snap_id, atom_id=auth_uid, version=ver, leaf_idx=0),
                    )
                else:
                    copy_authorized = False
            return gains

        def value_delta(layer, inputs, h_pre_lex):
            nonlocal latch, cursor
            if bridge_mode == 'zero_delta':
                return inputs.new_zeros((*inputs.shape[:-1], self.geometry.hidden_size))
            delta, cursor, locked = compute_layer_delta_step(
                layer, inputs, gains, units_d, cursor, spec=self.route_spec_d, shared_basis=self.basis,
                after_whitespace=whitespace, h_pre_lex=h_pre_lex, active_queue=latch.queue, locked_uid=latch.locked_uid,
                k_pre_lex=bank.k_pre_lex, gate_params=gate.provider_params, suppress_lexical=False,
                suppress_all=suppress_all, hedged_uids=hedged,
                enable_semantic=enable_semantic, enable_copy=enable_copy, copy_authorized=copy_authorized,
            )
            if locked != latch.locked_uid:
                latch = latch.with_locked(locked, len(material_ids))
            return delta

        hook = None
        if include_attribution and bridge_mode != 'zero_delta' and hasattr(getattr(self.adapter, 'model', None), 'register_forward_hook'):
            def _capture_step_logits(_mod, _args, output):
                nonlocal last_logits
                logits = output.logits if hasattr(output, 'logits') else output[0]
                if isinstance(logits, torch.Tensor) and logits.ndim >= 2:
                    last_logits = logits[0, -1].detach().float()
            hook = self.adapter.model.register_forward_hook(_capture_step_logits)
        try:
            res = self._generate(session.session_id, header, turn_input, extra_messages, max_tokens,
                                 emit=emit, step_gate_fn=on_token, layer_delta_fn=value_delta)
        finally:
            if hook is not None:
                hook.remove()
        if res.token_ids and len(res.token_ids) > len(step_bridge_stats):
            _record_step_stat(int(res.token_ids[-1]))
        sel_d = tuple(dict.fromkeys(([latch.locked_uid] if latch.locked_uid else []) + list(latch.queue)))
        delta_fn, hook_layers = (None, None) if bridge_mode == 'zero_delta' else (value_delta, self.adapter.config.zone2_layers)
        return finish(res, ledger, len(units_d), sel_d, (1.0 if sel_d else 0.0),
                      step_bridge_stats=step_bridge_stats if delta_fn is not None else None)

    def _generate(self, session_id, header, turn_input, extra_messages, max_tokens, *,
                  emit=None, step_gate_fn=None, **hooks):
        self.adapter.reset_session()
        if self._active_cache_key not in (None, session_id):
            self.adapter.clear_prefix_cache(self._active_cache_key)
        self._active_cache_key = session_id
        sent = 0

        def send_prefix(text):
            nonlocal sent
            prefix = tool_codec.visible_text_prefix(text)
            if len(prefix) > sent:
                emit(prefix[sent:])
                sent = len(prefix)

        def stream_step(hidden, ids, h_user, *, h_user_seq=None):
            if ids:
                send_prefix(self.adapter.tokenizer.decode(ids))
            return step_gate_fn(hidden, ids, h_user, h_user_seq=h_user_seq) if step_gate_fn else {}

        result = self.adapter.generate_turn(
            header, turn_input, needs_wash=False, max_new_tokens=max_tokens, extra_messages=extra_messages,
            step_gate_fn=stream_step if emit else step_gate_fn, cache_key=session_id, **hooks)
        if emit:
            send_prefix(result.text)
        return result

    def _check_prompt_size(self, header, turn_input, extra_messages) -> int:
        history, user = SessionRunner.build_turn_messages(header, turn_input, extra_messages)
        prompt = self.adapter.render_chat([*history, {'role': 'user', 'content': user}])
        count = len(self.adapter.tokenizer.encode(prompt, add_special_tokens=False))
        if count > self.max_context_tokens:
            raise HttpError(400, 'CONTEXT_WINDOW_EXCEEDED',
                            f'Prompt tokens ({count}) exceed max_context_tokens ({self.max_context_tokens})')
        return count

    def _parse_max_tokens(self, payload: dict[str, Any], default: int | None = None) -> int:
        raw = payload.get('max_tokens', payload.get('maxTokens', default if default is not None else self.default_max_tokens))
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
            raise HttpError(400, 'INVALID_REQUEST', f'max_tokens must be a positive integer, got {raw!r}')
        return raw

    def _finish_stream(self, res, tools, telemetry, *, provider, total_hist, sent_msgs, started, completed=None):
        error = None
        try:
            blocks = parse_assistant_output(res.text, tools)
        except ValueError as exc:
            error = exc
            telemetry['error_code'] = 'INVALID_TOOL_CALL_XML'
        if completed and error is None and all(b['type'] == 'text' for b in blocks):
            session, header, turn = completed
            ms, compile_time, synced_ids, _ = self._sync_bridge_turns(
                session, [turn], header,
                ingest_track=session.ingest_track, near_window_tokens=session.near_window_tokens,
            )
            telemetry['structurer_ms'] += ms
            telemetry['bridge_compile_ms'] += compile_time
            telemetry['delta_turns_synced'] += len(synced_ids)
        telemetry['step_wall_ms'] = (perf_counter() - started) * 1000
        self._record_step_telemetry(
            provider=provider, session_id=telemetry['session_id'], total_history_messages=total_hist,
            sent_messages=sent_msgs, delta_turns_synced=telemetry['delta_turns_synced'],
            wire_request_bytes=telemetry['wire_request_bytes'], telemetry=telemetry,
        )
        if error is not None:
            raise HttpError(422, 'INVALID_TOOL_CALL_XML', str(error)) from error
        return _build_result_event(blocks, telemetry)

    def prepare_standard(self, payload: dict[str, Any], wire_request_bytes: int) -> Callable[[], dict[str, Any]]:
        if not isinstance(payload, dict):
            raise HttpError(400, 'INVALID_REQUEST', 'Request body must be a JSON object')
        with self.inference_lock:
            self._maybe_select_payload_model(payload)
            session_id = str(payload.get('session_id') or payload.get('sessionId') or 'standard-default')
            provider = str(payload.get('provider') or 'qwen27b-standard')
            system = str(payload.get('system') or '')
            tools = payload.get('tools') or []
            messages = payload.get('messages')
            if not isinstance(messages, list) or not messages:
                raise HttpError(400, 'INVALID_REQUEST', 'messages must be a non-empty list')
            max_tokens = self._parse_max_tokens(payload)
            try:
                header = build_fixed_header(system, tools, tool_dialect=self.tool_dialect)
                extra_messages, turn_input = split_turn_for_adapter(messages)
            except ValueError as exc:
                raise HttpError(400, 'INVALID_REQUEST', str(exc)) from exc
            self._check_prompt_size(header, turn_input, extra_messages)
            _check_dim2_messages(header.render(), messages)
            prior_chars = sum(len(m['content']) for m in extra_messages)
            total_hist = int(payload.get('total_history_messages', len(messages)))
            sent_msgs = int(payload.get('sent_messages', len(messages)))
            purpose = str(payload.get('purpose') or '')

        def execute(emit=None) -> dict[str, Any]:
            started = perf_counter()
            with self.inference_lock:
                res = self._generate(session_id, header, turn_input, extra_messages, max_tokens,
                                     emit=emit)
            telemetry = _compute_telemetry(
                'standard',
                session_id,
                res,
                structurer_ms=0.0,
                bridge_compile_ms=0.0,
                active_units=0,
                delta_turns_synced=0,
                ledger=ByteLedger(0, 0, 0),
                wire_request_bytes=wire_request_bytes,
                prior_turn_history_chars=prior_chars,
                purpose=purpose,
                started=started,
            )
            return self._finish_stream(res, tools, telemetry, provider=provider, total_hist=total_hist,
                                       sent_msgs=sent_msgs, started=started)

        return execute

    def handle_standard(self, payload: dict[str, Any], wire_request_bytes: int) -> dict[str, Any]:
        return self.prepare_standard(payload, wire_request_bytes)()

    @staticmethod
    def _check_publication(session, turns, arrived):
        if turns:
            raise HttpError(409, 'PRE_PROMPT_INVARIANT_VIOLATION',
                            'Completed turns must be ingested via /v1/bridge/ingest before prompt arrival')
        if session.state is not None and session.state.published_monotonic_ns >= arrived:
            raise HttpError(409, 'PRE_PROMPT_INVARIANT_VIOLATION',
                            'The session snapshot was published after this request arrived')

    def _answer_bridge(
        self, session, header, turn, extras, max_tokens, human, tools, notebook_enabled,
        emit=None, source=None, *, bridge_mode: str = 'on', omega_annotations: bool = True,
        reference_date: str | None = None, echo_absent_terms: bool = True,
        oracle_unit_ids: Sequence[str] | None = None, oracle_query_terms: Sequence[str] | None = None,
        include_near_window: bool = True,
        include_attribution: bool = False,
    ):
        receipts, steps = [], []
        ledger = units = None
        last_sel: tuple[str, ...] = ()
        last_hit = 0.0
        last_metrics = {}
        step_emit = None if notebook_enabled else emit

        def run_step(history):
            nonlocal ledger, units, last_sel, last_hit, last_metrics
            step_turn, step_extras = turn, extras
            if history:
                first_user = turn.user_text + ('\n' + turn.step_obs if turn.step_obs else '')
                step_extras, step_turn = split_turn_for_adapter(
                    [*extras, {'role': 'user', 'content': first_user}, *history])
                self._check_prompt_size(header, step_turn, [*self._near_window_msgs(session, bridge_mode, include_near_window), *step_extras])
            has_kb_omega = bool(session.state is not None and session.state.unit_metas)
            ctx_nb_hit = any(r.accessed and (
                r.mode == 'count' or len(r.matched_msg_ids) > 0 or bool(r.absent_terms)
            ) for r in receipts)
            receipt_sufficient = any(r.sufficient for r in receipts) or (not has_kb_omega and ctx_nb_hit)
            res, ledger, units, last_sel, last_hit, last_metrics = self._run_bridge_generate(
                session, header, step_turn, step_extras, max_tokens, human_text=human, emit=step_emit,
                bridge_mode=bridge_mode, oracle_unit_ids=oracle_unit_ids, oracle_query_terms=oracle_query_terms,
                include_near_window=include_near_window, include_attribution=include_attribution,
                receipt_sufficient=receipt_sufficient)
            steps.append(res)
            return res

        if notebook_enabled:
            closed_edges = ()
            if omega_annotations and session.state is not None:
                edges = []
                for idx in session.state.omega_view.superseded_by:
                    meta = session.state.unit_metas[idx]
                    src = str(meta.get('source_msg_id') or '')
                    if src:
                        edges.append({'source_msg_id': src, 'slot': _atom_slot(meta),
                                      'atom_id': str(meta.get('unit_id') or '')})
                    elif (tid := session.turn_ids_by_source.get(src)) is not None:
                        edges.append({'superseded_turn_id': tid})
                closed_edges = tuple(edges)
            if self.hyper_artifact is not None and bridge_mode not in ('off', 'zero_delta') and not header.tools_json and human:
                # C5*: read-only endogenous first-hop action observer on clean static header.
                h_probe, h_toks = self.adapter.probe_text(human, header=header, pool='last'), self.adapter.probe_text(human, header=header, pool='tokens')
                u_ids = self.adapter.tokenizer.encode(human, add_special_tokens=False)
                act = predict_action(h_probe, self.hyper_artifact,
                                     user_token_hiddens=h_toks[:len(u_ids)], user_tokens=u_ids,
                                     tokenizer=self.adapter.tokenizer, query_text=human,
                                     seen_speakers=tuple(session.seen_speakers))
                if act.action in ('COUNT', 'SEARCH', 'WINDOW'):
                    s_ts = e_ts = ('yesterday' if act.time_op == 'yesterday' else 'today' if act.time_op == 'today' else None)
                    if act.time_op == 'explicit_range' and (dates := re.findall(r'(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})', human)):
                        s_ts, e_ts = (f'{int(y):04d}-{int(m):02d}-{int(d):02d}' for y, m, d in (dates[0], dates[-1]))
                    eff_spk = act.speaker_ref if (act.speaker_ref and act.speaker_ref in session.seen_speakers) else None
                    try:
                        rec = session.notebook.query(
                            session.workspace_id, act.action.lower(), phrase=act.phrase,
                            speaker_ref=eff_spk, start_ts=s_ts, end_ts=e_ts,
                            match_rule=act.match_rule, count_unit=act.count_unit,
                            before_turn_id=session.turn_ids_by_source.get(source, session.max_ingested_turn_id + 1),
                            closure_edges=closed_edges, reference_date=reference_date, echo_absent_terms=echo_absent_terms,
                        )
                    except (TypeError, ValueError) as exc:
                        raise HttpError(422, 'INVALID_NOTEBOOK_CALL', str(exc)) from exc
                    receipts.append(rec)
                    obs = f'<tool_response>\n{rec.formatted_obs}\n</tool_response>'
                    turn = turn._replace(step_obs=(turn.step_obs + '\n' + obs).strip())
                run_step([])
            else:
                try:
                    _, receipts = run_notebook_assisted_turn(
                        session.notebook, workspace_id=session.workspace_id,
                        before_turn_id=session.turn_ids_by_source.get(source, session.max_ingested_turn_id + 1),
                        closure_edges=closed_edges,
                        run_step_fn=run_step, parse_output_fn=lambda result: parse_assistant_output(result.text, tools),
                        reference_date=reference_date, echo_absent_terms=echo_absent_terms, receipts_out=receipts)
                except (TypeError, ValueError) as exc:
                    raise HttpError(422, 'INVALID_NOTEBOOK_CALL', str(exc)) from exc
        else:
            run_step([])
        return steps, ledger, units, dict(notebook_accessed=bool(receipts),
                                       notebook_injected_chars=sum(r.injected_chars for r in receipts),
                                       notebook_receipts=[asdict(r) for r in receipts],
                                       selected_slot_ids=list(last_sel),
                                       bridge_hit_confidence=last_hit, step_metrics=last_metrics)

    def prepare_bridge(self, payload: dict[str, Any], wire_request_bytes: int, request_arrived_ns=None) -> Callable[[], dict[str, Any]]:
        arrived = monotonic_ns() if request_arrived_ns is None else request_arrived_ns
        if not isinstance(payload, dict):
            raise HttpError(400, 'INVALID_REQUEST', 'Request body must be a JSON object')
        with self.inference_lock:
            self._maybe_select_payload_model(payload)
            include_attribution = payload.get('include_attribution', self.enable_live_attribution)
            if not isinstance(include_attribution, bool):
                raise HttpError(400, 'INVALID_REQUEST', 'include_attribution must be a boolean')
            current_messages = validate_bridge_zero_history(payload)
            human_index = next((idx for idx, msg in enumerate(current_messages)
                                if msg['role'] == 'user' and not _runtime_context(msg, True)
                                and not str(msg.get('content') or '').lstrip().startswith('<tool_response>')), None)
            user = current_messages[human_index] if human_index is not None else {}
            human_text = user.get('content')
            source = str(user.get('msg_id') or payload.get('source_msg_id') or '')
            turns_to_sync = self._collect_completed_turns(payload)
            session_id = str(payload.get('session_id') or payload.get('sessionId') or 'bridge-default')
            workspace_id = payload.get('workspace_id', payload.get('workspaceId'))
            provider = str(payload.get('provider') or 'qwen27b-bridge')
            system = str(payload.get('system') or '')
            notebook_enabled = payload.get('enable_raw_notebook') is True
            tools = list(payload.get('tools') or [])
            if notebook_enabled:
                tools = [t for t in tools if not (isinstance(t, dict) and isinstance(t.get('function', t), dict)
                                                  and t.get('function', t).get('name') == 'query_raw_notebook')]
                tools.append(NOTEBOOK_TOOL_SCHEMA)
            max_tokens = self._parse_max_tokens(payload)
            try:
                header = build_fixed_header(system, tools, tool_dialect=self.tool_dialect)
                extra_messages, turn_input = split_turn_for_adapter(current_messages)
            except ValueError as exc:
                raise HttpError(400, 'INVALID_REQUEST', str(exc)) from exc
            self._check_prompt_size(header, turn_input, extra_messages)
            _check_dim2_messages(header.render() + '\n' + str(workspace_id or session_id), current_messages, turns_to_sync)
            _check_dim2_messages('', [], payload.get('tool_outcomes', []))
            total_hist = int(payload.get('total_history_messages', len(current_messages)))
            sent_msgs = int(payload.get('sent_messages', len(current_messages)))

            session = self._get_or_create_session(session_id, workspace_id)
            self._check_publication(session, turns_to_sync, arrived)
            self._ensure_session_compiled(session)
            near_msgs = self._near_window_msgs(session, 'on')
            near_chars = sum(len(m['content']) for m in near_msgs)
            self._check_prompt_size(header, turn_input, [*near_msgs, *extra_messages])

        def execute(emit=None) -> dict[str, Any]:
            started = perf_counter()
            with self.inference_lock:
                self._check_publication(session, turns_to_sync, arrived)
                self._ensure_session_compiled(session)
                session.last_header = header
                spec_entry = (system, list(tools))
                if spec_entry not in session.ingested_header_specs:
                    session.ingested_header_specs.append(spec_entry)
                steps, ledger, active_units, lookup = self._answer_bridge(
                    session, header, turn_input, extra_messages, max_tokens, human_text, tools, notebook_enabled, emit, source,
                    include_attribution=include_attribution)
                telemetry = _compute_telemetry(
                    'bridge', session_id, steps,
                    structurer_ms=0.0,
                    bridge_compile_ms=0.0,
                    active_units=active_units,
                    delta_turns_synced=0,
                    ledger=ledger,
                    wire_request_bytes=wire_request_bytes,
                    prior_turn_history_chars=near_chars,
                    purpose=str(payload.get('purpose') or ''),
                    started=started,
                )
                telemetry.update(lookup.pop('step_metrics'))
                res = steps[-1]
                c_status, fin_reason, _, _, inc_reason = _classify_final_step(res, tools)
                telemetry['finish_reason'] = fin_reason
                telemetry['completion_status'] = c_status
                telemetry['incomplete_reason'] = inc_reason
                telemetry['selected_slot_ids'] = lookup['selected_slot_ids']
                telemetry['bridge_hit_confidence'] = lookup['bridge_hit_confidence']
                prologues = [p for r in steps[:-1] if (p := tool_codec.visible_text_prefix(r.text))]
                if prologues:
                    telemetry['intermediate_prologues'] = prologues
                completed = None
                normal_stop = getattr(res, 'finish_reason', 'stop') == 'stop'
                if human_index is not None and normal_stop and payload.get('purpose') != 'compaction':
                    prior_assistant = [str(m.get('content') or '') for m in current_messages[human_index:]
                                       if m.get('role') == 'assistant' and m.get('content')]
                    turn = dict(user_text=human_text, assistant_text='\n'.join([*prior_assistant, res.text]),
                                source_msg_id=source,
                                timestamp=payload.get('timestamp') or user.get('timestamp') or datetime.now(timezone.utc).isoformat(),
                                tool_outcomes=payload.get('tool_outcomes', []),
                                messages=[*current_messages[human_index:], {'role': 'assistant', 'content': res.text}])
                    completed = (session, header, turn)
                event = self._finish_stream(res, tools, telemetry, provider=provider, total_hist=total_hist,
                                            sent_msgs=sent_msgs, started=started, completed=completed)
                return dict(event, prior_turn_history_chars=near_chars, near_window_chars=near_chars, **lookup)

        return execute

    def handle_bridge(self, payload: dict[str, Any], wire_request_bytes: int) -> dict[str, Any]:
        return self.prepare_bridge(payload, wire_request_bytes)()

    def prepare_ingest(self, payload: dict[str, Any]) -> Callable[[], dict[str, Any]]:
        if not isinstance(payload, dict):
            raise HttpError(400, 'INVALID_REQUEST', 'Request body must be a JSON object')
        _require_zero_history(payload)
        session_id = str(payload.get('session_id') or payload.get('sessionId') or '').strip()
        if not session_id:
            raise HttpError(400, 'INVALID_REQUEST', 'session_id is required')
        workspace_id = payload.get('workspace_id', payload.get('workspaceId'))
        raw_system = payload.get('system')
        raw_tools = payload.get('tools')
        if raw_tools is not None and (not isinstance(raw_tools, list) or any(not isinstance(t, dict) for t in raw_tools)):
            raise HttpError(400, 'INVALID_REQUEST', 'tools must be a list of objects')
        prewarm_notebook = payload.get('prewarm_notebook') is True
        ingest_track = str(payload.get('ingest_track') or 'kb_omega')
        if ingest_track not in _INGEST_TRACKS:
            raise HttpError(400, 'INVALID_REQUEST', f'Unsupported ingest_track: {ingest_track!r}')
        raw_near = payload.get('near_window_tokens', 0)
        if isinstance(raw_near, bool) or not isinstance(raw_near, int) or raw_near < 0:
            raise HttpError(400, 'INVALID_REQUEST', 'near_window_tokens must be a nonnegative integer')
        near_window_tokens = raw_near
        with self.inference_lock:
            self._maybe_select_payload_model(payload)
            turns = self._collect_completed_turns(payload)
            _check_dim2_messages(str(raw_system or '') + '\n' + str(workspace_id or session_id), [], turns)
            session = self._get_or_create_session(session_id, workspace_id)

        def execute() -> dict[str, Any]:
            with self.inference_lock:
                self._ensure_session_compiled(session)
                if raw_system is not None or raw_tools is not None:
                    base_sys = str(raw_system) if raw_system is not None else _PROBE_SYSTEM_DEFAULT
                    base_tools = list(raw_tools or [])
                    header = build_fixed_header(base_sys, base_tools, tool_dialect=self.tool_dialect)
                elif session.ingested_header_specs:
                    base_sys, saved_t = session.ingested_header_specs[0]
                    base_tools = list(saved_t)
                    header = build_fixed_header(base_sys, base_tools, tool_dialect=self.tool_dialect)
                else:
                    base_sys = session.last_header.system_text if session.last_header is not None else _PROBE_SYSTEM_DEFAULT
                    base_tools = []
                    header = session.last_header or build_fixed_header(base_sys, base_tools, tool_dialect=self.tool_dialect)
                headers_to_warm = [header]
                warm_specs: list[tuple[str, list[dict[str, Any]]]] = [(base_sys, list(base_tools))]
                if prewarm_notebook:
                    nb_tools = [t for t in base_tools if not (
                        isinstance(t, dict) and isinstance(t.get('function', t), dict)
                        and t.get('function', t).get('name') == 'query_raw_notebook'
                    )]
                    nb_tools.append(NOTEBOOK_TOOL_SCHEMA)
                    nb_header = build_fixed_header(base_sys, nb_tools, tool_dialect=self.tool_dialect)
                    if nb_header.sha256() != header.sha256():
                        headers_to_warm.append(nb_header)
                        warm_specs.append((base_sys, list(nb_tools)))
                structurer_ms, compile_ms, synced_ids, already_synced_ids = self._sync_bridge_turns(
                    session, turns, headers_to_warm[0], ingest_track=ingest_track, near_window_tokens=near_window_tokens
                )
                session.last_header = headers_to_warm[0]
                for sp in warm_specs:
                    if sp not in session.ingested_header_specs:
                        session.ingested_header_specs.append(sp)
                prewarmed = 0
                if session.state is not None and session.state.compiled_by_route.get('D'):
                    for warm_h in headers_to_warm:
                        t0 = perf_counter()
                        was_cached = (warm_h.sha256(), session.state.snapshot_id) in session.gate_banks_by_header
                        self._align_gate_to_header(session, warm_h, allow_compile=True)
                        if not was_cached:
                            compile_ms += (perf_counter() - t0) * 1000
                        prewarmed += 1
                return dict(ok=True, session_id=session_id, synced_turns=len(synced_ids),
                            synced_ids=synced_ids, already_synced_ids=already_synced_ids,
                            prewarmed_headers=prewarmed,
                            structurer_ms=structurer_ms, bridge_compile_ms=compile_ms, **self._active_assertions(session))

        return execute

    def handle_ingest(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.prepare_ingest(payload)()

    @staticmethod
    def _clean_render(u: dict[str, Any]) -> str:
        if u.get('clean_rendered_text'):
            return str(u['clean_rendered_text'])
        return f"[{u.get('t_fact', '')}] ({u.get('subject_id', '')}|{u.get('conflict_key', '')}) {u.get('claim_text', '')}"

    @classmethod
    def _active_assertions(cls, session):
        state = session.state
        active = [u for u, valid in zip(state.unit_metas, state.omega_view.valid_mask, strict=True) if valid] if state else []
        addressable = list(state.addressable_metas) if state else []
        return dict(active_units=len(active) + len(session.ctx_pool.slots), active_claims=[u['claim_text'] for u in active],
                    active_rendered=[u['rendered_text'] for u in active],
                    addressable_rendered=[u['rendered_text'] for u in addressable],
                    active_clean_rendered=[cls._clean_render(u) for u in active],
                    addressable_clean_rendered=[cls._clean_render(u) for u in addressable])

    def prepare_probe(self, payload: dict[str, Any], wire_request_bytes: int, request_arrived_ns=None) -> Callable[[], dict[str, Any]]:
        arrived = monotonic_ns() if request_arrived_ns is None else request_arrived_ns
        if not isinstance(payload, dict):
            raise HttpError(400, 'INVALID_REQUEST', 'Request body must be a JSON object')
        with self.inference_lock:
            self._maybe_select_payload_model(payload)
            include_attribution = payload.get('include_attribution', self.enable_live_attribution)
            if not isinstance(include_attribution, bool):
                raise HttpError(400, 'INVALID_REQUEST', 'include_attribution must be a boolean')
            _require_zero_history(payload)
            session_id = str(payload.get('session_id') or payload.get('sessionId') or '').strip()
            if not session_id:
                raise HttpError(400, 'INVALID_REQUEST', 'session_id is required')
            turns_to_sync = self._collect_completed_turns(payload)
            with self.sessions_lock:
                if turns_to_sync:
                    if session_id in self.sessions:
                        self._get_or_create_session(session_id, payload.get('workspace_id', payload.get('workspaceId')))
                    raise HttpError(409, 'PRE_PROMPT_INVARIANT_VIOLATION',
                                    'Completed turns must be ingested via /v1/bridge/ingest before prompt arrival')
                if session_id not in self.sessions:
                    raise HttpError(404, 'SESSION_NOT_FOUND', f'Unknown bridge session: {session_id}')
                session = self._get_or_create_session(session_id, payload.get('workspace_id', payload.get('workspaceId')))
            self._check_publication(session, turns_to_sync, arrived)
            self._ensure_session_compiled(session)

            prompt = str(payload.get('prompt') or payload.get('question') or '').strip()
            if not prompt and isinstance(payload.get('messages'), list) and len(payload['messages']) == 1:
                prompt = str(payload['messages'][0].get('content') or '').strip()
            if not prompt:
                raise HttpError(400, 'INVALID_REQUEST', 'prompt or question is required')
            system = str(payload.get('system') or _PROBE_SYSTEM_DEFAULT)
            max_tokens = self._parse_max_tokens(payload, default=256)
            notebook_enabled = payload.get('enable_raw_notebook') is True
            raw_inc_nb = payload.get('include_notebook_header')
            if raw_inc_nb is not None and not isinstance(raw_inc_nb, bool):
                raise HttpError(400, 'INVALID_REQUEST', 'include_notebook_header must be a boolean')
            bridge_mode = str(payload.get('bridge_mode') or 'on')
            if bridge_mode not in _BRIDGE_MODES:
                raise HttpError(400, 'INVALID_REQUEST', f'Unsupported bridge_mode: {bridge_mode!r}')
            include_notebook_header = (
                notebook_enabled and (self.hyper_artifact is None or bridge_mode in ('off', 'zero_delta'))
            ) if raw_inc_nb is None else raw_inc_nb
            omega_annotations = payload.get('omega_annotations', True)
            if not isinstance(omega_annotations, bool):
                raise HttpError(400, 'INVALID_REQUEST', 'omega_annotations must be a boolean')
            echo_absent_terms = payload.get('echo_absent_terms', True)
            if not isinstance(echo_absent_terms, bool):
                raise HttpError(400, 'INVALID_REQUEST', 'echo_absent_terms must be a boolean')
            raw_ref_date = payload.get('reference_date')
            reference_date = str(raw_ref_date).strip() or None if raw_ref_date is not None else None
            replay_evidence = payload.get('replay_evidence')
            if replay_evidence is not None and not isinstance(replay_evidence, str):
                raise HttpError(400, 'INVALID_REQUEST', 'replay_evidence must be a string')
            oracle_unit_ids = payload.get('oracle_unit_ids')
            if oracle_unit_ids is not None and (
                not isinstance(oracle_unit_ids, list) or not all(isinstance(x, str) for x in oracle_unit_ids)
            ):
                raise HttpError(400, 'INVALID_REQUEST', 'oracle_unit_ids must be a list of strings')
            oracle_query_terms = payload.get('oracle_query_terms')
            if oracle_query_terms is not None and (
                not isinstance(oracle_query_terms, list) or not all(isinstance(x, str) for x in oracle_query_terms)
            ):
                raise HttpError(400, 'INVALID_REQUEST', 'oracle_query_terms must be a list of strings')
            include_near_window = payload.get('include_near_window', True)
            if not isinstance(include_near_window, bool):
                raise HttpError(400, 'INVALID_REQUEST', 'include_near_window must be a boolean')
            header_tools = [NOTEBOOK_TOOL_SCHEMA] if include_notebook_header else []
            parse_tools = [NOTEBOOK_TOOL_SCHEMA] if (include_notebook_header or notebook_enabled) else []
            header = build_fixed_header(system, header_tools, tool_dialect=self.tool_dialect)
            step_obs = ''
            if replay_evidence and replay_evidence.strip():
                ev = replay_evidence.strip()
                step_obs = ev if ev.startswith('<tool_response>') else f'<tool_response>\n{ev}\n</tool_response>'
            turn_input = SingleTurnInput(user_text=prompt, step_obs=step_obs)
            near_msgs = self._near_window_msgs(session, bridge_mode, include_near_window)
            near_chars = sum(len(m['content']) for m in near_msgs)
            self._check_prompt_size(header, turn_input, near_msgs)
            _check_dim2_messages(
                system + '\n' + session.workspace_id,
                [{'role': 'user', 'content': prompt + ('\n' + step_obs if step_obs else '')}],
                turns_to_sync,
            )
            _check_dim2_messages('', [], [x for x in (reference_date, oracle_query_terms) if x])

        def execute() -> dict[str, Any]:
            started = perf_counter()
            with self.inference_lock:
                self._check_publication(session, turns_to_sync, arrived)
                self._ensure_session_compiled(session)
                steps, ledger, active_units, lookup = self._answer_bridge(
                    session, header, turn_input, [], max_tokens, prompt, parse_tools, notebook_enabled,
                    bridge_mode=bridge_mode, omega_annotations=omega_annotations,
                    reference_date=reference_date, echo_absent_terms=echo_absent_terms,
                    oracle_unit_ids=oracle_unit_ids, oracle_query_terms=oracle_query_terms,
                    include_near_window=include_near_window,
                    include_attribution=include_attribution,
                )
                assertions = self._active_assertions(session)
            telemetry = _compute_telemetry(
                'bridge-probe', session_id, steps,
                structurer_ms=0.0,
                bridge_compile_ms=0.0,
                active_units=active_units,
                delta_turns_synced=0,
                ledger=ledger,
                wire_request_bytes=wire_request_bytes,
                prior_turn_history_chars=near_chars,
                purpose=str(payload.get('purpose') or ''),
                started=started,
            )
            telemetry.update(lookup.pop('step_metrics'))
            res = steps[-1]
            completion_status, finish_reason, final_text, _, incomplete_reason = _classify_final_step(res, parse_tools)
            prologues = [p for r in steps[:-1] if (p := tool_codec.visible_text_prefix(r.text))]
            if prologues:
                telemetry['intermediate_prologues'] = prologues
            telemetry['finish_reason'] = finish_reason
            telemetry['completion_status'] = completion_status
            telemetry['incomplete_reason'] = incomplete_reason
            telemetry['selected_slot_ids'] = lookup['selected_slot_ids']
            telemetry['bridge_hit_confidence'] = lookup['bridge_hit_confidence']
            self._record_step_telemetry(
                provider='qwen27b-bridge', session_id=session_id, total_history_messages=1, sent_messages=1,
                delta_turns_synced=0, wire_request_bytes=wire_request_bytes, telemetry=telemetry,
            )
            return {
                'session_id': session_id,
                'answer': final_text,
                'text': final_text,
                'raw_text': res.text,
                'finish_reason': finish_reason,
                'completion_status': completion_status,
                'incomplete_reason': incomplete_reason,
                'prior_turn_history_chars': near_chars,
                'near_window_chars': near_chars,
                **assertions, 'active_units': active_units, **lookup,
                'gate_fired_tokens': sum(r.gate_fired_tokens for r in steps),
                'telemetry': telemetry,
            }

        return execute

    def handle_probe(self, payload: dict[str, Any], wire_request_bytes: int) -> dict[str, Any]:
        return self.prepare_probe(payload, wire_request_bytes)()

    @staticmethod
    def _history_messages_from_raw_turns(raw_turns: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
        msgs: list[dict[str, str]] = []
        for turn in raw_turns:
            t_msgs = turn.get('messages')
            if isinstance(t_msgs, list) and t_msgs:
                for m in t_msgs:
                    role = str(m.get('role') or 'user')
                    if role in ('user', 'assistant'):
                        content = str(m.get('raw_text', m.get('content', '')) or '')
                        if content:
                            msgs.append({'role': role, 'content': content})
                continue
            for role, key in (('user', 'user_text'), ('assistant', 'assistant_text')):
                txt = str(turn.get(key) or '')
                if txt:
                    msgs.append({'role': role, 'content': txt})
        return msgs

    def prepare_native_compare(
        self, payload: dict[str, Any], wire_request_bytes: int, request_arrived_ns=None,
    ) -> Callable[[], dict[str, Any]]:
        arrived = monotonic_ns() if request_arrived_ns is None else request_arrived_ns
        if not isinstance(payload, dict):
            raise HttpError(400, 'INVALID_REQUEST', 'Request body must be a JSON object')
        with self.inference_lock:
            self._maybe_select_payload_model(payload)
            _require_zero_history(payload)
            session_id = str(payload.get('session_id') or payload.get('sessionId') or '').strip()
            if not session_id:
                raise HttpError(400, 'INVALID_REQUEST', 'session_id is required')
            turns_to_sync = self._collect_completed_turns(payload)
            with self.sessions_lock:
                if turns_to_sync:
                    raise HttpError(409, 'PRE_PROMPT_INVARIANT_VIOLATION',
                                    'Completed turns must be ingested via /v1/bridge/ingest before prompt arrival')
                if session_id not in self.sessions:
                    raise HttpError(404, 'SESSION_NOT_FOUND', f'Unknown bridge session: {session_id}')
                session = self._get_or_create_session(session_id, payload.get('workspace_id', payload.get('workspaceId')))
            self._check_publication(session, turns_to_sync, arrived)
            self._ensure_session_compiled(session)
            prompt = str(payload.get('prompt') or payload.get('question') or '').strip()
            if not prompt:
                raise HttpError(400, 'INVALID_REQUEST', 'prompt or question is required')
            system = str(payload.get('system') or _PROBE_SYSTEM_DEFAULT)
            max_tokens = self._parse_max_tokens(payload, default=256)
            notebook_enabled = payload.get('enable_raw_notebook', False)
            if not isinstance(notebook_enabled, bool):
                raise HttpError(400, 'INVALID_REQUEST', 'enable_raw_notebook must be a boolean')
            include_zero_base = payload.get('include_zero_base', True)
            if not isinstance(include_zero_base, bool):
                raise HttpError(400, 'INVALID_REQUEST', 'include_zero_base must be a boolean')
            nb_hdr_cand = build_fixed_header(system, [NOTEBOOK_TOOL_SCHEMA], tool_dialect=self.tool_dialect)
            include_nb_hdr = (
                notebook_enabled
                and self.hyper_artifact is None
                and (session.state is None or (nb_hdr_cand.sha256(), session.state.snapshot_id) in session.gate_banks_by_header)
            )
            brg_header_tools = [NOTEBOOK_TOOL_SCHEMA] if include_nb_hdr else []
            brg_parse_tools = [NOTEBOOK_TOOL_SCHEMA] if (include_nb_hdr or notebook_enabled) else []
            brg_header = build_fixed_header(system, brg_header_tools, tool_dialect=self.tool_dialect)
            std_header = build_fixed_header(system, [], tool_dialect=self.tool_dialect)
            brg_turn = SingleTurnInput(user_text=prompt, step_obs='')
            history_msgs = self._history_messages_from_raw_turns(session.raw_ingested_turns)
            full_msgs = [*history_msgs, {'role': 'user', 'content': prompt}]
            try:
                nat_extras, nat_turn = split_turn_for_adapter(full_msgs)
            except ValueError as exc:
                raise HttpError(400, 'INVALID_REQUEST', str(exc)) from exc
            self._check_prompt_size(brg_header, brg_turn, [])
            self._check_prompt_size(std_header, nat_turn, nat_extras)
            _check_dim2_messages(system + '\n' + session.workspace_id, full_msgs, turns_to_sync)
            hist_chars = sum(len(m['content']) for m in nat_extras)

        def _reset_vram_peak() -> None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

        def execute() -> dict[str, Any]:
            with self.inference_lock:
                self._check_publication(session, turns_to_sync, arrived)
                self._ensure_session_compiled(session)

                # Arm 1: Rolling Parametric Memory Bridge (strict zero prior history, recorded in telemetry_steps)
                _reset_vram_peak()
                t_brg = perf_counter()
                steps, ledger, active_units, lookup = self._answer_bridge(
                    session, brg_header, brg_turn, [], max_tokens, prompt, brg_parse_tools, notebook_enabled,
                    bridge_mode='on', include_near_window=False, include_attribution=True,
                )
                assertions = self._active_assertions(session)
                brg_tel = _compute_telemetry(
                    'bridge-probe', session_id, steps,
                    structurer_ms=0.0, bridge_compile_ms=0.0, active_units=active_units,
                    delta_turns_synced=0, ledger=ledger, wire_request_bytes=wire_request_bytes,
                    prior_turn_history_chars=0, purpose='native_compare', started=t_brg,
                )
                brg_tel.update(lookup.pop('step_metrics'))
                brg_res = steps[-1]
                b_stat, b_fin, b_txt, _, b_inc = _classify_final_step(brg_res, brg_parse_tools)
                brg_tel.update(finish_reason=b_fin, completion_status=b_stat, incomplete_reason=b_inc,
                               selected_slot_ids=lookup['selected_slot_ids'],
                               bridge_hit_confidence=lookup['bridge_hit_confidence'])
                self._record_step_telemetry(
                    provider=f'{self.active_model_id}-bridge', session_id=session_id, total_history_messages=1,
                    sent_messages=1, delta_turns_synced=0, wire_request_bytes=wire_request_bytes, telemetry=brg_tel,
                )
                bridge_out = {
                    'session_id': session_id, 'answer': b_txt, 'text': b_txt, 'raw_text': brg_res.text,
                    'finish_reason': b_fin, 'completion_status': b_stat, 'incomplete_reason': b_inc,
                    'prior_turn_history_chars': 0, 'near_window_chars': 0,
                    **assertions, 'active_units': active_units, **lookup,
                    'gate_fired_tokens': sum(r.gate_fired_tokens for r in steps), 'telemetry': brg_tel,
                }

                # Arm 2: Native Full KV Cache (full multi-turn history, isolated cache & excluded from telemetry_steps)
                nat_key = f'{session_id}::native_kv'
                self.adapter.clear_prefix_cache(nat_key)
                self._active_cache_key = None
                _reset_vram_peak()
                t_nat = perf_counter()
                nat_res = self._generate(nat_key, std_header, nat_turn, nat_extras, max_tokens)
                nat_tel = _compute_telemetry(
                    'standard', session_id, nat_res,
                    structurer_ms=0.0, bridge_compile_ms=0.0, active_units=0,
                    delta_turns_synced=0, ledger=ByteLedger(0, 0, 0), wire_request_bytes=wire_request_bytes,
                    prior_turn_history_chars=hist_chars, purpose='native_compare_kv', started=t_nat,
                )
                n_stat, n_fin, n_txt, _, n_inc = _classify_final_step(nat_res, [])
                nat_tel.update(finish_reason=n_fin, completion_status=n_stat, incomplete_reason=n_inc)
                self.adapter.clear_prefix_cache(nat_key)
                self._active_cache_key = None
                native_out = dict(
                    session_id=session_id, answer=n_txt, text=n_txt, raw_text=nat_res.text,
                    finish_reason=n_fin, completion_status=n_stat, incomplete_reason=n_inc,
                    prior_turn_history_chars=hist_chars, gate_fired_tokens=0, telemetry=nat_tel,
                )

                # Arm 3 (optional): Zero-Context Frozen Base (0 history, bridge OFF, isolated & excluded from telemetry_steps)
                zero_out = None
                if include_zero_base:
                    zero_key = f'{session_id}::zero_base'
                    self.adapter.clear_prefix_cache(zero_key)
                    self._active_cache_key = None
                    _reset_vram_peak()
                    t_zero = perf_counter()
                    zero_res = self._generate(zero_key, std_header, SingleTurnInput(user_text=prompt, step_obs=''), [], max_tokens)
                    zero_tel = _compute_telemetry(
                        'standard', session_id, zero_res,
                        structurer_ms=0.0, bridge_compile_ms=0.0, active_units=0,
                        delta_turns_synced=0, ledger=ByteLedger(0, 0, 0), wire_request_bytes=wire_request_bytes,
                        prior_turn_history_chars=0, purpose='native_compare_zero', started=t_zero,
                    )
                    z_stat, z_fin, z_txt, _, z_inc = _classify_final_step(zero_res, [])
                    zero_tel.update(finish_reason=z_fin, completion_status=z_stat, incomplete_reason=z_inc)
                    self.adapter.clear_prefix_cache(zero_key)
                    self._active_cache_key = None
                    zero_out = dict(
                        session_id=session_id, answer=z_txt, text=z_txt, raw_text=zero_res.text,
                        finish_reason=z_fin, completion_status=z_stat, incomplete_reason=z_inc,
                        prior_turn_history_chars=0, gate_fired_tokens=0, telemetry=zero_tel,
                    )

                return dict(
                    ok=True, model_id=self.active_model_id, session_id=session_id,
                    history_turns=len(session.raw_ingested_turns), history_chars=hist_chars,
                    bridge=bridge_out, native_kv=native_out, zero_base=zero_out,
                )

        return execute

    def handle_native_compare(self, payload: dict[str, Any], wire_request_bytes: int) -> dict[str, Any]:
        return self.prepare_native_compare(payload, wire_request_bytes)()


def _make_handler(runtime: BridgeServerRuntime):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, format: str, *args: Any) -> None:
            print(f'[dsh-colab-server] {self.address_string()} - {format % args}', flush=True)

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = (json.dumps(body, ensure_ascii=False) + '\n').encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Connection', 'close')
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()

        def _stream_with_heartbeat(
            self,
            content_type: str,
            open_bytes: bytes,
            beat_bytes: bytes,
            format_event: Callable[[dict[str, Any]], bytes],
            compute_fn: Callable[[], dict[str, Any]],
        ) -> None:
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Connection', 'close')
            self.end_headers()
            write_lock = RLock()
            stop_evt = Event()

            def safe_write(raw_bytes: bytes) -> None:
                with write_lock:
                    try:
                        self.wfile.write(raw_bytes)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        stop_evt.set()

            safe_write(open_bytes)

            def heartbeat() -> None:
                while not stop_evt.wait(15.0):
                    safe_write(beat_bytes)

            hb_thread = Thread(target=heartbeat, daemon=True)
            hb_thread.start()
            try:
                if content_type.startswith('text/event-stream'):
                    sent = 0

                    def emit(text):
                        nonlocal sent
                        safe_write(format_event({'type': 'text_delta', 'text': text}))
                        sent += len(text)

                    event = compute_fn(emit)
                    blocks = event.get('blocks', [])
                    if blocks and blocks[0]['type'] == 'text' and sent < len(blocks[0]['text']):
                        emit(blocks[0]['text'][sent:])
                else:
                    event = compute_fn()
            except HttpError as err:
                event = {'type': 'error', 'code': err.code, 'message': err.message}
            except Exception as exc:
                event = {'type': 'error', 'code': 'INTERNAL_ERROR', 'message': str(exc)}
            finally:
                stop_evt.set()
                hb_thread.join(timeout=1.0)
            safe_write(format_event(event))

        def _stream_sse_compute(self, compute_fn: Callable[[], dict[str, Any]]) -> None:
            self._stream_with_heartbeat(
                'text/event-stream; charset=utf-8',
                b': stream-open\n\n',
                b': keepalive\n\n',
                lambda ev: f'data: {json.dumps(ev, ensure_ascii=False)}\n\n'.encode('utf-8'),
                compute_fn,
            )

        def _stream_json_compute(self, compute_fn: Callable[[], dict[str, Any]]) -> None:
            self._stream_with_heartbeat(
                'application/json; charset=utf-8',
                b' ',
                b' ',
                lambda ev: (json.dumps(ev, ensure_ascii=False) + '\n').encode('utf-8'),
                compute_fn,
            )

        def _check_auth(self) -> bool:
            if runtime.verify_auth_header(self.headers.get('Authorization')):
                return True
            self._send_json(401, {'code': 'UNAUTHORIZED', 'message': 'Missing or invalid Bearer token'})
            return False

        def _read_json_body(self) -> tuple[dict[str, Any], int]:
            length_str = self.headers.get('Content-Length', '0')
            try:
                length = int(length_str)
            except ValueError as exc:
                raise HttpError(400, 'INVALID_REQUEST', 'Invalid Content-Length header') from exc
            if length <= 0:
                raise HttpError(400, 'INVALID_REQUEST', 'Empty request body')
            raw = self.rfile.read(length)
            try:
                parsed = json.loads(raw.decode('utf-8'))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise HttpError(400, 'INVALID_JSON', f'Failed to decode JSON body: {exc}') from exc
            return parsed, len(raw)

        def do_GET(self) -> None:
            parsed_url = urlsplit(self.path)
            path = parsed_url.path
            if path == '/monitor':
                raw = render_monitor_html().encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if not self._check_auth():
                return
            if path == '/v1/monitor/state':
                session_id = parse_qs(parsed_url.query).get('session_id', [''])[0]
                try:
                    self._send_json(200, runtime.monitor_state(session_id=session_id))
                except HttpError as err:
                    self._send_json(err.status, {'code': err.code, 'message': err.message})
                return
            if path == '/health':
                self._send_json(200, runtime.health())
                return
            if path == '/v1/models':
                self._send_json(200, runtime.list_models())
                return
            if path == '/v1/telemetry':
                qs = parse_qs(parsed_url.query)
                try:
                    since = int(qs.get('since', ['0'])[0])
                except ValueError:
                    since = 0
                session_id = str(qs.get('session_id', [''])[0])
                preset = str(qs.get('preset', ['qwen-27b'])[0])
                pricing = PRESET_PRICING.get(preset, PRESET_PRICING['qwen-27b'])
                if preset == 'custom':
                    try:
                        pricing = {
                            'input_per_m': max(0.0, float(qs.get('in_rate', ['1.0'])[0])),
                            'cached_input_per_m': max(0.0, float(qs.get('cache_rate', ['0.2'])[0])),
                            'output_per_m': max(0.0, float(qs.get('out_rate', ['3.0'])[0])),
                        }
                    except ValueError:
                        pricing = PRESET_PRICING['custom']
                self._send_json(200, runtime.query_telemetry(since=since, session_id=session_id, pricing=pricing))
                return
            self._send_json(404, {'code': 'NOT_FOUND', 'message': f'Unknown endpoint: {path}'})

        def do_POST(self) -> None:
            arrived = monotonic_ns()
            if not self._check_auth():
                return
            path = self.path.split('?', 1)[0]
            try:
                payload, wire_bytes = self._read_json_body()
                if path == '/v1/standard/stream':
                    with runtime.inference_lock:
                        compute_fn = runtime.prepare_standard(payload, wire_bytes)
                        self._stream_sse_compute(compute_fn)
                elif path == '/v1/bridge/stream':
                    with runtime.inference_lock:
                        self._stream_sse_compute(runtime.prepare_bridge(payload, wire_bytes, arrived))
                elif path == '/v1/bridge/ingest':
                    with runtime.inference_lock:
                        self._stream_json_compute(runtime.prepare_ingest(payload))
                elif path == '/v1/bridge/probe':
                    with runtime.inference_lock:
                        self._stream_json_compute(runtime.prepare_probe(payload, wire_bytes, arrived))
                elif path == '/v1/bridge/native_compare':
                    with runtime.inference_lock:
                        self._stream_json_compute(runtime.prepare_native_compare(payload, wire_bytes, arrived))
                elif path == '/v1/models/select':
                    if not isinstance(payload, dict):
                        raise HttpError(400, 'INVALID_REQUEST', 'Request body must be a JSON object')
                    self._send_json(200, runtime.select_model(str(payload.get('model_id') or '')))
                else:
                    self._send_json(404, {'code': 'NOT_FOUND', 'message': f'Unknown endpoint: {path}'})
            except HttpError as err:
                self._send_json(err.status, {'code': err.code, 'message': err.message})
            except Exception as exc:
                self._send_json(500, {'code': 'INTERNAL_ERROR', 'message': str(exc)})

    return Handler


def create_server(runtime: BridgeServerRuntime, host: str = '127.0.0.1', port: int = 8000) -> ThreadingHTTPServer:
    """Create a multi-threaded HTTP/SSE server bound to (host, port)."""
    return ThreadingHTTPServer((host, port), _make_handler(runtime))


def main() -> None:
    parser = argparse.ArgumentParser(description='Dual-mode HTTP/SSE server for Qwen3.8-27B / Qwen3-4B standard vs. rolling model bridge.')
    parser.add_argument('--model-dir', default=None)
    parser.add_argument('--model-registry', type=Path, default=None)
    parser.add_argument('--initial-model-id', default=None)
    parser.add_argument('--provider-cal-path', type=Path, default=None)
    parser.add_argument('--hyper-artifact-path', type=Path, default=None)
    parser.add_argument('--d2l-ckpt-path', type=Path, default=None)
    parser.add_argument('--d2l-repo-dir', type=Path, default=None)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--cuda-memory-fraction', type=float, default=0.95)
    parser.add_argument('--default-max-tokens', type=int, default=4096)
    parser.add_argument('--max-context-tokens', type=int, default=272000)
    parser.add_argument('--structurer-max-tokens', type=int, default=DEFAULT_STRUCTURER_MAX_TOKENS)
    parser.add_argument('--structurer-batch-size', type=int, default=DEFAULT_STRUCTURER_BATCH_SIZE)
    parser.add_argument('--auth-token', default=None)
    parser.add_argument('--enable-live-attribution', action='store_true')
    args = parser.parse_args()
    if args.model_registry is None and not args.model_dir:
        parser.error('Either --model-dir or --model-registry is required')

    if args.model_registry is not None:
        default_id, registry = load_model_registry(args.model_registry)
        runtime = BridgeServerRuntime.from_registry(
            registry,
            initial_model_id=args.initial_model_id or default_id,
            default_max_tokens=args.default_max_tokens,
            structurer_max_tokens=args.structurer_max_tokens,
            structurer_batch_size=args.structurer_batch_size,
            auth_token=args.auth_token,
            enable_live_attribution=args.enable_live_attribution,
        )
    else:
        config = BaseAdapterConfig(args.model_dir, cuda_memory_fraction=args.cuda_memory_fraction)
        d2l_compiler = None
        if args.d2l_ckpt_path is not None:
            from slot.d2l_run import load_d2l_compiler
            d2l_compiler = load_d2l_compiler(args.d2l_ckpt_path, args.model_dir, d2l_repo_dir=args.d2l_repo_dir, expected_base_sha256='')
            adapter = QwenRollingAdapter(d2l_compiler.base_model, d2l_compiler.tokenizer, config)
        else:
            adapter = QwenRollingAdapter.from_pretrained(config)
        runtime = BridgeServerRuntime(
            adapter, calibration_path=args.provider_cal_path, hyper_artifact_path=args.hyper_artifact_path,
            d2l_compiler=d2l_compiler, default_max_tokens=args.default_max_tokens,
            max_context_tokens=args.max_context_tokens, structurer_max_tokens=args.structurer_max_tokens,
            structurer_batch_size=args.structurer_batch_size, auth_token=args.auth_token,
            enable_live_attribution=args.enable_live_attribution,
        )
    server = create_server(runtime, host=args.host, port=args.port)
    print(f'[dsh-colab-server] listening on http://{args.host}:{server.server_port} (active_model={runtime.active_model_id}, model_type={runtime.adapter.model_type}, auth_enabled={bool(runtime.auth_token)})', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
