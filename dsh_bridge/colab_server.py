"""Dual-mode HTTP/SSE server for Qwen3.8-27B standard vs. rolling model bridge.

HTTP Contract (all endpoints enforce `Authorization: Bearer <token>` -> 401 UNAUTHORIZED when auth_token is configured):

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
                       structurer_ms: float, bridge_compile_ms: float}
   - Errors: 400 INVALID_REQUEST | INVALID_JSON | HISTORY_INJECTION_FORBIDDEN | DIM2_LEAKAGE_FORBIDDEN,
             401 UNAUTHORIZED, 403 WORKSPACE_MISMATCH, 500 INTERNAL_ERROR

6. POST /v1/bridge/probe
   - Input JSON:
     {session_id: str, workspace_id?: str, system?: str, prompt|question: str,
      enable_raw_notebook?: bool, prior_turn_history_chars: 0, max_tokens?: int}
   - Output 200 JSON:
     {session_id: str, answer: str, text: str, prior_turn_history_chars: 0,
      active_units: int, active_claims: list[str], active_rendered: list[str],
      gate_fired_tokens: int, telemetry: dict, notebook_accessed: bool, notebook_injected_chars: int, notebook_receipts: list}
   - Errors: 400 INVALID_REQUEST | INVALID_JSON | HISTORY_INJECTION_FORBIDDEN | DIM2_LEAKAGE_FORBIDDEN
                 | CONTEXT_WINDOW_EXCEEDED, 401 UNAUTHORIZED, 403 WORKSPACE_MISMATCH, 404 SESSION_NOT_FOUND, 409 PRE_PROMPT_INVARIANT_VIOLATION
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from functools import partial
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import os
from pathlib import Path
import re
from threading import Event, RLock, Thread
from time import monotonic_ns, perf_counter
from typing import Any
from urllib.parse import parse_qs, urlsplit

import torch

from rolling.base_adapter import BaseAdapterConfig, QwenRollingAdapter
from rolling.ec_gate import ConformalThreshold, ECGate, GateCalibrationConfig, GateKeyBank, GateLatchState, parse_gate_action
from rolling.provider_calibrator import ProviderCalibrationArtifact, load_calibration_artifact
from rolling.sandbox_suites import assert_no_dim2_leakage, build_rolling_suites
from rolling.session_runner import AdapterForwardResult, FixedHeader, SessionRunner, SingleTurnInput
from rolling.state_engine import RollingBridgeState, check_or_strip_target_leakage, step_update_batch
from slot.data import parse_utc_interval_ns
from rolling.value_routes import (
    ByteLedger,
    PrefixCursorState,
    RouteSpec,
    build_provider_shared_basis,
    compile_unit,
    compute_byte_ledger,
    compute_layer_delta_step,
)

from .nl_structurer import structure_completed_turns
from . import tool_codec
from .raw_notebook import NOTEBOOK_TOOL_SCHEMA, RawSessionNotebook, run_notebook_assisted_turn
from .tool_codec import build_fixed_header, parse_assistant_output, split_turn_for_adapter

_PROBE_SYSTEM_DEFAULT = (
    'Answer the factual question about the current workspace specifications concisely and directly.'
)
_CONSTRUCTIVE_TOOLS: tuple[str, ...] = tuple(
    inspect.signature(tool_codec.classify_tool_stream_state).parameters['constructive_tools'].default
)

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


_SUITES_WARMED = False


class BridgeServerRuntime:
    """In-process runtime coordinating QwenRollingAdapter, real-header ECGate, and per-session BridgeState."""

    def __init__(
        self,
        adapter: QwenRollingAdapter,
        *,
        calibration_path: Path | None = None,
        calibration: ProviderCalibrationArtifact | None = None,
        structurer_fn: Callable[[FixedHeader, SingleTurnInput], str] | None = None,
        default_max_tokens: int = 2048,
        structurer_max_tokens: int = DEFAULT_STRUCTURER_MAX_TOKENS,
        max_context_tokens: int = 272000,
        auth_token: str | None = None,
    ):
        global _SUITES_WARMED
        if not _SUITES_WARMED:
            build_rolling_suites()
            _SUITES_WARMED = True
        self.adapter = adapter
        self.geometry = adapter.geometry
        if calibration is None and calibration_path is not None:
            calibration = load_calibration_artifact(calibration_path, self.geometry, adapter.config)
        self.calibration = calibration
        self.calibration_sha256 = calibration.sha256 if calibration is not None else ''
        self.route_spec_d = RouteSpec('D', uass_cap=0.12)
        self._active_cache_key: str | None = None
        self._calibrated_gates: dict[str, tuple[ECGate, list[tuple[torch.Tensor, torch.Tensor, list[set[str]]]]]] = {}
        self.basis = build_provider_shared_basis(
            self.geometry,
            adapter.config.zone2_layers,
            adapter.config.lex_layers,
            calibration=calibration,
        )
        self.structurer_fn = structurer_fn
        self.default_max_tokens = max(1, int(default_max_tokens))
        self.structurer_max_tokens = structurer_max_tokens
        self.max_context_tokens = max_context_tokens
        resolved_token = os.environ.get('DSH_BRIDGE_TOKEN', '') if auth_token is None else auth_token
        self.auth_token = str(resolved_token or '').strip()
        self.inference_lock = RLock()
        self.sessions_lock = RLock()
        self.sessions: dict[str, BridgeSession] = {}
        self._hot_session_ids: list[str] = []
        self.telemetry_steps: list[dict[str, Any]] = []

    def verify_auth_header(self, auth_header: str | None) -> bool:
        if not self.auth_token:
            return True
        if not auth_header or not auth_header.startswith('Bearer '):
            return False
        token = auth_header[7:].strip()
        return hmac.compare_digest(token, self.auth_token)

    def health(self) -> dict[str, Any]:
        with self.sessions_lock:
            count = len(self.sessions)
        return {
            'ok': True,
            'model_type': str(self.adapter.model_type),
            'calibration_sha256': self.calibration_sha256,
            'active_sessions': count,
            'auth_enabled': bool(self.auth_token),
            'max_context_tokens': self.max_context_tokens,
        }

    def query_telemetry(self, *, since: int = 0, session_id: str = '') -> dict[str, Any]:
        with self.sessions_lock:
            total = len(self.telemetry_steps)
            sliced = self.telemetry_steps[max(0, since):]
        if session_id:
            sliced = [row for row in sliced if row.get('sessionId') == session_id]
        return {'steps': sliced, 'total': total}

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

    def _get_or_create_session(self, session_id: str, workspace_id: str | None = None) -> BridgeSession:
        with self.sessions_lock:
            session = self.sessions.get(session_id)
            if session is None:
                session = BridgeSession(session_id=session_id, workspace_id=workspace_id or session_id)
                self.sessions[session_id] = session
            elif workspace_id is not None and session.workspace_id != workspace_id:
                raise HttpError(403, 'WORKSPACE_MISMATCH', 'Session belongs to a different workspace')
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

    def _sync_bridge_turns(
        self, session: BridgeSession, turns: list[dict[str, Any]], header: FixedHeader,
    ) -> tuple[float, float, list[str], list[str]]:
        device = self.geometry.embed_weight.device
        if device.type == 'cuda':
            if session.session_id in self._hot_session_ids:
                self._hot_session_ids.remove(session.session_id)
            self._hot_session_ids.append(session.session_id)
            if len(self._hot_session_ids) > 2:
                self.sessions[self._hot_session_ids.pop(0)].move_tensors('cpu')
            session.move_tensors(device)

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

        with session.notebook.transaction():
            for turn in pending:
                stamp = _norm_stamp(turn.get('timestamp'))
                turn['timestamp'] = stamp
                messages = turn.get('messages')
                if messages is None:
                    messages = [dict(role=role, content=turn[key]) for role, key in
                                [('user', 'user_text'), ('assistant', 'assistant_text')] if turn.get(key)]
                    messages.extend(dict(role='tool', content=o['summary'], speaker_ref=o.get('name') or 'tool')
                                    for o in turn.get('tool_outcomes', []) if isinstance(o, dict) and o.get('summary'))
                elif not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
                    raise HttpError(400, 'INVALID_REQUEST', 'turn messages must be a list of objects')
                texts = {'user': [], 'assistant': []}
                for index, msg in enumerate(messages):
                    role = msg.get('role', 'user')
                    raw = msg.get('raw_text', msg.get('content', ''))
                    speaker = msg.get('speaker_ref') or (turn.get('speaker_ref') if role != 'assistant' else None) or role
                    msg_id = msg.get('msg_id') or msg.get('id') or (turn.get('msg_id') if index == 0 else None)
                    msg_stamp = _norm_stamp(msg.get('timestamp')) if msg.get('timestamp') else stamp
                    session.notebook.append_turn(session.workspace_id, str(msg_id or f"{turn['source_msg_id']}:{index}"),
                        turn['turn_id'], speaker, msg_stamp, raw,
                        role=role, source_kind=msg.get('source_kind') or ('tool' if speaker == 'tool' else 'utterance'))
                    if role != 'tool':
                        texts['assistant' if role == 'assistant' else 'user'].append(str(raw))
                for role, contents in texts.items():
                    turn.setdefault(role + '_text', '\n'.join(contents))

            try:
                events, structurer_ms = structure_completed_turns(
                    pending, session.workspace_id, generate_fn=self._make_structurer_gen_fn(),
                    known_files=tuple(session.known_files),
                )
            except RuntimeError as exc:
                if not str(exc).startswith('Dimension 2'):
                    raise
                raise HttpError(400, 'DIM2_LEAKAGE_FORBIDDEN', str(exc)) from exc

            compile_ms = 0.0
            if events:
                gate, trajectories = self._get_calibrated_gate(header)
                encode = self._encode_for_header(session, header)
                compile_values = partial(
                    compile_unit, geometry=self.geometry, shared_basis=self.basis, tokenizer=self.adapter.tokenizer,
                )

                def compile_d(meta):
                    return compile_values(self._compiler_meta(meta), spec=self.route_spec_d)

                compile_gate = partial(self._compile_gate_bank, gate, encode)
                state = step_update_batch(session.state, events, {'D': compile_d}, compile_gate)
                compile_ms = float(state.compile_ms)
                started = perf_counter()
                threshold = gate.calibrate_conformal(trajectories, state.gate_bank)
                compile_ms += (perf_counter() - started) * 1000
        if events:
            session.state = state
            session.gate_banks_by_header = {(header.sha256(), state.snapshot_id): (state.gate_bank, threshold)}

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
        addressable = [dict(u, exec_valid=omega.exec_valid_mask[i])
                       for i, (u, keep) in enumerate(zip(session.state.unit_metas, omega.addressable_mask, strict=True))
                       if keep]
        bank = self._compile_gate_bank(gate, self._encode_for_header(session, header), addressable)
        threshold = gate.calibrate_conformal(trajectories, bank)
        session.gate_banks_by_header[cache_key] = (bank, threshold)
        session.state = replace(session.state, published_monotonic_ns=monotonic_ns())
        return gate, bank, threshold

    def _run_bridge_generate(
        self,
        session: BridgeSession,
        header: FixedHeader,
        turn_input: SingleTurnInput,
        extra_messages: list[dict[str, Any]],
        max_tokens: int,
        *, human_text: str | None, emit=None,
    ) -> tuple[AdapterForwardResult, ByteLedger, int]:
        state = session.state
        units_d = {unit.unit_id: unit for unit in state.compiled_by_route['D'].values()} if state else {}
        ledger = compute_byte_ledger(self.route_spec_d, self.basis, units_d)
        if not units_d or not human_text:
            result = self._generate(session.session_id, header, turn_input, extra_messages, max_tokens, emit=emit)
            return result, ledger, len(units_d)

        gate, bank, threshold = self._align_gate_to_header(session, header)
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
        has_constructive_tools = any(f'"name": "{name}"' in header.tools_json for name in _CONSTRUCTIVE_TOOLS)
        whitespace = True
        suppress_all = False
        suppress_lexical = has_constructive_tools
        was_constructive = False
        prev_ids: list[int] = []
        pending_frame: list[tuple[int, bool]] = []
        material_ids: list[int] = []
        h_user_override = (self.adapter.probe_text(human_text, header=header, pool='tokens')
                           if extra_messages else None)

        def on_token(hidden, ids, h_user, *, h_user_seq=None):
            nonlocal latch, cursor, gains, hedged, whitespace, suppress_all, suppress_lexical, was_constructive, prev_ids
            prev_whitespace = whitespace
            if ids:
                if len(ids) > len(prev_ids) and list(ids[:len(prev_ids)]) == prev_ids:
                    added = list(ids[len(prev_ids):])
                else:
                    pending_frame.clear()
                    added = [ids[-1]]
                prev_ids = list(ids)
                decoded = self.adapter.tokenizer.decode(ids)
                segment = tool_codec.classify_tool_stream_state(decoded)
                was_suppressed_all = suppress_all
                suppress_all = segment in ('THINK', 'XML_TAG_FRAME', 'AUDIT_TOOL_ARGS')
                suppress_lexical = suppress_all or (has_constructive_tools and segment != 'CONSTRUCTIVE_PAYLOAD')
                if suppress_all:
                    suffix = decoded[decoded.rfind('<'):] if '<' in decoded else ''
                    is_tentative_lt = (
                        segment == 'XML_TAG_FRAME'
                        and bool(suffix)
                        and suffix not in ('<tool_call>', '</parameter>')
                        and ('<tool_call>'.startswith(suffix)
                             or (was_constructive and '</parameter>'.startswith(suffix)))
                    )
                    if is_tentative_lt:
                        for idx, tok in enumerate(added):
                            pending_frame.append((tok, whitespace if idx == 0 else False))
                        whitespace = decoded.endswith((' ', '\t', '\n'))
                    else:
                        pending_frame.clear()
                        if suffix == '</parameter>':
                            was_constructive = False
                    gains = {}
                    return gains
                was_constructive = segment == 'CONSTRUCTIVE_PAYLOAD'
                if was_suppressed_all and segment == 'CONSTRUCTIVE_PAYLOAD':
                    pending_frame.clear()
                if was_suppressed_all and not pending_frame:
                    whitespace = True
                else:
                    replay = [*pending_frame, *((tok, whitespace if idx == 0 else False) for idx, tok in enumerate(added))]
                    pending_frame.clear()
                    for tok, ws in replay:
                        material_ids.append(tok)
                        if latch.locked_uid:
                            cursor = cursor.advance(tok, {latch.locked_uid: units_d[latch.locked_uid]},
                                                    after_whitespace=ws)
                    whitespace = decoded.endswith((' ', '\t', '\n'))
            decision = gate.step_gate(hidden, latch, material_ids, {}, bank=bank, threshold=threshold, h_user=h_user,
                                      h_user_seq=h_user_override if h_user_override is not None else h_user_seq,
                                      has_generated=bool(ids), query_text=human_text)
            if decision.locked_uid != latch.locked_uid:
                kept_pos = {u: p for u, p in cursor.positions.items() if u in prior_released}
                cursor = PrefixCursorState(kept_pos, released=cursor.released, wrapped=cursor.wrapped | frozenset(prior_released))
                if ids and decision.locked_uid is None and decision.active_queue and not whitespace:
                    nxt = decision.active_queue[0]
                    if nxt in units_d:
                        cursor = cursor.advance(ids[-1], {nxt: units_d[nxt]}, after_whitespace=prev_whitespace)
            latch, gains, hedged = decision.next_latch, decision.active_gains, decision.hedged_uids
            return gains

        def value_delta(layer, inputs, h_pre_lex):
            nonlocal latch, cursor
            delta, cursor, locked = compute_layer_delta_step(
                layer, inputs, gains, units_d, cursor, spec=self.route_spec_d, shared_basis=self.basis,
                after_whitespace=whitespace, h_pre_lex=h_pre_lex, active_queue=latch.queue, locked_uid=latch.locked_uid,
                k_pre_lex=bank.k_pre_lex, gate_params=gate.provider_params, suppress_lexical=suppress_lexical,
                suppress_all=suppress_all, hedged_uids=hedged,
            )
            if locked != latch.locked_uid:
                latch = latch.with_locked(locked, len(material_ids))
            return delta

        res = self._generate(session.session_id, header, turn_input, extra_messages, max_tokens,
                             emit=emit, step_gate_fn=on_token, layer_delta_fn=value_delta)
        return res, ledger, len(units_d)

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
            ms, compile_time, synced_ids, _ = self._sync_bridge_turns(session, [turn], header)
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
        session_id = str(payload.get('session_id') or payload.get('sessionId') or 'standard-default')
        provider = str(payload.get('provider') or 'qwen27b-standard')
        system = str(payload.get('system') or '')
        tools = payload.get('tools') or []
        messages = payload.get('messages')
        if not isinstance(messages, list) or not messages:
            raise HttpError(400, 'INVALID_REQUEST', 'messages must be a non-empty list')
        max_tokens = self._parse_max_tokens(payload)
        try:
            header = build_fixed_header(system, tools)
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

    def _answer_bridge(self, session, header, turn, extras, max_tokens, human, tools, notebook_enabled, emit=None, source=None):
        receipts, steps = [], []
        ledger = units = None

        def run_step(history):
            nonlocal ledger, units
            step_turn, step_extras = turn, extras
            if history:
                step_extras, step_turn = split_turn_for_adapter(
                    [*extras, {'role': 'user', 'content': turn.user_text}, *history])
                self._check_prompt_size(header, step_turn, step_extras)
            res, ledger, units = self._run_bridge_generate(
                session, header, step_turn, step_extras, max_tokens, human_text=human, emit=emit)
            steps.append(res)
            return res

        if notebook_enabled:
            closed_turns = ()
            if session.state is not None:
                closed_turns = tuple(
                    {'superseded_turn_id': tid}
                    for idx in session.state.omega_view.superseded_by
                    if (tid := session.turn_ids_by_source.get(str(session.state.unit_metas[idx].get('source_msg_id') or ''))) is not None
                )
            try:
                _, receipts = run_notebook_assisted_turn(
                    session.notebook, workspace_id=session.workspace_id,
                    before_turn_id=session.turn_ids_by_source.get(source, session.max_ingested_turn_id + 1),
                    closure_edges=closed_turns,
                    run_step_fn=run_step, parse_output_fn=lambda result: parse_assistant_output(result.text, tools))
            except (TypeError, ValueError) as exc:
                raise HttpError(422, 'INVALID_NOTEBOOK_CALL', str(exc)) from exc
        else:
            run_step([])
        return steps, ledger, units, dict(notebook_accessed=bool(receipts),
                                       notebook_injected_chars=sum(r.injected_chars for r in receipts),
                                       notebook_receipts=[asdict(r) for r in receipts])

    def prepare_bridge(self, payload: dict[str, Any], wire_request_bytes: int, request_arrived_ns=None) -> Callable[[], dict[str, Any]]:
        arrived = monotonic_ns() if request_arrived_ns is None else request_arrived_ns
        if not isinstance(payload, dict):
            raise HttpError(400, 'INVALID_REQUEST', 'Request body must be a JSON object')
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
            header = build_fixed_header(system, tools)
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

        def execute(emit=None) -> dict[str, Any]:
            started = perf_counter()
            with self.inference_lock:
                self._check_publication(session, turns_to_sync, arrived)
                session.last_header = header
                steps, ledger, active_units, lookup = self._answer_bridge(
                    session, header, turn_input, extra_messages, max_tokens, human_text, tools, notebook_enabled, emit, source)
                telemetry = _compute_telemetry(
                    'bridge', session_id, steps,
                    structurer_ms=0.0,
                    bridge_compile_ms=0.0,
                    active_units=active_units,
                    delta_turns_synced=0,
                    ledger=ledger,
                    wire_request_bytes=wire_request_bytes,
                    prior_turn_history_chars=0,
                    purpose=str(payload.get('purpose') or ''),
                    started=started,
                )
                res = steps[-1]
                completed = None
                eos = self.adapter.tokenizer.eos_token_id
                stops = set(getattr(self.adapter.tokenizer, 'all_special_ids', ())) | (
                    set(eos) if isinstance(eos, (tuple, list)) else {eos}
                )
                normal_stop = len(res.token_ids) < max_tokens or (bool(res.token_ids) and res.token_ids[-1] in stops)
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
                prologue = ''.join(tool_codec.visible_text_prefix(r.text) for r in steps[:-1])
                if prologue:
                    blocks = event['blocks']
                    if blocks and blocks[0]['type'] == 'text':
                        blocks[0]['text'] = prologue + blocks[0]['text']
                    else:
                        blocks.insert(0, {'type': 'text', 'text': prologue})
                return dict(event, prior_turn_history_chars=0, **lookup)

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
        turns = self._collect_completed_turns(payload)
        _check_dim2_messages(str(raw_system or '') + '\n' + str(workspace_id or session_id), [], turns)
        session = self._get_or_create_session(session_id, workspace_id)

        def execute() -> dict[str, Any]:
            with self.inference_lock:
                if raw_system is not None or raw_tools is not None:
                    base_sys = str(raw_system) if raw_system is not None else _PROBE_SYSTEM_DEFAULT
                    base_tools = list(raw_tools or [])
                    header = build_fixed_header(base_sys, base_tools)
                else:
                    base_sys = session.last_header.system_text if session.last_header is not None else _PROBE_SYSTEM_DEFAULT
                    base_tools = []
                    header = session.last_header or build_fixed_header(base_sys, base_tools)
                headers_to_warm = [header]
                if prewarm_notebook:
                    nb_tools = [t for t in base_tools if not (
                        isinstance(t, dict) and isinstance(t.get('function', t), dict)
                        and t.get('function', t).get('name') == 'query_raw_notebook'
                    )]
                    nb_tools.append(NOTEBOOK_TOOL_SCHEMA)
                    nb_header = build_fixed_header(base_sys, nb_tools)
                    if nb_header.sha256() != header.sha256():
                        headers_to_warm.append(nb_header)
                structurer_ms, compile_ms, synced_ids, already_synced_ids = self._sync_bridge_turns(
                    session, turns, headers_to_warm[0]
                )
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
    def _active_assertions(session):
        state = session.state
        active = [u for u, valid in zip(state.unit_metas, state.omega_view.valid_mask, strict=True) if valid] if state else []
        addressable = list(state.addressable_metas) if state else []
        return dict(active_units=len(active), active_claims=[u['claim_text'] for u in active],
                    active_rendered=[u['rendered_text'] for u in active],
                    addressable_rendered=[u['rendered_text'] for u in addressable])

    def prepare_probe(self, payload: dict[str, Any], wire_request_bytes: int, request_arrived_ns=None) -> Callable[[], dict[str, Any]]:
        arrived = monotonic_ns() if request_arrived_ns is None else request_arrived_ns
        if not isinstance(payload, dict):
            raise HttpError(400, 'INVALID_REQUEST', 'Request body must be a JSON object')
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

        prompt = str(payload.get('prompt') or payload.get('question') or '').strip()
        if not prompt and isinstance(payload.get('messages'), list) and len(payload['messages']) == 1:
            prompt = str(payload['messages'][0].get('content') or '').strip()
        if not prompt:
            raise HttpError(400, 'INVALID_REQUEST', 'prompt or question is required')
        system = str(payload.get('system') or _PROBE_SYSTEM_DEFAULT)
        max_tokens = self._parse_max_tokens(payload, default=256)
        notebook_enabled = payload.get('enable_raw_notebook') is True
        tools = [NOTEBOOK_TOOL_SCHEMA] if notebook_enabled else []
        header = build_fixed_header(system, tools)
        turn_input = SingleTurnInput(user_text=prompt)
        self._check_prompt_size(header, turn_input, [])
        _check_dim2_messages(system + '\n' + session.workspace_id, [{'role': 'user', 'content': prompt}], turns_to_sync)

        def execute() -> dict[str, Any]:
            started = perf_counter()
            with self.inference_lock:
                self._check_publication(session, turns_to_sync, arrived)
                steps, ledger, active_units, lookup = self._answer_bridge(
                    session, header, turn_input, [], max_tokens, prompt, tools, notebook_enabled)
                assertions = self._active_assertions(session)
            telemetry = _compute_telemetry(
                'bridge-probe', session_id, steps,
                structurer_ms=0.0,
                bridge_compile_ms=0.0,
                active_units=active_units,
                delta_turns_synced=0,
                ledger=ledger,
                wire_request_bytes=wire_request_bytes,
                prior_turn_history_chars=0,
                purpose=str(payload.get('purpose') or ''),
                started=started,
            )
            self._record_step_telemetry(
                provider='qwen27b-bridge', session_id=session_id, total_history_messages=1, sent_messages=1,
                delta_turns_synced=0, wire_request_bytes=wire_request_bytes, telemetry=telemetry,
            )
            return {
                'session_id': session_id,
                'answer': steps[-1].text,
                'text': steps[-1].text,
                'prior_turn_history_chars': 0,
                **assertions, **lookup,
                'gate_fired_tokens': sum(r.gate_fired_tokens for r in steps),
                'telemetry': telemetry,
            }

        return execute

    def handle_probe(self, payload: dict[str, Any], wire_request_bytes: int) -> dict[str, Any]:
        return self.prepare_probe(payload, wire_request_bytes)()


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
            if not self._check_auth():
                return
            parsed_url = urlsplit(self.path)
            path = parsed_url.path
            if path == '/health':
                self._send_json(200, runtime.health())
                return
            if path == '/v1/telemetry':
                qs = parse_qs(parsed_url.query)
                try:
                    since = int(qs.get('since', ['0'])[0])
                except ValueError:
                    since = 0
                session_id = str(qs.get('session_id', [''])[0])
                self._send_json(200, runtime.query_telemetry(since=since, session_id=session_id))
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
                    compute_fn = runtime.prepare_standard(payload, wire_bytes)
                    self._stream_sse_compute(compute_fn)
                elif path == '/v1/bridge/stream':
                    with runtime.inference_lock:
                        self._stream_sse_compute(runtime.prepare_bridge(payload, wire_bytes, arrived))
                elif path == '/v1/bridge/ingest':
                    self._stream_json_compute(runtime.prepare_ingest(payload))
                elif path == '/v1/bridge/probe':
                    with runtime.inference_lock:
                        self._stream_json_compute(runtime.prepare_probe(payload, wire_bytes, arrived))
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
    parser = argparse.ArgumentParser(description='Dual-mode HTTP/SSE server for Qwen3.8-27B standard vs. rolling model bridge.')
    parser.add_argument('--model-dir', required=True)
    parser.add_argument('--provider-cal-path', type=Path, default=None)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--cuda-memory-fraction', type=float, default=0.95)
    parser.add_argument('--default-max-tokens', type=int, default=4096)
    parser.add_argument('--max-context-tokens', type=int, default=272000)
    parser.add_argument('--structurer-max-tokens', type=int, default=DEFAULT_STRUCTURER_MAX_TOKENS)
    parser.add_argument('--auth-token', default=None)
    args = parser.parse_args()

    config = BaseAdapterConfig(args.model_dir, cuda_memory_fraction=args.cuda_memory_fraction)
    adapter = QwenRollingAdapter.from_pretrained(config)
    runtime = BridgeServerRuntime(
        adapter,
        calibration_path=args.provider_cal_path,
        default_max_tokens=args.default_max_tokens,
        max_context_tokens=args.max_context_tokens,
        structurer_max_tokens=args.structurer_max_tokens,
        auth_token=args.auth_token,
    )
    server = create_server(runtime, host=args.host, port=args.port)
    print(
        f'[dsh-colab-server] listening on http://{args.host}:{server.server_port} '
        f'(model_type={adapter.model_type}, auth_enabled={bool(runtime.auth_token)})',
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
