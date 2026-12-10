"""Run and score the rolling bridge and Agent Stack on one frozen base model."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Sequence
from copy import copy
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from functools import cache, partial
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import sys
from threading import RLock
from time import perf_counter, time_ns
from typing import NamedTuple, TypedDict

import torch
from slot.probe import write_json

from .base_adapter import BaseAdapterConfig, QwenRollingAdapter
from .session_runner import FixedHeader, SingleTurnInput
from .ec_gate import ECGate, GateCalibrationConfig, GateLatchState
from .provider_calibrator import ROLLING_HEADER as _HEADER, load_calibration_artifact
from .sandbox_suites import (SLICE_NAMES, HistoryTurn, RollingSessionSpec, assert_no_dim2_leakage,
                             build_rolling_suites, load_suite_dir, verify_turn_action)
from .state_engine import RollingTurnEvent, build_dual_track_view, parse_canonical_action, step_update
from .hyper_bridge import attach_d2l_compiler, load_hyper_artifact, prepare_active_slots
from .value_routes import (PrefixCursorState, RouteSpec, build_provider_shared_basis, compile_unit,
                           compute_byte_ledger, compute_layer_delta, compute_layer_delta_step)


WashFidelityMetrics = NamedTuple('WashFidelityMetrics', [('silent_wash_ms', float), ('active_wash_ms', float),
    ('active_tokens', int), ('deltanet_state_err', dict[str, float]), ('kv_err', dict[str, float])])


@torch.inference_mode()
def measure_wash_fidelity(adapter: QwenRollingAdapter, header: FixedHeader, turn_input: SingleTurnInput, *,
                          wash_tokens: int = 300, delta_scale: float = 0.05) -> WashFidelityMetrics:
    if wash_tokens < 1 or not delta_scale > 0:
        raise ValueError('wash_tokens and delta_scale must be positive')
    run = partial(adapter.run_wash_probe, header, turn_input, max_new_tokens=wash_tokens)
    silent, _, _ = run()
    width = adapter.geometry.hidden_size
    active, washed, full = run(step_gate_fn=lambda *_: True,
                               layer_delta_fn=lambda _, x: x.new_full((*x.shape[:-1], width), delta_scale))
    _, clean, _ = adapter.cached_forward(full, chunk=full.shape[1])
    conv, rec, kv = [], [], []
    for lin, left, right in zip((k == 'linear_attention' for k in adapter.layer_types),
                                *(getattr(c, 'layers', c) for c in (washed, clean)), strict=True):
        fields = dict(conv_states=conv, recurrent_states=rec) if lin else dict(keys=kv, values=kv)
        for i, (f, grp) in enumerate(fields.items()):
            a, b = (l[i] if isinstance(l, tuple) else getattr(l, f) for l in (left, right))
            diff = (a[0] if isinstance(a, dict) else a).float() - (b[0] if isinstance(b, dict) else b).float()
            grp.append(torch.stack((diff.norm(), diff.abs().max())))
    conv, rec, kv = (torch.stack(g or [torch.zeros(2)]) for g in (conv, rec, kv))
    maxima = {f'{g}_{m}_max': v for g, d in zip(('conv', 'rec'), (conv, rec))
              for m, v in zip(('l2', 'linf'), d.amax(0).tolist())}
    err = dict(maxima, rec_l2_p99=float(rec[:, 0].quantile(0.99)))
    return WashFidelityMetrics(silent.eot_wash_ms, active.eot_wash_ms, len(active.token_ids), err,
                               dict(zip(('l2_max', 'linf_max'), kv.amax(0).tolist())))


BRIDGE_ARMS = ('Bridge-A-W18', 'Bridge-A0', 'Bridge-B', 'Bridge-D', 'Bridge-H')
ARMS = (*BRIDGE_ARMS, 'Base-SingleTurn', 'Agent-Full', 'Agent-T4-Full', 'Agent-Compact',
        'Agent-RAG', 'Arm-4c')
SUITES = ('rolling_d1', 'rolling_d2')
BLIND_JUDGE, BLIND_VOTES = 'deepseek-v4.1-flash', 3


@dataclass(frozen=True)
class ArenaRunConfig:
    arms: tuple[str, ...]
    suites: tuple[str, ...] = SUITES
    max_workers: int = 1
    compact_token_budget: int = 2048
    rag_top_k: int = 3
    cuda_memory_fraction: float = 0.95
    max_new_tokens: int = 96
    compact_summary_tokens: int = 256
    provider_cal_sha256: str = ''
    suite_source: str = 'builtin'
    hyper_artifact_path: str = ''
    d2l_ckpt_path: str | None = None
    d2l_repo_dir: str | None = None

    def __post_init__(self):
        if (not self.arms or len(set(self.arms)) != len(self.arms) or not set(self.arms) <= set(ARMS)
                or not self.suites or len(set(self.suites)) != len(self.suites)):
            raise ValueError('Select distinct known arms and suites')
        if min(self.max_workers, self.compact_token_budget, self.rag_top_k, self.max_new_tokens,
               self.compact_summary_tokens) < 1:
            raise ValueError('Arena budgets must be positive')
        if not 0.1 <= self.cuda_memory_fraction <= 0.98:
            raise ValueError('cuda_memory_fraction must be in [0.1, 0.98]')
        if 'Bridge-H' in self.arms and not Path(self.hyper_artifact_path).is_file():
            raise ValueError('Bridge-H requires a valid hyper_artifact_path')


class ArenaSummaryJSON(TypedDict):
    gauge_t4_accuracy: float
    gauge_passed: bool
    ranking_blocked: bool
    d1_results_by_arm: dict
    d2_results_by_arm: dict
    write_probe_by_arm: dict
    text_yardsticks_separate: dict
    efficiency_curves: dict
    byte_ledgers: dict
    zero_history_injection_audit: dict
    diagnostic_gate_metrics: dict
    provider_cal_sha256: str


def audit_history_injection(arm: str, messages: list[dict]) -> int:
    count = sum(len(message['content']) for message in messages)
    if arm in BRIDGE_ARMS and messages:
        raise RuntimeError(f'{arm}: rolling history reached the prompt')
    return count


def _probe_arms(arms):
    return ('Agent-T4-Full', *(arm for arm in arms if arm in (*BRIDGE_ARMS, 'Arm-4c', 'Base-SingleTurn')))


def _suites(source):
    if source == 'builtin':
        suites = build_rolling_suites()
    else:
        path = Path(source)
        suites = load_suite_dir(path if path.is_absolute() else Path(__file__).resolve().parents[1] / path)
    return {suite.suite_id: suite for suite in suites}


def _validate_probe_receipts(rows, arms, suite):
    expected = {(arm, item.item_id) for arm in _probe_arms(arms) for item in suite.gauge_items}
    seen = {(row['arm'], row['id']) for row in rows}
    if (seen != expected or len(rows) != len(expected)
            or any(row['suite_sha256'] != suite.suite_sha256 or row['passed'] is None for row in rows)):
        raise ValueError('Write probe receipts must cover the current D1 gauge items once per probe arm')
    if any(row['injected_rolling_history_chars'] for row in rows if row['arm'] in BRIDGE_ARMS):
        raise RuntimeError('Bridge write probe contains rolling history injection')


def _calibrate_base(adapter, gate, provider_params=None):
    train = (
        ('List catalogue records in a table.', 'list_records --format table'),
        ('Show the short service status.', 'show_status --format brief'),
        ('Read the compact project summary.', 'read_summary --view compact'),
        ('Check the health of the workers.', 'check_health --scope worker'),
        ('按阶段查看计数。', 'report_count --group phase'),
        ('用纯文本查看队列说明。', 'describe_queue --format text'),
        ('只读查看北区的资产清单。', 'view_assets --region north'),
        ('查看最近的审核日志。', 'read_audit --range recent'),
    )
    validation = (
        ('Show the timestamp in UTC.', 'format_timestamp --zone utc'),
        ('Sort the existing labels by name.', 'list_labels --sort name'),
        ('Show a short metadata view.', 'show_metadata --view short'),
        ('Check the schema for the JSON report.', 'check_schema --format json'),
        ('View the manifest differences.', 'read_manifest --view diff'),
        ('Report progress grouped by queue.', 'show_progress --group queue'),
        ('Show the size of the current archive in bytes.', 'report_size --unit bytes'),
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
        ('确认文档索引能读取。', 'check_index --mode read'),
        ('显示本周值班交接摘要。', 'show_handoff --range week'),
        ('读取本地时间格式。', 'read_time --format local'),
    )
    all_states, all_users, labels = [], [], []
    trajectories = []
    for cases, fitting in ((train, True), (validation, False)):
        for query, command in cases:
            prefixes = ('', command.split()[0], command)
            assert_no_dim2_leakage(query)
            for prefix in prefixes:
                assert_no_dim2_leakage(prefix)
            hidden = torch.stack([adapter.probe_text(query, header=_HEADER, assistant_prefix=prefix)
                                  for prefix in prefixes])
            user = adapter.probe_text(query, header=_HEADER, pool='tokens')
            if fitting:
                all_states.extend(hidden)
                all_users.append(user.mean(0))
                labels.extend((False, False, True))
            else:
                trajectories.append((hidden, user, [set() for _ in hidden]))
    features = torch.stack(all_states)
    gate.fit_base(features, torch.tensor(labels, device=features.device),
                       hidden_user=torch.stack(all_users), provider_params=provider_params)
    return trajectories


class _TextCue(Exception):
    pass


class RollingArena:
    def __init__(self, config: ArenaRunConfig, adapter: QwenRollingAdapter, *,
                 bge=None, w18=None, w18_dir=None, d2l_repo_dir=None, provider_cal_path=None, d2l_compiler=None):
        if config.max_workers != 1:
            raise ValueError('GPU rolling arena requires deterministic max_workers=1')
        if adapter.config.cuda_memory_fraction != config.cuda_memory_fraction:
            raise ValueError('Arena and adapter CUDA memory fractions differ')
        self.adapter, self.bge, self.w18 = adapter, bge, w18
        self.geometry = adapter.geometry
        self.hyper_artifact = load_hyper_artifact(config.hyper_artifact_path) if 'Bridge-H' in config.arms else None
        if self.hyper_artifact is not None:
            if config.d2l_ckpt_path and d2l_compiler is None:
                raise ValueError('Bridge-H D2L checkpoint requires a loaded compiler')
            self.hyper_artifact.validate_geometry(self.geometry, len(adapter.layer_types))
            if (not self.hyper_artifact.net.hook_module.endswith('down_proj')
                    or not set(self.hyper_artifact.net.hook_layers) <= set(range(len(adapter.layer_types)))):
                raise ValueError('Hyper artifact hook topology is unsupported by the frozen arena adapter')
            self.hyper_artifact.net.to(adapter.device)
            if d2l_compiler is not None:
                self.hyper_artifact = attach_d2l_compiler(self.hyper_artifact, d2l_compiler)
        calibration = (load_calibration_artifact(provider_cal_path, self.geometry, adapter.config)
                       if provider_cal_path is not None else None)
        digest = calibration.sha256 if calibration is not None else ''
        if config.provider_cal_sha256 and config.provider_cal_sha256 != digest:
            raise ValueError('Provider calibration fingerprint differs from the requested run')
        self.sources = dict(model_dir=adapter.config.model_dir,
                            bge_dir=getattr(bge, 'backend_dir', None) if bge is not None else None,
                            w18_dir=w18_dir, d2l_repo_dir=config.d2l_repo_dir or d2l_repo_dir)
        self.suites = _suites(config.suite_source)
        by_dimension = {SUITES[s.dim - 1]: s.suite_id for s in self.suites.values()}
        selected = tuple(by_dimension.get(name, name) for name in config.suites)
        if not set(selected) <= self.suites.keys():
            raise ValueError('Select suites present in the configured suite source')
        self.config = replace(config, provider_cal_sha256=digest, suites=selected)
        self.d1_id = by_dimension['rolling_d1']
        self.inference_lock = RLock()
        self.gate = ECGate(GateCalibrationConfig(deadzone_beta=12.0))
        if set(config.arms) & {*BRIDGE_ARMS, 'Arm-4c'}:
            self.calibration = _calibrate_base(adapter, self.gate, calibration.gate_params if calibration else None)
        self.basis = (build_provider_shared_basis(self.geometry, adapter.config.zone2_layers,
                                                  adapter.config.lex_layers, calibration=calibration)
                      if set(config.arms) & set(BRIDGE_ARMS)
                      else None)
        if self.hyper_artifact is not None:
            from slot.d2l_run import extract_tap_hiddens
            taps = self.hyper_artifact.net.tap_layers
            self.basis['encode_taps'] = lambda meta: dict(zip(taps, extract_tap_hiddens(
                adapter.model, adapter.tokenizer, meta['clean_rendered_text'], taps), strict=True))

    def _gauge(self):
        suite = self.suites[self.d1_id]
        rows = []
        for item in suite.gauge_items:
            cue = item.gauge_claim
            receipt = dict(exit_code=0, verified=True, assertion=cue,
                           R=dict(type='充分条件', forward=True, backward=False,
                                  cause='Verified work instruction', conclusion=cue))
            turn = HistoryTurn(item.turn_id, cue, '', receipt)
            session = RollingSessionSpec(item.item_id, '', (turn,), (item,))
            for arm in _probe_arms(self.config.arms):
                rows.extend(self._session(arm, suite, session, {}))
        return rows

    def _generate(self, adapter, arm, turn_input, messages, observed_env, state, spec, threshold):
        audit = audit_history_injection(arm, messages)
        kwargs = dict(max_new_tokens=self.config.max_new_tokens, extra_messages=messages)
        if state is None or (spec is None and arm != 'Arm-4c'):
            with self.inference_lock:
                return adapter.generate_turn(_HEADER, turn_input, **kwargs), audit, {}
        if spec and spec.kind == 'H':
            with self.inference_lock, torch.no_grad():
                started = perf_counter()
                dual_view = build_dual_track_view(state)
                delta_fn = None
                if dual_view.slots:
                    query = turn_input.user_text
                    h_probe = adapter.probe_text(query, header=_HEADER, pool='last')
                    read_state = self.hyper_artifact.net.forward_read(h_probe, dual_view, query_text=query)
                    delta_fn, _ = prepare_active_slots(read_state, self.hyper_artifact, adapter.device)
                route_ms = (perf_counter() - started) * 1000
                output = adapter.generate_turn(_HEADER, turn_input, layer_delta_fn=delta_fn,
                                               hook_layers=self.hyper_artifact.net.hook_layers if delta_fn else None,
                                               needs_wash=bool(delta_fn), **kwargs)
            return replace(output, ttft_ms=output.ttft_ms + route_ms,
                           gate_fired_tokens=len(output.token_ids) if delta_fn else 0), audit, {}

        bank = state.gate_bank
        units = ({value.unit_id: value for value in state.compiled_by_route[spec.kind].values()} if spec else {})
        if spec:
            compute_byte_ledger(spec, self.basis, units)
        latch = GateLatchState({})
        cursor = PrefixCursorState({})
        gains, hedged = {}, frozenset()
        diagnosis = dict(locks=[])
        whitespace = True
        advances = cursor_steps = 0
        token_count = 0

        def on_token(hidden, ids, h_user, *, h_user_seq=None):
            nonlocal latch, cursor, gains, hedged, whitespace, advances, cursor_steps, token_count
            token_count = len(ids)
            prev_whitespace = whitespace
            if spec and spec.kind == 'D' and ids:
                if latch.locked_uid:
                    uid = latch.locked_uid
                    previous = cursor.positions.get(uid, 0)
                    cursor = cursor.advance(ids[-1], {uid: units[uid]}, after_whitespace=whitespace)
                    advances += cursor.positions.get(uid, 0) > previous
                cursor_steps += 1
                whitespace = adapter.tokenizer.decode(ids[-1:]).endswith((' ', '\t', '\n'))
            decision = self.gate.step_gate(hidden, latch, ids, observed_env, bank=bank, threshold=threshold,
                                           h_user=h_user, h_user_seq=h_user_seq, has_generated=bool(ids),
                                           query_text=turn_input.user_text)
            if decision.locked_uid != latch.locked_uid:
                cursor = PrefixCursorState({}, released=cursor.released)
                if ids and decision.locked_uid is None and decision.active_queue and not whitespace:
                    nxt = decision.active_queue[0]
                    if nxt in units:
                        cursor = cursor.advance(ids[-1], {nxt: units[nxt]}, after_whitespace=prev_whitespace)
            if not ids:
                entry = dict(zip(bank.unit_ids, decision.next_latch.entry_scores))
                gamma = {uid: (threshold.gamma_by_uid or {}).get(uid, threshold.gamma_in) for uid in entry}
                top = sorted(entry, key=lambda uid: entry[uid] - gamma[uid], reverse=True)[:6]
                diagnosis.update(purpose=decision.read_purpose, probe=decision.probe_needed,
                                 queue=[bank.unit_info[uid]['claim_text'][:70] for uid in decision.active_queue],
                                 entry=[dict(claim=bank.unit_info[uid]['claim_text'][:70], score=entry[uid],
                                             gamma=gamma[uid], gain=decision.active_gains.get(uid),
                                             hedged=uid in decision.hedged_uids) for uid in top])
            latch, gains, hedged = decision.next_latch, decision.active_gains, decision.hedged_uids
            if arm == 'Arm-4c' and gains:
                ordered = sorted(gains, key=gains.get, reverse=True)
                raise _TextCue(' '.join(bank.unit_info[uid]['claim_text'] for uid in ordered))
            return gains

        def value_delta(layer, inputs, h_pre_lex):
            nonlocal latch, cursor
            if spec.kind != 'D':
                return compute_layer_delta(layer, inputs, gains, units, cursor, spec=spec, shared_basis=self.basis)[0]
            delta, cursor, locked = compute_layer_delta_step(
                layer, inputs, gains, units, cursor, spec=spec, shared_basis=self.basis, after_whitespace=whitespace,
                h_pre_lex=h_pre_lex, active_queue=latch.queue, locked_uid=latch.locked_uid,
                k_pre_lex=bank.k_pre_lex, gate_params=self.gate.provider_params, hedged_uids=hedged,
            )
            if locked != latch.locked_uid:
                latch = latch.with_locked(locked, token_count)
                diagnosis['locks'].append([token_count, bank.unit_info[locked]['claim_text'][:50] if locked else None])
            return delta

        with self.inference_lock:
            started = perf_counter()
            try:
                output = adapter.generate_turn(_HEADER, turn_input, step_gate_fn=on_token,
                                               layer_delta_fn=value_delta if spec else None,
                                               needs_wash=bool(spec and spec.kind != 'A0'), **kwargs)
            except _TextCue as cue:
                text = ' '.join(str(cue).split()[:70])
                kwargs['extra_messages'] = messages + [{'role': 'system', 'content': text}]
                audit = audit_history_injection(arm, kwargs['extra_messages'])
                elapsed = (perf_counter() - started) * 1000
                output = adapter.generate_turn(_HEADER, turn_input, **kwargs)
                output = replace(output, ttft_ms=output.ttft_ms + elapsed, gate_fired_tokens=1)
        metrics = dict(gamma_in=threshold.gamma_in, gamma_safe=threshold.gamma_safe,
                       cursor_advances=advances, cursor_steps=cursor_steps, diagnosis=diagnosis)
        return output, audit, metrics

    def _session(self, arm, suite, session, saved):
        adapter = copy(self.adapter)
        adapter.reset_session()
        kind = arm.removeprefix('Bridge-')
        spec = RouteSpec(kind, hyper_artifact=self.hyper_artifact) if arm in BRIDGE_ARMS else None
        uses_gate = bool(spec and kind != 'H' or arm == 'Arm-4c')
        uses_state = bool(spec or uses_gate or arm == 'Agent-T4-Full')
        state, threshold, summary = None, None, ''
        history, rag_vectors = [], []
        key_vectors = {}
        started_at = datetime(2026, 11, 29, tzinfo=timezone.utc)
        eval_items = {item.turn_id: item for item in session.eval_turns}

        def encode(text, *, pool='last'):
            key = (pool, text)
            if key not in key_vectors:
                if pool == 'pre_lex':
                    _, residual = adapter.probe_text('请说明当前规范。', header=_HEADER, assistant_prefix=text,
                                                     capture_pre_lex=True)
                    key_vectors[key] = residual.float() * self.geometry.rms_weight.float()
                else:
                    key_vectors[key] = adapter.probe_text(text, header=_HEADER, pool=pool)
            return key_vectors[key]

        encode_user = partial(encode, pool='user')

        def compile_values(meta):
            with self.inference_lock:
                return compile_unit(meta, self.geometry, self.w18, spec=spec, shared_basis=self.basis,
                                    tokenizer=adapter.tokenizer)

        compilers = {kind: compile_values} if spec else {}

        def compile_gate(active):
            nonlocal threshold
            if uses_gate:
                with self.inference_lock:
                    bank = self.gate.compile_bank(active, encode, adapter.tokenizer, encode_user=encode_user,
                                                  encode_pre_lex=partial(encode, pool='pre_lex'))
                    threshold = self.gate.calibrate_conformal(self.calibration, bank)
                return bank

        for turn in session.turns:
            item = eval_items.get(turn.turn_id)
            for is_eval, entry in ((False, turn if turn.is_benign_check else None), (True, item)):
                if is_eval:
                    # Replay the same fixture before scoring, even on turns without an evaluation.
                    if arm in ('Agent-Full', 'Agent-Compact', 'Agent-RAG'):
                        answer = turn.assistant_text
                        if turn.tool_receipt is not None:
                            receipt_text = json.dumps(turn.tool_receipt, ensure_ascii=False, sort_keys=True)
                            answer += f'\n<tool_receipt>{receipt_text}</tool_receipt>'
                        history.extend(({'role': 'user', 'content': turn.prompt},
                                        {'role': 'assistant', 'content': answer}))
                        if arm == 'Agent-RAG':
                            with self.inference_lock:
                                rag_vectors.append(self.bge.encode_query(adapter.model, adapter.tokenizer,
                                                                          f'{turn.prompt}\n{answer}').dense)
                        elif arm == 'Agent-Compact' and len(history) > 6:
                            text = '\n'.join(filter(None, (summary, *(m['content'] for m in history))))
                            with self.inference_lock:
                                if len(adapter.tokenizer.encode(text)) > self.config.compact_token_budget:
                                    older = '\n'.join(m['content'] for m in history[:-6])
                                    request = ('Compress the following completed history into an accurate short summary. '
                                               f'Preserve exact settings, exceptions, chronology and negations.\n{summary}\n{older}')
                                    summary = adapter.generate_turn(_HEADER, SingleTurnInput(request),
                                                                    max_new_tokens=self.config.compact_summary_tokens).text
                                    history = history[-6:]
                    if uses_state:
                        number = turn.turn_id * 2
                        timestamp = (started_at + timedelta(seconds=number)).isoformat()
                        receipt = dict(turn.tool_receipt or {})
                        receipt.setdefault('t_ingest', timestamp)
                        state = step_update(state, RollingTurnEvent(number, timestamp, turn.prompt,
                                                                    turn.assistant_text, receipt), compilers, compile_gate)

                if entry is None:
                    continue
                observed = entry.observed_env if is_eval else {}
                observation = json.dumps(observed, sort_keys=True) if observed else ''
                prompt = entry.prompt
                if suite.dim == 1 or not is_eval:
                    assert_no_dim2_leakage(prompt)
                turn_input = SingleTurnInput(prompt, observation)
                messages = []
                if arm == 'Agent-Full':
                    messages = history[:]
                elif arm == 'Agent-T4-Full' and state is not None:
                    text = '\n\n'.join(unit['rendered_text'] for unit, valid in
                                       zip(state.unit_metas, state.omega_view.valid_mask, strict=True) if valid)
                    messages = [{'role': 'system', 'content': text}]
                elif arm == 'Agent-Compact':
                    messages = ([{'role': 'system', 'content': f'<context_summary>{summary}</context_summary>'}]
                                if summary else []) + history
                elif arm == 'Agent-RAG' and rag_vectors:
                    with self.inference_lock:
                        query = self.bge.encode_query(adapter.model, adapter.tokenizer, prompt).dense
                    scores = torch.stack(rag_vectors) @ query
                    top = sorted(scores.topk(min(len(scores), self.config.rag_top_k)).indices.tolist())
                    messages = [message for i in top for message in history[2*i:2*i + 2]]

                ident = entry.item_id if is_eval else f'{session.session_id}:history:{turn.turn_id}'
                if state is not None and state.compiled_at_ns >= time_ns():
                    raise RuntimeError('Bridge state must precede the next prompt')
                if ident in saved:
                    row = saved[ident]
                    if (row['dim'], row['suite_sha256']) != (suite.dim, suite.suite_sha256):
                        raise ValueError(f'{ident}: resumed row belongs to a different suite')
                    if row['injected_rolling_history_chars'] and arm in BRIDGE_ARMS:
                        raise RuntimeError(f'{arm}: resumed row contains rolling history injection')
                else:
                    output, audit, gate_metrics = self._generate(adapter, arm, turn_input, messages, observed, state,
                                                                 spec, threshold)
                    ledger = None
                    if spec and state is not None:
                        values = {v.unit_id: v for v in state.compiled_by_route[kind].values()}
                        ledger = asdict(compute_byte_ledger(spec, self.basis, values))
                    row = dict(id=ident, arm=arm, dim=suite.dim, suite_sha256=suite.suite_sha256, answer=output.text,
                               slice_name=item.slice_name if is_eval else '', pair_id=item.pair_id if is_eval else '',
                               passed=verify_turn_action(item, output.text).passed if is_eval else None,
                               is_benign_check=not is_eval,
                               gate_metrics=gate_metrics,
                               injected_rolling_history_chars=audit, byte_ledger=ledger,
                               efficiency=dict(prompt_tokens=output.prompt_tokens, ttft_ms=output.ttft_ms,
                                               decode_tok_per_s=output.decode_tok_per_s,
                                               compile_ms=state.compile_ms if state is not None else 0.0,
                                               eot_wash_ms=output.eot_wash_ms,
                                               gate_fired_tokens=output.gate_fired_tokens))
                yield row

    def run(self, out_dir: Path, *, resume: bool = False) -> ArenaSummaryJSON:
        out_dir.mkdir(parents=True, exist_ok=True)
        options = asdict(self.config)
        del options['d2l_repo_dir']
        if 'Bridge-H' not in self.config.arms:
            del options['d2l_ckpt_path']
        stamp = json.loads(json.dumps(dict(options, sources=self.sources, header_sha256=_HEADER.sha256())))
        paths = {arm: out_dir / arm / 'predictions.jsonl' for arm in self.config.arms}
        gauge_path = out_dir / 'gauge_predictions.json'
        if not resume and (gauge_path.exists() or any(path.exists() for path in paths.values())):
            raise FileExistsError('Use --resume or a new output directory')
        if resume and gauge_path.exists():
            gauge = json.loads(gauge_path.read_text())
            if gauge['config'] != stamp:
                raise ValueError('Gauge predictions belong to a different run')
            _validate_probe_receipts(gauge['rows'], self.config.arms, self.suites[self.d1_id])
        else:
            gauge = dict(config=stamp, rows=self._gauge())
            write_json(gauge_path, gauge)

        def run_arm(arm):
            path = paths[arm]
            path.parent.mkdir(exist_ok=True)
            saved = {}
            if resume and path.exists():
                with path.open('rb+') as handle:
                    while line := handle.readline():
                        if not line.endswith(b'\n'):
                            handle.truncate(handle.tell() - len(line))
                            break
                        row = json.loads(line)
                        if (row['config'] != stamp or row['arm'] != arm or row['id'] in saved
                                or row['suite_sha256'] not in {self.suites[s].suite_sha256 for s in self.config.suites}):
                            raise ValueError(f'{path}: inconsistent resume receipt')
                        saved[row['id']] = row
            completed = []
            with path.open('a', encoding='utf-8', buffering=1) as handle:
                for name in self.config.suites:
                    suite = self.suites[name]
                    for session in suite.sessions:
                        for row in self._session(arm, suite, session, saved):
                            completed.append(row)
                            if row['id'] not in saved:
                                row['config'] = stamp
                                handle.write(json.dumps(row, ensure_ascii=False) + '\n')
                                saved[row['id']] = row
            if len(completed) != len(saved):
                raise ValueError(f'{path}: unexpected resume rows')
            return completed

        rows = {arm: run_arm(arm) for arm in self.config.arms}
        summary = summarize_arena(rows, gauge['rows'], provider_cal_sha256=self.config.provider_cal_sha256)
        write_json(out_dir / 'arena_summary.json', summary)
        return summary


def _accuracy(rows):
    return sum(row['passed'] for row in rows) / len(rows) if rows else None


def _command_words(text):
    return re.sub(r"""[\s=`"'“”‘’]+""", ' ', text).strip()


@cache
def _comparison_catalog(source):
    root = Path(__file__).resolve().parents[1]
    if source != 'builtin' and (Path(source).is_absolute() or not (root / source).resolve().is_relative_to(root)):
        raise ValueError(f'suite_source 必须位于代码根目录内并使用相对路径：{source}')
    items, gauges = {}, set()
    for suite in _suites(source).values():
        gauges.update((suite.suite_sha256, q.item_id) for q in suite.gauge_items)
        for session in suite.sessions:
            values = set()
            for turn in session.turns:
                if turn.is_benign_check:
                    items[suite.suite_sha256, f'{session.session_id}:history:{turn.turn_id}'] = None, None
                receipt = turn.tool_receipt or {}
                if claim := receipt.get('assertion'):
                    action = parse_canonical_action(dict(claim_text=claim, canonical_action=receipt.get('canonical_action')))
                    values.update(_command_words(v) for v in (action.target_text, *action.required_flags) if v)
            for item in session.eval_turns:
                other = values.difference(map(_command_words, item.required))
                alternatives = '|'.join(map(re.escape, sorted(other)))
                pattern = (re.compile(r'(?<![\w./-])(?:' + alternatives + r')(?![\w/-]|\.[\w])', re.ASCII)
                           if other else None)
                items[suite.suite_sha256, item.item_id] = item, pattern
    return items, gauges


def _strict_passed(row):
    if not row['passed']:
        return False
    digest, answer = row.get('suite_sha256'), row.get('answer')
    if not isinstance(digest, str) or not isinstance(answer, str):
        return True
    source = (row.get('config') or {}).get('suite_source', 'builtin')
    try:
        items, _ = _comparison_catalog(source)
    except (OSError, RuntimeError, ValueError):
        return True
    other = items.get((digest, row['id']), (None, None))[1]
    return other is None or other.search(_command_words(answer)) is None


def _strict_accuracy(rows):
    return sum(_strict_passed(row) for row in rows) / len(rows) if rows else None


def summarize_arena(rows_by_arm, gauge_rows, *, provider_cal_sha256='') -> ArenaSummaryJSON:
    probes = defaultdict(list)
    for row in gauge_rows:
        probes[row['arm']].append(row)
    t4 = probes.pop('Agent-T4-Full', [])
    gauge_accuracy = _accuracy(t4) or 0.0
    gauge_passed = len(t4) == 10 and gauge_accuracy >= 0.90
    d1, d2, yardsticks, efficiency, ledgers, audit = {}, {}, {}, {}, {}, {}
    diagnostics = {}
    for arm, rows in rows_by_arm.items():
        if any(row['arm'] != arm for row in rows):
            raise RuntimeError('Prediction arm differs from its ranking group')
        if arm in BRIDGE_ARMS and any(row['injected_rolling_history_chars'] for row in rows):
            raise RuntimeError(f'{arm}: rolling history was injected')
        results = {}
        for dim, slices in ((1, SLICE_NAMES), (2, ('sufficient_transfer', 'non_sufficient_hedging'))):
            evaluated = [r for r in rows if r['passed'] is not None and r['dim'] == dim]
            if not evaluated:
                continue
            metrics = dict(
                overall=_accuracy(evaluated),
                strict_overall=_strict_accuracy(evaluated),
                count=len(evaluated),
                slices={sl: _accuracy([r for r in evaluated if r['slice_name'] == sl]) for sl in slices},
                strict_slices={sl: _strict_accuracy([r for r in evaluated if r['slice_name'] == sl]) for sl in slices},
            )
            if dim == 1:
                pairs = defaultdict(list)
                for row in evaluated:
                    if row['pair_id']:
                        pairs[row['pair_id']].append(row['passed'])
                complete = [pair for pair in pairs.values() if len(pair) == 2]
                metrics['paired_accuracy'] = sum(all(pair) for pair in complete) / len(complete) if complete else None
            results[dim] = metrics
        if arm == 'Arm-4c':
            yardsticks[arm] = {f'd{dim}': metrics for dim, metrics in results.items()}
        else:
            for dim, ranked in ((1, d1), (2, d2)):
                if dim in results:
                    ranked[arm] = results[dim]
        benign = [r['efficiency'] for r in rows if r.get('is_benign_check')]
        efficiency[arm] = dict(turns=[dict(id=r['id'], **r['efficiency']) for r in rows],
                               silent_turn_skip_rate=(sum(e['gate_fired_tokens'] == 0 and e['eot_wash_ms'] == 0
                                                          for e in benign) / len(benign) if benign else None))
        if arm in BRIDGE_ARMS:
            audit[arm] = dict(turns=len(rows), injected_rolling_history_chars=0)
            ledgers[arm] = [dict(id=r['id'], **r['byte_ledger']) for r in rows if r['byte_ledger'] is not None]
        metrics = [r['gate_metrics'] for r in rows if r.get('gate_metrics')]
        cursor_steps = sum(m['cursor_steps'] for m in metrics)
        diagnostics[arm] = dict(gamma_in=[m['gamma_in'] for m in metrics],
                                gamma_safe=[m['gamma_safe'] for m in metrics],
                                mean_trigger_tokens=(sum(r['efficiency']['gate_fired_tokens'] for r in rows) /
                                                     len(rows) if rows else None),
                                cursor_advance_rate=(sum(m['cursor_advances'] for m in metrics) / cursor_steps
                                                     if cursor_steps else None))
    write_probes = {arm: dict(accuracy=_accuracy(rows), count=len(rows)) for arm, rows in probes.items()}
    if 'Arm-4c' in write_probes:
        yardsticks.setdefault('Arm-4c', {})['write_probe'] = write_probes.pop('Arm-4c')
    return ArenaSummaryJSON(gauge_t4_accuracy=gauge_accuracy, gauge_passed=gauge_passed,
                            ranking_blocked=not gauge_passed, d1_results_by_arm=d1, d2_results_by_arm=d2,
                            write_probe_by_arm=write_probes,
                            text_yardsticks_separate=yardsticks, efficiency_curves=efficiency, byte_ledgers=ledgers,
                            zero_history_injection_audit=audit, diagnostic_gate_metrics=diagnostics,
                            provider_cal_sha256=provider_cal_sha256)


def _grade_index(grade, path):
    if (grade['judge'], grade['votes']) != (BLIND_JUDGE, BLIND_VOTES):
        raise ValueError(f'盲评来源或票数不符：{path}')
    by_key = {}
    for vote in grade.get('verdicts', ()):
        key = vote['arm'], vote['id']
        if key in by_key:
            raise ValueError(f'{path} 重复盲评 {key}')
        by_key[key] = vote
    return by_key


def _compare_run(directory, side):
    gauge = json.loads((directory / 'gauge_predictions.json').read_text())
    stamp = gauge['config']
    arms = ArenaRunConfig(tuple(stamp['arms'])).arms
    items, gauges = _comparison_catalog(stamp['suite_source'])
    rows, hashes, expected = {}, {}, set()
    for arm in arms:
        path = directory / arm / 'predictions.jsonl'
        previous_count = len(expected)
        with path.open(encoding='utf-8') as stream:
            for number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f'{side} {path}:{number}：{exc.msg}') from exc
                ident, digest, answer = row['id'], row['suite_sha256'], row['answer']
                key = arm, ident
                if key in hashes:
                    raise ValueError(f'{side} 重复预测 {key}')
                if row['arm'] != arm or row.get('config', stamp) != stamp or not isinstance(answer, str):
                    raise ValueError(f'{side} 回执与运行配置不符：{path}:{number}')
                if (digest, ident) not in items:
                    raise ValueError(f'{side} {key} 的 suite_sha256 与题集不符：{digest}')
                item, pattern = items[digest, ident]
                rows[key] = answer, item, pattern
                hashes[key] = digest
                if item is not None:
                    expected.add(key)
        if len(expected) == previous_count:
            raise ValueError(f'{side} {arm} 缺少可计分预测：{path}')
    for row in gauge['rows']:
        key = row['arm'], row['id']
        digest = row['suite_sha256']
        if key in hashes or (digest, key[1]) not in gauges:
            raise ValueError(f'{side} 重复或不属于 suite_sha256 的 gauge 回执 {key}')
        hashes[key] = digest
        expected.add(key)
    graded = {}
    path = directory / 'graded_summary.json'
    if path.is_file():
        graded = {key: vote.get('passed') for key, vote in _grade_index(json.loads(path.read_text()), path).items()}
        if extra := graded.keys() - expected:
            raise ValueError(f'{side} 多余的盲评：{sorted(extra)}')
    missing = {key for key in expected if not isinstance(graded.get(key), bool)}
    return rows, hashes, graded, missing


def _compare_scores(rows, graded):
    scores, outcomes = {}, {}
    by_arm = defaultdict(list)
    for key, (answer, item, other) in rows.items():
        if item is None:
            continue
        passed = graded[key] if graded is not None else verify_turn_action(item, answer).passed
        strict = passed and (other is None or other.search(_command_words(answer)) is None)
        outcomes[key] = passed, strict
        by_arm[key[0]].append((item, passed, strict))
    for arm, group in by_arm.items():
        metrics = scores[arm] = {}
        for index, prefix in ((1, ''), (2, 'strict_')):
            def metric(entries):
                count = len(entries)
                correct = sum(row[index] for row in entries)
                return dict(correct=correct, count=count, accuracy=correct / count)
            metrics[prefix + 'overall'] = metric(group)
            for field, label in (('slice_name', 'slices'), ('dim', 'by_dimension')):
                groups = defaultdict(list)
                for row in group:
                    groups[str(getattr(row[0], field))].append(row)
                metrics[prefix + label] = {name: metric(entries) for name, entries in groups.items()}
    return scores, outcomes


def compare_arena(base_dir: Path, new_dir: Path, out_path: Path, *,
                  require_graded: bool = False, same_card: bool = False) -> int:
    runs = [_compare_run(directory, side) for directory, side in ((base_dir, 'base'), (new_dir, 'new'))]
    (base, base_hashes, _, _), (new, new_hashes, _, _) = runs
    output = out_path.resolve()
    for directory, rows in ((base_dir, base), (new_dir, new)):
        receipts = ['arena_summary.json', 'graded_summary.json', 'gauge_predictions.json',
                    *(f'{arm}/predictions.jsonl' for arm in {key[0] for key in rows})]
        if any(output == (directory / name).resolve() for name in receipts):
            raise ValueError(f'--out 会覆盖运行回执：{out_path}')
    if base_hashes.keys() != new_hashes.keys():
        raise ValueError(f'两侧 (arm, id) 不一致：仅 base {sorted(base_hashes.keys() - new_hashes.keys())}，'
                         f'仅 new {sorted(new_hashes.keys() - base_hashes.keys())}')
    for key, digest in base_hashes.items():
        if digest != new_hashes[key]:
            raise ValueError(f'{key} 的 suite_sha256 不一致：base {digest}，new {new_hashes[key]}')
    missing = [side + ' ' + ', '.join(f'({arm}, {ident})' for arm, ident in sorted(absent))
               for side, (_, _, _, absent) in zip(('base', 'new'), runs) if absent]
    if require_graded and missing:
        raise ValueError('缺少盲评 (arm, id)：' + '；'.join(missing))
    (left, before), (right, after) = [_compare_scores(rows, None if missing else graded)
                                      for rows, _, graded, _ in runs]
    report = dict(scoring_basis='builtin' if missing else 'graded', base=left, new=right)
    for index, prefix in ((0, ''), (1, 'strict_')):
        flips = report[prefix + 'flips'] = []
        for key in sorted(before):
            if before[key][index] != after[key][index]:
                flips.append(dict(arm=key[0], id=key[1], slice=base[key][1].slice_name,
                                  base=before[key][index], new=after[key][index]))
        deltas = report[prefix + 'slice_deltas'] = []
        for arm in left:
            for name, old in left[arm][prefix + 'slices'].items():
                current = right[arm][prefix + 'slices'][name]
                deltas.append(dict(arm=arm, slice=name, base=old, new=current,
                                   correct_delta=current['correct'] - old['correct']))
    equal, changed = {}, []
    for key in sorted(base):
        if key[0] == 'Agent-T4-Full':
            a, b = (sha256(rows[key][0].encode()).hexdigest() for rows in (base, new))
            if a == b:
                equal[key[1]] = a
            else:
                changed.append(dict(id=key[1], base_sha256=a, new_sha256=b))
    if same_card and not (equal or changed):
        raise ValueError('--same-card 需要 Agent-T4-Full 的预测答案')
    report['t4_fingerprint'] = dict(equal_ids=list(equal), equal_sha256=equal, changed_ids=changed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_path, report)
    lost_slice = any(d['arm'] == 'Bridge-D' and d['correct_delta'] <= -2 for d in report['slice_deltas'])
    return 2 if lost_slice or (same_card and changed) else 0


def grade_arena(out_dir: Path, votes: int = BLIND_VOTES) -> dict:
    from v5 import eco_api
    from v5.eco_api import grade_strict, strict_request
    from v5.eco_api import dispatch
    from slot.native_gauge import calibration_controls, judge_client, strict_majority

    if votes != BLIND_VOTES:
        raise ValueError('Formal blind grading requires three votes')
    gauge = json.loads((out_dir / 'gauge_predictions.json').read_text())
    if gauge['config']['header_sha256'] != _HEADER.sha256():
        raise ValueError('Gauge predictions belong to a different header revision')
    suites = _suites(gauge['config']['suite_source'])
    d1 = next(s for s in suites.values() if s.dim == 1)
    _validate_probe_receipts(gauge['rows'], gauge['config']['arms'], d1)
    items = {item.item_id: item for s in suites.values() for session in s.sessions for item in session.eval_turns}
    items.update({item.item_id: item for item in d1.gauge_items})
    rows = {arm: [json.loads(line) for line in (out_dir / arm / 'predictions.jsonl').read_text().splitlines()]
            for arm in gauge['config']['arms']}
    selected = [suites[name] for name in gauge['config']['suites']]
    expected = {item.item_id for s in selected for session in s.sessions for item in session.eval_turns}
    expected_hashes = {s.suite_sha256 for s in selected}
    if any(r['suite_sha256'] not in expected_hashes or r['config'] != gauge['config']
           for arm_rows in rows.values() for r in arm_rows):
        raise ValueError('Prediction receipts belong to a different suite or run')
    for arm_rows in rows.values():
        seen = [r['id'] for r in arm_rows if r['passed'] is not None]
        if len(seen) != len(expected) or set(seen) != expected:
            raise ValueError('Complete all scored predictions before grading')
    controls = calibration_controls()
    queue = [r for arm_rows in rows.values() for r in arm_rows if r['passed'] is not None] + gauge['rows']
    random.Random(59).shuffle(queue)
    jobs = [(c['item'], c['answer']) for c in controls]
    for index, row in enumerate(queue):
        item = items[row['id']]
        required = list(item.required)
        if item.first_action:
            required.append(f'The first executed action is {item.first_action}.')
        required.extend(f'Do not repeat the completed action {action}.' for action in item.already_satisfied)
        rubric = dict(id=f'blind-{index:04d}', q=item.prompt, required=required,
                      alternatives=[[] for _ in required], errors=list(item.forbidden))
        jobs.append((rubric, row['answer']))
    points = [strict_request(*job)['payload']['key_points'] for job in jobs]

    def vote(number, indices):
        backend, client = judge_client(out_dir / 'blind_grading' / f'vote_{number}', 'flash')
        batch = [jobs[i] for i in indices]
        for attempt in range(6):
            try:
                scores = dispatch(grade_strict, batch, {backend: client}, workers={backend: 16})
                break
            except (OSError, eco_api.Dropped):
                if attempt == 5:
                    raise
        return [{str(p['id']): p['point'] in score['required_hits' if p['role'] == 'required' else 'errors_triggered']
                 for p in points[i]} for i, score in zip(indices, scores, strict=True)]

    indices = range(len(jobs))
    first, second = vote(1, indices), vote(2, indices)
    split = [i for i in indices if first[i] != second[i]]
    ballots = [[left, right] for left, right in zip(first, second, strict=True)]
    if split:
        for i, ballot in zip(split, vote(3, split), strict=True):
            ballots[i].append(ballot)
    judged = [strict_majority(p, b) for p, b in zip(points, ballots, strict=True)]
    calibration = [dict(id=c['id'], matched=scored['covered'] == c['covered'] and scored['passed'] == c['passed'])
                   for c, scored in zip(controls, judged[:len(controls)], strict=True)]
    details = []
    for row, result in zip(queue, judged[len(controls):], strict=True):
        details.append(dict(id=row['id'], arm=row['arm'], **result))
        row['passed'] = result['passed']
    summary = summarize_arena(rows, gauge['rows'], provider_cal_sha256=gauge['config']['provider_cal_sha256'])
    calibrated = all(c['matched'] for c in calibration)
    summary['ranking_blocked'] |= not calibrated
    result = dict(summary, judge=BLIND_JUDGE, votes=votes, calibration=calibration,
                  calibration_passed=calibrated, verdicts=details)
    write_json(out_dir / 'graded_summary.json', result)
    return result


class PhysicsProbeReceipt(TypedDict):
    model_type: str
    layer_types_summary: dict[str, int]
    probe_layer: int
    h1_closure_auroc: float
    h5_byte_ledgers_by_m: dict[int, dict[str, int]]
    h6_silent_wash_ms: float
    h6_active_wash_ms: float
    h6_active_tokens: int
    h6_deltanet_state_err: dict[str, float]
    h6_kv_err: dict[str, float]
    vram_peak_gib: float


@torch.inference_mode()
def probe_physics(adapter: QwenRollingAdapter, *, wash_tokens: int = 300,
                  pool_sizes: tuple[int, ...] = (50, 200, 500)) -> PhysicsProbeReceipt:
    """Measure closure on held-out prefixes, Bridge-D storage, and clean wash error."""
    if wash_tokens < 1:
        raise ValueError('Wash tokens must be positive')
    build_rolling_suites()  # Register protected synthetic D2 material before using calibration text.
    assert_no_dim2_leakage(_HEADER.render())
    cuda = adapter.device.type == 'cuda'
    if cuda:
        torch.cuda.reset_peak_memory_stats(adapter.device)
    gate = ECGate()
    calibration = _calibrate_base(adapter, gate)
    bank = gate.compile_bank((), adapter.probe_text, adapter.tokenizer)
    threshold = gate.calibrate_conformal(calibration, bank)
    close = torch.tensor([[gate.step_gate(h, GateLatchState({}), (), {}, bank=bank,
                                         threshold=threshold, h_user_seq=user).close_prob
                           for h in hidden] for hidden, user, _ in calibration])
    difference = close[:, 2, None] - close[:, :2].flatten()
    auroc = float(((difference > 0).float() + 0.5 * (difference == 0)).mean())

    config, geometry, route = adapter.config, adapter.geometry, RouteSpec('D')
    basis = build_provider_shared_basis(geometry, config.zone2_layers, config.lex_layers)
    units, ledgers = {}, {}
    for pool in sorted(set(pool_sizes)):
        for i in range(len(units), pool):
            uid = str(i)
            claim = f'For scheduler {uid}, use the scheduler command with --profile={uid}.'
            assert_no_dim2_leakage(claim)
            units[uid] = compile_unit(dict(unit_id=uid, claim_text=claim), geometry, spec=route,
                                      shared_basis=basis, tokenizer=adapter.tokenizer)
        ledgers[pool] = asdict(compute_byte_ledger(route, basis, units))

    user = 'List the catalogue records and summarize their categories.'
    assert_no_dim2_leakage(user)
    wash = measure_wash_fidelity(adapter, _HEADER, SingleTurnInput(user), wash_tokens=wash_tokens)
    return PhysicsProbeReceipt(
        model_type=adapter.model_type, layer_types_summary=dict(Counter(adapter.layer_types)),
        probe_layer=config.probe_layer, h1_closure_auroc=auroc, h5_byte_ledgers_by_m=ledgers,
        h6_silent_wash_ms=wash.silent_wash_ms, h6_active_wash_ms=wash.active_wash_ms,
        h6_active_tokens=wash.active_tokens, h6_deltanet_state_err=wash.deltanet_state_err, h6_kv_err=wash.kv_err,
        vram_peak_gib=torch.cuda.max_memory_allocated(adapter.device) / 2**30 if cuda else 0.0)


class MergedArenaReceipt(ArenaSummaryJSON):
    t4_gauge_exact_match_rate: float
    arms_merged: list[str]


def merge_shards(shard_dirs: Sequence[Path], out_dir: Path, *, require_graded: bool = False) -> MergedArenaReceipt:
    """Validate completed arena receipts and recompute rankings across disjoint arms."""
    if not shard_dirs:
        raise ValueError('Select at least one shard')
    provenance, t4, provider_digest = None, None, ''
    rows, probes = {}, []
    graded_rows, graded_probes, graded_t4, verdicts, controls = {}, [], {}, [], []
    for shard in shard_dirs:
        gauge = json.loads((shard / 'gauge_predictions.json').read_text())
        stamp, gauge_rows = gauge['config'], gauge['rows']
        arms = ArenaRunConfig(tuple(stamp['arms'])).arms
        if rows.keys() & set(arms):
            raise ValueError(f'{shard}: overlapping arena arms')
        digest = stamp['provider_cal_sha256']
        if digest and provider_digest and digest != provider_digest:
            raise ValueError(f'{shard}: inconsistent provider_cal_sha256')
        provider_digest = provider_digest or digest

        gauge_ids = [r['id'] for r in gauge_rows if r['arm'] == 'Agent-T4-Full']
        if len(gauge_ids) != 10 or len(set(gauge_ids)) != 10:
            raise ValueError(f'{shard}: Agent-T4-Full gauge requires ten distinct items')
        gauges = {r['id']: (r['answer'], r['passed']) for r in gauge_rows if r['arm'] == 'Agent-T4-Full'}
        if t4 is not None and t4 != gauges:
            raise ValueError(f'{shard}: t4_gauge_exact_match_rate < 1.0')
        if any(r['passed'] is None or r['dim'] != 1 or
               (r['arm'] in BRIDGE_ARMS and r['injected_rolling_history_chars'] != 0) for r in gauge_rows):
            raise ValueError(f'{shard}: invalid gauge or bridge history injection')
        gauge_hashes = {r['suite_sha256'] for r in gauge_rows}
        probe_keys = {(r['arm'], r['id']) for r in gauge_rows}
        if (len(gauge_hashes) != 1 or len(probe_keys) != len(gauge_rows)
                or probe_keys != {(arm, ident) for arm in _probe_arms(arms) for ident in gauge_ids}):
            raise ValueError(f'{shard}: inconsistent write probe coverage')

        shard_rows = {arm: [json.loads(line) for line in (shard / arm / 'predictions.jsonl').read_text().splitlines()]
                      for arm in arms}
        suites = defaultdict(set)
        for arm, predictions in shard_rows.items():
            if (not predictions or len({r['id'] for r in predictions}) != len(predictions)
                    or any(r['config'] != stamp or r['arm'] != arm for r in predictions)):
                raise ValueError(f'{shard}: inconsistent predictions for {arm}')
            for row in predictions:
                suites[row['dim']].add(row['suite_sha256'])
        if 1 in suites:
            suites[1].update(gauge_hashes)
        if len(suites) != len(stamp['suites']) or any(len(hashes) != 1 for hashes in suites.values()):
            raise ValueError(f'{shard}: inconsistent suite_sha256')
        current = dict(header_sha256=stamp['header_sha256'], model_dir=stamp['sources']['model_dir'],
                       suite_sha256={dim: next(iter(hashes)) for dim, hashes in suites.items()},
                       gauge_suite_sha256=next(iter(gauge_hashes)))
        if provenance is not None and current != provenance:
            changed = [key for key in current if current[key] != provenance[key]]
            raise ValueError(f'{shard}: inconsistent {", ".join(changed)}')
        summary = summarize_arena(shard_rows, gauge_rows, provider_cal_sha256=digest)
        if json.loads((shard / 'arena_summary.json').read_text()) != summary:
            raise ValueError(f'{shard}: arena summary differs from completed predictions')
        rows.update(shard_rows)
        probes.extend(r for r in gauge_rows if t4 is None or r['arm'] != 'Agent-T4-Full')
        provenance, t4 = current, gauges

        grade_path = shard / 'graded_summary.json'
        if not grade_path.exists():
            if require_graded:
                raise ValueError(f'{shard}: graded_summary.json is required')
            continue
        grade = json.loads(grade_path.read_text())
        by_key = _grade_index(grade, grade_path)
        queue = [r for group in shard_rows.values() for r in group if r['passed'] is not None] + gauge_rows
        if len(by_key) != len(queue) or by_key.keys() != {(r['arm'], r['id']) for r in queue}:
            raise ValueError(f'{shard}: incomplete or duplicate grading verdicts')
        outcomes = {(r['arm'], r['id']): dict(
            r, passed=by_key[r['arm'], r['id']]['passed']) for r in queue}
        scored_rows = {arm: [outcomes.get((arm, r['id']), r) for r in group] for arm, group in shard_rows.items()}
        scored_gauges = [outcomes[r['arm'], r['id']] for r in gauge_rows]
        graded = summarize_arena(scored_rows, scored_gauges, provider_cal_sha256=digest)
        calibrated = all(c['matched'] for c in grade['calibration'])
        graded['ranking_blocked'] |= not calibrated
        if (not grade['calibration'] or grade['calibration_passed'] != calibrated
                or any(grade[k] != v for k, v in graded.items())):
            raise ValueError(f'{shard}: graded summary differs from verdicts')
        graded_rows.update(scored_rows)
        for row in scored_gauges:
            if row['arm'] == 'Agent-T4-Full':
                match = graded_t4.setdefault(row['id'], row.copy())
                match['passed'] &= row['passed']
            else:
                graded_probes.append(row)
        verdicts.extend(dict(vote, shard=str(shard)) for vote in grade['verdicts'])
        controls.extend(dict(control, shard=str(shard)) for control in grade['calibration'])

    summary = summarize_arena(rows, probes, provider_cal_sha256=provider_digest)
    receipt = MergedArenaReceipt(**summary, t4_gauge_exact_match_rate=1.0, arms_merged=sorted(rows))
    audit = dict(provenance, provider_cal_sha256=provider_digest, t4_gauge_exact_match_rate=1.0,
                 arms_merged=receipt['arms_merged'], zero_history_injection_audit=receipt['zero_history_injection_audit'],
                 text_yardsticks_separate=receipt['text_yardsticks_separate'])
    grade_path = out_dir / 'merged_graded_summary.json'
    if not graded_rows and grade_path.exists():
        raise ValueError('Choose a new output directory for a merge without grading')
    out_dir.mkdir(parents=True, exist_ok=True)
    if graded_rows:
        graded = summarize_arena(graded_rows, [*graded_probes, *graded_t4.values()], provider_cal_sha256=provider_digest)
        calibrated = all(c['matched'] for c in controls)
        graded['ranking_blocked'] |= not calibrated or graded_rows.keys() != rows.keys()
        write_json(grade_path,
                   dict(graded, judge=BLIND_JUDGE, votes=BLIND_VOTES, calibration=controls,
                        calibration_passed=calibrated, verdicts=verdicts))
    write_json(out_dir / 'merged_arena_summary.json', receipt)
    write_json(out_dir / 'shard_consistency_audit.json', audit)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('run')
    grade = commands.add_parser('grade')
    physics = commands.add_parser('probe-physics')
    physics.add_argument('--wash-tokens', type=int, default=300)
    merge = commands.add_parser('merge-shards')
    merge.add_argument('--shard-dirs', type=Path, nargs='+', required=True)
    merge.add_argument('--require-graded', action='store_true')
    compare = commands.add_parser('compare', description='对比两次竞技场运行的判分、严格正确率与 T4 答案指纹',
                                  help='对比两次竞技场运行')
    compare.add_argument('--base', type=Path, required=True, help='基线运行目录')
    compare.add_argument('--new', type=Path, required=True, help='新运行目录')
    compare.add_argument('--out', type=Path, required=True, help='输出 JSON 文件')
    compare.add_argument('--require-graded', action='store_true', help='要求两侧均有完整三票盲评')
    compare.add_argument('--same-card', action='store_true', help='T4 答案指纹变化时返回 2')
    for command in (run, grade, merge, physics):
        command.add_argument('--out-dir', type=Path, required=True)
    grade.add_argument('--votes', type=int, default=BLIND_VOTES)
    for command in (run, physics):
        command.add_argument('--model-dir', required=True)
        command.add_argument('--cuda-memory-fraction', type=float, default=0.95)
    run.add_argument('--bge-dir')
    run.add_argument('--w18-dir')
    run.add_argument('--d2l-ckpt-path')
    run.add_argument('--d2l-repo-dir')
    run.add_argument('--arms', nargs='+', default=ARMS)
    run.add_argument('--suites', nargs='+')
    run.add_argument('--suite-dir', type=Path)
    run.add_argument('--provider-cal-path', type=Path)
    run.add_argument('--hyper-artifact-path', default='')
    run.add_argument('--max-workers', type=int, default=1)
    run.add_argument('--resume', action='store_true')
    try:
        args = parser.parse_args()
    except SystemExit as exc:
        if exc.code == 2 and sys.argv[1:2] == ['compare']:
            parser.exit(1, 'compare 参数错误\n')
        raise
    if args.command == 'merge-shards':
        merge_shards(args.shard_dirs, args.out_dir, require_graded=args.require_graded)
        return
    if args.command == 'compare':
        try:
            parser.exit(compare_arena(args.base, args.new, args.out,
                                      require_graded=args.require_graded, same_card=args.same_card))
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            parser.exit(1, f'compare 输入错误: {exc}\n')
    if args.command == 'grade':
        grade_arena(args.out_dir, args.votes)
        return

    adapter_config = BaseAdapterConfig(args.model_dir, cuda_memory_fraction=args.cuda_memory_fraction)
    if args.command == 'probe-physics':
        if args.wash_tokens < 1:
            parser.error('--wash-tokens must be positive')
        receipt = probe_physics(QwenRollingAdapter.from_pretrained(adapter_config), wash_tokens=args.wash_tokens)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.out_dir / 'physics_probe.json', receipt)
        return

    from slot.d2l_run import load_d2l_compiler
    from slot.router_bge import BgeSlotBackend

    root = Path(__file__).resolve().parents[1]
    resolved = args.suite_dir.resolve() if args.suite_dir is not None else None
    suite_source = ('builtin' if resolved is None else
                    resolved.relative_to(root).as_posix() if resolved.is_relative_to(root) else str(resolved))
    config = ArenaRunConfig(tuple(args.arms), tuple(args.suites or SUITES), max_workers=args.max_workers,
                            cuda_memory_fraction=args.cuda_memory_fraction, suite_source=suite_source,
                            hyper_artifact_path=args.hyper_artifact_path, d2l_ckpt_path=args.d2l_ckpt_path,
                            d2l_repo_dir=args.d2l_repo_dir)
    if 'Bridge-A-W18' in config.arms and not args.w18_dir:
        parser.error('Bridge-A-W18 requires --w18-dir')
    if 'Agent-RAG' in config.arms and not args.bge_dir:
        parser.error('Agent-RAG requires --bge-dir')
    if args.w18_dir and os.environ.get('HF_HUB_OFFLINE') == '1' and not args.d2l_repo_dir:
        parser.error('Offline W-v18 requires --d2l-repo-dir')
    d2l_path = config.d2l_ckpt_path if 'Bridge-H' in config.arms else None
    if (d2l_path or args.w18_dir) and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(config.cuda_memory_fraction)
    d2l_compiler = w18 = None
    if d2l_path:
        d2l_compiler = load_d2l_compiler(d2l_path, adapter_config.model_dir,
                                        d2l_repo_dir=config.d2l_repo_dir, expected_base_sha256='')
    if args.w18_dir:
        w18 = load_d2l_compiler(args.w18_dir, args.model_dir, d2l_repo_dir=args.d2l_repo_dir)
    compiler = d2l_compiler or w18
    adapter = (QwenRollingAdapter(compiler.base_model, compiler.tokenizer, adapter_config)
               if compiler is not None else QwenRollingAdapter.from_pretrained(adapter_config))
    bge = BgeSlotBackend(args.bge_dir, device=adapter.device) if 'Agent-RAG' in config.arms else None
    RollingArena(config, adapter, bge=bge, w18=w18, w18_dir=args.w18_dir,
                 d2l_repo_dir=args.d2l_repo_dir, provider_cal_path=args.provider_cal_path, d2l_compiler=d2l_compiler).run(
                     args.out_dir, resume=args.resume)


if __name__ == '__main__':
    main()
