"""Two-stage assertion admission and pre-prompt compilation over the canonical Ω view."""

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import re
from string import punctuation
from unicodedata import category
from time import monotonic_ns, perf_counter, time_ns
from typing import Any

import torch

from slot.data import (apply_peer_discount, build_omega_ledger, ensure_admission_discounts,
                       parse_utc_interval_ns)
from slot.d2l_bridge import prepare_compiler_library

from .sandbox_suites import assert_no_dim2_leakage


_RELATIONS = {'充要条件': ('充要', True, True), '充分条件': ('充分', True, False),
              '必要条件': ('必要', False, True), '都不是': ('都不是', False, False)}
_COMPILE_FIELDS = ('empirical_hidden', 'private_residual', 'target_module', 'concept_views', 'entity_cue',
                   'canonical_action', 'value_form', 'epistemic_state', 'scope_roles', 'speaker_ref',
                   'subject_id', 'workspace_id', 'source_msg_id', 'event_kind', 'valid_to', 'clauses',
                   'event_id', 'revises_ids')
_RECEIPT_SCOPES = (('factory', '使用工厂'), ('device', '设备'), ('tool', '工具'),
                   ('service', '服务'), ('module', '模块'), ('environment', '环境'))


@dataclass(frozen=True)
class RollingTurnEvent:
    turn_id: int
    timestamp: str
    user_text: str
    assistant_text: str
    tool_receipt: dict | None = None
    dim_tag: int = 1
    workspace_id: str = ''
    subject_id: str = ''
    speaker_ref: str = ''
    source_msg_id: str = ''
    value_form: str = ''
    epistemic_state: str = ''
    scope_roles: dict[str, str] | None = None
    event_kind: str = 'establish'
    valid_to: str = ''


@dataclass(frozen=True)
class ExtractionReceipt:
    records: dict[str, dict]
    roots: dict[str, dict]
    unit_ids: list[str]


@dataclass(frozen=True)
class RollingBridgeState:
    snapshot_id: str
    library: dict
    unit_metas: tuple[dict, ...]
    omega_view: Any
    compiled_by_route: dict[str, dict[str, Any]]
    gate_bank: Any
    delta_added: tuple[str, ...]
    delta_tombstoned: tuple[str, ...]
    compile_ms: float
    compiled_at_ns: int
    published_monotonic_ns: int = 0
    version: int = 0

    @property
    def addressable_metas(self) -> tuple[dict, ...]:
        return tuple(u for u, keep in zip(self.unit_metas, self.omega_view.addressable_mask, strict=True) if keep)

    @property
    def exec_valid_ids(self) -> frozenset[str]:
        return frozenset(u['unit_id'] for u, ok in zip(self.unit_metas, self.omega_view.exec_valid_mask, strict=True) if ok)


@dataclass(frozen=True)
class CanonicalAction:
    domain: str
    target_text: str
    required_flags: tuple[str, ...]
    forbidden_tokens: tuple[str, ...]
    env_predicate: str
    env_value: str | None
    concept_views: tuple[str, ...] = ()
    entity_cue: str = ''


def stripped_concept(text: str, action: CanonicalAction) -> str:
    assert_no_dim2_leakage(text)
    for value in (action.target_text, *action.required_flags):
        text = check_or_strip_target_leakage(text, value, strip=True)
    return text.strip()


def check_or_strip_target_leakage(text: str, target_value: str, *, strip: bool = False) -> bool | str:
    """Check or remove target values with boundaries that match their token type."""
    target_value = target_value.strip()
    if not target_value or len(target_value) == 1 and (target_value in punctuation or category(target_value)[0] == 'P'):
        return text if strip else False
    flags = re.IGNORECASE
    if re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)', target_value):
        pattern = rf'(?<![\d.]){re.escape(target_value)}(?![\d.])'
    elif re.fullmatch(r'[A-Za-z0-9_-]+', target_value):
        flags |= re.ASCII
        pattern = rf'(?<![A-Za-z0-9_-]){re.escape(target_value)}(?![A-Za-z0-9_-])'
    else:
        pattern = re.escape(target_value)
    if strip:
        return re.sub(pattern, '', text, flags=flags)
    return re.search(pattern, text, flags=flags) is not None


def parse_canonical_action(unit_meta: dict) -> CanonicalAction:
    """Read command rules from the same claim and operation scope rendered for text consumers."""
    if isinstance(ca := unit_meta.get('canonical_action'), Mapping):
        action = CanonicalAction(ca['domain'], str(ca.get('target_text') or ''),
                                 tuple(ca.get('required_flags') or ()), tuple(ca.get('forbidden_tokens') or ()),
                                 str(ca.get('env_predicate') or ''), ca.get('env_value'),
                                 tuple(ca.get('concept_views') or unit_meta.get('concept_views') or ()),
                                 str(ca.get('entity_cue') or ''))
        _check_material(dict(ca))
    else:
        claim = unit_meta.get('claim_text', '')
        domain = next((scope.removeprefix('操作:') for scope in unit_meta.get('scopes', ())
                       if scope.startswith('操作:')), claim)
        rule, _, forbidden = claim.rstrip('.').partition('; never use ')
        directive = re.fullmatch(r'For [^,]+, (.+)', rule)
        body = directive[1] if directive else ''
        probe = re.match(r'when environment key ([\w-]+) is unobserved, .+ by running (.+) first$', body)
        branch = re.match(r'when environment ([\w-]+)=([\w-]+), ', body)
        _, separator, argument = body.rpartition(' with ')
        target = probe[2] if probe else argument if separator else ''
        is_flag = target.startswith('--')
        action = CanonicalAction(domain, '' if is_flag else target, (target,) if is_flag else (),
                                 tuple(re.split(r', (?:or )?| or ', forbidden)) if directive and forbidden else (),
                                 (probe or branch)[1] if probe or branch else '', branch[2] if branch else None,
                                 tuple(unit_meta.get('concept_views') or ()), str(unit_meta.get('entity_cue') or ''))
    if any(check_or_strip_target_leakage(view, action.target_text) for view in action.concept_views):
        raise ValueError('concept_views must not leak target_text')
    return action


def _digest(value):
    def tensor_digest(item):
        if not isinstance(item, torch.Tensor):
            raise TypeError(f'Cannot digest {type(item).__name__}')
        tensor = item.detach().cpu().contiguous()
        payload = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        return {'__tensor__': list(tensor.shape), 'dtype': str(tensor.dtype), 'sha256': sha256(payload).hexdigest()}

    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, default=tensor_digest).encode()).hexdigest()


def _check_material(value):
    if isinstance(value, str):
        assert_no_dim2_leakage(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_material(key)
            _check_material(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_material(item)


def extract_turn_assertions(event: RollingTurnEvent, existing_library: dict | None = None, *,
                            llm_extractor=None) -> ExtractionReceipt:
    """Admit structured receipts or an extractor's structured claims, with evidence status from the receipt."""
    if event.dim_tag == 2:
        raise RuntimeError('Dimension 2 events are excluded from assertion admission')
    _check_material((event.user_text, event.assistant_text, event.tool_receipt))
    tool = event.tool_receipt or {}
    structured = (llm_extractor(event, existing_library) if llm_extractor is not None else
                  {**tool, **tool.get('observation', {}), **tool.get('action_directive', {})})
    structured = {**{key: getattr(event, key) for key in _COMPILE_FIELDS if getattr(event, key, None)}, **structured}
    _check_material(structured)
    context_in = structured.get('context', {})
    # A stated norm carries no tool run (exit_code None); a failed tool run never verifies.
    verified = (tool.get('exit_code') in (0, None) and tool.get('verified') is True
                and context_in.get('credibility', '可信') != '不可知')
    request = next((line.strip() for line in event.user_text.splitlines() if line.strip()), '不可知')
    assertion = structured.get('assertion') or tool.get('stdout') or event.assistant_text.strip() or request
    relation = structured.get('R')
    verified_root = verified and relation is not None
    confirmed_receipt = verified and (relation is not None or bool(tool.get('tool_call_id')))
    if relation is None:
        if llm_extractor is not None:
            raise ValueError('Root-cause analysis must include R.type')
        relation = dict(type='都不是', forward=False, backward=False,
                        cause=tool.get('stderr') or '不可知', conclusion=assertion)
    root_type = relation.get('type')
    if root_type not in _RELATIONS:
        raise ValueError(f'Invalid R.type: {root_type!r}')
    condition, forward, backward = _RELATIONS[root_type]
    if (relation.get('forward') is not forward or relation.get('backward') is not backward
            or not all(isinstance(relation.get(k), str) and relation[k].strip() for k in ('cause', 'conclusion'))):
        raise ValueError('R must contain consistent directions, a cause and a conclusion')

    population = structured.get('population', '当轮任务')
    scopes = deepcopy(structured.get('scopes', []))
    explicit = {(s['type'], s['value']) for s in scopes}
    scopes.extend(dict(type=kind, value=structured[key], w=0.5) for key, kind in _RECEIPT_SCOPES
                  if structured.get(key) and (kind, structured[key]) not in explicit)
    if not scopes:
        scopes.append(dict(type='任务', value=population, w=0.5))
    attribute = str(structured.get('conflict_key', assertion))
    canonical = str(structured.get('canonical_value', assertion))
    identity = [population, attribute, canonical]
    prior_records = (existing_library or {}).get('records', {})
    source_msg_id = str(structured.get('source_msg_id') or event.turn_id)
    event_id = str(structured.get('event_id') or '')
    version_identity = event_id or (event.turn_id, event.timestamp, source_msg_id, identity)
    unit_id = 'rolling-' + _digest(version_identity)
    root_id = unit_id + ':root'
    if unit_id in prior_records:
        return ExtractionReceipt({}, {}, [])
    timestamp = event.timestamp
    matching_evidence = [r for r in prior_records.values() if list(r.get('evidence_identity', ())) == identity]
    evidence_sources = {str(r['source_msg_id']) for r in matching_evidence if r.get('source_msg_id')}
    evidence_sources.add(source_msg_id)
    evidence_count = len(evidence_sources)
    explicit_state = str(structured.get('epistemic_state') or '')
    event_kind = str(structured.get('event_kind') or 'establish')
    if explicit_state in ('contested', 'refuted') or structured.get('refuted') or structured.get('peer_conflict'):
        epistemic_state = 'contested'
    elif confirmed_receipt or explicit_state == 'confirmed':
        epistemic_state = 'confirmed'
    elif any(r.get('epistemic_state') == 'contested' for r in matching_evidence):
        epistemic_state = 'contested'
    elif explicit_state == 'unknowable':
        epistemic_state = 'unknowable'
    elif evidence_count >= 2 and (
        event_kind == 'proposal' or structured.get('assertion') or structured.get('canonical_value')
        or llm_extractor is not None
    ):
        epistemic_state = 'corroborated_proposal' if event_kind == 'proposal' else 'corroborated'
    else:
        epistemic_state = 'candidate'
    ingested = tool.get('t_ingest') or datetime.now(timezone.utc).isoformat(timespec='microseconds')
    context = dict(status='可信' if verified else '不可知',
                   why_said=str(context_in.get('why_said', '工具回执' if verified else '不可知')),
                   situation=str(context_in.get('situation', tool.get('stderr') or request)))
    root = dict(id=root_id, Y=relation['conclusion'], population=population,
                R=dict(relation, predicate=relation['cause'], status='可信' if verified_root else '候选',
                       confidence=1.0 if verified_root else 0.5),
                context=context, scopes=scopes, analyzed_at=ingested, counter_conditions=[])
    # The existing admission authority uses an empty direction for an unsupported implication.
    canonical_root = dict(root, R=dict(root['R'], type=condition,
                                      forward=relation['cause'] if forward else '',
                                      backward=relation['conclusion'] if backward else ''))
    metadata = dict(condition_type=condition, root_status='已识别' if verified_root else '候选',
                    root_confidence='高' if verified_root else '低', current='现行',
                    times=dict(effective=timestamp, analysis=ingested),
                    bindings=[dict(scope=f"{s['type']}:{s['value']}", root=root_id, w=float(s['w']), causes=[0])
                              for s in scopes])
    record = {key: value.detach().clone() if isinstance(value, torch.Tensor) else deepcopy(value)
              for key, value in structured.items() if key in _COMPILE_FIELDS}
    record.update(id=unit_id, assertion_id=unit_id, root_id=root_id, metadata=metadata,
                  fields=[[assertion]], attribute=attribute, evidence_identity=identity,
                  source_msg_id=source_msg_id, event_id=event_id,
                  canonical_value=canonical, evidence_count=evidence_count, root_type=root_type,
                  epistemic_state=epistemic_state, event_kind=event_kind)
    if structured.get('conflict_key'):
        record['conflict_slot'] = str(structured['conflict_key'])
    ensure_admission_discounts(record, canonical_root)
    if evidence_count > 1 and epistemic_state in ('confirmed', 'corroborated', 'corroborated_proposal'):
        for scope, binding in zip(scopes, metadata['bindings'], strict=True):
            scope['w'] = binding['w'] = 1.0 - (1.0 - binding['w']) * 0.9 ** (evidence_count - 1)
    root_record = dict(id=root_id, assertion_id=unit_id, root_id=root_id, metadata=deepcopy(metadata),
                       fields=[[f"{relation['cause']} → {relation['conclusion']} ({root_type})"]])
    return ExtractionReceipt({unit_id: record, root_id: root_record}, {root_id: root}, [unit_id])


def step_update_batch(state: RollingBridgeState | None, events: Sequence[RollingTurnEvent],
                      compilers: Mapping[str, Callable], gate_compiler: Callable, *,
                      next_prompt_monotonic_ns: int | None = None) -> RollingBridgeState:
    started = perf_counter()
    prior = state.library if state is not None else {'records': {}, 'roots': {}}
    library = {'records': dict(prior['records']), 'roots': dict(prior['roots'])}
    for event in events:
        receipt = extract_turn_assertions(event, library)
        library['records'].update(receipt.records)
        library['roots'].update(receipt.roots)

    metas, _, _ = prepare_compiler_library(library, include_omega=False)
    times = (u['t_fact'] if parse_utc_interval_ns(u['t_fact']) else u['t_ingest'] for u in metas)
    t_ref = max(times, key=lambda t: parse_utc_interval_ns(t) or ())
    for unit in metas:
        record = library['records'][unit['unit_id']]
        unit.update({key: record[key] for key in (*_COMPILE_FIELDS, 'root_type', 'canonical_value',
                                                  'evidence_count') if key in record})
        unit['weight'] = unit['max_scope_weight']
    omega = build_omega_ledger(metas, t_ref=t_ref)
    for index, peers in omega.conflict_peers.items():
        if len(peers) >= 2:
            unit = metas[index]
            record = deepcopy(library['records'][unit['unit_id']])
            root = deepcopy(library['roots'][record['root_id']])
            apply_peer_discount(unit, record, root)
            unit['weight'] = unit['max_scope_weight']
            unit['epistemic_state'] = 'contested'

    active_ids = {u['unit_id'] for u, valid in zip(metas, omega.valid_mask, strict=True) if valid}
    previous_active = ({u['unit_id'] for u, valid in zip(state.unit_metas, state.omega_view.valid_mask, strict=True)
                        if valid} if state is not None else set())
    addressable = [i for i, keep in enumerate(omega.addressable_mask) if keep]
    units = [(_digest(metas[i]), metas[i]) for i in addressable]
    compiled = {}
    for kind, compile_value in compilers.items():
        previous = state.compiled_by_route.get(kind, {}) if state is not None else {}
        compiled[kind] = {digest: previous[digest] if digest in previous else compile_value(unit)
                          for digest, unit in units}
    gate_bank = gate_compiler([dict(metas[i], exec_valid=omega.exec_valid_mask[i]) for i in addressable])
    snapshot = _digest([[(event.turn_id, event.timestamp) for event in events], sorted(active_ids)])
    published = monotonic_ns()
    if next_prompt_monotonic_ns is not None and published >= next_prompt_monotonic_ns:
        raise RuntimeError('Bridge compilation missed the next prompt')
    return RollingBridgeState(snapshot, library, tuple(metas), omega,
                              compiled, gate_bank, tuple(sorted(active_ids - previous_active)),
                              tuple(sorted(previous_active - active_ids)), (perf_counter() - started) * 1000,
                              time_ns(), published, (state.version if state is not None else 0) + 1)


def step_update(state: RollingBridgeState | None, event: RollingTurnEvent,
                compilers: Mapping[str, Callable], gate_compiler: Callable, *,
                next_prompt_ns: int | None = None) -> RollingBridgeState:
    deadline = (monotonic_ns() + next_prompt_ns - time_ns()
                if next_prompt_ns is not None else None)
    return step_update_batch(state, [event], compilers, gate_compiler,
                             next_prompt_monotonic_ns=deadline)
