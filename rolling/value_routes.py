"""Compile per-unit values and return only additive down_proj residuals."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import ceil, isfinite, log2
from typing import TYPE_CHECKING, Any, Callable, Literal

import torch
from torch import Tensor
from torch.nn import functional as F

from slot.units import merge_unit_deltas

from .base_adapter import ModelGeometry, QwenRollingAdapter
from .ec_gate import stripped_targets, parse_gate_action
from .sandbox_suites import assert_no_dim2_leakage

EDGE_ROLES = ('IF', 'ONLY_IF', 'PROHIBIT', 'SEQUENCE')
COPY_SOURCE_KINDS = ('MemoryLeaf', 'UserSpan', 'NotebookSpan', 'ToolValue')


def _valid_span(span: Any) -> bool:
    return (isinstance(span, (tuple, list)) and len(span) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) for v in span)
            and 0 <= span[0] <= span[1])


@dataclass(frozen=True)
class CopySourceRef:
    kind: Literal['MemoryLeaf', 'UserSpan', 'NotebookSpan', 'ToolValue']
    snapshot_id: str | None = None
    atom_id: str | None = None
    version: str | int | None = None
    leaf_idx: int | None = None
    msg_id: str | None = None
    char_span: tuple[int, int] | None = None
    watermark: str | int | None = None
    linked_atoms: tuple[str, ...] = ()
    call_id: str | None = None
    receipt_id: str | None = None
    typed_field: str | None = None
    query_spec: Mapping[str, Any] | str | None = None

    def __post_init__(self):
        if self.kind not in COPY_SOURCE_KINDS:
            raise ValueError(f'Unknown CopySourceRef kind: {self.kind!r}')
        if self.kind == 'MemoryLeaf':
            if (not self.snapshot_id or not self.atom_id
                    or self.version in (None, '') or isinstance(self.version, bool)
                    or isinstance(self.leaf_idx, bool) or not isinstance(self.leaf_idx, int) or self.leaf_idx < 0):
                raise ValueError('MemoryLeaf requires snapshot_id, atom_id, version, and non-negative leaf_idx')
        elif self.kind == 'UserSpan':
            if not self.msg_id or not _valid_span(self.char_span):
                raise ValueError('UserSpan requires msg_id and valid char_span')
        elif self.kind == 'NotebookSpan':
            if (self.watermark in (None, '') or isinstance(self.watermark, bool)
                    or not self.msg_id or not _valid_span(self.char_span)):
                raise ValueError('NotebookSpan requires watermark, msg_id, and valid char_span')
        elif self.kind == 'ToolValue':
            if (not self.call_id or not self.receipt_id or not self.typed_field
                    or self.query_spec is None or self.query_spec == ''):
                raise ValueError('ToolValue requires call_id, receipt_id, typed_field, and query_spec')


@dataclass(frozen=True)
class CopyAuthorization:
    request_id: str
    snapshot_id: str
    answer_item: str
    purpose: str
    output_field: str
    source_ref: CopySourceRef

    def __post_init__(self):
        if not isinstance(self.source_ref, CopySourceRef):
            raise TypeError('source_ref must be a CopySourceRef')
        if not (self.request_id and self.answer_item and self.purpose and self.output_field):
            raise ValueError('CopyAuthorization requires request_id, answer_item, purpose, and output_field')
        if self.source_ref.kind == 'MemoryLeaf' and not self.snapshot_id:
            raise ValueError('MemoryLeaf CopyAuthorization requires snapshot_id')

if TYPE_CHECKING:
    from .provider_calibrator import ProviderCalibrationArtifact


@dataclass(frozen=True)
class RouteSpec:
    kind: Literal['A-W18', 'A0', 'B', 'D', 'H', 'D2L-Native']
    rank_shared: int = 128
    residual_budget: float = 0.10
    uass_cap: float = 1.0
    hyper_artifact: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self.kind not in ('A-W18', 'A0', 'B', 'D', 'H', 'D2L-Native') or not 0 <= self.residual_budget <= 0.10:
            raise ValueError('Unknown route or residual budget outside [0, 0.10]')
        if self.rank_shared < 1 or not isfinite(self.uass_cap) or self.uass_cap <= 0:
            raise ValueError('Rank and spectral cap must be positive')


@dataclass(frozen=True)
class CompiledUnitValue:
    unit_id: str
    kind: str
    payload: dict[str, Tensor]
    private_bytes: int
    lexical_replacement: bool = False
    decode: Callable[[Sequence[int]], str] | None = None
    hyper_slot: Any = None


@dataclass(frozen=True)
class PrefixCursorState:
    positions: dict[str, int]
    variants: dict[str, Literal['bare', 'spaced']] = field(default_factory=dict)
    released: frozenset[str] = frozenset()
    wrapped: frozenset[str] = frozenset()

    def advance(self, token: int, units: Mapping[str, CompiledUnitValue], *,
                after_whitespace: bool = True) -> 'PrefixCursorState':
        positions, variants = dict(self.positions), dict(self.variants)
        released, wrapped = set(self.released), set(self.wrapped)
        preferred = 'bare' if after_whitespace else 'spaced'
        for uid, unit in units.items():
            if 'token_ids' not in unit.payload or uid in released:
                continue
            chains = {name: tuple(_chain(unit.payload, name).tolist()) for name in ('bare', 'spaced')}
            previous = variants.get(uid, preferred)
            chain = chains[previous]
            n = positions.get(uid, 0)
            if n == 0:
                token_text = unit.decode([token]) if unit.decode is not None else ''
                wrapper = bool(token_text) and all(ch.isspace() or ch in {'`', '"', "'", '(', '[', '「', '『'}
                                                   for ch in token_text)
                if wrapper and (not chains['bare'] or token != chains['bare'][0]):
                    variants[uid], positions[uid] = 'bare', 0
                    if token_text.strip():
                        wrapped.add(uid)
                    else:
                        wrapped.discard(uid)
                    continue
                order = (previous, 'spaced' if previous == 'bare' else 'bare')
                match = next((name for name in order if chains[name] and token == chains[name][0]), None)
                if match is not None:
                    variants[uid], positions[uid] = match, 1
                else:
                    variants[uid], positions[uid] = preferred, 0
                    wrapped.discard(uid)
                continue
            if n == len(chain):
                token_text = unit.decode([token]) if unit.decode is not None else ''
                if token_text and not (token_text[0].isalnum() or token_text[0] in '_-'):
                    released.add(uid)
                continue
            prefix = (*chain[:n], token)
            order = (previous, 'spaced' if previous == 'bare' else 'bare')
            match = next(((p, name) for p in range(len(prefix), 0, -1) for name in order
                          if prefix[-p:] == chains[name][:p]), None)
            if match is not None:
                positions[uid], variants[uid] = match
            else:
                variants[uid], positions[uid] = previous, len(chain)
                released.add(uid)
        return PrefixCursorState(positions, variants, frozenset(released), frozenset(wrapped))


def _chain(payload, variant):
    return payload['spaced_token_ids' if variant == 'spaced' else 'token_ids']


@dataclass(frozen=True)
class ByteLedger:
    provider_shared_bytes: int
    per_factory_slot_bytes: int
    per_request_state_bytes: int


def build_provider_shared_basis(geometry: ModelGeometry, zone2_layers: Sequence[int],
                                lex_layers: Sequence[int], rank_shared: int = 128, *,
                                calibration: 'ProviderCalibrationArtifact | None' = None) -> dict:
    """Load calibrated factors or build one deterministic orthogonal pair per Zone-II layer."""
    device, dtype = geometry.embed_weight.device, geometry.embed_weight.dtype
    rank = min(rank_shared, geometry.hidden_size, geometry.intermediate_size)
    sizes = (geometry.intermediate_size, geometry.hidden_size)
    extra = {}
    if calibration is None:
        generator = torch.Generator(device=device).manual_seed(59)
        a, b = (torch.linalg.qr(torch.randn(len(zone2_layers), size, rank, generator=generator, device=device))
                .Q.transpose(-1, -2) for size in sizes)
        vocab_basis = b[0].clone()
        a, b = a.to(dtype), b.to(dtype)
        extra = dict(vocab_basis=vocab_basis)
    else:
        a, b = calibration.basis_a, calibration.basis_b
        if (any(t.shape != (len(zone2_layers), rank, size) for t, size in zip((a, b), sizes))
                or calibration.vocab_basis.shape != (rank, geometry.hidden_size)
                or tuple(calibration.topology['zone2_layers']) != tuple(zone2_layers)
                or tuple(calibration.topology['lex_layers']) != tuple(lex_layers)):
            raise ValueError('Calibrated value topology differs from the base')
        a, b = a.to(device=device, dtype=dtype), b.to(device=device, dtype=dtype)
        vocab_basis = calibration.vocab_basis.to(device=device, dtype=torch.float32)
        extra = dict(vocab_basis=vocab_basis, lex_scale_clip=calibration.lex_scale_clip)
        for name in ('lex_alpha', 'lex_neg_beta'):
            extra[name] = {i: t.to(device) for i, t in getattr(calibration, name).items()}
        if calibration.gate_params.d_hedge is not None:
            extra['d_hedge'] = calibration.gate_params.d_hedge.to(device)
        q_role_bases = getattr(calibration, 'q_role_bases', None)
        if q_role_bases is not None:
            extra['q_role_bases'] = {key: tensor.to(device) for key, tensor in q_role_bases.items()}
    if 'q_role_bases' not in extra:
        extra['q_role_bases'] = dict(zip(EDGE_ROLES, vocab_basis.tensor_split(len(EDGE_ROLES)), strict=True))
    return dict(a=a, b=b, geometry=geometry, zone2_layers=tuple(zone2_layers), lex_layers=tuple(lex_layers),
                layer_positions={layer: i for i, layer in enumerate(zone2_layers)},
                inverse_rms=geometry.inverse_rms, **extra)


def lexical_direction(direction, inverse_rms, alpha, scale_clip):
    """Apply the calibrated diagonal inverse lens in residual coordinates."""
    rms = direction.square().mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
    residual = alpha * inverse_rms * (direction / rms)
    norm = residual.square().mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
    return residual * (scale_clip / norm).clamp(max=1.0)


def semantic_residual(x: Tensor, coefficients: Tensor, a: Tensor, b: Tensor | None,
                      vocab_basis: Tensor, uass_cap: float = 1.0, *, gains=None,
                      inverse_rms: Tensor | None = None) -> Tensor:
    """Mix signed value directions using nonnegative query gates and orthonormal role/value bases."""
    rows = torch.atleast_2d(coefficients).float()
    if gains is not None:
        rows = rows * gains.float().unsqueeze(-1)
    combined = rows.sum(0)
    clipped = combined * (uass_cap / combined.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.)
    gate = F.linear(x.float(), a.float()).abs() if b is None else F.linear(x.float(), a.float())
    rms = torch.linalg.vector_norm(x.float(), dim=-1, keepdim=True) / x.shape[-1] ** 0.5
    basis = vocab_basis.float() if b is None else b.float()
    return ((gate * clipped) @ basis) * rms


def _ids(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False) if text else []


def _factors(unit, compiler):
    if callable(compiler):
        result = compiler(unit)
        for idx in result:
            if type(idx) is not int:
                QwenRollingAdapter.validate_hook_target(str(idx))
                raise ValueError('W-v18 mock factors require integer layer indices')
        return result, {}
    if compiler is None:
        raise ValueError('A-W18 requires a W-v18 compiler')
    from slot.d2l_run import combine_track0_and_resampler, format_unit_for_compiler

    layers, auxiliary = compiler.encode_unit(format_unit_for_compiler(unit))
    if isinstance(auxiliary, Tensor):
        layers, auxiliary = combine_track0_and_resampler(layers, auxiliary, {}, {},
                                                         compiler.d2l_model.hypernet.layer_indices)
    results = [{}, {}]
    for bank, result in zip((layers, auxiliary), results, strict=True):
        for name, pair in bank.items():
            if name.endswith('.mlp.down_proj') or name.rsplit('.', 1)[-1] in ('lm_head', 'logits'):
                QwenRollingAdapter.validate_hook_target(name)
                result[int(name.split('.')[1])] = pair
    return results


@torch.inference_mode()
def compile_unit(unit_meta: dict, geometry: ModelGeometry, w18_compiler: Any | None = None, *,
                 spec: RouteSpec | None = None, shared_basis: dict | None = None,
                 tokenizer: Any | None = None) -> CompiledUnitValue:
    spec = spec or RouteSpec('D')
    unit_id = unit_meta['unit_id']
    if spec.kind == 'H':
        from .context_stream import _session_key
        from .hyper_bridge import SlotMeta, encode_slot
        if spec.hyper_artifact is None:
            raise ValueError('H requires hyper_artifact')
        target = unit_meta.get('target_module', spec.hyper_artifact.net.hook_module)
        spec.hyper_artifact.net.validate_hook_target(target)
        if target.rsplit('.', 1)[-1] != spec.hyper_artifact.net.hook_module.rsplit('.', 1)[-1]:
            raise ValueError('Target module differs from hyper_artifact')
        raw_tf = str(unit_meta.get('t_fact') or '').strip()
        skey = (_session_key(raw_tf)
                if unit_meta.get('calendar_ts_known') is not False and raw_tf and raw_tf != '不可知'
                else '')
        if not skey:
            skey = str(unit_meta.get('source_msg_id') or unit_meta.get('unit_id') or '')
        meta = SlotMeta(unit_id, 'kb_omega', unit_meta.get('source_msg_id', ''),
                        unit_meta.get('start_turn_id', 0), unit_meta.get('end_turn_id', 0),
                        tuple(unit_meta.get('char_span', (0, 0))), unit_meta.get('seq_order', 0),
                        unit_meta.get('t_fact', ''), unit_meta.get('valid_to', ''), unit_meta.get('t_ingest', ''),
                        unit_meta.get('subject_id', ''), unit_meta.get('conflict_slot', ''),
                        unit_meta.get('canonical_value', ''),
                        unit_meta.get('clean_rendered_text') or unit_meta.get('claim_text', ''),
                        unit_meta.get('max_scope_weight', 1.), unit_meta.get('confidence', 1.),
                        unit_meta.get('condition_type', '都不是'), unit_meta.get('event_kind', 'establish'),
                        unit_meta.get('proposition_root_key', ''), session_key=skey)
        slot = encode_slot(shared_basis['encode_taps'](unit_meta), meta, spec.hyper_artifact)
        return CompiledUnitValue(unit_id, 'H', {}, slot.private_bytes, hyper_slot=slot)
    if 'target_module' in unit_meta:
        QwenRollingAdapter.validate_hook_target(unit_meta['target_module'])
    claim = unit_meta.get('claim_text', '')
    action = parse_gate_action(unit_meta)
    target = ' '.join(filter(None, (action.target_text, *action.required_flags)))
    value_form = unit_meta.get('value_form') or 'semantic'
    lexical = bool(target) and value_form not in ('causal_clause_graph', 'persona_register')
    for material in (claim, target, action.domain, unit_meta.get('rendered_text', '')):
        assert_no_dim2_leakage(material)
    if shared_basis is None:
        raise ValueError('Provide a shared basis with the adapter topology')
    zones = shared_basis['zone2_layers']
    payload = {}
    replacement = False
    if spec.kind in ('A-W18', 'D2L-Native') or (spec.kind == 'A0' and w18_compiler is not None):
        if spec.kind == 'D2L-Native' and w18_compiler is None:
            raise ValueError('D2L-Native requires w18_compiler')
        factors, bias = _factors(unit_meta, w18_compiler)
        allowed = factors.keys() | bias.keys() if spec.kind == 'D2L-Native' else zones if spec.kind == 'A-W18' else (max(zones),)
        for bank, prefix in ((factors, ''), (bias, 'bias_')):
            for idx, (a, b) in bank.items():
                if idx in allowed:
                    payload[f'{prefix}a:{idx}'], payload[f'{prefix}b:{idx}'] = a.detach(), b.detach()
    elif spec.kind == 'D' and value_form == 'causal_clause_graph':
        nodes = unit_meta.get('clauses', unit_meta.get('clause_nodes', ()))
        role_indices, coefficients = [], []
        for node in nodes:
            role, text = (node['edge_role'], node['text']) if isinstance(node, Mapping) else node
            if role not in EDGE_ROLES or not isinstance(text, str) or not text.strip():
                raise ValueError('Causal clause nodes require an edge role and text')
            assert_no_dim2_leakage(text)
            ids = _ids(tokenizer, text)
            if not ids:
                raise ValueError('Causal clause text must encode to at least one token')
            role_indices.append(EDGE_ROLES.index(role))
            direction = F.normalize(geometry.unembed_weight[ids].float().mean(0), dim=0)
            coefficients.append(shared_basis['q_role_bases'][role].float() @ direction)
        if not coefficients:
            raise ValueError('Causal clause graph requires at least one clause node')
        payload['edge_roles'] = torch.tensor(role_indices, dtype=torch.int8)
        width = max(coefficient.numel() for coefficient in coefficients)
        payload['edge_coefficients'] = torch.stack([F.pad(coefficient, (0, width - coefficient.numel()))
                                                    for coefficient in coefficients])
    else:
        tokens = _ids(tokenizer, target) if lexical else []
        negative = [token for text in action.forbidden_tokens for token in _ids(tokenizer, text)]
        root_type = unit_meta.get('root_type')
        rendered = unit_meta.get('rendered_text') or (f'[{root_type}] {claim}' if root_type else claim)
        desired = tokens or _ids(tokenizer, rendered)
        direction = geometry.unembed_weight[desired].float().mean(0)
        if negative:
            direction -= geometry.unembed_weight[negative].float().mean(0)
        direction = F.normalize(direction, dim=0)
        a, b = shared_basis['a'], shared_basis['b']
        cue_ids = _ids(tokenizer, action.domain)
        cue = F.normalize(geometry.embed_weight[cue_ids or desired].float().mean(0), dim=0)
        cue = F.normalize(F.pad(cue, (0, max(0, geometry.intermediate_size - len(cue))))[:geometry.intermediate_size], dim=0)
        if spec.kind == 'A0':
            idx = max(zones)
            payload[f'a:{idx}'], payload[f'b:{idx}'] = cue[None].to(a), direction[None].to(b)
        else:
            vocab_basis = shared_basis.get('vocab_basis')
            private_residual = unit_meta.get('private_residual')
            if vocab_basis is None or private_residual:
                target_coefficients = (b @ direction.to(b)).float()
            if vocab_basis is not None:
                payload['c'] = vocab_basis @ direction.to(vocab_basis)
            else:
                features = (a @ cue.to(a)).float()
                payload['c'] = ((target_coefficients * features).sum(0) / (features.square().sum(0) + 0.01)).to(a)
            if private_residual:
                projection = (b.transpose(-1, -2) @ target_coefficients.to(b).unsqueeze(-1)).squeeze(-1)
                remainder = direction - projection.float().mean(0)
                payload['private_a'], payload['private_b'] = cue.to(a), remainder.to(b)
        if spec.kind == 'D' and lexical and tokens:
            concept = stripped_targets(' '.join(action.concept_views) or action.domain,
                                       (action.target_text, *action.required_flags))
            assert_no_dim2_leakage(concept)
            concept_ids = _ids(tokenizer, concept)
            concept_dir = (F.normalize(geometry.unembed_weight[concept_ids].float().mean(0), dim=0)
                           if concept_ids else torch.zeros_like(direction))
            basis = shared_basis.get('vocab_basis', b)
            payload['c_concept'] = (basis @ concept_dir.to(basis)).reshape(-1, basis.shape[-2]).mean(0)
            spaced = _ids(tokenizer, ' ' + target)
            payload['token_ids'] = torch.tensor(tokens, dtype=torch.int32)
            payload['spaced_token_ids'] = torch.tensor(spaced, dtype=torch.int32)
            payload['negative_ids'] = torch.tensor(sorted(set(negative) - set(tokens) - set(spaced)), dtype=torch.int32)
            if action.env_predicate and action.env_value is None:
                payload['is_probe'] = torch.tensor(1, dtype=torch.int8)
            if target and (target[-1].isalnum() or target[-1] in '_-'):
                if space_ids := _ids(tokenizer, ' '):
                    payload['boundary_token_id'] = torch.tensor(space_ids[:1], dtype=torch.int32)
            replacement = bool(action.target_text) or value_form == 'verbatim_symbol'
    decode = tokenizer.decode if tokenizer is not None and 'token_ids' in payload else None
    return CompiledUnitValue(unit_id, spec.kind, payload,
                             sum(t.numel() * t.element_size() for t in payload.values()) + int('token_ids' in payload),
                             replacement, decode)


def _check_budget(spec, compiled_units, n_slots):
    count = sum('private_a' in unit.payload for unit in compiled_units.values())
    if count > spec.residual_budget * n_slots:
        raise ValueError('Private rank-one residual budget exceeded')


def compute_layer_delta(layer_idx: int, x_in: Tensor, active_gains: Mapping[str, float],
                        compiled_units: Mapping[str, CompiledUnitValue], cursor_state: PrefixCursorState, *,
                        shared_basis: dict | None = None, spec: RouteSpec | None = None,
                        last_token_id: int | None = None,
                        after_whitespace: bool = True) -> tuple[Tensor, PrefixCursorState]:
    return compute_layer_delta_step(layer_idx, x_in, active_gains, compiled_units, cursor_state,
                                    shared_basis=shared_basis, spec=spec, last_token_id=last_token_id,
                                    after_whitespace=after_whitespace)[:2]


def compute_layer_delta_step(layer_idx: int, x_in: Tensor, active_gains: Mapping[str, float],
                             compiled_units: Mapping[str, CompiledUnitValue], cursor_state: PrefixCursorState, *,
                             shared_basis: dict | None = None, spec: RouteSpec | None = None,
                             last_token_id: int | None = None, after_whitespace: bool = True,
                             h_pre_lex: Tensor | None = None, active_queue: tuple[str, ...] = (),
                             locked_uid: str | None = None, k_pre_lex: Mapping[str, Tensor] | None = None,
                             gate_params: Any | None = None, suppress_lexical: bool = False,
                             suppress_all: bool = False, hedged_uids: Sequence[str] = (),
                             enable_semantic: bool = True, enable_copy: bool = True,
                             copy_authorized: CopyAuthorization | bool | None = None,
                             bank_view=None, user_token_hiddens=None
                             ) -> tuple[Tensor, PrefixCursorState, str | None]:
    spec = spec or RouteSpec('D')
    if shared_basis is None:
        raise ValueError('Provide a shared basis with the adapter topology')
    geometry = shared_basis['geometry']
    delta = x_in.new_zeros((*x_in.shape[:-1], geometry.hidden_size))
    if suppress_all:
        return delta, cursor_state, locked_uid
    if spec.kind == 'H':
        from .hyper_bridge import route_and_act
        if spec.hyper_artifact is None:
            raise ValueError('H requires hyper_artifact')
        if layer_idx in spec.hyper_artifact.net.hook_layers:
            delta = route_and_act(h_pre_lex, x_in, bank_view, 'current_norm', spec.hyper_artifact,
                                  layer_idx=layer_idx, user_token_hiddens=user_token_hiddens,
                                  action_enabled=False)[0]
        return delta, cursor_state, locked_uid
    legacy = not active_queue and locked_uid is None and gate_params is None and h_pre_lex is None
    if last_token_id is not None and spec.kind == 'D':
        units = compiled_units if legacy else {locked_uid: compiled_units[locked_uid]} if locked_uid else {}
        cursor_state = cursor_state.advance(last_token_id, units, after_whitespace=after_whitespace)
    if (spec.kind != 'D2L-Native' and layer_idx not in shared_basis['zone2_layers']) or not active_gains:
        return delta, cursor_state, locked_uid
    if spec.kind in ('A-W18', 'A0', 'D2L-Native'):
        key = f'layers.{layer_idx}.mlp.down_proj'
        factors = []
        for uid, gain in active_gains.items():
            payload = compiled_units[uid].payload
            low_rank = ({key: (payload[f'a:{layer_idx}'] * gain, payload[f'b:{layer_idx}'])}
                        if f'a:{layer_idx}' in payload else {})
            bias = ({key: (payload[f'bias_a:{layer_idx}'], payload[f'bias_b:{layer_idx}'])}
                    if f'bias_a:{layer_idx}' in payload else None)
            if low_rank or bias:
                factors.append((low_rank, bias))
        merged, bias = merge_unit_deltas(factors, mode='sum' if spec.kind == 'D2L-Native' else 'uass',
                                         gamma_spec=spec.uass_cap)
        if key in merged:
            a, b = merged[key]
            delta = F.linear(F.linear(x_in, a.to(x_in)), b.T.to(x_in))
        if isinstance(bias, dict) and key in bias:
            a, b = bias[key]
            delta = delta + F.linear(F.linear(x_in, a.to(x_in)), b.T.to(x_in)) * max(active_gains.values())
        return delta, cursor_state, locked_uid

    _check_budget(spec, compiled_units, len(compiled_units))
    lexical = [uid for uid in active_gains if spec.kind == 'D' and 'token_ids' in compiled_units[uid].payload]
    final_lex = spec.kind == 'D' and layer_idx == shared_basis['lex_layers'][-1]
    if final_lex and suppress_lexical:
        return delta, cursor_state, locked_uid
    last = x_in[..., -1:, :]
    rms = last.float().square().mean(dim=-1, keepdim=True).sqrt()
    hedged = set(hedged_uids)
    if locked_uid in hedged or locked_uid in cursor_state.released:
        locked_uid = None
    current = locked_uid or (active_queue[0] if active_queue else None)
    index = shared_basis['layer_positions'][layer_idx]
    calibrated = 'lex_alpha' in shared_basis
    def _has_step(uid):
        pos = cursor_state.positions.get(uid, 0)
        limit = len(_chain(compiled_units[uid].payload, cursor_state.variants.get(uid, 'bare')))
        return pos < limit or (calibrated and not legacy and pos == limit
                               and 'boundary_token_id' in compiled_units[uid].payload
                               and uid not in cursor_state.wrapped)

    if copy_authorized is not None and not isinstance(copy_authorized, (bool, CopyAuthorization)):
        raise TypeError('copy_authorized must be CopyAuthorization, bool, or None')
    copy_active = enable_copy and copy_authorized is not False
    candidates = [uid for uid in (lexical if legacy else active_queue)
                  if uid in lexical and uid not in hedged and uid not in cursor_state.released and _has_step(uid)]
    if enable_semantic:
        semantic = [
            uid for uid in active_gains
            if ((not copy_active and not final_lex) or uid not in lexical or uid in hedged)
            and 'edge_coefficients' not in compiled_units[uid].payload
        ]
        if (copy_active and not final_lex and current in lexical and current not in semantic
                and current not in cursor_state.released):
            chain_len = len(_chain(compiled_units[current].payload, cursor_state.variants.get(current, 'bare')))
            if cursor_state.positions.get(current, 0) < chain_len:
                semantic.append(current)
        a, b = shared_basis['a'][index], shared_basis['b'][index]
        if semantic:
            rows = torch.stack([
                compiled_units[uid].payload['c_concept' if (copy_active and uid in lexical) else 'c']
                for uid in semantic
            ])
            gains = rows.new_tensor([active_gains[uid] for uid in semantic])
            if 'vocab_basis' in shared_basis:
                residual = semantic_residual(last, rows, a, b, shared_basis['vocab_basis'], spec.uass_cap, gains=gains)
            else:
                c = gains @ rows
                c = c * (spec.uass_cap / c.norm().clamp_min(1e-12)).clamp(max=1.)
                residual = F.linear(F.linear(last, a.to(last)) * c.to(last), b.T.to(last))
            delta[..., -1:, :] += residual.to(delta)
        if hedged and gate_params is not None and gate_params.d_hedge is not None:
            gain = sum(active_gains[uid] for uid in hedged if uid in active_gains)
            delta[..., -1:, :] += (gain * rms * gate_params.d_hedge[index]).to(delta)
        for uid, gain in active_gains.items():
            payload = compiled_units[uid].payload
            if 'edge_roles' not in payload:
                continue
            role_bases = shared_basis['q_role_bases']
            for role_index, row in zip(payload['edge_roles'].tolist(), payload['edge_coefficients'], strict=True):
                role = EDGE_ROLES[role_index]
                q = role_bases[role]
                offset = sum(len(role_bases[name]) for name in EDGE_ROLES[:role_index])
                a_role = (a[role_index::len(EDGE_ROLES)][:len(q)] if 'lex_alpha' in shared_basis
                          else a[offset:offset + len(q)])
                projected = semantic_residual(last, row[:len(q)], a_role, None, q, spec.uass_cap)
                delta[..., -1:, :] += (gain * projected).to(delta)
        if (not final_lex and candidates and locked_uid is None and not cursor_state.positions
                and not cursor_state.released and gate_params is not None and gate_params.alpha_know > 0):
            delta[..., -1:, :] += (rms * gate_params.alpha_know * gate_params.d_know[index]).to(delta)
        for uid in active_gains if legacy else semantic:
            payload = compiled_units[uid].payload
            if 'private_a' in payload and uid not in hedged and (not copy_active or uid not in lexical or legacy and final_lex):
                delta[..., -1:, :] += (last @ payload['private_a'].to(last)).unsqueeze(-1) * payload['private_b'].to(last) * active_gains[uid]
        sub = delta[..., -1:, :].float()
        sub_norm = sub.norm(dim=-1, keepdim=True)
        max_norm = (sub.shape[-1] ** 0.5) * spec.uass_cap * rms.float() * max(1.0, float(geometry.down_proj_rms.get(layer_idx, 1.0)))
        if (sub_norm > max_norm).any():
            delta[..., -1:, :] = (sub * (max_norm / sub_norm.clamp_min(1e-12)).clamp(max=1.0)).to(delta)
    if not copy_active:
        return delta, cursor_state, locked_uid
    selected = locked_uid or next((uid for uid in candidates if cursor_state.positions.get(uid, 0) and not legacy), None)
    auth_atom = (
        copy_authorized.source_ref.atom_id
        if isinstance(copy_authorized, CopyAuthorization) and copy_authorized.source_ref.kind == 'MemoryLeaf'
        else None
    )
    if final_lex and not selected and auth_atom is not None:
        if auth_atom in candidates:
            if h_pre_lex is not None and gate_params is not None:
                h_norm = F.normalize(h_pre_lex.float() * geometry.rms_weight.float(), dim=-1)
                open_prob = float(torch.sigmoid(h_norm @ gate_params.w_open.to(h_norm) + gate_params.b_open.to(h_norm)))
                if open_prob >= 0.5:
                    selected = auth_atom
            else:
                selected = auth_atom
    elif final_lex and not selected and candidates and h_pre_lex is not None and gate_params is not None:
        h_norm = F.normalize(h_pre_lex.float() * geometry.rms_weight.float(), dim=-1)
        open_prob = float(torch.sigmoid(h_norm @ gate_params.w_open.to(h_norm) + gate_params.b_open.to(h_norm)))
        if open_prob >= 0.5:
            res = {uid: float((k_pre_lex[uid].to(h_norm) @ h_norm).max()) if k_pre_lex and uid in k_pre_lex
                   else 0. for uid in (*candidates, *cursor_state.released)}
            if (not cursor_state.released and 'is_probe' in compiled_units[candidates[0]].payload
                    and active_gains[candidates[0]] >= max(active_gains[u] for u in candidates)):
                selected = candidates[0]
            else:
                if cursor_state.released:
                    # A new slot needs a change of operation, even when both prototypes match command syntax.
                    previous = max(0., max(res[uid] for uid in cursor_state.released))
                    candidates = [uid for uid in candidates if res[uid] > previous]
                selected = max(candidates, key=lambda uid: active_gains[uid] + res[uid], default=None)
    elif final_lex and not selected and not legacy and candidates and h_pre_lex is None:
        selected = candidates[0]

    best = None
    for uid in (candidates if legacy else (selected,)) if final_lex else ():
        if uid not in lexical:
            continue
        unit, gain = compiled_units[uid], active_gains[uid]
        position = cursor_state.positions.get(uid, 0)
        variant = cursor_state.variants.get(uid, 'bare' if after_whitespace else 'spaced')
        chain = _chain(unit.payload, variant)
        priority = (position > 0, unit.lexical_replacement, gain)
        if position < len(chain) and (best is None or priority > best[0]):
            best = (priority, unit.payload, int(chain[position]))
        elif (best is None and calibrated and not legacy and position == len(chain)
              and 'boundary_token_id' in unit.payload and uid not in cursor_state.wrapped):
            best = ((True, unit.lexical_replacement, gain),
                    {'negative_ids': unit.payload['negative_ids'].new_empty(0)},
                    int(unit.payload['boundary_token_id'][0]))
    if best is not None:
        (_, _, gain), payload, token = best
        head = geometry.unembed_weight
        direction = head[token].float()
        calibrated = 'lex_alpha' in shared_basis
        if payload['negative_ids'].numel():
            beta = shared_basis['lex_neg_beta'][layer_idx] if calibrated else 0.25
            direction = direction - beta * head[payload['negative_ids'].long()].float().mean(0)
        if calibrated:
            direction = lexical_direction(direction, shared_basis['inverse_rms'],
                                          shared_basis['lex_alpha'][layer_idx],
                                          shared_basis['lex_scale_clip'])
        else:
            direction = direction * shared_basis['inverse_rms']
            direction = 0.25 * direction / direction.square().mean().sqrt().clamp_min(1e-6)
        delta[..., -1:, :] += (gain * geometry.down_proj_rms[layer_idx] * rms * direction).to(delta)
    return delta, cursor_state, selected if best is not None and not legacy else locked_uid


def compute_byte_ledger(spec: RouteSpec, shared_basis: dict, compiled_units: Mapping[str, CompiledUnitValue],
                        n_slots: int | None = None) -> ByteLedger:
    """Count tensor payloads and packed request bits, excluding frozen base weights."""
    count = len(compiled_units) if n_slots is None else n_slots
    if spec.kind == 'H':
        if spec.hyper_artifact is None:
            raise ValueError('H requires hyper_artifact')
        return ByteLedger(sum(t.nbytes for t in spec.hyper_artifact.net.state_dict().values()),
                          sum(unit.private_bytes for unit in compiled_units.values()), 0)
    _check_budget(spec, compiled_units, count)
    provider = ('a', 'b', 'inverse_rms') if spec.kind == 'D' else ('a', 'b') if spec.kind in ('B', 'A0') else ()
    shared = sum(shared_basis[name].numel() * shared_basis[name].element_size() for name in provider)
    if spec.kind in ('B', 'D') and 'vocab_basis' in shared_basis:
        shared += shared_basis['vocab_basis'].nbytes
    if spec.kind == 'D':
        if 'd_hedge' in shared_basis:
            shared += shared_basis['d_hedge'].numel() * shared_basis['d_hedge'].element_size()
        shared += sum(scale.element_size() for scale in shared_basis['geometry'].down_proj_rms.values())
        if 'lex_alpha' in shared_basis:
            shared += sum(t.nbytes for name in ('lex_alpha', 'lex_neg_beta')
                          for t in shared_basis[name].values()) + 8
        cursor_bits = sum(ceil(log2(max(len(unit.payload.get('token_ids', ())),
                                        len(unit.payload.get('spaced_token_ids', ()))) + 2))
                          for unit in compiled_units.values())
        cursor_bits += max(0, count - len(compiled_units))
        variants = sum('token_ids' in unit.payload for unit in compiled_units.values())
        request_bits = count + cursor_bits + variants
    else:
        request_bits = count
    return ByteLedger(shared, sum(unit.private_bytes for unit in compiled_units.values()), (request_bits + 7) // 8)
