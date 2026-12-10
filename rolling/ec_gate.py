"""Shared EC-Gate calibration, key compilation and token-level decisions."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from math import ceil
import re
from statistics import NormalDist

import torch
from torch import Tensor
from torch.nn import functional as F

from .sandbox_suites import assert_no_dim2_leakage
from .state_engine import CanonicalAction, check_or_strip_target_leakage, parse_canonical_action

_IQR_STD_FACTOR = 0.377693


@dataclass(frozen=True)
class GateCalibrationConfig:
    alpha: float = 0.05
    close_threshold: float = 0.5
    deadzone_beta: float = 4.0
    max_gain: float = 1.0
    lookahead_weight: float = 0.5
    def __post_init__(self):
        if not 0 < self.alpha < 1:
            raise ValueError('alpha must be in (0, 1)')
        if not 0 < self.max_gain < float('inf'):
            raise ValueError('max_gain must be positive and finite')
        if not 0 < self.deadzone_beta < float('inf'):
            raise ValueError('deadzone_beta must be positive and finite')


@dataclass(frozen=True)
class ProviderGateParams:
    center_mean: Tensor
    u_aniso: Tensor
    d_eff: float
    d_alien: Tensor
    d_know: Tensor
    alpha_know: float
    w_open: Tensor
    b_open: Tensor
    w_ahead: Tensor
    b_ahead: Tensor
    w_close_cal: Tensor | None = None
    b_close_cal: Tensor | None = None
    d_hedge: Tensor | None = None
    role_query_dirs: dict[str, Tensor] | None = None
    w_in: Tensor | None = None


@dataclass(frozen=True)
class GateKeyBank:
    unit_ids: tuple[str, ...]
    k_sem: Tensor
    k_emp: dict[str, Tensor]
    k_sat_tokens: dict[str, tuple[tuple[tuple[int, ...], ...], ...]]
    env_predicates: dict[str, str]
    weights: Tensor
    unit_info: dict[str, dict]
    q_subspaces: dict[str, Tensor]
    k_entity: dict[str, Tensor]
    k_pre_lex: dict[str, Tensor]
    is_lexical: dict[str, bool]
    decode: Callable[[Sequence[int]], str]
    # Unprojected workspace-cue token states; they condition each unit's null on its own workspace.
    cue_rows: dict[str, Tensor] = field(default_factory=dict)
    k_scoped: dict[str, Tensor] = field(default_factory=dict)


@dataclass(frozen=True)
class GateLatchState:
    latched: dict[str, int]
    probed_preds: frozenset[str] = frozenset()
    queue: tuple[str, ...] = ()
    locked_uid: str | None = None
    lock_start_idx: int = 0
    dwell_steps: int = 0
    rotations: tuple[tuple[str, int], ...] = ()
    entry_scores: tuple[float, ...] = ()
    read_purpose: str | None = None
    def with_locked(self, uid: str | None, cur_len: int) -> 'GateLatchState':
        return replace(self, locked_uid=uid, lock_start_idx=cur_len, dwell_steps=0)


@dataclass(frozen=True)
class GateStepDecision:
    active_gains: dict[str, float]
    next_latch: GateLatchState
    probe_needed: str | None
    close_prob: float
    max_raw_score: float
    lookahead_prob: float = 0.0
    active_queue: tuple[str, ...] = ()
    locked_uid: str | None = None
    hedged_uids: frozenset[str] = frozenset()
    read_purpose: str = 'current_norm'


@dataclass(frozen=True)
class ConformalThreshold:
    gamma_safe: float
    gamma_in: float
    theta_close: float
    n_cal_trajectories: int
    gamma_by_uid: dict[str, float] | None = None

    def __post_init__(self):
        if self.n_cal_trajectories < 1:
            raise ValueError('Provide at least one calibration trajectory')


def project_iso(hidden: Tensor, center_mean: Tensor, u_aniso: Tensor, w_in: Tensor | None = None) -> Tensor:
    c = hidden.to(center_mean) - center_mean
    if u_aniso.numel():
        c = c - (c @ u_aniso.T) @ u_aniso
    if w_in is not None:
        c = F.linear(c, w_in.to(c))
    return F.normalize(c, dim=-1)


def stripped_targets(text: str, targets: Sequence[str]) -> str:
    for target in targets:
        text = check_or_strip_target_leakage(text, target, strip=True)
    return text.strip()


def parse_gate_action(unit: dict) -> CanonicalAction:
    action = parse_canonical_action(unit)
    views = action.concept_views or tuple(unit.get('concept_views') or ())
    target = action.target_text
    if not target and not action.required_flags and unit.get('value_form') == 'verbatim_symbol':
        target = str(unit.get('canonical_value') or '')
    targets = (target, *action.required_flags)
    for view in views:
        assert_no_dim2_leakage(view)
        if stripped_targets(view, targets) != view.strip():
            raise ValueError('concept_views must not leak target_text')
    return replace(action, target_text=target, concept_views=views)


def _read_purpose(query_text: str | None, stream: Tensor, params: ProviderGateParams) -> str:
    text = (query_text or '').casefold()
    prior = (r'\b(?:previous|prior|historical|history|earlier|former|superseded)\b|'
             r'\b(?:first|initial)\s+(?:version|setting|configuration|policy)\b|'
             r'what\s+(?:was|were)\s+.*\b(?:before|previously)\b|之前|此前|历史|旧版|上一版|先前|最初|第一版')
    proposal = r'\b(?:candidate|proposal|proposed|considered|suggested|alternative|what if)\b|候选|提议|建议|考虑|备选|方案'
    if re.search(prior, text):
        return 'prior_norm'
    if re.search(proposal, text):
        return 'proposal'
    directions = (params.role_query_dirs or {}) if query_text is None else {}
    if directions:
        probe = F.normalize(stream.float() - params.center_mean.to(stream).float(), dim=-1)
        scores = {name: float(probe @ direction.to(probe)) for name, direction in directions.items()
                  if name in ('current_norm', 'prior_norm', 'proposal')}
        if scores:
            return max(scores, key=scores.get)
    return 'current_norm'


def _cause_observation(cause, observed_env, query_text: str | None = None):
    sources = list(observed_env.items()) if observed_env else []
    if query_text:
        sources.append(('__query__', query_text))
    if not cause or not sources:
        return False, False
    cause = cause.casefold()
    positive = False
    for key, value in sources:
        key, value = str(key).casefold(), str(value).strip().casefold()
        if key == cause:
            if value in ('false', 'no', '0', 'absent', 'missing', 'not present', '无', '没有', '不存在', '缺失'):
                return False, True
            positive |= value in ('true', 'yes', '1', 'present', 'observed', '有', '存在', '已观察')
        elif cause in value:
            escaped = re.escape(cause)
            if re.search(rf'(?:\bno |\bnot |\bwithout |¬|没有|不含|缺少|无){escaped}|'
                         rf'{escaped}\s*(?:is |was )?(?:absent|missing|not present|不存在|缺失)', value):
                return False, True
            positive |= value == cause or bool(re.search(rf'(?:\bhas |\bwith |存在|有){escaped}|'
                                                         rf'{escaped}\s*(?:is |was )?(?:present|存在)', value))
    return positive, False


class ECGate:
    def __init__(self, config: GateCalibrationConfig = GateCalibrationConfig()):
        self.config = config

    def fit_base(self, hidden: Tensor, close_labels: Tensor, *, hidden_user: Tensor | None = None,
                 provider_params: ProviderGateParams | None = None):
        """Fit clean closure labels and derive a neutral provider for synthetic callers."""
        if hasattr(self, 'provider_params'):
            raise RuntimeError('Base calibration is already fitted')
        if hidden.ndim != 2 or len(hidden) < 2 or close_labels.shape != (len(hidden),):
            raise ValueError('Calibration requires clean hidden rows and one closure label per row')
        hidden = hidden.float()
        user = hidden if hidden_user is None else hidden_user.to(hidden)
        if user.ndim != 2 or len(user) < 2 or user.shape[-1] != hidden.shape[-1]:
            raise ValueError('User calibration requires at least two probe-width rows')
        if provider_params is None:
            center = user.mean(0)
            _, _, axes = torch.linalg.svd(user - center, full_matrices=False)
            axes = axes[:min(4, len(user) - 1)]
            zeros = torch.zeros_like(center)
            provider_params = ProviderGateParams(center, axes, float(len(center)), zeros, zeros, 0.,
                                                 zeros, center.new_tensor([2.]), zeros, center.new_zeros(1))
        self.provider_params = provider_params
        features = self.project_iso(hidden)
        gram = features @ features.T
        labels = close_labels.to(gram) * 2 - 1
        self.close_bias = labels.mean()
        self.close_weight = features.T @ torch.linalg.solve(
            gram + torch.eye(len(features), device=gram.device) * 0.1, labels - self.close_bias)
    def project_iso(self, hidden: Tensor) -> Tensor:
        p = self.provider_params
        return project_iso(hidden, p.center_mean, p.u_aniso, p.w_in)

    def compile_bank(self, units: Sequence[dict], encode, tokenizer, *, encode_user=None,
                     encode_pre_lex=None) -> GateKeyBank:
        """Compile target-free entry keys and optional pre-lexical prototypes."""
        sem, emp, sat, env, info = [], {}, {}, {}, {}
        subspaces, entities, prototypes, lexical, cue_rows, scoped_keys = {}, {}, {}, {}, {}, {}
        cues = {}
        encode_user = encode_user or encode
        mean = self.provider_params.center_mean
        entry_dim = self.provider_params.w_in.shape[0] if self.provider_params.w_in is not None else mean.numel()
        for unit in units:
            action = parse_gate_action(unit)
            uid, text = unit['unit_id'], unit['rendered_text']
            pop = unit.get('population', '')
            cue = (action.entity_cue or unit.get('entity_cue') or unit.get('subject_id') or unit.get('workspace_id')
                   or (pop if pop != '当轮任务' else '')).strip()
            targets = (action.target_text, *action.required_flags)
            if action.concept_views:
                views = action.concept_views
                scoped_view = ''
            else:
                op_view = stripped_targets(action.domain, targets)
                claim_view = stripped_targets(unit['claim_text'], targets)
                views = (op_view,) if op_view else ((claim_view,) if claim_view else ())
                scoped_view = (f'For {cue}, {op_view}.' if cue and op_view else
                               (claim_view if op_view and claim_view and claim_view != op_view else ''))
            for material in (text, action.domain, cue, *views, *( (scoped_view,) if scoped_view else () )):
                assert_no_dim2_leakage(material)
            sem.append(encode(text))
            columns = mean.new_empty((entry_dim, 0))
            for view in views:
                vector = self.project_iso(encode_user(view))
                if columns.shape[1] == 0:
                    if vector.norm() >= 0.2:
                        columns = vector[:, None]
                else:
                    q, r = torch.linalg.qr(torch.column_stack((columns, vector)))
                    if q.shape[1] > columns.shape[1] and abs(r[-1, -1]) >= 0.2:
                        columns = q
            subspaces[uid] = columns
            if scoped_view:
                scoped_keys[uid] = self.project_iso(encode_user(scoped_view))
            if cue:
                if cue not in cues:
                    state = encode_user(cue).to(mean)
                    length = len(tokenizer.encode(cue, add_special_tokens=False))
                    cues[cue] = self.project_iso(state), state.expand(max(1, length), -1)
                entities[uid], cue_rows[uid] = cues[cue]
            if encode_pre_lex is not None and views:
                prompts = [view + separator for view in views
                           for separator in (('：', ' = ', '为') if any('\u4e00' <= ch <= '\u9fff' for ch in view)
                                             else (': ', ' = ', ' is '))]
                prototypes[uid] = F.normalize(torch.stack([encode_pre_lex(view).to(mean) for view in prompts]), dim=-1)
            if 'empirical_hidden' in unit:
                samples = torch.as_tensor(unit['empirical_hidden'], device=mean.device)
                emp[uid] = F.normalize(self.project_iso(samples).mean(0), dim=-1)
            flags = (*action.required_flags, action.target_text)
            sat[uid] = tuple(tuple({tuple(tokenizer.encode(prefix + flag, add_special_tokens=False))
                                    for prefix in ('', ' ')}) for flag in flags if flag)
            lexical[uid] = bool(sat[uid]) and unit.get('value_form') not in (
                'causal_clause_graph', 'persona_register')
            env[uid] = action.env_predicate
            relation = unit.get('R') or {}
            condition = unit.get('condition_type') or relation.get('type') or unit.get('root_type', '')
            cause = unit.get('root_cause') or relation.get('cause', '')
            if not cause and (root := re.search(r'^根因0：([^；\n]+)；', text, re.MULTILINE)):
                cause = root[1]
            epistemic = unit.get('epistemic_state') or unit.get('root_status', '')
            conflict = unit.get('conflict_key')
            family = (unit.get('attribute') or unit.get('conflict_slot') or
                      (conflict[1] if isinstance(conflict, tuple) else conflict) or action.domain)
            subject = unit.get('subject_id') or cue
            workspace = unit.get('workspace_id') or unit.get('factory') or next(
                (s.partition(':')[2] for s in unit.get('scopes', ()) if s.startswith('使用企业:')), pop)
            operation = next((s.removeprefix('操作:') for s in unit.get('scopes', ()) if s.startswith('操作:')), family)
            info[uid] = dict(unit, env_value=action.env_value, entity_cue=cue,
                             conflict_family=family, operation_scope=operation,
                             source_identity=(str(workspace), str(subject)), condition_type=condition.removesuffix('条件'),
                             root_cause=cause, epistemic_state=epistemic,
                             exec_valid=unit.get('exec_valid', True),
                             superseded=bool(unit.get('superseded', False)),
                             uncertain=unit.get('uncertain', False),
                             scope_roles=unit.get('scope_roles', {}))
        keys = self.project_iso(torch.stack(sem)) if sem else mean.new_empty((0, entry_dim))
        return GateKeyBank(tuple(info), keys, emp, sat, env, mean.new_tensor([u['weight'] for u in units]), info,
                           subspaces, entities, prototypes, lexical, tokenizer.decode, cue_rows, scoped_keys)
    def _stream_scores(self, hidden, bank):
        query = self.project_iso(hidden)
        raw = query @ bank.k_sem.T
        for index, uid in enumerate(bank.unit_ids):
            if uid in bank.k_emp:
                raw[..., index] = torch.maximum(raw[..., index], query @ bank.k_emp[uid])
        return raw, query
    def _project_windows(self, seq):
        windows = (seq.mean(0, keepdim=True) if len(seq) <= 16 else
                   torch.cat((F.avg_pool1d(seq.T[None], 16, stride=8, ceil_mode=True, count_include_pad=False)[0].T,
                              seq.mean(0, keepdim=True)), dim=0))
        q_wins = self.project_iso(windows)
        return q_wins, 1.5 * F.relu(q_wins @ self.provider_params.d_alien.to(q_wins) - 0.25)

    def _window_glrt(self, h_user_seq, bank, observed_env=None, *, query_text: str | None = None,
                     null_units=None):
        seq = torch.atleast_2d(h_user_seq)
        q_wins, alien_pen = self._project_windows(seq)
        q_tail = self.project_iso(seq[-min(len(seq), 8):].mean(0, keepdim=True)) if len(seq) else q_wins
        params = self.provider_params
        tail_alien = F.relu(q_tail @ params.d_alien.to(q_tail) - 0.25)
        # Cross-source rivalry is an inference decision. A unit's null must survive bank expansion.
        cue_scores = {uid: q_wins @ key for uid, key in bank.k_entity.items()} if null_units is None else {}
        grouped = {}
        for uid in cue_scores:
            info = bank.unit_info[uid]
            family = info.get('conflict_family')
            if family is not None:
                grouped.setdefault(family, {}).setdefault(info['source_identity'], []).append(uid)
        rivalry = {}
        for family, sources in grouped.items():
            source_scores = {source: torch.stack([cue_scores[uid] for uid in members]).amax(0)
                             for source, members in sources.items()}
            if len(source_scores) < 2:
                continue
            source_ids = tuple(source_scores)
            top, indices = torch.stack(tuple(source_scores.values())).topk(2, dim=0)
            for index, source in enumerate(source_ids):
                other = torch.where(indices[0] == index, top[1], top[0])
                rivalry[family, source] = source_scores[source], other
        scores, peak_indices = [], []
        units = bank.unit_ids if null_units is None else null_units
        for uid in units:
            q = bank.q_subspaces[uid]
            info = bank.unit_info[uid]
            if not q.numel():
                scores.append(q_wins.new_tensor(-torch.inf))
                peak_indices.append(q_wins.new_tensor(0, dtype=torch.long))
                continue
            if info.get('value_form') == 'persona_register':
                t_op = (q_tail @ q[:, 0]) if q.shape[1] == 1 else torch.linalg.vector_norm(q_tail @ q, dim=-1)
                scores.append((t_op - (q.shape[1] / max(params.d_eff, 16.)) ** 0.5 - 1.5 * tail_alien)[0])
                peak_indices.append(q_wins.new_tensor(len(q_wins) - 1, dtype=torch.long))
                continue
            raw_op = (q_wins @ q[:, 0]) if q.shape[1] == 1 else torch.linalg.vector_norm(q_wins @ q, dim=-1)
            s_op = raw_op - (q.shape[1] / max(params.d_eff, 16.)) ** 0.5
            if uid in bank.k_scoped:
                s_sc = (q_wins @ bank.k_scoped[uid]) - (1.0 / max(params.d_eff, 16.)) ** 0.5
                s_sub = torch.minimum(s_op, s_sc)
            else:
                s_sub = s_op
            condition, cause = info['condition_type'], info['root_cause']
            cause_pos = _cause_observation(cause, observed_env, query_text)[0]
            transfer = condition in ('充要', '充分', '必要', '都不是') and cause_pos
            rival_pen = torch.zeros_like(alien_pen)
            source = info['source_identity']
            family = info['conflict_family']
            if (family, source) in rivalry and not transfer:
                own, other = rivalry[family, source]
                rival_pen = F.relu(other - own - 0.15)
            local = s_sub if transfer else s_sub - alien_pen - rival_pen
            scores.append(local.max())
            peak_indices.append(local.argmax())
        peaks = torch.stack(peak_indices).tolist() if peak_indices else []
        return torch.stack(scores) if scores else q_wins.new_empty(0), dict(zip(units, peaks))
    def calibrate_conformal(self, trajectories, bank: GateKeyBank) -> ConformalThreshold:
        """Use one token grid per trajectory, with excluded target IDs for each probe row."""
        maxima = [[], []]
        by_uid = {uid: [] for uid in bank.unit_ids}
        groups, reference = {}, []
        params = self.provider_params
        base_shift = max(params.d_eff, 16.) ** -0.5
        radial_std = base_shift * 0.5 ** 0.5
        for i, uid in enumerate(bank.unit_ids):
            cue = bank.cue_rows.get(uid) if params.w_in is not None else None
            groups.setdefault(cue, []).append(i)
        for hidden, *user, targets in trajectories:
            seq = torch.atleast_2d(user[0] if user else hidden)
            raw, _ = self._stream_scores(hidden, bank)
            if len(targets) != len(hidden) or not len(hidden):
                raise ValueError('Calibration targets must align with hidden states')
            q, alien = self._project_windows(seq)
            # Canonical coordinates have RMS 1/sqrt(width); chi radial spread is base_shift/sqrt(2).
            reference.append((q * (q.shape[-1] ** 0.5 * radial_std) - base_shift - alien[:, None]).amax(0))
            entry = raw.new_empty(len(bank.unit_ids))
            for cue, indices in groups.items():
                units = [bank.unit_ids[i] for i in indices]
                sample = torch.cat((cue.to(seq), seq)) if cue is not None else seq
                entry[indices], _ = self._window_glrt(sample, bank, null_units=units)
            valid = torch.tensor([[uid not in step for uid in bank.unit_ids] for step in targets],
                                 device=raw.device, dtype=torch.bool)
            raw_null = raw.masked_fill(~valid, -float('inf'))
            entry_null = entry.expand_as(raw).masked_fill(~valid, -float('inf'))
            raw_max = raw_null.amax() if raw_null.numel() else raw.new_full((), -float('inf'))
            entry_max = entry_null.amax() if entry_null.numel() else raw.new_full((), -float('inf'))
            values = torch.cat((raw_max.reshape(1), entry_max.reshape(1),
                                entry_null.amax(0))).tolist()
            maxima[0].append(values[0])
            maxima[1].append(values[1])
            for uid, value in zip(bank.unit_ids, values[2:], strict=True):
                by_uid[uid].append(value)

        def order(n):
            return ceil((n + 1) * (1 - self.config.alpha))

        def quantile(values):
            k = order(len(values))
            return float('inf') if k > len(values) else sorted(values)[k - 1]

        def middle(rows):
            trim = len(rows) // 4
            return rows.sort(dim=0).values[trim:len(rows) - trim]

        safe, domain = (quantile(values) for values in maxima)
        nulls = {uid: [v for v in values if v != -float('inf')] for uid, values in by_uid.items()}
        gamma_by_uid = {uid: quantile(values) for uid, values in nulls.items()}
        n = len(reference)
        if 8 <= n and order(n) <= n:
            ref = torch.stack(reference).float()
            if len(ref.unique(dim=0)) >= 8:
                mid = middle(ref)
                # A biased validation set cannot shrink the signed spherical null (mean 0, variance 1/d).
                loc = max(float(mid.mean()), -base_shift)
                scale = max(float(mid.std(correction=0)) / _IQR_STD_FACTOR, radial_std)
                tail = float(ref.flatten().kthvalue(order(ref.numel())).values)
                z = max((tail - loc) / scale, NormalDist().inv_cdf(1 - self.config.alpha / 2))
                for uid, values in nulls.items():
                    if order(len(values)) > len(values):
                        continue
                    rank = bank.q_subspaces[uid].shape[1]
                    unit_mid = middle(torch.tensor(values, dtype=torch.float64))
                    emp_cut = float(unit_mid.mean()) + z * (float(unit_mid.std(correction=0)) / _IQR_STD_FACTOR)
                    iso_cut = (loc if rank <= 1 else loc + base_shift) + z * scale
                    gamma_by_uid[uid] = max(emp_cut, iso_cut)
        return ConformalThreshold(safe, domain, self.config.close_threshold, len(trajectories), gamma_by_uid)

    def step_gate(self, h_probe: Tensor, latch_state: GateLatchState, generated_ids: Sequence[int],
                  observed_env: Mapping[str, str], *, bank: GateKeyBank,
                  threshold: ConformalThreshold, h_user: Tensor | None = None,
                  has_generated: bool = False, h_user_seq: Tensor | None = None,
                  query_text: str | None = None) -> GateStepDecision:
        raw, query = self._stream_scores(h_probe, bank)
        entry, peaks = latch_state.entry_scores, {}
        if not has_generated or not entry:
            user = h_user_seq if h_user_seq is not None else h_user if h_user is not None else h_probe
            scored, peaks = self._window_glrt(user, bank, observed_env, query_text=query_text)
            entry = tuple(scored.tolist())
        params = self.provider_params
        stream = h_probe.to(query)
        purpose_stream = (h_user if h_user is not None else
                          h_user_seq.mean(dim=-2) if h_user_seq is not None else stream)
        purpose = latch_state.read_purpose or _read_purpose(query_text, purpose_stream, params)
        ahead = float(torch.sigmoid(stream @ params.w_ahead.to(stream) + params.b_ahead.to(stream)))
        close_logit = self.config.deadzone_beta * (query @ self.close_weight + self.close_bias)
        if params.w_close_cal is not None:
            close_logit = stream @ params.w_close_cal.to(stream)
            if params.b_close_cal is not None:
                close_logit += params.b_close_cal.to(stream)
        close = float(torch.sigmoid(close_logit))
        queue = list(latch_state.queue)
        locked, start, dwell = latch_state.locked_uid, latch_state.lock_start_idx, latch_state.dwell_steps
        rotations = dict(latch_state.rotations)
        target = locked or (queue[0] if queue else None)
        ids = tuple(generated_ids[start:])
        latched, gains = dict(latch_state.latched), {}
        probed, probe = latch_state.probed_preds, None
        weights = dict(zip(bank.unit_ids, bank.weights.tolist(), strict=True))
        scores = dict(zip(bank.unit_ids, zip(raw.tolist(), entry), strict=True))
        operations = {uid: (info['source_identity'], info['operation_scope']) for uid, info in bank.unit_info.items()}
        margins = {uid: domain - (threshold.gamma_by_uid or {}).get(uid, threshold.gamma_in)
                   for uid, (_, domain) in scores.items()}
        family_margins, probe_units = {}, set()
        for uid in scores:
            predicate = bank.env_predicates[uid]
            if predicate:
                info = bank.unit_info[uid]
                probe_key = (operations[uid], predicate)
                if info['env_value'] is None:
                    probe_units.add(probe_key)
                family_margins[probe_key] = max(margins[uid], family_margins.get(probe_key, -float('inf')))
        eligible, hedged, active_probes = [], set(), {}
        for uid, (score, _) in scores.items():
            weight = weights[uid]
            info = bank.unit_info[uid]
            condition, epistemic = info['condition_type'], info['epistemic_state']
            execution_valid = info.get('exec_valid', True)
            candidate = epistemic in {'candidate', 'contested', 'unknowable', 'corroborated_proposal', '候选'}
            proposal = candidate or info.get('event_kind') == 'proposal'
            superseded = (bool(info.get('superseded', False))
                          or epistemic in {'superseded', 'retracted'}
                          or info.get('event_kind') == 'retract')
            historical = (not execution_valid and not proposal) or superseded
            uncertain = candidate or bool(info.get('uncertain'))
            if (purpose == 'current_norm' and superseded or
                    purpose == 'prior_norm' and not historical or purpose == 'proposal' and not proposal):
                latched[uid] = 0
                continue
            _, cause_negative = _cause_observation(info['root_cause'], observed_env, query_text)
            should_hedge = (condition in ('必要', '都不是') or uncertain or
                            condition == '充分' and cause_negative or purpose != 'current_norm')
            requirements = (bank.k_sat_tokens[uid]
                            if bank.is_lexical[uid] and execution_valid and not should_hedge else ())
            predicate, env_value = bank.env_predicates[uid], info['env_value']
            is_probe = bool(predicate and env_value is None)
            probe_key = (operations[uid], predicate)
            missing = predicate and predicate not in observed_env
            margin = margins[uid] = family_margins.get(probe_key, margins[uid])
            mismatch = ((predicate in observed_env and observed_env[predicate] != env_value) or
                        (cause_negative and condition in ('充要', '必要')))
            closed = has_generated and not requirements and not is_probe and close >= threshold.theta_close
            if has_generated and uid == target and requirements:
                closed = all(any(_matches(ids, i, chain, bank.decode)
                                 for chain in variants for i in range(len(ids) - len(chain) + 1))
                             for variants in requirements)
            latched[uid] = int(not (closed or mismatch) and
                               (latched.get(uid, 0) or (not has_generated and margin > 0)))
            if not latched[uid]:
                continue
            if missing:
                if probe is None and predicate not in probed and (is_probe or probe_key not in probe_units):
                    probe = predicate
                    probed |= {predicate}
                if not is_probe:
                    continue
            if uid not in (threshold.gamma_by_uid or {}):
                margin = max(score - threshold.gamma_safe, margin)
            if requirements:
                margin += max(0.0, close - threshold.theta_close)
                margin += self.config.lookahead_weight * max(0.0, ahead - threshold.theta_close)
                eligible.append(uid)
                if is_probe and missing:
                    active_probes[uid] = operations[uid]
            if margin > 0:
                unit_gain = min(self.config.deadzone_beta * margin, self.config.max_gain)
                if requirements and not should_hedge:
                    unit_gain = max(unit_gain, 0.75 * self.config.max_gain)
                gains[uid] = unit_gain * weight
                if should_hedge:
                    hedged.add(uid)
        if active_probes:
            probing = set(active_probes.values())
            for u in eligible:
                if u not in active_probes and operations[u] in probing:
                    gains.pop(u, None)
                    latched[u] = 0
            eligible = [u for u in eligible if latched[u]]
        if not has_generated:
            queue = sorted(eligible, key=lambda uid: (-margins[uid], uid not in active_probes, peaks[uid], uid))
        else:
            queue = [uid for uid in queue if uid in eligible]
            if target is not None and target not in queue:
                locked, start, dwell = None, len(generated_ids), 0
            elif locked is None and queue and generated_ids:
                last_text = bank.decode(generated_ids[-1:])
                clause_end = (close >= threshold.theta_close or
                              any(ch in {'.', ',', ';', ':', '!', '?', '\n', '。', '，', '；', '：', '！', '？'}
                                  for ch in last_text))
                if clause_end:
                    uid = queue.pop(0)
                    if rotations.get(uid, 0) < len(queue) + 1:
                        queue.append(uid)
                        rotations[uid] = rotations.get(uid, 0) + 1
                    else:
                        latched[uid] = 0
                        gains.pop(uid, None)
                    start, dwell = len(generated_ids), 0
        next_latch = GateLatchState(latched, probed, tuple(queue), locked, start, dwell,
                                    tuple(rotations.items()), entry, purpose)
        return GateStepDecision(gains, next_latch, probe, close, float(raw.max()) if raw.numel() else 0., ahead,
                                next_latch.queue, locked, frozenset(hedged), purpose)


def _matches(ids, start, chain, decode):
    end = start + len(chain)
    if not chain or ids[start:end] != chain:
        return False
    text = decode(chain)
    target = text.strip()
    before = decode(ids[start - 1:start]) if start else ''
    numeric = bool(re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)', target))
    continuation = r'[\d.+-]' if numeric else r'[A-Za-z0-9_-]'
    if before and not text[:1].isspace() and re.search(continuation + r'$', before[-1]) and re.match(continuation, target):
        return False
    if not target or not numeric and not re.fullmatch(r'[A-Za-z0-9_-]', target[-1]):
        return bool(target)
    following = decode(ids[end:end + 1])
    return bool(following) and not re.match(continuation, following)
