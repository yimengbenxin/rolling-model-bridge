"""Provider-trained slot operators, Ω-aware reads, and read-only action observations."""

from collections import Counter
from dataclasses import dataclass, field, fields, replace
from hashlib import sha256
import json
from math import isfinite, log, log1p
import re
from typing import Any, Collection

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .sandbox_suites import assert_no_dim2_leakage

_LEX_TOK = re.compile(r'#[0-9a-f]{3,8}|[a-z0-9]+(?:-[a-z0-9]+)+|[a-z0-9]+|[\u4e00-\u9fff]')
_LEX_STOP = frozenset({
    'the', 'a', 'an', 'of', 'to', 'in', 'is', 'are', 'was', 'were', 'be', 'been', 'for', 'on', 'at', 'by', 'or',
    'and', 'with', 'from', 'as', 'it', 'its', 'that', 'this', 'what', 'when', 'where', 'who', 'which', 'how',
    'did', 'does', 'do', 'has', 'have', 'had', 'about', 'answer', 'concisely', 'directly', 'reply', 'only',
    'option', 'letter', 'please', 'current', 'date',
    'you', 'your', 'yours', 'yourself', 'me', 'my', 'mine', 'myself', 'we', 'us', 'our', 'they', 'them', 'their',
    'he', 'him', 'his', 'she', 'her', 'can', 'could', 'would', 'should', 'will', 'may', 'might', 'must', 'not',
    'if', 'so', 'but', 'because', 'while', 'into', 'out', 'up', 'over', 'after', 'before', 'then', 'than', 'too',
    'very', 'just', 'also', 'some', 'any', 'all', 'more', 'most', 'other', 'such',
    '的', '了', '是', '在', '我', '你', '他', '她', '吗', '呢',
    '啊', '请', '直接', '简短', '回答', '根据', '什么', '多少', '哪个', '哪些', '哪里', '何时', '是否', '能否',
})
_SEARCH_ASCII_STOP = frozenset(word for word in _LEX_STOP if word.isascii()) | frozenset(
    {'i', 'many', 'say', 'said', 'tell', 'told', 'mention', 'mentioned', 'quote', "what's", "who's", "where's", "when's",
     "how's", "it's", "that's", "there's", "i'm", "i've", "i'll", "i'd", "we're", "we've", "we'll",
     "we'd", "they're", "they've", "they'll", "they'd"}
)
_SEARCH_ASCII_TOKEN_RE = re.compile(r"#[0-9a-f]{3,8}|[a-z0-9]+(?:(?:-[a-z0-9]+)|(?:'[a-z0-9]+))*", re.I)
_SEARCH_QUOTE_CUE_RE = re.compile(
    r'原话|原文|逐字|\bverbatim\b|\bexact quote\b|\bremind me\b|之前跟我讲过|\bearlier about\b', re.I,
)
_SEARCH_QUOTE_MARK_RE = re.compile(r'["“”「」『』]|(?<![A-Za-z0-9])\'|\'(?![A-Za-z0-9])')
_SEARCH_TEMPORAL_RE = re.compile(
    r'\bwhen |\bwhat (?:date|time|year|month|day)\b|\bhow (?:long|many|much)\b|'
    r'什么时候|哪天|哪年|哪月|多久|多少|几次|几天', re.I,
)
_SEARCH_CHINESE_STOP = re.compile('|'.join(sorted(
    {word for word in _LEX_STOP if not word.isascii() and len(word) > 1} |
    {'我的', '你的', '他的', '她的', '说过', '说的'}, key=len, reverse=True)) +
    r'|(?<![\u4e00-\u9fff])[的了是在我你他她吗呢啊请]+|[的了是在我你他她吗呢啊请]+(?![\u4e00-\u9fff])')
ROLE_SUBJECTS = frozenset({'user', 'assistant', 'system', 'tool', 'participant'})
_ROLE_SUBJECTS = ROLE_SUBJECTS


def _rms_norm(x: Tensor) -> Tensor:
    return x * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True).clamp_min(1e-6)).to(x.dtype)


def _stem_en(token: str) -> str:
    if len(token) > 3 and token.isascii() and token.isalpha():
        s = re.sub(r'ies$', 'y', token)
        s2 = re.sub(r'(?:ing|ed|es|(?<!s)s)$', '', s)
        if len(s2) >= 3:
            s = s2
        if len(s) >= 4 and s.endswith('e'):
            s = s[:-1]
        if len(s) >= 4 and s[-1] == s[-2] and s[-1] not in 'lsz':
            s = s[:-1]
        return s
    return token


def _lex_terms(text: str) -> Counter:
    raw = _LEX_TOK.findall(str(text or '').lower())
    terms = [_stem_en(t) for t in raw if t not in _LEX_STOP and (len(t) > 1 or '\u4e00' <= t <= '\u9fff' or t.isdigit())]
    for t in raw:
        if '-' in t and not t.startswith('#'):
            parts = [s for s in t.split('-') if s]
            if len(parts) >= 2 and all(s.isalpha() and len(s) > 1 for s in parts):
                terms.extend(_stem_en(s) for s in parts if s not in _LEX_STOP)
    cjk = [t for t in raw if '\u4e00' <= t <= '\u9fff']
    for i in range(len(cjk) - 1):
        bg = cjk[i] + cjk[i + 1]
        if bg not in _LEX_STOP:
            terms.append(bg)
    return Counter(terms)


def extract_content_terms(text: str) -> tuple[str, ...]:
    return tuple(_lex_terms(text))


_SCENE_SPK_LINE_RE = re.compile(r'^(?:\[[^\]]+\]\s*)?([^:\[\]\n]{1,64}):\s*(.*)$')
_INTERROGATIVE_CLAUSE_RE = re.compile(r'[^.!?。！？;；\n]*[?？]')


_NEG_REPLY_PREFIX_RE = re.compile(r'^\s*(?:no\b|nope\b|nah\b|never\b|not\b|不|没|没有|从未)', re.I)
_SENT_SPLIT_RE = re.compile(r'(?<=[.!?])\s+|(?<=[。！？])\s*|\n+')
_1P_PLURAL_RE = re.compile(r"\b(?:we|we're|we've|we'll|our|ours|us|together)\b|我们|咱们|一起", re.I)
_2P_RE = re.compile(r"\b(?:you|you're|you've|you'll|your|yours|yourself)\b|你的|您的", re.I)
_SPEAKER_CLAUSE_SPLIT_RE = re.compile(
    r"(?:,|;|\s+—\s+|\s+-\s+)?\b(?:but|and|while|whereas|though|although|however|yet)\b|[，；](?:但是|但|不过|而且|而)",
    re.I,
)
_INTERROGATIVE_SENTENCE_PREFIX_RE = re.compile(
    r'^\s*(?:do|does|did|can|could|would|will|shall|is|are|was|were|have|has|had|should|what|which|who|when|where|why|how)\b'
    r'|^\s*(?:请问|是否)|^\s*(?:你|您)[^，,;；。！？?]*(?:吗|么|呢)[？?]\s*$', re.I,
)
_ENUMERATION_QUERY_RE = re.compile(
    r"\b(?:and|or|both|all|each|every|list|enumerate|include)\b|[,;，；、]|(?:以及|而且|分别|列出|全部|所有|每个|各自|哪些)",
    re.I,
)


def extract_interrogative_clauses(text: str) -> tuple[str, ...]:
    questions = []
    for clause in _INTERROGATIVE_CLAUSE_RE.findall(text):
        if not _INTERROGATIVE_SENTENCE_PREFIX_RE.match(clause):
            for boundary in re.finditer(_SPEAKER_CLAUSE_SPLIT_RE.pattern + r'|[,，]', clause, re.I):
                if _INTERROGATIVE_SENTENCE_PREFIX_RE.match(clause[boundary.end():]):
                    clause = clause[boundary.end():]
                    break
        if any(char.isalnum() for char in clause):
            questions.append(clause.strip())
    return tuple(questions)


def _parse_named_lines(text: str) -> list[tuple[frozenset[str], str]]:
    lines, cur_named = [], False
    for ln in (s.strip() for s in str(text or '').splitlines() if s.strip()):
        if m := _SCENE_SPK_LINE_RE.match(ln):
            spk_raw = m.group(1).strip()
            st = frozenset(extract_content_terms(spk_raw)) if spk_raw.casefold() not in ROLE_SUBJECTS else frozenset()
            cur_named = bool(st)
            if cur_named:
                lines.append((st, m.group(2).strip()))
        elif cur_named:
            lines[-1] = (lines[-1][0], f'{lines[-1][1]}\n{ln}')
    return lines


_MSG_ROLE_SUFFIX_RE = re.compile(r':(?:user_text|assistant_text|content)$', re.I)
_LEADING_TS_BRACKET_RE = re.compile(r'^\s*\[[^\]]+\]\s*')


def _slot_time_order(meta: 'SlotMeta') -> int:
    return int(meta.end_turn_id) if int(meta.end_turn_id) > 0 else int(meta.seq_order)


def _base_msg_ids(source_msg_id: str) -> frozenset[str]:
    raw = str(source_msg_id or '').strip()
    if not raw:
        return frozenset()
    items = [raw]
    if raw.startswith('['):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                items = [str(x or '').strip() for x in parsed]
        except ValueError:
            pass
    return frozenset(b for item in items if (b := _MSG_ROLE_SUFFIX_RE.sub('', item).strip()))


def _raw_slot_covers_atom(raw_meta: 'SlotMeta', atom_meta: 'SlotMeta') -> bool:
    return (raw_meta.track == 'ctx_stream' and atom_meta.track == 'kb_omega'
            and not _base_msg_ids(raw_meta.source_msg_id).isdisjoint(_base_msg_ids(atom_meta.source_msg_id)))


def _slot_speaker_term_docs(meta: 'SlotMeta', known_speakers=()) -> dict[frozenset[str], dict[str, int]]:
    slot_terms: Counter = Counter()
    matched: list[frozenset[str]] = []
    if meta.track == 'ctx_stream':
        subj_st = (frozenset(extract_content_terms(meta.subject_id))
                   if meta.subject_id.casefold() not in ROLE_SUBJECTS else frozenset())
        lines = _parse_named_lines(meta.claim_text) or (
            [(subj_st, str(meta.claim_text or '').strip())] if subj_st else [])
        if not lines:
            return {}
        lead_lines = _parse_named_lines(meta.lead_context_text)
        paired_lines = _parse_named_lines(meta.d2l_paired_text)
    elif meta.track == 'kb_omega':
        if not known_speakers:
            return {}
        raw_subj = (frozenset(extract_content_terms(meta.subject_id))
                    if meta.subject_id.casefold() not in ROLE_SUBJECTS and meta.subject_id != '当轮任务'
                    else frozenset())
        known_uniq = list(dict.fromkeys(ks for ks in known_speakers if ks))
        matched = [ks for ks in known_uniq if ks.issubset(raw_subj)]
        if not matched:
            return {}
        slot_terms = _lex_terms(meta.conflict_slot.replace('_', ' '))
        rest = _LEADING_TS_BRACKET_RE.sub('', str(meta.claim_text or '').strip())
        if rest.startswith(':'):
            pure_body = rest[1:].lstrip()
        else:
            parts = re.split(r':\s+', rest, maxsplit=1)
            if len(parts) == 2 and ('|' in parts[0]
                                    or frozenset(extract_content_terms(parts[0])) <= (raw_subj | frozenset(slot_terms))):
                pure_body = parts[1].strip()
            else:
                pure_body = rest
        subj_st = matched[0] if len(matched) == 1 else frozenset()
        lines = [(ks, pure_body) for ks in matched]
        lead_lines, paired_lines = [], []
    else:
        return {}
    slot_spks = list(dict.fromkeys(st for st, _ in lines if st))
    lead_spks = list(dict.fromkeys(st for st, _ in lead_lines if st))
    paired_spks = list(dict.fromkeys(st for st, _ in paired_lines if st))
    known_named_sts = list(dict.fromkeys((*slot_spks, *lead_spks, *paired_spks, *(ks for ks in known_speakers if ks))))
    spk_union = frozenset().union(*known_named_sts) if known_named_sts else frozenset()
    by_spk: dict[frozenset[str], Counter] = {}
    for idx, (st, body) in enumerate(lines):
        acc = by_spk.setdefault(st, Counter())
        acc.update(st)
        if idx > 0 and lines[idx - 1][0] != st and not _NEG_REPLY_PREFIX_RE.match(body):
            q_txt = ' '.join(extract_interrogative_clauses(lines[idx - 1][1]))
            acc.update({t: c for t, c in _lex_terms(q_txt).items() if t not in lines[idx - 1][0]})
        dyad_spks = known_named_sts if len(known_named_sts) == 2 else ()
        ctx_partners = list(dict.fromkeys(ost for ost in (*slot_spks, *lead_spks, *dyad_spks) if ost != st))
        for sent in (s.strip() for s in _SENT_SPLIT_RE.split(body)):
            if not sent:
                continue
            if sent.endswith(('?', '？')) and _INTERROGATIVE_SENTENCE_PREFIX_RE.match(sent):
                continue
            clauses = _SPEAKER_CLAUSE_SPLIT_RE.split(sent)
            if (len(clauses) < 2
                    or any(not (ct := _lex_terms(c)) or (spk_union and ct.keys() <= spk_union) for c in clauses)):
                clauses = [sent]
            for clause in clauses:
                clause = clause.strip()
                if not clause or clause.endswith(('?', '？')):
                    continue
                clause_terms = _lex_terms(clause)
                other_sts = [ost for ost in known_named_sts if ost != st and ost.issubset(clause_terms)]
                if _1P_PLURAL_RE.search(clause) or (other_sts and bool(st) and st.issubset(clause_terms)):
                    for ost in dict.fromkeys((*slot_spks, *other_sts)):
                        by_spk.setdefault(ost, Counter()).update(clause_terms)
                elif other_sts or (_2P_RE.search(clause) and ctx_partners):
                    for ost in (other_sts or ctx_partners):
                        by_spk.setdefault(ost, Counter()).update(clause_terms)
                else:
                    acc.update(clause_terms)
    if meta.track == 'kb_omega' and slot_terms:
        recipients = [k for k, cnt in by_spk.items() if cnt.keys() - spk_union] or matched
        for k in recipients:
            by_spk.setdefault(k, Counter()).update({t: c for t, c in slot_terms.items() if t not in (spk_union - k)})
    if paired_lines:
        for (lead_spk, question), (reply_spk, reply) in zip(paired_lines, paired_lines[1:]):
            if (reply_spk in slot_spks and lead_spk != reply_spk and question.endswith(('?', '？'))
                    and not _NEG_REPLY_PREFIX_RE.match(reply)):
                q_txt = ' '.join(extract_interrogative_clauses(question))
                q_terms = _lex_terms(q_txt)
                by_spk.setdefault(reply_spk, Counter()).update({t: c for t, c in q_terms.items() if t not in lead_spk})
    elif meta.lead_context_text and subj_st and not _NEG_REPLY_PREFIX_RE.match(lines[0][1]):
        lead_names = frozenset().union(*(ost for ost in lead_spks if ost != subj_st))
        q_src = [lb for _, lb in lead_lines] or [meta.lead_context_text]
        q_txt = ' '.join(q for src in q_src for q in extract_interrogative_clauses(src))
        by_spk.setdefault(subj_st, Counter()).update({t: c for t, c in _lex_terms(q_txt).items() if t not in lead_names})
    return {st: dict(cnt) for st, cnt in by_spk.items()}


ACTION_NAMES = ('DIRECT', 'COUNT', 'SEARCH', 'WINDOW', 'CLARIFY')
COUNT_UNITS = ('utterances', 'literal', 'messages', 'whole_messages')
MATCH_RULES = ('literal', 'normalized')
TIME_OPS = ('all', 'today', 'yesterday', 'explicit_range')
SPEAKER_REFS = ('user', 'assistant', 'all')
CONDITION_TYPES = ('充要', '充分', '必要', '都不是')


def sparsemax(z: Tensor, dim: int = -1) -> Tensor:
    shifted = z - z.amax(dim=dim, keepdim=True)
    ordered = shifted.sort(dim=dim, descending=True).values
    shape = [1] * z.ndim
    shape[dim] = z.shape[dim]
    k = torch.arange(1, z.shape[dim] + 1, device=z.device, dtype=z.dtype).reshape(shape)
    sums = ordered.cumsum(dim)
    support = (1 + k * ordered > sums).sum(dim=dim, keepdim=True)
    tau = (sums.gather(dim, support - 1) - 1) / support
    return (shifted - tau).clamp_min(0)


class _Entmax15(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, dim):
        shifted = (z - z.amax(dim=dim, keepdim=True)) / 2
        ordered = shifted.sort(dim=dim, descending=True).values
        shape = [1] * z.ndim
        shape[dim] = z.shape[dim]
        k = torch.arange(1, z.shape[dim] + 1, device=z.device, dtype=z.dtype).reshape(shape)
        mean = ordered.cumsum(dim) / k
        variance_sum = (ordered.square().cumsum(dim) - k * mean.square()).clamp_min(0)
        tau = mean - ((1 - variance_sum).clamp_min(0) / k).sqrt()
        support = (tau <= ordered).sum(dim=dim, keepdim=True)
        p = (shifted - tau.gather(dim, support - 1)).clamp_min(0).square()
        ctx.save_for_backward(p.sqrt())
        ctx.dim = dim
        return p

    @staticmethod
    def backward(ctx, grad):
        root, = ctx.saved_tensors
        weighted = grad * root
        return weighted - root * weighted.sum(ctx.dim, keepdim=True) / root.sum(ctx.dim, keepdim=True), None


def entmax15(z: Tensor, dim: int = -1) -> Tensor:
    return _Entmax15.apply(z, dim)


def fenchel_young_sparsemax_loss(z: Tensor, y: Tensor) -> Tensor:
    p = sparsemax(z).detach()
    return (z * (p - y)).sum(-1) + (y.square().sum(-1) - p.square().sum(-1)) / 2


class _EntmaxFY(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, y):
        p = entmax15(z)
        ctx.save_for_backward(p, y)
        return (z * (p - y)).sum(-1) + (y.pow(1.5).sum(-1) - p.pow(1.5).sum(-1)) * (4 / 3)

    @staticmethod
    def backward(ctx, grad):
        p, y = ctx.saved_tensors
        return grad.unsqueeze(-1) * (p - y), None


def fenchel_young_entmax15_loss(z: Tensor, y: Tensor) -> Tensor:
    return _EntmaxFY.apply(z, y)


def thin_qr_cap_operator(u_dec: Tensor, v_dec: Tensor, p_dec: Tensor, q_dec: Tensor,
                         g_dec: Tensor, gamma: float) -> tuple[Tensor, float]:
    if not isfinite(gamma) or gamma <= 0:
        raise ValueError('Spectral cap must be finite and positive')
    dtype = torch.float64 if u_dec.dtype == torch.float64 else torch.float32
    ra = torch.linalg.qr(v_dec.to(dtype) @ p_dec.to(dtype), mode='reduced').R
    rb = torch.linalg.qr(u_dec.to(dtype).T @ q_dec.to(dtype), mode='reduced').R
    sigma = torch.linalg.svdvals((ra * g_dec.to(dtype)) @ rb.T)[0]
    scale = (gamma / sigma.clamp_min(torch.finfo(dtype).tiny)).clamp(max=1)
    return g_dec.to(dtype) * scale, float(sigma.detach())


@dataclass(frozen=True)
class SlotMeta:
    slot_id: str
    track: str
    source_msg_id: str
    start_turn_id: int
    end_turn_id: int
    char_span: tuple[int, int] = (0, 0)
    seq_order: int = 0
    t_valid_from: str = ''
    t_valid_to: str = ''
    t_known: str = ''
    subject_id: str = ''
    conflict_slot: str = ''
    canonical_value: str = ''
    claim_text: str = ''
    scope_weight: float = 1.0
    confidence: float = 1.0
    condition_type: str = '都不是'
    event_kind: str = 'establish'
    proposition_root_key: str = ''
    linked_atom_ids: tuple[str, ...] = ()
    session_key: str = ''
    lead_context_text: str = ''
    d2l_paired_text: str = ''

    def __post_init__(self):
        for value in (getattr(self, f.name) for f in fields(self)):
            if isinstance(value, str):
                assert_no_dim2_leakage(value)
        for atom in self.linked_atom_ids:
            assert_no_dim2_leakage(atom)
        if self.track not in ('kb_omega', 'ctx_stream') or self.condition_type not in CONDITION_TYPES:
            raise ValueError('Unknown track or condition type')
        if not all(isfinite(v) and 0 <= v <= 1 for v in (self.scope_weight, self.confidence)):
            raise ValueError('Scope weight and confidence must be in [0, 1]')


@dataclass(frozen=True)
class SlotRecord:
    meta: SlotMeta
    keys: Tensor
    state_vec: Tensor
    p_q8: Tensor
    q_q8: Tensor
    p_scale: Tensor
    q_scale: Tensor
    layer_gains: Tensor
    core_kind: str = 'per_layer'
    d2l_a_q8: Tensor | None = None
    d2l_b_q8: Tensor | None = None
    d2l_a_scale: Tensor | None = None
    d2l_b_scale: Tensor | None = None
    d2l_a_bf16: Tensor | None = None
    d2l_b_bf16: Tensor | None = None
    eq_v_lex_bf16: Tensor | None = None
    eq_v_ctx_bf16: Tensor | None = None
    eq_q_bf16: Tensor | None = None
    eq_g_lex: Tensor | None = None
    eq_g_ctx: Tensor | None = None
    eq_ar_keys_bf16: Tensor | None = None
    eq_ar_next_bf16: Tensor | None = None

    @property
    def has_d2l(self):
        return self.d2l_a_bf16 is not None or self.d2l_a_q8 is not None

    @property
    def has_equivariant(self):
        return self.eq_v_lex_bf16 is not None

    @property
    def private_bytes(self):
        return sum(getattr(self, f.name).nbytes for f in fields(self) if isinstance(getattr(self, f.name), Tensor))


def dequantize_layer_factors(record, layer_idx, hook_layers) -> tuple[Tensor, Tensor, Tensor]:
    pos = tuple(hook_layers).index(layer_idx)
    p, q = record.p_q8.float() * record.p_scale, record.q_q8.float() * record.q_scale
    if record.core_kind == 'per_layer':
        p, q = p[pos], q[pos]
    elif record.core_kind != 'shared':
        raise ValueError('Unknown slot core kind')
    return p, q, record.layer_gains[pos]


@dataclass(frozen=True)
class EndogenousAction:
    action: str
    action_probs: dict[str, float]
    span_start_tok: int = 0
    span_end_tok: int = 0
    phrase: str = ''
    speaker_ref: str | None = None
    time_op: str = 'all'
    match_rule: str = 'literal'
    count_unit: str = 'utterances'


@dataclass(frozen=True)
class RouteAudit:
    selected_ids: tuple[str, ...]
    head_weights: tuple[float, ...]
    pi_weights: dict[str, float]
    p0_prime: float
    coarse_candidates: tuple[str, ...]
    omega_completed_ids: tuple[str, ...]


@dataclass(frozen=True)
class DualTrackBankView:
    slots: tuple[SlotRecord, ...]
    omega_valid_map: dict[str, bool]
    omega_edge_map: dict[tuple[str, str], bool]
    conflict_groups: dict[str, str]
    omega_watermark_seq: int = -1


def _evidence_key(meta):
    # An intra-message correction has its own span/order, even for the same proposition.
    return ((meta.proposition_root_key, meta.source_msg_id, meta.char_span, meta.seq_order)
            if meta.proposition_root_key and meta.source_msg_id else (meta.slot_id,))


class HyperBridgeNet(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, *, n_layers: int = 36,
                 tap_layers=(8, 17, 26), hook_layers=(18, 27, 35), hook_module='down_proj',
                 rank_shared=128, rank_slot=4, key_dim=64, d_model=128, read_heads=4,
                 core_kind='per_layer', gamma=1.0):
        super().__init__()
        self.validate_hook_target(hook_module)
        if (core_kind not in ('per_layer', 'shared') or not tap_layers or not hook_layers
                or any(i < 0 or i >= n_layers for i in (*tap_layers, *hook_layers))
                or min(hidden_size, intermediate_size, rank_shared, rank_slot, key_dim, read_heads) < 1
                or d_model < 4 or d_model % 4 or not isfinite(gamma) or gamma <= 0):
            raise ValueError('Invalid hyperbridge geometry, core kind, or cap')
        self.init_kwargs = dict(hidden_size=hidden_size, intermediate_size=intermediate_size, n_layers=n_layers,
                                tap_layers=tuple(tap_layers), hook_layers=tuple(hook_layers), hook_module=hook_module,
                                rank_shared=rank_shared, rank_slot=rank_slot, key_dim=key_dim, d_model=d_model,
                                read_heads=read_heads, core_kind=core_kind, gamma=gamma)
        for name, value in self.init_kwargs.items():
            setattr(self, name, value)
        self.tap_proj = nn.ModuleDict({str(i): nn.Linear(hidden_size, d_model) for i in tap_layers})
        self.position_anchors = nn.Parameter(torch.randn(8, d_model) * 0.02)
        self.prototype_queries = nn.Parameter(torch.randn(8, d_model) * 0.02)
        self.cross_attn = nn.MultiheadAttention(d_model, 4, dropout=0, batch_first=True)
        self.keys_head = nn.Linear(16 * d_model, 4 * key_dim)
        self.state_head = nn.Linear(16 * d_model + 8, 64)
        cores = len(hook_layers) if core_kind == 'per_layer' else 1
        self.core_head = nn.Linear(16 * d_model, 2 * cores * rank_shared * rank_slot)
        self.gain_head = nn.Linear(16 * d_model, len(hook_layers) * rank_slot)
        d_in = intermediate_size if hook_module.endswith('down_proj') else hidden_size
        self.u = nn.Parameter(torch.randn(len(hook_layers), rank_shared, d_in) / d_in ** 0.5)
        self.v = nn.Parameter(torch.randn(len(hook_layers), hidden_size, rank_shared) / rank_shared ** 0.5)
        self.query_proj = nn.Linear(hidden_size, key_dim)
        self.read_input = nn.Linear(key_dim + 64, d_model)
        self.null_state = nn.Parameter(torch.zeros(d_model))
        self.rel_order = nn.Linear(2, 1, bias=False)
        self.rel_attn = nn.MultiheadAttention(d_model, 4, dropout=0, batch_first=True)
        self.read_head = nn.Linear(d_model, read_heads)
        self.head_budget = nn.Linear(hidden_size, read_heads)
        self.override_head = nn.Linear(2 * d_model + key_dim, 2)
        self.atom_status = nn.Linear(2, 64, bias=False)
        self.atom_key = nn.Linear(key_dim, 64, bias=False)
        self.action_head = nn.Linear(hidden_size, len(ACTION_NAMES))
        self.span_head = nn.Linear(hidden_size, 2)
        self.span_query = nn.Linear(hidden_size, 2 * hidden_size)
        self.time_head = nn.Linear(hidden_size, len(TIME_OPS))
        self.match_head = nn.Linear(hidden_size, len(MATCH_RULES))
        self.count_head = nn.Linear(hidden_size, len(COUNT_UNITS))
        self.speaker_head = nn.Linear(hidden_size, len(SPEAKER_REFS))
        self.lex_weight = nn.Parameter(torch.tensor(2.0))
        self.d_ar = min(128, d_in)
        self.start_bias = nn.Parameter(torch.zeros(1))
        self.start_q = nn.Linear(d_in, 1, bias=False)
        nn.init.zeros_(self.start_q.weight)
        self.ar_q_a = nn.Linear(d_in, 16, bias=False)
        self.ar_q_b = nn.Linear(16, self.d_ar, bias=False)
        self.ar_k_tok = nn.Linear(d_model, self.d_ar, bias=False)
        nn.init.normal_(self.ar_q_a.weight, std=1.0 / d_in ** 0.5)
        nn.init.zeros_(self.ar_q_b.weight)
        nn.init.zeros_(self.ar_k_tok.weight)
        self.eq_pos_emb = nn.Parameter(torch.randn(256, d_model) * 0.12)
        self.eq_bi_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2)
        self.eq_bi_attn = nn.MultiheadAttention(d_model, 4, dropout=0, batch_first=True)
        self.write_queries = nn.Parameter(torch.randn(rank_slot, d_model) * 0.08)
        self.write_cond = nn.Linear(16 * d_model, rank_slot * d_model)
        self.write_queries_ctx = nn.Parameter(torch.randn(rank_slot, d_model) * 0.02)
        self.write_cond_ctx = nn.Linear(len(self.prototype_queries) * d_model + 8 * d_model, rank_slot * d_model)
        self.write_k = nn.Linear(d_model, d_model)
        self.eq_q_head = nn.Linear(16 * d_model, len(hook_layers) * rank_shared * rank_slot)
        self.eq_g_lex_head = nn.Linear(16 * d_model, len(hook_layers) * rank_slot)
        self.eq_g_ctx_head = nn.Linear(16 * d_model, len(hook_layers) * rank_slot)
        self.next_salience = nn.Linear(d_model, 1)
        self.begin_salience = nn.Linear(d_model, 1)
        self.tok_cond = nn.Linear(16 * d_model, d_model)
        self.gamma_ar = nn.Parameter(torch.tensor(3.0))
        self.temp_ar = nn.Parameter(torch.tensor(16.0))
        self.tau_ar = nn.Parameter(torch.tensor(0.28))
        gen_eq = torch.Generator().manual_seed(107)
        phi = torch.linalg.qr(torch.randn(d_in, self.d_ar, generator=gen_eq), mode='reduced').Q.T
        self.register_buffer('phi_ar', phi)
        self.phi_ar_delta = nn.Parameter(torch.zeros_like(phi))

    def effective_phi_ar(self, ref: Tensor) -> Tensor:
        return F.normalize(self.phi_ar.to(ref) + 0.10 * torch.tanh(self.phi_ar_delta.to(ref)), dim=-1)

    @staticmethod
    def validate_hook_target(name):
        if name.rsplit('.', 1)[-1] not in ('down_proj', 'o_proj'):
            raise ValueError('Only down_proj or o_proj hooks are allowed')

    def encode_chunk(self, tap_hiddens: dict[int, Tensor], meta: SlotMeta):
        ref = self.prototype_queries
        if any(i not in tap_hiddens or tap_hiddens[i].ndim != 2 or tap_hiddens[i].shape[-1] != self.hidden_size
               for i in self.tap_layers):
            raise ValueError('Tap hiddens differ from provider geometry')
        tokens = [self.tap_proj[str(i)](_rms_norm(tap_hiddens[i].to(ref))) for i in self.tap_layers]
        if any(t.ndim != 2 or not len(t) for t in tokens) or len({len(t) for t in tokens}) != 1:
            raise ValueError('Tap hiddens must be aligned nonempty token sequences')
        seq = torch.stack(tokens).mean(0)
        segments = torch.arange(len(seq), device=seq.device) * 8 // len(seq)
        kv = seq + self.position_anchors[segments]
        anchors = torch.stack([seq[min(i * len(seq) // 8, len(seq) - 1)] for i in range(8)])
        queries = torch.cat((anchors + self.position_anchors, self.prototype_queries))
        latent = _rms_norm(self.cross_attn(queries[None], kv[None], kv[None], need_weights=False)[0].flatten())
        extra = latent.new_tensor([meta.scope_weight, meta.confidence,
                                   *(float(meta.condition_type == c) for c in CONDITION_TYPES),
                                   float(meta.track == 'kb_omega'), float(meta.track == 'ctx_stream')])
        shape = (-1, self.rank_shared, self.rank_slot) if self.core_kind == 'per_layer' else (self.rank_shared, self.rank_slot)
        p, q = self.core_head(latent).chunk(2)
        return dict(keys=self.keys_head(latent).reshape(4, self.key_dim),
                    state_vec=self.state_head(torch.cat((latent, extra))),
                    p=p.reshape(shape), q=q.reshape(shape),
                    layer_gains=self.gain_head(latent).reshape(len(self.hook_layers), self.rank_slot))

    def encode_chunk_equivariant(self, tap_hiddens: dict[int, Tensor], meta: SlotMeta,
                                 e_tok: Tensor, dp_top: Tensor) -> dict[str, Tensor]:
        base = self.encode_chunk(tap_hiddens, meta)
        ref = self.prototype_queries
        top_tap = tap_hiddens[max(self.tap_layers)].to(ref)
        seq_len = len(top_tap)
        if (e_tok.ndim != 2 or dp_top.ndim != 2 or len(e_tok) != seq_len or len(dp_top) != seq_len
                or e_tok.shape[-1] != self.hidden_size or dp_top.shape[-1] != self.u.shape[-1]):
            raise ValueError('Equivariant token features or top pre-activations differ from slot/provider geometry')
        e_dev, dp_dev = e_tok.to(ref), dp_top.to(ref)
        tokens = [self.tap_proj[str(i)](_rms_norm(tap_hiddens[i].to(ref))) for i in self.tap_layers]
        seq = torch.stack(tokens).mean(0)
        pos_idx = torch.arange(seq_len, device=seq.device).clamp_max(len(self.eq_pos_emb) - 1)
        kv = seq + self.eq_pos_emb[pos_idx]
        kv = kv + F.silu(self.eq_bi_conv(kv.T[None])[0].T)
        kv = _rms_norm(kv + self.eq_bi_attn(kv[None], kv[None], kv[None], need_weights=False)[0][0])
        anchors = torch.stack([kv[min(i * seq_len // 8, seq_len - 1)] for i in range(8)])
        queries = torch.cat((anchors + self.position_anchors, self.prototype_queries))
        lat_eq = _rms_norm(self.cross_attn(queries[None], kv[None], kv[None], need_weights=False)[0].flatten())
        wq = self.write_queries + self.write_cond(lat_eq).reshape(self.rank_slot, -1)
        wq_ctx = self.write_queries_ctx + self.write_cond_ctx(lat_eq).reshape(self.rank_slot, -1)
        tok_h = kv + self.tok_cond(lat_eq)
        s_raw = torch.sigmoid(self.next_salience(tok_h).squeeze(-1))
        s_begin = torch.sigmoid(self.begin_salience(tok_h).squeeze(-1))
        s_b1 = torch.minimum(F.pad(s_raw[:-1], (1, 0)), F.pad(s_raw[1:], (0, 1)))
        s_b2 = (torch.minimum(F.pad(s_raw[:-2], (2, 0)), F.pad(s_raw[2:], (0, 2)))
                if seq_len >= 3 else torch.zeros_like(s_raw))
        s_next = torch.maximum(s_raw, torch.maximum(s_b1, 0.85 * s_b2))
        w_dt = torch.float64 if s_next.dtype == torch.float64 else torch.float32
        e_unit = F.normalize(e_dev.to(w_dt), dim=-1)
        off_diag = (((e_unit @ e_unit.T) - 0.95).clamp_min(0.0) / 0.05) * (
            1.0 - torch.eye(seq_len, device=e_unit.device, dtype=w_dt)
        )
        dup = (1.0 + off_diag @ s_next.to(w_dt)).clamp_min(1.0).to(s_next.dtype)
        wk_kv = self.write_k(kv)
        ptr_attn_ctx = ((wq_ctx @ wk_kv.T) / kv.shape[-1] ** 0.5).softmax(dim=-1)
        ptr_attn_lex = ((wq @ wk_kv.T) / kv.shape[-1] ** 0.5
                        + 4.5 * (s_begin - 0.5)[None, :] - torch.log(dup)[None, :]).softmax(dim=-1)
        v_lex = ptr_attn_lex @ e_dev
        v_ctx = ptr_attn_ctx @ _rms_norm(top_tap)
        h_cnt = len(self.hook_layers)
        eq_q = self.eq_q_head(lat_eq).reshape(h_cnt, self.rank_shared, self.rank_slot)
        eq_g_lex = self.eq_g_lex_head(lat_eq).reshape(h_cnt, self.rank_slot)
        eq_g_ctx = self.eq_g_ctx_head(lat_eq).reshape(h_cnt, self.rank_slot)
        e_next = torch.cat((e_dev[1:], e_dev.new_zeros((1, self.hidden_size))), dim=0)
        s_next_sh = torch.cat((s_next[1:], s_next.new_zeros(1)), dim=0)
        dp_hat = dp_dev / dp_dev.square().mean(dim=-1, keepdim=True).clamp_min(1e-8).sqrt()
        next_active = ((s_next_sh - 0.15) / 0.85).clamp(0.0, 1.0)
        span_end = (s_next >= 0.25) & (next_active == 0.0)
        base_gate = torch.sigmoid(16.0 * (s_next - 0.30))
        st_one = torch.ones_like(base_gate) + (base_gate - base_gate.detach())
        key_gate = torch.where(span_end, st_one, base_gate)[:, None]
        ar_keys = F.normalize(dp_hat @ self.effective_phi_ar(dp_hat).T + self.ar_k_tok(tok_h), dim=-1) * key_gate
        e_prev = torch.cat((e_dev.new_zeros((1, self.hidden_size)), e_dev[:-1]), dim=0)
        prev_active = torch.cat((s_next.new_zeros(1), ((s_next[:-1] - 0.15) / 0.85).clamp(0.0, 1.0)), dim=0)
        same_next = next_active * F.cosine_similarity(e_next, e_dev, dim=-1).clamp_min(0.0)
        same_prev = next_active * prev_active * F.cosine_similarity(e_next, e_prev, dim=-1).clamp_min(0.0)
        cur_pen = 0.45 + 0.30 * next_active
        prev_pen = 0.28 * next_active * prev_active
        ar_next = next_active[:, None] * (
            1.35 * e_next
            - (cur_pen * (1.0 - same_next))[:, None] * e_dev
            - (prev_pen * (1.0 - same_prev))[:, None] * e_prev
        )
        return dict(base, v_lex=v_lex, v_ctx=v_ctx, eq_q=eq_q, eq_g_lex=eq_g_lex,
                    eq_g_ctx=eq_g_ctx, ar_keys=ar_keys, ar_next=ar_next, s_next=s_next, s_begin=s_begin)

    def forward_read(self, h_probe: Tensor, bank_view: DualTrackBankView, *, query_text: str = ''):
        """Return differentiable raw logits, simplex reads, and post-Ω subprobabilities."""
        if h_probe.shape != (self.hidden_size,):
            raise ValueError('h_probe must be a single provider-width hidden state')
        h = _rms_norm(h_probe.to(self.query_proj.weight))
        query = F.normalize(self.query_proj(h), dim=-1)
        slots = bank_view.slots
        dense = torch.stack([(F.normalize(s.keys.to(query), dim=-1) @ query).amax() for s in slots]) if slots else query.new_empty(0)
        q_terms = extract_content_terms(query_text)
        q_term_set = frozenset(q_terms)
        bank_named_sts = {
            st for s in slots if q_terms and s.meta.track == 'ctx_stream'
            for st in (*([frozenset(extract_content_terms(s.meta.subject_id))] if s.meta.subject_id.casefold() not in ROLE_SUBJECTS else ()),
                       *(st for txt in (s.meta.claim_text, s.meta.lead_context_text) for st, _ in _parse_named_lines(txt))) if st
        }
        spk_maps = [_slot_speaker_term_docs(s.meta, bank_named_sts) for s in slots] if q_terms else []
        distinct_subjs = {st for sm in spk_maps for st in sm}
        all_subj_terms = frozenset().union(*distinct_subjs) if len(distinct_subjs) >= 2 else frozenset()
        q_subjs, q_topical = q_term_set & all_subj_terms, q_term_set - all_subj_terms
        scope_filter = 0 < sum(not st.isdisjoint(q_term_set) for st in distinct_subjs) < len(distinct_subjs)
        full_docs = [
            _lex_terms(f"{s.meta.subject_id} {s.meta.conflict_slot.replace('_', ' ')} {s.meta.claim_text}")
            for s in slots
        ] if q_terms else []
        idf = {t: log1p((len(full_docs) - (df := sum(t in d for d in full_docs)) + 0.5) / (df + 0.5)) for t in q_terms}
        docs, ineligible = [], [False] * len(slots)
        if q_terms and scope_filter:
            tot_target_df, tot_conflict_df = Counter(), Counter()
            speaker_rows = []
            for idx, smap in enumerate(spk_maps):
                target_cnt, conflict_cnt = Counter(), Counter()
                for st, cnt in smap.items():
                    (conflict_cnt if st.isdisjoint(q_subjs) else target_cnt).update(cnt)
                tot_target_df.update(t for t in q_topical if t in target_cnt)
                tot_conflict_df.update(t for t in q_topical if t in conflict_cnt)
                e_target = bool(target_cnt.keys() & q_topical) if q_topical else bool(target_cnt)
                e_conflict = bool(conflict_cnt.keys() & q_topical)
                subj_st = (frozenset(extract_content_terms(slots[idx].meta.subject_id))
                           if slots[idx].meta.subject_id.casefold() not in ROLE_SUBJECTS else frozenset())
                subj_spk = subj_st & all_subj_terms
                speaker_rows.append((target_cnt, e_conflict, bool(subj_spk) and subj_spk.isdisjoint(q_subjs), e_target))
            t_in = [t for t in q_topical if tot_target_df[t] + tot_conflict_df[t] > 0]
            max_in_idf = max((idf[t] for t in t_in), default=0.0)
            conflict_only_anchor = not any(tot_target_df.values()) and any(
                idf[t] >= 0.70 * max_in_idf and tot_conflict_df[t] for t in t_in)
            for idx, full_doc in enumerate(full_docs):
                target_cnt, e_conflict, explicit_other, e_target = speaker_rows[idx]
                if not t_in:
                    ineligible[idx] = explicit_other
                    docs.append(dict(target_cnt) if spk_maps[idx] else dict(full_doc))
                else:
                    ineligible[idx] = bool(spk_maps[idx]) and not e_target and (
                        e_conflict or explicit_other or conflict_only_anchor)
                    docs.append(dict(target_cnt) if e_target else ({} if ineligible[idx] else dict(full_doc)))
        elif q_terms:
            docs = [dict(fd) for fd in full_docs]
        lengths = [sum(doc.values()) for doc in (full_docs or docs)]
        track_lens: dict[str, list[int]] = {}
        for slot_s, l_val in (zip(slots, lengths, strict=True) if lengths else ()):
            track_lens.setdefault(slot_s.meta.track, []).append(l_val)
        avg_by_track = {tr: max(1., sum(ls) / len(ls)) for tr, ls in track_lens.items() if ls}
        evidence = []
        for slot_s, doc, length in (zip(slots, docs, lengths, strict=True) if lengths else ()):
            t_avg = avg_by_track.get(slot_s.meta.track, 1.)
            norm = 1.2 * (0.25 + 0.75 * length / t_avg)
            evidence.append({t: idf[t] * doc[t] * 2.2 / (doc[t] + norm) for t in q_terms if t in doc})
        denom = sum(v * 2.2 for v in idf.values()) or 1.
        lex_scores = query.new_tensor([sum(row.values()) / denom for row in evidence]) if q_terms else torch.zeros_like(dense)
        if q_terms and all_subj_terms:
            lex_scores = lex_scores * query.new_tensor([
                0.0 if (ineligible[i] or (bool(q_topical) and bool(spk_maps[i]) and evidence[i].keys() <= all_subj_terms)) else 1.0
                for i in range(len(slots))
            ])
        lex_w = self.lex_weight.clamp_min(0.0)
        # Per-query max-normalised lexical evidence with 0.20 noise floor: preserves CJK/EN strong matches while
        # preventing single-token accidental overlaps (0.06-0.14) on unanswerable queries from inflating to 1.0.
        lex_norm = lex_scores / lex_scores.max().detach().clamp_min(0.20) if len(slots) else lex_scores
        topical_lex_scores = query.new_tensor([
            sum(value for term, value in row.items() if term in q_topical) / denom for row in evidence
        ]) if q_terms else torch.zeros_like(dense)
        topical_lex_norm = (topical_lex_scores / topical_lex_scores.max().detach().clamp_min(0.20)
                            if len(slots) else topical_lex_scores)
        scores = dense + lex_w * lex_norm
        if any(ineligible):
            scores = scores.masked_fill(query.new_tensor(ineligible, dtype=torch.bool), -1e9)
        has_dual_tracks = ({s.meta.track for s in slots} >= {'kb_omega', 'ctx_stream'})
        if has_dual_tracks:
            kb_idxs = [i for i, s in enumerate(slots) if s.meta.track == 'kb_omega' and not ineligible[i]]
            ctx_idxs = [i for i, s in enumerate(slots) if s.meta.track == 'ctx_stream' and not ineligible[i]]
            kb_sem = sorted(kb_idxs, key=lambda i: float(scores[i].detach()), reverse=True)[:8]
            ctx_sem = sorted(ctx_idxs, key=lambda i: float(scores[i].detach()), reverse=True)[:8]
            semantic = sorted(set(kb_sem + ctx_sem), key=lambda i: float(scores[i].detach()), reverse=True)
            kb_rec = sorted((i for i in kb_idxs if float(scores[i].detach()) >= 0),
                            key=lambda i: _slot_time_order(slots[i].meta), reverse=True)[:8]
            ctx_rec = sorted((i for i in ctx_idxs if float(scores[i].detach()) >= 0),
                             key=lambda i: _slot_time_order(slots[i].meta), reverse=True)[:8]
            recent = sorted(set(kb_rec + ctx_rec), key=lambda i: _slot_time_order(slots[i].meta), reverse=True)
            idf_pools = ([(kb_idxs, kb_sem[0])] if kb_sem else []) + ([(ctx_idxs, ctx_sem[0])] if ctx_sem else [])
        else:
            semantic = [i for i in scores.topk(min(8, len(slots))).indices.tolist() if not ineligible[i]]
            recent = sorted((i for i in range(len(slots)) if not ineligible[i] and float(scores[i].detach()) >= 0),
                            key=lambda i: _slot_time_order(slots[i].meta), reverse=True)[:8]
            idf_pools = [(list(range(len(slots))), semantic[0])] if semantic else []
        candidates = set(semantic + recent)
        if idf_pools and len(q_terms) >= 2:
            similarity = dense.detach().tolist()
            for pool_idxs, lead_idx in idf_pools:
                uncovered = set(q_topical) - evidence[lead_idx].keys()
                for _ in range(4):
                    if not pool_idxs:
                        break
                    best = max(pool_idxs, key=lambda i: (
                        0.0 if ineligible[i] else sum(idf[t] for t in evidence[i] if t in uncovered),
                        similarity[i], _slot_time_order(slots[i].meta)))
                    gain_b = 0.0 if ineligible[best] else sum(idf[t] for t in evidence[best] if t in uncovered)
                    if not gain_b:
                        break
                    candidates.add(best)
                    uncovered.difference_update(evidence[best])
        coarse = tuple(slots[i].meta.slot_id for i in sorted(candidates))
        eligible = {s.meta.slot_id: i for i, s in enumerate(slots)
                    if s.meta.seq_order <= bank_view.omega_watermark_seq}
        completed = set()
        changed = True
        while changed:
            changed = False
            for (left, right), is_ov in bank_view.omega_edge_map.items():
                if (is_ov and left in eligible and right in eligible
                        and not ineligible[eligible[right]]
                        and eligible[left] in candidates and eligible[right] not in candidates):
                    candidates.add(eligible[right])
                    completed.add(right)
                    changed = True
        selected, seen = [], set()
        for i in sorted(candidates, key=lambda j: (_slot_time_order(slots[j].meta),
                                                   slots[j].meta.track == 'kb_omega',
                                                   slots[j].meta.seq_order, slots[j].meta.char_span)):
            identity = _evidence_key(slots[i].meta)
            if identity not in seen:
                selected.append(i)
                seen.add(identity)
        records = tuple(slots[i] for i in selected)
        atom_keys = {s.meta.slot_id: s.keys.to(query).mean(0) for s in slots}
        states = []
        for slot in records:
            linked = slot.meta.linked_atom_ids
            status = [sum(bank_view.omega_valid_map.get(a, True) for a in linked) / len(linked), 1.] if linked else [1., 0.]
            state = slot.state_vec.to(query) + self.atom_status(query.new_tensor(status))
            for atom in linked:
                if atom in atom_keys:
                    sign = 1 if bank_view.omega_valid_map.get(atom, True) else -1
                    state = state + sign * self.atom_key(atom_keys[atom]) / len(linked)
            states.append(self.read_input(torch.cat((F.normalize(slot.keys.to(query).mean(0), dim=-1) * query, state))))
        raw = torch.stack((self.null_state, *states))
        order = raw.new_tensor([0, *(_slot_time_order(s.meta) for s in records)])
        distance = order[:, None] - order[None, :]
        relative = torch.stack((distance.sign(), distance.abs().log1p()), -1)
        bias = self.rel_order(relative).squeeze(-1).clone()
        bias[0, :] = 0.0
        bias[:, 0] = 0.0
        attended = raw + self.rel_attn(raw[None], raw[None], raw[None], attn_mask=bias, need_weights=False)[0][0]
        prior = raw.new_tensor([
            0., *(-1e9 if ineligible[i] else (
                  max(-1., 0.5 * log(max(1e-3, slots[i].meta.scope_weight * slots[i].meta.confidence)))
                  if slots[i].meta.track == 'kb_omega' else 0.0)
                  for i in selected)
        ])
        rec_lex = torch.cat((raw.new_zeros(1), lex_norm[selected])) if selected else raw.new_zeros(1)
        def _tskey(meta: SlotMeta) -> tuple[str, str] | None:
            return (meta.track, meta.session_key) if meta.session_key else None

        head_lex, used_tops, used_sessions, comp_ids = [rec_lex], set(), set(), set()
        if selected:
            first_top = int(rec_lex[1:].argmax())
            used_tops.add(first_top)
            comp_ids.add(records[first_top].meta.slot_id)
            if tsk := _tskey(records[first_top].meta):
                used_sessions.add(tsk)
        is_enum = bool(_ENUMERATION_QUERY_RE.search(query_text))
        present = ({t for i in selected for t in evidence[i]} if q_terms else set()) & set(q_topical)
        if selected and len(q_terms) >= 2:
            total_idf = sum(idf.values())
            present_idf = sum(idf[t] for t in present)
            min_uncov = 0.15 if is_enum else 0.25
            min_single = 0.16 if is_enum else 0.30
            uncovered = set(present)
            top = first_top
            for _ in range(1, self.read_heads):
                uncovered.difference_update(evidence[selected[top]])
                if not present_idf or sum(idf[t] for t in uncovered) < min_uncov * present_idf:
                    break
                residual = [sum(v for t, v in evidence[i].items() if t in uncovered) for i in selected]
                top = max(range(len(selected)), key=residual.__getitem__)
                hit_terms = evidence[selected[top]].keys() & uncovered
                hit_idf = sum(idf[t] for t in hit_terms)
                if (not residual[top] or not hit_terms
                        or (len(hit_terms) == 1 and hit_idf < min_single * present_idf)
                        or (len(hit_terms) > 1 and hit_idf < (0.15 * present_idf if is_enum else max(0.20 * present_idf, 0.25 * total_idf)))):
                    break
                used_tops.add(top)
                comp_ids.add(records[top].meta.slot_id)
                if tsk := _tskey(records[top].meta):
                    used_sessions.add(tsk)
                peak = residual[top]
                head_lex.append(raw.new_tensor([0., *(v / peak for v in residual)]))
        focused_query = (len(present) >= 2 and present.issubset(evidence[selected[first_top]]) and not is_enum)
        max_active_heads = min(2 if focused_query else 4, self.read_heads)
        if selected and len(head_lex) < max_active_heads:
            ranked_sel = sorted(
                range(len(selected)),
                key=lambda k: (float(topical_lex_norm[selected[k]].detach()),
                               float(dense[selected[k]].detach()), _slot_time_order(records[k].meta)),
                reverse=True,
            )
            for k in ranked_sel:
                if len(head_lex) >= max_active_heads:
                    break
                tsk = _tskey(records[k].meta)
                same_track_focus = focused_query and records[k].meta.track == records[first_top].meta.track
                if (k in used_tops or ineligible[selected[k]] or tsk is None or tsk in used_sessions
                        or float(topical_lex_scores[selected[k]].detach()) < 0.16
                        or float(topical_lex_norm[selected[k]].detach()) < 0.55
                        or (same_track_focus and float(rec_lex[k + 1].detach()) < 0.75)):
                    continue
                alt = torch.cat((raw.new_zeros(1), topical_lex_norm[selected]))
                for m, rec in enumerate(records):
                    if m in used_tops or _tskey(rec.meta) in used_sessions:
                        alt[1 + m] = 0.0
                alt[1:] = alt[1:] / alt[1:].max().clamp_min(1e-6)
                used_tops.add(k)
                used_sessions.add(tsk)
                comp_ids.add(records[k].meta.slot_id)
                head_lex.append(alt)
        n_active_heads = len(head_lex)
        head_lex.extend([rec_lex] * (self.read_heads - n_active_heads))
        head_lex_t = torch.stack(head_lex)
        z_read = self.read_head(attended).T + prior + lex_w * head_lex_t
        p = sparsemax(z_read)
        weights = self.head_budget(h).softmax(-1)
        if n_active_heads > 1:
            active_u = weights.new_zeros(self.read_heads)
            active_u[:n_active_heads] = 1.0 / n_active_heads
            weights = 0.5 * weights + 0.5 * active_u
        validity = raw.new_tensor([bank_view.omega_valid_map.get(s.meta.slot_id, True)
                                   if s.meta.track == 'kb_omega' else True for s in records])
        survival, pairs = [], {}
        for i, old in enumerate(records):
            keep = raw.new_ones(())
            for j in range(i + 1, len(records)):
                new = records[j]
                a, b = old.meta, new.meta
                ga, gb = (bank_view.conflict_groups.get(m.slot_id, '') for m in (a, b))
                excluded = (bool(ga and gb and ga != gb) or bool(a.subject_id and b.subject_id and a.subject_id != b.subject_id)
                            or bool(a.conflict_slot and b.conflict_slot and a.conflict_slot != b.conflict_slot)
                            or _evidence_key(a) == _evidence_key(b)
                            or _raw_slot_covers_atom(a, b) or _raw_slot_covers_atom(b, a))
                edge = (a.slot_id, b.slot_id)
                modeled = (edge in bank_view.omega_edge_map and a.seq_order <= bank_view.omega_watermark_seq
                           and b.seq_order <= bank_view.omega_watermark_seq)
                if excluded:
                    omega = raw.new_zeros(())
                elif modeled:
                    omega = raw.new_tensor(float(bank_view.omega_edge_map[edge]))
                else:
                    logits = self.override_head(torch.cat((attended[i + 1], attended[j + 1], query)))
                    pairs[edge] = logits
                    omega = entmax15(logits)[1]
                keep = keep * (1 - omega)
            survival.append(keep)
        keep = torch.stack(survival) * validity if survival else raw.new_empty(0)
        pi = p[:, 1:] * keep
        p0_prime = p[:, 0] + (p[:, 1:] * (1 - keep)).sum(-1)
        rec_dense = dense[selected] if selected else raw.new_empty(0)
        rec_lex_only = lex_norm[selected] if selected else raw.new_empty(0)
        return dict(records=records, z_read=z_read, p=p, pi=pi, keep=keep,
                    dense_scores=rec_dense, lex_norms=rec_lex_only, p0_prime=p0_prime, head_weights=weights,
                    override_logits=pairs, coarse_logits=scores, coarse_candidates=coarse,
                    omega_completed_ids=tuple(sorted(completed)), complementary_ids=frozenset(comp_ids),
                    head_lex=head_lex_t, n_active_heads=int(n_active_heads),
                    record_topical_terms=tuple((frozenset(t for t in evidence[i] if t in q_topical)
                                                if q_terms else frozenset()) for i in selected),
                    idf=dict(idf))

    def forward_act(self, h_probe, user_token_hiddens=None):
        h = _rms_norm(h_probe.to(self.action_head.weight))
        tokens = h.new_empty(0, self.hidden_size) if user_token_hiddens is None else (
            _rms_norm(user_token_hiddens.to(h)) if len(user_token_hiddens) else h.new_empty(0, self.hidden_size)
        )
        pointers = self.span_head(tokens) + tokens @ self.span_query(h).reshape(2, -1).T / self.hidden_size ** 0.5
        return dict(action_logits=self.action_head(h), span_logits=pointers,
                    speaker_logits=self.speaker_head(h), time_logits=self.time_head(h),
                    match_logits=self.match_head(h), count_logits=self.count_head(h))


@dataclass(frozen=True)
class ProviderHyperArtifact:
    net: HyperBridgeNet
    geometry_sha256: str = ''
    d2l_ckpt_path: str = ''
    d2l_repo_dir: str = ''
    d2l_compiler: Any = field(default=None, repr=False, compare=False)
    d2l_bias_bank: dict[int, tuple[Tensor, Tensor]] | None = field(default=None, repr=False, compare=False)
    equivariant_extractor: Any = field(default=None, repr=False, compare=False)
    d2l_merge_mode: str = 'uass'
    d2l_demux_params: dict[str, float] | None = field(default=None, repr=False, compare=False)
    d2l_base_coadapt: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        expected = self.geometry_digest(self.net.hidden_size, self.net.intermediate_size, self.net.n_layers)
        if self.geometry_sha256 and self.geometry_sha256 != expected:
            raise ValueError('Hyper artifact geometry SHA mismatch')
        object.__setattr__(self, 'geometry_sha256', expected)

    def geometry_digest(self, hidden_size, intermediate_size, n_layers):
        geometry = dict(hidden_size=hidden_size, intermediate_size=intermediate_size, n_layers=n_layers,
                        tap_layers=self.net.tap_layers, hook_layers=self.net.hook_layers, hook_module=self.net.hook_module)
        return sha256(json.dumps(geometry, sort_keys=True).encode()).hexdigest()

    def validate_geometry(self, geometry, n_layers):
        if self.geometry_digest(geometry.hidden_size, geometry.intermediate_size, n_layers) != self.geometry_sha256:
            raise ValueError('Hyper artifact geometry SHA mismatch')


def save_hyper_artifact(artifact, path):
    torch.save(dict(init_kwargs=artifact.net.init_kwargs, state_dict=artifact.net.state_dict(),
                    geometry_sha256=artifact.geometry_sha256,
                    d2l_ckpt_path=artifact.d2l_ckpt_path, d2l_repo_dir=artifact.d2l_repo_dir,
                    d2l_merge_mode=artifact.d2l_merge_mode), path)


def load_hyper_artifact(path, map_location='cpu'):
    obj = torch.load(path, map_location=map_location, weights_only=True)
    net = HyperBridgeNet(**obj['init_kwargs']).to(map_location)
    net.load_state_dict(obj['state_dict'], strict=False)
    return ProviderHyperArtifact(net.eval().requires_grad_(False), obj['geometry_sha256'],
                                 obj.get('d2l_ckpt_path', ''), obj.get('d2l_repo_dir', ''),
                                 d2l_merge_mode=obj.get('d2l_merge_mode', 'uass'))


def attach_d2l_compiler(artifact: ProviderHyperArtifact, compiler: Any, *, merge_mode: str | None = None) -> ProviderHyperArtifact:
    """Bind a loaded D2LCompiler and cache its single shared bias bank once via its public interface."""
    bank = compiler.shared_bias_bank(artifact.net.hook_layers) if hasattr(compiler, 'shared_bias_bank') else {}
    raw_demux = getattr(compiler, 'demux_params', None)
    demux_params = (
        {k: float(v.detach().cpu()) if torch.is_tensor(v) else float(v) for k, v in raw_demux.items()}
        if raw_demux else None
    )
    return replace(
        artifact,
        d2l_compiler=compiler,
        d2l_bias_bank=dict(bank) if bank else None,
        d2l_merge_mode=str(merge_mode or getattr(compiler, 'merge_mode', None) or 'uass'),
        d2l_demux_params=demux_params,
        d2l_base_coadapt=getattr(compiler, 'base_coadapt', None),
    )


def attach_equivariant_extractor(artifact: ProviderHyperArtifact, extractor: Any) -> ProviderHyperArtifact:
    """Bind a base-agnostic (e_tok, dp_top) extractor built via ModelGeometry."""
    if not callable(extractor):
        raise TypeError('equivariant_extractor must be callable')
    return replace(artifact, equivariant_extractor=extractor)


def equivariant_slot_delta(net: HyperBridgeNet, pos: int, x: Tensor, *, p: Tensor, q: Tensor, g: Tensor,
                           v_lex: Tensor, v_ctx: Tensor, eq_q: Tensor, eq_g_lex: Tensor, eq_g_ctx: Tensor,
                           ar_keys: Tensor, ar_next: Tensor, lex_enabled: bool = True,
                           aux_out: list[dict] | None = None) -> Tensor:
    """Single authoritative stateless operator shared by differentiable training and inference."""
    if not 0 <= pos < len(net.hook_layers) or x.shape[-1] != net.u.shape[-1]:
        raise ValueError('Layer position or input width differs from provider geometry')
    work_x = x.to(dtype=torch.float64 if net.u.dtype == torch.float64 else torch.float32)
    u_l, v_l = net.u[pos].to(work_x), net.v[pos].to(work_x)
    base_op = (((work_x @ u_l.T) @ q.to(work_x)) * g.to(work_x)) @ p.to(work_x).T @ v_l.T
    rms_x = work_x.square().mean(dim=-1, keepdim=True).clamp_min(1e-8).sqrt()
    x_hat = work_x / rms_x
    u_unit = F.normalize(u_l, dim=-1)
    gate = (x_hat @ u_unit.T) @ eq_q[pos].to(work_x)
    ctx_eq = (gate * eq_g_ctx[pos].to(work_x)) @ v_ctx.to(work_x)
    scale_d = (64.0 / max(64, net.hidden_size)) ** 0.5
    cap_ctx = max(0.95, 1.5 * scale_d) * net.gamma
    ctx_rms = ctx_eq.square().mean(dim=-1, keepdim=True).clamp_min(1e-8).sqrt()
    bounded_ctx = ctx_eq * (cap_ctx * torch.tanh(ctx_rms / max(cap_ctx, 1e-6)) / ctx_rms)
    width_gain = (net.hidden_size / max(1, net.rank_shared)) ** 0.5
    is_top = pos == len(net.hook_layers) - 1
    if not is_top or (not lex_enabled and aux_out is None):
        return width_gain * base_op + bounded_ctx * rms_x
    lex_gate_raw = gate * eq_g_lex[pos].to(work_x)
    lex_eq = lex_gate_raw @ v_lex.to(work_x)
    lex_unit = lex_eq / lex_eq.square().mean(dim=-1, keepdim=True).clamp_min(1.0).sqrt()
    q_ar = F.normalize(
        x_hat @ net.effective_phi_ar(work_x).T + net.ar_q_b(net.ar_q_a(x_hat.to(net.ar_q_a.weight))).to(work_x),
        dim=-1,
    )
    ar_k = ar_keys.to(work_x)
    k_norm = ar_k.norm(dim=-1).clamp(0.0, 1.0)
    unit_k = ar_k / k_norm.clamp_min(1e-6).unsqueeze(-1)
    sim = q_ar @ unit_k.T + (k_norm - 1.0) * 1.2
    temp = net.temp_ar.to(work_x).clamp(6.0, 30.0)
    tau = net.tau_ar.to(work_x).clamp(0.18, 0.55)
    x_unit = F.normalize(work_x, dim=-1)
    start_logit = (
        0.5 * torch.tanh(lex_gate_raw.amax(dim=-1, keepdim=True) * 0.25)
        + 0.5 * torch.tanh(net.start_q(x_unit.to(net.start_q.weight)).to(work_x))
        + net.start_bias.to(work_x)
    )
    ar_logits = torch.cat((tau.expand(*sim.shape[:-1], 1) * temp, start_logit * temp, sim * temp), dim=-1)
    probs = ar_logits.softmax(dim=-1)
    if aux_out is not None:
        aux_out.append({'ar_logits': ar_logits})
    if not lex_enabled:
        return width_gain * base_op + bounded_ctx * rms_x
    ar_vec = probs[..., 2:] @ ar_next.to(work_x)
    ar_unit = ar_vec / ar_vec.square().mean(dim=-1, keepdim=True).clamp_min(1.0).sqrt()
    cap_lex = max(2.4, 10.0 * scale_d) * net.gamma
    u_lex = cap_lex * (probs[..., 1:2] * lex_unit + (0.45 * F.softplus(net.gamma_ar.to(work_x))) * ar_unit)
    u_rms = u_lex.square().mean(dim=-1, keepdim=True).clamp_min(1e-8).sqrt()
    bounded_lex = u_lex * (cap_lex * torch.tanh(u_rms / max(cap_lex, 1e-6)) / u_rms)
    return width_gain * base_op + (bounded_ctx + bounded_lex) * rms_x


@torch.no_grad()
def encode_slot(tap_hiddens: dict[int, Tensor], meta: SlotMeta, artifact: ProviderHyperArtifact) -> SlotRecord:
    net = artifact.net
    if artifact.d2l_compiler is not None:
        encoded = net.encode_chunk(tap_hiddens, meta)
        d2l_text = meta.d2l_paired_text or (
            f'{meta.lead_context_text}\n{meta.claim_text}' if meta.lead_context_text else meta.claim_text)
        fs, _ = artifact.d2l_compiler.encode_unit(d2l_text)
        factors = [fs[f'layers.{layer}.mlp.down_proj'] for layer in net.hook_layers]
        a_stack, b_stack = (torch.stack([v.detach().to(device='cpu', dtype=torch.float32) for v in side])
                            for side in zip(*factors, strict=True))
        a_scale, b_scale = (stack.abs().amax(dim=-1, keepdim=True).div(127.0).clamp_min(1e-8)
                            for stack in (a_stack, b_stack))
        a_q8, b_q8 = ((stack / scale).round().clamp(-127, 127).to(torch.int8)
                      for stack, scale in ((a_stack, a_scale), (b_stack, b_scale)))
        empty_i8 = torch.empty(0, dtype=torch.int8)
        empty_f = torch.empty(0, dtype=torch.float32)
        return SlotRecord(meta, encoded['keys'].detach().cpu(), encoded['state_vec'].detach().cpu(),
                          empty_i8, empty_i8, empty_f, empty_f, empty_f, net.core_kind,
                          d2l_a_q8=a_q8, d2l_b_q8=b_q8,
                          d2l_a_scale=a_scale, d2l_b_scale=b_scale)
    if artifact.equivariant_extractor is not None:
        seq_len = len(tap_hiddens[net.tap_layers[0]])
        e_tok, dp_top = artifact.equivariant_extractor(meta.claim_text, seq_len)
        encoded = net.encode_chunk_equivariant(tap_hiddens, meta, e_tok, dp_top)
    else:
        encoded = net.encode_chunk(tap_hiddens, meta)
    quantized, scales = [], []
    for factor in (encoded['p'], encoded['q']):
        scale = (factor.abs().amax(dim=(-2, -1), keepdim=True) / 127).clamp_min(torch.finfo(factor.dtype).tiny)
        quantized.append((factor / scale).round().clamp(-127, 127).to(torch.int8))
        scales.append(scale)
    record = SlotRecord(meta, encoded['keys'], encoded['state_vec'], *quantized, *scales,
                        encoded['layer_gains'], net.core_kind)
    gains = []
    for pos, layer in enumerate(net.hook_layers):
        p, q, g = dequantize_layer_factors(record, layer, net.hook_layers)
        gains.append(thin_qr_cap_operator(net.u[pos], net.v[pos], p, q, g, net.gamma)[0])
    eq_kw = {}
    if 'v_lex' in encoded:
        eq_kw = dict(
            eq_v_lex_bf16=encoded['v_lex'].detach().to(device='cpu', dtype=torch.bfloat16),
            eq_v_ctx_bf16=encoded['v_ctx'].detach().to(device='cpu', dtype=torch.bfloat16),
            eq_q_bf16=encoded['eq_q'].detach().to(device='cpu', dtype=torch.bfloat16),
            eq_g_lex=encoded['eq_g_lex'].detach().to(device='cpu', dtype=torch.float32),
            eq_g_ctx=encoded['eq_g_ctx'].detach().to(device='cpu', dtype=torch.float32),
            eq_ar_keys_bf16=encoded['ar_keys'].detach().to(device='cpu', dtype=torch.bfloat16),
            eq_ar_next_bf16=encoded['ar_next'].detach().to(device='cpu', dtype=torch.bfloat16),
        )
    return SlotRecord(meta, record.keys.detach().cpu(), record.state_vec.detach().cpu(),
                      *(t.detach().cpu() for t in quantized), *(t.detach().cpu() for t in scales),
                      torch.stack(gains).detach().cpu(), net.core_kind, **eq_kw)


def _cap_multislot_delta(net: HyperBridgeNet, pos: int, x: Tensor, out: Tensor, *, lex_enabled: bool) -> Tensor:
    rms_x = x.float().square().mean(dim=-1, keepdim=True).clamp_min(1e-8).sqrt()
    scale_d = (64.0 / max(64, net.hidden_size)) ** 0.5
    is_top = (pos == len(net.hook_layers) - 1) and lex_enabled
    base_env = (net.u.shape[-1] / max(1, net.rank_shared)) ** 0.5
    cap_mult = base_env + max(0.95, 1.5 * scale_d) + (max(2.4, 10.0 * scale_d) if is_top else 0.0)
    cap_layer = cap_mult * float(net.gamma) * rms_x
    out_rms = out.square().mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
    return out * (cap_layer / out_rms).clamp(max=1.0)


class DemuxDeltaCallable:
    """Lightweight ExitStack-bound delta callable pairing DemuxSlotController and ProviderBaseCoAdapter."""

    def __init__(self, ctrl: Any, base_model: Any = None, base_coadapt: Any = None, hidden_size: int = 0):
        self.ctrl = ctrl
        self.base_model = base_model
        self.base_coadapt = base_coadapt
        self.hidden_size = int(hidden_size)
        self._enabled_fn = None

    def set_prefill_window(self, is_final: bool) -> None:
        self.ctrl.set_prefill_window(bool(is_final))

    def bind_forward(self, stack, enabled_fn=None, *, resp_start: int | None = None) -> None:
        self._enabled_fn = enabled_fn
        if enabled_fn is None or enabled_fn():
            if self.base_coadapt is not None:
                stack.enter_context(self.base_coadapt.activate_for_model(self.base_model, active_mask=(True,)))
            self.ctrl.observe_forward(stack, resp_start=resp_start)

    def __call__(self, layer: int, x: Tensor, _h_pre_lex=None) -> Tensor:
        if self._enabled_fn is not None and not self._enabled_fn():
            return x.new_zeros((*x.shape[:-1], self.hidden_size))
        x_row = x.float().reshape(-1, x.shape[-1])
        out = self.ctrl.eval_layer(layer, x_row)
        if out is None:
            return x.new_zeros((*x.shape[:-1], self.hidden_size))
        return out.reshape(*x.shape[:-1], out.shape[-1]).to(x.dtype)


def prepare_active_slots(read_state: dict, artifact: ProviderHyperArtifact, device, *, max_active: int = 6,
                         receipt_sufficient: bool = False):
    """Materialize only active routed slots onto device once per turn; NULL read returns (None, ()).

    The learned read mixture head_weights @ pi (post-Ω, NULL mass excluded) is the single selection authority.
    D2L slots require total mass >= 0.5 and individual mass >= 0.22 * w_top (capped at 4); equivariant slots require >= 0.25 * w_top.
    """
    net = artifact.net
    mixture = (read_state['head_weights'] @ read_state['pi']).detach()
    active = sorted(
        [(float(w), rec) for w, rec in zip(mixture, read_state['records'], strict=True) if float(w) > 1e-4],
        key=lambda item: item[0], reverse=True,
    )
    if not active:
        return None, ()
    d2l_active = [(w, r) for w, r in active if r.has_d2l]
    eq_active = [(w, r) for w, r in active if r.has_equivariant]
    fac_active = [(w, r) for w, r in active if r.p_q8.numel() > 0]
    if active[0][1].has_d2l:
        if sum(w for w, _ in d2l_active) < 0.5:
            return None, ()
        tau_keep = 0.22 * d2l_active[0][0]
        chosen = [(w, r) for w, r in d2l_active if w >= tau_keep][:min(4, max(1, int(max_active)))]
        if not chosen or (receipt_sufficient and all(rec.meta.track == 'ctx_stream' for _, rec in chosen)):
            return None, ()
        w_top_chosen = chosen[0][0]
        layer_pos = {l: i for i, l in enumerate(net.hook_layers)}
        gpu_slots = []
        for idx_c, (w, rec) in enumerate(chosen):
            gain = 1.0 if idx_c == 0 else float((w / w_top_chosen) ** 0.5)
            if rec.d2l_a_bf16 is not None:
                gpu_slots.append((rec.d2l_a_bf16.to(device, dtype=torch.float32),
                                  rec.d2l_b_bf16.to(device, dtype=torch.float32) * gain))
                continue
            a = rec.d2l_a_q8.to(device, dtype=torch.float32) * rec.d2l_a_scale.to(device, dtype=torch.float32)
            b = rec.d2l_b_q8.to(device, dtype=torch.float32) * rec.d2l_b_scale.to(device, dtype=torch.float32) * gain
            gpu_slots.append((a, b))
        gpu_bias = ({l: (ba.to(device, dtype=torch.float32), bb.to(device, dtype=torch.float32))
                     for l, (ba, bb) in artifact.d2l_bias_bank.items()}
                    if artifact.d2l_bias_bank else {})
        if (artifact.d2l_merge_mode == 'demux_coh' and artifact.d2l_compiler is not None
                and all(a_all.shape[1] >= 24 for a_all, _ in gpu_slots)):
            from slot.units import DemuxSlotController, merge_unit_deltas

            unit_deltas = [
                ({f'layers.{l}.mlp.down_proj': (a_all[pos], b_all[pos]) for pos, l in enumerate(net.hook_layers)}, {})
                for a_all, b_all in gpu_slots
            ]
            merged_dict, _ = merge_unit_deltas(unit_deltas, mode='demux_coh', gamma_spec=1.05)
            ctrl = DemuxSlotController(
                artifact.d2l_compiler.base_model,
                {l: merged_dict[f'layers.{l}.mlp.down_proj'] for l in net.hook_layers},
                n_slots=len(gpu_slots),
                params=artifact.d2l_demux_params,
                layer_biases=gpu_bias or None,
            )
            return DemuxDeltaCallable(
                ctrl,
                base_model=artifact.d2l_compiler.base_model,
                base_coadapt=artifact.d2l_base_coadapt,
                hidden_size=net.hidden_size,
            ), tuple(rec.meta.slot_id for _, rec in chosen)
        if len(gpu_slots) == 1:
            merged_ab = [(gpu_slots[0][0][pos], gpu_slots[0][1][pos]) for pos in range(len(net.hook_layers))]
        else:
            from slot.units import merge_unit_deltas
            merged_dict, _ = merge_unit_deltas(
                [({f'layers.{l}.mlp.down_proj': (a_all[pos], b_all[pos]) for pos, l in enumerate(net.hook_layers)}, {})
                 for a_all, b_all in gpu_slots],
                mode=artifact.d2l_merge_mode, gamma_spec=1.05,
            )
            merged_ab = [(merged_dict[f'layers.{l}.mlp.down_proj'][0].to(torch.float32),
                          merged_dict[f'layers.{l}.mlp.down_proj'][1].to(torch.float32))
                         for l in net.hook_layers]

        def d2l_delta(layer: int, x: Tensor, _h_pre_lex=None) -> Tensor:
            pos = layer_pos.get(layer)
            if pos is None:
                return x.new_zeros((*x.shape[:-1], net.hidden_size))
            xf = x.float()
            ma, mb = merged_ab[pos]
            y = F.linear(F.linear(xf, ma), mb.T)
            if layer in gpu_bias:
                ba, bb = gpu_bias[layer]
                y = y + F.linear(F.linear(xf, ba), bb.T)
            return y.to(x.dtype)

        return d2l_delta, tuple(rec.meta.slot_id for _, rec in chosen)

    if active[0][1].has_equivariant:
        if sum(w for w, _ in eq_active) < 0.5:
            return None, ()
        w_top = eq_active[0][0]
        chosen_eq = [(w, rec) for w, rec in eq_active[:max(1, int(max_active))] if w >= 0.25 * w_top]
        if len(chosen_eq) == 1:
            gains_eq = [float(chosen_eq[0][0])]
        else:
            m_tot = min(1.0, sum(w for w, _ in chosen_eq))
            gains_eq = [float(m_tot * (max(w / max(w_top, 1e-6), 1e-8) ** 0.5)) for w, _ in chosen_eq]
        layer_pos = {l: i for i, l in enumerate(net.hook_layers)}
        gpu_eq = []
        for gain, (_, rec) in zip(gains_eq, chosen_eq, strict=True):
            per_layer_pqg = [tuple(t.to(device, dtype=torch.float32)
                                   for t in dequantize_layer_factors(rec, l, net.hook_layers))
                             for l in net.hook_layers]
            gpu_eq.append((
                gain, per_layer_pqg,
                rec.eq_v_lex_bf16.to(device, dtype=torch.float32),
                rec.eq_v_ctx_bf16.to(device, dtype=torch.float32),
                rec.eq_q_bf16.to(device, dtype=torch.float32),
                rec.eq_g_lex.to(device, dtype=torch.float32),
                rec.eq_g_ctx.to(device, dtype=torch.float32),
                rec.eq_ar_keys_bf16.to(device, dtype=torch.float32),
                rec.eq_ar_next_bf16.to(device, dtype=torch.float32),
            ))

        lex_on = not bool(receipt_sufficient)

        def eq_delta(layer: int, x: Tensor, _h_pre_lex=None) -> Tensor:
            pos = layer_pos.get(layer)
            if pos is None:
                return x.new_zeros((*x.shape[:-1], net.hidden_size))
            out = x.float().new_zeros((*x.shape[:-1], net.hidden_size))
            for gain, pqg_list, v_lex, v_ctx, eq_q, eq_gl, eq_gc, ar_k, ar_n in gpu_eq:
                p, q, g = pqg_list[pos]
                out = out + gain * equivariant_slot_delta(
                    net, pos, x, p=p, q=q, g=g, v_lex=v_lex, v_ctx=v_ctx,
                    eq_q=eq_q, eq_g_lex=eq_gl, eq_g_ctx=eq_gc, ar_keys=ar_k, ar_next=ar_n,
                    lex_enabled=lex_on,
                )
            if len(gpu_eq) > 1:
                out = _cap_multislot_delta(net, pos, x, out, lex_enabled=lex_on)
            return out.to(x.dtype)

        return eq_delta, tuple(rec.meta.slot_id for _, rec in chosen_eq)

    if not fac_active:
        return None, ()
    layer_pos = {l: i for i, l in enumerate(net.hook_layers)}

    def factored_delta(layer: int, x: Tensor, _h_pre_lex=None) -> Tensor:
        pos = layer_pos.get(layer)
        if pos is None:
            return x.new_zeros((*x.shape[:-1], net.hidden_size))
        work_x = x.to(dtype=torch.float64 if net.u.dtype == torch.float64 else torch.float32)
        delta = work_x.new_zeros((*x.shape[:-1], net.hidden_size))
        u, v = net.u[pos].to(work_x), net.v[pos].to(work_x)
        for w, rec in fac_active:
            p, q, g = dequantize_layer_factors(rec, layer, net.hook_layers)
            op_x = (((work_x @ u.T) @ q.to(work_x)) * g.to(work_x)) @ p.to(work_x).T @ v.T
            delta = delta + w * op_x
        return delta

    return factored_delta, tuple(rec.meta.slot_id for _, rec in fac_active)


def predict_action(h_probe: Tensor, artifact: ProviderHyperArtifact, *, rng=None,
                   user_token_hiddens=None, user_tokens=None, tokenizer=None, query_text: str = '',
                   seen_speakers: Collection[str] = ()) -> EndogenousAction:
    """Predict endogenous notebook/direct action and span directly from clean probe hidden states."""
    if isinstance(seen_speakers, (str, bytes)):
        raise TypeError('seen_speakers must be a collection of strings')
    try:
        speaker_names = tuple(seen_speakers)
    except TypeError as exc:
        raise TypeError('seen_speakers must be a collection of strings') from exc
    if any(not isinstance(name, str) for name in speaker_names):
        raise TypeError('seen_speakers must be a collection of strings')
    observed = artifact.net.forward_act(h_probe, user_token_hiddens)
    probs = observed['action_logits'].softmax(-1)
    chosen = int(probs.argmax()) if rng is None else int(torch.multinomial(probs, 1, generator=rng))
    span = observed['span_logits']
    start = int(span[:, 0].argmax()) if len(span) else 0
    end = start + int(span[start:, 1].argmax()) + 1 if len(span) else 0
    phrase = tokenizer.decode(user_tokens[start:end]) if tokenizer is not None and user_tokens is not None else ''
    q_txt = query_text or (tokenizer.decode(user_tokens) if tokenizer is not None and user_tokens is not None else '')
    action = ACTION_NAMES[chosen]
    time_op = TIME_OPS[int(observed['time_logits'].argmax())]
    match_rule = MATCH_RULES[int(observed['match_logits'].argmax())]
    count_unit = COUNT_UNITS[int(observed['count_logits'].argmax())]
    if action == 'SEARCH':
        verification_intent = bool(
            time_op != 'all'
            or _SEARCH_QUOTE_CUE_RE.search(q_txt)
            or (match_rule == 'literal' and _SEARCH_QUOTE_MARK_RE.search(q_txt))
            or _SEARCH_TEMPORAL_RE.search(q_txt)
        )
        if q_txt and not verification_intent:
            action = 'DIRECT'
        elif verification_intent:
            name_tokens = {word for name in speaker_names for word in name.split()}
            speaker_patterns = [
                (re.compile(re.escape(name), re.I) if re.search(r'[\u4e00-\u9fff]', name) else
                 re.compile(rf"(?<![A-Za-z0-9]){re.escape(name)}(?:['’]s)?(?![A-Za-z0-9])", re.I))
                for name in sorted(name_tokens, key=len, reverse=True)
            ]

            def clean_phrase(text: str) -> str:
                cleaned = text
                for pattern in speaker_patterns:
                    cleaned = pattern.sub(' ', cleaned)
                cleaned = _SEARCH_QUOTE_MARK_RE.sub(' ', _SEARCH_QUOTE_CUE_RE.sub(' ', cleaned))
                cleaned = _SEARCH_TEMPORAL_RE.sub(' ', cleaned)
                cleaned = _SEARCH_ASCII_TOKEN_RE.sub(
                    lambda match: ' ' if match.group().casefold() in _SEARCH_ASCII_STOP else match.group(), cleaned,
                )
                cleaned = ' '.join(_SEARCH_CHINESE_STOP.sub(' ', cleaned).split()).strip(',;，；、.!！?？:： ')
                return cleaned if any(char.isalnum() for char in cleaned) else ''

            phrase = clean_phrase(phrase) or clean_phrase(q_txt)
            if not phrase and time_op == 'all':
                action = 'DIRECT'
    elif action in {'COUNT', 'WINDOW'}:
        phrase = phrase.strip(' \t\n『』「」"\'“”‘’。？！?!') or q_txt
    speaker_choice = SPEAKER_REFS[int(observed['speaker_logits'].argmax())]
    return EndogenousAction(action, dict(zip(ACTION_NAMES, probs.detach().tolist())), start, end,
                            phrase, None if speaker_choice == 'all' else speaker_choice,
                            time_op, match_rule, count_unit)


def route_and_act(h_probe: Tensor, x_l: dict[int, Tensor] | Tensor, bank_view: DualTrackBankView,
                  purpose: str, artifact: ProviderHyperArtifact, rng=None, *, layer_idx=None,
                  user_token_hiddens=None, action_enabled=True, user_tokens=None, tokenizer=None,
                  read_state=None, query_text: str = '', receipt_sufficient: bool = False):
    net = artifact.net
    read = net.forward_read(h_probe, bank_view, query_text=query_text) if read_state is None else read_state
    mixture = read['head_weights'] @ read['pi']
    inputs = x_l if isinstance(x_l, dict) else {net.hook_layers[0] if layer_idx is None else layer_idx: x_l}
    has_rich_writer = any(r.has_d2l or r.has_equivariant for r in read['records'])
    ids = tuple(s.meta.slot_id for s in read['records'])
    selected_ids = ids
    if has_rich_writer:
        first_x = next(iter(inputs.values()))
        dfn, selected_ids = prepare_active_slots(read, artifact, first_x.device, receipt_sufficient=receipt_sufficient)
        deltas = {layer: (dfn(layer, x) if dfn is not None else x.new_zeros((*x.shape[:-1], net.hidden_size)))
                  for layer, x in inputs.items()}
    else:
        deltas = {}
        for layer, x in inputs.items():
            pos = net.hook_layers.index(layer)
            if x.shape[-1] != net.u.shape[-1]:
                raise ValueError('Layer input differs from provider geometry')
            work_x = x.to(dtype=torch.float64 if net.u.dtype == torch.float64 else torch.float32)
            delta = work_x.new_zeros((*x.shape[:-1], net.hidden_size))
            for gain, record in zip(mixture, read['records'], strict=True):
                p, q, g = dequantize_layer_factors(record, layer, net.hook_layers)
                u, v = net.u[pos].to(work_x), net.v[pos].to(work_x)
                operator_x = (((work_x @ u.T) @ q.to(work_x)) * g.to(work_x)) @ p.to(work_x).T @ v.T
                delta = delta + gain.to(work_x) * operator_x
            deltas[layer] = delta
    action = (predict_action(h_probe, artifact, rng=rng, user_token_hiddens=user_token_hiddens,
                             user_tokens=user_tokens, tokenizer=tokenizer, query_text=query_text)
              if action_enabled else EndogenousAction('DIRECT', {'DIRECT': 1.}))
    audit = RouteAudit(selected_ids, tuple(read['head_weights'].detach().tolist()), dict(zip(ids, mixture.detach().tolist())),
                       float((read['head_weights'] @ read['p0_prime']).detach()),
                       read['coarse_candidates'], read['omega_completed_ids'])
    return (deltas if isinstance(x_l, dict) else next(iter(deltas.values()))), action, audit
