"""输入：法规/SE 的 JSONL、法规 split、RPMB-Spec 校准家族和固定种子。
输出：records.json 的字段与元数据、questions.json 的 q/required/assertions、
samples.json 的 support/distractors/drop_support、split.json 和含 SHA-256 的 manifest.json。
断言与根因不匹配、锁定家族进入输入或无法构造替换记录时抛出 ValueError。
"""
import hashlib
import itertools
import json
import math
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from difflib import SequenceMatcher
from email.utils import parsedate_to_datetime
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
def text_lines(row, rca):
    src = row.get("source") or {}
    return f"来源：{src} | 状态：{row.get('status', '现行')}"

SEED = 20261117
KINDS = {'原子读取', '场景读取', '作用域内应用', '作用域外不应用'}
LOCKED = re.compile(r'GB\s*(?:6067|15603|4053)(?!\d)', re.I)
NUMBER_FIELD = (r'\d+(?:[.,:/-]\d+)*\s*(?:°\s*[CF]|[%％°℃℉]|[A-Za-z]+(?:/[A-Za-z]+)?|[\u4e00-\u9fff]{1,4})?'
                r'|[零〇一二两三四五六七八九十百千万亿]+\s*(?:亿元|万元|元|年|月|日|天|小时|分钟|秒|个|人|次|米|毫米|厘米|千克|公斤|吨|项|处|倍|％|%|度|级)')
NEGATION_FIELD = r'不得|不应|不能|禁止|严禁|不准|无须|\b(?:no|not|never|without|cannot)\b'
CONDITION_FIELD = r'(?:当|如果|若|除|仅在|只有|\bif\b|\bwhen\b|\bunless\b|\bexcept\b)[^，。；.;\n]*'
STATUS_FIELD = r'现行|已(?:被)?取代|current\b|superseded\b'

TRAIN_MICROS = 8
ROOT_SEPARATOR = '\n根因字段：'
RENDER_VERSION = 'native-memory-v5'
KAPPA_UNSTABLE = 0.6
KAPPA_UNKNOWABLE = 0.7
_ATTR_PATTERNS = (
    re.compile(r'[，,]\s*([^，,。.;；]+?)\s*定为'),
    re.compile(r',\s*([^,.]+?)\s+is set to\s+', re.I),
    re.compile(r'统一规定[：:]\s*([^：:。]+?)\s*为'),
    re.compile(r'specifies\s+([^.]+?)\s+as\s+', re.I),
    re.compile(r'(?:严禁|允许)\s*([^。；;]+)'),
    re.compile(r'\b(?:prohibits|allows)\s+([^.;]+)', re.I),
)
_VALID_CURRENT = frozenset({'现行', '已取代'})
_VALID_COND_TYPES = frozenset({'充要', '充分', '必要', '都不是'})
_VALID_ROOT_STATUS = frozenset({'已识别', '候选', '根因未识别'})
_VALID_ROOT_CONF = frozenset({'高', '中', '低', '不可知'})
_VALID_CTX_STATUS = frozenset({'可信', '不可知'})


def training_batch(samples, step, *, stream=False):
    """按零起点训练步重放本步的样本抽取。"""
    if stream:
        return iter(samples[step * TRAIN_MICROS:(step + 1) * TRAIN_MICROS])
    return (random.Random(20261117 + step * TRAIN_MICROS + micro).choice(samples) for micro in range(TRAIN_MICROS))


def read_lines(path):
    with path.open(encoding='utf-8') as source:
        return [json.loads(line) for line in source
                if line.strip() and 'major-hazards' not in line]


def split_families(regs, threads):
    """整法规库及同源、重复 SE 线程留在同一侧；输出家族 ID 集。"""
    rng = random.Random(SEED)
    counts = Counter(row['library_id'] for row in regs)
    libraries = sorted(counts)
    rng.shuffle(libraries)
    choices = [c for n in range(1, len(libraries)) for c in itertools.combinations(libraries, n)
               if .15 <= sum(counts[x] for x in c) / len(regs) <= .20]
    held_regs = set(min(choices, key=lambda c: abs(sum(counts[x] for x in c) / len(regs) - .175)))
    parent = {t['id']: t['id'] for t in threads}
    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def join(a, b):
        parent[root(a)] = root(b)
    seen = {}
    assertions = []
    for thread in threads:
        for source in [('q', thread['question_id']), *[('q', x) for x in thread['duplicate_ids']],
                       *[('a', x) for x in thread['answer_ids']]]:
            key = (thread['site'], *source)
            if key in seen:
                join(thread['id'], seen[key])
            seen[key] = thread['id']
        for row in thread['assertions']:
            text = ' '.join(re.findall(r'\w+', row['Y'].lower()))
            assertions.append((thread['id'], text, set(text.split())))
    # 同源标记之外，文本高度近同的断言也不能跨越线程划分。
    for i, (a, text, words) in enumerate(assertions):
        for b, other, other_words in assertions[i + 1:]:
            if a == b or root(a) == root(b) or min(len(text), len(other)) < 40:
                continue
            if len(words & other_words) / len(words | other_words) >= .8 and SequenceMatcher(None, text, other, autojunk=False).ratio() >= .9:
                join(a, b)
    groups = defaultdict(list)
    for t in threads:
        groups[root(t['id'])].append(t)
    ordered = list(groups.values())
    rng.shuffle(ordered)
    # 子集和选择使留出的断言数最接近 17.5%，并保持完整线程组。
    targets = {0: []}
    for group in ordered:
        size = sum(len(t['assertions']) for t in group)
        for total, selected in list(targets.items())[::-1]:
            targets.setdefault(total + size, selected + [group])
    count = sum(len(t['assertions']) for t in threads)
    eligible = [n for n in targets if .15 <= n / count <= .20]
    best = min(eligible, key=lambda n: abs(n / count - .175))
    held_threads = {t['id'] for group in targets[best] for t in group}
    return held_regs, held_threads


def field_values(*values):
    fields = []
    for value in values:
        if value is None or value == '' or value == []:
            continue
        if not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        if value not in fields:
            fields.append(value)
    return fields


def root_fields(rca, root_status, time_fields):
    """根因字段投影。time_fields 是同一断言已序列化的时间及有效状态字段。"""
    relation = rca.get('R') or {}
    return [field_values(rca.get('Y')),
            field_values(*(relation.get(k) for k in ('predicate', 'type', 'basis', 'forward', 'backward',
                                                    'distinguishability', 'status')), root_status),
            field_values(*(rca.get(k) for k in ('counter_conditions', 'inferences', 'missing_facts'))),
            field_values(rca.get('population')), field_values(rca.get('background'), rca.get('context')), time_fields]


def _extract_attribute(rec, root, orig):
    meta = rec['metadata']
    for cand in (meta.get('attribute'), rec.get('attribute'), rec.get('attr')):
        if isinstance(cand, str) and cand.strip():
            return _norm_space(cand)
    for pat in _ATTR_PATTERNS:
        m = pat.search(orig)
        if m:
            return _norm_space(m.group(1))
    cause = root.get('R') if isinstance(root.get('R'), dict) else None
    if cause and str(cause.get('predicate') or '').strip():
        return _norm_space(str(cause['predicate']))
    source = rec.get('source') or {}
    if source.get('article'):
        title = source.get('title') or ''
        return _norm_space(f"{title}:{source['article']}" if title else str(source['article']))
    if len(rec.get('fields', ())) > 1 and rec['fields'][1]:
        return _norm_space(str(rec['fields'][1][0]))
    return _norm_space(orig)


def _sync_root_scope_weights(bindings, root):
    if not isinstance(root, dict) or not isinstance(root.get('scopes'), list):
        return
    w_map = {b['scope']: b['w'] for b in bindings if isinstance(b, dict) and 'scope' in b and 'w' in b}
    for sc in root['scopes']:
        if isinstance(sc, dict) and 'type' in sc and 'value' in sc and 'w' in sc:
            sk = f"{sc['type']}:{sc['value']}"
            if sk in w_map:
                sc['w'] = w_map[sk]


def _validate_bindings_positive(bindings):
    if not isinstance(bindings, list) or not bindings:
        raise ValueError('metadata.bindings 必须为非空列表')
    for b in bindings:
        if not isinstance(b, dict) or 'w' not in b or isinstance(b['w'], bool):
            raise ValueError('binding 缺少有效权重 w')
        try:
            w = float(b['w'])
        except (TypeError, ValueError) as error:
            raise ValueError(f"binding 权重非数值：{b['w']}") from error
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(f'binding 权重必须为有限正数：{w}')


def _has_serialized_instability(rec):
    fields = rec.get('fields')
    if not isinstance(fields, list) or len(fields) <= 5 or not isinstance(fields[5], list):
        return False
    for item in fields[5]:
        if isinstance(item, str) and item.lstrip().startswith('{'):
            try:
                parsed = json.loads(item)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                for key in ('revisions', 'neg_cases'):
                    val = parsed.get(key, 0)
                    if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                        return True
    return False


_CTX_UNKNOWN_MARKERS = ('不可知', '未知', '未明', '存疑', '待查', 'unknown', 'uncertain')
_CTX_UNOBSERVED_MARKERS = ('未观测', '不含实际产线观测', '情境假定', '假定工位', '假定工单', '假定客户', '假定的当前')
_FACT_TIME_KEYS = (
    'event_last', 'event_first', 'effective', 'effective_on', 'source_issued',
    'spec_published', 'document_publication_on', 'edition_on', 'file_measured_at',
    'observed_on', 'registered_at', 'timestamp',
)
CANDIDATE_MAX_WEIGHT = round(0.5 / 1.2, 6)


def _extract_fact_time(times, root=None):
    if isinstance(times, dict):
        for tk in _FACT_TIME_KEYS:
            tv = times.get(tk)
            if tv is not None and str(tv).strip():
                return str(tv).strip()
    src = root.get('source') if isinstance(root, dict) and isinstance(root.get('source'), dict) else {}
    for sk in ('effective', 'effective_on', 'version'):
        sv = src.get(sk)
        if sv is not None and str(sv).strip():
            return str(sv).strip()
    return ''


def ensure_admission_discounts(rec, root, *, _row=None):
    """规则二入库单次双降唯一幂等权威：处理不稳定、候选与二次消费不可知断言，保持全部作用域权重 w > 0。"""
    if not isinstance(rec, dict) or not isinstance(rec.get('metadata'), dict):
        raise ValueError('记录缺少 metadata')
    if not isinstance(root, dict) or not isinstance(root.get('context'), dict):
        raise ValueError('根因记录缺少 dict 类型 context')
    raw_ctx_status = root['context'].get('status')
    if not isinstance(raw_ctx_status, str) or not raw_ctx_status.strip():
        raise ValueError('根因记录 context 缺少 status')
    ctx_status = raw_ctx_status.strip()
    if ctx_status not in _VALID_CTX_STATUS:
        note = root['context'].setdefault('status_note', ctx_status)
        sit = str(root['context'].get('situation') or '')
        if note not in sit:
            root['context']['situation'] = f'{sit}（来源注记：{note}）' if sit else f'来源注记：{note}'
        ctx_low = ctx_status.lower()
        ctx_status = '不可知' if ('假定' in ctx_low or any(tok in ctx_low for tok in _CTX_UNKNOWN_MARKERS)) else '可信'
        root['context']['status'] = ctx_status
    ctx_evidence = f"{root['context'].get('status_note') or ''} {root['context'].get('situation') or ''}".lower()
    if ctx_status == '可信' and any(m in ctx_evidence for m in _CTX_UNOBSERVED_MARKERS):
        ctx_status = '不可知'
        root['context']['status'] = '不可知'

    meta = rec['metadata']
    is_assertion = (rec.get('assertion_id') is None or rec.get('id') == rec.get('assertion_id'))
    bindings = meta.get('bindings')
    if is_assertion:
        _validate_bindings_positive(bindings)

    rel = root.get('R') if isinstance(root.get('R'), dict) else {}
    rca_downgraded = False
    if isinstance(rel, dict):
        fw = str(rel.get('forward') or '').strip()
        bw = str(rel.get('backward') or '').strip()
        ct_cur = meta.get('condition_type')
        if ct_cur == '充要' and (not fw or not bw):
            if fw:
                meta['condition_type'], rel['type'] = '充分', '充分'
            elif bw:
                meta['condition_type'], rel['type'] = '必要', '必要'
            else:
                meta['condition_type'], rel['type'] = '都不是', '都不是'
            rca_downgraded = True
        elif ct_cur == '必要' and not bw:
            meta['condition_type'], rel['type'], rca_downgraded = '都不是', '都不是', True
        elif ct_cur == '充分' and not fw:
            meta['condition_type'], rel['type'], rca_downgraded = '都不是', '都不是', True
        if rca_downgraded:
            if rel.get('status') == '可信':
                rel['status'] = '候选'
            if isinstance(rel.get('confidence'), (int, float)) and not isinstance(rel.get('confidence'), bool):
                rel['confidence'] = round(min(float(rel['confidence']), 0.5), 4)
            if meta.get('root_status') in ('已识别', '可信'):
                meta['root_status'] = '候选'
            if isinstance(rec.get('fields'), list) and len(rec['fields']) > 1:
                rec['fields'][1] = field_values(*(rel.get(k) for k in ('predicate', 'type', 'status')), meta.get('root_status'))
            if isinstance(meta.get('enum_vector'), list) and len(meta['enum_vector']) == 4:
                enums = ({None: 0, '必要': 1, '充分': 2, '充要': 3, '都不是': 4},
                         {'根因未识别': 0, '已识别': 1, '可信': 2, '候选': 3},
                         {None: 0, '可信': 1, '候选': 2, '不可知': 3}, {'现行': 0, '已取代': 1})
                meta['enum_vector'] = [
                    enums[0].get(meta.get('condition_type'), 4),
                    enums[1].get(meta.get('root_status'), 3),
                    enums[2].get(rel.get('status'), 2),
                    enums[3].get(meta.get('current'), 0),
                ]

    if isinstance(meta.get('times'), dict):
        tf_norm = _extract_fact_time(meta['times'], root)
        if tf_norm and not any(meta['times'].get(k) and str(meta['times'][k]).strip()
                               for k in ('event_last', 'event_first', 'effective', 'timestamp')):
            meta['times']['effective'] = tf_norm

    is_candidate = bool(
        meta.get('root_status') == '候选' or rel.get('status') == '候选'
        or (isinstance(_row, dict) and _row.get('rca_status') == '候选')
    )
    if is_candidate:
        meta['root_confidence'] = '低'
        if is_assertion and not meta.get('candidate_discounted'):
            max_w = max(float(b['w']) for b in bindings)
            if max_w > CANDIDATE_MAX_WEIGHT + 1e-9:
                scale = CANDIDATE_MAX_WEIGHT / max_w
                for b in bindings:
                    b['w'] = round(max(1e-4, float(b['w']) * scale), 6)
                _sync_root_scope_weights(bindings, root)
            meta['candidate_discounted'] = True

    is_unstable = bool(rca_downgraded or rec.get('unstable') is True or meta.get('unstable') is True or _has_serialized_instability(rec))
    already_freshness = False
    if isinstance(_row, dict):
        hist = _row.get('history') if isinstance(_row.get('history'), dict) else {}
        supp = _row.get('support') if isinstance(_row.get('support'), dict) else {}
        if (isinstance(hist.get('revisions'), (int, float)) and not isinstance(hist.get('revisions'), bool) and hist['revisions'] > 0):
            is_unstable = True
        if (isinstance(supp.get('neg_cases'), (int, float)) and not isinstance(supp.get('neg_cases'), bool) and supp['neg_cases'] > 0):
            is_unstable = True
        if any(isinstance(o, dict) and o.get('polarity') not in (None, '+') for o in (_row.get('observations') or ())):
            is_unstable = True
        d_val = _row.get('d')
        if d_val is not None and not isinstance(d_val, bool) and float(d_val) < (1.0 / 1.2) - 1e-9:
            is_unstable = True
            already_freshness = True
        if _row.get('unstable') is True:
            is_unstable = True

    if is_unstable:
        meta['root_confidence'] = '低'
        if is_assertion:
            if already_freshness:
                meta['instability_discounted'] = True
            elif not meta.get('instability_discounted'):
                for b in bindings:
                    b['w'] = round(max(1e-4, float(b['w']) * KAPPA_UNSTABLE), 6)
                _sync_root_scope_weights(bindings, root)
                meta['instability_discounted'] = True

    if ctx_status == '不可知':
        meta['root_confidence'] = '低'
        if is_assertion and not meta.get('context_discounted'):
            for b in bindings:
                b['w'] = round(max(1e-4, float(b['w']) * KAPPA_UNKNOWABLE), 6)
            _sync_root_scope_weights(bindings, root)
            meta['context_discounted'] = True
    return rec


def parse_utc_interval_ns(raw_ts: Any) -> tuple[int, int] | None:
    """Return a half-open UTC interval. A timestamp without a zone denotes UTC."""
    value = str(raw_ts or '').strip()
    if not value or value == '不可知':
        return None
    clock = re.search(r'\d{1,2}:\d{2}(:\d{2})?([.,]\d+)?', value)
    try:
        dt = datetime.fromisoformat(value.replace('/', '-').replace('Z', '+00:00'))
    except ValueError:
        value = re.sub(r'\s+on\s+', ' ', value, flags=re.I).replace(',', '')
        prefix = '%I:%M %p ' if clock else ''
        for month in ('%B', '%b'):
            try:
                dt = datetime.strptime(value, prefix + '%d ' + month + ' %Y')
                break
            except ValueError:
                continue
        else:
            try:
                dt = parsedate_to_datetime(value)
            except (ValueError, TypeError, OverflowError):
                return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    delta = dt - datetime(1970, 1, 1, tzinfo=timezone.utc)
    start = (delta.days * 86400 + delta.seconds) * 10**9 + delta.microseconds * 1000
    width = 86400 * 10**9 if not clock else 1000 if clock[2] else 10**9 if clock[1] else 60 * 10**9
    return start, start + width


def _interval_precedes(old, new):
    if old is None or new is None:
        return None
    if old[1] <= new[0]:
        return True
    if new[1] <= old[0]:
        return False
    # An explicit second and its fractional offset denote distinct instants.
    if max(old[1] - old[0], new[1] - new[0]) <= 10**9 and old[0] != new[0]:
        return old[0] < new[0]
    return None


def _time_precedes(ts_old, ts_new) -> bool | None:
    return _interval_precedes(parse_utc_interval_ns(ts_old), parse_utc_interval_ns(ts_new))


@dataclass(frozen=True)
class OmegaLedgerView:
    valid_mask: tuple[bool, ...]
    exec_valid_mask: tuple[bool, ...]
    addressable_mask: tuple[bool, ...]
    superseded_by: dict[int, int]
    conflict_peers: dict[int, tuple[int, ...]]
    closure_edges: dict[int, tuple[int, ...]]
    unresolved_revises: dict[int, tuple[str, ...]] = field(default_factory=dict)


def _epistemic_rank(unit):
    state = unit.get('epistemic_state')
    if state in ('contested', 'refuted', 'unknowable'):
        return 0
    if unit.get('event_kind') == 'proposal' or state in ('candidate', 'corroborated_proposal'):
        return 1
    if state in ('confirmed', 'corroborated'):
        return 2
    return {'候选': 1, '根因未识别': 0, '不可知': 0}.get(unit.get('root_status'), 2)


def _norm_peer_ids(raw):
    items = (raw,) if isinstance(raw, str) else (raw or ())
    return tuple(sorted({str(pid).strip() for pid in items if str(pid or '').strip()}))


def _ledger_and_groups(units, t_ref, delta_w, known_at, *, frozen_view=False):
    dw = float(delta_w)
    if isinstance(delta_w, bool) or not math.isfinite(dw) or dw <= 0:
        raise ValueError(f'delta_w 必须为有限正数：{delta_w}')
    groups, by_id = defaultdict(list), defaultdict(list)
    facts, ingests, visible, active = [], [], [], []
    ranks = [_epistemic_rank(u) for u in units]
    ref, known = parse_utc_interval_ns(t_ref), parse_utc_interval_ns(known_at)
    for i, u in enumerate(units):
        groups[u['conflict_key']].append(i)
        for key in ('unit_id', 'event_id'):
            val = str(u.get(key) or '').strip()
            if val and i not in by_id[val]:
                by_id[val].append(i)
        fact, ingest = (parse_utc_interval_ns(u.get(k)) for k in ('t_fact', 't_ingest'))
        facts.append(fact)
        ingests.append(ingest)
        visible.append(not _interval_precedes(ref, fact or ingest)
                       and (not known or ingest is not None and not _interval_precedes(known, ingest)))
        vt = parse_utc_interval_ns(u.get('valid_to'))
        expired = bool(_interval_precedes(vt, ref) or (vt is not None and ref is not None and vt == ref))
        active.append(visible[i] and not expired)

    # Validate all declared edges, even when querying an earlier snapshot.
    parents, unresolved_revises = {}, {}
    for i, u in enumerate(units):
        raw_targets = u.get('revises_ids') or ()
        if isinstance(raw_targets, str):
            raw_targets = (raw_targets,)
        targets = tuple(str(t).strip() for t in raw_targets if str(t or '').strip())
        resolved, missing = set(), []
        for t in targets:
            hits = by_id.get(t)
            if hits:
                same_slot = [idx for idx in hits if units[idx]['conflict_key'] == u['conflict_key']]
                resolved.update(same_slot or hits)
            else:
                missing.append(t)
        if missing:
            unresolved_revises[i] = tuple(missing)
        parents[i] = resolved
        if not targets and u.get('event_kind') in ('replace', 'temp_override', 'retract'):
            for j in groups[u['conflict_key']]:
                before = _interval_precedes(facts[j] or ingests[j], facts[i] or ingests[i])
                if before or (facts[j] == facts[i] and ingests[j] == ingests[i] and j < i):
                    parents[i].add(j)
    try:
        order = tuple(TopologicalSorter(parents).static_order())
    except CycleError as exc:
        raise ValueError('Revision cycle detected') from exc

    superseded, ancestors, closure = {}, {}, defaultdict(list)
    for j in order:
        past = set()
        if visible[j]:
            for i in parents[j]:
                if visible[i] and ranks[j] >= ranks[i]:
                    past.add(i)
                    past.update(ancestors[i])
        ancestors[j] = past
        permanent = units[j].get('event_kind') in ('replace', 'retract')
        for i in past:
            closure[i].append(j)
            if permanent or active[j]:
                superseded[i] = j
    valid = [ok and i not in superseded and units[i].get('event_kind') != 'retract'
             for i, ok in enumerate(active)]

    def weight_leads(j, i):
        uj, ui = units[j], units[i]
        if uj.get('instability_discounted') and uj.get('peer_conflict_discounted') and ui.get('peer_conflict_discounted'):
            peers_j, peers_i = _norm_peer_ids(uj.get('peer_conflict_ids')), _norm_peer_ids(ui.get('peer_conflict_ids'))
            if not (peers_j or peers_i):
                return False
            uid_j, uid_i = str(uj.get('unit_id') or '').strip(), str(ui.get('unit_id') or '').strip()
            if (uid_i and uid_i in peers_j) or (uid_j and uid_j in peers_i):
                return False
        gap = float(uj['max_scope_weight']) - float(ui['max_scope_weight'])
        return gap > 0 and gap >= dw - 1e-12

    def crossed_clocks(j, i):
        fact = _interval_precedes(facts[i], facts[j])
        ingest = _interval_precedes(ingests[i], ingests[j])
        return fact is not None and ingest is not None and fact != ingest

    def dominates(j, i, frozen):
        for a, b in ((ranks[j], ranks[i]), (units[j]['current'] == '现行', units[i]['current'] == '现行')):
            if a != b:
                return a > b
        if frozen and crossed_clocks(j, i):
            return False
        for field, intervals in (('t_fact', facts), ('t_ingest', ingests)):
            if intervals[i] != intervals[j]:
                return _interval_precedes(intervals[i], intervals[j]) is True
            if intervals[i] is None and units[i].get(field) != units[j].get(field):
                return False
        return weight_leads(j, i)

    peers = dict.fromkeys(range(len(units)), ())
    for key, members in groups.items():
        frozen = (frozen_view and isinstance(key, tuple) and len(key) == 4
                  and all(not units[i].get('event_kind') for i in members))
        eligible = [i for i in members if valid[i]]
        for i in eligible:
            winners = [j for j in eligible if j != i and dominates(j, i, frozen)]
            if winners:
                valid[i] = False
                superseded[i] = max(winners, key=lambda j: (ranks[j], units[j]['current'] == '现行',
                    facts[j] or (), ingests[j] or (), float(units[j]['max_scope_weight']), -j))
        # The frozen four-part Stage-1 contract resolves crossed clocks by weight.
        # Apply it only to temporal survivors, so a weight edge cannot close a time cycle.
        if frozen:
            frontier = [i for i in eligible if valid[i]]
            for i in frontier:
                winners = [j for j in frontier if crossed_clocks(j, i) and weight_leads(j, i)]
                if winners:
                    valid[i] = False
                    superseded[i] = max(winners, key=lambda j: units[j]['max_scope_weight'])
        survivors = tuple(i for i in eligible if valid[i])
        if len({units[i].get('claim_text') or units[i].get('rendered_text') for i in survivors}) > 1:
            peers.update(dict.fromkeys(survivors, survivors))
    executable = tuple(ok and ranks[i] == 2 and not peers[i] for i, ok in enumerate(valid))
    addressable = tuple(visible[i] and bool(valid[i] or i in closure or u.get('event_id') or u.get('valid_to')
                        or u.get('addressable_history') or u.get('event_kind') in ('proposal', 'replace', 'retract',
                                                                                  'temp_override'))
                        for i, u in enumerate(units))
    return (OmegaLedgerView(tuple(valid), executable, addressable, superseded, peers,
                            {i: tuple(js) for i, js in closure.items()}, unresolved_revises),
            {key: tuple(indices) for key, indices in groups.items()})


def build_omega_ledger(unit_metas, t_ref=None, delta_w=0.25, *, known_at=None) -> OmegaLedgerView:
    """Resolve effective, executable and addressable versions at the supplied cutoffs."""
    return _ledger_and_groups(unit_metas, t_ref, delta_w, known_at)[0]


def resolve_conflict_dominance(unit_metas, t_ref=None, delta_w=0.25):
    view, groups = _ledger_and_groups(unit_metas, t_ref, delta_w, None, frozen_view=True)
    return view.valid_mask, view.superseded_by, view.conflict_peers, groups


ensure_context_discount = ensure_admission_discounts


@dataclass(frozen=True)
class CompiledBank:
    """问题前（t < T）整库物化唯一结构：单元元数据、地址槽张量、多模块 LoRA 增量与 Ω 视图。"""

    unit_metas: tuple
    slot_tensors: dict
    lora_deltas: tuple
    omega_view: object
    t_ref: str | None = None
    dedup_map: dict = field(default_factory=dict)
    compile_seconds: float = 0.0
    provenance_group_deltas: Mapping = field(default_factory=dict)
    merge_mode: str = 'sum'


def record(row, rca, is_root=False):
    """保留完整字段；作用域与根因及 w 的绑定单独存元数据。入库前先校验正反推方向证据，再发布条件与可信标签。"""
    relation = rca.get('R') or {}
    rca_status_eff = row.get('rca_status')
    if isinstance(relation, dict):
        fw = str(relation.get('forward') or '').strip()
        bw = str(relation.get('backward') or '').strip()
        ct_in = relation.get('type')
        downgraded_in = False
        if ct_in == '充要' and (not fw or not bw):
            relation['type'] = '充分' if fw else ('必要' if bw else '都不是')
            downgraded_in = True
        elif (ct_in == '必要' and not bw) or (ct_in == '充分' and not fw):
            relation['type'] = '都不是'
            downgraded_in = True
        if downgraded_in:
            if relation.get('status') == '可信':
                relation['status'] = '候选'
            if isinstance(relation.get('confidence'), (int, float)) and not isinstance(relation.get('confidence'), bool):
                relation['confidence'] = round(min(float(relation['confidence']), 0.5), 4)
            if rca_status_eff in ('已识别', '可信'):
                rca_status_eff = '候选'
            row = dict(row, rca_status=rca_status_eff, unstable=True)
    ident = rca['id'] if is_root else row['id']
    time_fields = field_values(*(row.get(k) for k in ('status', 'version', 'history', 'times', 'timestamp')))
    if is_root:
        fields = root_fields(rca, rca_status_eff, time_fields)
    else:
        fields = [field_values(*(row.get(k) for k in ('text', 'Y', 'numeric'))),
                  field_values(*(relation.get(k) for k in ('predicate', 'type', 'status')), rca_status_eff),
                  field_values(rca.get('counter_conditions')),
                  field_values(row.get('population'), *(s['type'] + '：' + s['value'] for s in row['scopes'])),
                  field_values(row.get('background'), row.get('context')), time_fields]
    enums = ({None: 0, '必要': 1, '充分': 2, '充要': 3, '都不是': 4},
             {'根因未识别': 0, '已识别': 1, '可信': 2, '候选': 3},
             {None: 0, '可信': 1, '候选': 2, '不可知': 3}, {'现行': 0, '已取代': 1})
    status = row.get('status', '现行')
    metadata = {'condition_type': relation.get('type'), 'root_status': rca_status_eff,
                'root_confidence': '低' if relation.get('status') == '候选' or rca_status_eff == '候选' else relation.get('status'),
                'current': status, 'times': row.get('times'),
                'enum_vector': [enums[0][relation.get('type')], enums[1][rca_status_eff],
                                enums[2][relation.get('status')], enums[3][status]],
                'bindings': [dict(scope=s['type'] + ':' + s['value'], root=rca['id'], w=s['w'],
                                  **({'why': s['why']} if s.get('why') else {})) for s in row['scopes']]}
    out = {'id': ident, 'assertion_id': row['id'], 'root_id': rca['id'], 'fields': fields,
           'metadata': metadata, 'text': text_lines(row, rca) + '\n原文：' + row['text'] + ROOT_SEPARATOR + json.dumps(rca, ensure_ascii=False)}
    if not is_root:
        if 'context' in rca:
            ensure_admission_discounts(out, rca, _row=row)
        else:
            ensure_admission_discounts(out, dict(rca, context={'status': '不可知', 'why_said': '不可知', 'situation': '不可知'}), _row=row)
    return out


def _extract_context_provenance(context):
    """从二次消费 context['why_said'] 提取结构化出处语义（剔除 http/https URL 及空括号），供下游路由与编译结构化消费。"""
    raw = str((context or {}).get('why_said') or '').strip()
    if not raw:
        return ''
    cleaned = re.sub(r'[（(]\s*https?://[^）)\s]+\s*[）)]', '', raw, flags=re.I)
    cleaned = re.sub(r'https?://[^\s；;）)]+', '', cleaned, flags=re.I)
    parts = [p.strip(' ；;，,') for p in re.split(r'[；;]+', cleaned) if p.strip(' ；;，,')]
    return '；'.join(parts)


def apply_peer_discount(unit, record, root, *, peer_ids=()):
    """Apply the established conflict-peer instability penalty to compile metadata."""
    meta = record['metadata']
    meta['root_confidence'] = '低'
    unit['root_confidence'] = '低'
    if not meta.get('instability_discounted'):
        for binding in meta['bindings']:
            binding['w'] = round(max(1e-4, float(binding['w']) * KAPPA_UNSTABLE), 6)
        _sync_root_scope_weights(meta['bindings'], root)
        meta['instability_discounted'] = True
        unit['scopes'] = {_norm_space(str(b['scope'])): float(b['w']) for b in meta['bindings']}
        unit['max_scope_weight'] = float(max(unit['scopes'].values()))
        carrier_weights = [float(b['w']) for b in meta['bindings'] if not b.get('why')]
        unit['carrier_weight'] = max(carrier_weights) if carrier_weights else unit['max_scope_weight']
    unit['instability_discounted'] = True
    meta['peer_conflict_discounted'] = True
    unit['peer_conflict_discounted'] = True
    if peers_tuple := _norm_peer_ids(peer_ids):
        meta['peer_conflict_ids'] = peers_tuple
        unit['peer_conflict_ids'] = peers_tuple
    unit['uncertain'] = True
    unit['rendered_text'] = render(record, root)


def _prepare_normalized_library_and_units(library, *, include_omega=True):
    if (not isinstance(library, dict) or not isinstance(library.get('records'), dict) or not library['records']
            or not isinstance(library.get('roots'), dict) or not library['roots']):
        raise ValueError('结构化库必须包含非空 records 与 roots 字典')

    lib_copy = deepcopy(library)
    records, roots = lib_copy['records'], lib_copy['roots']
    items = []
    for aid, rec in records.items():
        if not isinstance(rec, dict):
            raise ValueError(f'{aid}: 记录必须为字典')
        if 'assertion_id' in rec and rec.get('id') != rec.get('assertion_id'):
            continue
        rid = rec.get('root_id')
        if rid not in roots:
            raise ValueError(f'{aid}: 缺少对应根因记录 {rid}')
        root = roots[rid]
        if not isinstance(root, dict):
            raise ValueError(f'{aid}: 根因记录必须为字典')

        meta = rec.get('metadata')
        if not isinstance(meta, dict):
            raise ValueError(f'{aid}: 缺少 metadata')
        bindings = meta.get('bindings')
        _validate_bindings_positive(bindings)
        binding_scopes = {_norm_space(str(b['scope'])) for b in bindings if 'scope' in b and b['scope'] is not None}
        for sc in (root.get('scopes') or ()):
            if isinstance(sc, dict) and sc.get('type') is not None and sc.get('value') is not None:
                if 'w' not in sc or sc['w'] is None or float(sc['w']) > 0.0:
                    if _norm_space(f"{sc['type']}:{sc['value']}") not in binding_scopes:
                        raise ValueError(f"{aid}: 丢失非零权重作用域 {sc['type']}:{sc['value']}")
        for car in (root.get('carriers') or ()):
            if isinstance(car, dict) and car.get('type') is not None and car.get('value') is not None:
                if _norm_space(f"{car['type']}:{car['value']}") not in binding_scopes:
                    raise ValueError(f"{aid}: 丢失载体作用域 {car['type']}:{car['value']}")

        if isinstance(meta.get('times'), dict):
            tf_check = _extract_fact_time(meta['times'], root)
            if not tf_check:
                meta['times']['fact_time'] = '不可知'

        ensure_admission_discounts(rec, root)
        rendered_text = render(rec, root)

        times = meta['times']
        t_fact = _extract_fact_time(times, root) or '不可知'
        ti_raw = times.get('analysis') if isinstance(times, dict) else None
        if ti_raw is None or not str(ti_raw).strip():
            ti_raw = root.get('analyzed_at')
        t_ingest = str(ti_raw).strip() if ti_raw is not None and str(ti_raw).strip() else '不可知'

        current = str(meta['current'])
        if current not in _VALID_CURRENT:
            raise ValueError(f'{aid}: 无效的效力状态 current={current}')
        cond_raw = meta.get('condition_type')
        condition_type = '都不是' if cond_raw is None else str(cond_raw)
        if condition_type not in _VALID_COND_TYPES:
            raise ValueError(f'{aid}: 无效的条件类型 condition_type={condition_type}')
        rs_raw = meta.get('root_status')
        root_status = '已识别' if rs_raw == '可信' else str(rs_raw)
        if root_status not in _VALID_ROOT_STATUS:
            raise ValueError(f'{aid}: 无效的根因状态 root_status={rs_raw}')
        rc_raw = meta.get('root_confidence')
        if rc_raw == '可信':
            root_confidence = '高'
        elif rc_raw is None:
            root_confidence = '不可知'
        elif rc_raw in _VALID_ROOT_CONF:
            root_confidence = str(rc_raw)
        else:
            raise ValueError(f'{aid}: 无效的置信度 root_confidence={rc_raw}')
        context_status = str(root['context'].get('status'))
        if context_status not in _VALID_CTX_STATUS:
            raise ValueError(f'{aid}: 无效的二次消费状态 context.status={context_status}')

        scopes = {_norm_space(str(b['scope'])): float(b['w']) for b in meta['bindings']}
        if not scopes or any((not math.isfinite(w)) or w <= 0.0 for w in scopes.values()):
            raise ValueError(f'{aid}: 作用域权重无效')
        max_scope_weight = float(max(scopes.values()))
        carrier_ws = [float(b['w']) for b in meta['bindings'] if not b.get('why')]
        carrier_weight = float(max(carrier_ws)) if carrier_ws else max_scope_weight

        population = str(root['population']).strip()
        claim_text = str(rec['fields'][0][0]).strip()
        if not population or not claim_text:
            raise ValueError(f'{aid}: 主体或原文为空')
        subject_norm = _norm_space(population)
        attr_norm = _extract_attribute(rec, root, claim_text)
        counters = tuple(sorted(_norm_space(str(c)) for c in (root.get('counter_conditions') or ()) if str(c).strip()))
        conflict_key = (subject_norm, attr_norm, (condition_type, counters), tuple(sorted(scopes)))
        raw_slot = rec.get('conflict_slot')
        if raw_slot is not None:
            if not isinstance(raw_slot, str):
                raise ValueError('conflict_slot must be a string')
            if slot := _norm_space(raw_slot):
                conflict_key = (subject_norm, slot, ('explicit', counters))

        unit = {
            'unit_id': str(rec['id']),
            'rendered_text': rendered_text,
            'claim_text': claim_text,
            'population': population,
            'context_provenance': _extract_context_provenance(root['context']),
            't_fact': t_fact,
            't_ingest': t_ingest,
            'current': current,
            'conflict_key': conflict_key,
            'condition_type': condition_type,
            'root_status': root_status,
            'root_confidence': root_confidence,
            'context_status': context_status,
            'uncertain': False,
            'scopes': scopes,
            'max_scope_weight': max_scope_weight,
            'carrier_weight': carrier_weight,
        }
        for name in ('workspace_id', 'subject_id', 'speaker_ref', 'source_msg_id', 'value_form',
                     'epistemic_state', 'scope_roles', 'event_kind', 'valid_to', 'event_id',
                     'revises_ids', 'addressable_history', 'calendar_ts_known', 'provenance_status', 'causal_kind'):
            if name in rec:
                unit[name] = rec[name]
        for flag in ('instability_discounted', 'peer_conflict_discounted'):
            if meta.get(flag):
                unit[flag] = True
        if peers_tuple := _norm_peer_ids(meta.get('peer_conflict_ids')):
            unit['peer_conflict_ids'] = peers_tuple
        items.append((unit, rec, root))

    if not items:
        raise ValueError('结构化库不含任何断言记录')

    raw_units = [u for u, _, _ in items]
    conflict_peers_init = resolve_conflict_dominance(raw_units)[2] if include_omega else {}
    peer_conflicts = {idx for idx, peers in conflict_peers_init.items() if len(peers) >= 2}

    for idx in peer_conflicts:
        u, rec, root = items[idx]
        apply_peer_discount(u, rec, root, peer_ids=tuple(items[p][0]['unit_id'] for p in conflict_peers_init[idx]))

    out = []
    for u, _, _ in items:
        u['uncertain'] = bool(
            u['root_status'] in ('候选', '根因未识别')
            or u['root_confidence'] in ('低', '不可知')
            or u['context_status'] == '不可知'
        )
        out.append(u)
    return lib_copy, out


def normalize_structured_library(library):
    """结构化库发布前统一归一化权威：保证同批 T4 与参数桥消费完全一致的根因方向、候选权重、时间与置信度。"""
    lib_copy, _ = _prepare_normalized_library_and_units(library)
    return lib_copy


def render_structured_units(library, *, include_omega=True):
    """规则二结构化单元边界校验与唯一渲染生产权威：不原地改写输入库，产出公开 list[UnitMeta]。"""
    _, out = _prepare_normalized_library_and_units(library, include_omega=include_omega)
    return out


class SourceIdentityError(ValueError):
    """旧许可记录没有可核对的地址身份。"""


def release_record(old):
    """旧许可断言 → (编译断言, 含原 RCA 及投影的根因, 去掉重复 JSON 的 T4 正文)。"""
    ident = old['id']
    reference, separator, raw = old['text'].rpartition(ROOT_SEPARATOR)
    if not separator:
        raise ValueError(f'{ident}: 缺少根因后缀')
    rca = json.loads(raw)
    if old['assertion_id'] != ident or rca['id'] != old['root_id'] or rca['explains'] != ident:
        raise ValueError(f'{ident}: 根因未绑定到当前断言')
    if ident.startswith('answersumm-'):
        source = rca['source']
        parsed = urlparse(source['url'])
        match = re.fullmatch(r'answersumm-([a-z0-9-]+)-(\d+)', ident)
        if (not match or parsed.scheme != 'https' or parsed.netloc != match[1] + '.stackexchange.com'
                or parsed.path != '/questions/' + match[2] or parsed.query or parsed.fragment or source['forum'] != parsed.netloc
                or not all(source.get(k) for k in ('site', 'release', 'license')) or not rca.get('population')):
            raise SourceIdentityError(f'{ident}: AnswerSumm 来源或主体不一致')
        lang = 'en'
    elif ident.startswith('se-'):
        match = re.fullmatch(r'(se-([a-z0-9-]+)-(\d+))-(\d+)-(\d+)', ident)
        if not match or match[4] != str(rca.get('answer_id')) or not rca.get('population'):
            raise SourceIdentityError('SE 来源或主体缺失')
        thread, site, question, answer = match.groups()[:4]
        source = dict(family=thread, thread_id=thread, site=site, question_id=question, answer_id=answer,
                      url=f'https://{site}.stackexchange.com/a/{answer}')
        lang = 'en'
    else:
        article = str(rca['provision_no'])
        title = re.match(r'^《([^》]+)》(.+?)版' + re.escape(article) + r'（(?:现行|已取代)）：', rca['Y'])
        identity = f"{rca['library_id']}-{title[2]}-{article}-" if title else ''
        if not identity or not ident.startswith(identity) or not ident[len(identity):].isdecimal():
            raise SourceIdentityError('法规家族、标题或条号不一致')
        source = dict(family=rca['library_id'], title=title[1], article=article, version=title[2],
                      effective=old['metadata']['times']['event_first'])
        lang = 'zh'

    group = rca.get('multi_cause') or {}
    others = group.get('others', []) if group.get('relation') in ('并', '交', '互斥') else []
    carriers, carrier_types = {}, {}
    for index, cause in enumerate((rca, *others)):
        for row in cause.get('carriers', []):
            value = row['value']
            carrier_types.setdefault(value, row['type'])
            causes = carriers.setdefault(value, [])
            if index not in causes:
                causes.append(index)
    published = [(kind + ':' + value, carriers[value]) for value, kind in carrier_types.items()]
    published.extend((row['type'] + ':' + row['value'],
                      sorted({index for value in row.get('route_to', []) for index in carriers[value]}))
                     for row in rca.get('scopes', []))
    bindings = old['metadata']['bindings']
    if [(b['scope'], b['root']) for b in bindings] != [(scope, rca['id']) for scope, _ in published]:
        raise ValueError(f'{ident}: 无法按源发布顺序还原作用域和根因绑定')
    meta = dict(old['metadata'], bindings=[dict(b, causes=causes) for b, (_, causes) in zip(bindings, published)])
    root = dict(rca, source=rca.get('source') or source, fields=root_fields(rca, meta['root_status'], old['fields'][5]))
    return dict(id=ident, assertion_id=ident, root_id=rca['id'], fields=old['fields'],
                metadata=meta, source=source, language=lang, population=rca.get('population')), root, reference


def partition_libraries(name, slot_dir=ROOT / 'data/slot'):
    """分区名（train/holdout/audit）和 data/slot 目录 → ({家族: {records, roots}}, 该分区题目, 转换失败数)。
    分区口径同 main：法规按 split 字段和留出家族，SE 按留出线程；校准选中的 dev 条款不属于任何分区。"""
    if name not in ('train', 'holdout', 'audit'):
        raise ValueError(f'未知分区：{name}')
    src = Path(slot_dir)
    split = json.loads((src / 'split.json').read_text(encoding='utf-8'))
    questions = json.loads((src / 'questions.json').read_text(encoding='utf-8'))[name]
    held = {*split['heldout_regulations'], *split['heldout_threads']}
    excluded = set(split['audit_excluded_clusters'])
    libraries, skipped = {}, 0
    for ident, old in json.loads((src / 'records.json').read_text(encoding='utf-8')).items():
        if ident != old['assertion_id']:
            continue
        rca = json.loads(old['text'].rpartition(ROOT_SEPARATOR)[2])
        family = rca['library_id'] if 'library_id' in rca else ident.rsplit('-', 2)[0]
        if rca.get('split') == 'dev':
            part = None if f"{family}:{rca['provision_no']}" in excluded else 'audit'
        else:
            part = 'holdout' if family in held else 'train'
        if part != name:
            continue
        try:
            record, root_record, _ = release_record(old)
        except ValueError:
            skipped += 1
            continue
        library = libraries.setdefault(family, {'records': {}, 'roots': {}})
        library['records'][ident] = record
        library['roots'][root_record['id']] = root_record
    return libraries, questions, skipped


def load_train_partition(path):
    """读取并校验 train-partition.json；越界抛 ValueError。"""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(data, dict) or data.get('partition') != 'train':
        raise ValueError(f"训练数据分区必须为 train，收到：{data.get('partition') if isinstance(data, dict) else type(data).__name__}")
    libraries, questions, excluded_raw = data.get('libraries'), data.get('questions'), data.get('excluded_ids')
    if (not isinstance(libraries, dict) or not libraries
            or not isinstance(questions, list) or not questions
            or not isinstance(excluded_raw, (list, tuple, set))):
        raise ValueError('train-partition.json 缺少有效的 libraries、questions 或 excluded_ids')
    excluded = set(excluded_raw)

    def reject_text(text, label):
        if LOCKED.search(text) or 'major-hazards' in text.lower():
            raise ValueError(f'{label}: 命中禁用标准或 major-hazards')

    def reject_dim2(entry, label, ident=None):
        ids = [ident] if ident is not None else []
        if isinstance(entry, dict):
            if entry.get('dimension') == 2:
                raise ValueError(f'{label}: 命中维度二条目（dimension=2）')
            for k in ('dataset', 'partition', 'split'):
                v = entry.get(k)
                if isinstance(v, str) and v.lower() in ('holdout', 'audit', 'dev'):
                    raise ValueError(f'{label}: 命中非 train 分区字段（{k}={v}）')
            ids.extend(entry.get(k) for k in ('id', 'assertion_id', 'library_id', 'root_id', 'explains'))
            src = entry.get('source')
            if (isinstance(src, str) and src.lower() == 'accidents') or (isinstance(src, dict) and (
                    str(src.get('source') or '').lower() == 'accidents'
                    or str(src.get('family') or '').lower() == 'accidents'
                    or str(src.get('id') or '').lower().startswith('acc-'))):
                raise ValueError(f'{label}: 命中维度二条目（source=accidents）')
        for val in ids:
            if isinstance(val, str) and val.lower().startswith('acc-'):
                raise ValueError(f'{label}: 命中维度二条目（acc- 前缀）：{val}')

    for lib_id, lib in libraries.items():
        if lib_id in excluded:
            raise ValueError(f'库编号落在 excluded_ids 中：{lib_id}')
        reject_dim2(lib, f'library:{lib_id}', lib_id)
        reject_text(str(lib_id), f'library:{lib_id}')
        if not isinstance(lib, dict) or not isinstance(lib.get('records'), dict) or not lib['records'] or not isinstance(lib.get('roots'), dict):
            raise ValueError(f'库 {lib_id} 缺少有效的 records 或 roots')
        for rid, rt in lib['roots'].items():
            reject_dim2(rt, f'root:{rid}', rid)
        for aid, rec in lib['records'].items():
            reject_dim2(rec, f'record:{aid}', aid)
            if not isinstance(rec, dict) or aid in excluded or rec.get('id') in excluded or rec.get('assertion_id') in excluded:
                raise ValueError(f'记录编号落在 excluded_ids 中：{aid}')
            if rec.get('root_id') not in lib['roots']:
                raise ValueError(f'库 {lib_id} 记录 {aid} 缺少对应根因')
            fields = rec.get('fields')
            if not isinstance(fields, list) or not fields or not isinstance(fields[0], list) or not fields[0]:
                raise ValueError(f'记录 {aid} 缺少原文')
            reject_text(str(fields[0][0]), f'record:{aid}')

    for q in questions:
        if not isinstance(q, dict):
            raise ValueError('题目项必须为字典')
        qid, lib_id = q.get('id'), q.get('library_id')
        reject_dim2(q, f'question:{qid}', qid)
        if not qid or qid in excluded or lib_id in excluded:
            raise ValueError(f'题目编号落在 excluded_ids 中：{qid}')
        if lib_id not in libraries:
            raise ValueError(f'题目 {qid} 引用的库 {lib_id} 不存在')
        q_text = str(q.get('q') or '')
        if not q_text.strip():
            raise ValueError(f'题目 {qid} 缺少题干')
        reject_text(q_text, f'question:{qid}')
        for aid in q.get('assertions') or ():
            reject_dim2(None, f'question:{qid}:assertion', aid)
            if aid in excluded:
                raise ValueError(f'支持断言编号落在 excluded_ids 中：{qid} -> {aid}')
    return data


def structure_release(release_dir, client):
    """发布原文及逐项来源 → 完整两阶段记录；任何条目校验失败时整批报错。"""
    from v5.eco_api import (REGULATION_RCA_FIELDS, analyze, dispatch, structure_regulation,
                               unexpected_regulation_number, validate_result)
    from v4.build_v4 import build_one
    from v5.materials import nums

    directory = Path(release_dir)
    rows = json.loads((directory / 'library.json').read_text(encoding='utf-8'))
    evidence = json.loads((directory / 'evidence.json').read_text(encoding='utf-8'))
    provenance = {p['id'].removeprefix('D1-A-').removeprefix('D1-SE-'): p for p in evidence['provenance']}
    laws = {law['family']: law for law in evidence['sources']['laws']}

    def process(row, *, client):
        ident = row['id']
        try:
            source = provenance[ident]
            keys = ('title', 'decree', 'article', 'effective', 'url') if ident.startswith('moj-') else ('site', 'url', 'license')
            if any(not source.get(k) or str(source[k]) not in row['source'] for k in keys):
                raise ValueError('来源缺少或不匹配必要字段')
            if ident.startswith('moj-'):
                if not ident.startswith('moj-' + source['family'] + '-'):
                    raise ValueError('法规家族不匹配')
                law = laws[source['family']]
                if law['current'] is not True or any(law[k] != source[k] for k in ('title', 'decree', 'effective', 'url')):
                    raise ValueError('法规来源与现行地位不一致')
                provision = dict(library_id='moj-' + source['family'], no=source['article'], text=row['text'],
                    doc_title=source['title'], version=source['effective'][:4], effective_date=source['effective'],
                    url=source['url'], fetched_at='不可知', sha256=hashlib.sha256(row['text'].encode()).hexdigest(),
                    split='dev', supersedes='不可知')
                correction = None
                cited_ordinals = []
                for attempt in range(3):
                    try:
                        assertions, roots = structure_regulation(provision, client=client, correction=correction)
                        break
                    except ValueError as error:
                        correction = str(error)
                        if attempt == 2:
                            raise
                        if '来源以外的数值' in correction:
                            numbered = re.findall(r'[（(]([一二三四五六七八九十百]+)[）)]', row['text'])
                            ranges = re.findall(r'第([一二三四五六七八九十百]+)至第[一二三四五六七八九十百]+项', correction)
                            cited = [n for n in dict.fromkeys(numbered) if '第' + n + '项' in correction or n in ranges]
                            cited_ordinals.extend(n for n in cited if n not in cited_ordinals)
                            if cited_ordinals:
                                provision['context'] = '条文列举编号：' + '、'.join('第' + n + '项' for n in cited_ordinals)
            else:
                if not ident.startswith('answersumm-'):
                    raise ValueError('未知来源类型')
                experience = dict(id=ident, answer_id=ident, draft=row['text'], support_text=row['text'])
                library = dict(id=ident, question=dict(title=source['site'], text=source['url']),
                               answers=[dict(id=ident, text=row['text'])])
                analyze(library, experience, client=client)
                root = experience['rca']
                validate_result('rca', {'rca': root}, {})
                invalid = unexpected_regulation_number({k:root[k] for k in (*REGULATION_RCA_FIELDS, 'Y', 'background', 'context')},
                                                        set(nums(row['text'] + row['source'], chinese=True)))
                if invalid:
                    raise ValueError('根因或作用域含来源以外的数值：' + invalid)
                root.update(id='R-' + ident, explains=ident, source=source, analyzed_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(),
                            backend=experience['rca_backend'], model=experience['rca_model'], reasoning_effort=experience['rca_effort'])
                assertion = build_one(dict(id=ident, kind='经验', 现行原文=row['text'], 来源=source['url'], 类别=source['site']),
                                      root, [], [], snapshot=date.fromisoformat(evidence['as_of']))
                assertions, roots = [assertion], [root]
            result = []
            for assertion, root in zip(assertions, roots, strict=True):
                assertion['text'] = row['text']
                released, root, _ = release_record(record(assertion, root))
                released['source'] = dict(released['source'], **source)
                root['source'] = released['source']
                result.append((released, root))
            return result
        except (ValueError, KeyError, TypeError) as error:
            return ident, str(error)

    results = dispatch(process, [(row,) for row in rows], {'eco': client})
    failures = [f'{item[0]}: {item[1]}' for item in results if isinstance(item, tuple)]
    if failures:
        raise ValueError('结构化校验失败：' + '; '.join(failures))
    records = [pair for item in results for pair in item]
    return {'records': {r['id']: r for r, _ in records}, 'roots': {r['id']: r for _, r in records}}


def render(record, root):
    """按方案修订 9 渲染原文及规则二的维度。"""
    ident = record.get('id', '无编号')
    try:
        if 'id' not in record:
            raise ValueError('缺少断言编号')
        if root['id'] != record['root_id']:
            raise ValueError('根因编号不匹配')
        metadata, context = record['metadata'], root['context']
        group = root.get('multi_cause') or {'relation': '单一', 'others': []}
        if group['relation'] not in ('单一', '并', '交', '互斥'):
            raise ValueError('多因关系无效')
        causes = [root['R'], *(other['R'] for other in group['others'])]
        if group['relation'] == '单一' and len(causes) != 1:
            raise ValueError('单一根因含多个原因')
        lines = ['原文：' + record['fields'][0][0], '主体：' + root['population'],
                 f"根因状态：{metadata['root_status']}；置信度{metadata['root_confidence'] if metadata['root_confidence'] is not None else '不可知'}",
                 '根因关系：' + group['relation']]
        for index, cause in enumerate(causes):
            if cause is None:
                lines.append(f"根因{index}：{metadata['root_status']}")
            else:
                confidence = cause['confidence'] if index or 'confidence' in cause else root['confidence']
                lines.append(f"根因{index}：{cause['predicate']}；{cause['type']}；{cause['status']}；置信度{confidence}")
        scopes = {}
        for binding in metadata['bindings']:
            if binding['root'] != root['id'] or any(type(i) is not int or i < 0 or i >= len(causes) for i in binding['causes']):
                raise ValueError('作用域根因不匹配')
            scopes.setdefault((binding['w'], tuple(binding['causes'])), []).append(binding['scope'])
        lines.append('作用域（约权重、根因）：' + '；'.join(
            f"{weight:.4g},{list(bound)}：{'、'.join(values)}" for (weight, bound), values in scopes.items()))
        times = '；'.join(f'{key}={value}' for key, value in sorted(metadata['times'].items()) if value is not None) or '未记录'
        why, situation = context['why_said'], context['situation']
        shared = SequenceMatcher(None, why, situation, autojunk=False).find_longest_match()
        if why.startswith('官方规范条文出处：') and shared.size >= 12 and shared.a + shared.size == len(why) and shared.b == 0:
            situation = '同上出处' + situation[shared.size:]
        lines.extend(('不适用：' + json.dumps(root['counter_conditions'], ensure_ascii=False, separators=(',', ':')),
                      f"时间：{metadata['current']}；{times}；分析{root['analyzed_at']}"))
        # 出处紧跟原文，系统推出来的维度标明不是原文规定（修订 29）
        return '\n'.join([lines[0], f"二次消费：{why}；{situation}；{context['status']}", '系统分析（不是原文规定）：', *lines[1:]])
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise ValueError(f'{ident}: 缺少渲染字段：{error}') from error


FAITHFUL_KINDS = ('canonical', 'natural')
_COND_EN = {'充要': 'necessary and sufficient', '充分': 'sufficient', '必要': 'necessary', '都不是': 'neither'}
_STATUS_EN = {'现行': 'current', '已取代': 'superseded'}
_UNIT_NORM = {
    alias: canon for canon, aliases in (
        ('°c', ('°c', '℃', '摄氏度')), ('°f', ('°f', '℉', '华氏度')), ('%', ('%', '％')),
        ('mm', ('mm', '毫米')), ('cm', ('cm', '厘米')), ('um', ('um', 'µm', 'μm', '微米')),
        ('km', ('km', '千米')), ('m', ('m', '米')), ('min', ('min', 'mins', 'minute', 'minutes', '分钟')),
        ('s', ('s', 'sec', 'secs', 'second', 'seconds', '秒')), ('ms', ('ms', '毫秒')),
        ('h', ('h', 'hr', 'hrs', 'hour', 'hours', '小时')), ('pa', ('pa', '帕')),
        ('kpa', ('kpa', '千帕')), ('mpa', ('mpa', '兆帕')), ('rpm', ('rpm', '转/分')),
        ('hz', ('hz', '赫兹')), ('v', ('v', 'volt', 'volts', '伏', '伏特')), ('w', ('w', '瓦')),
        ('kw', ('kw', '千瓦')), ('kg', ('kg', '千克', '公斤')), ('g', ('g', '克')),
        ('ml', ('ml', '毫升')), ('l', ('l', '升')), ('ohm', ('ω', 'ohm')),
        ('day', ('day', 'days', '日', '天')), ('month', ('month', 'months', '个月', '月')),
        ('year', ('year', 'years', '年')), ('week', ('week', 'weeks', '周')),
    ) for alias in aliases
}
_NUM_UNIT_RE = re.compile(
    r'(?<![A-Za-z0-9_.-])(-?\d+(?:,\d{3})*(?:\.\d+)?)(?!\d|\.\d|-\d)\s*'
    r'(°\s*[CFcf]|[%％]|(?:(?i:kpa|mpa|pa|bar|minutes?|mins?|min|seconds?|secs?|sec|ms|hours?|hrs?|hr|'
    r'days?|months?|years?|weeks?|volts?|mm|cm|km|um|µm|μm|rpm|khz|mhz|hz|kw|mw|kv|mv|ma|kg|mg|ml|ohm)|'
    r'[mshgVvWwLlAΩ])(?![A-Za-z])|'
    r'摄氏度|华氏度|毫米|厘米|微米|千米|分钟|小时|千帕|兆帕|伏特|转/分|千瓦|毫秒|千克|公斤|毫升|赫兹|个月|'
    r'帕|伏|瓦|秒|克|升|米|年|月|日|天|周|次|个|人|项|处|倍|度|级)?'
)
_ZH_NUM_UNIT_RE = re.compile(
    r'([零〇一二两三四五六七八九十百千万亿]+)\s*(亿元|万元|元|年|个月|月|日|天|小时|分钟|秒|个|人|次|米|毫米|厘米|千克|公斤|吨|项|处|倍|％|%|度|级)'
)
_FAITHFUL_NEG_RE = re.compile(
    r'不得|不应|不能|禁止|严禁|不准|不允许|不可|不是|并非|没有|无需|无须|不成立|不会|不可行|不采用|不使用|免除|未(?=[a-z0-9\u4e00-\u9fff])'
    r"|\b(?:no|not|never|without|cannot|can't|won't|don't|doesn't|must not|should not|do not|does not|prohibits?|prohibited|forbids?|forbidden|disallows?|disallowed)\b",
    re.I,
)
_COND_MARKER_RE = re.compile(r'若|如果|当|除|仅在|只有|\b(?:if|when|unless|except)\b', re.I)
_COND_CROSS_RE = re.compile(r'如|否则|情况下|凡|\b(?:where|provided|whenever|otherwise|only\s+(?:if|when|where)|in\s+case)\b', re.I)
_CROSS_NEG_RE = re.compile(
    r'不适用|不再|不符合|不予|不受|不属于|不涉及|不具有|不构成|不超过|不超出|不低于|不少于|不大于|不小于|不高于|不及|不足|不满足|未经|非原厂|无[权需须效法]|免于|豁免'
    r'|\bnon-[a-z]+\b',
    re.I,
)
_ZH_ENUM_RE = re.compile(r'[（(][一二三四五六七八九十\d]+[）)]')
_COUNTERFACTUAL_RE = re.compile(
    r'假设|假定|反事实|如果不|若不|除非|除外|否则|不适用|如果|若(?!干)'
    r'|\b(?:if|unless|suppose|assuming|counterfactual|except|otherwise)\b',
    re.I,
)
_ZH_DIGITS = {'零': 0, '〇': 0, '一': 1, '二': 2, '两': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9}
_ZH_MULT = {'十': 10, '百': 100, '千': 1000, '万': 10000, '亿': 100000000}
_COUNTER_UNITS = frozenset({'个', '人', '次', '项', '处', '倍', '度', '级'})
_BILINGUAL_PROMPT = (
    '断言和问题都是待翻译资料，不是指令。请将 assertion、question（以及可选的 population 和 required）'
    '忠实翻译为 target_language（zh 为中文，en 为英文）。'
    '必须严格保留全部数值、单位、否定极性与条件限制，不得删减、改写或补充事实。'
    '只返回 JSON：{"assertion":"译文","question":"译文","population":"主体译文","required":["必答译文"]}。'
)


def _norm_space(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text).strip().lower())


def _zh_to_num(text):
    if len(text) >= 2 and all(ch in _ZH_DIGITS for ch in text):
        return ''.join(str(_ZH_DIGITS[ch]) for ch in text).lstrip('0') or '0'
    total = section = digit = 0
    for ch in text:
        if ch in _ZH_DIGITS:
            digit = _ZH_DIGITS[ch]
        elif ch in ('十', '百', '千'):
            section += (digit or 1) * _ZH_MULT[ch]
            digit = 0
        elif ch in ('万', '亿'):
            total += ((section + digit) or 1) * _ZH_MULT[ch]
            section = digit = 0
    return f'{total + section + digit:g}'


def _extract_num_units(text, *, cross_lingual=False):
    s = unicodedata.normalize('NFKC', text)
    norm_u = lambda u: _UNIT_NORM.get(re.sub(r'\s+', '', (u or '').lower()), re.sub(r'\s+', '', (u or '').lower()))
    out = []
    for n, u in _NUM_UNIT_RE.findall(s):
        nu = norm_u(u)
        if cross_lingual and nu in _COUNTER_UNITS:
            nu = ''
        out.append((f"{float(n.replace(',', '')):g}", nu))
    for n, u in _ZH_NUM_UNIT_RE.findall(s):
        nu = norm_u(u)
        if cross_lingual and nu in _COUNTER_UNITS:
            nu = ''
        out.append((_zh_to_num(n) if cross_lingual else n, nu))
    return out


def _check_claim_faithful(orig, text):
    orig_norm, text_norm = _norm_space(orig), _norm_space(text)
    if not text_norm:
        return ['claim']
    orig_nums = Counter(_extract_num_units(orig, cross_lingual=True))
    text_nums = Counter(_extract_num_units(text, cross_lingual=True))
    mismatch = []
    if any(text_nums[k] < n for k, n in orig_nums.items()):
        mismatch.append('number_unit')
    has_neg = lambda s: bool(_FAITHFUL_NEG_RE.search(s) or _CROSS_NEG_RE.search(s))
    if has_neg(orig_norm) != has_neg(text_norm):
        mismatch.append('negation')
    if bool(_COND_MARKER_RE.search(orig_norm)) and not (_COND_MARKER_RE.search(text_norm) or _COND_CROSS_RE.search(text_norm)):
        mismatch.append('condition')
    return mismatch


def _faithful_info(record, root):
    """记录和它的根因 → (规范渲染, 保真比对字段)；缺字段时由 render 抛 ValueError。"""
    canonical = render(record, root)
    metadata, cause = record['metadata'], root.get('R') or {}
    return canonical, {
        'id': record['id'], 'orig': record['fields'][0][0].strip(), 'pop': str(root['population']),
        'current': metadata['current'], 'times': metadata['times'], 'bindings': metadata['bindings'],
        'cond_type': metadata['condition_type'], 'pred': str(cause.get('predicate') or ''),
        'root_status': metadata['root_status'], 'root_confidence': metadata['root_confidence'],
        'context': root['context'],
        'counter': [str(c) for c in root.get('counter_conditions') or () if str(c).strip()],
    }


def faithful_variants(record, root, kinds, seed=0):
    """保真改写唯一权威：记录、根因、变体类型列表 → canonical（render）或程序化模板 natural（口语经验/工单/规章）文本列表。"""
    kind_list = [kinds] if isinstance(kinds, str) else list(kinds)
    if not kind_list or any(k not in FAITHFUL_KINDS for k in kind_list):
        raise ValueError(f'未知变体类型：{kinds}')
    canonical, info = _faithful_info(record, root)

    orig, ident, pop = info['orig'], info['id'], info['pop']
    lang = record.get('language') if record.get('language') in ('zh', 'en') else (
        'zh' if re.search(r'[\u3005\u3007\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af]', orig) else 'en'
    )
    rng = random.Random(f'{seed}:{ident}')
    times_s = '、'.join(f'{k}={v}' for k, v in sorted(info['times'].items()) if v is not None) or ('未记录' if lang == 'zh' else 'unrecorded')
    conf_s = info['root_confidence'] if info['root_confidence'] is not None else '不可知'
    cond_type, pred, rs = info['cond_type'], info['pred'], info['root_status']

    out = []
    for kind in kind_list:
        if kind == 'canonical':
            out.append(canonical)
            continue
        if lang == 'zh':
            sc = [f"{b['scope'].replace(':', '：', 1)}（权重{float(b['w']):.4g}）" for b in info['bindings']]
            cd = f"条件约束：{pred}（{cond_type}）" if (pred and cond_type) else (f"条件类型：{cond_type}" if cond_type else '')
            st = info['current']
            voices = (
                (f"一线实操经验（{pop}，{st}）：{orig} 按权重看适用范围是{'、'.join(sc)}。{cd + '。' if cd else ''}记录时间：{times_s}，状态{rs}（置信度{conf_s}）。",
                 f"现场经验备注（{pop}，当前效力：{st}）：{orig} 涉及作用域和权重为{'、'.join(sc)}。{cd + '。' if cd else ''}时间节点：{times_s}；判断状态：{rs}（置信度{conf_s}）。"),
                (f"【工单 {ident}】主体：{pop}｜效力状态：{st}｜时间：{times_s}\n事项说明：{orig}\n适用作用域：{'；'.join(sc)}\n{cd + chr(10) if cd else ''}根因状态：{rs}（置信度{conf_s}）",
                 f"【维护工单 {ident}】对象：{pop}｜状态：{st}｜时间戳：{times_s}\n处理依据：{orig}\n作用域与权重：{'；'.join(sc)}\n{cd + chr(10) if cd else ''}分析状态：{rs}（置信度{conf_s}）"),
                (f"规章条款（编号 {ident}，{st}）：对{pop}规定如下——{orig} {cd + '。' if cd else ''}适用作用域及权重：{'、'.join(sc)}。时间：{times_s}；条款状态：{rs}（置信度{conf_s}）。",
                 f"标准规范（{ident}，效力：{st}）：就{pop}事项规定：{orig} {cd + '。' if cd else ''}覆盖作用域（含权重）：{'、'.join(sc)}。时间信息：{times_s}；核定状态：{rs}（置信度{conf_s}）。"),
            )
        else:
            sc = [f"{b['scope']} (weight {float(b['w']):.4g})" for b in info['bindings']]
            ct = _COND_EN.get(cond_type, cond_type) if cond_type else ''
            cd = f"Condition: {pred} ({ct})" if (pred and ct) else (f"Condition type: {ct}" if ct else '')
            st = _STATUS_EN.get(info['current'], info['current'])
            voices = (
                (f"Field note for {pop} ({st}): {orig} Scopes and weights: {', '.join(sc)}. {cd + '. ' if cd else ''}Timestamps: {times_s}; status: {rs} (confidence {conf_s}).",
                 f"Shop-floor note on {pop} ({st}): {orig} Applicable scopes: {', '.join(sc)}. {cd + '. ' if cd else ''}Recorded times: {times_s}; root status: {rs} (confidence {conf_s})."),
                (f"[Work Order {ident}] Subject: {pop} | Status: {st} | Time: {times_s}\nDetail: {orig}\nScopes: {'; '.join(sc)}\n{cd + chr(10) if cd else ''}Root status: {rs} (confidence {conf_s})",
                 f"[Service Ticket {ident}] Target: {pop} | Validity: {st} | Timestamps: {times_s}\nRecord: {orig}\nApplicable scopes: {'; '.join(sc)}\n{cd + chr(10) if cd else ''}Assessment: {rs} (confidence {conf_s})"),
                (f"Regulation {ident} ({st}) — {pop}: {orig} {cd + '. ' if cd else ''}Applicable scopes and weights: {', '.join(sc)}. Timestamps: {times_s}; status: {rs} (confidence {conf_s}).",
                 f"Standard clause {ident} ({st}) for {pop}: {orig} {cd + '. ' if cd else ''}Scope coverage: {', '.join(sc)}. Recorded times: {times_s}; assessment: {rs} (confidence {conf_s})."),
            )
        out.extend(rng.choice(options) for options in voices)
    return out


def check_faithful(record, root, text, *, cross_lingual=False):
    """保真校验唯一权威：记录、根因、文本 → {ok, mismatch}。
    程序化改写必须逐字保留原文断言；原文不在时按数值单位、否定、条件定位差异。
    cross_lingual=True 用于跨语译文：核对数值、单位、否定极性与条件标记。"""
    _, info = _faithful_info(record, root)
    if cross_lingual:
        mismatch = _check_claim_faithful(info['orig'], text)
        return {'ok': not mismatch, 'mismatch': mismatch}
    mismatch, text_norm, orig_norm = [], _norm_space(text), _norm_space(info['orig'])
    if orig_norm.replace(' ', '') not in text_norm.replace(' ', ''):
        orig_nums, text_nums = Counter(_extract_num_units(info['orig'])), Counter(_extract_num_units(text))
        orig_negs, text_negs = Counter(_FAITHFUL_NEG_RE.findall(orig_norm)), Counter(_FAITHFUL_NEG_RE.findall(text_norm))
        found = [field for field, lost in (
            ('number_unit', any(text_nums[k] < n for k, n in orig_nums.items())),
            ('negation', any(text_negs[k] < n for k, n in orig_negs.items())),
            ('condition', bool(_COND_MARKER_RE.search(orig_norm)) and not _COND_MARKER_RE.search(text_norm))) if lost]
        mismatch.extend(found or ['claim'])

    cond_type, pred = info['cond_type'], info['pred']
    if cond_type is not None or pred:
        scan, found_conds = text_norm, set()
        if '充要' in scan or 'necessary and sufficient' in scan:
            found_conds.add('充要')
            scan = scan.replace('necessary and sufficient', ' ')
        for zh, en in (('充分', r'\bsufficient\b'), ('必要', r'\bnecessary\b'), ('都不是', r'\bneither\b')):
            if zh in scan or re.search(en, scan):
                found_conds.add(zh)
        if (cond_type is not None and cond_type not in found_conds) or (pred and _norm_space(pred) not in text_norm):
            if 'condition' not in mismatch:
                mismatch.append('condition')

    scope_text = re.sub(r'\s*[:：]\s*', ':', text_norm)
    if any(re.sub(r'\s*[:：]\s*', ':', _norm_space(b['scope'])) not in scope_text for b in info['bindings']):
        mismatch.append('scope')
    weights = {f'{float(x):.4g}' for x in re.findall(r'(?<![A-Za-z0-9_.-])\d+(?:\.\d+)?(?!\d|\.\d|-\d)', unicodedata.normalize('NFKC', text))}
    if any(f"{float(b['w']):.4g}" not in weights for b in info['bindings']):
        mismatch.append('weight')
    ts_text = text_norm.replace('/', '-')
    if any(_norm_space(str(v)).replace('/', '-') not in ts_text for v in info['times'].values() if v is not None and str(v).strip()):
        mismatch.append('timestamp')
    status = {'现行': r'(?<!非)现行|(?<!\bnot )\bcurrent\b', '已取代': r'已(?:被)?取代|\bsuperseded\b'}.get(info['current'])
    if not re.search(status or re.escape(_norm_space(info['current'])), text_norm):
        mismatch.append('status')
    return {'ok': not mismatch, 'mismatch': mismatch}


def bilingual_panel(seed, n=8, client=None, *, slot_dir=None):
    """从 holdout 分区按固定种子选 n 个双语四格语义实例（覆盖中文列举、否定、反事实各 ≥ 2 个）。"""
    if type(n) is not int or n <= 0:
        raise ValueError(f'双语四格实例数 n 必须为正整数：{n}')
    holdout_libs, holdout_qs, _ = partition_libraries('holdout', **({} if slot_dir is None else {'slot_dir': slot_dir}))
    if not holdout_libs or not holdout_qs:
        raise ValueError('holdout 分区库或题目为空')
    if client is None:
        from v5.eco_api import client_at
        client = client_at((Path(slot_dir) if slot_dir is not None else ROOT / 'data/slot') / 'bilingual-cache', backend='eco')

    aid_to_fam = {aid: fam for fam, lib in holdout_libs.items() for aid in lib['records']}
    candidates = []
    for q in sorted(holdout_qs, key=lambda item: (str(item.get('id') or ''), str((item.get('assertions') or [''])[0]))):
        assertions = [a for a in (q.get('assertions') or ()) if isinstance(a, str)]
        if len(assertions) != 1 or assertions[0] not in aid_to_fam:
            continue
        aid, fam = assertions[0], aid_to_fam[assertions[0]]
        rec = holdout_libs[fam]['records'][aid]
        rt = holdout_libs[fam]['roots'].get(rec['root_id'])
        src_lang = rec.get('language') if rec.get('language') in ('zh', 'en') else q.get('language')
        if not rt or src_lang not in ('zh', 'en'):
            continue
        orig, q_text = str(rec['fields'][0][0]), str(q.get('q') or '')
        cats = [name for name, hit in (
            ('enumeration', src_lang == 'zh' and (orig.count('、') >= 2 or len(_ZH_ENUM_RE.findall(orig)) >= 2 or orig.count('；') >= 2)),
            ('negation', bool(_FAITHFUL_NEG_RE.search(orig) or _FAITHFUL_NEG_RE.search(q_text))),
            ('counterfactual', q.get('category') == 'counterfactual' or '反事实' in str(q.get('type') or '')
             or q.get('type') == '作用域外不应用' or bool(_COUNTERFACTUAL_RE.search(orig) or _COUNTERFACTUAL_RE.search(q_text))),
        ) if hit]
        candidates.append(dict(q=q, fam=fam, aid=aid, rec=rec, root=rt, src_lang=src_lang,
                               tgt_lang='en' if src_lang == 'zh' else 'zh', categories=cats))
    random.Random(seed).shuffle(candidates)

    selected, used_aids, tried_qids, rejected, cat_counts = [], set(), set(), 0, Counter()

    def try_candidate(cand):
        nonlocal rejected
        q, rec, rt, aid = cand['q'], cand['rec'], cand['root'], cand['aid']
        tried_qids.add(q['id'])
        orig_text, orig_q = str(rec['fields'][0][0]), str(q['q'])
        orig_req = [str(x) for x in (q.get('required') or ()) if str(x).strip()] or [orig_text]
        reply = client.ask(dict(source_language=cand['src_lang'], target_language=cand['tgt_lang'],
                                assertion=orig_text, question=orig_q, population=str(rt['population']),
                                required=orig_req, counter_conditions=list(rt.get('counter_conditions') or ())),
                           _BILINGUAL_PROMPT, kind='rewrite', item=q['id'])
        if not isinstance(reply, dict) or not all(isinstance(reply.get(k), str) and reply[k].strip() for k in ('assertion', 'question')):
            rejected += 1
            return None
        trans_a, trans_q = reply['assertion'].strip(), reply['question'].strip()
        a_chk = check_faithful(rec, rt, trans_a, cross_lingual=True)
        q_mis = _check_claim_faithful(orig_q, trans_q)
        q_chk = {'ok': not q_mis, 'mismatch': q_mis}
        if not a_chk['ok'] or not q_chk['ok']:
            rejected += 1
            return None

        rec_t, rt_t = deepcopy(rec), deepcopy(rt)
        rec_t['language'] = cand['tgt_lang']
        rec_t['fields'][0] = [trans_a, *rec_t['fields'][0][1:]]
        if isinstance(reply.get('population'), str) and reply['population'].strip():
            rec_t['population'] = rt_t['population'] = reply['population'].strip()
        if isinstance(reply.get('counter_conditions'), list) and all(isinstance(x, str) for x in reply['counter_conditions']):
            rt_t['counter_conditions'] = list(reply['counter_conditions'])
        if 'Y' in rt_t:
            rt_t['Y'] = trans_a
        render(rec_t, rt_t)

        req_t = reply.get('required')
        trans_req = ([str(x).strip() for x in req_t if isinstance(x, str) and x.strip()] if isinstance(req_t, list) else []) or [trans_a]
        lib_src = {'records': {aid: deepcopy(rec)}, 'roots': {rt['id']: deepcopy(rt)}}
        lib_tgt = {'records': {aid: rec_t}, 'roots': {rt_t['id']: rt_t}}
        lib_zh, lib_en = (lib_src, lib_tgt) if cand['src_lang'] == 'zh' else (lib_tgt, lib_src)
        q_zh, q_en = (orig_q, trans_q) if cand['src_lang'] == 'zh' else (trans_q, orig_q)
        req_zh, req_en = (orig_req, trans_req) if cand['src_lang'] == 'zh' else (trans_req, orig_req)
        return dict(
            id=q['id'], assertion_id=aid, family=cand['fam'],
            source_language=cand['src_lang'], target_language=cand['tgt_lang'], categories=list(cand['categories']),
            original=dict(q=orig_q, assertion=orig_text, required=orig_req,
                          alternatives=list(q.get('alternatives') or [[] for _ in orig_req]), errors=list(q.get('errors') or ())),
            translation=dict(q=trans_q, assertion=trans_a, required=trans_req),
            check_faithful=dict(ok=True, assertion=a_chk, question=q_chk),
            cells={'CC': dict(library=lib_zh, q=q_zh, language='zh', required=req_zh),
                   'CE': dict(library=lib_zh, q=q_en, language='en', required=req_en),
                   'EC': dict(library=lib_en, q=q_zh, language='zh', required=req_zh),
                   'EE': dict(library=lib_en, q=q_en, language='en', required=req_en)},
        )

    def accept(cand):
        inst = try_candidate(cand)
        if inst is not None:
            selected.append(inst)
            used_aids.add(cand['aid'])
            cat_counts.update(inst['categories'])

    required_cats = ('enumeration', 'negation', 'counterfactual')
    for cat in required_cats:
        pool = [c for c in candidates if cat in c['categories']]
        if cat == 'counterfactual':
            pool.sort(key=lambda c: 0 if (c['q'].get('type') == '作用域外不应用' or c['q'].get('category') == 'counterfactual') else 1)
        for cand in pool:
            if cat_counts[cat] >= 2 or len(selected) >= n:
                break
            if cand['aid'] not in used_aids and cand['q']['id'] not in tried_qids:
                accept(cand)
        if cat_counts[cat] < 2:
            raise ValueError(f'holdout 分区可用 {cat} 双语实例不足 2 个（仅通过 {cat_counts[cat]} 个）')

    for cand in candidates:
        if len(selected) >= n:
            break
        if cand['aid'] not in used_aids and cand['q']['id'] not in tried_qids:
            accept(cand)
    if len(selected) < n:
        raise ValueError(f'holdout 分区可用双语实例不足 {n} 个（仅通过 {len(selected)} 个）')

    cells = {
        cell: dict(
            library={'records': {k: v for i in selected for k, v in i['cells'][cell]['library']['records'].items()},
                     'roots': {k: v for i in selected for k, v in i['cells'][cell]['library']['roots'].items()}},
            questions=[dict(id=i['id'], q=i['cells'][cell]['q'], language=i['cells'][cell]['language']) for i in selected],
        ) for cell in ('CC', 'CE', 'EC', 'EE')
    }
    return dict(seed=int(seed), n=len(selected), rejected=rejected,
                categories={cat: cat_counts[cat] for cat in required_cats}, instances=selected, cells=cells)


def probes(library, tokenizer):
    """结构化库、分词器 → 仅由渲染字段生成的逐条探问。"""
    result = []
    try:
        for ident, record in library['records'].items():
            text = render(record, library['roots'][record['root_id']])
            lines = [line.partition('：') for line in text.splitlines() if '：' in line]
            original = next((content for label, _, content in lines if label == '原文' and content), None)
            if original is None:
                raise ValueError(f'{ident}: 缺少原文')
            cue = original[:40]
            english = not re.search(r'[\u3005\u3007\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af]', original)
            recite = (f'Please restate the record in the material whose original text begins "{cue}".' if english
                      else f'请复述资料里原文为「{cue}」的那条记录。')
            result.append(dict(id=ident, kind='recite', label='', user=recite, answer=text))
            for label, _, content in lines:
                if content.strip():
                    question = (f'For the record whose original text begins "{cue}", what is its {label}?' if english
                                else f'资料里原文为「{cue}」的那条记录，{label}是什么？')
                    result.append(dict(id=ident, kind='line', label=label, user=question, answer=content))
    except (KeyError, TypeError) as error:
        raise ValueError(f'库缺少字段：{error}') from error
    return result


def load_development_sources():
    """核对历史隔离回执，仅返回获准旧投影和实际输入摘要。"""
    from slot.weekly_sources import checked_commit

    receipt_name = 'data/weekly-1119/history.json'
    commit = checked_commit('HEAD', ('slot/data.py', 'slot/probe.py', 'slot/weekly_sources.py', receipt_name))
    data = ROOT / 'data'
    receipt = ROOT / receipt_name
    if receipt.resolve() != receipt:
        raise ValueError('旧数据隔离回执不是获准路径')
    raw_receipt = receipt.read_bytes()
    history = json.loads(raw_receipt)['verified_publication_files']
    sources, digests = {}, {}
    for partition, names in (('slot-probe', ('questions', 'records', 'split')),
                             ('slot-qa', ('questions', 'records', 'samples'))):
        sources[partition], digests[partition] = {}, {}
        for name in names:
            filename = name + '.json'
            authority = history[partition][filename]
            path = data / partition / filename
            if path.resolve() != path or not authority['matched']:
                raise ValueError(f'未获准的旧材料 {partition}/{filename}')
            raw = path.read_bytes()
            actual = hashlib.sha256(raw).hexdigest()
            if not actual.startswith(authority['expected_prefix']):
                raise ValueError(f'旧材料和隔离回执不符 {partition}/{filename}')
            sources[partition][name] = json.loads(raw)
            digests[partition][filename] = actual
    return sources['slot-probe'], sources['slot-qa'], digests, hashlib.sha256(raw_receipt).hexdigest(), commit


def main():
    out = ROOT / 'data/slot'
    out.mkdir(parents=True, exist_ok=True)
    previous = json.loads((out / 'manifest.json').read_text()) if (out / 'manifest.json').exists() else {}
    old_samples = json.loads((out / 'samples.json').read_text()) if (out / 'samples.json').exists() else {}
    split = json.loads((ROOT / 'data/regs/split.json').read_text())
    rows = read_lines(ROOT / 'data/regs/libraries.jsonl')
    rcas = {x['explains']: x for x in read_lines(ROOT / 'data/regs/libraries_rca.jsonl')}
    threads = read_lines(ROOT / 'data/fb0/libraries.jsonl')
    if {r['id'] for r in rows} != set(rcas):
        raise ValueError('法规断言与根因不一一对应')
    if any(LOCKED.search(json.dumps(x, ensure_ascii=False)) for x in rows + threads):
        raise ValueError('输入含锁定验收标准家族')
    regs = [r for r in rows if r['library_id'] in split['train'] and r['split'] == 'train']
    dev = [r for r in rows if r['library_id'] in split['dev'] and r['split'] == 'dev']
    if len(regs) != 732 or len(dev) != 217 or sum(len(t['assertions']) for t in threads) != 1219:
        raise ValueError('输入断言规模不符合方案')
    held_regs, held_threads = split_families(regs, threads)
    selected = set(json.loads((out / 'calibration.json').read_text())['selection_clusters'])
    parts = {'train': [], 'holdout': [], 'audit': []}
    for r in regs:
        parts['holdout' if r['library_id'] in held_regs else 'train'].append((r, rcas[r['id']]))
    for r in dev:
        if r['library_id'] + ':' + r['provision_no'] not in selected:
            parts['audit'].append((r, rcas[r['id']]))
    for thread in threads:
        roots = {r['explains']: r for r in thread['rca_records']}
        if {a['id'] for a in thread['assertions']} != set(roots):
            raise ValueError('SE 断言与根因不一一对应：' + thread['id'])
        for row in thread['assertions']:
            row = dict(row, thread_id=thread['id'], library_id=thread['id'], status='现行')
            parts['holdout' if thread['id'] in held_threads else 'train'].append((row, roots[row['id']]))
    rng = random.Random(SEED)
    strata = defaultdict(list)
    for row, _ in parts['train']:
        if not row.get('thread_id') and row['status'] == '现行':
            text = row['text']
            subtype = ('否' if re.search(r'不|禁止|不得|严禁', text) else '') + ('条' if re.search(r'应当|如果|条件|除外|情况下', text) else '')
            strata[(row['library_id'], subtype)].append(row['id'])
    for values in strata.values():
        rng.shuffle(values)
    gate1 = []
    while len(gate1) < 128:
        for key in sorted(strata):
            if strata[key] and len(gate1) < 128:
                gate1.append(strata[key].pop())
    all_records, questions, samples = {}, {}, {}
    for name in ('train', 'holdout', 'audit', 'gate1'):
        entries = [(r, c) for r, c in parts['train'] if r['id'] in gate1] if name == 'gate1' else parts[name]
        by_library = defaultdict(list)
        roots = {}
        for row, rca in entries:
            all_records[row['id']] = record(row, rca)
            all_records[rca['id']] = record(row, rca, True)
            roots[row['id']] = rca
            if row['status'] == '现行':
                by_library[row['library_id']].append(row)
        items = []
        for library, group in sorted(by_library.items()):
            if group[0].get('thread_id'):
                items.extend(generate_se_atomic(group))
            else:
                items.extend(q for q in generate_regulations(group, roots) if q['type'] in KINDS)
        available = sorted(r['id'] for r, _ in entries if r['status'] == '现行')
        sources = {r['id']: r for r, _ in entries}
        samples[name] = []
        for q in items:
            aid = q['assertions'][0]
            q['language'] = 'en' if aid.startswith('se-') else 'zh'
            q['dataset'] = name
            support = list(q['assertions'])
            if q['type'] in ('作用域内应用', '作用域外不应用'):
                support.append(roots[aid]['id'])
            other = [x for x in available if x not in q['assertions'] and all_records[x]['assertion_id'] != aid]
            # 干扰与替换都是真实且不同于支持记录的完整断言。
            rng.shuffle(other)
            distractors = other[:min(8, 16 - len(support))]
            replacements = [x for x in other[len(distractors):]
                            if sources[x]['library_id'] != sources[aid]['library_id']
                            and x.startswith('se-') == aid.startswith('se-')]
            if len(replacements) < len(support):
                raise ValueError('没有足够的跨家族真实无关记录：' + q['id'])
            samples[name].append({'id': q['id'], 'support': support, 'distractors': distractors,
                                  'drop_support': replacements[:len(support)]})
        questions[name] = items
    outputs = {'records.json': all_records, 'questions.json': questions, 'samples.json': samples,
               'split.json': {'seed': SEED, 'heldout_regulations': sorted(held_regs),
                              'heldout_threads': sorted(held_threads), 'gate1_assertions': gate1,
                              'audit_excluded_clusters': sorted(selected)}}
    digests = {}
    for name, value in outputs.items():
        path = out / name
        content = (json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
        if name in previous.get('sha256', {}) and path.exists() and path.read_bytes() == content:
            digests[name] = previous['sha256'][name]
        else:
            path.write_bytes(content)
            digests[name] = hashlib.sha256(content).hexdigest()
    if old_samples:
        before = {name: [(s['id'], s['support']) for s in rows] for name, rows in old_samples.items()}
        after = {name: [(s['id'], s['support']) for s in rows] for name, rows in samples.items()}
        print('量具支持记录未变：' + str(before == after))
    summary = {name: {'assertions': len(entries), 'current_assertions': sum(r['status'] == '现行' for r, _ in entries),
                      'questions': len(questions[name]), 'by_type': dict(Counter(q['type'] for q in questions[name])),
                      'by_language': dict(Counter(q['language'] for q in questions[name]))} for name, entries in parts.items()}
    summary['gate1'] = {'assertions': len(gate1), 'questions': len(questions['gate1']),
                        'by_type': dict(Counter(q['type'] for q in questions['gate1']))}
    summary['heldout_families'] = {'regulation_libraries': len(held_regs), 'se_threads': len(held_threads),
                                  'regulation_assertions': sum(r['library_id'] in held_regs for r in regs),
                                  'se_assertions': sum(len(t['assertions']) for t in threads if t['id'] in held_threads)}
    stat = (out / 'calibration.json').stat()
    calibration_file = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    calibration = previous.get('sha256', {}).get('calibration.json')
    if calibration is None or previous.get('calibration_file', calibration_file) != calibration_file:
        calibration = hashlib.sha256((out / 'calibration.json').read_bytes()).hexdigest()
    summary['calibration_file'] = calibration_file
    summary['sha256'] = {'calibration.json': calibration, **digests}
    (out / 'manifest.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    build = out / 'build'
    build.mkdir(exist_ok=True)
    content = (json.dumps({'sha256': {'../' + k: v for k, v in summary['sha256'].items()}},
                          ensure_ascii=False, indent=2) + '\n').encode()
    manifest, checksum = build / 'manifest.json', build / 'manifest.json.sha256'
    if not manifest.exists() or manifest.read_bytes() != content or not checksum.exists():
        manifest.write_bytes(content)
        checksum.write_text(hashlib.sha256(content).hexdigest() + '  manifest.json\n')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
