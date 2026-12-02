"""Two-stage natural-language root-cause & full-scope assertion structurer (Rule 2)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from itertools import zip_longest
import json
import logging
from math import ceil
from pathlib import Path
import re
from time import perf_counter
from typing import Any
from uuid import uuid4

from rolling.sandbox_suites import assert_no_dim2_leakage
from rolling.session_runner import FixedHeader, SingleTurnInput
from rolling.state_engine import RollingTurnEvent, check_or_strip_target_leakage

_LOG = logging.getLogger(__name__)
_RELATIONS: dict[str, tuple[bool, bool]] = {
    '充要条件': (True, True),
    '充分条件': (True, False),
    '必要条件': (False, True),
    '都不是': (False, False),
}

_FOR_PREFIX_RE = re.compile(r'^\s*For\s+[^,]+,\s*', re.IGNORECASE)
_PROTOCOL_WRAP_RE = re.compile(
    r'<(tool_call|tool_response|system-reminder)\b[^>]*>.*?(?:</\1>|$)',
    re.DOTALL | re.IGNORECASE,
)
_NON_LEXICAL_PREFIXES = ('constraint:', 'layout:', 'interaction:', 'offline_policy', 'taboo', 'format:')
_LEXICAL_KEY_PREFIXES = ('css_var:', 'const:', 'dom_id:', 'fact:')
_IDENT_KEY_PREFIXES = ('css_var:', 'const:', 'dom_id:')
_IDENT_TOKEN_RE = re.compile(r'^[#.]?[A-Za-z0-9_./:-]+$')
_FILE_NAME_RE = re.compile(r'\b([a-zA-Z0-9_-]+\.(?:html|css|js|mjs|ts|tsx|jsx|svg|json))\b')
_UNCERTAIN_RE = re.compile(
    r'也许|可能|猜测|不确定|暂不确定|未验证|待确认|不可知|\b(?:maybe|perhaps|guess|uncertain|unverified|probably)\b',
    re.IGNORECASE,
)
_LOG_LINE_RE = re.compile(
    r'^\s*\[?(?:\d{4}-\d\d-\d\d|[\w ]*?\d+-\d+\s*[|｜]|(?:log|obs|info|debug|warn|error)\s*[:|｜\]])', re.I,
)
_CLAUSE_RE = re.compile(r'[。；;，、,！？!?\n]|\.(?=\s|$)')
_PHATIC_BLOCK_RE = re.compile(
    r'''不|没|别|才怪|顺便|另外|而且|然后|以及|[？?"'“”‘’「」『』]|'''
    r'\b(?:not|no|never|and|but|also|then)\b', re.I,
)
_SCOPE_WEIGHTS = dict(root_carrier=0.95, governing_boundary=0.85,
                      contextual_medium=0.50, incidental_accompaniment=0.20)
_VALUE_FORMS = ('verbatim_symbol', 'causal_clause_graph', 'persona_register')
_OPAQUE_SESSION_RE = re.compile(r'^session-[0-9a-f-]{8,}$', re.IGNORECASE)
_NON_ATOMIC_VALUE_RE = re.compile(r'[<>。\n！？!?；;]')
_WORD_LIMIT = r'\d+(?:\s*[–—~～-]\s*\d+)?\s*字(?:以?内|左右)?'
_TRANSIENT_RE = re.compile(
    r'(?:并且?|同时)?\s*请?\s*(?:本轮|本次|当轮)?\s*(?:只|仅)?\s*(?:'
    r'(?:不|不要|不必|无需|无须|不需要|勿)调用(?:任何)?(?:工具|脚本)|'
    rf'(?:用|在|写|限制在|控制在|提供|输出|[按用].{{1,16}}口径写)?\s*{_WORD_LIMIT}\s*(?:回执|总结|回复)(?:本批(?:记录|数据))?|'
    rf'(?:回执|总结|回复)\s*(?:限(?:制)?(?:在|为)?|控制在|不超过)\s*{_WORD_LIMIT})'
)

STRUCTURER_HEADER = FixedHeader(
    system_text=(
        'You are an autonomous two-stage structured-assertion extractor for coding, roleplay, '
        'commission workspaces, multi-session dialogues, and factual or encyclopedic corpora. '
        'Output ONLY valid JSON with key "items". Extract ALL persistent specifications, '
        'entity-attribute-value facts (including third-person biographical, geographical, historical, '
        'organizational, and counterfactual or updated statements in articles and documents), '
        'dialogue events and timelines, candidate ideas or proposals, personal preferences, '
        'and interpersonal or roleplay addressing habits (e.g. "宝宝"). '
        'CRITICAL: Return {"items":[]} ONLY when the input contains nothing except routine per-turn '
        'execution or formatting meta-instructions (such as per-turn word-count targets like "用 150 字总结本批记录", '
        'tool-usage flags like "无需调用脚本", or observation headers like "以下为本批次实测数据") '
        'with zero factual statements, events, preferences, or specifications. '
        'For third-person or encyclopedic facts (e.g. "Marie Curie was born in Warsaw"), '
        'set subject_id to the specific entity ("Marie Curie"), conflict_key to "fact:<entity_attribute>", '
        'canonical_value to the exact target fact ("Warsaw"), value_form to "verbatim_symbol", '
        'and R.type to "充分条件" (forward=true, backward=false) grounded in the stated record. '
        'Give EVERY independent proposition its OWN specific conflict_key '
        '(e.g. "persona:self_title", "persona:metaphor", "taboo:style_ban", "taboo:service_scope", '
        '"format:section_order", "constraint:unknown_abstain", "css_var:--brand-primary", "const:MAX_RETRIES") '
        'so distinct rules NEVER overwrite each other; reuse the exact conflict_key ONLY when an explicit override updates that parameter. '
        'Split compound facts into atomic items. For "首份窑志编号 KILN-402，烧成温度 1280 度，司窑学徒小桐", '
        'emit fact:first_kiln_id = "KILN-402", fact:first_kiln_temp = "1280 度", '
        'and fact:first_kiln_apprentice = "小桐" as three separate items. '
        'Stage 1: perform genuine root-cause analysis R with exact type in '
        '["充要条件","充分条件","必要条件","都不是"], matching booleans forward/backward, cause, and conclusion; '
        'use "充分条件" (forward=true, backward=false) for deterministic workspace slot rules and slot overrides, '
        'based solely on this turn. '
        'Stage 2: decompose into ALL explicit and implicit positive-weight scopes (including non-sufficient/'
        'non-necessary scopes such as category, module, tool, file, factory). Classify each scope by its causal role: '
        'root_carrier, governing_boundary, contextual_medium, or incidental_accompaniment. Files mentioned alongside '
        'a rule are incidental unless the rule explicitly targets them. '
        'Provide subject_id (use "workspace" for workspace-wide coding, style, layout, persona, taboo, or format '
        'rules so temporal overrides share one slot key, and use exact entity or speaker names for third-person '
        'or biographical facts), value_form (verbatim_symbol for short atomic identifiers/values/names/dates only, '
        'causal_clause_graph for multi-word clauses or structural rules, or persona_register), and epistemic_state '
        '(confirmed for stated facts, candidate for proposals, unknowable for insufficient evidence). '
        'When given a "turns" list of consecutive dialogue turns, include "turn_id" on each item matching the turn where it was stated. '
        'Preserve the exact source_clause, including any uncertainty markers. Use persona_register for habitual '
        'address or interpersonal register, including standalone phatic utterances. '
        'Provide normalized conflict_key, canonical_value (for dom_id:#id emit only the bare "#id" selector without '
        'HTML tags), entity_cue (the specific named project, workshop, system, or entity without canonical_value), '
        'and three semantically diverse concept_views describing the attribute without its canonical_value: '
        'technical name in context, plain functional meaning, and everyday operating language. '
        'and secondary context (why_said, situation, credibility in ["可信","不可知"]). '
        'Write each assertion in the user\'s original language preserving all exact identifiers, numbers, names, and bracketed headers '
        '(e.g. "自称林掌柜，称顾客为茶友，使用窑火比喻", "只烧制传统柴窑陶器，拒绝承接工业模具报价", '
        '"回执严格按 [坯体查验]、[窑温记录]、[出窑签收] 排列", '
        '"--brand-primary: #2563eb", "MAX_RETRIES = 3", "未载明的配方参数须如实说不知道"); '
        'never start with "For X, ... with Z".'
    ),
    tools_json='',
    core_rules_text=(
        'JSON schema: {"items":[{"assertion":"--brand-primary: #2563eb",'
        '"conflict_key":"css_var:--name|const:NAME|fact:NAME|persona:NAME|taboo:NAME|format:NAME|constraint:NAME|'
        'target_file|offline_policy|dom_id:#id|layout:NAME|interaction:NAME",'
        '"canonical_value":"#2563eb","entity_cue":"北站仓储调度面板","source_clause":"--brand-primary: #2563eb",'
        '"subject_id":"workspace","value_form":"verbatim_symbol","epistemic_state":"confirmed",'
        '"concept_views":["根样式变量 --brand-primary 的主色设定","站点主视觉品牌配色","界面主题用什么主色"],'
        '"module":"样式变量|配置常量|档案事实|目标文件|离线约束|页面结构|交互逻辑|页面规范|人设规范|禁忌约束|输出格式|通用约束",'
        '"category":"前端页面|角色委托|工作区规范",'
        '"R":{"type":"充分条件","forward":true,"backward":false,"cause":"...","conclusion":"..."},'
        '"scopes":[{"type":"模块","value":"样式变量","role":"root_carrier"}],'
        '"context":{"why_said":"...","situation":"...","credibility":"可信"}}]}'
    ),
)


@dataclass(frozen=True)
class CompletedTurnPayload:
    turn_id: int
    timestamp: str
    workspace_id: str
    user_text: str
    assistant_text: str
    tool_outcomes: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class _StructuredTurnEvent(RollingTurnEvent):
    structured_payload: dict[str, Any] = field(kw_only=True)


def _check_dim2_recursive(value: Any) -> None:
    if isinstance(value, str):
        assert_no_dim2_leakage(value)
    elif isinstance(value, dict):
        for k, v in value.items():
            _check_dim2_recursive(k)
            _check_dim2_recursive(v)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_dim2_recursive(item)


def _sanitize_assertion(text: str) -> str:
    cleaned = ' '.join((text or '').split()).strip()
    if not cleaned:
        return '工作区当前轮次未提供明确断言。'
    if _FOR_PREFIX_RE.match(cleaned):
        cleaned = f'规范要求：{cleaned}'
    return cleaned


def _normalize_conflict_key(raw_key: str, fallback: str) -> str:
    candidate = (raw_key or '').strip() or fallback
    candidate = re.sub(r'\s*[:：]\s*', ':', candidate)
    candidate = re.sub(r'\s+', '_', candidate)
    low = candidate.lower()
    if candidate.startswith('--'):
        return f'css_var:{low}'
    if low.startswith('css_var:'):
        name = candidate.split(':', 1)[1]
        if name.startswith('--'):
            return f'css_var:{name.lower()}'
        return f'css_var:--{name}' if name.islower() else f'css_var:{name}'
    if low.startswith('const:'):
        return f'const:{candidate.split(":", 1)[1]}'
    if low.startswith('dom_id:'):
        ident = low.split(':', 1)[1].strip()
        return f'dom_id:{ident}' if ident.startswith('#') else f'dom_id:#{ident}'
    return low


def _sanitize_concept_views(
    raw_views: Any, *, canonical_value: str, conflict_key: str, assertion: str,
    cause: str, conclusion: str, entity_cue: str, module_name: str,
) -> list[str]:
    literal = ' '.join(canonical_value.split())
    candidates = raw_views if isinstance(raw_views, list) else []
    views: dict[str, str] = {}
    attribute = conflict_key.partition(':')[2] or conflict_key
    for candidate in (*candidates, assertion, conclusion, cause, entity_cue,
                      f'{module_name} · {attribute}', f'{attribute}的取值', f'{module_name}的配置项'):
        if not isinstance(candidate, str):
            continue
        stripped = check_or_strip_target_leakage(' '.join(candidate.split()), literal, strip=True)
        view = ' '.join(str(stripped).split()).strip(' :：=,，。·')
        if not view or (literal and check_or_strip_target_leakage(view, literal)):
            continue
        try:
            assert_no_dim2_leakage(view)
        except RuntimeError:
            continue
        views.setdefault(view.casefold(), view)
        if len(views) == 3:
            return list(views.values())
    return list(views.values())


def _default_module_for_slot(conflict_key: str) -> str:
    if conflict_key.startswith('css_var:'):
        return '样式变量'
    if conflict_key.startswith('const:'):
        return '配置常量'
    if conflict_key.startswith('fact:'):
        return '档案事实'
    if conflict_key.startswith('persona'):
        return '人设规范'
    if conflict_key.startswith('taboo'):
        return '禁忌约束'
    if conflict_key.startswith('format'):
        return '输出格式'
    if conflict_key.startswith('constraint'):
        return '通用约束'
    if conflict_key == 'target_file':
        return '目标文件'
    if conflict_key == 'offline_policy':
        return '离线约束'
    if conflict_key.startswith('dom_id') or conflict_key == 'dom_structure':
        return '页面结构'
    if conflict_key.startswith('interaction'):
        return '交互逻辑'
    return '页面规范'


def _extract_basenames(
    tool_outcomes: list[dict[str, Any]],
    *texts: str,
    known_files: Sequence[str] = (),
) -> list[str]:
    names: list[str] = []
    for raw_path in known_files or ():
        cleaned = str(raw_path or '').strip()
        if cleaned:
            base = Path(cleaned).name
            if base and base not in names:
                names.append(base)
    turn_names: list[str] = []
    for outcome in tool_outcomes:
        if not isinstance(outcome, dict):
            continue
        raw_path = str(outcome.get('path') or '').strip()
        if raw_path:
            base = Path(raw_path).name
            if base and base not in turn_names:
                turn_names.append(base)
    if not turn_names:
        for text in texts:
            for match in _FILE_NAME_RE.finditer(text or ''):
                base = Path(match.group(1)).name
                if base and base not in turn_names:
                    turn_names.append(base)
    for base in turn_names:
        if base not in names:
            names.append(base)
    return names


def _build_scopes(
    workspace: str, basenames: list[str], raw_scopes: Any, module: str, category: str,
    conflict_key: str, assertion: str, canonical_value: str,
) -> list[dict[str, Any]]:
    roles = {
        ('使用工厂', workspace): 'governing_boundary',
        ('工具', 'DeepSeek-Harness'): 'contextual_medium',
        ('类目', category): 'contextual_medium',
        ('模块', module): 'contextual_medium',
        ('操作', f'{module}:{conflict_key}'): 'governing_boundary',
    }
    roles.update({('文件', base): 'incidental_accompaniment' for base in basenames})
    named_files = set(_FILE_NAME_RE.findall(assertion))
    if conflict_key == 'target_file' and canonical_value in named_files:
        roles['文件', canonical_value] = 'root_carrier'
    for scope in raw_scopes if isinstance(raw_scopes, list) else ():
        if not isinstance(scope, dict):
            continue
        kind, value = str(scope.get('type') or '').strip(), str(scope.get('value') or '').strip()
        if not kind or not value:
            continue
        if kind == '文件':
            value = Path(value).name
            if value not in named_files:
                roles[kind, value] = 'incidental_accompaniment'
                continue
        role = scope.get('role')
        if isinstance(role, str) and role in _SCOPE_WEIGHTS:
            roles[kind, value] = role
        else:
            roles.setdefault((kind, value), 'contextual_medium' if kind != '文件' else 'incidental_accompaniment')
    return [{'type': kind, 'value': value, 'w': _SCOPE_WEIGHTS[role], 'role': role}
            for (kind, value), role in sorted(roles.items())]


def _validate_and_normalize_relation(
    raw_r: Any,
    fallback_cause: str,
    fallback_conclusion: str,
) -> tuple[dict[str, Any], bool]:
    """Validate Stage-1 R; return (normalized_R, is_valid). Invalid/missing degrades to 都不是."""
    degraded = {
        'type': '都不是',
        'forward': False,
        'backward': False,
        'cause': fallback_cause or '不可知',
        'conclusion': fallback_conclusion,
    }
    if not isinstance(raw_r, dict):
        return degraded, False
    r_type = raw_r.get('type')
    if not isinstance(r_type, str) or r_type not in _RELATIONS:
        return degraded, False
    exp_fwd, exp_bwd = _RELATIONS[r_type]
    fwd = raw_r.get('forward', exp_fwd)
    bwd = raw_r.get('backward', exp_bwd)
    cause = str(raw_r.get('cause') or '').strip()
    conclusion = str(raw_r.get('conclusion') or '').strip()
    if fwd is not exp_fwd or bwd is not exp_bwd or not cause or not conclusion:
        return degraded, False
    return {'type': r_type, 'forward': exp_fwd, 'backward': exp_bwd, 'cause': cause, 'conclusion': conclusion}, True


def _strip_protocol_wrappers(text: str) -> str:
    if not text:
        return ''
    cleaned = _PROTOCOL_WRAP_RE.sub(' ', text)
    lines = [' '.join(line.split()) for line in cleaned.splitlines()]
    return '\n'.join(line for line in lines if line).strip()


def _salvage_json_items(text: str, start_pos: int) -> list[dict[str, Any]] | None:
    arr_match = re.search(r'"items"\s*:\s*\[', text[start_pos:])
    idx = (start_pos + arr_match.end()) if arr_match else (start_pos + 1 if text[start_pos] == '[' else -1)
    if idx < 0:
        return None
    decoder = json.JSONDecoder()
    salvaged: list[dict[str, Any]] = []
    n = len(text)
    while idx < n:
        while idx < n and text[idx] in ' \t\r\n,':
            idx += 1
        if idx >= n or text[idx] == ']':
            break
        try:
            obj, idx = decoder.raw_decode(text, idx)
        except json.JSONDecodeError:
            break
        if isinstance(obj, dict) and ('assertion' in obj or 'R' in obj):
            salvaged.append(obj)
    return salvaged or None


def _parse_llm_json(raw_output: str) -> list[dict[str, Any]] | None:
    text = re.sub(
        r'^\s*(?:<think>.*?</think>\s*)+',
        '',
        (raw_output or '').strip(),
        flags=re.DOTALL | re.IGNORECASE,
    ).strip()
    if not text:
        return None
    start = re.search(r'\{\s*(?=["}])|\[\s*(?=[{\]"]|\d|true|false|null)', text)
    if not start:
        return None
    try:
        parsed, _ = json.JSONDecoder().raw_decode(text, start.start())
    except json.JSONDecodeError:
        return _salvage_json_items(text, start.start())
    if isinstance(parsed, dict):
        items = parsed.get('items')
        if isinstance(items, list):
            dicts = [x for x in items if isinstance(x, dict)]
            return dicts if (dicts or not items) else None
        if 'assertion' in parsed or 'R' in parsed:
            return [parsed]
        return None
    if isinstance(parsed, list):
        dicts = [x for x in parsed if isinstance(x, dict)]
        return dicts if (dicts or not parsed) else None
    return None


def _build_extractor_prompt(turn: dict[str, Any], workspace_id: str, user_text: str, assistant_text: str) -> str:
    outcomes = [
        {
            'name': str(o.get('name', '')),
            'ok': o.get('ok') is True,
            'path': str(o.get('path', '')),
            'summary': str(o.get('summary', ''))[:300],
        }
        for o in (turn.get('tool_outcomes') or [])
        if isinstance(o, dict)
    ]
    payload = {
        'workspace_id': workspace_id,
        'turn_id': turn.get('turn_id'),
        'timestamp': turn.get('timestamp'),
        'speaker_ref': turn.get('speaker_ref'),
        'subject_id': turn.get('subject_id') or turn.get('subject'),
        'role': turn.get('role'),
        'source_kind': turn.get('source_kind'),
        'user_text': user_text,
        'assistant_text': assistant_text,
        'tool_outcomes': outcomes,
    }
    return 'Extract all durable propositions from this completed turn as strict JSON:\n' + json.dumps(
        payload, ensure_ascii=False,
    )


_BLOCK_CHAR_LIMIT = 2400
_MAX_SINGLE_TURN_BLOCK_CHARS = 96000


def _build_window_extractor_prompt(window: Sequence[dict[str, Any]], workspace_id: str) -> str:
    payload = {
        'workspace_id': workspace_id,
        'turns': [
            {
                'turn_id': pt['turn_id'],
                'timestamp': pt['raw_timestamp'],
                'speaker_ref': pt['speaker'],
                'subject_id': pt['explicit_subject'],
                'role': pt['role'],
                'source_kind': pt['source_kind'],
                'user_text': pt['user_text'],
                'assistant_text': pt['assistant_text'],
            }
            for pt in window
        ],
    }
    return (
        'Extract all durable propositions from these consecutive dialogue turns as strict JSON '
        '(set "turn_id" on each item to the turn_id where it was stated):\n'
        + json.dumps(payload, ensure_ascii=False)
    )


def _resolve_window_item_index(
    item: dict[str, Any],
    window: Sequence[dict[str, Any]],
    tid_to_idx: dict[int, int],
) -> int:
    raw_tid = item.get('turn_id')
    if raw_tid is not None and not isinstance(raw_tid, bool):
        try:
            mapped = tid_to_idx.get(int(raw_tid))
            if mapped is not None:
                return mapped
        except (TypeError, ValueError):
            pass
    src_clause = str(item.get('source_clause') or '').strip()
    if src_clause:
        for idx in range(len(window) - 1, -1, -1):
            if src_clause in window[idx]['user_text'] or src_clause in window[idx]['assistant_text']:
                return idx
    probe = str(item.get('canonical_value') or item.get('assertion') or '').strip()
    if probe:
        for idx in range(len(window) - 1, -1, -1):
            combined = ' '.join(f"{window[idx]['user_text']} {window[idx]['assistant_text']}".split())
            if combined and check_or_strip_target_leakage(combined, probe):
                return idx
    return len(window) - 1


def _blocks(text: str):
    limit = min(_MAX_SINGLE_TURN_BLOCK_CHARS, max(_BLOCK_CHAR_LIMIT, ceil(len(text) / 3)))
    block = overlap = ''
    units = [seg for line in text.splitlines(keepends=True)
             for seg in re.split(r'(?<=[。！？!?])\s*|(?<=\.)(?=\s+)', line) if seg]
    for unit in units:
        for start in range(0, len(unit), limit):
            part = unit[start:start + limit]
            if len(block) + len(part) > limit and block:
                yield block
                block = overlap if len(overlap) + len(part) <= limit else ''
            block += part
            if part.strip():
                overlap = part if len(unit) <= 240 else ''
    if block or not text:
        yield block


def _normalize_timestamp(raw_ts: Any, base_dt: datetime, offset_us: int) -> str:
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        return (base_dt + timedelta(microseconds=offset_us)).isoformat(timespec='microseconds')
    text = raw_ts.strip()
    if re.fullmatch(r'\d{4}-\d\d-\d\d', text):
        return text
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        for fmt in ('%I:%M %p on %d %B, %Y', '%Y/%m/%d (%a) %H:%M'):
            try:
                return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc).isoformat(timespec='minutes')
            except ValueError:
                continue
        try:
            parsed = parsedate_to_datetime(text)
        except ValueError:
            return text
    utc = parsed.replace(tzinfo=parsed.tzinfo or timezone.utc).astimezone(timezone.utc)
    fraction = re.search(r'\d{2}:\d{2}:\d{2}[.,](\d+)', text)
    if fraction:
        return utc.isoformat(timespec='seconds').replace('+00:00', f'.{fraction[1]}+00:00')
    precision = 'minutes' if re.search(r'(?<![\d:+-])\d{2}:\d{2}(?![\d:])', text) else 'seconds'
    return utc.isoformat(timespec=precision)


def structure_completed_turns(
    turns: list[dict[str, Any]],
    workspace_id: str,
    generate_fn: Callable[[FixedHeader, SingleTurnInput], str] | None,
    *,
    known_files: Sequence[str] = (),
    phatic_cache: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> tuple[list[RollingTurnEvent], float]:
    """Structure completed turns. Pass an empty phatic cache and reuse it across calls."""
    if any(int(turn.get('dim_tag', 1)) == 2 for turn in turns if isinstance(turn, dict)):
        raise RuntimeError('Dimension 2 events are excluded from assertion admission')
    if generate_fn is None:
        raise ValueError('generate_fn is required as the single two-stage structurer authority')
    started = perf_counter()
    workspace = (workspace_id or 'default-workspace').strip()
    _check_dim2_recursive((workspace, known_files))
    seen_files = _extract_basenames([], known_files=known_files)
    events: list[RollingTurnEvent] = []
    now_utc = datetime.now(timezone.utc)
    ingest_seq = 0

    prepared: list[dict[str, Any]] = []
    for idx, turn in enumerate(turns):
        if not isinstance(turn, dict):
            continue
        _check_dim2_recursive(turn)
        turn_id = int(turn.get('turn_id', idx + 1))
        dim_tag = int(turn.get('dim_tag', 1))
        role = turn.get('role')
        native_text = str(turn.get('raw_text') or '')
        raw_user = str(turn.get('user_text') or (native_text if role != 'assistant' else ''))
        raw_assistant = str(turn.get('assistant_text') or (native_text if role == 'assistant' else ''))
        user_text = _strip_protocol_wrappers(raw_user)
        assistant_text = _strip_protocol_wrappers(raw_assistant)
        speaker = str(turn.get('speaker_ref') or role or 'user')
        explicit_subject = turn.get('subject_id') or turn.get('subject')
        source_msg_id = str(turn.get('source_msg_id') or turn.get('msg_id') or uuid4().hex)
        source_kind = str(turn.get('source_kind') or 'text')
        tool_outcomes = [o for o in (turn.get('tool_outcomes') or []) if isinstance(o, dict)]
        tool_succeeded = any(o.get('ok') is True for o in tool_outcomes)
        ts = _normalize_timestamp(turn.get('timestamp'), now_utc, idx * 1000)
        seen_files = _extract_basenames(tool_outcomes, user_text, assistant_text, known_files=seen_files)
        if not user_text and not assistant_text and not tool_outcomes:
            continue
        utterance = ' '.join((user_text or assistant_text).split())
        other_text = assistant_text if user_text else ''
        atomic = bool(
            utterance and source_kind == 'text' and not tool_outcomes
            and not _PHATIC_BLOCK_RE.search(user_text or assistant_text)
            and len([clause for clause in _CLAUSE_RE.split(user_text or assistant_text) if clause.strip()]) == 1
        )
        char_cost = len(user_text) + len(assistant_text) + 64
        prepared.append({
            'turn': turn, 'turn_id': turn_id, 'dim_tag': dim_tag, 'role': role,
            'raw_timestamp': turn.get('timestamp'), 'ts': ts,
            'user_text': user_text, 'assistant_text': assistant_text,
            'speaker': speaker, 'explicit_subject': explicit_subject,
            'source_msg_id': source_msg_id, 'source_kind': source_kind,
            'tool_outcomes': tool_outcomes, 'tool_succeeded': tool_succeeded,
            'seen_files': list(seen_files), 'utterance': utterance,
            'auxiliary': (other_text, explicit_subject, role),
            'cache_key': (workspace, speaker), 'atomic': atomic,
            'windowable': phatic_cache is None and not tool_outcomes and char_cost <= _BLOCK_CHAR_LIMIT,
            'char_cost': char_cost,
        })

    windows: list[list[dict[str, Any]]] = []
    cur_win: list[dict[str, Any]] = []
    cur_chars = 0
    for pt in prepared:
        if not pt['windowable']:
            if cur_win:
                windows.append(cur_win)
                cur_win, cur_chars = [], 0
            windows.append([pt])
            continue
        if cur_win and cur_chars + pt['char_cost'] > _BLOCK_CHAR_LIMIT:
            windows.append(cur_win)
            cur_win, cur_chars = [], 0
        cur_win.append(pt)
        cur_chars += pt['char_cost']
    if cur_win:
        windows.append(cur_win)

    turn_extractions: list[tuple[dict[str, Any], list[tuple[dict[str, Any], str, str]], Any]] = []
    for win in windows:
        if len(win) == 1:
            pt = win[0]
            entry = (
                phatic_cache.get(pt['cache_key'], {}).get(pt['utterance'])
                if phatic_cache is not None and pt['atomic'] else None
            )
            cached = entry['item'] if entry and entry['auxiliary'] == pt['auxiliary'] else None
            if cached is not None:
                extracted = [(cached, pt['user_text'], pt['assistant_text'])]
            else:
                extracted = []
                for block_id, (user_block, assistant_block) in enumerate(
                    zip_longest(_blocks(pt['user_text']), _blocks(pt['assistant_text']), fillvalue=''), 1,
                ):
                    prompt = _build_extractor_prompt(pt['turn'], workspace, user_block, assistant_block)
                    items = _parse_llm_json(generate_fn(STRUCTURER_HEADER, SingleTurnInput(user_text=prompt)))
                    if items is None:
                        _LOG.warning('Structurer returned invalid JSON (turn=%d, segment=%d)', pt['turn_id'], block_id)
                        pt['atomic'] = False
                        raw_fallback = ' '.join(s.strip() for s in (user_block, assistant_block) if s.strip())
                        items = ([{'assertion': raw_fallback, 'epistemic_state': 'unknowable',
                                   'value_form': 'causal_clause_graph',
                                   'R': {'type': '都不是', 'forward': False, 'backward': False,
                                         'cause': '证据不足', 'conclusion': _sanitize_assertion(raw_fallback)}}]
                                 if raw_fallback else [])
                    extracted.extend((item, user_block, assistant_block) for item in items)
            turn_extractions.append((pt, extracted, cached))
        else:
            prompt = _build_window_extractor_prompt(win, workspace)
            items = _parse_llm_json(generate_fn(STRUCTURER_HEADER, SingleTurnInput(user_text=prompt)))
            by_idx: dict[int, list[tuple[dict[str, Any], str, str]]] = {i: [] for i in range(len(win))}
            if items is None:
                _LOG.warning('Structurer returned invalid JSON (window turns %d..%d)', win[0]['turn_id'], win[-1]['turn_id'])
                for i, pt in enumerate(win):
                    pt['atomic'] = False
                    raw_fallback = ' '.join(s.strip() for s in (pt['user_text'], pt['assistant_text']) if s.strip())
                    if raw_fallback:
                        by_idx[i].append(({
                            'assertion': raw_fallback, 'epistemic_state': 'unknowable',
                            'value_form': 'causal_clause_graph',
                            'R': {'type': '都不是', 'forward': False, 'backward': False,
                                  'cause': '证据不足', 'conclusion': _sanitize_assertion(raw_fallback)},
                        }, pt['user_text'], pt['assistant_text']))
            else:
                tid_counts: dict[int, int] = {}
                for pt in win:
                    tid_counts[pt['turn_id']] = tid_counts.get(pt['turn_id'], 0) + 1
                tid_to_idx = {pt['turn_id']: i for i, pt in enumerate(win) if tid_counts[pt['turn_id']] == 1}
                for item in items:
                    target_i = _resolve_window_item_index(item, win, tid_to_idx)
                    by_idx[target_i].append((item, win[target_i]['user_text'], win[target_i]['assistant_text']))
            for i, pt in enumerate(win):
                turn_extractions.append((pt, by_idx[i], None))

    for pt, extracted, cached in turn_extractions:
        turn = pt['turn']
        turn_id, dim_tag, role = pt['turn_id'], pt['dim_tag'], pt['role']
        user_text, assistant_text = pt['user_text'], pt['assistant_text']
        speaker, explicit_subject = pt['speaker'], pt['explicit_subject']
        source_msg_id, source_kind = pt['source_msg_id'], pt['source_kind']
        tool_outcomes, tool_succeeded = pt['tool_outcomes'], pt['tool_succeeded']
        ts, seen_files, atomic = pt['ts'], pt['seen_files'], pt['atomic']
        cache_key, utterance, auxiliary = pt['cache_key'], pt['utterance'], pt['auxiliary']

        emitted: dict[tuple[str, str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
        for item, user_block, assistant_block in extracted:
            _check_dim2_recursive(item)
            raw_assertion = str(item.get('assertion') or '').strip()
            clauses = [part.strip() for part in _CLAUSE_RE.split(raw_assertion) if part.strip()]
            if not clauses or all(_TRANSIENT_RE.fullmatch(part) for part in clauses):
                continue
            assertion = _sanitize_assertion(raw_assertion)
            ingest_seq += 1
            t_ingest = (now_utc + timedelta(microseconds=ingest_seq)).isoformat(timespec='microseconds')
            conflict_key = _normalize_conflict_key(str(item.get('conflict_key') or ''), f'slot_{turn_id}_{ingest_seq}')
            value = item.get('canonical_value')
            canonical_value = (str(value).strip() if value is not None else '') or assertion
            if conflict_key.startswith('dom_id:'):
                dom_ident = '#' + conflict_key.split(':', 1)[1].lstrip('#')
                if any(ch in canonical_value for ch in '<>` ') or not canonical_value.startswith('#'):
                    canonical_value = dom_ident
            elif conflict_key.startswith(_IDENT_KEY_PREFIXES) or conflict_key == 'target_file':
                cleaned_val = canonical_value.strip('`').strip()
                head_tok = cleaned_val.split()[0].rstrip(',;，；)）') if cleaned_val else ''
                if head_tok and any(ch.isspace() for ch in cleaned_val) and _IDENT_TOKEN_RE.match(head_tok):
                    canonical_value = head_tok
                elif cleaned_val:
                    canonical_value = cleaned_val
            rel, r_valid = _validate_and_normalize_relation(item.get('R'), '证据不足', assertion)
            clean_ws = '当轮任务' if _OPAQUE_SESSION_RE.match(workspace) else workspace
            raw_subj = str(explicit_subject or item.get('subject_id') or turn.get('speaker_ref') or '').strip()
            if not raw_subj or raw_subj == 'workspace' or _OPAQUE_SESSION_RE.match(raw_subj):
                subject = population = clean_ws
            else:
                stripped_subj = ' '.join(
                    str(check_or_strip_target_leakage(raw_subj, canonical_value, strip=True)).split()
                ).strip(' :：=,，。')
                subject = stripped_subj or clean_ws
                population = clean_ws if raw_subj in seen_files else subject

            source_clause = str(item.get('source_clause') or '').strip()
            evidence = []
            for block in (user_block, assistant_block):
                clauses = re.split(r'(?<=[。；;，、,！？!?\n])|\.(?=\s|$)', block)
                if source_clause and source_clause in block:
                    clauses.append(source_clause)
                evidence.append([clause.strip() for clause in clauses
                                 if raw_assertion in clause
                                 or check_or_strip_target_leakage(' '.join(clause.split()), canonical_value)])
            user_evidence, assistant_evidence = evidence
            uncertain = any(_UNCERTAIN_RE.search(clause)
                            for clause in (*user_evidence, *assistant_evidence, raw_assertion,
                                           rel['cause'], rel['conclusion']))
            human_stated = (role != 'assistant' or source_kind in ('text', 'image_caption')) and any(
                not _LOG_LINE_RE.match(clause)
                and not re.search(r'本轮|本次|当轮|这次|这轮', clause)
                and not clause.rstrip('。').endswith(('?', '？', '吗', '嗎'))
                for clause in (user_evidence or (assistant_evidence if source_kind in ('text', 'image_caption') else ()))
            )
            raw_ctx = item.get('context') if isinstance(item.get('context'), dict) else {}
            assistant_only = bool(user_text) and bool(assistant_evidence) and not user_evidence
            epistemic = item.get('epistemic_state')
            if uncertain:
                epistemic = 'unknowable' if epistemic == 'unknowable' else 'candidate'
            elif assistant_only and epistemic != 'unknowable':
                epistemic = 'candidate'
            elif epistemic not in ('confirmed', 'candidate', 'unknowable'):
                epistemic = 'unknowable' if raw_ctx.get('credibility') == '不可知' else 'confirmed'
            verified = (r_valid and epistemic == 'confirmed' and raw_ctx.get('credibility') != '不可知'
                        and (tool_succeeded or (not tool_outcomes and human_stated)))
            credibility = '可信' if verified else '不可知'

            why_said = str(raw_ctx.get('why_said') or (('工具回执' if tool_succeeded else '用户明确规范')
                                                        if verified else '不可知')).strip()
            situation = str(raw_ctx.get('situation') or f'workspace={workspace},turn={turn_id}').strip()
            module = str(item.get('module') or '').strip() or _default_module_for_slot(conflict_key)
            category = str(item.get('category') or '').strip() or '前端页面'
            scopes = _build_scopes(workspace, seen_files, item.get('scopes'), module, category,
                                   conflict_key, assertion, canonical_value)
            raw_cue = ' '.join(str(item.get('entity_cue') or '').split())
            if not raw_cue or raw_cue in ('workspace', '页面根样式', ':root') or _OPAQUE_SESSION_RE.match(raw_cue):
                raw_cue = next(
                    (f for f in seen_files if not check_or_strip_target_leakage(f, canonical_value)),
                    '',
                ) or (subject if subject != '当轮任务' else category)
            entity_cue = ' '.join(
                str(check_or_strip_target_leakage(raw_cue, canonical_value, strip=True)).split()
            ).strip(' :：=,，。')
            views = _sanitize_concept_views(item.get('concept_views'), canonical_value=canonical_value,
                                            conflict_key=conflict_key, assertion=assertion, cause=rel['cause'],
                                            conclusion=rel['conclusion'], entity_cue=entity_cue, module_name=module)
            is_keyed_symbol = conflict_key.startswith(_LEXICAL_KEY_PREFIXES) or conflict_key == 'target_file'
            is_ident_slot = conflict_key.startswith(_IDENT_KEY_PREFIXES) or conflict_key == 'target_file'
            value_form = item.get('value_form')
            if conflict_key.startswith(_NON_LEXICAL_PREFIXES) or (
                not is_keyed_symbol and not conflict_key.startswith('persona')
            ):
                value_form = 'causal_clause_graph'
            elif value_form not in _VALUE_FORMS:
                value_form = ('persona_register' if conflict_key.startswith('persona:') else
                              'verbatim_symbol' if value is not None else 'causal_clause_graph')
            if value_form == 'verbatim_symbol' and (
                _NON_ATOMIC_VALUE_RE.search(canonical_value)
                or (is_ident_slot and (any(ch.isspace() for ch in canonical_value)
                                       or not _IDENT_TOKEN_RE.match(canonical_value)))
                or ('，' in canonical_value and len(canonical_value) > 16)
                or len(canonical_value) > 64
            ):
                value_form = 'causal_clause_graph'
            lexical = value_form == 'verbatim_symbol' and is_keyed_symbol
            action_views = [view for view in views if not check_or_strip_target_leakage(view, canonical_value)] if lexical else views
            slot_label = f'{module}:{conflict_key}'
            base_domain = (
                ' '.join(str(check_or_strip_target_leakage(slot_label, canonical_value, strip=True)).split()).strip(' :：')
                if lexical else slot_label
            )
            domain_text = ' · '.join(dict.fromkeys(p for p in (base_domain, *action_views[:2]) if p)) or module
            # A causal clause graph binds the Stage-1 cause and conclusion to their logical edge roles.
            clause_nodes = []
            if value_form == 'causal_clause_graph':
                if r_valid:
                    roles = {'充要条件': ('IF', 'ONLY_IF'), '充分条件': ('IF',), '必要条件': ('ONLY_IF',)}
                    clause_nodes += [{'edge_role': role, 'text': rel['cause']}
                                     for role in roles.get(rel['type'], ('SEQUENCE',))]
                clause_nodes.append({'edge_role': 'PROHIBIT' if conflict_key.startswith('taboo') else 'SEQUENCE',
                                     'text': rel['conclusion']})
            # Keep concept_views empty across both unit root and canonical_action so frozen ec_gate uses
            # signed rank-1 operation projection + k_scoped conjunction (multi-view ec_gate gap logged per spec-contract).
            payload = {
                'canonical_value': canonical_value, 'entity_cue': entity_cue, 'concept_views': (),
                'value_form': value_form, 'clauses': clause_nodes, 'epistemic_state': epistemic, 'subject_id': subject,
                'speaker_ref': speaker, 'source_msg_id': source_msg_id, 'source_kind': source_kind,
                'scope_roles': {f"{s['type']}:{s['value']}": s['role'] for s in scopes},
                'corroboration': cached is not None,
                'canonical_action': {'domain': domain_text,
                                     'target_text': canonical_value if lexical else '',
                                     'concept_views': (), 'entity_cue': entity_cue},
            }
            receipt = {
                'exit_code': 0 if tool_succeeded else 1 if tool_outcomes else None, 'verified': verified,
                'stdout': assertion, 'stderr': '' if verified else why_said,
                'assertion': assertion, 'conflict_key': conflict_key, **payload,
                'population': population, 't_ingest': t_ingest, 'R': rel, 'scopes': scopes,
                'context': {'why_said': why_said, 'situation': situation, 'credibility': credibility},
            }
            _check_dim2_recursive(receipt)
            identity = (subject, conflict_key, canonical_value)
            if identity in emitted:
                prior_payload, prior = emitted[identity]
                merged = {f"{s['type']}:{s['value']}": s for s in prior['scopes']}
                for scope in scopes:
                    key = f"{scope['type']}:{scope['value']}"
                    if key not in merged or scope['w'] > merged[key]['w']:
                        merged[key] = scope
                if prior['verified'] or not verified:
                    payload, receipt = prior_payload, prior
                receipt['scopes'] = [merged[key] for key in sorted(merged)]
                roles = {key: scope['role'] for key, scope in merged.items()}
                payload['scope_roles'] = receipt['scope_roles'] = roles
            emitted[identity] = payload, receipt

        for payload, receipt in emitted.values():
            events.append(_StructuredTurnEvent(
                turn_id=turn_id, timestamp=ts, user_text='', assistant_text='',
                tool_receipt=receipt, structured_payload=payload, dim_tag=dim_tag, workspace_id=workspace,
                subject_id=payload['subject_id'], speaker_ref=payload['speaker_ref'],
                source_msg_id=payload['source_msg_id'], value_form=payload['value_form'],
                epistemic_state=payload['epistemic_state'], scope_roles=payload['scope_roles'],
            ))
        if phatic_cache is not None and atomic and cached is None and len(extracted) == len(emitted) == 1:
            item, _, _ = extracted[0]
            if item.get('value_form') == 'persona_register':
                phatic_cache.setdefault(cache_key, {})[utterance] = {'item': item, 'auxiliary': auxiliary}

    return events, (perf_counter() - started) * 1000.0
