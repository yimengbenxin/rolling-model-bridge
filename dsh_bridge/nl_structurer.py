"""Two-stage natural-language root-cause & full-scope assertion structurer (Rule 2)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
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
_LEXICAL_KEY_PREFIXES = ('css_var:', 'const:', 'dom_id:')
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
_EVENT_KINDS = ('establish', 'replace', 'retract', 'temp_override', 'proposal')
_OPAQUE_SESSION_RE = re.compile(r'^(?:session|pub)-[0-9a-zA-Z_:-]{4,}$', re.IGNORECASE)
_ISO_DATE_RE = re.compile(r'\b\d{4}-\d{2}-\d{2}\b')
_EN_MONTHS = ('', 'January', 'February', 'March', 'April', 'May', 'June',
              'July', 'August', 'September', 'October', 'November', 'December')
_REL_DAY_TOKENS: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r'\byesterday\b|昨天', re.IGNORECASE), -1),
    (re.compile(r'\btoday\b|今天', re.IGNORECASE), 0),
    (re.compile(r'\btomorrow\b|明天', re.IGNORECASE), 1),
)
_REL_LAST_YEAR_RE = re.compile(r'\blast\s+year\b|去年', re.IGNORECASE)
_NON_ATOMIC_VALUE_RE = re.compile(r'[<>。\n！？!?；;]')
_WORD_LIMIT = r'\d+(?:\s*[–—~～-]\s*\d+)?\s*字(?:以?内|左右)?'
_TRANSIENT_RE = re.compile(
    r'(?:并且?|同时)?\s*请?\s*(?:本轮|本次|当轮)?\s*(?:只|仅)?\s*(?:'
    r'(?:不|不要|不必|无需|无须|不需要|勿)调用(?:任何)?(?:工具|脚本)|'
    rf'(?:用|在|写|限制在|控制在|提供|输出|[按用].{{1,16}}口径写)?\s*{_WORD_LIMIT}\s*(?:回执|总结|回复)(?:本批(?:记录|数据))?|'
    rf'(?:回执|总结|回复)\s*(?:限(?:制)?(?:在|为)?|控制在|不超过)\s*{_WORD_LIMIT})'
)
_WS_FIELD_RE = re.compile(r'"workspace_id":\s*"(?:\\.|[^"\\])*",\s*')
_HEX_COLOR_RE = re.compile(r'#[0-9a-fA-F]{3,8}(?![0-9A-Za-z_-])')
_TECH_IDENT_RE = re.compile(r'[A-Za-z0-9]+(?:[_-][A-Za-z0-9]+)+')
_STANDALONE_NUM_RE = re.compile(r'(?<![A-Za-z0-9_#-])\d+(?:\.\d+)?(?![A-Za-z0-9_#-])')
_NEGATION_RE = re.compile(r'不|没|无(?!纺|线|尘|缝|菌|人机)|未|禁止|严禁|\b(?:not|no|never|cannot|prohibit|forbid)\b', re.I)
_GROUND_SKIP_IDENTS = frozenset({'stated_event', 'anchored_date', 'css_var', 'dom_id', 'target_file', 'offline_policy'})

STRUCTURER_HEADER = FixedHeader(
    system_text=(
        'You are an autonomous two-stage structured-assertion extractor for coding, roleplay, '
        'commission workspaces, multi-session dialogues, and factual or encyclopedic corpora. '
        'Output ONLY valid minified single-line JSON with key "items" (no pretty-print indentation or extra whitespace). '
        'Extract ALL persistent specifications, '
        'entity-attribute-value facts (including third-person biographical, geographical, historical, '
        'organizational, and counterfactual or updated statements in articles and documents), '
        'dialogue events and timelines, candidate ideas or proposals, personal preferences, '
        'and interpersonal or roleplay addressing habits (e.g. "宝宝"). '
        'CRITICAL: In casual multi-session friend or personal conversations, EVERY stated personal experience, '
        'research/activity, reason/motivation, past or upcoming event, date/time reference (e.g. yesterday, '
        '14 March 1998, last year, 1997), hobby, preference, career/education plan, family/relationship status, '
        'trip, attended group/parade/concert/class, possession, book/movie/music, gift, or shared photo caption '
        'IS a durable biographical proposition that MUST be extracted (never return {"items":[]} for personal '
        'chatter unless a turn is a pure greeting/acknowledgment like "Hey! How are you?" with zero facts); '
        'return {"items":[]} ONLY when the input contains pure greetings/acknowledgments with zero facts or '
        'nothing except routine per-turn execution or formatting meta-instructions (such as per-turn word-count targets like "用 150 字总结本批记录", '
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
        'In multi-speaker dialogues, bind every personal experience, possession, gift giver/recipient, and plan '
        'to the exact named person in subject_id (never conflate conversational partners or relatives such as '
        'grandma vs grandpa), and preserve all enumerated sub-items verbatim in assertion and canonical_value without omission. '
        'Stage 1: perform genuine root-cause analysis R with exact type in '
        '["充要条件","充分条件","必要条件","都不是"], matching booleans forward/backward, cause, and conclusion; '
        'use "充分条件" (forward=true, backward=false) for deterministic workspace slot rules and slot overrides, '
        'and when a turn states an explicit physical or operational reason (e.g. 因为/因此/由于/原因是/because/due to/since), '
        'preserve that concrete cause in R.cause rather than generic policy labels, based solely on this turn. '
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
        'Write each assertion in the user\'s original language (keep English input assertions in English and Chinese '
        'input assertions in Chinese; never translate across languages) preserving all exact identifiers, numbers, names, and bracketed headers '
        '(e.g. "primary brand accent token is set to #2563eb", "internal API gateway binds to port 8443", '
        '"自称林掌柜，称顾客为茶友，使用窑火比喻", "只烧制传统柴窑陶器，拒绝承接工业模具报价", '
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
        '"category":"对话记忆|前端页面|角色委托|工作区规范",'
        '"R":{"type":"充分条件","forward":true,"backward":false,"cause":"...","conclusion":"..."},'
        '"scopes":[{"type":"模块","value":"样式变量","role":"root_carrier"}],'
        '"context":{"why_said":"...","situation":"...","credibility":"可信"}}]}'
        ' Example for casual English dialogue turn (turn_id=4, speaker_ref="Henrik": '
        '"I visited a glassblowing studio yesterday and enrolled in an evening kiln class"): '
        '{"items":[{"turn_id":4,"assertion":"Henrik visited a glassblowing studio yesterday",'
        '"conflict_key":"event:henrik_glassblowing_visit","canonical_value":"glassblowing studio",'
        '"entity_cue":"Henrik","source_clause":"I visited a glassblowing studio yesterday",'
        '"subject_id":"Henrik","value_form":"causal_clause_graph","epistemic_state":"confirmed",'
        '"concept_views":["studio Henrik visited","Henrik craft outing","glassblowing visit by Henrik"],'
        '"module":"档案事实","category":"对话记忆",'
        '"R":{"type":"充分条件","forward":true,"backward":false,'
        '"cause":"Henrik directly stated he visited a glassblowing studio yesterday",'
        '"conclusion":"Henrik visited a glassblowing studio yesterday"},'
        '"scopes":[{"type":"人物","value":"Henrik","role":"root_carrier"},'
        '{"type":"类目","value":"对话记忆","role":"contextual_medium"}],'
        '"context":{"why_said":"sharing personal craft outing","situation":"friend conversation","credibility":"可信"}},'
        '{"turn_id":4,"assertion":"Henrik enrolled in an evening kiln class",'
        '"conflict_key":"plan:henrik_kiln_class","canonical_value":"evening kiln class",'
        '"entity_cue":"Henrik","source_clause":"enrolled in an evening kiln class",'
        '"subject_id":"Henrik","value_form":"causal_clause_graph","epistemic_state":"confirmed",'
        '"concept_views":["class Henrik enrolled in","Henrik evening course","Henrik craft training"],'
        '"module":"档案事实","category":"对话记忆",'
        '"R":{"type":"充分条件","forward":true,"backward":false,'
        '"cause":"Henrik directly stated he enrolled in an evening kiln class",'
        '"conclusion":"Henrik enrolled in an evening kiln class"},'
        '"scopes":[{"type":"人物","value":"Henrik","role":"root_carrier"},'
        '{"type":"类目","value":"对话记忆","role":"contextual_medium"}],'
        '"context":{"why_said":"sharing personal course enrollment","situation":"friend conversation","credibility":"可信"}}]}'
        ' IMPORTANT: Match the input turn language in assertion, entity_cue, concept_views, R.cause, and R.conclusion'
        ' (English input turn -> write all descriptive fields in English preserving exact English terms like'
        ' "application port" and "hardware controller"; Chinese input turn -> write in Chinese).'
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
        ('使用企业', workspace): 'governing_boundary',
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
        if isinstance(obj, dict) and ('assertion' in obj or 'R' in obj or obj.get('no_durable_fact') is True):
            salvaged.append(obj)
    return salvaged or None


def _parse_llm_json_status(raw_output: str) -> tuple[list[dict[str, Any]] | None, bool]:
    text = re.sub(
        r'^\s*(?:<think>.*?</think>\s*)+',
        '',
        (raw_output or '').strip(),
        flags=re.DOTALL | re.IGNORECASE,
    ).strip()
    if not text:
        return None, False
    start = re.search(r'\{\s*(?=["}])|\[\s*(?=[{\]"]|\d|true|false|null)', text)
    if not start:
        return None, False
    try:
        parsed, _ = json.JSONDecoder().raw_decode(text, start.start())
    except json.JSONDecodeError:
        return _salvage_json_items(text, start.start()), False
    if isinstance(parsed, dict):
        items = parsed.get('items')
        if isinstance(items, list):
            dicts = [x for x in items if isinstance(x, dict)]
            return (dicts, True) if (dicts or not items) else (None, False)
        if isinstance(parsed.get('empty_turn_ids'), list):
            return [], True
        if 'assertion' in parsed or 'R' in parsed or parsed.get('no_durable_fact') is True:
            return [parsed], True
        return None, False
    if isinstance(parsed, list):
        dicts = [x for x in parsed if isinstance(x, dict)]
        return (dicts, True) if (dicts or not parsed) else (None, False)
    return None, False


def _parse_llm_json(raw_output: str) -> list[dict[str, Any]] | None:
    return _parse_llm_json_status(raw_output)[0]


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


_BLOCK_CHAR_LIMIT = 900
_WINDOW_MAX_TURNS = 8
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
        '(set "turn_id" on each item to the turn_id where it was stated; optionally include '
        '"empty_turn_ids": [turn_id, ...] for turns with zero durable propositions, or an item '
        'with "turn_id" and "no_durable_fact": true):\n'
        + json.dumps(payload, ensure_ascii=False)
    )


def _resolve_window_item_index(
    item: dict[str, Any],
    window: Sequence[dict[str, Any]],
    tid_to_idx: dict[int, int],
) -> int | None:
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
    return None


def _bisect_text(text: str) -> tuple[str, str]:
    mid = len(text) // 2
    lo, hi = len(text) // 4, (3 * len(text)) // 4
    cut, best_dist = mid, len(text)
    for match in re.finditer(r'\n|[。！？!?；;]|(?<=\.)\s+', text[lo:hi]):
        pos = lo + match.end()
        if abs(pos - mid) < best_dist:
            best_dist, cut = abs(pos - mid), pos
    if best_dist == len(text):
        ws = text.rfind(' ', lo, hi)
        if ws > lo:
            cut = ws + 1
    return text[:cut], text[cut:]


def _bisect_block(user_block: str, assistant_block: str) -> tuple[tuple[str, str], tuple[str, str]]:
    lu, la = len(user_block), len(assistant_block)
    if lu and la and max(lu, la) <= 0.75 * (lu + la):
        return (user_block, ''), ('', assistant_block)
    if lu >= la:
        u1, u2 = _bisect_text(user_block)
        return (u1, ''), (u2, assistant_block)
    a1, a2 = _bisect_text(assistant_block)
    return (user_block, a1), ('', a2)


def _parse_calendar_date(ts: str) -> date | None:
    text = (ts or '').strip()
    m = re.match(r'^(\d{4})[-/](\d{2})[-/](\d{2})(?:$|[T\s])', text)
    try:
        if m:
            return date(int(m[1]), int(m[2]), int(m[3]))
        return datetime.fromisoformat(text.replace('Z', '+00:00')).date() if text and text != '不可知' else None
    except ValueError:
        return None


def _anchor_relative_dates(text: str, anchor_date: date | None) -> str:
    if not text or anchor_date is None or _ISO_DATE_RE.search(text):
        return text
    for pattern, delta_days in _REL_DAY_TOKENS:
        if pattern.search(text):
            dt = anchor_date + timedelta(days=delta_days)
            return f'{text} (on {dt.day} {_EN_MONTHS[dt.month]} {dt.year}, {dt.isoformat()})'
    if _REL_LAST_YEAR_RE.search(text):
        resolved_year = str(anchor_date.year - 1)
        if not re.search(rf'\b{re.escape(resolved_year)}\b', text):
            return f'{text} (in {resolved_year})'
    return text


def _blocks(text: str):
    limit = _BLOCK_CHAR_LIMIT if len(text) <= 16000 else min(_MAX_SINGLE_TURN_BLOCK_CHARS, ceil(len(text) / 3))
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


def _ground_verbatim_clause(
    assertion_base: str, canonical_base: str, rel: dict[str, Any],
    statement_clauses: Sequence[str], block_text: str, is_ident_slot: bool, *, conflict_key: str = '',
) -> tuple[str, str, dict[str, Any]]:
    blk_hex = {t.casefold(): t for t in _HEX_COLOR_RE.findall(block_text)}
    blk_id = {t.casefold(): t for t in _TECH_IDENT_RE.findall(block_text) if len(t) >= 4}
    blk_num = list(dict.fromkeys(_STANDALONE_NUM_RE.findall(block_text)))
    blk_num_set, blk_has_us = set(blk_num), any('_' in t for t in blk_id.values())
    skip_id = _GROUND_SKIP_IDENTS | ({conflict_key.casefold()} if conflict_key else set())
    if conflict_key and not is_ident_slot:
        skip_id |= {t.casefold() for t in _TECH_IDENT_RE.findall(conflict_key)}
    concl, cause = str(rel.get('conclusion') or ''), str(rel.get('cause') or '')
    miss_hex = lambda s: any(t.casefold() not in blk_hex for t in _HEX_COLOR_RE.findall(s))
    miss_ids = lambda s: [t for t in _TECH_IDENT_RE.findall(s) if len(t) >= 4 and t.casefold() not in skip_id and t.casefold() not in blk_id]
    miss_num = lambda s: any(n not in blk_num_set for n in _STANDALONE_NUM_RE.findall(s))
    has_neg = lambda s: bool(_NEGATION_RE.search(s.replace('不可知', '').replace('未提供明确断言', '')))
    bad_can_hex, bad_can_num = miss_hex(canonical_base), miss_num(canonical_base)
    can_id = [t for t in miss_ids(canonical_base) if is_ident_slot or blk_has_us or not re.fullmatch(r'[a-z]+(?:_[a-z]+)+', t)]
    blk_neg = has_neg(block_text)
    if not (bad_can_hex or miss_hex(assertion_base) or miss_hex(concl) or can_id or miss_ids(assertion_base)
            or miss_ids(concl) or bad_can_num or miss_num(assertion_base)
            or (not blk_neg and (has_neg(assertion_base) or has_neg(concl)))):
        return assertion_base, canonical_base, rel
    verbatim = ' '.join((statement_clauses[0] if len(statement_clauses) == 1 else block_text).split()).strip()
    if not (0 < len(verbatim) <= 320):
        return assertion_base, canonical_base, rel
    grounded = _sanitize_assertion(verbatim)
    bad_cause = (not blk_neg and has_neg(cause)) or miss_hex(cause) or bool(miss_ids(cause))
    new_rel = dict(rel, conclusion=grounded, **({'cause': grounded} if bad_cause else {}))
    cat_sep: list[str] = []
    if can_id:
        sig = ('_' in can_id[0], '-' in can_id[0], any(c.isdigit() for c in can_id[0]))
        cat_sep = ([t for t in blk_id.values() if ('_' in t, '-' in t, any(c.isdigit() for c in t)) == sig]
                   or [t for t in blk_id.values() if ('_' in t, '-' in t) == sig[:2]])
    if bad_can_hex and len(blk_hex) == 1:
        canonical_base = next(iter(blk_hex.values()))
    elif can_id and len(cat_sep) == 1:
        canonical_base = cat_sep[0]
    elif bad_can_num and len(blk_num) == 1:
        canonical_base = blk_num[0]
    elif not is_ident_slot:
        canonical_base = grounded
    return grounded, canonical_base, new_rel


def structure_completed_turns(
    turns: list[dict[str, Any]],
    workspace_id: str,
    generate_fn: Callable[[FixedHeader, SingleTurnInput], str] | None = None,
    *,
    generate_batch_fn: Callable[[FixedHeader, Sequence[SingleTurnInput]], Sequence[str]] | None = None,
    known_files: Sequence[str] = (),
    phatic_cache: dict[tuple[str, str], dict[str, Any]] | None = None,
    llm_cache: dict[str, str] | None = None,
    span_ledger_out: list[dict[str, Any]] | None = None,
) -> tuple[list[RollingTurnEvent], float]:
    """Structure completed turns. Pass an empty phatic cache and reuse it across calls."""
    if any(int(turn.get('dim_tag', 1)) == 2 for turn in turns if isinstance(turn, dict)):
        raise RuntimeError('Dimension 2 events are excluded from assertion admission')
    if generate_fn is None and generate_batch_fn is None:
        raise ValueError('generate_fn or generate_batch_fn is required as the single two-stage structurer authority')
    run_batch: Callable[[FixedHeader, Sequence[SingleTurnInput]], Sequence[str]] = (
        generate_batch_fn if generate_batch_fn is not None
        else lambda hdr, reqs: [generate_fn(hdr, req) for req in reqs]  # type: ignore[misc]
    )

    def _call_batch(reqs: list[SingleTurnInput]) -> list[str]:
        if not reqs:
            return []
        keys = ([sha256(_WS_FIELD_RE.sub('', r.user_text, count=1).encode('utf-8')).hexdigest() for r in reqs]
                if llm_cache is not None else None)
        misses = list(dict.fromkeys(k for k in keys if k not in llm_cache)) if keys is not None else None
        todo = reqs if misses is None else [{k: r for k, r in zip(keys, reqs, strict=True)}[k] for k in misses]
        if todo:
            out = list(run_batch(STRUCTURER_HEADER, todo))
            if len(out) != len(todo):
                raise ValueError('generate_batch_fn returned mismatched reply count')
            if misses is None:
                return out
            llm_cache.update(zip(misses, out, strict=True))
        return [llm_cache[k] for k in keys]  # type: ignore[index,union-attr]

    started = perf_counter()
    workspace = (workspace_id or 'default-workspace').strip()
    _check_dim2_recursive((workspace, known_files))
    seen_files = _extract_basenames([], known_files=known_files)
    events: list[RollingTurnEvent] = []
    now_utc = datetime.now(timezone.utc)
    ingest_seq = 0

    prepared: list[dict[str, Any]] = []
    ledger_slots: list[dict[str, Any]] = []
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
        raw_ts_str = str(turn.get('timestamp') or '').strip()
        calendar_ts_known = (
            bool(turn['calendar_ts_known']) if 'calendar_ts_known' in turn
            else (bool(raw_ts_str) and raw_ts_str != '不可知')
        )
        ts = _normalize_timestamp(turn.get('timestamp'), now_utc, idx * 1000)
        anchor_date = _parse_calendar_date(ts) if calendar_ts_known else None
        seen_files = _extract_basenames(tool_outcomes, user_text, assistant_text, known_files=seen_files)
        ledger_idx = len(ledger_slots)
        ledger_slots.append({
            'turn_id': turn_id, 'source_msg_id': source_msg_id,
            'status': 'empty_verified', 'emitted_count': 0,
        })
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
            'pt_idx': len(prepared), 'ledger_idx': ledger_idx,
            'turn': turn, 'turn_id': turn_id, 'dim_tag': dim_tag, 'role': role,
            'raw_timestamp': turn.get('timestamp'), 'ts': ts,
            'calendar_ts_known': calendar_ts_known, 'anchor_date': anchor_date,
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
        if cur_win and (cur_chars + pt['char_cost'] > _BLOCK_CHAR_LIMIT or len(cur_win) >= _WINDOW_MAX_TURNS):
            windows.append(cur_win)
            cur_win, cur_chars = [], 0
        cur_win.append(pt)
        cur_chars += pt['char_cost']
    if cur_win:
        windows.append(cur_win)

    extracted_by_turn: list[list[tuple[dict[str, Any], str, str]]] = [[] for _ in prepared]
    cached_by_turn: list[Any] = [None] * len(prepared)
    degraded_by_turn: list[bool] = [False] * len(prepared)
    single_block_results: list[tuple[dict[str, Any], int, str, str, str]] = []
    pending_single_pts: list[dict[str, Any]] = []
    next_windows: list[list[dict[str, Any]]] = []

    def _assign_window_items(win: list[dict[str, Any]], items: list[dict[str, Any]]) -> None:
        tid_counts: dict[int, int] = {}
        for pt in win:
            tid_counts[pt['turn_id']] = tid_counts.get(pt['turn_id'], 0) + 1
        tid_to_idx = {pt['turn_id']: i for i, pt in enumerate(win) if tid_counts[pt['turn_id']] == 1}
        for item in items:
            if item.get('no_durable_fact') is True:
                continue
            target_i = _resolve_window_item_index(item, win, tid_to_idx)
            if target_i is None:
                unresolved = dict(item, provenance_status='unresolved', epistemic_state='candidate')
                extracted_by_turn[win[0]['pt_idx']].append((unresolved, '', ''))
            else:
                target_pt = win[target_i]
                extracted_by_turn[target_pt['pt_idx']].append((item, target_pt['user_text'], target_pt['assistant_text']))

    def _handle_window_reply(win: list[dict[str, Any]], reply: str) -> None:
        items, is_complete = _parse_llm_json_status(reply)
        if items is not None and is_complete:
            _assign_window_items(win, items)
            return
        mid = len(win) // 2
        for sub in (win[:mid], win[mid:]):
            if len(sub) > 1:
                next_windows.append(sub)
            elif sub:
                pending_single_pts.append(sub[0])

    prompts: list[SingleTurnInput] = []
    window_plans: list[tuple[str, Any, Any]] = []
    for win in windows:
        if len(win) == 1:
            pt = win[0]
            entry = (
                phatic_cache.get(pt['cache_key'], {}).get(pt['utterance'])
                if phatic_cache is not None and pt['atomic'] else None
            )
            cached = entry['item'] if entry and entry['auxiliary'] == pt['auxiliary'] else None
            if cached is not None:
                window_plans.append(('cached', pt, cached))
            else:
                blocks = list(zip_longest(_blocks(pt['user_text']), _blocks(pt['assistant_text']), fillvalue=''))
                for user_block, assistant_block in blocks:
                    prompts.append(SingleTurnInput(
                        user_text=_build_extractor_prompt(pt['turn'], workspace, user_block, assistant_block),
                    ))
                window_plans.append(('single', pt, blocks))
        else:
            prompts.append(SingleTurnInput(user_text=_build_window_extractor_prompt(win, workspace)))
            window_plans.append(('window', win, None))

    reply_iter = iter(_call_batch(prompts))
    for kind, target, extra in window_plans:
        if kind == 'cached':
            pt, cached = target, extra
            extracted_by_turn[pt['pt_idx']].append((cached, pt['user_text'], pt['assistant_text']))
            cached_by_turn[pt['pt_idx']] = cached
        elif kind == 'single':
            pt, blocks = target, extra
            for block_id, (user_block, assistant_block) in enumerate(blocks, 1):
                single_block_results.append((pt, block_id, user_block, assistant_block, next(reply_iter)))
        else:
            _handle_window_reply(target, next(reply_iter))

    while next_windows:
        wave, next_windows = next_windows, []
        wave_prompts = [SingleTurnInput(user_text=_build_window_extractor_prompt(sub, workspace)) for sub in wave]
        for sub, reply in zip(wave, _call_batch(wave_prompts), strict=True):
            _handle_window_reply(sub, reply)

    if pending_single_pts:
        single_reqs: list[SingleTurnInput] = []
        single_meta: list[tuple[dict[str, Any], int, str, str]] = []
        for pt in pending_single_pts:
            blocks = list(zip_longest(_blocks(pt['user_text']), _blocks(pt['assistant_text']), fillvalue=''))
            for block_id, (user_block, assistant_block) in enumerate(blocks, 1):
                single_reqs.append(SingleTurnInput(
                    user_text=_build_extractor_prompt(pt['turn'], workspace, user_block, assistant_block),
                ))
                single_meta.append((pt, block_id, user_block, assistant_block))
        for (pt, block_id, user_block, assistant_block), reply in zip(single_meta, _call_batch(single_reqs), strict=True):
            single_block_results.append((pt, block_id, user_block, assistant_block, reply))

    single_by_slot: dict[tuple[int, int], list[tuple[dict[str, Any], str, str]]] = {}
    bisect_queue: list[tuple[dict[str, Any], int, str, str, list[dict[str, Any]], tuple[str, str], tuple[str, str]]] = []
    for pt, block_id, user_block, assistant_block, reply in single_block_results:
        items, is_complete = _parse_llm_json_status(reply)
        if items is not None and not is_complete and len(user_block) + len(assistant_block) > 300:
            left_blk, right_blk = _bisect_block(user_block, assistant_block)
            bisect_queue.append((pt, block_id, user_block, assistant_block, items, left_blk, right_blk))
            continue
        if items is None:
            _LOG.warning('Structurer returned invalid JSON (turn=%d, segment=%d)', pt['turn_id'], block_id)
            pt['atomic'] = False
            degraded_by_turn[pt['pt_idx']] = True
            raw_fallback = ' '.join(s.strip() for s in (user_block, assistant_block) if s.strip())
            items = ([{'assertion': raw_fallback, 'epistemic_state': 'unknowable',
                       'value_form': 'causal_clause_graph',
                       'R': {'type': '都不是', 'forward': False, 'backward': False,
                             'cause': '证据不足', 'conclusion': _sanitize_assertion(raw_fallback)}}]
                     if raw_fallback else [])
        single_by_slot[(pt['pt_idx'], block_id)] = [
            (item, user_block, assistant_block) for item in items if item.get('no_durable_fact') is not True
        ]

    bisect_round = 0
    while bisect_queue and bisect_round < 3:
        bisect_round += 1
        next_queue = []
        bisect_reqs: list[SingleTurnInput] = []
        for pt, _bid, _ub, _ab, _salvaged, (lu, la), (ru, ra) in bisect_queue:
            bisect_reqs.append(SingleTurnInput(user_text=_build_extractor_prompt(pt['turn'], workspace, lu, la)))
            bisect_reqs.append(SingleTurnInput(user_text=_build_extractor_prompt(pt['turn'], workspace, ru, ra)))
        bisect_replies = _call_batch(bisect_reqs)
        for idx_q, (pt, block_id, user_block, assistant_block, salvaged, (lu, la), (ru, ra)) in enumerate(bisect_queue):
            left_items, left_complete = _parse_llm_json_status(bisect_replies[2 * idx_q])
            right_items, right_complete = _parse_llm_json_status(bisect_replies[2 * idx_q + 1])
            salvaged_clean = [it for it in salvaged if it.get('no_durable_fact') is not True]
            left_clean = [it for it in left_items if it.get('no_durable_fact') is not True] if left_items is not None else None
            right_clean = [it for it in right_items if it.get('no_durable_fact') is not True] if right_items is not None else None
            acc = list(single_by_slot.get((pt['pt_idx'], block_id), ()))
            if left_clean is not None and (left_complete or bisect_round >= 3 or len(lu) + len(la) <= 300):
                acc.extend((it, lu, la) for it in left_clean)
            elif left_clean is not None:
                l1, l2 = _bisect_block(lu, la)
                next_queue.append((pt, block_id, lu, la, left_items, l1, l2))
            if right_clean is not None and (right_complete or bisect_round >= 3 or len(ru) + len(ra) <= 300):
                acc.extend((it, ru, ra) for it in right_clean)
            elif right_clean is not None:
                r1, r2 = _bisect_block(ru, ra)
                next_queue.append((pt, block_id, ru, ra, right_items, r1, r2))
            if left_clean is None and right_clean is None and not acc:
                acc.extend((it, user_block, assistant_block) for it in salvaged_clean)
            elif left_clean is None and right_clean is not None and not acc:
                acc[:0] = [(it, user_block, assistant_block) for it in salvaged_clean]
            single_by_slot[(pt['pt_idx'], block_id)] = acc
        bisect_queue = next_queue

    for (pt_idx, _block_id), block_items in sorted(single_by_slot.items()):
        extracted_by_turn[pt_idx].extend(block_items)

    for pt in prepared:
        pt_idx = pt['pt_idx']
        extracted = extracted_by_turn[pt_idx]
        cached = cached_by_turn[pt_idx]
        turn = pt['turn']
        turn_id, dim_tag, role = pt['turn_id'], pt['dim_tag'], pt['role']
        user_text, assistant_text = pt['user_text'], pt['assistant_text']
        speaker, explicit_subject = pt['speaker'], pt['explicit_subject']
        source_msg_id, source_kind = pt['source_msg_id'], pt['source_kind']
        tool_outcomes, tool_succeeded = pt['tool_outcomes'], pt['tool_succeeded']
        ts, seen_files, atomic = pt['ts'], pt['seen_files'], pt['atomic']
        calendar_ts_known, anchor_date = pt['calendar_ts_known'], pt['anchor_date']
        cache_key, utterance, auxiliary = pt['cache_key'], pt['utterance'], pt['auxiliary']

        emitted: dict[tuple[str, str, str, str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
        for item, user_block, assistant_block in extracted:
            _check_dim2_recursive(item)
            if item.get('no_durable_fact') is True:
                continue
            raw_assertion = str(item.get('assertion') or '').strip()
            clauses = [part.strip() for part in _CLAUSE_RE.split(raw_assertion) if part.strip()]
            if not clauses or all(_TRANSIENT_RE.fullmatch(part) for part in clauses):
                continue
            assertion_base = _sanitize_assertion(raw_assertion)
            ingest_seq += 1
            t_ingest = (now_utc + timedelta(microseconds=ingest_seq)).isoformat(timespec='microseconds')
            conflict_key = _normalize_conflict_key(str(item.get('conflict_key') or ''), f'slot_{turn_id}_{ingest_seq}')
            is_ident_slot = conflict_key.startswith(_IDENT_KEY_PREFIXES) or conflict_key == 'target_file'
            value = item.get('canonical_value')
            canonical_base = (str(value).strip() if value is not None else '') or assertion_base
            if conflict_key.startswith('dom_id:'):
                dom_ident = '#' + conflict_key.split(':', 1)[1].lstrip('#')
                if any(ch in canonical_base for ch in '<>` ') or not canonical_base.startswith('#'):
                    canonical_base = dom_ident
            elif is_ident_slot:
                cleaned_val = canonical_base.strip('`').strip()
                head_tok = cleaned_val.split()[0].rstrip(',;，；)）') if cleaned_val else ''
                if head_tok and any(ch.isspace() for ch in cleaned_val) and _IDENT_TOKEN_RE.match(head_tok):
                    canonical_base = head_tok
                elif cleaned_val:
                    canonical_base = cleaned_val
            provenance_status = 'unresolved' if item.get('provenance_status') == 'unresolved' else 'resolved'
            item_source_msg_id = '' if provenance_status == 'unresolved' else source_msg_id
            item_anchor_date = anchor_date if provenance_status == 'resolved' else None

            raw_causal_kind = str(item.get('causal_kind') or '').strip().lower()
            if raw_causal_kind in ('stated_event', 'causal_rule'):
                causal_kind = raw_causal_kind
            elif conflict_key.startswith(('event:', 'episode:', 'bio:')):
                causal_kind = 'stated_event'
            else:
                causal_kind = 'causal_rule'
            raw_r = item.get('R')
            if causal_kind == 'stated_event' and not raw_r:
                raw_r = {
                    'type': '充分条件',
                    'forward': True,
                    'backward': False,
                    'cause': f'stated_event:{speaker}',
                    'conclusion': assertion_base,
                }
            rel, r_valid = _validate_and_normalize_relation(raw_r, '证据不足', assertion_base)

            raw_event_kind = str(item.get('event_kind') or turn.get('event_kind') or 'establish').strip().lower()
            event_kind = raw_event_kind if raw_event_kind in _EVENT_KINDS else 'establish'
            raw_valid_to = item.get('valid_to') if item.get('valid_to') not in (None, '') else turn.get('valid_to')
            valid_to = (
                _normalize_timestamp(str(raw_valid_to).strip(), now_utc, 0)
                if isinstance(raw_valid_to, str) and raw_valid_to.strip()
                else ''
            )
            raw_event_id = item.get('event_id') if item.get('event_id') not in (None, '') else turn.get('event_id')
            event_id = str(raw_event_id).strip() if raw_event_id not in (None, '') else ''
            raw_revises = item.get('revises_ids') if item.get('revises_ids') is not None else turn.get('revises_ids')
            if isinstance(raw_revises, str):
                revises_ids: tuple[str, ...] = (raw_revises.strip(),) if raw_revises.strip() else ()
            elif isinstance(raw_revises, (list, tuple)):
                revises_ids = tuple(str(x).strip() for x in raw_revises if str(x or '').strip())
            else:
                revises_ids = ()

            source_clause = str(item.get('source_clause') or '').strip()
            evidence = []
            for block in (user_block, assistant_block):
                block_clauses = re.split(r'(?<=[。；;，、,！？!?\n])|\.(?=\s|$)', block)
                matched = [clause.strip() for clause in block_clauses
                           if raw_assertion in clause
                           or check_or_strip_target_leakage(' '.join(clause.split()), canonical_base)]
                norm_src = ' '.join(source_clause.split())
                if norm_src and norm_src in ' '.join(block.split()) and source_clause not in matched:
                    matched.append(source_clause)
                evidence.append(matched)
            user_evidence, assistant_evidence = evidence
            assistant_only = bool(user_text) and bool(assistant_evidence) and not user_evidence
            statement_clauses = user_evidence or (assistant_evidence if source_kind in ('text', 'image_caption') else ())
            if not statement_clauses and not assistant_only and provenance_status == 'resolved':
                fallback_block = user_block or (assistant_block if source_kind in ('text', 'image_caption') else '')
                statement_clauses = [c.strip() for c in re.split(r'(?<=[。；;，、,！？!?\n])|\.(?=\s|$)', fallback_block)
                                     if c.strip()]
            block_text = assistant_block if assistant_only else (user_block or assistant_block)
            if provenance_status == 'resolved' and block_text.strip():
                assertion_base, canonical_base, rel = _ground_verbatim_clause(
                    assertion_base, canonical_base, rel, statement_clauses, block_text, is_ident_slot,
                    conflict_key=conflict_key,
                )
            assertion = _anchor_relative_dates(assertion_base, item_anchor_date)
            if rel['conclusion'] == assertion_base and assertion != assertion_base:
                rel = dict(rel, conclusion=assertion)
            canonical_value = (
                assertion if value is None
                else (canonical_base if is_ident_slot else _anchor_relative_dates(canonical_base, item_anchor_date))
            )
            clean_ws = '当轮任务' if _OPAQUE_SESSION_RE.match(workspace) else workspace
            raw_subj = (
                str(item.get('subject_id') or '').strip() if provenance_status == 'unresolved'
                else str(explicit_subject or item.get('subject_id') or turn.get('speaker_ref') or '').strip()
            )
            if not raw_subj or raw_subj == 'workspace' or _OPAQUE_SESSION_RE.match(raw_subj):
                subject = population = clean_ws
            else:
                stripped_subj = ' '.join(
                    str(check_or_strip_target_leakage(raw_subj, canonical_value, strip=True)).split()
                ).strip(' :：=,，。')
                subject = stripped_subj or clean_ws
                population = clean_ws if raw_subj in seen_files else subject
            uncertain = any(_UNCERTAIN_RE.search(clause)
                            for clause in (*user_evidence, *assistant_evidence, assertion_base,
                                           source_clause, rel['cause'], rel['conclusion']) if clause)
            human_stated = (
                provenance_status == 'resolved'
                and (role != 'assistant' or source_kind in ('text', 'image_caption'))
                and any(
                    not _LOG_LINE_RE.match(clause)
                    and not re.search(r'本轮|本次|当轮|这次|这轮', clause)
                    and not clause.rstrip('。').endswith(('?', '？', '吗', '嗎'))
                    for clause in statement_clauses
                )
            )
            raw_ctx = item.get('context') if isinstance(item.get('context'), dict) else {}
            epistemic = item.get('epistemic_state')
            if provenance_status == 'unresolved' or uncertain:
                epistemic = 'unknowable' if epistemic == 'unknowable' else 'candidate'
            elif assistant_only and epistemic != 'unknowable':
                epistemic = 'candidate'
            elif epistemic not in ('confirmed', 'candidate', 'unknowable'):
                epistemic = (
                    'candidate' if event_kind == 'proposal'
                    else ('unknowable' if raw_ctx.get('credibility') == '不可知' else 'confirmed')
                )
            verified = (provenance_status == 'resolved' and r_valid and epistemic == 'confirmed'
                        and raw_ctx.get('credibility') != '不可知'
                        and (tool_succeeded or (not tool_outcomes and human_stated)))
            credibility = '可信' if verified else '不可知'

            default_why = '工具回执' if tool_succeeded else ('陈述事件' if causal_kind == 'stated_event' else '用户明确规范')
            why_said = str(raw_ctx.get('why_said') or (default_why if verified else '不可知')).strip()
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
            # signed rank-1 operation projection + k_scoped conjunction (multi-view ec_gate gap logged per RPMB-Spec).
            payload = {
                'canonical_value': canonical_value, 'entity_cue': entity_cue, 'concept_views': (),
                'value_form': value_form, 'clauses': clause_nodes, 'epistemic_state': epistemic, 'subject_id': subject,
                'speaker_ref': speaker, 'source_msg_id': item_source_msg_id, 'source_kind': source_kind,
                'provenance_status': provenance_status, 'calendar_ts_known': calendar_ts_known,
                'causal_kind': causal_kind, 'event_kind': event_kind, 'valid_to': valid_to,
                'event_id': event_id, 'revises_ids': revises_ids,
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
            identity = (subject, conflict_key, canonical_value, event_kind, event_id)
            if identity in emitted:
                prior_payload, prior = emitted[identity]
                merged = {f"{s['type']}:{s['value']}": s for s in prior['scopes']}
                for scope in scopes:
                    key = f"{scope['type']}:{scope['value']}"
                    if key not in merged or scope['w'] > merged[key]['w']:
                        merged[key] = scope
                if (prior_payload.get('provenance_status') == 'resolved' and provenance_status == 'unresolved') or (
                    prior['verified'] or not verified
                ):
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
                event_kind=payload['event_kind'], valid_to=payload['valid_to'],
            ))
        ledger_status = (
            'fallback_degraded' if degraded_by_turn[pt_idx]
            else ('covered' if emitted else 'empty_verified')
        )
        ledger_slots[pt['ledger_idx']] = {
            'turn_id': turn_id, 'source_msg_id': source_msg_id,
            'status': ledger_status, 'emitted_count': len(emitted),
        }
        if phatic_cache is not None and atomic and cached is None and len(extracted) == len(emitted) == 1:
            item, _, _ = extracted[0]
            if item.get('value_form') == 'persona_register':
                phatic_cache.setdefault(cache_key, {})[utterance] = {'item': item, 'auxiliary': auxiliary}

    if span_ledger_out is not None:
        span_ledger_out.extend(ledger_slots)
    return events, (perf_counter() - started) * 1000.0
