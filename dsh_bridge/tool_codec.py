"""Codec for chat messages, tool schemas, and Qwen3 / Qwen3.8 tool calls."""
import json
import re
from uuid import uuid4
from rolling.session_runner import FixedHeader, SingleTurnInput
_CALL = re.compile(r'<tool_call>\s*(?:<function=([^>\s]+)>\s*(.*?)\s*</function>|(\{.*?\}))\s*</tool_call>', re.S)
_OPEN = re.compile(r'<parameter=([^>\s]+)>(?:\r?\n)?')
_NAME = re.compile(r'<function=([^>\s]+)>|"name"\s*:\s*"([^"]+)"')
_THINK = re.compile(r'^\s*<think>.*?</think>\s*', re.DOTALL)
_RESP = re.compile(r'^\s*(?:<tool_response>.*?</tool_response>\s*)+$', re.DOTALL)
_TEMPLATE = ('# Tools\n\nYou have access to the following functions:\n\n<tools>\n{body}\n</tools>\n\n'
    'If you choose to call a function ONLY reply in the following format with NO suffix:\n\n'
    '<tool_call>\n<function=example_name>\n<parameter=param_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>')
class ToolCallFormatError(ValueError):
    def __init__(self, chunk: str = '', tool_name: str | None = None):
        super().__init__('Invalid tool_call XML')
        hit = _NAME.search(chunk) if tool_name is None else None
        self.tool_name = tool_name or (hit.group(1) or hit.group(2) if hit else None)
def build_fixed_header(system: str, tools: list[dict] | None, core_rules_text: str = '') -> FixedHeader:
    specs = [t.get('function') if isinstance(t, dict) and t.get('type') == 'function' else t for t in tools or ()]
    if any(not isinstance(f, dict) or not str(f.get('name', '')).strip() for f in specs):
        raise ValueError('Tool definition missing non-empty name')
    rows = [json.dumps({'type': 'function', 'function': {'name': str(f['name']).strip(),
        'description': str(f.get('description', '')), 'parameters': f['parameters'] if isinstance(
        f.get('parameters'), dict) else {'type': 'object'}}}, ensure_ascii=False, sort_keys=True)
        for f in sorted(specs, key=lambda x: str(x['name']).strip())]
    return FixedHeader((system or '').strip(), _TEMPLATE.replace('{body}', '\n'.join(rows)) if rows else '',
                       (core_rules_text or '').strip())
def split_turn_for_adapter(messages: list[dict]) -> tuple[list[dict], SingleTurnInput]:
    if not isinstance(messages, list) or not messages: raise ValueError('messages must be a non-empty list')
    out = []
    for m in messages:
        if (role := m.get('role') if isinstance(m, dict) else None) not in ('system', 'user', 'assistant'):
            raise ValueError(f'Unsupported message role: {role!r}')
        body = str(m.get('content') or '')
        if role == 'user' and _RESP.match(body) and out and _RESP.match(out[-1]['content']):
            out[-1]['content'] += '\n' + body
        else: out.append({'role': role, 'content': body})
    return (out[:-1], SingleTurnInput(out[-1]['content'])) if out[-1]['role'] == 'user' else (
        out, SingleTurnInput('Continue.'))
def classify_tool_stream_state(decoded_tail, *, constructive_tools=('write', 'write_file', 'edit', 'edit_file'),
        audit_tools=('query_raw_notebook', 'inspect_env')) -> str:
    tail = _THINK.sub('', decoded_tail).lstrip()
    if tail and (tail.startswith('<think>') or '<think>'.startswith(tail)): return 'THINK'
    if '<tool_call>' not in (tail := _CALL.sub('', tail)):
        suffix = tail[tail.rfind('<'):] if '<' in tail else ''
        return 'XML_TAG_FRAME' if suffix and '<tool_call>'.startswith(suffix) else 'PROSE'
    frame = tail.rsplit('<tool_call>', 1)[1]
    fn = re.match(r'\s*<function=([^>\s]+)>', frame)
    opened = list(_OPEN.finditer(frame[fn.end():])) if fn else []
    body = frame[fn.end() + opened[-1].end():] if opened else ''
    if opened and not re.search(r'</parameter>\s*(?:<parameter=|</function>|$)', body):
        if '<' in body and '</parameter>'.startswith(body[body.rfind('<'):]): return 'XML_TAG_FRAME'
        if fn.group(1) in audit_tools: return 'AUDIT_TOOL_ARGS'
        if fn.group(1) in constructive_tools and opened[-1].group(1) in ('content', 'new_string'):
            return 'CONSTRUCTIVE_PAYLOAD'
    return 'XML_TAG_FRAME'
def visible_text_prefix(decoded: str) -> str:
    text = _THINK.sub('', decoded or '')
    if text.lstrip().startswith('<think>') or '<think>'.startswith(text.lstrip()): return ''
    prefix, mark, suffix = text.partition('<tool_call>')[0].rstrip('\ufffd').rpartition('<')
    return (prefix if mark and '<tool_call>'.startswith(mark + suffix) else prefix + mark + suffix).rstrip()
def parse_assistant_output(raw_text: str, tools: list[dict] | None = None) -> list[dict]:
    specs = (t.get('function') if isinstance(t, dict) and t.get('type') == 'function' else t for t in tools or ())
    schemas = {str(f.get('name', '')).strip(): f.get('parameters', {}).get('properties') or {}
               for f in specs if isinstance(f, dict)}
    text, blocks, pos = _THINK.sub('', raw_text or ''), [], 0
    if text.lstrip().startswith('<think>'): text = ''
    for match in _CALL.finditer(text):
        if '<tool_call>' in text[pos:match.start()]: raise ToolCallFormatError(text[pos:match.start()])
        if (head := text[pos:match.start()].rstrip()): blocks.append({'type': 'text', 'text': head})
        if match.group(3):
            try: obj = json.loads(match.group(3))
            except ValueError as exc: raise ToolCallFormatError(match.group(3)) from exc
            name = str(obj.get('name', '')).strip() if isinstance(obj, dict) else ''
            raw_map = obj.get('arguments', {}) if name else None
            if not isinstance(raw_map, dict): raise ToolCallFormatError(match.group(3), name or None)
            pairs = [(k, v if isinstance(v, str) else json.dumps(v)) for k, v in raw_map.items()]
        else:
            name, body = match.group(1), match.group(2)
            names = '|'.join(map(re.escape, schemas.get(name, {}) or dict.fromkeys(_OPEN.findall(body))))
            end = r'(?=\s*(?:<parameter=(?:' + names + r')>|$))'
            pat = re.compile(r'<parameter=(' + names + r')>(?:\r?\n)?(.*?)(?:\r?\n)?</parameter>' + end, re.S)
            if pat.sub('', body).strip(): raise ToolCallFormatError(tool_name=name)
            pairs = pat.findall(body)
        props, args = schemas.get(name, {}), {}
        for key, value in pairs:
            types = {t for b in (props.get(key, {}), *props.get(key, {}).get('anyOf', ()))
                     for t in ([b['type']] if isinstance(b.get('type'), str) else b.get('type', ()))}
            if types and ('string' not in types or 'null' in types and value.strip() == 'null'):
                value = json.loads(value)
                if 'integer' in types and not (type(value) is int or value is None and 'null' in types):
                    raise ValueError('Invalid integer tool_call parameter')
            args[key] = value
        blocks.append({'type': 'tool-call', 'id': f'call_{uuid4().hex[:16]}', 'name': name,
                       'arguments': json.dumps(args, ensure_ascii=False)})
        pos = match.end()
    if '<tool_call>' in text[pos:]: raise ToolCallFormatError(text[pos:])
    if (tail := text[pos:].strip() if pos else text): blocks.append({'type': 'text', 'text': tail})
    return blocks
