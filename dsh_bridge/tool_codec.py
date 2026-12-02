"""Codec for chat messages, tool schemas, and Qwen3.8 native XML calls."""
import json
import re
from typing import Literal
from uuid import uuid4
from rolling.session_runner import FixedHeader, SingleTurnInput
_CALL = re.compile(r'<tool_call>\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*</tool_call>', re.DOTALL)
_OPEN = re.compile(r'<parameter=([^>\s]+)>(?:\r?\n)?')
_THINK = re.compile(r'^\s*<think>.*?</think>\s*', re.DOTALL)
_RESP = re.compile(r'^\s*(?:<tool_response>.*?</tool_response>\s*)+$', re.DOTALL)
_TEMPLATE = ('# Tools\n\nYou have access to the following functions:\n\n<tools>\n{body}\n</tools>\n\n'
    'If you choose to call a function ONLY reply in the following format with NO suffix:\n\n'
    '<tool_call>\n<function=example_name>\n<parameter=param_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>')
def build_fixed_header(system: str, tools: list[dict] | None, core_rules_text: str = '') -> FixedHeader:
    specs = [t.get('function') if isinstance(t, dict) and t.get('type') == 'function' else t for t in tools or ()]
    if any(not isinstance(f, dict) or not str(f.get('name', '')).strip() for f in specs):
        raise ValueError('Tool definition missing non-empty name')
    rows = [json.dumps({'type': 'function', 'function': {'name': str(f['name']).strip(),
        'description': str(f.get('description', '')), 'parameters': f['parameters']
        if isinstance(f.get('parameters'), dict) else {'type': 'object'}}}, ensure_ascii=False, sort_keys=True)
        for f in sorted(specs, key=lambda x: str(x['name']).strip())]
    return FixedHeader((system or '').strip(), _TEMPLATE.replace('{body}', '\n'.join(rows)) if rows else '',
                       (core_rules_text or '').strip())

def split_turn_for_adapter(messages: list[dict]) -> tuple[list[dict], SingleTurnInput]:
    if not isinstance(messages, list) or not messages: raise ValueError('messages must be a non-empty list')
    out = []
    for msg in messages:
        role = msg.get('role') if isinstance(msg, dict) else None
        if role not in ('system', 'user', 'assistant'): raise ValueError(f'Unsupported message role: {role!r}')
        body = str(msg.get('content') or '')
        if role == 'user' and _RESP.match(body) and out and _RESP.match(out[-1]['content']):
            out[-1]['content'] += '\n' + body
        else: out.append({'role': role, 'content': body})
    return (out[:-1], SingleTurnInput(out[-1]['content'])) if out[-1]['role'] == 'user' else (
        out, SingleTurnInput('Continue.'))

def classify_tool_stream_state(decoded_tail: str, *,
    constructive_tools=('write', 'write_file', 'edit', 'edit_file'),
    audit_tools=('query_raw_notebook', 'inspect_env')
) -> Literal['PROSE', 'THINK', 'XML_TAG_FRAME', 'AUDIT_TOOL_ARGS', 'CONSTRUCTIVE_PAYLOAD']:
    tail = _THINK.sub('', decoded_tail).lstrip()
    if tail and (tail.startswith('<think>') or '<think>'.startswith(tail)): return 'THINK'
    tail = _CALL.sub('', tail)
    if '<tool_call>' not in tail:
        suffix = tail[tail.rfind('<'):] if '<' in tail else ''
        return 'XML_TAG_FRAME' if suffix and '<tool_call>'.startswith(suffix) else 'PROSE'
    frame = tail.rsplit('<tool_call>', 1)[1]
    function = re.match(r'\s*<function=([^>\s]+)>', frame)
    if not function: return 'XML_TAG_FRAME'
    args = frame[function.end():]
    opened = list(_OPEN.finditer(args))
    body = args[opened[-1].end():] if opened else ''
    if opened and not re.search(r'</parameter>\s*(?:<parameter=|</function>|$)', body):
        if '<' in body and '</parameter>'.startswith(body[body.rfind('<'):]): return 'XML_TAG_FRAME'
        if function.group(1) in audit_tools: return 'AUDIT_TOOL_ARGS'
        if function.group(1) in constructive_tools and opened[-1].group(1) in ('content', 'new_string'):
            return 'CONSTRUCTIVE_PAYLOAD'
    return 'XML_TAG_FRAME'

def visible_text_prefix(decoded: str) -> str:
    text = _THINK.sub('', decoded or '')
    if text.lstrip().startswith('<think>') or '<think>'.startswith(text.lstrip()): return ''
    text = text.partition('<tool_call>')[0].rstrip('\ufffd')
    prefix, mark, suffix = text.rpartition('<')
    return (prefix if mark and '<tool_call>'.startswith(mark + suffix) else text).rstrip()

def parse_assistant_output(raw_text: str, tools: list[dict] | None = None) -> list[dict]:
    specs = (t.get('function') if isinstance(t, dict) and t.get('type') == 'function' else t for t in tools or ())
    schemas = {str(f.get('name', '')).strip(): f.get('parameters', {}).get('properties') or {}
               for f in specs if isinstance(f, dict)}
    text, blocks, pos = _THINK.sub('', raw_text or ''), [], 0
    if text.lstrip().startswith('<think>'): text = ''
    for match in _CALL.finditer(text):
        if '<tool_call>' in text[pos:match.start()]: raise ValueError('Invalid tool_call XML')
        if (head := text[pos:match.start()].rstrip()): blocks.append({'type': 'text', 'text': head})
        name, body = match.group(1), match.group(2)
        props = schemas.get(name, {})
        names = '|'.join(map(re.escape, props or dict.fromkeys(_OPEN.findall(body))))
        boundary = r'(?=\s*(?:<parameter=(?:' + names + r')>|$))'
        pattern = re.compile(r'<parameter=(' + names + r')>(?:\r?\n)?(.*?)(?:\r?\n)?</parameter>' + boundary, re.S)
        if pattern.sub('', body).strip(): raise ValueError('Invalid tool_call XML')
        args = {}
        for key, value in pattern.findall(body):
            schema = props.get(key, {})
            types = {t for branch in (schema, *schema.get('anyOf', ())) for t in
                     ([branch['type']] if isinstance(branch.get('type'), str) else branch.get('type', ()))}
            if types and ('string' not in types or 'null' in types and value.strip() == 'null'):
                value = json.loads(value)
                if 'integer' in types and not (type(value) is int or value is None and 'null' in types):
                    raise ValueError('Invalid integer tool_call parameter')
            args[key] = value
        blocks.append({'type': 'tool-call', 'id': f'call_{uuid4().hex[:16]}', 'name': name,
                       'arguments': json.dumps(args, ensure_ascii=False)})
        pos = match.end()
    if '<tool_call>' in text[pos:]: raise ValueError('Invalid tool_call XML')
    if (tail := text[pos:].strip() if pos else text): blocks.append({'type': 'text', 'text': tail})
    return blocks
