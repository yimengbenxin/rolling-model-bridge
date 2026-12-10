"""Shared Qwen JSON/XML tool framing, streaming fields, and terminal decoding."""
import json
import re
from uuid import uuid4
from rolling.session_runner import FixedHeader, SingleTurnInput
_THINK = re.compile(r'^\s*<think>.*?</think>\s*', re.S)
_NAME = re.compile(r'<function=([^>\s]+)>|"name"\s*:\s*"([^"]+)"')
_PARAM = re.compile(r'<parameter=([^>\s]+)>(?:\r?\n)?(.*?)(?:\r?\n)?</parameter>(?=\s*<parameter=|\s*$)', re.S)
_OPEN = re.compile(r'<parameter=([^>\s]+)>((?:(?!</parameter>\s*(?:<parameter=|</function>|$)).)*)$', re.S)
_TPLS = ('If you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n'
         '<function=example_name>\n<parameter=param_1>\nvalue_1\n</parameter>\n</function>\n</tool_call>',
         'For each function call, return a json object within <tool_call></tool_call> XML tags:\n'
         '<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>')
class ToolCallFormatError(ValueError):
    def __init__(self, chunk='', tool_name=None):
        super().__init__('Invalid tool_call XML')
        self.tool_name = tool_name or ((m := _NAME.search(chunk)) and (m[1] or m[2]))
def detect_tool_dialect(tok_or_tpl):
    t = str(getattr(tok_or_tpl, 'chat_template', tok_or_tpl) or '')
    return 'json' if '<tool_call>' in t and '<function=' not in t else 'xml'
def build_fixed_header(system, tools, core_rules_text='', *, tool_dialect='xml') -> FixedHeader:
    if tool_dialect not in ('xml', 'json'): raise ValueError('Invalid tool dialect')
    specs = [t.get('function', t) if isinstance(t, dict) else t for t in tools or ()]
    if not all(isinstance(f, dict) and str(f.get('name', '')).strip() for f in specs): raise ValueError('name')
    rs = [json.dumps(dict(type='function', function=dict(name=str(f['name']).strip(),
        description=str(f.get('description', '')), parameters=f['parameters'] if isinstance(
            f.get('parameters'), dict) else {'type': 'object'})), ensure_ascii=False, sort_keys=True)
        for f in sorted(specs, key=lambda x: str(x['name']).strip())]
    tpl = ('# Tools\n\nYou have access to the following functions:\n\n<tools>\n' + '\n'.join(rs)
           + '\n</tools>\n\n' + _TPLS[tool_dialect == 'json']) if rs else ''
    return FixedHeader((system or '').strip(), tpl, (core_rules_text or '').strip())
def split_turn_for_adapter(messages):
    if not isinstance(messages, list) or not messages: raise ValueError('messages must be a non-empty list')
    o, p = [], re.compile(r'^\s*(?:<tool_response>.*?</tool_response>\s*)+$', re.S)
    for m in messages:
        if not isinstance(m, dict) or m.get('role') not in ('system', 'user', 'assistant'): raise ValueError('r')
        b = str(m.get('content') or '')
        if m['role'] == 'user' and p.match(b) and o and p.match(o[-1]['content']): o[-1]['content'] += '\n' + b
        else: o.append(dict(role=m['role'], content=b))
    return o, SingleTurnInput(o.pop()['content'] if o[-1]['role'] == 'user' else 'Continue.')
def visible_text_prefix(decoded):
    t = _THINK.sub('', decoded or '')
    if '<think>'.startswith(t.lstrip()) or t.lstrip().startswith('<think>'): return ''
    pre, mk, suf = t.partition('<tool_call>')[0].rstrip('\ufffd').rpartition('<')
    return (pre if mk and '<tool_call>'.startswith(mk + suf) else pre + mk + suf).rstrip()
def _jpath(body):
    st, k, v = [], '', ''
    for tok in re.finditer(r'("(?:\\.|[^"\\])*")|("(?:\\.|[^"\\])*\\?$)|[{}\[\]:,]', body, re.S):
        if tok[2]: return k if st == ['', 'arguments'] and k else ('_' if k else '')
        if tok[1]: v = tok[0][1:-1]
        elif tok[0] in '{}[]': st, k = ([*st, k] if tok[0] in '{[' else st[:-1]), ''
        else: k = v if tok[0] == ':' else ''
    return '_' if len(st) > 1 and st[1] == 'arguments' and k else ''
def _scan(text):
    pos, dec = 0, json.JSONDecoder()
    while (start := text.find('<tool_call>', pos)) >= 0:
        body, path, end, args = text[start + 11:].lstrip(), '', 0, None
        name = (fn[1] or fn[2]) if (fn := _NAME.search(body)) else ''
        if body.startswith('{'):
            try:
                obj, i = dec.raw_decode(body)
                if isinstance(obj, dict): name, args = str(obj.get('name') or '').strip(), obj.get('arguments', {})
                if c := re.match(r'\s*</tool_call>', body[i:]): end = len(text) - len(body) + i + c.end()
            except ValueError: path = _jpath(body)
        elif m := re.match(r'\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*</tool_call>', body, re.S):
            end, body, name = len(text) - len(body) + m.end(), m[2], m[1]
        elif (o := _OPEN.search(body)) and not '</parameter>'.startswith(body[body.rfind('<'):]): path = o[1]
        yield text[pos:start], end, body, name, path, args
        pos = end or len(text)
def classify_tool_stream_state(decoded_tail, *, constructive_tools=('write', 'write_file', 'edit', 'edit_file'),
                               audit_tools=('query_raw_notebook', 'inspect_env')) -> str:
    text, pos = _THINK.sub('', decoded_tail).lstrip(), 0
    if text and (text.startswith('<think>') or '<think>'.startswith(text)): return 'THINK'
    for _, pos, _, n, p, _ in _scan(text):
        if not pos:
            return ('AUDIT_TOOL_ARGS' if p and n in audit_tools else 'CONSTRUCTIVE_PAYLOAD'
                    if p in ('content', 'new_string') and n in constructive_tools else 'XML_TAG_FRAME')
    return 'XML_TAG_FRAME' if '<' in text[pos:] and '<tool_call>'.startswith(text[text.rfind('<'):]) else 'PROSE'
def parse_assistant_output(raw_text, tools=None):
    schemas = {f['name']: f.get('parameters', {}).get('properties', {})
               for f in (t.get('function', t) for t in tools or ())}
    text, blocks, pos = _THINK.sub('', raw_text or ''), [], 0
    for head, pos, body, name, _, jargs in _scan(text):
        if not pos: raise ToolCallFormatError(body, name or None)
        if head.rstrip(): blocks.append(dict(type='text', text=head.rstrip()))
        args, props = (dict(_PARAM.findall(body)) if jargs is None else jargs), schemas.get(name, {})
        bad_xml = jargs is None and (_PARAM.sub('', body).strip() or (props and args.keys() - props))
        if not name or not isinstance(args, dict) or bad_xml: raise ToolCallFormatError(body, name or None)
        for k, v in args.items():
            ts = {t for b in (props.get(k, {}), *props.get(k, {}).get('anyOf', ()))
                  for t in ([b['type']] if isinstance(b.get('type'), str) else b.get('type', ()))}
            if isinstance(v, str) and ts and ('string' not in ts or ('null' in ts and v.strip() == 'null')):
                v = args[k] = json.loads(v)
            if 'integer' in ts and not (type(v) is int or v is None and 'null' in ts): raise ValueError('int')
        blocks.append(dict(type='tool-call', id=f'call_{uuid4().hex[:16]}', name=name,
                           arguments=json.dumps(args, ensure_ascii=False)))
    r = text[pos:]
    bad_t = '<' in r and any(t.startswith(r[r.rfind('<'):].rstrip()) for t in ('<tool_call>', '<think>'))
    if re.search(r'<(?:tool_call|/?function|/?parameter|think)\b', r) or bad_t: raise ToolCallFormatError(r)
    return blocks + ([dict(type='text', text=t)] if (t := r.strip() if pos else text) else [])
