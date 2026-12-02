"""Lossless raw messages and the bounded, read-only notebook tool."""
from typing import Any, Callable, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import sqlite3
from threading import RLock
from zoneinfo import ZoneInfo
from rolling.sandbox_suites import assert_no_dim2_leakage
_PARAMS = {k: {'type': ['string', 'null']} for k in ('speaker_ref', 'start_ts', 'end_ts', 'cursor')}
_PARAMS.update(phrase={'type': 'string'}, mode={'enum': ['count', 'window', 'search'], 'type': 'string'},
               order={'enum': ['relevance', 'earliest', 'latest'], 'type': 'string'})
NOTEBOOK_TOOL_SCHEMA: dict[str, Any] = {'type': 'function', 'function': {'name': 'query_raw_notebook',
    'description': 'Look up original messages. Use count for literal and punctuation-normalized counts.',
    'parameters': {'type': 'object', 'properties': _PARAMS, 'required': ['mode'], 'additionalProperties': False}}}
_CJK = re.compile(r'[\u3400-\u9fff]')
_PUNCT = re.compile(r'''[，,、\s～~！!？?。…"'「」『』]+''')
_STOP = set('the and a an of to in is are was were what when where who how did does do has have with from'.split())

@dataclass(frozen=True)
class NotebookLookupReceipt:
    accessed: bool
    mode: str | None
    literal_occurrences: int | None
    normalized_utterances: int | None
    matched_messages: int | None
    whole_message_matches: int | None
    total_matches: int
    has_more: bool
    next_cursor: str | None
    formatted_obs: str
    injected_chars: int
    matched_msg_ids: tuple[str, ...]
    coverage: str = 'complete'

class RawSessionNotebook:
    def __init__(self, db_path: Path | str = ':memory:', default_tz: str = 'Asia/Taipei'):
        self.tz, self.lock = ZoneInfo(default_tz), RLock()
        self.db = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self.db.create_function('segment_cjk', 1, lambda text: _CJK.sub(r' \g<0> ', text))
        self.db.executescript('''CREATE TABLE IF NOT EXISTS notebook_turns(workspace_id TEXT, msg_id TEXT, turn_id INT,
            speaker_ref TEXT, ts TEXT, local_date TEXT, raw_text TEXT, role TEXT, source_kind TEXT, UNIQUE(workspace_id,msg_id));
            CREATE VIRTUAL TABLE IF NOT EXISTS notebook_fts USING fts5(search_text);
            CREATE TRIGGER IF NOT EXISTS index_turn AFTER INSERT ON notebook_turns BEGIN
            INSERT INTO notebook_fts(rowid,search_text) VALUES(new.rowid,segment_cjk(new.raw_text)); END;''')
    def close(self): self.db.close()
    @contextmanager
    def transaction(self):
        with self.lock:
            self.db.execute('SAVEPOINT ingest')
            try: yield
            except BaseException:
                self.db.execute('ROLLBACK TO ingest')
                raise
            finally: self.db.execute('RELEASE ingest')
    def _stamp(self, value):
        stamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
        return stamp if stamp.tzinfo else stamp.replace(tzinfo=self.tz)
    def append_turn(self, workspace_id: str, msg_id: str, turn_id: int, speaker_ref: str, iso_timestamp: str,
                    raw_text: str | Any, *, role: str = 'user', source_kind: str = 'utterance') -> bool:
        raw, obj = str(raw_text), raw_text
        if isinstance(obj, str) and obj.lstrip().startswith('{'):
            with suppress(json.JSONDecodeError): obj = json.loads(raw)
        if isinstance(raw_text, dict) or isinstance(obj, dict) and {'conflict_key', 'scopes', 'R'}.intersection(obj):
            raise ValueError('Structured assertions forbidden in raw notebook')
        tuple(map(assert_no_dim2_leakage, (raw, workspace_id)))
        stamp = self._stamp(iso_timestamp)
        with self.lock:
            return self.db.execute('INSERT OR IGNORE INTO notebook_turns VALUES(?,?,?,?,?,?,?,?,?)', (workspace_id,
                msg_id, turn_id, speaker_ref, stamp.astimezone(timezone.utc).isoformat(),
                stamp.astimezone(self.tz).date().isoformat(), raw, role, source_kind)).rowcount == 1
    def query(self, workspace_id: str, mode: str, *, phrase: str = '', speaker_ref: str | None = None,
              start_ts: str | None = None, end_ts: str | None = None, order: str = 'relevance',
              cursor: str | int | None = None, before_turn_id: int | None = None, reference_date: str | None = None,
              closure_edges: Sequence[Mapping[str, Any]] = ()) -> NotebookLookupReceipt:
        if mode not in _PARAMS['mode']['enum'] or order not in _PARAMS['order']['enum']:
            raise ValueError('Invalid notebook mode or order')
        query, filters, args = 'SELECT msg_id,turn_id,speaker_ref,ts,local_date,raw_text FROM notebook_turns', ['workspace_id=?'], [workspace_id]
        yesterday = ('昨天', 'yesterday')
        if (start_ts or end_ts or '').lower() in yesterday: start_ts, end_ts = start_ts or end_ts, end_ts or start_ts
        for condition, value in [('speaker_ref=?', speaker_ref), ('turn_id<?', before_turn_id),
                                 ('ts>=?', start_ts), ('ts<?', end_ts)]:
            if value is None: continue
            if condition.startswith('ts'):
                if value.lower() in yesterday:
                    ref = self._stamp(reference_date) if reference_date else datetime.now(self.tz)
                    value = (ref.astimezone(self.tz).date() - timedelta(days=1)).isoformat()
                stamp = self._stamp(value) + timedelta(days=int(condition == 'ts<?' and len(value) == 10))
                value = stamp.astimezone(timezone.utc).isoformat()
            filters.append(condition)
            args.append(value)
        tokens = re.findall(r'(?=([\u3400-\u9fff]{1,2}))|([a-zA-Z0-9_]+)', phrase if mode == 'search' else '')
        terms = dict.fromkeys(cjk or word for cjk,word in tokens if word.casefold() not in _STOP)
        sorting = 'ts DESC,msg_id DESC' if order == 'latest' else 'ts,msg_id'
        if mode == 'search':
            query += ' JOIN notebook_fts ON notebook_fts.rowid=notebook_turns.rowid'
            filters.append('notebook_fts MATCH ?')
            args.append(' OR '.join('"' + _CJK.sub(r' \g<0> ', t) + '"' for t in terms) or '""')
            sorting = ('rank,' if order == 'relevance' else '') + sorting
        with self.lock:
            rows = self.db.execute(f"{query} WHERE {' AND '.join(filters)} ORDER BY {sorting}", args).fetchall()
        ids, counts, next_cursor = [], (None,)*4, None
        if mode == 'count':
            dates, target = {}, _PUNCT.sub('', phrase)
            for msg, _, _, _, day, raw in rows:
                literal = raw.count(phrase) if phrase else 0
                utterances = sum(target in _PUNCT.sub('', c) for c in re.split(r'[。！？!?\n；;]+', raw)) if target else 0
                if literal or utterances: ids.append(msg)
                dates.setdefault(day, []).append((literal, utterances, int(bool(literal or utterances)), int(raw.strip() == phrase)))
            by_date = {d: list(map(sum, zip(*values))) for d, values in dates.items()}
            counts = tuple(map(sum, zip(*by_date.values()))) if ids else (0, 0, 0, 0)
            labels = ('literal_occurrences', 'normalized_utterances', 'matched_messages', 'whole_message_matches')
            obs = ' '.join(f'{k}={v}' for k, v in zip(labels, counts)) + f' by_date: {json.dumps(by_date)}'
        else:
            absent = ', '.join(t for t in terms if not any(t.casefold() in r[-1].casefold() for r in rows))[:1000]
            obs = f'[原始记录核查：历史记录未出现词项 {{{absent}}}，严禁臆测未载明事项]\n' if absent else ''
            index, offset = cursor or 0, 0
            if isinstance(cursor, str):
                msg, offset = json.loads(cursor)
                index = [r[0] for r in rows].index(msg)
            for msg, turn, speaker, stamp, _, raw in rows[index:]:
                closed = any(e.get('superseded_turn_id', e.get('turn_id')) == turn or
                             e.get('start_turn_id', turn+1) <= turn <= e.get('end_turn_id', turn-1) for e in closure_edges)
                note = '[历史旧记录：该项后续已被更新或撤回，不可作为现行规定]' if closed else ''
                label = f'[{stamp} {speaker[:160]} {msg[:160]}] {note}'
                room = 3999 - len(obs) - len(label)
                piece = raw[offset:offset + max(0, room)]
                if room >= 0:
                    obs += label + piece + '\n'
                    ids.append(msg)
                if room < 0 or offset + len(piece) < len(raw):
                    next_cursor = json.dumps([msg, offset + len(piece)])
                    break
                offset = 0
        obs = obs or '没有匹配的原始记录。'
        return NotebookLookupReceipt(True, mode, *counts, len(ids) if mode=='count' else len(rows), bool(next_cursor),
            next_cursor, obs, len(obs), tuple(ids), 'partial' if next_cursor else 'complete')

_JSON_CALL = re.compile(r'<tool_call>\s*(.*?)\s*</tool_call>', re.S)
_OTHER_TOOL = re.compile(r'<function=(?!query_raw_notebook\b)\w+|"name"\s*:\s*"(?!query_raw_notebook")[^"]+"')
def run_notebook_assisted_turn(notebook: RawSessionNotebook, *, workspace_id: str, before_turn_id: int,
        closure_edges: Sequence[Mapping[str, Any]], run_step_fn: Callable, parse_output_fn: Callable, max_hops: int = 2):
    history, receipts, hops_used, cap = [], [], 0, min(2, max_hops)
    while True:
        result, broken, calls = run_step_fn(history), False, []
        try: calls = [b for b in parse_output_fn(result) if b['type'] == 'tool-call']
        except (TypeError, ValueError):
            raw = re.sub(r'^\s*<think>.*?</think>\s*', '', getattr(result, 'text', '') or '', flags=re.S)
            blobs = _JSON_CALL.findall(raw) if '<tool_call>' not in _JSON_CALL.sub('', raw) else []
            with suppress(TypeError, ValueError):
                objs = [json.loads(b) for b in blobs]
                if objs and all(isinstance(o, dict) and isinstance(o.get('name'), str) for o in objs):
                    calls = [{'type': 'tool-call', 'name': o['name'], 'arguments': o['arguments']
                              if isinstance(o.get('arguments'), str) else json.dumps(o.get('arguments', {}))} for o in objs]
            broken = not calls
        queries = [b for b in calls if b['name'] == 'query_raw_notebook']
        if (broken and (_OTHER_TOOL.search(getattr(result, 'text', '') or '') or hops_used >= cap)
                or not broken and (not queries or calls != queries)): return result, receipts
        history.append({'role': 'assistant', 'content': result.text})
        if broken or hops_used >= cap:
            note = '原始记录查询格式无效，请直接依据已有信息作答。' if broken else '原始记录查询已达单轮上限，请直接依据已有信息作答。'
            history.append({'role': 'user', 'content': f'<tool_response>\n[{note}]\n</tool_response>'})
            return run_step_fn(history), receipts
        for call in queries[:cap - hops_used]:
            hops_used += 1
            try:
                args = json.loads(call['arguments'])
                if not isinstance(args, dict) or 'mode' not in args or args.keys() - _PARAMS.keys():
                    raise ValueError('Invalid notebook parameters')
                receipt = notebook.query(workspace_id, before_turn_id=before_turn_id, closure_edges=closure_edges, **args)
            except (TypeError, ValueError, KeyError) as exc:
                history.append({'role': 'user', 'content': f'<tool_response>\n[查询参数无效：{exc}]\n</tool_response>'})
            else:
                receipts.append(receipt)
                history.append({'role': 'user', 'content': f'<tool_response>\n{receipt.formatted_obs}\n</tool_response>'})
