"""Lossless raw messages and the bounded, read-only notebook tool."""
from typing import Any, Callable, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import RLock
from zoneinfo import ZoneInfo
import json, re, sqlite3, textwrap
from rolling.sandbox_suites import assert_no_dim2_leakage
_PARAMS = {k: {'type': ['string', 'null']} for k in ('speaker_ref', 'start_ts', 'end_ts', 'cursor')}
_PARAMS.update(phrase={'type': 'string'}, mode={'enum': ['count', 'window', 'search'], 'type': 'string'},
               order={'enum': ['relevance', 'earliest', 'latest'], 'type': 'string'},
               count_unit={'enum': ['utterances', 'literal', 'messages', 'whole_messages'], 'type': 'string'},
               match_rule={'enum': ['literal', 'normalized'], 'type': 'string'})
NOTEBOOK_TOOL_SCHEMA: dict[str, Any] = {'type': 'function', 'function': {'name': 'query_raw_notebook',
    'description': 'Prior conversation history: search, window, or count. exact_count uses count_unit and match_rule.',
    'parameters': {'type': 'object', 'properties': _PARAMS, 'required': ['mode'], 'additionalProperties': False}}}
_CJK, _PUNCT = re.compile(r'[\u3400-\u9fff]'), re.compile(r'''[，,、\s～~！!？?。…"'「」『』]+''')
_STOP = set('the and a an of to in is are was were what when where who which why how did does do has have can could would with from'.split())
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
    by_speaker_date: dict[str, dict[str, list[int]]] | None = None
    selected_count: int | None = None
    query_binding: dict[str, Any] | None = None
    sufficient: bool = False
    absent_terms: str = ''
class RawSessionNotebook:
    def __init__(self, db_path: Path | str = ':memory:', default_tz: str = 'Asia/Taipei'):
        self.tz, self.lock = ZoneInfo(default_tz), RLock()
        self.db = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self.db.create_function('segment_cjk', 1, lambda text: (datetime.fromisoformat(text[:10]).strftime('%B ') if len(text) >= 10 and text[4:5] == '-' and text[7:8] == '-' and text[:4].isdigit() and text[5:7].isdigit() and text[8:10].isdigit() else '') + _CJK.sub(r' \g<0> ', text))
        self.db.executescript('''CREATE TABLE IF NOT EXISTS notebook_turns(workspace_id TEXT, msg_id TEXT, turn_id INT,
            speaker_ref TEXT, ts TEXT, local_date TEXT, raw_text TEXT, role TEXT, source_kind TEXT, UNIQUE(workspace_id,msg_id));
            CREATE VIRTUAL TABLE IF NOT EXISTS notebook_fts USING fts5(search_text, tokenize='porter unicode61');
            CREATE TRIGGER IF NOT EXISTS index_turn AFTER INSERT ON notebook_turns BEGIN INSERT INTO notebook_fts(rowid,search_text)
            VALUES(new.rowid,segment_cjk(coalesce(new.local_date,'')||': '||new.raw_text)); END;''')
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
    def _stamp(self, value, reference_date=None, day_end=False):
        s, stamp = value.strip(), None
        if s.lower() in ('昨天', 'yesterday', '今天', 'today'):
            ref = self._stamp(reference_date) if reference_date else datetime.now(self.tz)
            s = (ref.astimezone(self.tz).date() - timedelta(days=s.lower() in ('昨天', 'yesterday'))).isoformat()
        with suppress(ValueError): stamp = datetime.fromisoformat(s.replace('Z', '+00:00'))
        for fmt in ('%Y/%m/%d (%a) %H:%M', '%Y/%m/%d', '%I:%M %p on %d %B, %Y'):
            if stamp is not None: break
            with suppress(ValueError): stamp = datetime.strptime(s, fmt)
        if stamp is None: raise ValueError(f'Invalid timestamp: {value!r}')
        return (stamp if stamp.tzinfo else stamp.replace(tzinfo=self.tz)) + timedelta(days=day_end and ':' not in s and 'T' not in s)
    def append_turn(self, workspace_id: str, msg_id: str, turn_id: int, speaker_ref: str, iso_timestamp: str,
                    raw_text: str | Any, *, role: str = 'user', source_kind: str = 'utterance') -> bool:
        raw = str(obj := raw_text)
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
              start_ts: str | None = None, end_ts: str | None = None, order: str = 'relevance', cursor: str | int | None = None,
              before_turn_id: int | None = None, reference_date: str | None = None, closure_edges: Sequence[Mapping[str, Any]] = (),
              echo_absent_terms: bool = True, count_unit: str = 'utterances', match_rule: str = 'literal', watermark: int | None = None) -> NotebookLookupReceipt:
        for key, value in (('mode', mode), ('order', order), ('count_unit', count_unit), ('match_rule', match_rule)):
            if value not in _PARAMS[key]['enum']: raise ValueError(f'Invalid notebook {key}')
        cols = 'SELECT msg_id,turn_id,speaker_ref,ts,local_date,raw_text,source_kind FROM notebook_turns'
        filters, args, vis_f, vis_a = ['workspace_id=?'], [workspace_id], ['workspace_id=?'], [workspace_id]
        if (start_ts or end_ts or '').lower() in ('昨天', 'yesterday', '今天', 'today'):
            start_ts, end_ts = start_ts or end_ts, end_ts or start_ts
        for cond, val in [('speaker_ref=?', speaker_ref or None), ('turn_id<?', before_turn_id), ('turn_id<=?', watermark),
                          ('ts>=?', start_ts), ('ts<?', end_ts)]:
            if val is None: continue
            if cond.startswith('ts'): val = self._stamp(val, reference_date, cond == 'ts<?').astimezone(timezone.utc).isoformat()
            elif cond.startswith('turn_id'): vis_f, vis_a = [*vis_f, cond], [*vis_a, val]
            filters, args = [*filters, cond], [*args, val]
        tokens = re.findall(r'(?=([\u3400-\u9fff]{1,2}))|([a-zA-Z0-9_]+)', phrase if mode == 'search' else '')
        terms = dict.fromkeys(cjk or word for cjk, word in tokens if word.casefold() not in _STOP)
        sorting, base_where = ('ts DESC,msg_id DESC' if order == 'latest' else 'ts,msg_id'), ' AND '.join(filters)
        with self.lock:
            if mode == 'search':
                fts_q, s_ord = ' OR '.join('"' + _CJK.sub(r' \g<0> ', t) + '"' for t in terms) or '""', ('rank,' if order == 'relevance' else '') + sorting
                fts_rows = self.db.execute(f'{cols} JOIN notebook_fts ON notebook_fts.rowid=notebook_turns.rowid WHERE {base_where} AND notebook_fts MATCH ? ORDER BY {s_ord}', [*args, fts_q]).fetchall()
                hit_total, rows = len(fts_rows), list(fts_rows)
                if order == 'relevance' and fts_rows:
                    tids = sorted({r[1] + d for r in fts_rows[:5] for d in (-1, 0, 1)})
                    nb = self.db.execute(f"{cols} WHERE {base_where} AND turn_id IN ({','.join('?'*len(tids))}) ORDER BY ts,msg_id", [*args, *tids]).fetchall()
                    by_tid: dict[int, list] = {}
                    for nr in nb: by_tid.setdefault(nr[1], []).append(nr)
                    cands = [*fts_rows[:8], *(c for hr in fts_rows[:5] for d in (-1, 0, 1) for c in by_tid.get(hr[1] + d, ())), *fts_rows[8:]]
                    rows = list({c[0]: c for c in cands}.values())
                miss = [t for t in terms if not any(t.casefold() in r[5].casefold() for r in fts_rows)] if echo_absent_terms and match_rule == 'literal' else []
                if echo_absent_terms and match_rule != 'literal':
                    v_sql = f"SELECT 1 FROM notebook_turns WHERE {' AND '.join(vis_f)} AND (rowid IN (SELECT rowid FROM notebook_fts WHERE notebook_fts MATCH ?) OR lower(speaker_ref)=lower(?)) LIMIT 1"
                    miss = [t for t in terms if (not t.isascii() and len(t) >= 2 or not t.islower() and len(t) >= 3 or not fts_rows and len(t) >= 4) and not self.db.execute(v_sql, [*vis_a, '"' + _CJK.sub(r' \g<0> ', t) + '"', t]).fetchone()]
                absent = ', '.join(miss)[:1000]
            else:
                rows = self.db.execute(f'{cols} WHERE {base_where} ORDER BY {sorting}', args).fetchall()
                hit_total, absent = len(rows), ''
        ids, counts, next_cursor, by_speaker_date, selected_count, binding = [], (None,) * 4, None, None, None, None
        if mode == 'count':
            spk_dates, target, selected_count = {}, _PUNCT.sub('', phrase), 0
            binding = dict(phrase_span=phrase, speaker=speaker_ref or 'ALL', time_window=[start_ts, end_ts], match_rule=match_rule,
                           count_unit=count_unit, watermark=watermark if watermark is not None else before_turn_id, coverage_status='complete')
            for msg, _, spk, _, day, raw, _ in rows:
                text, needle = (_PUNCT.sub('', raw), target) if match_rule == 'normalized' else (raw, phrase)
                literal, clauses = raw.count(phrase) if phrase else 0, re.split(r'[。！？!?\n；;]+', raw)
                selected_count += (text.count(needle) if count_unit == 'literal' else sum(needle in (_PUNCT.sub('', c) if match_rule == 'normalized' else c) for c in clauses)
                    if count_unit == 'utterances' else int(text.strip() == needle) if count_unit == 'whole_messages' else int(needle in text)) if needle else 0
                utterances = sum(target in _PUNCT.sub('', c) for c in clauses) if target else 0
                if literal or utterances: ids.append(msg)
                spk_dates.setdefault(spk, {}).setdefault(day, []).append((literal, utterances, int(bool(literal or utterances)), int(raw.strip() == phrase)))
            by_speaker_date = {s: {d: list(map(sum, zip(*vs))) for d, vs in ds.items()} for s, ds in spk_dates.items()}
            by_date = {d: list(map(sum, zip(*(ds[d] for ds in by_speaker_date.values() if d in ds)))) for d in sorted({d for ds in by_speaker_date.values() for d in ds})}
            counts = tuple(map(sum, zip(*by_date.values()))) if ids else (0, 0, 0, 0)
            obs = (f'exact_count={selected_count} count_unit={count_unit} match_rule={match_rule} speaker={binding["speaker"]} window={json.dumps(binding["time_window"])} '
                   f'coverage=complete watermark={binding["watermark"]} matched_messages={counts[2]} by_date: {json.dumps(by_date)} by_speaker_date: {json.dumps(by_speaker_date, ensure_ascii=False)}')
        else:
            obs, m_off = (f'[原始记录核查：历史记录未出现词项 {{{absent}}}，严禁臆测未载明事项]\n' if absent else ''), (json.loads(cursor) if isinstance(cursor, str) else None)
            index, offset = (next(i for i, r in enumerate(rows) if r[0] == m_off[0]), m_off[1]) if m_off else (cursor or 0, 0)
            for row_idx, (msg, turn, speaker, stamp, _, raw, kind) in enumerate(rows[index:]):
                text = f'[shared image: {raw}]' if kind == 'image_caption' else raw
                atom_slots = list(dict.fromkeys(str(e.get('slot') or e.get('atom_id')) for e in closure_edges
                    if (src := e.get('source_msg_id')) and (msg == src or msg.startswith(f'{src}:')) and (e.get('slot') or e.get('atom_id'))))
                closed = not atom_slots and any(not e.get('source_msg_id') and (e.get('superseded_turn_id', e.get('turn_id')) == turn
                    or e.get('start_turn_id', turn + 1) <= turn <= e.get('end_turn_id', turn - 1)) for e in closure_edges)
                note = (f"[版本状态：本条记录中关联项 {textwrap.shorten(', '.join(atom_slots), 1024, placeholder='…')} 后续已被更新或撤回]" if atom_slots
                        else '[历史旧记录：该项后续已被更新或撤回，不可作为现行规定]' if closed else '')
                label = f"[{(dt := datetime.fromisoformat(stamp).astimezone(self.tz)).isoformat()} ({dt.strftime('%a, %d %B %Y')}) {speaker[:160]} {msg[:160]}] {note}{f'{speaker[:160]}: ' if speaker and not text.startswith(f'{speaker}:') else ''}"
                room, start_off = 3839 - len(obs) - len(label), offset if row_idx == 0 else 0
                if not ids and start_off == 0 and len(text) > room > 80 and terms:
                    hits = [p for t in terms if (p := text.casefold().find(t.casefold())) >= 0]
                    if hits and (pos := min(hits)) > room // 2:
                        room_s = max(1, room - len(f'[slice_offset={len(text)}] '))
                        start_off = max(0, min(pos - room_s // 3, len(text) - room_s))
                        label, room = label + (tag := f'[slice_offset={start_off}] '), max(0, room - len(tag))
                if ids and start_off + max(0, room) < len(text):
                    next_cursor = json.dumps([msg, start_off])
                    break
                piece = text[start_off:start_off + max(0, room)]
                if room >= 0: obs, ids = obs + label + piece + '\n', [*ids, msg]
                next_cursor = (json.dumps([msg, start_off + len(piece)])
                               if room < 0 or start_off + len(piece) < len(text) else None)
                if next_cursor: break
            obs = (obs or '没有匹配的原始记录。').rstrip('\n') + f'\n[notebook_meta coverage={"partial" if next_cursor else "complete"} total_matches={hit_total} has_more={bool(next_cursor)} next_cursor={json.dumps(next_cursor)}]'
        return NotebookLookupReceipt(True, mode, *counts, len(ids) if mode == 'count' else hit_total, bool(next_cursor), next_cursor, obs,
            len(obs), tuple(ids), 'partial' if next_cursor else 'complete', by_speaker_date, selected_count, binding,
            bool(not next_cursor and (mode == 'count' or hit_total > 0)), '' if mode == 'count' else absent)
def run_notebook_assisted_turn(notebook: RawSessionNotebook, *, workspace_id: str, before_turn_id: int, closure_edges: Sequence[Mapping[str, Any]],
        run_step_fn: Callable, parse_output_fn: Callable, max_hops: int = 6, reference_date: str | None = None,
        echo_absent_terms: bool = True, receipts_out: list[NotebookLookupReceipt] | None = None):
    history, receipts, hops_used, cap = [], ([] if receipts_out is None else receipts_out), 0, max(1, int(max_hops))
    while True:
        result, queries = run_step_fn(history), None
        try:
            calls = [b for b in parse_output_fn(result) if b['type'] == 'tool-call']
            queries = [b for b in calls if b['name'] == 'query_raw_notebook']
            if not queries or calls != queries: return result, receipts
        except (TypeError, ValueError) as exc:
            if getattr(exc, 'tool_name', None) not in (None, 'query_raw_notebook') or hops_used >= cap: return result, receipts
        history.append({'role': 'assistant', 'content': result.text})
        if queries is None or hops_used >= cap:
            note = '原始记录查询格式无效，请直接依据已有信息作答。' if queries is None else '原始记录查询已达单轮上限，请直接依据已有信息作答。'
            history.append({'role': 'user', 'content': f'<tool_response>\n[{note}]\n</tool_response>'})
            return run_step_fn(history), receipts
        for call in queries[:cap - hops_used]:
            hops_used += 1
            try:
                args = json.loads(call['arguments'])
                if not isinstance(args, dict) or 'mode' not in args or args.keys() - _PARAMS.keys(): raise ValueError('Invalid notebook parameters')
                receipt = notebook.query(workspace_id, before_turn_id=before_turn_id, closure_edges=closure_edges, reference_date=reference_date, echo_absent_terms=echo_absent_terms, **args)
            except (TypeError, ValueError, KeyError) as exc:
                history.append({'role': 'user', 'content': f'<tool_response>\n[查询参数无效：{exc}]\n</tool_response>'})
            else:
                receipts.append(receipt)
                history.append({'role': 'user', 'content': f'<tool_response>\n{receipt.formatted_obs}\n</tool_response>'})
