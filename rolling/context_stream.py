"""Append-only context slots from clean RawTail || NewChunk forwards, with exact source spans."""

from dataclasses import dataclass, field
import inspect
import json
import re

import torch

from .hyper_bridge import ROLE_SUBJECTS, SlotMeta, SlotRecord, _SCENE_SPK_LINE_RE, extract_interrogative_clauses
from .state_engine import check_material

_ISO_DATE_PFX = re.compile(r'^\d{4}[-/]\d{2}[-/]\d{2}')


def _session_key(ts: str) -> str:
    s = str(ts or '').strip()
    return s[:10] if _ISO_DATE_PFX.match(s) else s


@dataclass
class ContextSlotPool:
    slots: list[SlotRecord] = field(default_factory=list)
    seen_turns: int = 0
    compiled_tokens: int = 0
    raw_tail_ids: tuple[int, ...] = ()
    pending_messages: list[dict] = field(default_factory=list)
    last_session_ts: str = ''
    last_speaker_ref: str = ''


@dataclass(frozen=True)
class ContextCompileReceipt:
    compiled_slot_ids: tuple[str, ...]
    compiled_tokens: int
    near_window_tokens: int
    source_spans: tuple[tuple[str, tuple[tuple[str, int, int, int], ...]], ...]


@torch.no_grad()
def ingest_context_turns(turns, clean_adapter, pool: ContextSlotPool, near_budget_tokens: int, encode_fn, *,
                          chunk_tokens: int = 256, tail_overlap_tokens: int = 128, tap_layers=(8, 17, 26),
                          message_aligned: bool = False, session_aligned: bool = False,
                          speaker_aligned: bool = False, group_named_speakers: bool = False):
    """Consume cumulative completed turns; return (pool, near_turns, receipt).

    The tokenizer must expose exact offset_mapping. encode_fn takes (tap_hiddens, SlotMeta).
    Each receipt span is (source_msg_id, turn_id, char_start, char_end), excluding RawTail.
    message_aligned=True bounds slots by (timestamp, source column, speaker_ref);
    session_aligned=True bounds slots and tail overlap by session timestamp.
    """
    if near_budget_tokens < 0 or chunk_tokens < 1 or tail_overlap_tokens < 0:
        raise ValueError('Near/tail budgets must be nonnegative and chunk_tokens positive')
    if len(turns) < pool.seen_turns:
        raise ValueError('Context ingestion requires append-only cumulative turns')
    for turn in turns:
        if turn.get('dim_tag', 1) == 2:
            raise RuntimeError('Dimension 2 turns are excluded from context compilation')
        check_material(dict(turn))
    tokenizer = clean_adapter.tokenizer
    messages = list(pool.pending_messages)
    for turn in turns[pool.seen_turns:]:
        columns = ('content',) if 'content' in turn else ('user_text', 'assistant_text')
        for column in columns:
            raw_text = turn.get(column, '')
            if not raw_text:
                continue
            ts = str(turn.get('timestamp') or '').strip()
            raw_spk = str(turn.get('speaker_ref') or '').strip()
            spk = 'assistant' if column == 'assistant_text' and raw_spk else raw_spk
            prefix, stripped = '', str(raw_text).lstrip()
            already_tagged = (
                (bool(ts) and stripped.startswith(f'[{ts}]'))
                or (bool(spk) and not ts and stripped.startswith(f'{spk}:'))
                or (stripped.startswith('[') and not stripped.startswith('[shared image:'))
            )
            if (ts or spk) and not already_tagged:
                prefix = f'[{ts}] {spk}: ' if ts and spk else f'[{ts}] ' if ts else f'{spk}: '
            text = prefix + str(raw_text)
            encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            ids, offsets = encoded['input_ids'], encoded['offset_mapping']
            if len(ids) != len(offsets) or any(a < 0 or a >= b or b > len(text) for a, b in offsets):
                raise ValueError('Context tokens require exact nonempty character offsets')
            msg = str(turn.get('source_msg_id') or turn.get('msg_id') or f"turn:{turn['turn_id']}")
            if len(columns) > 1:
                msg += ':' + column
            messages.append(dict(turn=dict(turn), text=text, column=column, msg=msg, spk=spk,
                                 ids=list(ids), offsets=list(offsets)))
    tokens = [(message, i) for message in messages for i in range(len(message['ids']))]
    older_count = max(0, len(tokens) - near_budget_tokens)
    taps = tuple(tap_layers)
    new_slots, provenance, pending = [], [], []
    tail = pool.raw_tail_ids[-tail_overlap_tokens:] if tail_overlap_tokens else ()
    last_ts, last_spk = pool.last_session_ts, pool.last_speaker_ref

    def emit_slot(ids, slot_id, spans, texts, seq_ord, subj_id, linked, skey, lead_ctx='', d2l_paired_text=''):
        nonlocal tail
        source = spans[0][0] if len(spans) == 1 else json.dumps([s[0] for s in spans], ensure_ascii=False)
        meta = SlotMeta(slot_id, 'ctx_stream', source, spans[0][1], spans[-1][1],
                        (spans[0][2], spans[-1][3]) if len(spans) == 1 else (0, len('\n'.join(texts))),
                        seq_order=seq_ord, subject_id=subj_id, claim_text='\n'.join(texts),
                        linked_atom_ids=linked, session_key=skey, lead_context_text=lead_ctx,
                        d2l_paired_text=d2l_paired_text)
        if tail_overlap_tokens == 0:
            pending.append((ids, slot_id, tuple(spans), meta))
            return
        forward_ids = torch.tensor([(*tail, *ids)], device=clean_adapter.device, dtype=torch.long)
        output = clean_adapter.model(input_ids=forward_ids, past_key_values=None,
                                     use_cache=False, output_hidden_states=True)
        hiddens = {layer: output.hidden_states[layer + 1][0, len(tail):].detach() for layer in taps}
        new_slots.append(encode_fn(hiddens, meta))
        provenance.append((slot_id, tuple(spans)))
        tail = (*tail, *ids)[-tail_overlap_tokens:]
    named_spks = {m['spk'].strip().casefold() for m, _ in (tokens[:older_count] if group_named_speakers else ())
                  if m['spk'].strip() and m['spk'].strip().casefold() not in ROLE_SUBJECTS}
    cursor = 0
    if len(named_spks) >= 2:
        runs, pos = [], 0
        for message in messages:
            n_tok = min(len(message['ids']), older_count - pos)
            if n_tok <= 0:
                continue
            a, b = message['offsets'][0][0], message['offsets'][n_tok - 1][1]
            skey = _session_key(str(message['turn'].get('timestamp') or '').strip())
            if not runs or runs[-1][0] != skey:
                runs.append((skey, []))
            runs[-1][1].append((message, pos, pos + n_tok, message['ids'][:n_tok],
                                (message['msg'], message['turn']['turn_id'], a, b), message['text'][a:b]))
            pos += n_tok
        spk_budget, b_idx = min(300, chunk_tokens), 0
        for skey, run_slices in runs:
            by_spk: dict[str, list] = {}
            for r_i, sl in enumerate(run_slices):
                prev = run_slices[r_i - 1] if r_i > 0 else None
                lead = ''
                if prev and prev[0]['spk'] != sl[0]['spk'] and ('?' in prev[5] or '？' in prev[5]):
                    utterance = prev[0]['text'][:prev[4][3]].lstrip()
                    match = _SCENE_SPK_LINE_RE.match(utterance)
                    if match:
                        clauses = extract_interrogative_clauses(utterance[match.start(2):])
                        if clauses:
                            lead = utterance[:match.start(2)] + ' '.join(clauses)
                by_spk.setdefault(sl[0]['spk'], []).append((*sl, lead))
            for spk, spk_slices in by_spk.items():
                tail, subj_id, cur, cur_len = (), (spk if spk.casefold() not in ROLE_SUBJECTS else ''), [], 0
                for idx_s, sl in enumerate(spk_slices):
                    cur.append(sl)
                    cur_len += len(sl[3])
                    if idx_s + 1 < len(spk_slices) and cur_len + len(spk_slices[idx_s + 1][3]) <= spk_budget:
                        continue
                    spans = [x[4] for x in cur]
                    linked = tuple(dict.fromkeys(a for x in cur for a in x[0]['turn'].get('linked_atom_ids', ())))
                    lead_lines = list(dict.fromkeys(x[6] for x in cur if x[6]))
                    paired_lines = [line for x in cur for line in (x[6], x[5]) if line]
                    emit_slot([tid for x in cur for tid in x[3]],
                              f'ctx:{pool.compiled_tokens + cur[0][1]}:{pool.compiled_tokens + cur[-1][2]}:{b_idx}',
                              spans, [x[5] for x in cur], cur[-1][0]['turn'].get('seq_order', spans[-1][1]),
                              subj_id, linked, skey, '\n'.join(lead_lines),
                              '\n'.join(paired_lines) if lead_lines else '')
                    b_idx, cur, cur_len = b_idx + 1, [], 0
        cursor, tail, last_ts, last_spk = older_count, (), runs[-1][0], runs[-1][1][-1][0]['spk']
    while cursor < older_count:
        stop = min(cursor + chunk_tokens, older_count)
        first_msg = tokens[cursor][0]
        first_ts = str(first_msg['turn'].get('timestamp') or '').strip()
        first_skey = _session_key(first_ts)
        first_spk = first_msg['spk']
        if (session_aligned and first_skey != last_ts) or (speaker_aligned and first_spk != last_spk):
            tail = ()
        if message_aligned or session_aligned or speaker_aligned:
            raw_first_spk = str(first_msg['turn'].get('speaker_ref') or '').strip()
            for pos in range(cursor + 1, stop):
                msg = tokens[pos][0]
                msg_ts = str(msg['turn'].get('timestamp') or '').strip()
                if message_aligned and (
                    msg_ts != first_ts
                    or msg['column'] != first_msg['column']
                    or str(msg['turn'].get('speaker_ref') or '').strip() != raw_first_spk
                ):
                    stop = pos
                    break
                if session_aligned and _session_key(msg_ts) != first_skey:
                    stop = pos
                    break
                if speaker_aligned and msg['spk'] != first_spk:
                    stop = pos
                    break
        last_ts, last_spk = first_skey, first_spk
        boundaries = []
        for pos in range(cursor, stop):
            message, i = tokens[pos]
            a, b = message['offsets'][i]
            if i + 1 == len(message['ids']) or message['text'][a:b].rstrip().endswith(('。', '！', '？', '.', '!', '?', '\n')):
                boundaries.append(pos + 1)
        if boundaries:
            stop = boundaries[-1]
        chunk = tokens[cursor:stop]
        ids = [message['ids'][i] for message, i in chunk]
        spans, texts = [], []
        for message, i in chunk:
            a, b = message['offsets'][i]
            if spans and spans[-1][0] == message['msg']:
                previous = spans[-1]
                spans[-1] = (*previous[:3], b)
                texts[-1] = message['text'][previous[2]:b]
            else:
                spans.append((message['msg'], message['turn']['turn_id'], a, b))
                texts.append(message['text'][a:b])
        linked = tuple(dict.fromkeys(atom for message, _ in chunk for atom in message['turn'].get('linked_atom_ids', ())))
        spks = {m['spk'] for m, _ in chunk}
        emit_slot(ids, f'ctx:{pool.compiled_tokens + cursor}:{pool.compiled_tokens + stop}',
                  spans, texts, chunk[-1][0]['turn'].get('seq_order', spans[-1][1]),
                  next(iter(spks)) if len(spks) == 1 else '', linked, first_skey)
        cursor = stop
    if pending:
        fwd_fn = getattr(clean_adapter.model, 'forward', clean_adapter.model)
        fwd_fn = getattr(fwd_fn, '_mock_wraps', None) or fwd_fn
        fwd_params = inspect.signature(fwd_fn).parameters.values()
        can_batch = any(p.name == 'attention_mask' or p.kind == inspect.Parameter.VAR_KEYWORD for p in fwd_params)
        pad_id = getattr(tokenizer, 'pad_token_id', None) or 0
        batch_size = 16 if can_batch else 1
        for b_start in range(0, len(pending), batch_size):
            batch = pending[b_start:b_start + batch_size]
            if len(batch) == 1:
                b_ids, slot_id, spans, meta = batch[0]
                forward_ids = torch.tensor([b_ids], device=clean_adapter.device, dtype=torch.long)
                output = clean_adapter.model(input_ids=forward_ids, past_key_values=None,
                                             use_cache=False, output_hidden_states=True)
                hiddens = {layer: output.hidden_states[layer + 1][0].detach() for layer in taps}
                new_slots.append(encode_fn(hiddens, meta))
                provenance.append((slot_id, spans))
            else:
                max_len = max(len(item[0]) for item in batch)
                batch_ids = torch.full((len(batch), max_len), pad_id, device=clean_adapter.device, dtype=torch.long)
                attn_mask = torch.zeros((len(batch), max_len), device=clean_adapter.device, dtype=torch.long)
                for b_idx, (b_ids, _, _, _) in enumerate(batch):
                    batch_ids[b_idx, :len(b_ids)] = torch.tensor(b_ids, device=clean_adapter.device, dtype=torch.long)
                    attn_mask[b_idx, :len(b_ids)] = 1
                output = clean_adapter.model(input_ids=batch_ids, attention_mask=attn_mask,
                                             past_key_values=None, use_cache=False, output_hidden_states=True)
                for b_idx, (b_ids, slot_id, spans, meta) in enumerate(batch):
                    hiddens = {layer: output.hidden_states[layer + 1][b_idx, :len(b_ids)].detach() for layer in taps}
                    new_slots.append(encode_fn(hiddens, meta))
                    provenance.append((slot_id, spans))
    remaining, near = [], []
    for message in messages:
        consumed = min(cursor, len(message['ids']))
        cursor -= consumed
        if consumed == len(message['ids']):
            continue
        ids, offsets = message['ids'][consumed:], message['offsets'][consumed:]
        remaining.append(dict(message, ids=ids, offsets=offsets))
        a, b = offsets[0][0], offsets[-1][1]
        turn = dict(message['turn'])
        for column in ('user_text', 'assistant_text', 'content'):
            if column in turn:
                turn[column] = message['text'][a:b] if column == message['column'] else ''
        near.append(dict(turn, source_msg_id=message['msg'], char_span=(a, b), token_ids=tuple(ids)))
    pool.slots.extend(new_slots)
    pool.seen_turns, pool.pending_messages, pool.raw_tail_ids = len(turns), remaining, tail
    pool.last_session_ts, pool.last_speaker_ref = last_ts, last_spk
    pool.compiled_tokens += older_count
    receipt = ContextCompileReceipt(tuple(slot.meta.slot_id for slot in new_slots), older_count,
                                     len(tokens) - older_count, tuple(provenance))
    return pool, tuple(near), receipt
