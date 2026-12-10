"""Read public memory benchmark datasets without modifying their source files."""

import ast
import csv
from hashlib import sha256
from itertools import chain, groupby, islice
import json
from pathlib import Path
import random
import re
from typing import Any, NamedTuple, NotRequired, Sequence, TypedDict

from rolling.sandbox_suites import assert_no_dim2_leakage, build_rolling_suites

SUPPORTED_BENCHMARKS = ('longmemeval_s', 'memory_agent_bench', 'personamem_v2', 'locomo')
_CHUNK_LIMIT = 11500

class PublicQuestion(TypedDict):
    qid: str
    qtype: str
    question: str
    question_date: str
    answers: list[str]
    abstention: bool
    mcq_options: dict[str, str] | None
    correct_letter: str
    adversarial_answer: NotRequired[str]

class PublicCorpus(NamedTuple):
    bench: str
    corpus_id: str
    chunks: tuple[tuple[str, str], ...]
    questions: tuple[PublicQuestion, ...]
    messages: tuple[dict[str, Any], ...] = ()

def _list(value):
    if not isinstance(value, list):
        raise ValueError('Expected a list')
    return value

def _rows(path):
    if path.suffix == '.json':
        return _list(json.loads(path.read_text(encoding='utf-8')))
    if path.suffix == '.jsonl':
        with path.open(encoding='utf-8') as stream:
            return [json.loads(line) for line in stream if line.strip()]
    if path.is_dir() or path.suffix == '.parquet':
        from pyarrow.parquet import read_table
        files = sorted(path.rglob('*.parquet')) if path.is_dir() else [path]
        return read_table(list(map(str, files))).to_pylist()
    raise ValueError(f'Unsupported dataset format: {path}')

def _chunks(parts, date=None):
    chunk = header = f'[{date}]\n' if date is not None else ''
    for prefix, body, stamp in parts:
        if len(chunk) + len(prefix) + len(body) > _CHUNK_LIMIT and chunk != header:
            yield date or '', chunk.removesuffix('\n')
            chunk = header
        if len(header) + len(prefix) + len(body) <= _CHUNK_LIMIT:
            chunk += prefix + body
            continue
        continuation = f'[{stamp}] {prefix}' if prefix else ''
        room = _CHUNK_LIMIT - len(continuation)
        if room < 1:
            raise ValueError('Message header exceeds chunk capacity')
        while len(body) > room:
            boundary = list(re.finditer(r'\n|[.!?](?=\s)|[。！？]', body[:room]))
            cut = boundary[-1].end() if boundary else body.rfind(' ', 0, room) + 1 or room
            yield stamp, continuation + body[:cut].removesuffix('\n')
            body = body[cut:]
        yield stamp, continuation + body.removesuffix('\n')
    if chunk != header:
        yield date or '', chunk.removesuffix('\n')

def _messages(cid, turns, date='', start=1):
    for index, turn in enumerate(_list(turns), start):
        speaker = turn['speaker'] if 'speaker' in turn else turn['role']
        msg_id = str(turn.get('msg_id') or turn.get('dia_id') or f'{cid}:{index}')
        message = dict(msg_id=msg_id, turn_id=index, speaker_ref=speaker, role=turn.get('role') or 'participant',
                       source_kind='text', timestamp=str(turn.get('timestamp') or date), raw_text=turn.get('text', turn.get('content')))
        yield message
        if caption := turn.get('blip_caption'):
            yield dict(message, msg_id=f'{msg_id}:caption', source_kind='image_caption', raw_text=caption)

def _transcript(messages):
    for _, group in groupby(messages, key=lambda msg: msg['turn_id']):
        first, *captions = group
        body = first['raw_text'] + ''.join(f" [shared image: {msg['raw_text']}]" for msg in captions)
        yield f"{first['speaker_ref']}: ", body + '\n', first['timestamp']

def _question(qid, kind, text, answers, date='', abstention=False, options=None, letter='', **extra) -> PublicQuestion:
    if not isinstance(text, str) or not text.strip() or not answers:
        raise ValueError('Expected question text and at least one answer')
    return dict(qid=str(qid), qtype=str(kind), question=text, question_date=str(date or ''),
                answers=answers, abstention=abstention, mcq_options=options, correct_letter=letter, **extra)

def _persona(path, selected):
    history = None
    if path.is_dir():
        table = path / ('benchmark.csv' if (path / 'benchmark.csv').is_file() else 'benchmark/text/benchmark.csv')
        history = path / ('chat_history_128k' if (path / 'chat_history_128k').is_dir() else 'data/chat_history_128k')
        with table.open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
    else:
        rows = _rows(path)
    personas = {}
    for index, row in enumerate(rows):
        pid = str(row['persona_id'])
        cid = f'persona_{pid}'
        if selected is not None and selected.isdisjoint((pid, cid)):
            continue
        if cid not in personas:
            if history is None:
                turns = row['chat_history']
            else:
                name = Path(row.get('chat_history_128k_link') or f'chat_history_{pid}.json').name
                turns = json.loads((history / name).read_text(encoding='utf-8'))['chat_history']
            personas[cid] = tuple(_messages(cid, turns)), []
        _, questions = personas[cid]
        for query in _list(row.get('questions', [row])):
            qid = str(query.get('qid') or query.get('question_id') or f'{index}:{len(questions)}')
            text = query['user_query']
            if text.lstrip().startswith('{'):
                try:
                    text = json.loads(text)['content']
                except json.JSONDecodeError:
                    text = ast.literal_eval(text)['content']
            correct, wrong = query['correct_answer'], query['incorrect_answers']
            choices = [correct, *_list(json.loads(wrong) if isinstance(wrong, str) else wrong)]
            if len(choices) != 4 or not all(isinstance(option, str) for option in choices):
                raise ValueError('Expected four text options')
            order = list(range(4))
            random.Random(sha256(f'{pid}:{qid}'.encode()).digest()).shuffle(order)
            options = dict(zip('ABCD', (choices[i] for i in order)))
            questions.append(_question(qid, query.get('question_type') or 'mcq', text, [correct],
                                       options=options, letter='ABCD'[order.index(0)]))
    yield from (PublicCorpus('personamem_v2', cid, tuple(_chunks(_transcript(messages))), tuple(questions), messages)
                for cid, (messages, questions) in personas.items())

def _examples(bench, path, selected):
    for index, row in enumerate(_rows(path)):
        if bench == 'memory_agent_bench':
            source = str(row['metadata'].get('source') or 'mab')
            cid = str(row.get('corpus_id') or f'{source}:{index}')
            if selected is not None and selected.isdisjoint((cid, source)):
                continue
            pairs = zip(_list(row['questions']), _list(row['answers']), strict=True)
            questions = tuple(_question(i, source, q, list(map(str, a if isinstance(a, list) else [a])))
                              for i, (q, a) in enumerate(pairs))
            chunks = _chunks(('', line, '') for line in row['context'].splitlines(keepends=True))
            yield PublicCorpus(bench, cid, tuple(chunks), questions)
            continue
        cid = str(row['question_id' if bench == 'longmemeval_s' else 'sample_id'])
        if selected is not None and cid not in selected:
            continue
        if bench == 'longmemeval_s':
            sessions = zip(_list(row['haystack_dates']), _list(row['haystack_sessions']), strict=True)
            questions = [_question(cid, row.get('question_type') or 'general', row['question'],
                                   [str(row['answer'])], row.get('question_date'), cid.endswith('_abs'))]
        else:
            conv = row['conversation']
            keys = sorted((k for k in conv if re.fullmatch(r'session_\d+', k)), key=lambda k: int(k[8:]))
            sessions = ((conv[f'{key}_date_time'], conv[key]) for key in keys)
            questions = [_question(i, 'cat5_adversarial' if cat == 5 else f'cat{cat}', q['question'],
                                   ['Not mentioned in the conversation' if cat == 5 else str(q['answer'])],
                                   abstention=cat == 5, adversarial_answer=str(q.get('adversarial_answer') or ''))
                         for i, q in enumerate(_list(row['qa'])) for cat in (int(q['category']),)]
        chunks, messages, turn_id = [], [], 0
        for date, turns in sessions:
            stamp = str(date or '')
            native = tuple(_messages(cid, turns, stamp, turn_id + 1))
            turn_id += len(turns)
            messages.extend(native)
            chunks.extend(_chunks(_transcript(native), stamp) if native else ((stamp, f'[{stamp}]'),))
        yield PublicCorpus(bench, cid, tuple(chunks), tuple(questions), tuple(messages))

def load_public_corpora(bench: str, data_path: Path, *, subset_ids: Sequence[str] | None = None,
                       limit_corpora: int | None = None) -> list[PublicCorpus]:
    if bench not in SUPPORTED_BENCHMARKS or (limit_corpora is not None and limit_corpora < 1):
        raise ValueError('Unknown benchmark or nonpositive corpus limit')
    data_path.stat()
    build_rolling_suites()
    selected, corpora = None if subset_ids is None else set(subset_ids), []
    examples = _persona(data_path, selected) if bench == 'personamem_v2' else _examples(bench, data_path, selected)
    try:
        for corpus in islice(examples, limit_corpora):
            native = (text for msg in corpus.messages for text in msg.values() if isinstance(text, str))
            answers = ((q['question'], q['question_date'], q.get('adversarial_answer', ''),
                        *q['answers'], *(q['mcq_options'] or {}).values()) for q in corpus.questions)
            for text in chain(chain.from_iterable(corpus.chunks), native, chain.from_iterable(answers)):
                assert_no_dim2_leakage(text)
            corpora.append(corpus)
    except (AttributeError, KeyError, TypeError, SyntaxError, ValueError, OSError, ImportError, NotImplementedError, csv.Error) as exc:
        raise ValueError(f'Invalid {bench} dataset: {exc}') from exc
    return corpora
