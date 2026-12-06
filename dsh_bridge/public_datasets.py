"""Read Enterprise Conflict-Resolution Knowledge-Base corpora (MemoryAgentBench) without modifying source files."""

from __future__ import annotations

from itertools import chain, islice
import json
from pathlib import Path
import re
from typing import Any, NamedTuple, NotRequired, Sequence, TypedDict

from rolling.sandbox_suites import assert_no_dim2_leakage, build_rolling_suites

SUPPORTED_BENCHMARKS = ('memory_agent_bench',)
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


def _list(value: Any) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError('Expected a list')
    return value


def _rows(path: Path) -> list[dict[str, Any]]:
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


def _chunks(parts, date: str | None = None):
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


def _question(qid: Any, kind: Any, text: str, answers: list[str], date: str = '',
              abstention: bool = False, options: dict[str, str] | None = None,
              letter: str = '', **extra: Any) -> PublicQuestion:
    if not isinstance(text, str) or not text.strip() or not answers:
        raise ValueError('Expected question text and at least one answer')
    return dict(qid=str(qid), qtype=str(kind), question=text, question_date=str(date or ''),
                answers=answers, abstention=abstention, mcq_options=options, correct_letter=letter, **extra)


def _examples(bench: str, path: Path, selected: set[str] | None):
    for index, row in enumerate(_rows(path)):
        source = str(row['metadata'].get('source') or 'mab')
        cid = str(row.get('corpus_id') or f'{source}:{index}')
        if selected is not None and selected.isdisjoint((cid, source)):
            continue
        pairs = zip(_list(row['questions']), _list(row['answers']), strict=True)
        questions = tuple(_question(i, source, q, list(map(str, a if isinstance(a, list) else [a])))
                          for i, (q, a) in enumerate(pairs))
        chunks = _chunks(('', line, '') for line in row['context'].splitlines(keepends=True))
        yield PublicCorpus(bench, cid, tuple(chunks), questions)


def load_public_corpora(bench: str, data_path: Path, *, subset_ids: Sequence[str] | None = None,
                        limit_corpora: int | None = None) -> list[PublicCorpus]:
    if bench not in SUPPORTED_BENCHMARKS or (limit_corpora is not None and limit_corpora < 1):
        raise ValueError('Unknown benchmark or nonpositive corpus limit')
    data_path.stat()
    build_rolling_suites()
    selected, corpora = None if subset_ids is None else set(subset_ids), []
    examples = _examples(bench, data_path, selected)
    try:
        for corpus in islice(examples, limit_corpora):
            answers = ((q['question'], q['question_date'], q.get('adversarial_answer', ''),
                        *q['answers'], *(q['mcq_options'] or {}).values()) for q in corpus.questions)
            for text in chain(chain.from_iterable(corpus.chunks), chain.from_iterable(answers)):
                assert_no_dim2_leakage(text)
            corpora.append(corpus)
    except (AttributeError, KeyError, TypeError, SyntaxError, ValueError, OSError, ImportError, NotImplementedError) as exc:
        raise ValueError(f'Invalid {bench} dataset: {exc}') from exc
    return corpora
