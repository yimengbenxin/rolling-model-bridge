"""Run, resume, merge, and grade Enterprise Conflict-Resolution Knowledge-Base benchmarks (MemoryAgentBench-CR)."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from http.client import IncompleteRead
import json
from math import log1p
import os
from pathlib import Path
import re
from statistics import mean
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter, sleep
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from uuid import uuid4

from dsh_bridge.blind_judge import grade_blind_three_votes, trash_path
from dsh_bridge.public_datasets import SUPPORTED_BENCHMARKS, PublicQuestion, load_public_corpora
from rolling.sandbox_suites import assert_no_dim2_leakage, build_rolling_suites

SUPPORTED_ARMS = ('base', 'native', 'bm25', 't4', 'bridge')
BENCHMARKS = SUPPORTED_BENCHMARKS
_SYSTEM = 'Answer the question concisely and directly.'
_TOKEN = re.compile(r'[a-z0-9]+|[\u4e00-\u9fff]')
_ANSWER_TOKEN = re.compile(r'#[a-z0-9]+|(?<![a-z0-9])-\d+(?:\.\d+)?|\d+\.\d+|[a-z0-9]+|[\u4e00-\u9fff]')


class ContextWindowExceeded(RuntimeError):
    pass


def _no_proxy_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _auth_headers(auth_token: str = '') -> dict[str, str]:
    token = (auth_token or '').strip()
    return {'Authorization': f'Bearer {token}'} if token else {}


def _json_response(raw: str) -> dict[str, Any]:
    if raw.strip() in ('', '""'):
        raise ConnectionError('Incomplete SSE/JSON response without terminal result')
    obj = json.loads(raw)
    if obj.get('type') == 'error':
        if obj.get('code') == 'CONTEXT_WINDOW_EXCEEDED':
            raise ContextWindowExceeded(obj['message'])
        raise RuntimeError(f"Server JSON error ({obj.get('code', 'ERROR')}): {obj.get('message', '')}")
    return obj


def _parse_sse_lines(raw_text: str) -> dict[str, Any]:
    text_parts: list[str] = []
    deltas: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    telemetry: dict[str, Any] | None = None
    usage: dict[str, Any] | None = None
    finish_reason: dict[str, Any] | None = None
    events: list[dict[str, Any]] = []
    data_buf: list[str] = []

    def flush() -> None:
        nonlocal telemetry, usage, finish_reason
        if not data_buf:
            return
        payload_str = '\n'.join(data_buf).strip()
        data_buf.clear()
        if not payload_str or payload_str == '[DONE]':
            return
        try:
            evt = json.loads(payload_str)
        except json.JSONDecodeError as exc:
            if finish_reason is None:
                raise ConnectionError('Incomplete SSE/JSON response without terminal result') from exc
            raise
        if not isinstance(evt, dict):
            return
        events.append(evt)
        etype = evt.get('type')
        if etype == 'result':
            for blk in (evt.get('blocks') or ()):
                if not isinstance(blk, dict):
                    continue
                if blk.get('type') == 'text' and isinstance(blk.get('text'), str):
                    text_parts.append(blk['text'])
                elif blk.get('type') == 'tool-call':
                    tool_calls.append(blk)
            if isinstance(evt.get('telemetry'), dict):
                telemetry = evt['telemetry']
            if isinstance(evt.get('usage'), dict):
                usage = evt['usage']
            finish_reason = {'kind': 'tool-calls' if tool_calls else 'stop'}
        elif etype in ('text_delta', 'text-delta'):
            deltas.append(evt.get('text', evt.get('delta', '')))
        elif etype == 'error':
            if evt.get('code') == 'CONTEXT_WINDOW_EXCEEDED':
                raise ContextWindowExceeded(evt['message'])
            raise RuntimeError(f"Server SSE error ({evt.get('code', 'ERROR')}): {evt.get('message', '')}")

    for raw_line in raw_text.splitlines():
        line = raw_line.rstrip('\r')
        if line == '':
            flush()
        elif line.startswith('data:'):
            data_buf.append(line[5:].lstrip())
    flush()
    if finish_reason is None:
        raise ConnectionError('Incomplete SSE/JSON response without terminal result')
    return {
        'text': ''.join(text_parts or deltas),
        'tool_calls': tool_calls,
        'telemetry': telemetry,
        'usage': usage,
        'finish_reason': finish_reason,
        'events_count': len(events),
    }


def _read_http(req, timeout_s: float, parse, *, retryable: bool):
    opener = _no_proxy_opener()
    last_attempt = 4 if retryable else 0
    for attempt in range(last_attempt + 1):
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                return parse((resp.headers.get('Content-Type') or '').lower(),
                             resp.read().decode('utf-8', errors='replace'))
        except urllib.error.HTTPError as exc:
            if exc.code == 400 and 'application/json' in exc.headers.get('Content-Type', ''):
                error = json.loads(exc.read())
                if error.get('code') == 'CONTEXT_WINDOW_EXCEEDED':
                    raise ContextWindowExceeded(error['message']) from exc
            if exc.code not in (408, 429, 500, 502, 503, 504, 520, 522, 524, 530) or attempt == last_attempt:
                raise
        except (urllib.error.URLError, ConnectionError, TimeoutError, IncompleteRead):
            if attempt == last_attempt:
                raise
        sleep(min(12, 2 ** attempt))


def http_post_stream_or_json(
    url: str,
    payload: dict[str, Any],
    *,
    auth_token: str = '',
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    body_bytes = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    headers = {
        'Content-Type': 'application/json',
        'Accept': 'text/event-stream, application/json',
        **_auth_headers(auth_token),
    }
    req = urllib.request.Request(url, data=body_bytes, method='POST', headers=headers)
    t0 = perf_counter()

    def parse(content_type: str, raw_text: str):
        if ('text/event-stream' in content_type or raw_text.lstrip().startswith(('data:', ':'))
                or '\ndata:' in raw_text):
            return _parse_sse_lines(raw_text)
        obj = _json_response(raw_text)
        text = str(obj.get('text') or obj.get('answer') or obj.get('output_text') or '')
        return {
            'text': text,
            'tool_calls': obj.get('tool_calls') or [],
            'telemetry': obj.get('telemetry') if isinstance(obj.get('telemetry'), dict) else None,
            'usage': obj.get('usage') if isinstance(obj.get('usage'), dict) else None,
            'finish_reason': obj.get('finish_reason'),
            'raw_json': obj,
            'events_count': 1,
        }

    path = urlsplit(url).path
    turns = payload.get('bridge_delta_turns', ())
    retryable = path == '/v1/bridge/probe' or (
        path == '/v1/bridge/ingest' and bool(turns) and all(turn.get('msg_id') for turn in turns)
    )
    parsed = _read_http(req, timeout_s, parse, retryable=retryable)
    parsed['wire_request_bytes'] = len(body_bytes)
    parsed['client_wall_ms'] = round((perf_counter() - t0) * 1000.0, 2)
    return parsed


def bm25_select(texts: Sequence[str], query: str, *, top_k: int = 8, ranked: bool = False) -> list[str]:
    if top_k < 1:
        raise ValueError('top_k must be positive')
    if not texts or (len(texts) <= top_k and not ranked):
        return list(texts)
    counts = [Counter(_TOKEN.findall(text.lower())) for text in texts]
    terms = sorted(set(_TOKEN.findall(query.lower())))
    lengths = [sum(count.values()) for count in counts]
    average = mean(lengths) or 1.0
    weights = {}
    for term in terms:
        df = sum(term in count for count in counts)
        weights[term] = log1p((len(counts) - df + 0.5) / (df + 0.5))
    scores = []
    for count, length in zip(counts, lengths, strict=True):
        norm = 1.2 * (0.25 + 0.75 * length / average)
        scores.append(sum(weights[term] * count[term] * 2.2 / (count[term] + norm)
                          for term in terms if count[term]))
    chosen = sorted(range(len(texts)), key=scores.__getitem__, reverse=True)[:top_k]
    return [texts[index] for index in (chosen if ranked else sorted(chosen))]


def _normalize(text: str) -> str:
    text = re.sub(r'(?<=[a-z])-(?=[a-z])', '', text.lower())
    return ' '.join(token for token in _ANSWER_TOKEN.findall(text) if token not in ('a', 'an', 'the'))


def score_deterministic(bench: str, question: Mapping[str, Any], prediction: str) -> dict[str, Any]:
    if bench not in BENCHMARKS:
        raise ValueError(f'Unknown benchmark: {bench}')
    answers = question['answers']
    kind = question['qtype']
    markers = r'answer:|label:' if kind.startswith('icl_') else r'answer:'
    candidates = {_normalize(prediction), _normalize(re.split(markers, prediction, flags=re.I)[-1])}
    gold = [_normalize(answer) for answer in answers]
    if kind.startswith(('factconsolidation_', 'eventqa_', 'ruler_')):
        matched = any(f' {answer} ' in f' {candidate} ' for answer in gold if answer for candidate in candidates)
    else:
        matched = any(answer in candidates for answer in gold if answer)
    return {'score': float(matched)}


def _question_prompt(question: Mapping[str, Any]) -> str:
    date_s = question['question_date']
    return (f'Current Date: {date_s}\n' if date_s else '') + question['question']


def _atomic_write(path: Path, lines):
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.writelines(lines)
            stream.close()
            temporary.replace(path)
        except BaseException:
            stream.close()
            trash_path(temporary)
            raise


def _write_json(path: Path, value: Any) -> None:
    _atomic_write(path, [json.dumps(value, ensure_ascii=False, indent=2) + '\n'])


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def _prediction_lines(rows):
    return (json.dumps(row, ensure_ascii=False) + '\n' for row in rows)


def _prediction_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _prediction_key(row: Mapping[str, Any]) -> tuple[Any, Any, Any]:
    return row['arm'], row['corpus_id'], row['qid']


def _summarize(metadata: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], arms: Sequence[str]) -> dict[str, Any]:
    results: dict[str, dict[tuple[Any, Any], Mapping[str, Any]]] = {arm: {} for arm in arms}
    for row in rows:
        results.setdefault(row['arm'], {})[(row['corpus_id'], row['qid'])] = row
    metrics = {}
    for arm, items in results.items():
        by_qtype = defaultdict(list)
        for row in items.values():
            by_qtype[row['qtype']].append(row['score'])
        tokens = sum(row['query_input_tokens'] for row in items.values())
        corpus_ids = {corpus_id for corpus_id, _ in items}
        ingest = metadata['ingest_ms_by_corpus']
        metrics[arm] = dict(
            overall_score=mean(row['score'] for row in items.values()) if items else None,
            by_qtype={kind: mean(scores) for kind, scores in by_qtype.items()},
            item_count=len(items), mean_query_input_tokens=tokens / len(items) if items else None,
            total_query_input_tokens=tokens,
            total_ingest_ms=sum(ingest.get(cid, 0.0) for cid in corpus_ids) if arm in {'bridge', 't4'} else 0.0,
        )
        if arm == 't4':
            by_mode = defaultdict(list)
            for row in items.values():
                by_mode[row.get('t4_mode', 'unknown')].append(row['score'])
            metrics[arm]['by_t4_mode'] = {mode: dict(item_count=len(scores), overall_score=mean(scores))
                                          for mode, scores in by_mode.items()}
        for reference, metric in (('base', 'net_benefit_vs_base'), ('native', 'net_value_vs_native'),
                                  ('t4', 'bridge_minus_t4')):
            if reference == 't4' and arm != 'bridge':
                continue
            observed = results.get(reference, {})
            common = items.keys() & observed.keys()
            if reference == 't4':
                if common:
                    metrics[arm]['bridge_minus_t4_all'] = mean(
                        items[key]['score'] - observed[key]['score'] for key in common
                    )
                common = {key for key in common if observed[key].get('t4_mode') == 'full'}
                metrics[arm]['t4_full_paired_count'] = len(common)
            if common:
                metrics[arm][metric] = mean(items[key]['score'] - observed[key]['score'] for key in common)
    return dict(metadata, arms=metrics, t4_full_paired_count=metrics.get('bridge', {}).get('t4_full_paired_count', 0))


def _parse_subset_ids(raw: Any) -> list[str]:
    if isinstance(raw, dict):
        for key in ('questions', 'subset_ids', 'ids'):
            if isinstance(raw.get(key), list):
                raw = raw[key]
                break
    if not isinstance(raw, list):
        raise ValueError('Expected a JSON list or official subset dict of IDs')
    parsed: list[str] = []
    for item in raw:
        if isinstance(item, dict):
            val = next((item.get(k) for k in ('question_id', 'sample_id', 'corpus_id', 'id')
                        if item.get(k) not in (None, '')), None)
            if val is None:
                raise ValueError('Subset entry dict missing ID field')
            parsed.append(str(val))
        else:
            parsed.append(str(item))
    return parsed


def run_public_benchmark(*, bench: str, data_path: Path | None = None, server_url: str, out_dir: Path,
                         arms: Sequence[str] = SUPPORTED_ARMS, auth_token: str = '',
                         subset_ids_path: Path | None = None, limit_corpora: int | None = None,
                         shard_index: int = 0, num_shards: int = 1, max_tokens: int = 256,
                         max_context_chars: int = 800000, t4_char_budget: int = 120000,
                         timeout_s: float = 600.0, ingest_batch_size: int = 8) -> dict[str, Any]:
    if not arms or set(arms) - set(SUPPORTED_ARMS) or len(set(arms)) != len(arms):
        raise ValueError('Expected a nonempty set of supported arms')
    if not 0 <= shard_index < num_shards or min(max_tokens, max_context_chars, t4_char_budget, ingest_batch_size) < 1:
        raise ValueError('Invalid shard index, shard count, or token/context/ingest budget')
    if data_path is None:
        raise ValueError('A public dataset path is required')
    subset = _parse_subset_ids(_read_json(subset_ids_path)) if subset_ids_path is not None else None
    corpora = load_public_corpora(bench, data_path, subset_ids=subset, limit_corpora=limit_corpora)
    if len({corpus.corpus_id for corpus in corpora}) != len(corpora) or any(
        len({q['qid'] for q in corpus.questions}) != len(corpus.questions) for corpus in corpora
    ):
        raise ValueError('Duplicate corpus or question ID')
    fingerprint = sha256()
    for line in _prediction_lines(corpora):
        fingerprint.update(line.encode('utf-8'))
    metadata = dict(bench=bench, data_sha256=fingerprint.hexdigest(), run=dict(
        arms=list(arms), shard_index=shard_index, num_shards=num_shards, max_tokens=max_tokens,
        max_context_chars=max_context_chars, t4_char_budget=t4_char_budget))
    corpora = corpora[shard_index::num_shards]
    metadata['coverage'] = [[corpus.corpus_id, q['qid']] for corpus in corpora for q in corpus.questions]
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f'{bench}_summary.json'
    predictions_path = out_dir / f'{bench}_predictions.jsonl'
    if summary_path.exists():
        saved = _read_json(summary_path)
        if any(saved.get(key) != value for key, value in metadata.items()):
            raise ValueError('Checkpoint belongs to a different dataset or run configuration')
    else:
        if predictions_path.exists():
            raise FileNotFoundError(summary_path)
        saved = dict(metadata, ingest_ms_by_corpus={}, run_id=uuid4().hex)
        saved = _summarize(saved, [], arms)
        _write_json(summary_path, saved)
    ingest = saved['ingest_ms_by_corpus']
    metadata['ingest_ms_by_corpus'] = ingest
    metadata['run_id'] = saved['run_id']
    rows = _prediction_rows(predictions_path) if predictions_path.exists() else []
    completed = {_prediction_key(row) for row in rows}
    lines = list(_prediction_lines(rows))

    def post(route: str, payload: dict[str, Any]):
        return http_post_stream_or_json(f'{server_url.rstrip("/")}/v1/{route}', payload,
                                        auth_token=auth_token, timeout_s=timeout_s)

    for corpus in corpora:
        pending_by_arm = {
            arm: [q for q in corpus.questions if (arm, corpus.corpus_id, q['qid']) not in completed]
            for arm in arms
        }
        pending_arms = {arm for arm, qs in pending_by_arm.items() if qs}
        if not pending_arms:
            continue
        session_id = f"pub-{bench}-{corpus.corpus_id}-{saved['run_id']}"
        texts = [text for _, text in corpus.chunks]
        native = '\n'.join(texts)[-max_context_chars:] if 'native' in pending_arms else ''
        active: list[str] = []
        if pending_arms & {'bridge', 't4'}:
            run_ingest_ms = 0.0
            turns = [
                dict(turn_id=i, msg_id=f'{session_id}:{i}', timestamp=ts, user_text=text,
                     assistant_text='', tool_outcomes=[])
                for i, (ts, text) in enumerate(corpus.chunks, 1)
            ]
            for start in range(0, max(1, len(turns)), ingest_batch_size):
                receipt = post('bridge/ingest', dict(
                    session_id=session_id, workspace_id=session_id, system=_SYSTEM,
                    prior_turn_history_chars=0, bridge_delta_turns=turns[start:start + ingest_batch_size],
                ))['raw_json']
                active = receipt['addressable_rendered'] if 'addressable_rendered' in receipt else receipt['active_rendered']
                run_ingest_ms += receipt['structurer_ms'] + receipt['bridge_compile_ms']
            if corpus.corpus_id not in ingest or run_ingest_ms > ingest[corpus.corpus_id]:
                ingest[corpus.corpus_id] = run_ingest_ms
                _write_json(summary_path, saved)
        t4_full = '\n'.join(active) if 't4' in pending_arms else ''
        for arm in arms:
            for q in pending_by_arm[arm]:
                prompt = _question_prompt(q)
                assert_no_dim2_leakage(prompt)
                extra: dict[str, Any] = {}
                if arm == 'bridge':
                    response = post('bridge/probe', dict(
                        session_id=session_id, system=_SYSTEM, max_tokens=max_tokens,
                        prompt=prompt, prior_turn_history_chars=0,
                    ))
                    raw = response['raw_json']
                    history = raw.get('prior_turn_history_chars')
                    if isinstance(history, bool) or history != 0:
                        raise RuntimeError('Bridge probe did not report zero prior_turn_history_chars')
                else:
                    arm_payload = dict(session_id=f'{session_id}:{arm}', system=_SYSTEM, max_tokens=max_tokens)
                    prefix = native if arm == 'native' else t4_full if arm == 't4' else ''
                    if prefix:
                        arm_payload['messages'] = [
                            {'role': 'user', 'content': prefix},
                            {'role': 'assistant', 'content': 'Recorded.'},
                            {'role': 'user', 'content': prompt},
                        ]
                    else:
                        context = '\n'.join(bm25_select(texts, q['question'], top_k=8)) if arm == 'bm25' else ''
                        content = f'{context}\n\n{prompt}' if context else prompt
                        arm_payload['messages'] = [{'role': 'user', 'content': content}]
                    if arm == 't4':
                        extra['t4_mode'] = 'full'
                        try:
                            response = (post('standard/stream', arm_payload)
                                        if len(t4_full) <= max_context_chars else None)
                        except ContextWindowExceeded:
                            response = None
                        if response is None:
                            selected = bm25_select(active, q['question'], top_k=24, ranked=True)
                            context = '\n'.join(selected)[:min(t4_char_budget, max_context_chars)]
                            arm_payload['messages'] = [{'role': 'user', 'content': f'{context}\n\n{prompt}'}]
                            response = post('standard/stream', arm_payload)
                            extra['t4_mode'] = 'retrieved'
                    else:
                        response = post('standard/stream', arm_payload)
                answer = response['text']
                if not answer.strip():
                    raise ConnectionError('Benchmark response contained no answer text')
                assert_no_dim2_leakage(answer)
                row = dict(
                    q, arm=arm, corpus_id=corpus.corpus_id, prediction=answer,
                    query_input_tokens=response['telemetry']['input_tokens'], **extra,
                    **score_deterministic(bench, q, answer),
                )
                rows.append(row)
                lines.extend(_prediction_lines([row]))
                _atomic_write(predictions_path, lines)
    if predictions_path.exists() and len(completed) == len(rows) == sum(
        metrics['item_count'] for metrics in saved['arms'].values()
    ):
        return saved
    if not predictions_path.exists():
        _atomic_write(predictions_path, [])
    summary = _summarize(metadata, rows, arms)
    _write_json(summary_path, summary)
    return summary


def merge_public_shards(shard_dirs: Sequence[Path], out_dir: Path, *, bench: str) -> dict[str, Any]:
    if not shard_dirs:
        raise FileNotFoundError('No benchmark shard directories supplied')
    if bench not in BENCHMARKS or len(shard_dirs) < 2:
        raise ValueError('Expected a supported benchmark and at least two shard directories')
    summary_name = f'{bench}_summary.json'
    prediction_name = f'{bench}_predictions.jsonl'
    summaries = [_read_json(directory / summary_name) for directory in shard_dirs]
    fingerprint = summaries[0]['data_sha256']
    run = {key: value for key, value in summaries[0]['run'].items() if key != 'shard_index'}
    arms = run['arms']
    if len(summaries) != run['num_shards'] or {s['run']['shard_index'] for s in summaries} != set(range(run['num_shards'])):
        raise ValueError('Duplicate or missing shard indices')
    combined, covered, ingest = [], set(), {}
    for directory, summary in zip(shard_dirs, summaries, strict=True):
        if summary['bench'] != bench or not fingerprint or summary['data_sha256'] != fingerprint:
            raise ValueError('Shard benchmark or data_sha256 mismatch')
        if {key: value for key, value in summary['run'].items() if key != 'shard_index'} != run:
            raise ValueError('Shard run configuration mismatch')
        if 'coverage' not in summary:
            raise ValueError('Shard is missing its expected coverage manifest')
        coverage = {tuple(key) for key in summary['coverage']}
        expected = {(arm, *key) for arm in arms for key in coverage}
        rows = _prediction_rows(directory / prediction_name)
        if covered & coverage or len(rows) != len(expected) or {_prediction_key(row) for row in rows} != expected:
            raise ValueError('Duplicate, missing, or unexpected shard predictions')
        covered.update(coverage)
        ingest.update(summary['ingest_ms_by_corpus'])
        combined.extend(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write(out_dir / prediction_name, _prediction_lines(combined))
    summary = _summarize(dict(bench=bench, data_sha256=fingerprint, run=run, ingest_ms_by_corpus=ingest), combined, arms)
    _write_json(out_dir / summary_name, summary)
    return summary


def grade_public_with_blind_judge(summary_or_dir: Path, *, out_dir: Path | None = None) -> dict[str, Any]:
    summary_path = summary_or_dir
    if summary_or_dir.is_dir():
        paths = [path for bench in BENCHMARKS
                 if (path := summary_or_dir / f'{bench}_summary.json').is_file()]
        if not paths:
            raise FileNotFoundError(f'No public benchmark summary in {summary_or_dir}')
        if len(paths) != 1:
            raise ValueError('Specify the summary file when a directory has multiple summaries')
        summary_path = paths[0]
    summary = _read_json(summary_path)
    bench = summary['bench']
    if bench not in BENCHMARKS:
        raise ValueError(f'Unknown benchmark: {bench}')
    rows = _prediction_rows(summary_path.with_name(f'{bench}_predictions.jsonl'))
    if not rows:
        raise ValueError('No public benchmark predictions to grade')
    build_rolling_suites()
    items, candidate_arms = [], {}
    grades = defaultdict(list)
    for index, row in enumerate(rows):
        candidate = f'candidate-{index}'
        question = _question_prompt(row)
        required, *alternatives = row['answers']
        errors: list[str] = []
        if row['abstention']:
            required, alternatives = 'State that the available information does not answer the question.', []
            errors = ['Assert an unsupported answer to the question.']
        for text in (question, row['prediction'], required, *alternatives):
            assert_no_dim2_leakage(text)
        candidate_arms[candidate] = row
        items.append(dict(id=candidate, q=question, answer=row['prediction'], required=[required],
                          alternatives=[alternatives], errors=errors))
    judge_dir = out_dir if out_dir is not None else summary_path.parent
    report = grade_blind_three_votes(items, judge_dir)
    if report['calibration_passed']:
        votes = {row['id']: row['passed'] for row in report['verdicts']}
        if votes.keys() != candidate_arms.keys() or len(votes) != len(report['verdicts']):
            raise RuntimeError('Blind judge returned missing, duplicate, or unknown verdict IDs')
        for candidate, row in candidate_arms.items():
            grades[row['arm']].append(float(votes[candidate]))
    summary = _summarize(summary, rows, summary['arms'])
    for arm, metrics in summary['arms'].items():
        if report['calibration_passed'] and grades[arm]:
            metrics['blind_judge_acc'] = mean(grades[arm])
    summary['calibration_passed'] = report['calibration_passed']
    _write_json(judge_dir / 'blind_judge_report.json', report)
    _write_json(summary_path, summary)
    return report


def check_public_gate(summary_or_dir: Path, *, max_drop: float = 0.05) -> dict[str, Any]:
    summary_path = summary_or_dir
    if summary_or_dir.is_dir():
        paths = [path for bench in BENCHMARKS if (path := summary_or_dir / f'{bench}_summary.json').is_file()]
        if len(paths) != 1:
            raise ValueError(f'Expected exactly one public benchmark summary in {summary_or_dir}')
        summary_path = paths[0]
    summary = _read_json(summary_path)
    arms = summary.get('arms') or {}
    bridge = arms.get('bridge') or {}
    t4 = arms.get('t4') or {}
    cal_ok = summary.get('calibration_passed') is True
    paired = int(summary.get('t4_full_paired_count') or bridge.get('t4_full_paired_count') or 0)
    b_acc = bridge.get('blind_judge_acc', bridge.get('overall_score'))
    t4_acc = t4.get('blind_judge_acc', t4.get('overall_score'))
    diff_blind = (float(b_acc) - float(t4_acc)) if b_acc is not None and t4_acc is not None else None
    diff_full = bridge.get('bridge_minus_t4')
    gate_passed = (
        cal_ok and paired > 0
        and diff_full is not None and float(diff_full) >= -max_drop
        and (diff_blind is None or diff_blind >= -max_drop)
    )
    receipt = dict(
        bench=summary.get('bench'),
        calibration_passed=cal_ok,
        t4_full_paired_count=paired,
        bridge_minus_t4=diff_full,
        bridge_minus_t4_all=bridge.get('bridge_minus_t4_all'),
        blind_judge_diff=diff_blind,
        max_drop=max_drop,
        gate_passed=gate_passed,
    )
    summary['gate_passed'] = gate_passed
    summary['gate_receipt'] = receipt
    _write_json(summary_path, summary)
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Run Enterprise Knowledge-Base MemoryAgentBench-CR comparisons')
    parser.add_argument('--bench', choices=BENCHMARKS, default='memory_agent_bench')
    parser.add_argument('--data-path', type=Path)
    parser.add_argument('--server-url')
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--arms', default=','.join(SUPPORTED_ARMS))
    parser.add_argument('--subset-ids', type=Path)
    parser.add_argument('--limit-corpora', type=int)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--max-tokens', type=int, default=256)
    parser.add_argument('--max-context-chars', type=int, default=800000)
    parser.add_argument('--t4-char-budget', type=int, default=120000)
    parser.add_argument('--ingest-batch-size', type=int, default=8)
    parser.add_argument('--timeout-s', type=float, default=600.0)
    parser.add_argument('--max-drop', type=float, default=0.05)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--merge-shards', nargs='+', type=Path)
    mode.add_argument('--grade-judge', nargs='?', type=Path, const=True)
    mode.add_argument('--check-gate', nargs='?', type=Path, const=True)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 1 if exc.code else 0
    token = os.environ.get('DSH_BRIDGE_TOKEN', '')
    try:
        if args.check_gate is not None:
            source = args.out_dir if args.check_gate is True else args.check_gate
            if source is None:
                raise ValueError('--check-gate requires a path or --out-dir')
            if args.bench and source.is_dir():
                source /= f'{args.bench}_summary.json'
            receipt = check_public_gate(source, max_drop=args.max_drop)
            return 0 if receipt['gate_passed'] else 4
        if args.grade_judge is not None:
            source = args.out_dir if args.grade_judge is True else args.grade_judge
            if source is None:
                raise ValueError('--grade-judge requires a path or --out-dir')
            if args.bench and source.is_dir():
                source /= f'{args.bench}_summary.json'
            report = grade_public_with_blind_judge(source, out_dir=args.out_dir)
            return 0 if report['calibration_passed'] else 3
        if args.bench is None or args.out_dir is None:
            raise ValueError('--bench and --out-dir are required')
        if args.merge_shards:
            merge_public_shards(args.merge_shards, args.out_dir, bench=args.bench)
        else:
            if not args.server_url:
                raise ValueError('--server-url is required to run a benchmark')
            run_public_benchmark(
                bench=args.bench, data_path=args.data_path, server_url=args.server_url, out_dir=args.out_dir,
                arms=tuple(arm.strip() for arm in args.arms.split(',')), auth_token=token,
                subset_ids_path=args.subset_ids, limit_corpora=args.limit_corpora, shard_index=args.shard_index,
                num_shards=args.num_shards, max_tokens=args.max_tokens, max_context_chars=args.max_context_chars,
                t4_char_budget=args.t4_char_budget, timeout_s=args.timeout_s,
                ingest_batch_size=args.ingest_batch_size)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        message = str(exc).replace(token, '[redacted]') if token else str(exc)
        print(f'[public_mem_bench] {message}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
