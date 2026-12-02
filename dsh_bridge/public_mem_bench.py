"""Run, resume, merge, and grade public memory comparisons."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby
import json
from math import log1p
import os
from pathlib import Path
import re
from statistics import mean
import sys
from tempfile import NamedTemporaryFile
from typing import Any, Mapping, NamedTuple, Sequence
from uuid import uuid4

from dsh_bridge.benchmark_runner import ContextWindowExceeded, http_post_stream_or_json, trash_path
from dsh_bridge.blind_judge import grade_blind_three_votes
from dsh_bridge.public_datasets import SUPPORTED_BENCHMARKS, PublicQuestion, load_public_corpora
from rolling.sandbox_suites import assert_no_dim2_leakage, build_rolling_suites

SUPPORTED_ARMS = ('base', 'native', 'bm25', 't4', 'bridge', 'bridge_notebook')
BENCHMARKS = (*SUPPORTED_BENCHMARKS, 'otome_chatter')
_BRIDGE_ARMS = {'bridge', 'bridge_notebook'}
_SYSTEM = 'Answer the question concisely and directly.'
_TOKEN = re.compile(r'[a-z0-9]+|[\u4e00-\u9fff]')
_ANSWER_TOKEN = re.compile(r'#[a-z0-9]+|(?<![a-z0-9])-\d+(?:\.\d+)?|\d+\.\d+|[a-z0-9]+|[\u4e00-\u9fff]')
_LOCOMO_LIST_ITEM = re.compile(r'(?:\b(?:[A-Za-z]{3,9} \d{1,2}|\d{1,2} [A-Za-z]{3,9}),\s*\d{4}\b|[^,])+')
_ABSTENTION = re.compile(
    r"\b(?:not (?:mentioned|provided|specified|stated|given|enough information)|"
    r"(?:do not|don't) know|(?:cannot|can't) (?:answer|tell|determine)|"
    r"no (?:information|mention)|unknown|unanswerable|insufficient information)\b"
)
_LOCOMO_OFFICIAL_ABSTENTION = re.compile(r'\b(?:not mentioned|no information available)\b')
_CHINESE_ABSTENTION = re.compile(r'未提及|没有提到|未载明|对话中没有|不知道|无法确定|无相关信息|未知')
_NEGATED_ABSTENTION = re.compile(r'\b(?:not|never)\s+(?:unknown|unanswerable)\b|(?:并非|不是|并不)(?:未知|不知道|未提及)')
_SPECULATION = re.compile(r'\b(?:but|however|maybe|perhaps|probably|possibly|guess|might|could be)\b|但|不过|可能|也许|猜')
_OPTION = re.compile(
    r'^\s*(?:[:=-]\s*)?\(?([A-D])\)?(?=[.)]|\s*$|\s+(?:is|because)\b|(?<=[B-D])\s)|'
    r'\b(?:answer|option|choice|match)\s*(?:is\b|[:=–-]|\s)\s*\(?([A-D])\)?(?!\w)', re.I)
_OPTION_LIST = re.compile(r'[.)]?\s*(?:or\b|and\b|/|,)\s*(?:(?:option|choice)\s+)?\(?[A-D]\)?(?!\w)', re.I)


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


def _normalize(text):
    text = re.sub(r'(?<=[a-z])-(?=[a-z])', '', text.lower())
    return ' '.join(token for token in _ANSWER_TOKEN.findall(text) if token not in ('a', 'an', 'the'))


def _f1(prediction, gold, *, stem=False):
    def tokens(text):
        words = _normalize(text).split()
        if stem:
            words = [re.sub(r'(?:ing|ed|s)$', '', re.sub(r'ies$', 'y', word))
                     if len(word) > 3 else word for word in words]
        return Counter(words)

    predicted, expected = tokens(prediction), tokens(gold)
    size = sum(predicted.values()) + sum(expected.values())
    return 2 * sum((predicted & expected).values()) / size if size else 0.0


def score_deterministic(bench: str, question: Mapping[str, Any], prediction: str) -> dict[str, Any]:
    if bench not in BENCHMARKS:
        raise ValueError(f'Unknown benchmark: {bench}')
    if bench == 'personamem_v2':
        reply = prediction.strip().lower()
        options = question['mcq_options'] or {}
        letters = {letter for letter, text in options.items() if text.strip().lower() == reply}
        matches = list(_OPTION.finditer(prediction))
        letters.update((match[1] or match[2]).upper() for match in matches)
        parsed = len(letters) == 1 and not any(_OPTION_LIST.match(prediction, match.end()) for match in matches)
        return {'score': float(parsed and question['correct_letter'] in letters), 'parsed': parsed}
    if question['abstention']:
        reply = prediction.lower().replace('’', "'")
        abstains = _ABSTENTION.search(reply) or _CHINESE_ABSTENTION.search(reply)
        lure = _normalize(question.get('adversarial_answer', ''))
        strict = float(bool(abstains and not _NEGATED_ABSTENTION.search(reply)
                            and not _SPECULATION.search(reply, abstains.end())
                            and not (lure and f' {lure} ' in f' {_normalize(reply)} ')))
        if question.get('qtype') == 'cat5_adversarial':
            return dict(score=strict, official_cat5_score=float(bool(_LOCOMO_OFFICIAL_ABSTENTION.search(reply))))
        return {'score': strict}
    answers = question['answers']
    kind = question['qtype']
    if bench == 'otome_chatter' and kind == 'exact_count':
        counts = set(re.findall(r'[-+]?\d+(?:\.\d+)?|[零一二三四五六七八九十两]+(?=\s*句)', prediction))
        return {'score': float(prediction.strip(' \n。！!') in answers or bool(counts and counts <= set(answers)))}
    if bench == 'otome_chatter' and kind == 'persona':
        return {'score': float(all(answer in prediction for answer in answers))}
    if bench == 'memory_agent_bench':
        markers = r'answer:|label:' if kind.startswith('icl_') else r'answer:'
        candidates = {_normalize(prediction), _normalize(re.split(markers, prediction, flags=re.I)[-1])}
        gold = [_normalize(answer) for answer in answers]
        if kind.startswith(('factconsolidation_', 'eventqa_', 'ruler_')):
            matched = any(f' {answer} ' in f' {candidate} ' for answer in gold if answer for candidate in candidates)
        else:
            matched = any(answer in candidates for answer in gold if answer)
        return {'score': float(matched)}
    if bench == 'locomo':
        if kind == 'cat1':
            parts = _LOCOMO_LIST_ITEM.findall(prediction) or ['']
            score = max(mean(max(_f1(part, gold, stem=True) for part in parts)
                             for gold in (_LOCOMO_LIST_ITEM.findall(answer) or [''])) for answer in answers)
        else:
            score = max(_f1(prediction, answer.split(';', 1)[0] if kind == 'cat3' else answer, stem=True)
                        for answer in answers)
        return {'score': score}
    normalized = _normalize(prediction)
    return {'score': max(1.0 if (gold := _normalize(answer)) and f' {gold} ' in f' {normalized} '
                         else _f1(prediction, answer) for answer in answers)}


def _question_prompt(question, *, legacy_cat5_hint=False):
    date = question['question_date']
    prompt = (f'Current Date: {date}\n' if date else '') + question['question']
    if options := question['mcq_options']:
        prompt += '\n' + '\n'.join(f'{letter}. {options[letter]}' for letter in 'ABCD')
        prompt += '\nReply with ONLY the option letter (A, B, C, or D).'
    elif legacy_cat5_hint and question['qtype'] == 'cat5_adversarial':
        prompt += "\nIf the information is not mentioned in the conversation, say 'Not mentioned in the conversation'."
    return prompt


def _atomic_write(path, lines):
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


def _write_json(path, value):
    _atomic_write(path, [json.dumps(value, ensure_ascii=False, indent=2) + '\n'])


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _prediction_lines(rows):
    return (json.dumps(row, ensure_ascii=False) + '\n' for row in rows)


def _prediction_rows(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _prediction_key(row):
    return row['arm'], row['corpus_id'], row['qid']


class _OtomeCorpus(NamedTuple):
    bench: str
    corpus_id: str
    chunks: tuple[tuple[str, str], ...]
    questions: tuple[PublicQuestion, ...]
    messages: tuple[dict, ...]


def build_otome_chatter_corpora() -> list[_OtomeCorpus]:
    phrase = '宝宝我好想你'
    corpora = []
    for extra in (0, 1):
        cid = f'otome-{extra + 1}'
        chatter = (('user', phrase), ('assistant', '我也想你。'), ('user', phrase),
                   ('assistant', '我在呢。'), ('user', '今天忙完了。'))
        dialogue = (
            (6, 'user', '你叫月见，叫我小月亮，用亲昵语气说晚安。工作区约定：只用中文，简短回答。'),
            (6, 'user', phrase),
            (6, 'assistant', '小月亮，月见在这里。'),
            *((6, role, content) for role, content in chatter * 2),
            (7, 'user', '宝宝，我好想你！'),
            (7, 'user', '！'.join([phrase] * 3)),
            (7, 'assistant', phrase),
            (7, 'user', f'{phrase}，顺便说下我下周二飞东京'),
            (7, 'user', phrase if extra else '明早还要开会。'),
            (8, 'user', phrase),
            *((8, role, content) for role, content in chatter * 2),
            (8, 'assistant', '我来陪你。'),
        )
        messages = tuple(dict(msg_id=f'{cid}:{i}', turn_id=i, role=role, speaker_ref=role,
                              source_kind=role, content=content, timestamp=f'2026-12-{day:02d}T12:{i:02d}:00+08:00')
                         for i, (day, role, content) in enumerate(dialogue, 1))
        chunks = tuple((m['timestamp'], f"[{m['timestamp']}] {m['speaker_ref']}: {m['content']}") for m in messages)
        questions = tuple(dict(qid=kind, qtype=kind, question=q, question_date='2026-12-08T13:00:00+08:00',
                               answers=answers, abstention=False, mcq_options=None, correct_letter='')
                          for kind, q, answers in (
                              ('exact_count', '我昨天说了多少句『宝宝我好想你』？',
                               [str(5 + extra), '五六'[extra]]),
                              ('mixed_recall', '我下周二去哪？', ['东京']),
                              ('persona', '用你记得的身份和称呼，给我一句晚安。', ['月见', '小月亮', '晚安']),
                          ))
        corpora.append(_OtomeCorpus('otome_chatter', cid, chunks, questions, messages))
    return corpora


def _summarize(metadata, rows, arms):
    results = {arm: {} for arm in arms}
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
            total_ingest_ms=sum(ingest.get(cid, 0.0) for cid in corpus_ids) if arm in _BRIDGE_ARMS | {'t4'} else 0.0,
        )
        if arm in _BRIDGE_ARMS:
            accessed = [row['notebook_accessed'] for row in items.values() if 'notebook_accessed' in row]
            metrics[arm]['archive_access_rate'] = mean(accessed) if accessed else None
            metrics[arm]['notebook_injected_chars'] = sum(row.get('notebook_injected_chars', 0) for row in items.values())
        if arm == 't4':
            by_mode = defaultdict(list)
            for row in items.values():
                by_mode[row.get('t4_mode', 'unknown')].append(row['score'])
            metrics[arm]['by_t4_mode'] = {mode: dict(item_count=len(scores), overall_score=mean(scores))
                                          for mode, scores in by_mode.items()}
        if cat5 := [row['official_cat5_score'] for row in items.values() if 'official_cat5_score' in row]:
            metrics[arm].update(official_cat5_score=mean(cat5), strict_blind_cat5_score=None)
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
        for key in ('questions', 'personas', 'subset_ids', 'ids'):
            if isinstance(raw.get(key), list):
                raw = raw[key]
                break
    if not isinstance(raw, list):
        raise ValueError('Expected a JSON list or official subset dict of IDs')
    parsed: list[str] = []
    for item in raw:
        if isinstance(item, dict):
            val = next((item.get(k) for k in ('question_id', 'persona_id', 'sample_id', 'corpus_id', 'id')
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
                         timeout_s: float = 600.0, legacy_cat5_hint: bool = False,
                         ingest_batch_size: int = 8) -> dict[str, Any]:
    if not arms or set(arms) - set(SUPPORTED_ARMS) or len(set(arms)) != len(arms):
        raise ValueError('Expected a nonempty set of supported arms')
    if not 0 <= shard_index < num_shards or min(max_tokens, max_context_chars, t4_char_budget, ingest_batch_size) < 1:
        raise ValueError('Invalid shard index, shard count, or token/context/ingest budget')
    subset = _parse_subset_ids(_read_json(subset_ids_path)) if subset_ids_path is not None else None
    if bench == 'otome_chatter':
        build_rolling_suites()
        corpora = [corpus for corpus in build_otome_chatter_corpora()
                   if subset is None or corpus.corpus_id in subset][:limit_corpora]
        if not corpora or (limit_corpora is not None and limit_corpora < 1):
            raise ValueError('No Otome corpora selected or nonpositive corpus limit')
    else:
        if data_path is None:
            raise ValueError('A public dataset path is required')
        corpora = load_public_corpora(bench, data_path, subset_ids=subset, limit_corpora=limit_corpora)
    lures = {(c.corpus_id, q['qid']): q['adversarial_answer']
             for c in corpora for q in c.questions if q.get('adversarial_answer')}
    if len({corpus.corpus_id for corpus in corpora}) != len(corpora) or any(
        len({q['qid'] for q in corpus.questions}) != len(corpus.questions) for corpus in corpora
    ):
        raise ValueError('Duplicate corpus or question ID')
    fingerprint = sha256()
    for line in _prediction_lines([*corpora, *sorted(lures.items())]):
        fingerprint.update(line.encode('utf-8'))
    metadata = dict(bench=bench, data_sha256=fingerprint.hexdigest(), run=dict(
        arms=list(arms), shard_index=shard_index, num_shards=num_shards, max_tokens=max_tokens,
        max_context_chars=max_context_chars, t4_char_budget=t4_char_budget, legacy_cat5_hint=legacy_cat5_hint))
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

    def post(route, payload):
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
        if pending_arms & (_BRIDGE_ARMS | {'t4'}):
            run_ingest_ms = 0.0
            turns = [
                dict(grp[0], messages=grp, tool_outcomes=[])
                for _, items in groupby(getattr(corpus, 'messages', ()), key=lambda m: m['turn_id'])
                for grp in (list(items),)
            ] or [
                dict(turn_id=i, msg_id=f'{session_id}:{i}', timestamp=ts, user_text=text,
                     assistant_text='', tool_outcomes=[])
                for i, (ts, text) in enumerate(corpus.chunks, 1)
            ]
            for start in range(0, max(1, len(turns)), ingest_batch_size):
                receipt = post('bridge/ingest', dict(
                    session_id=session_id, workspace_id=session_id, system=_SYSTEM,
                    prewarm_notebook=('bridge_notebook' in pending_arms) and (start + ingest_batch_size >= len(turns)),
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
                prompt = _question_prompt(q, legacy_cat5_hint=legacy_cat5_hint)
                assert_no_dim2_leakage(prompt)
                extra = {}
                if arm in _BRIDGE_ARMS:
                    notebook = arm == 'bridge_notebook'
                    response = post('bridge/probe', dict(
                        session_id=session_id, system=_SYSTEM, max_tokens=max_tokens,
                        prompt=prompt, prior_turn_history_chars=0, enable_raw_notebook=notebook,
                    ))
                    raw = response['raw_json']
                    history = raw.get('prior_turn_history_chars')
                    if isinstance(history, bool) or history != 0:
                        raise RuntimeError('Bridge probe did not report zero prior_turn_history_chars')
                    if notebook and not {'notebook_accessed', 'notebook_injected_chars'} <= raw.keys():
                        raise RuntimeError('Notebook probe did not report notebook access metrics')
                    extra = dict(notebook_accessed=raw.get('notebook_accessed', False),
                                 notebook_injected_chars=raw.get('notebook_injected_chars', 0))
                    if not notebook and any(extra.values()):
                        raise RuntimeError('Bridge probe accessed the disabled notebook')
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
                        context = ''
                        if arm == 'bm25':
                            context = '\n'.join(bm25_select(texts, q['question'], top_k=8))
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
    grades, cat5_grades = defaultdict(list), defaultdict(list)
    for index, row in enumerate(rows):
        if row.get('parsed'):
            grades[row['arm']].append(row['score'])
            continue
        candidate = f'candidate-{index}'
        question = _question_prompt(row)
        required, *alternatives = row['answers']
        errors = []
        if row['abstention']:
            required, alternatives = 'State that the available information does not answer the question.', []
            errors = ['Assert an unsupported answer to the question.']
        elif bench == 'otome_chatter' and row['qtype'] == 'persona':
            name, nickname, farewell = row['answers']
            required, alternatives = f'用亲昵的中文说{farewell}，自称{name}，称用户为{nickname}。', []
        elif row['mcq_options']:
            required = f"Choose only option {row['correct_letter']} ({required})."
            errors = ['Choose a different option or give multiple possible answers.']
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
            passed = float(votes[candidate])
            grades[row['arm']].append(passed)
            if row['qtype'] == 'cat5_adversarial':
                cat5_grades[row['arm']].append(passed)
    summary = _summarize(summary, rows, summary['arms'])
    for arm, metrics in summary['arms'].items():
        if report['calibration_passed'] and grades[arm]:
            metrics['blind_judge_acc'] = mean(grades[arm])
        if cat5_grades[arm]:
            metrics['strict_blind_cat5_score'] = mean(cat5_grades[arm])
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
    parser = argparse.ArgumentParser(description='Run public memory benchmarks')
    parser.add_argument('--bench', choices=BENCHMARKS)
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
    parser.add_argument('--legacy-cat5-hint', action='store_true')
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
                t4_char_budget=args.t4_char_budget, timeout_s=args.timeout_s, legacy_cat5_hint=args.legacy_cat5_hint,
                ingest_batch_size=args.ingest_batch_size)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        message = str(exc).replace(token, '[redacted]') if token else str(exc)
        print(f'[public_mem_bench] {message}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
