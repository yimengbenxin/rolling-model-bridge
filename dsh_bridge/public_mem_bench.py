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
from dsh_bridge.raw_notebook import NOTEBOOK_TOOL_SCHEMA
from rolling.sandbox_suites import assert_no_dim2_leakage, build_rolling_suites

SUPPORTED_ARMS = (
    'base', 'base_tool_header', 'native', 'bm25', 't4', 't4_clean',
    'raw_bare_notebook', 'omega_notebook',
    'shared_phi_empty', 'bridge_beta0', 'bridge_betaw',
    'bridge', 'bridge_zero_delta', 'bridge_sem_only', 'bridge_copy_only',
    'bridge_legacy_kmp', 'bridge_oracle_route', 'bridge_notebook',
)
DEFAULT_ARMS = ('base', 'native', 'bm25', 't4', 'bridge', 'bridge_notebook')
STAGE0_ARMS = (
    'base', 'base_tool_header', 'native', 't4', 't4_clean',
    'raw_bare_notebook', 'omega_notebook',
    'bridge_zero_delta', 'bridge_sem_only', 'bridge_copy_only',
    'bridge_legacy_kmp', 'bridge_oracle_route', 'bridge', 'bridge_notebook',
)
BENCHMARKS = (*SUPPORTED_BENCHMARKS, 'otome_chatter')
_BRIDGE_ARM_CONFIG: dict[str, dict[str, Any]] = {
    'raw_bare_notebook': dict(bridge_mode='off', omega_annotations=False, enable_raw_notebook=True),
    'omega_notebook': dict(bridge_mode='zero_delta', omega_annotations=True, enable_raw_notebook=True),
    'shared_phi_empty': dict(bridge_mode='shared_phi_empty', near_window_tokens=0, enable_raw_notebook=False),
    'bridge_beta0': dict(bridge_mode='on', ingest_track='ctx_stream', near_window_tokens=0, enable_raw_notebook=False),
    'bridge_betaw': dict(bridge_mode='on', ingest_track='ctx_stream', enable_raw_notebook=False),
    'bridge': dict(bridge_mode='on', enable_raw_notebook=False),
    'bridge_zero_delta': dict(bridge_mode='zero_delta', enable_raw_notebook=False),
    'bridge_sem_only': dict(bridge_mode='semantic_only', enable_raw_notebook=False),
    'bridge_copy_only': dict(bridge_mode='copy_only', enable_raw_notebook=False),
    'bridge_legacy_kmp': dict(bridge_mode='legacy_kmp', enable_raw_notebook=False),
    'bridge_oracle_route': dict(bridge_mode='oracle_route', enable_raw_notebook=False),
    'bridge_notebook': dict(bridge_mode='on', enable_raw_notebook=True),
}
_BRIDGE_ARMS = set(_BRIDGE_ARM_CONFIG)
_NOTEBOOK_ENABLED_ARMS = {arm for arm, cfg in _BRIDGE_ARM_CONFIG.items() if cfg['enable_raw_notebook']}
_DIAGNOSTIC_ONLY_ARMS = {'bridge_oracle_route'}
_ABSENT_ECHO = re.compile(r'\[原始记录核查：[^\]]*?(?:未出现词项|未命中词项|未出现)[^\]]*\]\s*\n?')
_LEAKED_CONTROL = re.compile(r'<think>.*?</think>|<tool_call>.*?</tool_call>', re.S)
_NO_MATCH_EVIDENCE = '没有匹配的原始记录。'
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
_OTOME_DATE_TIME = re.compile(
    r'(?<!\d)\d{4}-\d{1,2}-\d{1,2}(?:[T\s]\d{1,2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?(?!\d)|'
    r'(?<!\d)\d{4}[/.年]\d{1,2}(?:[/.月]\d{1,2}[日号]?|月)?|'
    r'(?<!\d)\d{1,2}\s*月\s*\d{1,2}\s*[日号]|'
    r'(?<!\d)\d{1,2}:\d{2}(?::\d{2})?(?!\d)'
)
_OTOME_EXPLICIT_COUNT = re.compile(r'([-+]?\d+(?:\.\d+)?|[零一二三四五六七八九十两]+)\s*(?:句|次|遍|条|回)')
_OTOME_STANDALONE_NUM = re.compile(r'[-+]?\d+(?:\.\d+)?')
_MAB_NEGATED_SPAN = re.compile(
    r'\b(?:not|never|no longer|instead of|rather than)\s+(?:(?!\b(?:but|however)\b)[^.,;!\n?])+|'
    r'(?:不是|并非|而非|不再是)\s*(?:(?!(?:而是|但是|但))[^。，；！？\n])+',
    re.I,
)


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
    if kind == 'white_ink_rule' and any(
        re.search(r'不能|无法|无白墨|没有白墨|缺白墨', answer) for answer in answers
    ) and not any(marker in prediction for marker in ('无白墨', '没有白墨', '缺白墨', '白墨通道')):
        return {'score': 0.0}
    if bench == 'otome_chatter' and kind == 'exact_count':
        cleaned = _OTOME_DATE_TIME.sub(' ', prediction)
        explicit_counts = _OTOME_EXPLICIT_COUNT.findall(cleaned)
        if explicit_counts:
            return {'score': float(set(explicit_counts) <= set(answers)), 'parsed': True}
        stripped = cleaned.strip(' \n\t。！!，,')
        if stripped in answers:
            return {'score': 1.0, 'parsed': True}
        if re.fullmatch(r'[零一二三四五六七八九十两]+', stripped):
            return {'score': 0.0, 'parsed': True}
        counts = set(_OTOME_STANDALONE_NUM.findall(cleaned))
        return {'score': float(bool(counts and counts <= set(answers))), 'parsed': bool(counts)}
    if bench == 'otome_chatter' and kind == 'persona':
        return {'score': float(all(answer in prediction for answer in answers))}
    if bench == 'memory_agent_bench':
        markers = r'answer:|label:' if kind.startswith('icl_') else r'answer:'
        raw_candidates = (prediction, re.split(markers, prediction, flags=re.I)[-1])
        strip_neg = not any(_MAB_NEGATED_SPAN.search(a) for a in answers)
        candidates = {
            _normalize(_MAB_NEGATED_SPAN.sub(' ', text) if strip_neg else text)
            for text in raw_candidates
        }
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


def _index_predictions(rows):
    by_arm, conflicts = defaultdict(dict), set()
    for row in rows:
        arm, corpus_id, qid = _prediction_key(row)
        key = (corpus_id, qid)
        previous = by_arm[arm].get(key)
        if previous is None:
            by_arm[arm][key] = row
        elif (any(str(previous.get(field) or '') != str(row.get(field) or '')
                  for field in ('answer', 'prediction'))
              or previous.get('completion_status') != row.get('completion_status')
              or float(previous.get('score', 0.0)) != float(row.get('score', 0.0))):
            conflicts.add((arm, corpus_id, qid))
    return by_arm, conflicts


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


_LIST_PREFIX_RE = re.compile(r'^\s*(?:[-*•]+|\d+[.)、:：])\s*')


def _is_periodic_repetition_loop(text: str) -> bool:
    """Detect deterministic greedy periodic cycle degenerations (distinct from small-budget cutoffs)."""
    if len(text) < 2000 or '<tool_call' in text:
        return False
    subst = [
        norm for raw in text.splitlines()
        if len(norm := _LIST_PREFIX_RE.sub('', raw).strip()) >= 24
    ]
    if len(subst) >= 6 and Counter(subst[-24:]).most_common(1)[0][1] >= 3:
        return True
    return bool(re.search(r'(.{120,400})\1{2,}', text[-2400:], re.DOTALL))


def _is_native_periodic_loop(row: Mapping[str, Any] | None) -> bool:
    if row is None or row.get('arm') != 'native' or row.get('native_truncated', False):
        return False
    if row.get('completion_status') == 'complete' or row.get('finish_reason') != 'length':
        return False
    if row.get('incomplete_reason') == 'periodic_repetition_loop':
        return True
    return _is_periodic_repetition_loop(str(row.get('prediction') or ''))


def _effective_score(row: Mapping[str, Any] | None, bench: str | None = None) -> float:
    if row is None:
        return 0.0
    if row.get('completion_status') == 'complete':
        return float(row.get('score', 0.0))
    if _is_native_periodic_loop(row):
        if row.get('incomplete_reason') == 'periodic_repetition_loop':
            return float(row.get('score', 0.0))
        if bench and 'answers' in row:
            return float(score_deterministic(bench, row, str(row.get('prediction') or '')).get('score', 0.0))
        return float(row.get('score', 0.0))
    return 0.0


def _score_response(bench: str, q: Mapping[str, Any], response: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    answer = str(response.get('text') or '')
    assert_no_dim2_leakage(answer)
    raw_obj = response.get('raw_json') if isinstance(response.get('raw_json'), dict) else {}
    telemetry = response.get('telemetry') if isinstance(response.get('telemetry'), dict) else {}
    resp_fr = response.get('finish_reason')
    if isinstance(resp_fr, dict):
        resp_fr = resp_fr.get('kind')
    observed_finish = raw_obj.get('finish_reason') or telemetry.get('finish_reason') or resp_fr
    finish_reason = str(observed_finish or 'unknown')
    has_unexecuted_tool = bool(response.get('tool_calls')) or '<tool_call' in answer
    completion_status = raw_obj.get('completion_status')
    if (completion_status in (None, 'complete') and answer.strip() and not has_unexecuted_tool
            and (finish_reason == 'stop' or (completion_status == 'complete' and not observed_finish))):
        completion_status = 'complete'
    elif completion_status == 'unknown' or (completion_status is None and finish_reason == 'unknown'):
        completion_status = 'unknown'
    else:
        completion_status = 'incomplete'
    meta: dict[str, Any] = dict(finish_reason=finish_reason, completion_status=completion_status)
    if completion_status != 'complete':
        is_loop = (
            completion_status == 'incomplete' and finish_reason == 'length'
            and not has_unexecuted_tool and not raw_obj.get('incomplete_reason')
            and _is_periodic_repetition_loop(answer)
        )
        if is_loop:
            meta['incomplete_reason'] = 'periodic_repetition_loop'
            det = score_deterministic(bench, q, answer)
        else:
            det = {'score': 0.0, 'parsed': True}
            if q.get('qtype') == 'cat5_adversarial':
                det['official_cat5_score'] = 0.0
            meta['incomplete_reason'] = str(
                raw_obj.get('incomplete_reason')
                or ('empty_answer' if not answer.strip() else 'protocol_or_length')
            )
    else:
        det = score_deterministic(bench, q, answer)
    return answer, {**meta, **det}


def _resolve_summary_path(summary_or_dir: Path) -> Path:
    if not summary_or_dir.is_dir():
        return summary_or_dir
    paths = [path for bench in BENCHMARKS if (path := summary_or_dir / f'{bench}_summary.json').is_file()]
    if not paths:
        raise FileNotFoundError(f'No public benchmark summary in {summary_or_dir}')
    if len(paths) != 1:
        raise ValueError(f'Specify the summary file when {summary_or_dir} has multiple summaries')
    return paths[0]


def _summarize(metadata, rows, arms):
    bench = metadata.get('bench')
    results, conflicts = _index_predictions(rows)
    for arm in arms:
        results.setdefault(arm, {})
    expected = [tuple(k) for k in metadata.get('coverage') or ()]
    expected_set = set(expected)
    metrics = {}
    for arm, items in results.items():
        by_qtype = defaultdict(list)
        for row in items.values():
            by_qtype[row['qtype']].append(_effective_score(row, bench))
        tokens = sum(row['query_input_tokens'] for row in items.values())
        corpus_ids = {corpus_id for corpus_id, _ in items}
        ingest = metadata['ingest_ms_by_corpus']
        metrics[arm] = dict(
            overall_score=mean(_effective_score(row, bench) for row in items.values()) if items else None,
            by_qtype={kind: mean(scores) for kind, scores in by_qtype.items()},
            item_count=len(items),
            incomplete_count=sum(1 for r in items.values() if r.get('completion_status') == 'incomplete'),
            non_complete_count=sum(1 for k in expected_set or items.keys()
                                   if k not in items or items[k].get('completion_status') != 'complete'),
            conflicting_duplicate_count=sum(1 for key in conflicts if key[0] == arm),
            mean_query_input_tokens=tokens / len(items) if items else None,
            total_query_input_tokens=tokens,
            total_ingest_ms=(
                sum(ingest.get(cid, 0.0) for cid in corpus_ids)
                if arm in _BRIDGE_ARMS | {'t4', 't4_clean'} else 0.0
            ),
        )
        if expected:
            metrics[arm].update(
                expected_item_count=len(expected),
                missing_count=len(expected_set - set(items.keys())),
                fixed_denom_score=sum(_effective_score(items.get(k), bench) for k in expected) / len(expected),
            )
        if arm == 'native':
            metrics[arm]['native_truncated_count'] = sum(
                1 for r in items.values() if r.get('native_truncated', False)
            )
            metrics[arm]['native_repetition_loop_count'] = sum(
                1 for r in items.values() if _is_native_periodic_loop(r)
            )
        if arm in _DIAGNOSTIC_ONLY_ARMS or any(r.get('diagnostic_only') for r in items.values()):
            metrics[arm]['diagnostic_only'] = True
        if arm in _BRIDGE_ARMS:
            accessed = [row['notebook_accessed'] for row in items.values() if 'notebook_accessed' in row]
            metrics[arm]['archive_access_rate'] = mean(accessed) if accessed else None
            metrics[arm]['notebook_injected_chars'] = sum(row.get('notebook_injected_chars', 0) for row in items.values())
        if arm in ('t4', 't4_clean'):
            by_mode = defaultdict(list)
            for row in items.values():
                by_mode[row.get('t4_mode', 'unknown')].append(_effective_score(row, bench))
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
                        _effective_score(items[key], bench) - _effective_score(observed[key], bench) for key in common
                    )
                common = {key for key in common if observed[key].get('t4_mode') == 'full'}
                metrics[arm]['t4_full_paired_count'] = len(common)
            if common:
                metrics[arm][metric] = mean(
                    _effective_score(items[key], bench) - _effective_score(observed[key], bench) for key in common
                )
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
                         arms: Sequence[str] = DEFAULT_ARMS, auth_token: str = '',
                         subset_ids_path: Path | None = None, limit_corpora: int | None = None,
                         shard_index: int = 0, num_shards: int = 1, max_tokens: int = 256,
                         max_context_chars: int = 800000, t4_char_budget: int = 120000,
                         timeout_s: float = 1800.0, legacy_cat5_hint: bool = False,
                         ingest_batch_size: int = 2048, unify_notebook_header: bool = False,
                         ingest_track: str = 'kb_omega', near_window_tokens: int = 0) -> dict[str, Any]:
    if not arms or set(arms) - set(SUPPORTED_ARMS) or len(set(arms)) != len(arms):
        raise ValueError('Expected a nonempty set of supported arms')
    if ingest_track not in ('kb_omega', 'ctx_stream', 'dual') or near_window_tokens < 0:
        raise ValueError('Expected a supported ingest track and nonnegative near-window token budget')
    if 'bridge_betaw' in arms and near_window_tokens == 0:
        raise ValueError('bridge_betaw requires a positive --near-window-tokens budget')
    if (not 0 <= shard_index < num_shards
            or min(max_tokens, max_context_chars, t4_char_budget, ingest_batch_size) < 1
            or timeout_s <= 0):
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
        max_context_chars=max_context_chars, t4_char_budget=t4_char_budget, legacy_cat5_hint=legacy_cat5_hint,
        unify_notebook_header=unify_notebook_header, ingest_track=ingest_track, near_window_tokens=near_window_tokens))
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
        try:
            return http_post_stream_or_json(f'{server_url.rstrip("/")}/v1/{route}', payload,
                                            auth_token=auth_token, timeout_s=timeout_s)
        except RuntimeError as exc:
            if route == 'standard/stream' and 'INVALID_TOOL_CALL_XML' in str(exc):
                return dict(text='', telemetry={}, raw_json=dict(
                    finish_reason='stop', completion_status='incomplete', incomplete_reason='malformed_tool_call',
                ))
            raise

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
        full_native = '\n'.join(texts)
        native_truncated = len(full_native) > max_context_chars
        native = full_native[-max_context_chars:] if 'native' in pending_arms else ''
        active: list[str] = []
        active_clean: list[str] = []
        arm_sessions = {}
        if pending_arms & (_BRIDGE_ARMS | {'t4', 't4_clean'}):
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
            ingest_groups = defaultdict(list)
            for arm in arms:
                if arm in pending_arms & (_BRIDGE_ARMS | {'t4', 't4_clean'}):
                    cfg = _BRIDGE_ARM_CONFIG.get(arm, {})
                    ingest_groups[(cfg.get('ingest_track', ingest_track),
                                   cfg.get('near_window_tokens', near_window_tokens),
                                   arm == 'shared_phi_empty')].append(arm)
            for (track, window, empty), group_arms in ingest_groups.items():
                group_session = (session_id if (track, window, empty) == (ingest_track, near_window_tokens, False)
                                 else f'{session_id}:{track}:{window}:{"empty" if empty else "history"}')
                arm_sessions.update(dict.fromkeys(group_arms, group_session))
                group_turns = [] if empty else turns
                prewarm_nb = unify_notebook_header or bool(set(group_arms) & _NOTEBOOK_ENABLED_ARMS)
                for start in range(0, max(1, len(group_turns)), ingest_batch_size):
                    receipt = post('bridge/ingest', dict(
                        session_id=group_session, workspace_id=group_session, system=_SYSTEM,
                        ingest_track=track, near_window_tokens=window,
                        prewarm_notebook=prewarm_nb and (start + ingest_batch_size >= len(group_turns)),
                        prior_turn_history_chars=0, bridge_delta_turns=group_turns[start:start + ingest_batch_size],
                    ))['raw_json']
                    if {'t4', 't4_clean'} & set(group_arms):
                        active = (receipt['addressable_rendered'] if 'addressable_rendered' in receipt
                                  else receipt['active_rendered'])
                        active_clean = (receipt.get('addressable_clean_rendered')
                                        or receipt.get('active_clean_rendered') or active)
                    run_ingest_ms += receipt['structurer_ms'] + receipt['bridge_compile_ms']
            if corpus.corpus_id not in ingest or run_ingest_ms > ingest[corpus.corpus_id]:
                ingest[corpus.corpus_id] = run_ingest_ms
                _write_json(summary_path, saved)
        t4_full = '\n'.join(active) if 't4' in pending_arms else ''
        t4_clean_full = '\n'.join(active_clean) if 't4_clean' in pending_arms else ''
        for arm in arms:
            for q in pending_by_arm[arm]:
                prompt = _question_prompt(q, legacy_cat5_hint=legacy_cat5_hint)
                assert_no_dim2_leakage(prompt)
                extra: dict[str, Any] = {}
                if arm in _BRIDGE_ARMS:
                    cfg = _BRIDGE_ARM_CONFIG[arm]
                    notebook = bool(cfg['enable_raw_notebook'])
                    probe_payload: dict[str, Any] = dict(
                        session_id=arm_sessions[arm],
                        system=_SYSTEM,
                        max_tokens=max_tokens,
                        prompt=prompt,
                        prior_turn_history_chars=0,
                        enable_raw_notebook=notebook,
                        bridge_mode=cfg['bridge_mode'],
                        reference_date=q['question_date'],
                    )
                    if 'omega_annotations' in cfg:
                        probe_payload['omega_annotations'] = cfg['omega_annotations']
                    if unify_notebook_header:
                        probe_payload['include_notebook_header'] = True
                    if arm == 'bridge_oracle_route':
                        probe_payload['oracle_query_terms'] = list(q['answers'])
                        extra['diagnostic_only'] = True
                    response = post('bridge/probe', probe_payload)
                    raw = response['raw_json']
                    history = raw.get('prior_turn_history_chars')
                    arm_near_w = cfg.get('near_window_tokens', near_window_tokens)
                    allow_near = arm_near_w > 0 and cfg['bridge_mode'] in ('on', 'oracle_route')
                    if (isinstance(history, bool) or not isinstance(history, int) or history < 0
                            or (not allow_near and history != 0)):
                        raise RuntimeError(f'Bridge probe did not report zero prior_turn_history_chars (got {history!r})')
                    if notebook and not {'notebook_accessed', 'notebook_injected_chars'} <= raw.keys():
                        raise RuntimeError('Notebook probe did not report notebook access metrics')
                    nb_accessed = raw.get('notebook_accessed', False)
                    nb_injected = raw.get('notebook_injected_chars', 0)
                    extra.update(
                        session_id=arm_sessions[arm],
                        ingest_track=cfg.get('ingest_track', ingest_track),
                        near_window_tokens=arm_near_w,
                        prior_turn_history_chars=history,
                        near_window_chars=raw.get('near_window_chars', history),
                        active_units=raw.get('active_units', 0),
                        gate_fired_tokens=raw.get('gate_fired_tokens', 0),
                        notebook_accessed=nb_accessed,
                        notebook_injected_chars=nb_injected,
                    )
                    if 'notebook_receipts' in raw:
                        extra['notebook_receipts'] = raw['notebook_receipts']
                    if not notebook and (nb_accessed or nb_injected):
                        raise RuntimeError('Bridge probe accessed the disabled notebook')
                else:
                    arm_payload: dict[str, Any] = dict(session_id=f'{session_id}:{arm}', system=_SYSTEM, max_tokens=max_tokens)
                    if arm == 'base_tool_header':
                        arm_payload['tools'] = [NOTEBOOK_TOOL_SCHEMA]
                    prefix = (
                        native if arm == 'native'
                        else t4_full if arm == 't4'
                        else t4_clean_full if arm == 't4_clean'
                        else ''
                    )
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
                    if arm == 'native':
                        extra.update(
                            native_full_chars=len(full_native),
                            native_sent_chars=len(native),
                            native_truncated=native_truncated,
                        )
                    if arm in ('t4', 't4_clean'):
                        t4_items = active_clean if arm == 't4_clean' else active
                        t4_text = t4_clean_full if arm == 't4_clean' else t4_full
                        extra['t4_mode'] = 'full'
                        try:
                            response = (post('standard/stream', arm_payload)
                                        if len(t4_text) <= max_context_chars else None)
                        except ContextWindowExceeded:
                            response = None
                        if response is None:
                            selected = bm25_select(t4_items, q['question'], top_k=24, ranked=True)
                            context = '\n'.join(selected)[:min(t4_char_budget, max_context_chars)]
                            arm_payload['messages'] = [{'role': 'user', 'content': f'{context}\n\n{prompt}'}]
                            response = post('standard/stream', arm_payload)
                            extra['t4_mode'] = 'retrieved'
                    else:
                        response = post('standard/stream', arm_payload)
                answer, scored = _score_response(bench, q, response)
                telemetry = response.get('telemetry') if isinstance(response.get('telemetry'), dict) else {}
                row = dict(
                    q, arm=arm, corpus_id=corpus.corpus_id, prediction=answer,
                    query_input_tokens=int(telemetry.get('input_tokens', 0)), **extra,
                    **scored,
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
        indexed, conflicts = _index_predictions(_prediction_rows(directory / prediction_name))
        rows = [row for items in indexed.values() for row in items.values()]
        if conflicts:
            raise ValueError(f'Conflicting duplicate shard predictions: {sorted(conflicts)}')
        if covered & coverage or {_prediction_key(row) for row in rows} != expected:
            raise ValueError('Duplicate, missing, or unexpected shard predictions')
        covered.update(coverage)
        ingest.update(summary['ingest_ms_by_corpus'])
        combined.extend(rows)
    merged_coverage = [list(key) for s in summaries for key in s['coverage']]
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write(out_dir / prediction_name, _prediction_lines(combined))
    summary = _summarize(
        dict(bench=bench, data_sha256=fingerprint, run=run, coverage=merged_coverage, ingest_ms_by_corpus=ingest),
        combined, arms,
    )
    _write_json(out_dir / summary_name, summary)
    return summary


def grade_public_with_blind_judge(summary_or_dir: Path, *, out_dir: Path | None = None) -> dict[str, Any]:
    summary_path = _resolve_summary_path(summary_or_dir)
    summary = _read_json(summary_path)
    bench = summary['bench']
    if bench not in BENCHMARKS:
        raise ValueError(f'Unknown benchmark: {bench}')
    indexed, conflicts = _index_predictions(_prediction_rows(summary_path.with_name(f'{bench}_predictions.jsonl')))
    if conflicts:
        raise ValueError(f'Conflicting duplicate predictions: {sorted(conflicts)}')
    rows = [row for items in indexed.values() for row in items.values()]
    if not rows:
        raise ValueError('No public benchmark predictions to grade')
    build_rolling_suites()
    items, candidate_arms = [], {}
    grades: dict[str, dict[tuple[str, str], float]] = defaultdict(dict)
    cat5_grades: dict[str, dict[tuple[str, str], float]] = defaultdict(dict)
    for index, row in enumerate(rows):
        key = (row['corpus_id'], row['qid'])
        is_nat_loop = _is_native_periodic_loop(row)
        if row.get('completion_status') != 'complete' and not is_nat_loop:
            grades[row['arm']][key] = 0.0
            if row.get('qtype') == 'cat5_adversarial':
                cat5_grades[row['arm']][key] = 0.0
            continue
        if row.get('parsed') and not (is_nat_loop and row.get('incomplete_reason') != 'periodic_repetition_loop'):
            grades[row['arm']][key] = _effective_score(row, bench)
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
    if items:
        report = grade_blind_three_votes(items, judge_dir)
    else:
        report = dict(judge='deterministic_only', votes=0, calibration=[], calibration_passed=True, verdicts=[])
    if report['calibration_passed']:
        votes = {row['id']: row['passed'] for row in report['verdicts']}
        if votes.keys() != candidate_arms.keys() or len(votes) != len(report['verdicts']):
            raise RuntimeError('Blind judge returned missing, duplicate, or unknown verdict IDs')
        for candidate, row in candidate_arms.items():
            key = (row['corpus_id'], row['qid'])
            passed = float(votes[candidate])
            grades[row['arm']][key] = passed
            if row['qtype'] == 'cat5_adversarial':
                cat5_grades[row['arm']][key] = passed
    summary = _summarize(summary, rows, summary['arms'])
    expected = [tuple(k) for k in summary.get('coverage') or ()]
    for arm, metrics in summary['arms'].items():
        if report['calibration_passed'] and grades[arm]:
            if expected:
                metrics['blind_judge_acc'] = sum(grades[arm].get(k, 0.0) for k in expected) / len(expected)
            else:
                metrics['blind_judge_acc'] = mean(grades[arm].values())
        if report['calibration_passed'] and cat5_grades[arm]:
            metrics['strict_blind_cat5_score'] = mean(cat5_grades[arm].values())
    summary['calibration_passed'] = report['calibration_passed']
    _write_json(judge_dir / 'blind_judge_report.json', report)
    _write_json(summary_path, summary)
    return report


def load_manifest_keys(path_or_summary) -> list[tuple[str, str]]:
    """Load a nonempty JSON key list or a benchmark summary's coverage field."""
    raw = _read_json(Path(path_or_summary)) if isinstance(path_or_summary, (str, os.PathLike)) else path_or_summary
    if isinstance(raw, Mapping):
        raw = raw.get('coverage')
    if (not isinstance(raw, (list, tuple)) or not raw
            or any(not isinstance(key, (list, tuple)) or len(key) != 2
                   or not all(isinstance(part, str) for part in key) for key in raw)):
        raise ValueError('Expected a nonempty list of [corpus_id, qid] manifest keys')
    return [tuple(key) for key in raw]


def check_public_gate(
    summary_or_dir: Path,
    *,
    system_arm: str | None = None,
    min_rel_ratio: float = 0.95,
    max_drop: float = 0.05,
    require_blind: bool = False,
    manifest_keys: Sequence[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    summary_path = _resolve_summary_path(summary_or_dir)
    summary = _read_json(summary_path)
    bench = summary.get('bench')
    if bench not in BENCHMARKS:
        raise ValueError(f'Unknown benchmark: {bench}')
    rows = _prediction_rows(summary_path.with_name(f'{bench}_predictions.jsonl'))
    by_arm_rows, conflicting_duplicates = _index_predictions(rows)
    arms = summary.get('arms') or {}
    target_arm = system_arm or ('bridge_notebook' if 'bridge_notebook' in arms else 'bridge')
    native_rows = by_arm_rows.get('native', {})
    target_rows = by_arm_rows.get(target_arm, {})
    raw_cov = summary.get('coverage')
    manifest_valid = bool(raw_cov)
    expected = set(load_manifest_keys(summary)) if raw_cov else (set(native_rows) | set(target_rows))
    if manifest_keys is not None:
        manifest_valid = manifest_valid and expected == {tuple(k) for k in manifest_keys}
    paired_keys = expected & set(native_rows.keys()) & set(target_rows.keys())
    native_truncated_count = sum(
        1 for k in expected if k in native_rows and native_rows[k].get('native_truncated', False)
    )
    native_repetition_loop_count = sum(
        1 for k in expected if _is_native_periodic_loop(native_rows.get(k))
    )
    native_blocking_non_complete_count = sum(
        1 for k in expected
        if k not in native_rows
        or (native_rows[k].get('completion_status') != 'complete'
            and not _is_native_periodic_loop(native_rows[k]))
    )

    def _passes_native(val: float, ref: float) -> bool:
        return (
            (val + 1e-12 >= min_rel_ratio * ref) and (val - ref + 1e-12 >= -max_drop)
            if ref > 0.0 else (val >= 0.0)
        )

    def _paired_vs_native(arm_name: str) -> dict[str, Any]:
        arm_rows = by_arm_rows.get(arm_name, {})
        arm_paired = expected & set(native_rows.keys()) & set(arm_rows.keys())
        arm_diag = (
            arm_name in _DIAGNOSTIC_ONLY_ARMS
            or bool((arms.get(arm_name) or {}).get('diagnostic_only'))
            or any(r.get('diagnostic_only') for r in arm_rows.values())
        )
        if expected:
            s_nat = sum(_effective_score(native_rows.get(k), bench) for k in expected) / len(expected)
            s_arm = sum(_effective_score(arm_rows.get(k), bench) for k in expected) / len(expected)
        else:
            s_nat = s_arm = 0.0
        return dict(
            arm=arm_name,
            expected_count=len(expected),
            paired_count=len(arm_paired),
            complete_pair_coverage=bool(expected) and (arm_paired == expected),
            incomplete_count=sum(
                1 for k in expected if k in arm_rows and arm_rows[k].get('completion_status') == 'incomplete'
            ),
            non_complete_count=sum(1 for k in expected
                                   if k not in arm_rows or arm_rows[k].get('completion_status') != 'complete'),
            conflicting_duplicate_count=sum(1 for key in conflicting_duplicates if key[0] == arm_name),
            missing_count=len(expected - set(arm_rows.keys())),
            S_native=s_nat,
            S_sys=s_arm,
            delta_pp=100.0 * (s_arm - s_nat),
            rel_ratio=(s_arm / s_nat) if s_nat > 0.0 else None,
            det_ok=_passes_native(s_arm, s_nat),
            diagnostic_only=arm_diag,
        )

    by_arm = {arm_name: _paired_vs_native(arm_name)
              for arm_name in dict.fromkeys((*arms, *by_arm_rows, 'native', target_arm))}
    native_stats, target_stats = by_arm['native'], by_arm[target_arm]
    baseline_ready = bool(manifest_valid and expected and paired_keys == expected
                          and native_truncated_count == 0 and native_blocking_non_complete_count == 0
                          and native_stats['conflicting_duplicate_count'] == 0)
    cal_ok = summary.get('calibration_passed') is True
    b_nat = (arms.get('native') or {}).get('blind_judge_acc')
    b_sys = (arms.get(target_arm) or {}).get('blind_judge_acc')
    blind_ran = ('calibration_passed' in summary) or (b_nat is not None) or (b_sys is not None)
    if b_nat is not None and b_sys is not None:
        b_nat_f, b_sys_f = float(b_nat), float(b_sys)
        blind_delta_pp = 100.0 * (b_sys_f - b_nat_f)
        blind_rel_ratio = (b_sys_f / b_nat_f) if b_nat_f > 0.0 else None
        blind_ok = cal_ok and _passes_native(b_sys_f, b_nat_f)
    else:
        b_nat_f = float(b_nat) if b_nat is not None else None
        b_sys_f = float(b_sys) if b_sys is not None else None
        blind_delta_pp = None
        blind_rel_ratio = None
        blind_ok = (not require_blind) and (not blind_ran)

    diagnostic_only = bool(target_stats['diagnostic_only'])
    conflicting_duplicate_count = sum(1 for arm, _, _ in conflicting_duplicates
                                      if arm in ('native', target_arm) or arm not in _DIAGNOSTIC_ONLY_ARMS)
    gate_passed = bool(baseline_ready and target_stats['non_complete_count'] == 0
                       and conflicting_duplicate_count == 0 and target_stats['det_ok']
                       and blind_ok and not diagnostic_only)
    receipt = dict(
        bench=bench,
        system_arm=target_arm,
        expected_count=len(expected),
        paired_count=len(paired_keys),
        manifest_valid=manifest_valid,
        conflicting_duplicates=sorted(conflicting_duplicates),
        conflicting_duplicate_count=conflicting_duplicate_count,
        native_truncated_count=native_truncated_count,
        native_repetition_loop_count=native_repetition_loop_count,
        baseline_ready=baseline_ready,
        S_native=target_stats['S_native'],
        S_sys=target_stats['S_sys'],
        delta_pp=target_stats['delta_pp'],
        rel_ratio=target_stats['rel_ratio'],
        min_rel_ratio=min_rel_ratio,
        max_drop=max_drop,
        det_ok=target_stats['det_ok'],
        calibration_passed=summary.get('calibration_passed'),
        require_blind=require_blind,
        blind_S_native=b_nat_f,
        blind_S_sys=b_sys_f,
        blind_delta_pp=blind_delta_pp,
        blind_rel_ratio=blind_rel_ratio,
        blind_ok=blind_ok,
        diagnostic_only=diagnostic_only,
        gate_passed=gate_passed,
        by_arm=by_arm,
    )
    summary['gate_passed'] = gate_passed
    summary['gate_receipt'] = receipt
    _write_json(summary_path, summary)
    return receipt


def sanitize_notebook_evidence(receipts: Sequence[Mapping[str, Any] | str] | None) -> str:
    """Build a verifiable pure evidence block from notebook_receipts without query echoes or guess text."""
    blocks: list[str] = []
    for receipt in receipts or ():
        raw_obs = receipt if isinstance(receipt, str) else str(receipt.get('formatted_obs') or '')
        cleaned = _LEAKED_CONTROL.sub('', _ABSENT_ECHO.sub('', raw_obs)).strip()
        if not cleaned or cleaned == _NO_MATCH_EVIDENCE:
            continue
        if cleaned not in blocks:
            blocks.append(cleaned)
    return '\n\n'.join(blocks) if blocks else _NO_MATCH_EVIDENCE


def run_stage0_2x2_replay(
    *,
    predictions_path: Path,
    server_url: str,
    out_path: Path,
    auth_token: str = '',
    max_tokens: int = 256,
    timeout_s: float = 1800.0,
    include_notebook_header: bool = False,
) -> dict[str, Any]:
    if max_tokens < 1 or timeout_s <= 0:
        raise ValueError('max_tokens must be positive and timeout_s must be > 0')
    rows = _prediction_rows(predictions_path)
    bench = predictions_path.name.removesuffix('_predictions.jsonl')
    summary_path = predictions_path.with_name(f'{bench}_summary.json')
    summary = _read_json(summary_path) if summary_path.is_file() else {}
    if summary.get('bench'):
        bench = str(summary['bench'])
    if bench not in BENCHMARKS:
        raise ValueError(f'Unable to infer supported benchmark from {predictions_path}')
    run_id = str(summary.get('run_id') or '')
    legacy_cat5_hint = bool((summary.get('run') or {}).get('legacy_cat5_hint', False))

    eb_rows = {(r['corpus_id'], r['qid']): r for r in rows if r['arm'] == 'raw_bare_notebook'}
    eh_rows = {(r['corpus_id'], r['qid']): r for r in rows if r['arm'] == 'bridge_notebook'}
    raw_cov = summary.get('coverage')
    if raw_cov:
        paired_keys = [tuple(k) for k in raw_cov if tuple(k) in eb_rows and tuple(k) in eh_rows]
    else:
        paired_keys = sorted(eb_rows.keys() & eh_rows.keys())
    if not paired_keys:
        raise ValueError('No paired raw_bare_notebook and bridge_notebook rows found for 2x2 replay')

    cells_spec = (
        ('Y_00', 'E_B', 'R_off', 'zero_delta'),
        ('Y_01', 'E_B', 'R_on', 'on'),
        ('Y_10', 'E_H', 'R_off', 'zero_delta'),
        ('Y_11', 'E_H', 'R_on', 'on'),
    )
    cell_scores: dict[str, list[float]] = {name: [] for name, *_ in cells_spec}
    cell_incomplete: dict[str, int] = {name: 0 for name, *_ in cells_spec}
    replay_rows: list[dict[str, Any]] = []
    probe_url = f'{server_url.rstrip("/")}/v1/bridge/probe'

    for corpus_id, qid in paired_keys:
        eb_row, eh_row = eb_rows[(corpus_id, qid)], eh_rows[(corpus_id, qid)]
        evidence = {
            'E_B': sanitize_notebook_evidence(eb_row.get('notebook_receipts')),
            'E_H': sanitize_notebook_evidence(eh_row.get('notebook_receipts')),
        }
        prompt = _question_prompt(eh_row, legacy_cat5_hint=legacy_cat5_hint)
        assert_no_dim2_leakage(prompt)
        for ev_text in evidence.values():
            assert_no_dim2_leakage(ev_text)
        session_id = str(
            eh_row.get('session_id')
            or eb_row.get('session_id')
            or (f'pub-{bench}-{corpus_id}-{run_id}' if run_id else f'pub-{bench}-{corpus_id}')
        )
        for cell_name, ev_key, reader_key, bridge_mode in cells_spec:
            ev_text = evidence[ev_key]
            response = http_post_stream_or_json(
                probe_url,
                dict(
                    session_id=session_id,
                    system=_SYSTEM,
                    max_tokens=max_tokens,
                    prompt=prompt,
                    prior_turn_history_chars=0,
                    enable_raw_notebook=False,
                    include_notebook_header=include_notebook_header,
                    bridge_mode=bridge_mode,
                    include_near_window=False,
                    reference_date=eh_row.get('question_date', ''),
                    replay_evidence=ev_text,
                ),
                auth_token=auth_token,
                timeout_s=timeout_s,
            )
            raw_obj = response.get('raw_json') if isinstance(response.get('raw_json'), dict) else {}
            if 'prior_turn_history_chars' in raw_obj:
                history = raw_obj['prior_turn_history_chars']
                if isinstance(history, bool) or history != 0:
                    raise RuntimeError('Bridge replay probe did not report zero prior_turn_history_chars')
            answer, scored = _score_response(bench, eh_row, response)
            eff = _effective_score(scored)
            cell_scores[cell_name].append(eff)
            if scored.get('completion_status') == 'incomplete':
                cell_incomplete[cell_name] += 1
            replay_rows.append(dict(
                cell=cell_name,
                evidence_source=ev_key,
                reader_mode=reader_key,
                bridge_mode=bridge_mode,
                corpus_id=corpus_id,
                qid=qid,
                qtype=eh_row['qtype'],
                prediction=answer,
                replay_evidence_chars=len(ev_text),
                **scored,
            ))

    y00 = mean(cell_scores['Y_00'])
    y01 = mean(cell_scores['Y_01'])
    y10 = mean(cell_scores['Y_10'])
    y11 = mean(cell_scores['Y_11'])
    result = dict(
        bench=bench,
        paired_count=len(paired_keys),
        Y_00=y00,
        Y_01=y01,
        Y_10=y10,
        Y_11=y11,
        cells=dict(
            Y_00=dict(evidence='E_B', reader='R_off', accuracy=y00, incomplete_count=cell_incomplete['Y_00']),
            Y_01=dict(evidence='E_B', reader='R_on', accuracy=y01, incomplete_count=cell_incomplete['Y_01']),
            Y_10=dict(evidence='E_H', reader='R_off', accuracy=y10, incomplete_count=cell_incomplete['Y_10']),
            Y_11=dict(evidence='E_H', reader='R_on', accuracy=y11, incomplete_count=cell_incomplete['Y_11']),
        ),
        decompositions=dict(
            delta_evidence_given_r_off=y10 - y00,
            delta_evidence_given_r_on=y11 - y01,
            delta_reader_given_eb=y01 - y00,
            delta_reader_given_eh=y11 - y10,
        ),
        rows=replay_rows,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(out_path, result)
    return result


def build_stage0_causal_summary(summary_path: Path, replay_2x2_path: Path | None = None, *,
                               manifest_keys: Sequence[tuple[str, str]] | None = None) -> dict[str, Any]:
    resolved = _resolve_summary_path(summary_path)
    gate = check_public_gate(resolved, manifest_keys=manifest_keys)
    summary = _read_json(resolved)
    bench = summary['bench']
    rows = _prediction_rows(resolved.with_name(f'{bench}_predictions.jsonl'))
    by_arm_rows: dict[str, dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_arm_rows[row['arm']][(row['corpus_id'], row['qid'])] = row
    raw_cov = summary.get('coverage')
    expected = {tuple(k) for k in raw_cov} if raw_cov else set()

    def _paired_diff(arm_a: str, arm_b: str, *, diagnostic_only: bool = False) -> dict[str, Any] | None:
        ra, rb = by_arm_rows.get(arm_a), by_arm_rows.get(arm_b)
        if not ra or not rb:
            return None
        common = sorted((expected & ra.keys() & rb.keys()) if expected else (ra.keys() & rb.keys()))
        if not common:
            return None
        sa = mean(_effective_score(ra[k]) for k in common)
        sb = mean(_effective_score(rb[k]) for k in common)
        out: dict[str, Any] = dict(
            arm_a=arm_a, arm_b=arm_b, paired_count=len(common),
            score_a=sa, score_b=sb, diff=sa - sb, delta_pp=100.0 * (sa - sb),
        )
        if diagnostic_only:
            out['diagnostic_only'] = True
        return out

    def _arm_score(arm_name: str) -> float | None:
        arm_rows = by_arm_rows.get(arm_name)
        if not arm_rows:
            return None
        keys = sorted(expected) if expected else sorted(arm_rows.keys())
        return sum(_effective_score(arm_rows.get(k)) for k in keys) / len(keys) if keys else None

    s00 = _arm_score('raw_bare_notebook')
    s10 = _arm_score('omega_notebook')
    s11 = _arm_score('bridge_notebook')
    d_omega_r0 = _paired_diff('omega_notebook', 'raw_bare_notebook')
    d_r_omega1 = _paired_diff('bridge_notebook', 'omega_notebook')

    ladder = dict(
        B1_zero_delta_vs_base=_paired_diff('bridge_zero_delta', 'base'),
        B1_zero_delta_vs_tool_header=_paired_diff('bridge_zero_delta', 'base_tool_header'),
        B2_tool_header_vs_base=_paired_diff('base_tool_header', 'base'),
        B3_sem_only_vs_zero_delta=_paired_diff('bridge_sem_only', 'bridge_zero_delta'),
        B3_copy_only_vs_zero_delta=_paired_diff('bridge_copy_only', 'bridge_zero_delta'),
        B3_legacy_kmp_vs_bridge=_paired_diff('bridge_legacy_kmp', 'bridge'),
        B3_bridge_vs_zero_delta=_paired_diff('bridge', 'bridge_zero_delta'),
        B4_t4_clean_vs_t4=_paired_diff('t4_clean', 't4'),
        B4_t4_clean_vs_native=_paired_diff('t4_clean', 'native'),
        B5_oracle_route_vs_bridge=_paired_diff('bridge_oracle_route', 'bridge', diagnostic_only=True),
        B5_oracle_route_vs_native=_paired_diff('bridge_oracle_route', 'native', diagnostic_only=True),
        B6_omega_given_r0=d_omega_r0,
        B6_r_given_omega1=d_r_omega1,
        B7_bridge_vs_native=_paired_diff('bridge', 'native'),
        B7_bridge_notebook_vs_native=_paired_diff('bridge_notebook', 'native'),
    )
    replay_2x2 = _read_json(replay_2x2_path) if replay_2x2_path is not None else None
    return dict(
        bench=bench,
        expected_count=len(expected) if expected else gate['expected_count'],
        conditional_gains=dict(
            S_00=s00,
            S_10=s10,
            S_11=s11,
            delta_omega_given_r0=d_omega_r0['diff'] if d_omega_r0 is not None else None,
            delta_omega_given_r0_pp=d_omega_r0['delta_pp'] if d_omega_r0 is not None else None,
            delta_r_given_omega1=d_r_omega1['diff'] if d_r_omega1 is not None else None,
            delta_r_given_omega1_pp=d_r_omega1['delta_pp'] if d_r_omega1 is not None else None,
        ),
        ladder_diffs=ladder,
        replay_2x2=replay_2x2,
        native_gate=gate,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Run public memory benchmarks')
    parser.add_argument('--bench', choices=BENCHMARKS)
    parser.add_argument('--data-path', type=Path)
    parser.add_argument('--server-url')
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--arms', default=None)
    parser.add_argument('--subset-ids', type=Path)
    parser.add_argument('--limit-corpora', type=int)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--max-tokens', type=int, default=256)
    parser.add_argument('--max-context-chars', type=int, default=800000)
    parser.add_argument('--t4-char-budget', type=int, default=120000)
    parser.add_argument('--ingest-batch-size', type=int, default=2048)
    parser.add_argument('--ingest-track', choices=('kb_omega', 'ctx_stream', 'dual'), default='kb_omega')
    parser.add_argument('--near-window-tokens', type=int, default=0)
    parser.add_argument('--legacy-cat5-hint', action='store_true')
    parser.add_argument('--unify-notebook-header', action='store_true')
    parser.add_argument('--stage0-ladder', action='store_true')
    parser.add_argument('--replay-2x2', type=Path, default=None)
    parser.add_argument('--timeout-s', type=float, default=1800.0)
    parser.add_argument('--system-arm', default=None)
    parser.add_argument('--min-rel-ratio', type=float, default=0.95)
    parser.add_argument('--max-drop', type=float, default=0.05)
    parser.add_argument('--require-blind', action='store_true')
    parser.add_argument('--manifest-keys-json', type=Path,
                        help='Pre-registered [corpus_id, qid] list or summary with coverage')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--merge-shards', nargs='+', type=Path)
    mode.add_argument('--grade-judge', nargs='?', type=Path, const=True)
    mode.add_argument('--check-gate', nargs='?', type=Path, const=True)
    mode.add_argument('--stage0-summary', nargs='?', type=Path, const=True)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 1 if exc.code else 0
    token = os.environ.get('DSH_BRIDGE_TOKEN', '')

    def _cli_source(flag: str, value: Any) -> Path:
        source = args.out_dir if value is True else value
        if source is None:
            raise ValueError(f'{flag} requires a path or --out-dir')
        if args.bench and source.is_dir():
            source /= f'{args.bench}_summary.json'
        return source

    try:
        manifest_keys = load_manifest_keys(args.manifest_keys_json) if args.manifest_keys_json is not None else None
        if args.stage0_summary is not None:
            resolved = _resolve_summary_path(_cli_source('--stage0-summary', args.stage0_summary))
            report = build_stage0_causal_summary(resolved, replay_2x2_path=args.replay_2x2, manifest_keys=manifest_keys)
            _write_json(resolved.with_name(f"{report['bench']}_stage0_causal_summary.json"), report)
            return 0
        if args.check_gate is not None:
            receipt = check_public_gate(
                _cli_source('--check-gate', args.check_gate),
                system_arm=args.system_arm,
                min_rel_ratio=args.min_rel_ratio,
                max_drop=args.max_drop,
                require_blind=args.require_blind,
                manifest_keys=manifest_keys,
            )
            return 0 if receipt['gate_passed'] else 4
        if args.grade_judge is not None:
            report = grade_public_with_blind_judge(
                _cli_source('--grade-judge', args.grade_judge), out_dir=args.out_dir,
            )
            return 0 if report['calibration_passed'] else 3
        if args.bench is None or args.out_dir is None:
            raise ValueError('--bench and --out-dir are required')
        if args.merge_shards:
            merge_public_shards(args.merge_shards, args.out_dir, bench=args.bench)
        else:
            if not args.server_url:
                raise ValueError('--server-url is required to run a benchmark')
            selected_arms = (
                tuple(arm.strip() for arm in args.arms.split(','))
                if args.arms is not None
                else (STAGE0_ARMS if args.stage0_ladder else DEFAULT_ARMS)
            )
            unify_header = args.unify_notebook_header
            run_public_benchmark(
                bench=args.bench, data_path=args.data_path, server_url=args.server_url, out_dir=args.out_dir,
                arms=selected_arms, auth_token=token,
                subset_ids_path=args.subset_ids, limit_corpora=args.limit_corpora, shard_index=args.shard_index,
                num_shards=args.num_shards, max_tokens=args.max_tokens, max_context_chars=args.max_context_chars,
                t4_char_budget=args.t4_char_budget, timeout_s=args.timeout_s, legacy_cat5_hint=args.legacy_cat5_hint,
                ingest_batch_size=args.ingest_batch_size, unify_notebook_header=unify_header,
                ingest_track=args.ingest_track, near_window_tokens=args.near_window_tokens)
            if args.stage0_ladder:
                summary_path = args.out_dir / f'{args.bench}_summary.json'
                replay_path: Path | None = None
                if {'raw_bare_notebook', 'bridge_notebook'} <= set(selected_arms):
                    replay_path = args.out_dir / f'{args.bench}_replay_2x2.json'
                    run_stage0_2x2_replay(
                        predictions_path=args.out_dir / f'{args.bench}_predictions.jsonl',
                        server_url=args.server_url, out_path=replay_path, auth_token=token,
                        max_tokens=args.max_tokens, timeout_s=args.timeout_s,
                        include_notebook_header=unify_header,
                    )
                causal = build_stage0_causal_summary(summary_path, replay_2x2_path=replay_path,
                                                    manifest_keys=manifest_keys)
                _write_json(args.out_dir / f'{args.bench}_stage0_causal_summary.json', causal)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        message = str(exc).replace(token, '[redacted]') if token else str(exc)
        print(f'[public_mem_bench] {message}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
