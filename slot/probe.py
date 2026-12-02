"""输入：slot 的训练题和记录，或探针材料、冻结底座和读取器检查点。
输出：可复现的探针题集、支持样本、记录和切分清单，或逐记录及分组 IR。
候选不足时停止构建；IR 的分母为零时记录为 null。
"""
from collections import Counter, defaultdict
from itertools import chain, cycle, islice, zip_longest
import json
from pathlib import Path
import random
import re
from statistics import median

SEED = 20261118
RECON = {'zh': '请完整复述当前这条记录的正文。', 'en': 'Please restate the full text of the current record.'}
GENERATION = {'pnew-recon': ('GOLD8', 'T4', 'B'), 'ptrained-recon': ('GOLD8',), 'pnew': ('GOLD8', 'T4', 'B')}
CURVE_GENERATION = ('pnew-recon', 'pnew')
RECON_GROUPS = {'pnew-recon': 'pairs', 'ptrained-recon': 'trained_control_pairs',
                'ptrained-se-recon': 'trained_se_control_pairs'}


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def text_grams(body, lang):
    if lang == 'zh':
        units, width = re.findall(r'[\u3400-\u9fff]', body), 5
    else:
        units, width = re.findall(r"\b\w+(?:['’]\w+)*\b", body.casefold()), 3
    return set(zip(*(units[i:] for i in range(width))))


def jaccard_match(left, right, intersection):
    """返回至少 0.5 的 Jaccard 值，空并集或未达门槛返回 None。"""
    union = left + right - intersection
    return intersection / union if union and 2 * intersection >= union else None


def _release_facts(probe, qa, counts):
    """只连接已获准原子项和公开 stream 项。训练监督与编译字段分别保留。"""
    from slot.data import SourceIdentityError, release_record
    from slot.qa import SOURCES, TRAIN_GROUP

    def old(group):
        for item in probe['questions'][group]:
            if item['type'] != '原子读取':
                continue
            aid, = item['assertions']
            original = probe['records'][aid]
            try:
                record, root, reference = release_record(original)
            except SourceIdentityError as exc:
                counts[f'{group}: {exc}'] += 1
                if group == 'pnew':
                    raise
                continue
            if record['language'] != item['language']:
                raise ValueError(f'{aid}: 题目语种和旧来源不一致')
            yield item, record, root, original['text'], reference

    dev = list(old('pnew'))
    train = list(old('pall'))
    if Counter(r['language'] for _, r, *_ in dev) != {'zh': 32, 'en': 32} or {
            r['id'] for _, r, *_ in dev} != set(probe['split']['probe_ids']):
        raise ValueError('旧开发原子项和获准 32+32 拆分不一致')
    stream = {s['id']: s for s in qa['samples'][TRAIN_GROUP]}
    for item in (q for q in qa['questions'][TRAIN_GROUP] if q.get('source') in ('DRCD', 'SQuAD')):
        source = item['source']
        article = item.get('article')
        if not isinstance(article, str) or not article.strip():
            counts['public: missing article'] += 1
            continue
        aid, = item['assertions']
        sample, original = stream[item['id']], qa['records'][aid]
        text = original['text']
        if (item['language'] != SOURCES[source][0] or aid != item['id']
                or original['id'] != aid or original['fields'] != [[text], [], [], [], [], []]
                or sample['support'] != [aid] or sample['distractors']):
            raise ValueError(f'{aid}: 公开训练项和发布正文不一致')
        record = dict(id=aid, assertion_id=aid, root_id=None, fields=original['fields'],
                      metadata={'bindings': []}, language=item['language'], source=dict(dataset=source, article=article))
        train.append((item, record, None, text, text))
    return dev, train


def _release_split(dev, pool, counts):
    from slot.weekly_sources import normalized

    def family(row):
        source = row[1]['source']
        if 'dataset' in source:
            return ('qa', normalized(source['article']))
        return ('old', source['family'])

    def group(row):
        return (*family(row), row[1]['source'].get('article', ''))

    def bucket(row):
        return row[1]['source'].get('dataset', row[1]['language'])

    def forms(row):
        item, record, root, *_ = row
        source = [record['fields'][0][0], *([root['Y']] if root else [])]
        return (item['language'], normalized(item['q']),
                [(normalized(text), text_grams(text, item['language'])) for text in dict.fromkeys(source)])

    keys = {row[1]['id']: forms(row) for row in chain(dev, pool)}
    if len(keys) != len(dev) + len(pool):
        raise ValueError('旧开发或训练断言 ID 重复')

    def conflicts(row, others):
        lang, q, bodies = keys[row[1]['id']]
        return any(lang == other_lang and (q == other_q or any(
            a == b or jaccard_match(len(g), len(h), len(g & h)) is not None
            for a, g in bodies for b, h in other_bodies))
            for other_lang, other_q, other_bodies in others)

    def without(rows, held):
        groups = {group(row) for row in held}
        evidence = [keys[row[1]['id']] for row in held]
        return [row for row in rows if group(row) not in groups and not conflicts(row, evidence)]

    candidates = without(pool, dev)
    wrong = []
    for lang in RECON:
        families = defaultdict(list)
        for row in sorted(candidates, key=lambda row: row[1]['id']):
            if bucket(row) == lang:
                families[group(row)].append(row)
        rng = random.Random(20261119)
        ordered = sorted(families)
        rng.shuffle(ordered)
        chosen = []
        for key in ordered:
            rng.shuffle(families[key])
            row = next((row for row in families[key] if not conflicts(row, [keys[c[1]['id']] for c in chosen])), None)
            if row is not None:
                chosen.append(row)
            if len(chosen) == 32:
                break
        if len(chosen) != 32:
            raise ValueError(f'旧错库缺少 {lang} 互异来源')
        wrong.extend(chosen)

    buckets = ('zh', 'en', 'DRCD', 'SQuAD')
    train = without(candidates, wrong)
    counts['post_dev'] = dict(Counter(map(bucket, candidates)))
    counts['post_wrong'] = dict(Counter(map(bucket, train)))
    limit = min(600, *(counts['post_wrong'].get(name, 0) for name in buckets))
    rng = random.Random(20261119)
    rng.shuffle(train)
    by_bucket, bank_records, assignments = defaultdict(list), {'A': [], 'B': []}, {}
    used = Counter()
    for row in train:
        name, authority = bucket(row), family(row)
        if len(by_bucket[name]) == limit:
            continue
        bank = assignments.get(authority, min(bank_records, key=lambda label: used[name, label]))
        other = 'B' if bank == 'A' else 'A'
        if conflicts(row, bank_records[other]):
            counts['cross_bank_equivalence'] += 1
            continue
        assignments[authority] = bank
        bank_records[bank].append(keys[row[1]['id']])
        by_bucket[name].append((row, bank))
        used[name, bank] += 1
    steps = list(zip(*(by_bucket[name] for name in buckets)))
    if not steps or any({step[i][1] for step in steps} != {'A', 'B'} for i in range(len(buckets))):
        raise ValueError('训练四池无法构成两份混合 A/B bank')
    return wrong, steps, [rng.randrange(4) for _ in steps]


def release_development(dst):
    """验证并发放旧开发库、训练监督、开发量具和最后写入的回执。"""
    from slot.data import load_development_sources
    from slot.report import weekly_digest
    from slot.weekly_sources import digest, strict_se_item

    probe, qa, input_hashes, receipt, commit = load_development_sources()
    counts = Counter()
    dev, pool = _release_facts(probe, qa, counts)
    wrong, steps, negatives = _release_split(dev, pool, counts)
    schedule, selected, bank_ids = [], [], {'A': [], 'B': []}
    for step, negative in zip(steps, negatives):
        positives = []
        for row, bank in step:
            item, record, _, teacher, _ = row
            positive = {k: item[k] for k in ('id', 'q', 'required', 'language')}
            if 'answer_start' in item:
                positive['answer_start'] = item['answer_start']
            positives.append(dict(positive, support=[record['id']], bank=bank, teacher_text=teacher))
            bank_ids[bank].append(record['id'])
            selected.append(row)
        schedule.append(dict(positives=positives, negative=negative))

    def library(rows):
        return dict(records={rec['id']: rec for _, rec, *_ in rows},
                    roots={root['id']: root for _, _, root, *_ in rows if root is not None})

    items, gold, rubric, references, questions = [], {}, [], [], []
    for item, record, root, _, reference in dev:
        aid, lang = record['id'], record['language']
        scope = record['metadata']['bindings'][0]['scope'].partition(':')[2]
        judged = strict_se_item(item, root['Y'], f"{root['population']}; {scope}", root) if lang == 'en' else item
        items.append({k: item[k] for k in ('id', 'q', 'language')})
        gold[item['id']] = aid
        rubric.append(judged)
        references.append(dict(id=aid, language=lang, text=reference))
        questions.append(dict(id=item['id'], language=lang, source=record['source']['family'],
                              question_sha256=weekly_digest(item['q']), item_sha256=weekly_digest(judged)))
    wrong_coverage = {lang: dict(zip((r['id'] for _, r, *_ in dev if r['language'] == lang),
                                     (r['id'] for _, r, *_ in wrong if r['language'] == lang))) for lang in RECON}
    payload = {'train.library.json': dict(library(selected), bank_ids=bank_ids), 'train.items.json': schedule,
               'dev.correct.json': library(dev), 'dev.wrong.json': library(wrong), 'dev.items.json': items,
               'dev.gold.json': gold, 'dev.rubric.json': rubric,
               'dev.references.json': {'T4': {'status': 'material_ready', 'records': references},
                                       'Traw': {'status': 'unmeasured', 'reason': 'missing_authorized_raw'},
                                       'LoRA': {'status': 'unmeasured', 'reason': 'no_same_item_run'}}}
    manifest = dict(seed=20261119, producer_commit=commit, source_receipt_sha256=receipt, questions=questions, inputs=input_hashes,
                    counts=dict(counts, steps=len(steps), bank_records={k: len(v) for k, v in bank_ids.items()}),
                    wrong_coverage=wrong_coverage)
    dst = Path(dst)
    dst.mkdir(mode=0o700, parents=True)
    for name, value in payload.items():
        write_json(dst / name, value)
    manifest['files'] = {name: digest(dst / name) for name in payload}
    write_json(dst / 'manifest.json', manifest)
    return manifest


def source_system(record):
    """IR 的教师强制「T4-字段串」指标：字段字符串渲染，沿用以保持和历史可比。"""
    from eval.run_eval3 import LIB_PREFIX, SYS
    from slot.model import source_fields

    return SYS + LIB_PREFIX + '\n'.join(source_fields(record))


def library_system(texts, *, instruction=None):
    """T4 生成渲染：通用提示 + 库前缀 + 记录文字。T4 参考、老师答卷和训练老师共用（Rolling Parametric Memory Bridge v2.0）。"""
    from eval.run_eval3 import LIB_PREFIX, SYS

    return (SYS if instruction is None else instruction) + LIB_PREFIX + '\n\n'.join(texts)


_RECEIVER_SUFFIX = (17, 13, 47, 17, 43)
_RECEIVER_DECODE = (5, 21)


def _receiver_cache_dtypes(cache):
    return {part: sorted({str(getattr(layer, part).dtype) for layer in cache.layers})
            for part in ('keys', 'values')}


def _observe_receiver(base, reader, prefix, source, suffix, decode, *, bank=None, split=False):
    from contextlib import ExitStack
    import torch

    preceding = list(prefix) + ([] if bank is not None else list(source))
    prompt = list(suffix) if split else preceding + list(suffix)
    mask = torch.ones((1, len(preceding) + len(suffix)), device=base.device, dtype=torch.long)
    attention = [[] for _ in base.model.layers]
    logits, positions, widths, dtypes = [], [], [], []
    metadata = dict(positions=positions, cache_widths=widths, cache_kv_dtypes=dtypes)
    cache = None
    with torch.inference_mode(), ExitStack() as hooks:
        if split:
            cache = base.model(input_ids=mask.new_tensor([preceding]), use_cache=True).past_key_values
            metadata.update(split_cache_width=int(cache.get_seq_length()), split_cache_kv_dtypes=_receiver_cache_dtypes(cache))
        if bank is not None:
            hooks.enter_context(reader.receiver_origin_request(bank, mask, len(prefix), all_suffix=True, shift_public=True))
            metadata['source_kv_dtypes'] = _receiver_cache_dtypes(bank)

        def record_projection(module, args, output):
            attention[module.layer_idx].append(output[0][0, -keep:].detach().clone())

        def record_positions(module, args):
            positions.extend(args[1][0, -keep:].tolist())

        hooks.callback(base.model.rotary_emb.register_forward_pre_hook(record_positions).remove)
        for layer in base.model.layers:
            hooks.callback(layer.self_attn.register_forward_hook(record_projection).remove)
        for step, tokens in enumerate(chain((prompt,), ([token] for token in decode))):
            keep = len(suffix) if step == 0 else 1
            if step:
                mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
            out = base(input_ids=mask.new_tensor([tokens]), attention_mask=mask, past_key_values=cache,
                       use_cache=True, logits_to_keep=keep)
            cache = out.past_key_values
            widths.append(int(cache.get_seq_length()))
            dtypes.append(_receiver_cache_dtypes(cache))
            logits.append(out.logits[0].detach())
        logits = torch.cat(logits).cpu()
        attention = [torch.cat(chunks).cpu() for chunks in attention]
    metadata['top1'] = logits.argmax(-1).tolist()
    return logits, attention, metadata


def _receiver_relative_l2(left, right):
    from math import isfinite
    import torch

    left, right = left.float(), right.float()
    scale = torch.maximum(left.norm(dim=-1), right.norm(dim=-1)).clamp_min(1e-6)
    return [value if isfinite(value) else None for value in ((left - right).norm(dim=-1) / scale).tolist()]


def _receiver_errors(reference, candidate):
    return dict(logits_relative_l2=_receiver_relative_l2(reference[0], candidate[0]),
                attention_relative_l2=[_receiver_relative_l2(a, b)
                                       for a, b in zip(reference[1], candidate[1], strict=True)])


def receiver_origin_calibration(base, reader, prefix_ids, source_ids, joint_bank):
    """Measure native and external attention on identical receiver/decode tokens before opening questions."""
    args = (base, reader, prefix_ids, source_ids, _RECEIVER_SUFFIX, _RECEIVER_DECODE)
    native = _observe_receiver(*args)
    external = _observe_receiver(*args, bank=joint_bank)
    return dict(_receiver_errors(native, external),
                **{f'{name}_{key}': path[2][key] for name, path in (('native', native), ('external', external))
                   for key in ('top1', 'positions', 'cache_widths')})


def _receiver_precision_metric(values, limit, *, layered):
    rows = values if layered else [values]
    first, breaches, count, maximum = None, 0, 0, None
    for layer, row in enumerate(rows, 1):
        for position, value in enumerate(row, 1):
            count += 1
            if value is not None:
                maximum = value if maximum is None else max(maximum, value)
            if value is None or value > limit:
                breaches += 1
                if first is None:
                    first = dict(layer=layer if layered else None, position=position, value=value)
    return dict(relative_l2=values, count=count, max=maximum, breaches=breaches, first_breach=first)


def receiver_precision_receipt(base, reader, fixture, *, raw_path=None):
    """Return synthetic control measurements, optionally saving the original CPU vectors to raw_path."""
    from types import SimpleNamespace
    import torch
    import transformers
    from slot.read_control import MASK_RELATIVE_L2_LIMIT, compile_external_bank

    limit = MASK_RELATIVE_L2_LIMIT
    generator = torch.Generator(device='cpu').manual_seed(fixture['token_seed'])
    bounds = fixture['token_range']
    prefix = torch.randint(*bounds, (fixture['prefix_length'],), generator=generator, device='cpu').tolist()
    corpus = torch.randint(*bounds, (max(fixture['source_lengths']),), generator=generator, device='cpu').tolist()
    suffix, decode = fixture['suffix'], fixture['decode']
    runtime = dict(device=str(base.device), device_name=torch.cuda.get_device_name(base.device)
                   if base.device.type == 'cuda' else base.device.type, dtype=str(base.dtype),
                   rotary_inv_freq_dtype=str(base.model.rotary_emb.inv_freq.dtype),
                   attention_backend=base.config._attn_implementation,
                   torch=str(torch.__version__), transformers=transformers.__version__)
    item = dict(id='synthetic', assertion_id='synthetic', root_id=None, language='en', source={'site': 'synthetic'},
                fields=[['violet'], [], [], [], [], []], metadata={'bindings': []})
    library = dict(records={'synthetic': item}, roots={})
    pairs = (('repeat_vs_once', 'once', 'repeat'), ('split_vs_once', 'once', 'split'),
             ('external_vs_once', 'once', 'external'), ('external_vs_split', 'split', 'external'))
    cases = {}
    raw = {} if raw_path is not None else None
    for length in fixture['source_lengths']:
        source = corpus[:length]
        tokenizer = SimpleNamespace(encode=lambda text, **kwargs: source)
        with torch.inference_mode():
            bank, stats = compile_external_bank(base, tokenizer, library, prefix, mode='joint-full')
        args = (base, reader, prefix, source, suffix, decode)
        observed = dict(once=_observe_receiver(*args), repeat=_observe_receiver(*args),
                        split=_observe_receiver(*args, split=True), external=_observe_receiver(*args, bank=bank))
        if raw is not None:
            raw[str(length)] = {name: dict(logits=path[0], attention=path[1]) for name, path in observed.items()}
        paths = {name: path[2] for name, path in observed.items()}
        positions = len(suffix) + len(decode)
        geometry = stats['source_tokens'] == length and paths['split']['split_cache_width'] == len(prefix) + length
        for name, path in paths.items():
            start = len(prefix) + (0 if name == 'external' else length)
            geometry &= path['positions'] == list(range(start, start + positions))
            geometry &= path['cache_widths'] == list(range(start + len(suffix), start + positions + 1))
        comparisons, breached = {}, {}
        for key, left, right in pairs:
            errors = _receiver_errors(observed[left], observed[right])
            logits = _receiver_precision_metric(errors['logits_relative_l2'], limit, layered=False)
            attention = _receiver_precision_metric(errors['attention_relative_l2'], limit, layered=True)
            top1 = sum(a == b for a, b in zip(paths[left]['top1'], paths[right]['top1'], strict=True))
            comparisons[key] = dict(logits=logits, attention=attention, top1_agreement=top1)
            breached[key] = bool(logits['breaches'] or attention['breaches'])
            geometry &= logits['count'] == positions and attention['count'] == 36 * positions
        classification = []
        if not geometry:
            classification.append('position_cache_or_coverage_mismatch')
        if breached['repeat_vs_once']:
            classification.append('native_repeat_over_limit')
        if not classification:
            classification = [key + '_over_limit' for key in ('split_vs_once', 'external_vs_split') if breached[key]]
            if not classification:
                classification = ['combined_difference' if breached['external_vs_once'] else 'within_limit']
        cases[str(length)] = dict(paths=paths, comparisons=comparisons, geometry_valid=geometry, classification=classification)
    if raw is not None:
        torch.save(raw, raw_path)
    return dict(fixture=fixture, runtime=runtime, threshold=limit, cases=cases)


def build(src, dst):
    src, dst = Path(src), Path(dst)
    source = json.loads((src / 'questions.json').read_text(encoding='utf-8'))
    records = json.loads((src / 'records.json').read_text(encoding='utf-8'))
    gate1, train = source['gate1'], source['train']
    gate_ids = {i for q in gate1 for i in q['assertions']}
    atomic = {q['assertions'][0]: q for q in train if q['type'] == '原子读取'}
    groups, grams = defaultdict(list), {}
    for ident, item in sorted(atomic.items()):
        group = ident.rsplit('-', 1)[0]
        groups[group].append(ident)
        body = records[ident]['fields'][0][0]
        grams[ident] = text_grams(body, item['language'])

    libraries, threads = defaultdict(list), []
    for group, ids in groups.items():
        if gate_ids.intersection(ids):
            continue
        if group.startswith('se-'):
            threads.append(group)
        else:
            libraries[group.rsplit('-第', 1)[0]].append(group)
    rng = random.Random(SEED)
    buckets = list(libraries.values())
    rng.shuffle(buckets)
    for bucket in buckets:
        rng.shuffle(bucket)
    rng.shuffle(threads)
    regulation_order = (group for row in zip_longest(*buckets) for group in row if group is not None)
    excluded, skipped, drawn = set(), {}, {}
    for lang, order in (('zh', regulation_order), ('en', threads)):
        selected = []
        domain = {i for i, q in atomic.items() if q['language'] == lang}
        for group in order:
            ids = groups[group]
            ident = min(ids, key=lambda i: int(i.rsplit('-', 1)[1]))
            candidate = grams[ident]
            matches = {}
            for other in sorted(domain - excluded - set(ids)):
                match = jaccard_match(len(candidate), len(grams[other]), len(candidate & grams[other]))
                if match is not None:
                    matches[other] = match
            if matches:
                skipped[ident] = matches
                continue
            selected.append(ident)
            excluded.update(ids)
            if len(selected) == 32:
                break
        if len(selected) != 32:
            raise ValueError(f'{lang} 探针候选不足 32 条')
        drawn[lang] = selected

    pairs = [list(pair) for ids in drawn.values() for pair in zip(ids[::2], ids[1::2])]
    probe_ids = drawn['zh'] + drawn['en']
    control_ids = rng.sample(sorted(gate_ids), 64)
    control_pairs = [list(pair) for pair in zip(control_ids[::2], control_ids[1::2])]
    excluded_roots = {records[i]['root_id'] for i in excluded}
    qa = {
        'p128': gate1, 'pall': [q for q in train if not excluded.intersection(q['assertions'])],
        'pnew': [q for q in train if set(q['assertions']) <= set(probe_ids)],
    }
    recon_ids = {'p128': sorted(gate_ids), 'pall': sorted(atomic.keys() - excluded),
                 'pnew-recon': probe_ids, 'ptrained-recon': control_ids}
    questions, samples = {}, {}
    for name in (*qa, 'pnew-recon', 'ptrained-recon'):
        original = [dict(q, dataset=name) for q in qa.get(name, [])]
        grading = name.endswith('-recon')
        recon = []
        for ident in recon_ids.get(name, []):
            item = dict(atomic[ident], id='recon-' + ident, dataset=name, q=RECON[atomic[ident]['language']])
            if not grading:
                item.update(type='重建', required=[records[ident]['fields'][0][0]], alternatives=[[]], errors=[])
            recon.append(item)
        questions[name] = original + recon
        repeated = list(islice(cycle(recon), len(original))) if recon and not grading else recon
        rows = []
        for q in original + repeated:
            support = list(q['assertions'])
            if q['type'] in ('作用域内应用', '作用域外不应用'):
                support.append(records[support[0]]['root_id'])
            rows.append({'id': q['id'], 'support': support, 'distractors': []})
        samples[name] = rows
    used = {i for rows in samples.values() for sample in rows for i in sample['support']}
    counts = {
        'probe_by_language': {lang: len(ids) for lang, ids in drawn.items()},
        'probe_pairs': len(pairs), 'trained_pairs': len(control_pairs),
        'skipped_near_duplicates': len(skipped), 'excluded_assertions': len(excluded),
        'excluded_roots': len(excluded_roots),
        'questions': {name: len(items) for name, items in questions.items()},
        'samples': {name: len(rows) for name, rows in samples.items()},
        'pnew_by_type': dict(Counter(q['type'] for q in questions['pnew'])),
    }
    split = {'seed': SEED, 'probe_ids': probe_ids, 'pairs': pairs, 'trained_control_ids': control_ids,
             'trained_control_pairs': control_pairs, 'excluded_assertion_ids': sorted(excluded),
             'excluded_root_ids': sorted(excluded_roots), 'skipped_near_duplicates': skipped, 'counts': counts}
    dst.mkdir(parents=True, exist_ok=True)
    for name, data in (('questions', questions), ('samples', samples), ('records', {i: records[i] for i in sorted(used)}),
                       ('split', split)):
        write_json(dst / f'{name}.json', data)
    return counts


def add_se_control(root):
    questions_path, split_path = (root / f'{name}.json' for name in ('questions', 'split'))
    questions = json.loads(questions_path.read_text())
    if 'ptrained-se-recon' in questions:
        return
    split = json.loads(split_path.read_text())
    samples = json.loads((root / 'samples.json').read_text())['pall']
    probes = set(split['probe_ids'])
    threads = {ident.rsplit('-', 1)[0] for ident in probes}
    excluded = probes | set(split['excluded_assertion_ids']) | set(split['trained_control_ids'])
    candidates = sorted({row['support'][0] for row in samples if row['id'].startswith('recon-se-')
                         and row['support'][0] not in excluded and row['support'][0].rsplit('-', 1)[0] not in threads})
    random.Random(20261119).shuffle(candidates)
    pairs, pending = [], {}
    for ident in candidates:
        domain = ident.split('-')[1]
        if domain in pending:
            pairs.append([pending.pop(domain), ident])
            if len(pairs) == 16:
                break
        else:
            pending[domain] = ident
    if len(pairs) != 16:
        raise ValueError('SE 训练对照不足 16 对')
    selected = set(chain.from_iterable(pairs))
    ids = [ident for ident in candidates if ident in selected]
    atomic = {q['assertions'][0]: q for q in questions['pall'] if q['type'] == '原子读取'}
    name = 'ptrained-se-recon'
    questions[name] = [dict(atomic[ident], id='recon-' + ident, dataset=name, q=RECON['en']) for ident in ids]
    if 'trained_se_control_ids' not in split:
        split.update(trained_se_control_ids=ids, trained_se_control_pairs=pairs)
        write_json(split_path, split)
    write_json(questions_path, questions)


def reconstruction_exposure(samples, steps, *, stream=False):
    from slot.data import training_batch

    return Counter(row['support'][0] for step in range(steps) for row in training_batch(samples, step, stream=stream)
                   if row['id'].startswith('recon-'))


def retention(nll):
    gap = nll['swap'] - nll['T4']
    return (nll['swap'] - nll['own']) / gap if gap else None


def pooled_metrics(rows, *, t4=False):
    """按目标 token 汇总同一集合内的 O、S、D、IR。"""
    rows = list(rows)
    tokens = sum(row['tokens'] for row in rows)
    totals = {k: sum(row['nll'][k] for row in rows) for k in ('own', 'swap', 'T4')}
    own, swap = (totals[k] / tokens for k in ('own', 'swap'))
    metrics = {'O': own, 'S': swap, 'D': (totals['swap'] - totals['own']) / tokens, 'IR': retention(totals)}
    if t4:
        metrics['T4'] = totals['T4'] / tokens
    return metrics


def ir(bridge, tokenizer, root, arm, checkpoint, *, name=None, sources=None, exposure=None, slot_check=None):
    """sources 将评估材料目录映射到组名及其配对键；IR 和特征缓存写入 root。"""
    import torch
    from eval.run_eval3 import SYS
    from slot.data import NUMBER_FIELD
    from slot.model import cached_features
    from slot.train import item_loss

    result = {'checkpoint': checkpoint.name, **bridge.load_checkpoint(checkpoint)}
    number = re.compile(NUMBER_FIELD, re.I)
    if name is not None and exposure is None:
        samples = json.loads((root / 'samples.json').read_text())['pall']
        exposure = reconstruction_exposure(samples, result['step'])
    baseline = (json.loads((root / f'ir-{arm}.json').read_text())
                if sources is None and name is not None and result['step'] == 500 else {})
    group_sources = {g: (folder, key) for folder, groups in (sources or {root: RECON_GROUPS}).items()
                     for g, key in groups.items()}
    loaded = None
    for group, (folder, pair_key) in group_sources.items():
        if name is None and group == 'ptrained-se-recon':
            continue
        if group in baseline:
            result[group] = baseline[group]
            continue
        if folder != loaded:
            records, questions, split = (json.loads((folder / f'{part}.json').read_text())
                                         for part in ('records', 'questions', 'split'))
            loaded = folder
        items = {q['assertions'][0]: q for q in questions[group]}
        rows = {}
        for pair in split[pair_key]:
            for own, swap in (pair, pair[::-1]):
                body = records[own]['fields'][0][0]
                item = dict(items[own], required=[body])
                spans = [m.span() for m in number.finditer(body)]
                nll, hits = {}, {}
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=bridge.base.device.type == 'cuda'):
                    for label, ident in (('own', own), ('swap', swap), ('T4', None), ('base', None)):
                        bridge.slots = bridge.encode(cached_features(bridge.base, tokenizer, records, [ident],
                                                                     root / 'features', bridge.encoding_lora)) if ident else None
                        if slot_check is not None and group == 'pnew-recon' and label == 'own' and not rows:
                            slots, bridge.slots = bridge.slots, None
                            result['slots_equal'] = all(torch.equal(a, b) for a, b in zip(
                                slots, slot_check(records, ident)))
                            bridge.slots = slots
                        system = source_system(records[own]) if label == 'T4' else SYS
                        losses, correct, offsets = item_loss(bridge, tokenizer, item, False, system=system, per_token=True)
                        bridge.slots = None
                        nll[label] = losses.sum().item()
                        if label == 'own':
                            numeric = [i for i, (a, b) in enumerate(offsets)
                                       if any(start < b and end > a for start, end in spans)]
                        if ident:
                            hits[label] = int(correct[numeric].sum().item())
                rows[own] = {'swap_id': swap, 'nll': nll, 'tokens': len(offsets), 'ir': retention(nll),
                             'numeric_tokens': len(numeric), 'numeric_correct': hits,
                             'numeric_accuracy': {k: hits[k] / len(numeric) if numeric else None for k in hits}}
        totals = {k: sum(row['nll'][k] for row in rows.values()) for k in ('own', 'swap', 'T4', 'base')}
        tokens = sum(row['tokens'] for row in rows.values())
        numeric = sum(row['numeric_tokens'] for row in rows.values())
        defined = [row['ir'] for row in rows.values() if row['ir'] is not None]
        result[group] = {'ir': retention(totals), 'median_record_ir': median(defined) if defined else None,
                        'mean_token_nll': {k: v / tokens for k, v in totals.items()}, 'numeric_tokens': numeric,
                        'numeric_accuracy': {k: sum(r['numeric_correct'][k] for r in rows.values()) / numeric
                                             if numeric else None for k in ('own', 'swap')}, 'records': rows}
        if group == 'heldout':
            if bridge.encoding_lora is not None:
                articles = defaultdict(list)
                for ident, row in rows.items():
                    articles[ident.rsplit('-', 1)[0]].append(row)
                result[group]['by_article'] = {article: pooled_metrics(selected, t4=True)
                                               for article, selected in articles.items()}
            by_language = {lang: [row for ident, row in rows.items() if items[ident]['language'] == lang]
                           for lang in RECON}
            result[group]['overall'] = pooled_metrics(rows.values(), t4=True)
            result[group]['by_language'] = {lang: pooled_metrics(selected, t4=True)
                                            for lang, selected in by_language.items()}
    if name is not None:
        for group in (g for g in RECON_GROUPS if g in group_sources):
            rows = result[group]['records']
            result[group]['overall'] = pooled_metrics(rows.values())
            result[group]['by_language'] = {lang: pooled_metrics(selected) for lang, is_se in (('法规', False), ('SE', True))
                                             if (selected := [row for ident, row in rows.items()
                                                              if ident.startswith('se-') == is_se])}
            if group != 'pnew-recon':
                for ident, row in rows.items():
                    row['reconstruction_exposure'] = exposure[ident]
        controls = [result[g]['records'].values() for g in ('ptrained-recon', 'ptrained-se-recon') if g in result]
        if controls:
            result['trained_controls'] = pooled_metrics(chain.from_iterable(controls))
    write_json(root / f'ir-{name or arm}.json', result)
    return result


if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser(description='发放 Rolling Parametric Memory Bridge v2.0 许可的旧开发材料')
    parser.add_argument('--release-development', type=Path, required=True)
    print(json.dumps(release_development(parser.parse_args().release_development)['counts'], ensure_ascii=False))
