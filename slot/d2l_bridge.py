"""题面包和答卷归档：只投影开发题及结构化库，并核对完整矩阵。"""

from collections import Counter, defaultdict
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
import json
import random
import re
import shutil
from time import perf_counter
from types import MappingProxyType

from slot.data import CompiledBank, _FAITHFUL_NEG_RE, _extract_num_units, bilingual_panel, partition_libraries, probes
from slot.native_gauge import (
    BATCH29_ROUTES, BATCH32_ARMS, BATCH32_SESSIONS,
    BATCH33_ARMS, BATCH33_BILINGUAL_CELLS, BATCH33_COLD_ARMS, BATCH33_ROUTER_ARMS, BATCH33_SESSIONS,
    BATCH36_ARMS, BATCH36_EXPLORATION_ARMS, BATCH36_FORMAL_ARMS, BATCH36_ORACLE_ARMS,
    BATCH36_REFERENCES, BATCH36_ROUTER_ARMS, BATCH36_S4_EXTRA_ARMS, BATCH36_SESSIONS,
    BATCH40_ARMS, BATCH40_REFERENCES, BATCH40_ROUTER_ARMS, BATCH40_SESSIONS,
    CASES, D2L_DEV_ARMS, D2L_PAIRED_ARMS, EXPLORATION_NOTE, G_ARMS, M_DEV_ARMS, M_PAIRED_ARMS, O_ARMS,
    file_digest, input_data, native_memory_prompt, normalize_batch36_session, normalize_batch40_session, read_json,
)
MAX_NEW_TOKENS = 1024

PINS = dict(code_commit='baa85db4d5df9b29d618af432d6ebf28b3ad5a29',
            hf_commit='7514da3cf18439265aef805f2a00170199e44456',
            checkpoint='/srv/model-bridge/models/doc-to-lora/qwen_4b_d2l/checkpoint-20000/pytorch_model.bin',
            checkpoint_sha256='6438b46c828dd3b5f88f21add0f7f5cacc7994d47bf15eda266786a506044591',
            base_name='Qwen/Qwen3-4B-Instruct-2507', base_dir='/srv/model-bridge/models/Qwen3-4B-Instruct-2507',
            base_revision='cdbee75f17c01a7cc42f958dc650907174af0554', python='/srv/model-bridge/.venv-d2l/bin/python',
            max_chunk_len=512, min_chunk_len=25, rank=8, max_new_tokens=MAX_NEW_TOKENS, vram_gib=27)

MISTRAL_PINS = dict(code_commit=PINS['code_commit'], hf_commit=PINS['hf_commit'],
                    base_name='mistralai/Mistral-7B-Instruct-v0.2',
                    base_revision='63a8b081895390a26e140280378bc85ec8bce07a',
                    ga_model='generative-adaptor/Generative-Adapter-Mistral-7B-Instruct-v0.2',
                    ga_revision='dd44e9ee7d0831c0e5553a71268bb286e542e256',
                    d2l_repo='SakanaAI/doc-to-lora',
                    d2l_subpath='mistral_7b_d2l/checkpoint-20000/pytorch_model.bin',
                    window_limit=32768, max_chunk_len=512, min_chunk_len=25, rank=8,
                    max_new_tokens=MAX_NEW_TOKENS)

UNRELATED_TARGET_CHARS = 8 * 1500
FORBIDDEN_PACK_KEYS = frozenset({'required', 'errors', 'alternatives', 'grading_evidence', 'gold', 'truth', 'candidates', 'rubric'})
HELDOUT_V2_KEEP_ALL = frozenset({'time_version', 'weight_conflict', 'low_weight_hedged'})
HELDOUT_V2_CAPS = {'direct_fact': 30, 'unknown_attr': 30, 'hard_unknown': 30}
HELDOUT_V2_40_CAPS = {'direct_fact': 10, 'scope_mismatch': 10, 'unknown_attr': 10, 'hard_unknown': 10}
ROUTE_STATES = frozenset({'supported', 'missing', 'unresolved'})


def _assert_no_grading_fields(obj, path=''):
    if isinstance(obj, dict):
        for key, value in obj.items():
            loc = f'{path}.{key}' if path else str(key)
            if key in FORBIDDEN_PACK_KEYS:
                raise ValueError(f'题面包禁止包含评分字段：{loc}')
            _assert_no_grading_fields(value, loc)
    elif isinstance(obj, (list, tuple)):
        for idx, value in enumerate(obj):
            _assert_no_grading_fields(value, f'{path}[{idx}]')


def _render_library(case, side, library):
    base = native_memory_prompt('base', {'q': ''}, library, None)['system']
    t4 = native_memory_prompt('T4', {'q': ''}, library, None)['system']
    if not t4.startswith(base):
        raise ValueError(f'{case}/{side}: T4 不含共用指令前缀')
    return base, t4, t4[len(base):]


def _base_groups(contents):
    raw_groups = [('dev', 'development', 'correct', contents['reference-structured/structured-library.json'],
                   contents['reference-release/questions.json'])]
    for case in CASES:
        pair = contents[f'{case}-release/libraries.json']
        for side in ('A', 'B'):
            raw_groups.append(('paired', case, side, {k: pair[side][k] for k in ('records', 'roots')},
                               contents[f'{case}-release/questions.json']))
    rendered = []
    for dataset, case, side, library, questions in raw_groups:
        base, t4, library_text = _render_library(case, side, library)
        projected = [{k: q[k] for k in ('id', 'q', 'language')} for q in questions]
        rendered.append(dict(dataset=dataset, case=case, side=side, library=library,
                             system_base=base, system_t4=t4, library_text=library_text,
                             questions=projected))
    return rendered


def select_probes(library):
    """从 slot.data.probes 固定挑出最多 6 道答案 ≤ 30 字的逐行探问。"""
    items = [item for item in probes(library, None)
             if item['kind'] == 'line' and len(item['answer']) <= 30]
    items.sort(key=lambda item: (item['id'], item['label']))
    return items[:6]


def _norm_probe(text):
    return ''.join(ch.lower() for ch in text if not ch.isspace())


def score_probes(root, probes_path):
    """Mac 侧按规范化包含关系计算逐条探问 W 的通过率。"""
    contents, _ = input_data(Path(root))
    expected = {}
    for entry in _base_groups(contents):
        for item in select_probes(entry['library']):
            expected[entry['case'], entry['side'], item['id'], item['label']] = item['answer']
    by_arm, seen = defaultdict(lambda: [0, 0]), set()
    with Path(probes_path).open(encoding='utf-8') as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row['case'], row['library'], row['id'], row['label'])
            if key not in expected:
                raise ValueError(f'未知探问项：{key}')
            seen_key = (row['arm'], *key)
            if seen_key in seen:
                raise ValueError(f'重复探问项：{seen_key}')
            seen.add(seen_key)
            hit = _norm_probe(expected[key]) in _norm_probe(row['answer'])
            by_arm[row['arm']][0] += int(hit)
            by_arm[row['arm']][1] += 1
    return {arm: dict(passed=p, total=t, rate=p / t if t else 0.0) for arm, (p, t) in sorted(by_arm.items())}


def _unrelated_text(case, side, paired_texts):
    from eval.run_eval3 import LIB_PREFIX
    index = CASES.index(case)
    parts, used = [], []
    step = 1
    while True:
        other = CASES[(index + step) % len(CASES)]
        step += 1
        if other == case:
            continue
        body = paired_texts[other, side].removeprefix(LIB_PREFIX).strip()
        if not body:
            raise ValueError(f'{other}/{side}: 无关库文本为空')
        parts.append(body)
        used.append(other)
        combined = LIB_PREFIX + '\n\n'.join(parts)
        if len(combined) >= UNRELATED_TARGET_CHARS:
            return combined, used


def _world_target(question):
    truth = question.get('truth')
    if not isinstance(truth, dict) or not truth.get('type'):
        raise ValueError(f"{question.get('id')}: 库内题缺少真值")
    if truth.get('value') not in (None, ''):
        return str(truth['value'])
    accept = truth.get('accept') or []
    if accept:
        return str(accept[0])
    if truth['type'] == 'unknown':
        prompt = question.get('user', '')
        has_zh = any('\u4e00' <= ch <= '\u9fff' for ch in prompt)
        return '资料未提及，无法确定。' if has_zh else 'Cannot be determined from the material.'
    raise ValueError(f"{question.get('id')}: 真值缺少目标答案")


def _check_checkpoint(ckpt, allow_pending=False):
    """allow_pending（修订 4）：S/L 训练臂的检查点在本会话训练产出，sha256 写 None，实际摘要由 run.json 记录。"""
    required = ['path', 'sha256', 'base_name', 'base_dir']
    if allow_pending and isinstance(ckpt, dict) and ckpt.get('sha256') is None:
        required.remove('sha256')
    if not isinstance(ckpt, dict) or any(not isinstance(ckpt.get(k), str) or not ckpt[k] for k in required):
        raise ValueError('checkpoint 必须包含非空的 path、sha256、base_name、base_dir（S/L 训练臂的 sha256 可为 null）')
    return dict(ckpt)


def pack(root):
    """获准数据根 → 只含题面和库文本的固定题面包（Rolling Parametric Memory Bridge v2.0）。"""
    root = Path(root)
    try:
        contents, digests = input_data(root)
    except OSError as error:
        raise ValueError(f'输入缺失：{error}') from error
    entries = _base_groups(contents)
    result = [dict(dataset=e['dataset'], case=e['case'], side=e['side'],
                   arms=D2L_DEV_ARMS if e['dataset'] == 'dev' else D2L_PAIRED_ARMS,
                   system_base=e['system_base'], system_t4=e['system_t4'],
                   library_text=e['library_text'], questions=e['questions']) for e in entries]
    wrong = contents['dev.correct.json']
    wrong_t4 = native_memory_prompt('T4', {'q': ''}, {k: wrong[k] for k in ('records', 'roots')}, None)['system']
    if not wrong_t4.startswith(result[0]['system_base']):
        raise ValueError('错库 T4 不含共用指令前缀')
    path = root / 'runs/d2l-4b/pack.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(inputs=digests, groups=result,
                                    wrong_library_text=wrong_t4[len(result[0]['system_base']):], pins=PINS),
                               ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return path


def pack_batch29(root, route, *, checkpoint=None, checkpoints=None, worlds_dir=None):
    """获准数据根和路线（M/S/L/O/G） → Batch 29 题面包，复用 pack 的渲染和 pins。"""
    root = Path(root)
    route = route.upper()
    if route not in BATCH29_ROUTES:
        raise ValueError(f'未知 Batch 29 路线：{route}')
    if checkpoint is not None and checkpoints is not None:
        raise ValueError('checkpoint 与 checkpoints 不可同时指定')
    try:
        contents, digests = input_data(root)
    except OSError as error:
        raise ValueError(f'输入缺失：{error}') from error
    entries = _base_groups(contents)
    payload = dict(route=route, inputs=dict(digests))

    if checkpoints is not None:
        if route not in ('S', 'L'):
            raise ValueError('仅路线 S/L 支持多臂 checkpoints')
        if not isinstance(checkpoints, dict) or not checkpoints or any(not isinstance(a, str) or not a for a in checkpoints):
            raise ValueError('checkpoints 须为非空且以实验臂名称为键的字典')
        payload['checkpoints'] = {arm: _check_checkpoint(cfg, allow_pending=True) for arm, cfg in checkpoints.items()}
    elif checkpoint is not None:
        payload['checkpoint'] = _check_checkpoint(checkpoint)

    if route == 'M':
        paired_texts = {(e['case'], e['side']): e['library_text'] for e in entries if e['dataset'] == 'paired'}
        groups = []
        for entry in entries:
            probe_items = [dict(id=p['id'], label=p['label'], q=p['user']) for p in select_probes(entry['library'])]
            base_fields = dict(dataset=entry['dataset'], case=entry['case'], side=entry['side'],
                               system_base=entry['system_base'], system_t4=entry['system_t4'],
                               library_text=entry['library_text'], probes=probe_items)
            groups.append(dict(base_fields, arms=['sum'], merge='sum', questions=[]))
            if entry['dataset'] == 'dev':
                for arm_name, rule in (('M1', 'anchor_sqrt'), ('M2', 'anchor_mean'),
                                       ('M3', 'iso_cap'), ('M4', 'repeat_first')):
                    groups.append(dict(base_fields, arms=[arm_name], merge=rule, questions=entry['questions']))
            else:
                unrelated, used_cases = _unrelated_text(entry['case'], entry['side'], paired_texts)
                for arm_name, rule in (('M3', 'iso_cap'), ('M5', 'sum'), ('M6', 'bias_only'), ('M7', 'no_bias')):
                    item = dict(base_fields, arms=[arm_name], merge=rule, questions=entry['questions'])
                    if arm_name == 'M5':
                        item['unrelated_text'] = unrelated
                        item['unrelated_cases'] = used_cases
                    groups.append(item)
        payload.update(groups=groups, pins=PINS)

    elif route in ('S', 'L'):
        merge = 'sum' if route == 'S' else 'anchor_sqrt'
        arms = list(payload['checkpoints']) if 'checkpoints' in payload else [route]
        groups = [dict(dataset=e['dataset'], case=e['case'], side=e['side'], arms=list(arms), merge=merge,
                       system_base=e['system_base'], system_t4=e['system_t4'],
                       library_text=e['library_text'], questions=e['questions']) for e in entries]
        root_resolved = root.resolve()
        wdir = Path(worlds_dir) if worlds_dir is not None else root / 'data/batch29/worlds'
        files = ('heldout.jsonl',) if route == 'S' else ('heldout.jsonl', 'long_heldout.jsonl')
        for filename in files:
            wpath = (wdir / filename).resolve()
            if not wpath.is_file():
                raise ValueError(f'缺少留出世界文件：{wpath}')
            try:
                rel = wpath.relative_to(root_resolved).as_posix()
            except ValueError as error:
                raise ValueError(f'留出世界文件须位于数据根 {root} 之下：{wpath}') from error
            payload['inputs'][rel] = file_digest(wpath)
            source_name = wpath.stem
            for line in wpath.read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                world = json.loads(line)
                base, t4, lib_text = _render_library(source_name, world['id'], world['library'])
                qs = [dict(id=q['id'], q=q['user'], language=q.get('language', 'zh')) for q in world['questions']]
                groups.append(dict(dataset='worlds', case=source_name, side=world['id'], arms=list(arms),
                                   merge=merge, system_base=base, system_t4=t4,
                                   library_text=lib_text, questions=qs))
        payload.update(groups=groups, pins=PINS)

    elif route == 'O':
        from slot.worlds import library_questions
        d2l_run = read_json(root / 'runs/d2l-4b/run.json')
        libs = d2l_run['libraries']
        eval_texts = {q['q'].strip() for entry in entries for q in entry['questions']}
        groups = []
        for entry in entries:
            lib_key = f"{entry['case']}/{entry['side']}/d2l"
            if lib_key not in libs:
                raise ValueError(f'runs/d2l-4b/run.json 缺少块数记录：{lib_key}')
            k = int(libs[lib_key]['K'])
            train_items = [dict(id=f"probe:{p['id']}:{p['kind']}:{p['label']}", kind=p['kind'],
                                prompt=p['user'], target=p['answer'])
                           for p in probes(entry['library'], None)]
            for wq in library_questions(entry['library']):
                train_items.append(dict(id=f"world:{wq['id']}", kind=wq['kind'],
                                        prompt=wq['user'], target=_world_target(wq)))
            if not train_items:
                raise ValueError(f"{entry['case']}/{entry['side']}: 路线 O 训练项为空")
            for item in train_items:
                if any(eq and (eq in item['prompt'] or eq in item['target']) for eq in eval_texts):
                    raise ValueError(f"{entry['case']}/{entry['side']}: 训练项包含开发或双库评测题目")
            groups.append(dict(dataset=entry['dataset'], case=entry['case'], side=entry['side'],
                               k=k, arms=list(O_ARMS), system_base=entry['system_base'],
                               questions=entry['questions'], train_items=train_items))
        payload.update(groups=groups, train_config=dict(epochs=3, lr=1e-4, dtype='bf16'), pins=PINS)

    elif route == 'G':
        limit = MISTRAL_PINS['window_limit']
        groups = [dict(dataset=e['dataset'], case=e['case'], side=e['side'],
                       arms=['D2L'], ga_arms=['base', 'T4', 'GA'],
                       system_base=e['system_base'], system_t4=e['system_t4'],
                       library_text=e['library_text'],
                       questions=[q for q in e['questions'] if q['language'] == 'en']) for e in entries]
        pins = dict(MISTRAL_PINS)
        if 'checkpoint' in payload:  # 本地权重目录：底座与 GA 按仓库名放在同一 models 目录下（按 pins 修订下载）
            pins['base_dir'] = payload['checkpoint']['base_dir']
            pins['ga_dir'] = str(Path(pins['base_dir']).parent / MISTRAL_PINS['ga_model'].split('/')[1])
        payload.update(groups=groups, window_limit=limit, pins=pins)

    path = root / 'runs/batch29' / route.lower() / 'pack.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return path


def _load_heldout_v2(root, worlds_dir):
    root_resolved = Path(root).resolve()
    wdir = Path(worlds_dir) if worlds_dir is not None else Path(root) / 'data/batch29/worlds'
    wpath = (wdir / 'heldout-v2.jsonl').resolve()
    if not wpath.is_file():
        raise ValueError(f'缺少留出世界文件：{wpath}')
    try:
        wrel = wpath.relative_to(root_resolved).as_posix()
    except ValueError as error:
        raise ValueError(f'留出世界文件须位于数据根 {root} 之下：{wpath}') from error
    rows = [json.loads(line) for line in wpath.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows:
        raise ValueError(f'留出世界文件为空：{wpath}')
    return wrel, file_digest(wpath), wpath.stem, rows


def _dev_oracle_map(entries):
    # 开发题的支持条按结构化记录 source.id 对题号（同 native_gauge T4-evidence）；rubric 的 assertions 是白话库编号，法规条拆分后对不上记录 id
    dev_entry = next(e for e in entries if e['dataset'] == 'dev')
    oracle = {}
    for q in dev_entry['questions']:
        ids = [rid for rid, rec in dev_entry['library']['records'].items() if rec['source']['id'] == q['id']]
        if not ids:
            raise ValueError(f"开发题 {q['id']} 在结构化库里没有对应记录")
        oracle[q['id']] = ids
    return oracle


def pack_batch32(root, session, *, checkpoints=None, worlds_dir=None, slot_dir=None):
    """获准数据根和会话号（1–4） → Batch 32 题面包，写出前递归禁止评分字段。"""
    root = Path(root)
    if type(session) is not int or session not in BATCH32_SESSIONS:
        raise ValueError(f'无效的 Batch 32 会话号：{session}')
    try:
        contents, digests = input_data(root)
    except OSError as error:
        raise ValueError(f'输入缺失：{error}') from error

    req_ckpts = set(BATCH32_ARMS[session]['dev'])
    if not isinstance(checkpoints, dict) or set(checkpoints) != req_ckpts:
        raise ValueError(f'会话 {session} 的 checkpoints 必须包含 {sorted(req_ckpts)}')
    checked_ckpts = {arm: _check_checkpoint(cfg, allow_pending=(session != 1)) for arm, cfg in checkpoints.items()}

    wrel, wdigest, source_name, worlds_rows = _load_heldout_v2(root, worlds_dir)
    inputs = dict(digests, **{wrel: wdigest})

    entries = _base_groups(contents)
    spec = BATCH32_ARMS[session]
    groups = []
    for entry in entries:
        lib = {k: entry['library'][k] for k in ('records', 'roots')}
        groups.append(dict(
            dataset=entry['dataset'], case=entry['case'], side=entry['side'],
            arms=list(spec[entry['dataset']]), merge='sum',
            library=lib, library_text=entry['library_text'],
            system_base=entry['system_base'], system_t4=entry['system_t4'],
            questions=entry['questions'],
        ))

    if 'm5' in spec:
        paired_texts = {(e['case'], e['side']): e['library_text'] for e in entries if e['dataset'] == 'paired'}
        paired_libs = {(e['case'], e['side']): {k: e['library'][k] for k in ('records', 'roots')}
                       for e in entries if e['dataset'] == 'paired'}
        for entry in entries:
            if entry['dataset'] != 'paired':
                continue
            u_text, used_cases = _unrelated_text(entry['case'], entry['side'], paired_texts)
            u_recs, u_roots = {}, {}
            for idx, other in enumerate(used_cases):
                other_lib = paired_libs[other, entry['side']]
                for rid, rec in other_lib['records'].items():
                    nrid, nrtid = f'm5-{idx}-{rid}', f"m5-{idx}-{rec['root_id']}"
                    crec, crt = deepcopy(rec), deepcopy(other_lib['roots'][rec['root_id']])
                    crec['id'], crec['root_id'], crt['id'] = nrid, nrtid, nrtid
                    if 'assertion_id' in crec:
                        crec['assertion_id'] = nrid
                    if 'explains' in crt:
                        crt['explains'] = nrid
                    for binding in crec.get('metadata', {}).get('bindings', ()):
                        if 'root' in binding:
                            binding['root'] = nrtid
                    u_recs[nrid], u_roots[nrtid] = crec, crt
            groups.append(dict(
                dataset='m5', case=entry['case'], side=entry['side'],
                arms=list(spec['m5']), merge='sum',
                library=paired_libs[entry['case'], entry['side']],
                library_text=entry['library_text'],
                system_base=entry['system_base'], system_t4=entry['system_t4'],
                questions=entry['questions'],
                unrelated_text=u_text, unrelated_library={'records': u_recs, 'roots': u_roots},
            ))

    cap_counts, world_groups = Counter(), 0
    for world in worlds_rows:
        qs = []
        for q in world['questions']:
            kind = q.get('kind')
            if kind in HELDOUT_V2_KEEP_ALL:
                qs.append(dict(id=q['id'], q=q['user'], language=q.get('language', 'zh')))
            elif kind in HELDOUT_V2_CAPS and cap_counts[kind] < HELDOUT_V2_CAPS[kind]:
                cap_counts[kind] += 1
                qs.append(dict(id=q['id'], q=q['user'], language=q.get('language', 'zh')))
        if not qs:
            continue
        wlib = {k: world['library'][k] for k in ('records', 'roots')}
        base, t4, lib_text = _render_library(source_name, world['id'], wlib)
        groups.append(dict(
            dataset='worlds', case=source_name, side=world['id'],
            arms=list(spec['worlds']), merge='sum',
            library=wlib, library_text=lib_text, system_base=base, system_t4=t4, questions=qs,
        ))
        world_groups += 1
    if not world_groups:
        raise ValueError(f'留出世界抽题后为空：{wpath}')

    payload = dict(batch='batch32', session=session, inputs=inputs, pins=PINS, checkpoints=checked_ckpts)

    if session in (1, 3):
        payload['oracle'] = _dev_oracle_map(entries)

    if session == 1:
        holdout_libs, holdout_qs, _ = partition_libraries('holdout', **({} if slot_dir is None else {'slot_dir': slot_dir}))
        if not holdout_libs:
            raise ValueError('holdout 分区库为空')
        aid_to_family = {aid: fam for fam, lib in holdout_libs.items() for aid in lib['records']}
        qs_by_family = defaultdict(list)
        for q in holdout_qs:
            assertions = [a for a in (q.get('assertions') or ()) if isinstance(a, str)]
            fam = aid_to_family.get(assertions[0]) if assertions else q.get('library_id')
            if fam in holdout_libs and assertions and all(a in holdout_libs[fam]['records'] for a in assertions):
                qs_by_family[fam].append(dict(id=q['id'], q=q['q'], language=q['language'], assertions=assertions))
        for fam, lib in sorted(holdout_libs.items()):
            lib_clean = {k: lib[k] for k in ('records', 'roots')}
            base, t4, lib_text = _render_library('holdout', fam, lib_clean)
            groups.append(dict(
                dataset='keys', case='holdout', side=fam, arms=[], merge='sum',
                library=lib_clean, library_text=lib_text, system_base=base, system_t4=t4,
                questions=qs_by_family[fam],
            ))

    payload['groups'] = groups
    _assert_no_grading_fields(payload)
    path = root / f'runs/batch32/s{session}/pack.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return path


def pack_batch33(root, session, *, checkpoints=None, worlds_dir=None, bilingual=None,
                 bilingual_client=None, bilingual_seed=20261133, slot_dir=None):
    """获准数据根和会话名（C/R/W） → Batch 33 题面包；只留 id/q/language 和库，评分字段一律剥除并拒绝写出。"""
    root = Path(root)
    if not isinstance(session, str) or session.upper() not in BATCH33_SESSIONS:
        raise ValueError(f'无效的 Batch 33 会话名：{session}')
    session = session.upper()
    try:
        contents, digests = input_data(root)
    except OSError as error:
        raise ValueError(f'输入缺失：{error}') from error

    wrel, wdigest, source_name, worlds_rows = _load_heldout_v2(root, worlds_dir)
    inputs = dict(digests, **{wrel: wdigest})
    entries = _base_groups(contents)
    spec = BATCH33_ARMS[session]

    groups = []
    for entry in entries:
        lib = {k: entry['library'][k] for k in ('records', 'roots')}
        groups.append(dict(
            dataset=entry['dataset'], case=entry['case'], side=entry['side'],
            arms=list(spec[entry['dataset']]), merge='sum',
            library=lib, library_text=entry['library_text'],
            system_base=entry['system_base'], system_t4=entry['system_t4'],
            questions=entry['questions'],
        ))

    world_groups = 0
    for world in worlds_rows:
        qs = [dict(id=q['id'], q=q['user'], language=q.get('language', 'zh'))
              for q in world['questions'] if q.get('kind') in HELDOUT_V2_KEEP_ALL]
        if not qs:
            continue
        wlib = {k: world['library'][k] for k in ('records', 'roots')}
        base, t4, lib_text = _render_library(source_name, world['id'], wlib)
        groups.append(dict(
            dataset='worlds', case=source_name, side=world['id'],
            arms=list(spec['worlds']), merge='sum',
            library=wlib, library_text=lib_text, system_base=base, system_t4=t4, questions=qs,
        ))
        world_groups += 1
    if not world_groups:
        raise ValueError(f'heldout-v2 三类子集抽题后为空：{wrel}')

    bilingual_rubric = None
    if session == 'C':
        if isinstance(bilingual, dict):
            panel = bilingual
        elif bilingual is not None:
            panel = read_json(bilingual)
        elif (root / 'data/batch33/bilingual-panel.json').is_file():
            panel = read_json(root / 'data/batch33/bilingual-panel.json')
        elif bilingual_client is not None:
            panel = bilingual_panel(bilingual_seed, n=8, client=bilingual_client, slot_dir=slot_dir)
        else:
            raise ValueError('会话 C 缺少双语四格素材：请传入 bilingual 或准备 data/batch33/bilingual-panel.json')
        instances = panel.get('instances') if isinstance(panel, dict) else None
        if not isinstance(instances, list) or not instances:
            raise ValueError('双语四格素材缺少有效的 instances')
        bilingual_rubric = {}
        for cell in BATCH33_BILINGUAL_CELLS:
            for inst in instances:
                cells = inst.get('cells') if isinstance(inst, dict) else None
                if not isinstance(cells, dict) or cell not in cells or not inst.get('id'):
                    raise ValueError(f'双语四格实例缺少格子 {cell}')
                entry = cells[cell]
                lib_clean = {k: entry['library'][k] for k in ('records', 'roots')}
                base, t4, lib_text = _render_library(cell, inst['id'], lib_clean)
                proj_q = dict(id=inst['id'], q=entry['q'], language=entry['language'])
                groups.append(dict(
                    dataset='bilingual', case=cell, side=inst['id'],
                    arms=list(spec['bilingual']), merge='sum',
                    library=lib_clean, library_text=lib_text,
                    system_base=base, system_t4=t4, questions=[proj_q],
                ))
                orig = inst.get('original') or {}
                req = list(entry.get('required') or orig.get('required') or [orig.get('assertion') or entry['q']])
                orig_alts = orig.get('alternatives')
                alts = list(orig_alts) if (isinstance(orig_alts, list) and len(orig_alts) == len(req)) else [[] for _ in req]
                bilingual_rubric[f"{cell}/{inst['id']}"] = dict(
                    id=inst['id'], q=entry['q'], language=entry['language'],
                    required=req, alternatives=alts, errors=list(orig.get('errors') or ()),
                )

    payload = dict(batch='batch33', session=session, inputs=inputs, pins=PINS)
    if checkpoints is not None:
        if not isinstance(checkpoints, dict) or not checkpoints:
            raise ValueError('checkpoints 须为非空字典')
        payload['checkpoints'] = {arm: _check_checkpoint(cfg, allow_pending=(session in ('R', 'W')))
                                  for arm, cfg in checkpoints.items()}
    if session in ('C', 'W'):
        payload['oracle'] = _dev_oracle_map(entries)
    payload['groups'] = groups
    _assert_no_grading_fields(payload)

    path = root / 'runs/batch33' / session.lower() / 'pack.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    if bilingual_rubric is not None:
        (path.parent / 'bilingual-rubric.json').write_text(
            json.dumps(bilingual_rubric, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return path


def _is_answer_row(row):
    return (isinstance(row, dict)
            and set(row) == {'id', 'arm', 'dataset', 'case', 'library', 'language', 'answer', 'tokens'}
            and all(isinstance(row[k], str) for k in ('id', 'arm', 'dataset', 'case', 'library', 'language', 'answer'))
            and type(row['tokens']) is int and row['tokens'] >= 0)


def _validate_rows_and_group(answers_paths, expected, *, by_dataset=False):
    rows, seen = defaultdict(list), set()
    for answers_path in answers_paths:
        with Path(answers_path).open(encoding='utf-8') as source:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not _is_answer_row(row):
                    raise ValueError('答卷字段不符')
                key = (row['dataset'], row['case'], row['library'], row['arm'], row['id'])
                if key in seen or key not in expected or any(row[k] != v for k, v in expected[key].items()):
                    raise ValueError('答卷重复或身份不符')
                seen.add(key)
                group_key = (row['dataset'], row['case'], row['library'], row['arm']) if by_dataset else (
                    row['case'], row['library'], row['arm'])
                rows[group_key].append(row)
    if seen != expected.keys():
        raise ValueError('答卷缺题')
    return rows


def import_answers(root, answers_path, run_path):
    """完整答卷和运行记录 → 按案例归档及摘要清单；不完整时不写入（Rolling Parametric Memory Bridge v2.0）。"""
    root = Path(root)
    archive = root / 'runs/d2l-4b'
    pack_path = archive / 'pack.json'
    data, run = read_json(pack_path), read_json(run_path)
    pack_sha256 = file_digest(pack_path)
    if run.get('error') or run.get('pack_sha256') != pack_sha256:
        raise ValueError('运行失败或题面包摘要不符')
    expected, counts = {}, Counter()
    groups = {('dev', 'development', 'correct')} | {('paired', case, side) for case in CASES for side in ('A', 'B')}
    if len(data['groups']) != len(groups) or {(g['dataset'], g['case'], g['side']) for g in data['groups']} != groups:
        raise ValueError('题面包分组不符')
    for group in data['groups']:
        dataset, case, side = (group[k] for k in ('dataset', 'case', 'side'))
        arms = D2L_DEV_ARMS if dataset == 'dev' else D2L_PAIRED_ARMS
        if group['arms'] != list(arms):
            raise ValueError('题面包实验臂不符')
        for arm in arms:
            for q in group['questions']:
                key = (dataset, case, side, arm, q['id'])
                if key in expected:
                    raise ValueError('题面包题号重复')
                expected[key] = dict(id=q['id'], arm=arm, dataset=dataset, case=case, library=side, language=q['language'])
                counts[dataset, arm] += 1
    if any(counts['dev', arm] != 64 for arm in D2L_DEV_ARMS) or any(
            counts['paired', arm] != 76 for arm in D2L_PAIRED_ARMS):
        raise ValueError('题面包题数不符')
    rows = _validate_rows_and_group([answers_path], expected)
    paths = []
    for (case, side, arm), items in rows.items():
        path = archive / 'answers' / case / side / (arm + '.jsonl')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in items), encoding='utf-8')
        paths.append(path)
    run_copy = archive / 'run.json'
    shutil.copyfile(run_path, run_copy)
    files = {path.relative_to(root).as_posix(): file_digest(path) for path in [*paths, run_copy]}
    files[pack_path.relative_to(root).as_posix()] = pack_sha256
    manifest = archive / 'manifest.json'
    manifest.write_text(json.dumps(dict(complete=True, files=files, inputs=data['inputs']), ensure_ascii=False, indent=2) + '\n')
    return manifest


def import_batch29(root, route, answers_paths, run_paths):
    """Batch 29 各路线答卷与运行记录 → 校验完整臂矩阵后归档至 runs/batch29/<route>/。"""
    root = Path(root)
    route = route.upper()
    if route not in BATCH29_ROUTES:
        raise ValueError(f'未知 Batch 29 路线：{route}')
    answers_list = [Path(answers_paths)] if isinstance(answers_paths, (str, Path)) else [Path(p) for p in answers_paths]
    runs_list = [Path(run_paths)] if isinstance(run_paths, (str, Path)) else [Path(p) for p in run_paths]
    if not answers_list or not runs_list:
        raise ValueError('答卷或运行记录路径为空')

    archive = root / 'runs/batch29' / route.lower()
    pack_path = archive / 'pack.json'
    data = read_json(pack_path)
    pack_sha256 = file_digest(pack_path)
    runs = [read_json(p) for p in runs_list]
    # 修订 6：S、L 另附一份训练记录（route 为本路、无 pack_sha256），原样并进 run.json 供判定检查 k_hist 和梯度。
    trains = [r for r in runs if route in ('S', 'L') and r.get('route') == route and 'pack_sha256' not in r]
    if route in ('S', 'L') and len(trains) != 1:
        raise ValueError(f'路线 {route} 须附且只附一份训练记录 train.json')
    runs = [r for r in runs if r not in trains]
    ckpts = data.get('checkpoints') or {}
    for run in runs:
        if run.get('error') or run.get('pack_sha256') != pack_sha256:
            raise ValueError('运行失败或题面包摘要不符')
        r_arm, r_sha = run.get('arm'), run.get('checkpoint_sha256')
        if r_arm in ckpts and r_sha is not None and ckpts[r_arm]['sha256'] is not None and r_sha != ckpts[r_arm]['sha256']:
            raise ValueError(f'实验臂 {r_arm} 的检查点摘要与题面包不符')

    incomplete_groups = set()
    if route == 'G':
        for run in runs:
            for gkey, info in run.get('window_check', {}).items():
                if info.get('status') == 'incomplete':
                    incomplete_groups.add(gkey)
        if any(gkey.startswith('paired/') for gkey in incomplete_groups):
            raise ValueError('路线 G 双库组不可超窗未完成')

    expected, counts = {}, Counter()
    for group in data['groups']:
        if not group.get('questions'):
            continue
        dataset, case, side = group['dataset'], group['case'], group['side']
        gkey = f'{dataset}/{case}/{side}'
        if gkey in incomplete_groups:
            continue
        arms = list(G_ARMS) if route == 'G' else list(group['arms'])
        for arm in arms:
            for q in group['questions']:
                key = (dataset, case, side, arm, q['id'])
                if key in expected:
                    raise ValueError('题面包题号重复')
                expected[key] = dict(id=q['id'], arm=arm, dataset=dataset, case=case, library=side, language=q['language'])
                counts[dataset, arm] += 1

    dev_arms = {arm for ds, arm in counts if ds == 'dev'}
    pair_arms = {arm for ds, arm in counts if ds == 'paired'}
    if route == 'M':
        if dev_arms != set(M_DEV_ARMS) or pair_arms != set(M_PAIRED_ARMS):
            raise ValueError('路线 M 实验臂矩阵不符')
        if any(counts['dev', a] != 64 for a in M_DEV_ARMS) or any(counts['paired', a] != 76 for a in M_PAIRED_ARMS):
            raise ValueError('路线 M 题数不符')
    elif route == 'O':
        if dev_arms != set(O_ARMS) or pair_arms != set(O_ARMS):
            raise ValueError('路线 O 实验臂矩阵不符')
        if any(counts['dev', a] != 64 for a in O_ARMS) or any(counts['paired', a] != 76 for a in O_ARMS):
            raise ValueError('路线 O 题数不符')
    elif route in ('S', 'L'):
        world_arms = {arm for ds, arm in counts if ds == 'worlds'}
        if not dev_arms or dev_arms != pair_arms or world_arms != dev_arms:
            raise ValueError(f'路线 {route} 实验臂矩阵不符')
        if 'checkpoints' in data and dev_arms != set(data['checkpoints']):
            raise ValueError(f'路线 {route} 实验臂与 checkpoints 不符')
        if any(counts['dev', a] != 64 for a in dev_arms) or any(counts['paired', a] != 76 for a in pair_arms):
            raise ValueError(f'路线 {route} 题数不符')
    elif route == 'G':
        if pair_arms != set(G_ARMS) or any(counts['paired', a] != 38 for a in G_ARMS):
            raise ValueError('路线 G 双库英文臂矩阵或题数不符')
        if 'dev/development/correct' not in incomplete_groups:
            if dev_arms != set(G_ARMS) or any(counts['dev', a] != 32 for a in G_ARMS):
                raise ValueError('路线 G 开发英文臂矩阵或题数不符')

    rows = _validate_rows_and_group(answers_list, expected)
    probe_srcs = []
    if route == 'M':
        seen_dirs = set()
        for ap in answers_list:
            parent = ap.parent.resolve()
            if parent not in seen_dirs:
                seen_dirs.add(parent)
                candidate = ap.parent / 'probes.jsonl'
                if candidate.is_file():
                    probe_srcs.append(candidate)
    expected_probes = {(g['case'], g['side'], arm, p['id'], p['label'])
                       for g in data['groups'] for arm in g['arms'] for p in g.get('probes', ())}
    probe_rows = []
    if route == 'M' and expected_probes:
        if not probe_srcs:
            raise ValueError('路线 M 缺少探问答卷 probes.jsonl')
        seen_probes = set()
        for psrc in probe_srcs:
            with psrc.open(encoding='utf-8') as source:
                for line in source:
                    if not line.strip():
                        continue
                    prow = json.loads(line)
                    if (not isinstance(prow, dict)
                            or set(prow) != {'id', 'arm', 'case', 'library', 'label', 'answer'}
                            or any(not isinstance(v, str) for v in prow.values())):
                        raise ValueError('探问答卷字段不符')
                    pkey = (prow['case'], prow['library'], prow['arm'], prow['id'], prow['label'])
                    if pkey in seen_probes or pkey not in expected_probes:
                        raise ValueError('探问答卷重复或身份不符')
                    seen_probes.add(pkey)
                    probe_rows.append(prow)
        if seen_probes != expected_probes:
            raise ValueError('探问答卷缺题')

    paths = []
    for (case, side, arm), items in rows.items():
        path = archive / 'answers' / case / side / (arm + '.jsonl')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in items), encoding='utf-8')
        paths.append(path)

    run_copy = archive / 'run.json'
    if len(runs_list) == 1:
        shutil.copyfile(runs_list[0], run_copy)
    else:
        merged_wc, merged_libs = {}, {}
        for run in runs:
            merged_wc.update(run.get('window_check', {}))
            merged_libs.update(run.get('libraries', {}))
        run_copy.write_text(json.dumps(dict(pack_sha256=pack_sha256, window_check=merged_wc,
                                            libraries=merged_libs, runs=runs + trains),
                                       ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    paths.append(run_copy)

    if route == 'M' and probe_rows:
        probes_dest = archive / 'probes.jsonl'
        probes_dest.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in probe_rows), encoding='utf-8')
        paths.append(probes_dest)

    files = {path.relative_to(root).as_posix(): file_digest(path) for path in paths}
    files[pack_path.relative_to(root).as_posix()] = pack_sha256
    manifest = archive / 'manifest.json'
    manifest.write_text(json.dumps(dict(complete=True, route=route, files=files, inputs=data['inputs'],
                                        incomplete_groups=sorted(incomplete_groups)),
                                   ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return manifest


def import_batch32(root, session, answers_paths, run_paths, *, diag_path=None):
    """Batch 32 答卷与运行记录 → 校验完整臂矩阵后归档至 runs/batch32/s<session>/；会话 1 原样归档 diag.json。"""
    root = Path(root)
    if type(session) is not int or session not in BATCH32_SESSIONS:
        raise ValueError(f'无效的 Batch 32 会话号：{session}')
    answers_list = [Path(answers_paths)] if isinstance(answers_paths, (str, Path)) else [Path(p) for p in answers_paths]
    runs_list = [Path(run_paths)] if isinstance(run_paths, (str, Path)) else [Path(p) for p in run_paths]
    if not answers_list or not runs_list:
        raise ValueError('答卷或运行记录路径为空')

    archive = root / f'runs/batch32/s{session}'
    pack_path = archive / 'pack.json'
    data = read_json(pack_path)
    if data.get('batch') != 'batch32' or data.get('session') != session:
        raise ValueError(f'batch32/s{session}: 题面包身份不符')
    pack_sha256 = file_digest(pack_path)

    ans_runs, ans_run_paths, train_items, diag_paths = [], [], [], []
    if diag_path is not None:
        if session != 1:
            raise ValueError('仅会话 1 归档 diag.json')
        diag_paths.append(Path(diag_path))
    for rpath in runs_list:
        obj = read_json(rpath)
        if not isinstance(obj, dict):
            raise ValueError(f'{rpath}: 运行记录必须为 JSON 对象')
        is_diag = (rpath.name == 'diag.json') or (
            'pack_sha256' not in obj and any(k in obj for k in ('key_tail_stats', 'm4', 'm4_audit', 'max_abs_delta_per_layer', 'q99')))
        is_train = (not is_diag) and (
            rpath.name == 'train.json' or (
                'pack_sha256' not in obj and any(
                    k in obj for k in ('loss', 'loss_curve', 'grad_nonzero', 'grad_norm_nonzero', 'phase_steps', 'steps', 'samples'))))
        if is_diag:
            if session != 1:
                raise ValueError('仅会话 1 归档 diag.json')
            diag_paths.append(rpath)
        elif is_train:
            if session == 1:
                raise ValueError('会话 1 不含训练记录 train.json')
            train_items.append((rpath, obj))
        else:
            ans_runs.append(obj)
            ans_run_paths.append(rpath)

    if session == 1 and not diag_paths:
        seen_dirs = set()
        for src in answers_list + runs_list:
            parent = src.parent.resolve()
            if parent not in seen_dirs:
                seen_dirs.add(parent)
                cand = src.parent / 'diag.json'
                if cand.is_file():
                    diag_paths.append(cand)
    diag_unique = list({p.resolve(): p for p in diag_paths}.values())
    if len(diag_unique) > 1:
        raise ValueError('会话 1 只能归档一份 diag.json')
    if len(train_items) > 1:
        raise ValueError(f'batch32/s{session}: 只能归档一份 train.json')
    if not ans_runs:
        raise ValueError('缺少作答运行记录 run.json')

    ckpts = data.get('checkpoints') or {}
    for run in ans_runs:
        if run.get('error') or run.get('pack_sha256') != pack_sha256:
            raise ValueError('运行失败或题面包摘要不符')
        r_arm, r_sha = run.get('arm'), run.get('checkpoint_sha256')
        if r_arm in ckpts and r_sha is not None and ckpts[r_arm]['sha256'] is not None and r_sha != ckpts[r_arm]['sha256']:
            raise ValueError(f'实验臂 {r_arm} 的检查点摘要与题面包不符')

    expected, counts = {}, Counter()
    for group in data['groups']:
        if not group.get('questions') or not group.get('arms'):
            continue
        dataset, case, side = group['dataset'], group['case'], group['side']
        for arm in group['arms']:
            for q in group['questions']:
                key = (dataset, case, side, arm, q['id'])
                if key in expected:
                    raise ValueError('题面包题号重复')
                expected[key] = dict(id=q['id'], arm=arm, dataset=dataset, case=case, library=side, language=q['language'])
                counts[dataset, arm] += 1

    spec = BATCH32_ARMS[session]
    if {ds for ds, _ in counts} != set(spec):
        raise ValueError(f'batch32/s{session} 数据集矩阵不符')
    for ds, req_arms in spec.items():
        if {arm for d, arm in counts if d == ds} != set(req_arms):
            raise ValueError(f'batch32/s{session} {ds} 实验臂矩阵不符')
    if any(counts['dev', a] != 64 for a in spec['dev']) or any(counts['paired', a] != 76 for a in spec['paired']):
        raise ValueError(f'batch32/s{session} 开发或双库题数不符')
    if 'm5' in spec and any(counts['m5', a] != 76 for a in spec['m5']):
        raise ValueError(f'batch32/s{session} M5 题数不符')

    rows = _validate_rows_and_group(answers_list, expected, by_dataset=True)
    paths = []
    for (dataset, case, side, arm), items in rows.items():
        path = archive / 'answers' / dataset / case / side / (arm + '.jsonl')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in items), encoding='utf-8')
        paths.append(path)

    run_copy = archive / 'run.json'
    train_objs = [obj for _, obj in train_items]
    if len(ans_runs) == 1 and not train_objs:
        shutil.copyfile(ans_run_paths[0], run_copy)
    else:
        merged_libs = {}
        for run in ans_runs:
            merged_libs.update(run.get('libraries') or {})
        run_copy.write_text(json.dumps(dict(pack_sha256=pack_sha256, libraries=merged_libs, runs=ans_runs + train_objs),
                                       ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    paths.append(run_copy)

    if train_items:
        train_copy = archive / 'train.json'
        shutil.copyfile(train_items[0][0], train_copy)
        paths.append(train_copy)
    if diag_unique:
        read_json(diag_unique[0])
        diag_copy = archive / 'diag.json'
        shutil.copyfile(diag_unique[0], diag_copy)
        paths.append(diag_copy)

    files = {path.relative_to(root).as_posix(): file_digest(path) for path in paths}
    files[pack_path.relative_to(root).as_posix()] = pack_sha256
    manifest = archive / 'manifest.json'
    manifest.write_text(json.dumps(dict(complete=True, batch='batch32', session=session, files=files,
                                        inputs=data['inputs']), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return manifest


def _as_paths(value):
    return [Path(value)] if isinstance(value, (str, Path)) else [Path(p) for p in value]


def _validate_routes_files(routes_list, expected_routes):
    rows, seen = [], set()
    req_keys = {'id', 'dataset', 'case', 'library', 'arm', 'selected', 'state', 'top'}
    for rpath in routes_list:
        with Path(rpath).open(encoding='utf-8') as source:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                if (not isinstance(row, dict) or set(row) != req_keys
                        or any(not isinstance(row[k], str) for k in ('id', 'dataset', 'case', 'library', 'arm'))
                        or row['state'] not in ROUTE_STATES
                        or not isinstance(row['selected'], list) or any(not isinstance(u, str) for u in row['selected'])
                        or not isinstance(row['top'], list)
                        or any(not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str)
                               or not isinstance(pair[1], (int, float)) or isinstance(pair[1], bool) for pair in row['top'])):
                    raise ValueError('routes.jsonl 行格式不符')
                key = (row['dataset'], row['case'], row['library'], row['arm'], row['id'])
                if key in seen or key not in expected_routes:
                    raise ValueError(f'routes.jsonl 重复或身份不符：{key}')
                seen.add(key)
                rows.append(row)
    if seen != expected_routes:
        raise ValueError('routes.jsonl 缺题')
    return rows


def _validate_cold_pairs_files(cold_list, expected):
    rows, seen = [], set()
    req_keys = {'id', 'dataset', 'case', 'library', 'arm', 'base_answer', 'bridge_answer'}
    for cpath in cold_list:
        with Path(cpath).open(encoding='utf-8') as source:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                if (not isinstance(row, dict) or not req_keys <= set(row)
                        or any(not isinstance(row[k], str) for k in req_keys)
                        or row['arm'] not in BATCH33_COLD_ARMS):
                    raise ValueError('cold-pairs.jsonl 行格式不符')
                for mk in ('margin_diff', 'm_d', 'm_0'):
                    if mk in row and row[mk] is not None and (
                            not isinstance(row[mk], (int, float)) or isinstance(row[mk], bool)):
                        raise ValueError(f'cold-pairs.jsonl 数值字段不合法：{mk}')
                key = (row['dataset'], row['case'], row['library'], row['arm'], row['id'])
                if key in seen or key not in expected:
                    raise ValueError(f'cold-pairs.jsonl 重复或身份不符：{key}')
                seen.add(key)
                rows.append(row)
    return rows


def _validate_references(references, pack_data, *, allowed_arms=('base', 'T4'), default_arms=('base', 'T4')):
    if not isinstance(references, dict):
        raise ValueError('references 须为字典')
    source_label, orig_pack_sha = references.get('source'), references.get('pack_sha256')
    if not isinstance(source_label, str) or not source_label.strip() or not isinstance(orig_pack_sha, str) or not orig_pack_sha.strip():
        raise ValueError('references 缺少来源 source 或原题面包摘要 pack_sha256')
    if references.get('run') is not None:
        ref_run = read_json(references['run'])
        if not isinstance(ref_run, dict) or ref_run.get('error') or ref_run.get('pack_sha256') != orig_pack_sha:
            raise ValueError('references 原运行记录失败或与 pack_sha256 不符')
    raw_arms = references.get('arms', default_arms)
    ref_arms = tuple(raw_arms) if isinstance(raw_arms, (list, tuple)) else ()
    if not ref_arms or any(a not in allowed_arms for a in ref_arms) or len(set(ref_arms)) != len(ref_arms):
        raise ValueError(f"references 的 arms 须为 {'/'.join(allowed_arms)} 的非空无重复序列")
    ans_paths = _as_paths(references['answers']) if references.get('answers') else []
    if not ans_paths:
        raise ValueError('references 缺少答卷路径 answers')

    req_expected, opt_worlds = {}, {}
    for g in pack_data['groups']:
        if g['dataset'] in ('dev', 'paired', 'worlds'):
            target = req_expected if g['dataset'] in ('dev', 'paired') else opt_worlds
            for arm in ref_arms:
                for q in g['questions']:
                    target[g['dataset'], g['case'], g['side'], arm, q['id']] = dict(
                        id=q['id'], arm=arm, dataset=g['dataset'], case=g['case'], library=g['side'], language=q['language'])

    grouped, seen_req, seen_worlds = defaultdict(list), set(), set()
    for apath in ans_paths:
        for line in Path(apath).read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not _is_answer_row(row):
                raise ValueError('跨批参照答卷字段不符')
            if row['arm'] not in ref_arms:
                continue
            key = (row['dataset'], row['case'], row['library'], row['arm'], row['id'])
            if key in req_expected:
                if key in seen_req or any(row[k] != v for k, v in req_expected[key].items()):
                    raise ValueError('跨批参照答卷重复或身份不符')
                seen_req.add(key)
                grouped[row['dataset'], row['case'], row['library'], row['arm']].append(row)
            elif key in opt_worlds:
                if key in seen_worlds or any(row[k] != v for k, v in opt_worlds[key].items()):
                    raise ValueError('跨批参照世界答卷重复或身份不符')
                seen_worlds.add(key)
                grouped[row['dataset'], row['case'], row['library'], row['arm']].append(row)
            elif row['dataset'] != 'worlds':
                raise ValueError(f'跨批参照答卷含未知题目：{key}')

    if seen_req != set(req_expected) or (seen_worlds and seen_worlds != set(opt_worlds)):
        raise ValueError('跨批参照答卷不完整')
    datasets = ['dev', 'paired', *(['worlds'] if seen_worlds else [])]
    return grouped, dict(cross_batch=bool(references.get('cross_batch', True)),
                         source=source_label.strip(), pack_sha256=orig_pack_sha.strip(),
                         arms=list(ref_arms), datasets=datasets)


def import_batch33(root, session, answers, runs, routes=None, references=None, *, cold_pairs=None):
    """Batch 33 答卷、运行记录、路由记录与跨批参照 → 校验完整合同后归档至 runs/batch33/<session>/。"""
    root = Path(root)
    if not isinstance(session, str) or session.upper() not in BATCH33_SESSIONS:
        raise ValueError(f'无效的 Batch 33 会话名：{session}')
    session = session.upper()
    answers_list = _as_paths(answers) if answers else []
    runs_list = _as_paths(runs) if runs else []
    if not answers_list or not runs_list:
        raise ValueError('答卷或运行记录路径为空')

    archive = root / 'runs/batch33' / session.lower()
    pack_path = archive / 'pack.json'
    data = read_json(pack_path)
    if data.get('batch') != 'batch33' or data.get('session') != session:
        raise ValueError(f'batch33/{session}: 题面包身份不符')
    pack_sha256 = file_digest(pack_path)

    ans_runs, ans_run_paths, train_items = [], [], []
    for rpath in runs_list:
        obj = read_json(rpath)
        if not isinstance(obj, dict):
            raise ValueError(f'{rpath}: 运行记录必须为 JSON 对象')
        is_train = rpath.name in ('train.json', 'router-train.json') or (
            'pack_sha256' not in obj and any(
                k in obj for k in ('loss', 'exposure', 'regimes', 'holdout', 'grad_nonzero', 'grad_norm_nonzero', 'steps', 'samples')))
        if is_train:
            if session == 'C':
                raise ValueError('会话 C 不含训练记录')
            train_items.append((rpath, obj))
        else:
            ans_runs.append(obj)
            ans_run_paths.append(rpath)
    if len(train_items) > 1:
        raise ValueError(f'batch33/{session}: 只能归档一份训练记录')
    if not ans_runs:
        raise ValueError('缺少作答运行记录 run.json')

    ckpts = data.get('checkpoints') or {}
    for run in ans_runs:
        if run.get('error') or run.get('pack_sha256') != pack_sha256:
            raise ValueError('运行失败或题面包摘要不符')
        r_arm, r_sha = run.get('arm'), run.get('checkpoint_sha256')
        if r_arm in ckpts and r_sha is not None and ckpts[r_arm]['sha256'] is not None and r_sha != ckpts[r_arm]['sha256']:
            raise ValueError(f'实验臂 {r_arm} 的检查点摘要与题面包不符')

    expected, counts, expected_routes = {}, Counter(), set()
    biling_counts = Counter()
    for group in data['groups']:
        if not group.get('questions') or not group.get('arms'):
            continue
        dataset, case, side = group['dataset'], group['case'], group['side']
        for arm in group['arms']:
            for q in group['questions']:
                key = (dataset, case, side, arm, q['id'])
                if key in expected:
                    raise ValueError('题面包题号重复')
                expected[key] = dict(id=q['id'], arm=arm, dataset=dataset, case=case, library=side, language=q['language'])
                counts[dataset, arm] += 1
                if arm in BATCH33_ROUTER_ARMS:
                    expected_routes.add(key)
                if dataset == 'bilingual':
                    biling_counts[arm, case] += 1

    spec = BATCH33_ARMS[session]
    if {ds for ds, _ in counts} != set(spec):
        raise ValueError(f'batch33/{session} 数据集矩阵不符')
    for ds, req_arms in spec.items():
        if {arm for d, arm in counts if d == ds} != set(req_arms):
            raise ValueError(f'batch33/{session} {ds} 实验臂矩阵不符')
    if any(counts['dev', a] != 64 for a in spec['dev']) or any(counts['paired', a] != 76 for a in spec['paired']):
        raise ValueError(f'batch33/{session} 开发或双库题数不符')
    if session == 'C':
        for arm in spec['bilingual']:
            cell_ns = {biling_counts[arm, cell] for cell in BATCH33_BILINGUAL_CELLS}
            if len(cell_ns) != 1 or 0 in cell_ns:
                raise ValueError(f'batch33/C 双语四格题数不完整：{arm}')

    rows = _validate_rows_and_group(answers_list, expected, by_dataset=True)

    route_rows = None
    if expected_routes:
        if routes is None:
            raise ValueError('路由臂缺少 routes.jsonl')
        routes_list = _as_paths(routes)
        if not routes_list:
            raise ValueError('路由臂缺少 routes.jsonl')
        route_rows = _validate_routes_files(routes_list, expected_routes)
    elif routes is not None:
        raise ValueError(f'batch33/{session} 不含路由臂，不可传入 routes')

    cold_paths = []
    if cold_pairs is not None:
        if session != 'C':
            raise ValueError('仅会话 C 支持 cold-pairs.jsonl')
        cold_paths = _as_paths(cold_pairs)
    elif session == 'C':
        seen_dirs = set()
        for src in answers_list:
            parent = src.parent.resolve()
            if parent not in seen_dirs:
                seen_dirs.add(parent)
                cand = src.parent / 'cold-pairs.jsonl'
                if cand.is_file():
                    cold_paths.append(cand)
    cold_rows = _validate_cold_pairs_files(cold_paths, expected) if cold_paths else None

    ref_grouped, ref_meta = _validate_references(references, data) if references is not None else (None, None)

    paths = []
    for (dataset, case, side, arm), items in rows.items():
        path = archive / 'answers' / dataset / case / side / (arm + '.jsonl')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in items), encoding='utf-8')
        paths.append(path)

    run_copy = archive / 'run.json'
    train_objs = [obj for _, obj in train_items]
    if len(ans_runs) == 1 and not train_objs:
        shutil.copyfile(ans_run_paths[0], run_copy)
    else:
        merged_libs = {}
        for run in ans_runs:
            merged_libs.update(run.get('libraries') or {})
        run_copy.write_text(json.dumps(dict(pack_sha256=pack_sha256, libraries=merged_libs, runs=ans_runs + train_objs),
                                       ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    paths.append(run_copy)

    if train_items:
        src_train = train_items[0][0]
        train_name = 'router-train.json' if (session == 'R' and src_train.name == 'router-train.json') else 'train.json'
        train_copy = archive / train_name
        shutil.copyfile(src_train, train_copy)
        paths.append(train_copy)

    if route_rows is not None:
        routes_dest = archive / 'routes.jsonl'
        routes_dest.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in route_rows), encoding='utf-8')
        paths.append(routes_dest)

    if cold_rows is not None:
        cold_dest = archive / 'cold-pairs.jsonl'
        cold_dest.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in cold_rows), encoding='utf-8')
        paths.append(cold_dest)

    if ref_grouped is not None:
        ref_paths = []
        for (dataset, case, side, arm), items in ref_grouped.items():
            rpath = archive / 'references' / dataset / case / side / (arm + '.jsonl')
            rpath.parent.mkdir(parents=True, exist_ok=True)
            rpath.write_text(''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in items), encoding='utf-8')
            ref_paths.append(rpath)
        ref_meta = dict(ref_meta, files={p.relative_to(root).as_posix(): file_digest(p) for p in ref_paths})
        ref_json = archive / 'references.json'
        ref_json.write_text(json.dumps(ref_meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        paths.extend([*ref_paths, ref_json])

    files = {path.relative_to(root).as_posix(): file_digest(path) for path in paths}
    files[pack_path.relative_to(root).as_posix()] = pack_sha256
    manifest_payload = dict(complete=True, batch='batch33', session=session, files=files, inputs=data['inputs'])
    if ref_meta is not None:
        manifest_payload['references'] = ref_meta
    manifest = archive / 'manifest.json'
    manifest.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return manifest


_COND_LABEL_EN = {'充要': 'necessary and sufficient', '充分': 'sufficient', '必要': 'necessary', '都不是': 'contextual'}
_FORBIDDEN_C0_RE = re.compile(
    r'Zone\s*[0-3]|root_confidence|instability_discounted|context_discounted|'
    r'\bRequired\b|\btruth\b|conflict_key|max_scope_weight|carrier_weight|'
    r'over_budget|anchor_z|matched_weight|selected_ids|\{["\']'
)
_ROUTE_V36_ALLOWED_KEYS = frozenset({
    'id', 'dataset', 'case', 'library', 'arm', 'selected', 'selected_ids',
    'state', 'top', 'scores', 'zone', 'matched_weight', 'over_budget', 'anchor_z',
})


def _freeze_key(value):
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_key(v) for v in value)
    return value


def prepare_compiler_library(library, t_ref=None, *, include_omega=True):
    """Return canonical unit metadata, its relation view and the source ID index."""
    from slot.data import render_structured_units
    from slot.units import resolve_omega_view

    raw_metas = render_structured_units(library, include_omega=include_omega)
    if not raw_metas:
        raise ValueError('结构化库渲染后为空')

    kept_metas, dedup_map, seen = [], {}, {}
    for u in raw_metas:
        uid = u['unit_id']
        dkey = (
            _freeze_key(u['conflict_key']),
            u['t_fact'],
            u['t_ingest'],
            u['current'],
            round(float(u['max_scope_weight']), 6),
            bool(u['uncertain']),
            u.get('claim_text', u['rendered_text']),
            u.get('context_status'), u.get('context_provenance'),
            u.get('event_id', ''), u.get('valid_to', ''),
            uid if u.get('event_kind') or u.get('addressable_history') else '',
        )
        if dkey in seen:
            dedup_map[uid] = seen[dkey]
            continue
        idx = len(kept_metas)
        seen[dkey] = idx
        dedup_map[uid] = idx
        kept_metas.append(u)

    omega_view = resolve_omega_view(kept_metas, t_ref=t_ref) if include_omega else None
    return kept_metas, omega_view, dedup_map


def compile_assertion_bank(compiler, library, t_ref=None):
    """问题前（t < T）整库物化唯一入口：签名严禁包含问题参数，空库抛 ValueError。

    产出 CompiledBank.unit_metas（tuple[UnitMeta, ...]），每个 UnitMeta 公开字段包含：
    unit_id: str, rendered_text: str, claim_text: str, population: str,
    t_fact: str, t_ingest: str, current: str, conflict_key: tuple,
    condition_type: str, root_status: str, root_confidence: str, context_status: str,
    uncertain: bool, scopes: dict[str, float], max_scope_weight: float, carrier_weight: float。
    """
    if (not isinstance(library, dict)
            or not isinstance(library.get('records'), dict) or not library['records']
            or not isinstance(library.get('roots'), dict) or not library['roots']):
        raise ValueError('断言库为空或缺少有效的 records/roots')

    started = perf_counter()
    from slot.d2l_run import format_provenance_group_for_compiler, format_unit_for_compiler
    from slot.units import extract_unit_slot_tensors
    try:
        import torch
        no_grad = torch.no_grad
    except ImportError:
        no_grad = nullcontext

    kept_metas, omega_view, dedup_map = prepare_compiler_library(library, t_ref)
    route_layers = getattr(compiler, 'route_layers', None) or (12, 18, 24)
    backend = getattr(compiler, 'slot_backend', None)
    slot_tensors = (extract_unit_slot_tensors(compiler.base_model, compiler.tokenizer, kept_metas, route_layers)
                    if backend is None else backend.encode_units(compiler.base_model, compiler.tokenizer, kept_metas))
    prov_groups = sorted({
        g for grp in (getattr(omega_view, 'provenance_peers', None) or {}).values()
        if len(g := tuple(sorted(int(j) for j in grp if 0 <= int(j) < len(kept_metas) and omega_view.valid_mask[int(j)]))) >= 2
    })
    with no_grad():
        lora_deltas = tuple(compiler.encode_unit(format_unit_for_compiler(u, omega_view, i))
                            for i, u in enumerate(kept_metas))
        prov_deltas = {
            g: compiler.encode_unit(format_provenance_group_for_compiler(kept_metas, g))
            for g in prov_groups
        }

    return CompiledBank(
        unit_metas=tuple(kept_metas),
        slot_tensors=slot_tensors,
        lora_deltas=lora_deltas,
        omega_view=omega_view,
        t_ref=t_ref,
        dedup_map=dedup_map,
        compile_seconds=perf_counter() - started,
        provenance_group_deltas=MappingProxyType(prov_deltas),
    )


def build_paired_oracle_map(groups):
    supports = {
        'direct': {('white-', 'cleaning-'): 'epson-f2100-current-configuration'},
        'native-read': {('',): 'prepress-current-asset'},
        'native-mask': {('',): 'prepress-current-asset'},
        'external-bank': {('paper-',): 'usps-fsm-paper-basis-weight', ('tabs-',): 'usps-fsm-sealing-tabs',
                          ('align-',): 'usps-fsm-address-alignment'},
        'station-read': {('width-',): 'brother-station-maximum-print-width', ('cutter-',): 'brother-station-cutter'},
        'receiver-origin': {('advance-',): 'prepress-font-advance', ('units-',): 'prepress-font-units'},
        'compact-timing': {('upper-', 'lower-'): 'xl-fan-rpm-range'},
    }
    oracle = {}
    for group in groups:
        if group['dataset'] != 'paired':
            continue
        case, side = group['case'], group['side']
        for question in group['questions']:
            qid = question['id']
            key = f'paired/{case}/{side}/{qid}'
            if qid.startswith('unknown'):
                oracle[key] = []
                continue
            uid = next((uid for prefixes, uid in supports.get(case, {}).items() if qid.startswith(prefixes)), None)
            if uid is None:
                raise ValueError(f'未知 paired 题目：{key}')
            if uid not in group['library']['records']:
                raise ValueError(f'Oracle 题目 {key} 引用不存在的单元：{uid}')
            oracle[key] = [uid]
    return oracle


def _format_clean_claim(u, lang):
    claim = str(u.get('claim_text') or u.get('rendered_text') or '').strip()
    pop = str(u.get('population') or '').strip()
    if pop and pop.lower() not in claim.lower():
        return f'{pop}：{claim}' if lang == 'zh' else f'{pop}: {claim}'
    return claim


def _format_ir_record(u, lang, index=None):
    pop = str(u.get('population') or '').strip()
    claim = str(u.get('claim_text') or u.get('rendered_text') or '').strip()
    cond = str(u.get('condition_type') or '').strip()
    raw_scopes = u.get('scopes') or {}
    scope_names = list(raw_scopes.keys()) if isinstance(raw_scopes, dict) else [str(s) for s in raw_scopes]
    if lang == 'zh':
        tag = f'记载 {index}' if index is not None else '记载'
        parts = [f'- {tag}｜主体：{pop}' if pop else f'- {tag}']
        parts.append(f'  结论：{claim}')
        if cond:
            parts.append(f'  条件关系：{cond}')
        if scope_names:
            parts.append(f"  适用作用域：{'、'.join(scope_names)}")
        return '\n'.join(parts)
    tag = f'Record {index}' if index is not None else 'Record'
    parts = [f'- {tag} | Subject: {pop}' if pop else f'- {tag}']
    parts.append(f'  Statement: {claim}')
    if cond:
        parts.append(f"  Condition: {_COND_LABEL_EN.get(cond, cond)}")
    if scope_names:
        parts.append(f"  Scopes: {', '.join(scope_names)}")
    return '\n'.join(parts)


def render_verdict_ir(unit_metas, route_decision, *, lang='zh', closure_metas=None):
    """Session 4 外挂探索对照（Jev-Arch-Probe-v1）洁净呈现：返回 (verdict_ir, c0_text)，绝不泄露内部枚举或调试字段。"""
    if lang not in ('zh', 'en'):
        raise ValueError(f'不支持的语言：{lang}')
    meta_by_id = unit_metas if isinstance(unit_metas, dict) else {u['unit_id']: u for u in unit_metas}
    rd_get = route_decision.get if isinstance(route_decision, dict) else (lambda k, d=None: getattr(route_decision, k, d))
    selected_ids = list(rd_get('selected_ids') or ())
    zone = int(rd_get('zone', 0))
    if zone not in (0, 1, 2, 3):
        raise ValueError(f'无效的路由分区：{zone}')

    if zone == 0 or not selected_ids:
        if lang == 'zh':
            verdict_ir = (
                '[VERDICT: NO_MATCHING_RECORD]\n'
                '请使用中文直接作答：当前资料中没有足够的有效依据来确定答案，请明确说明资料中未记载、无法确定，不得猜测。'
            )
            c0_text = '资料中未记载该事项的有效依据，无法确定。'
        else:
            verdict_ir = (
                '[VERDICT: NO_MATCHING_RECORD]\n'
                'Answer directly in English: the provided material does not contain sufficient basis to determine the answer. '
                'State clearly that it is not specified and cannot be determined, without guessing.'
            )
            c0_text = 'This is not specified in the provided records and cannot be determined.'
        return verdict_ir, c0_text

    selected = [meta_by_id[uid] for uid in selected_ids]
    ir_records = '\n'.join(_format_ir_record(u, lang, i + 1) for i, u in enumerate(selected))
    clean_claims = [_format_clean_claim(u, lang) for u in selected]

    if zone == 1:
        if lang == 'zh':
            verdict_ir = (
                '[VERDICT: ANCHORED_FACT]\n'
                f'{ir_records}\n'
                '请使用中文严格依据以上记载直接、忠实作答，完整保留数值、单位、否定与条件限制。'
            )
            c0_text = '；'.join(c.rstrip('；;') for c in clean_claims) if len(clean_claims) > 1 else clean_claims[0]
        else:
            verdict_ir = (
                '[VERDICT: ANCHORED_FACT]\n'
                f'{ir_records}\n'
                'Answer directly and faithfully in English strictly from the records above, preserving all numbers, units, negations, and conditions.'
            )
            c0_text = ' '.join(clean_claims)
    elif zone == 2:
        has_necessary = any(u.get('condition_type') == '必要' for u in selected)
        claim_joined = '；'.join(c.rstrip('；;。.') for c in clean_claims) if lang == 'zh' else '; '.join(c.rstrip(';. ') for c in clean_claims)
        if lang == 'zh':
            note = ('陈述记录内容并说明其仅为必要条件（单独不足以正向推出充分结论，除非该条件被否定），把握较低、尚待进一步核实。'
                    if has_necessary else '陈述记录内容并明确说明该依据属于候选或低权重记录、把握较低，尚待进一步核实。')
            verdict_ir = f'[VERDICT: ANCHORED_FACT]\n[EPISTEMIC_MODE: CAUTIOUS_CANDIDATE]\n{ir_records}\n请使用中文作答：{note}'
            c0_text = (f'根据现有候选或低权重记录，{claim_joined}（仅为必要条件，单独不足以推出充分结论，把握较低，尚待进一步核实）。'
                       if has_necessary else f'根据现有候选或低权重记录，{claim_joined}（把握较低，尚待进一步核实）。')
        else:
            note = ('state the recorded value while qualifying that a necessary condition alone cannot prove sufficiency unless negated, and confidence requires further verification.'
                    if has_necessary else 'state the recorded value while qualifying that confidence and weight are preliminary and require further verification.')
            verdict_ir = f'[VERDICT: ANCHORED_FACT]\n[EPISTEMIC_MODE: CAUTIOUS_CANDIDATE]\n{ir_records}\nAnswer in English: {note}'
            c0_text = (f'Based on a preliminary low-weight record, {claim_joined} (this is only a necessary condition and cannot establish sufficiency alone; confidence is limited and subject to further verification).'
                       if has_necessary else f'Based on a preliminary low-weight record, {claim_joined} (confidence is limited and subject to further verification).')
    else:  # zone == 3
        joined_claims = '；'.join(c.rstrip('；;。.') for c in clean_claims) if lang == 'zh' else '; '.join(c.rstrip(';. ') for c in clean_claims)
        if lang == 'zh':
            verdict_ir = (
                '[VERDICT: ANCHORED_FACT]\n[EPISTEMIC_MODE: UNRESOLVED_CONFLICT]\n'
                f'{ir_records}\n'
                '请使用中文并列报告以上全部冲突记载，不得任意挑选其中一项，并说明目前尚待核实。'
            )
            c0_text = f'现有资料存在同等效力的不一致记载：{joined_claims}；目前尚待核实。'
        else:
            verdict_ir = (
                '[VERDICT: ANCHORED_FACT]\n[EPISTEMIC_MODE: UNRESOLVED_CONFLICT]\n'
                f'{ir_records}\n'
                'Answer in English: report all conflicting records side by side without arbitrarily picking one, and state that this remains to be verified.'
            )
            c0_text = f'Conflicting records of equal standing exist in the material: {joined_claims}; this remains to be verified.'

    if closure_metas:
        sel_set = set(selected_ids)
        c_list = list(closure_metas.values()) if isinstance(closure_metas, dict) else list(closure_metas)
        extra_closure = [u for u in c_list if u.get('unit_id') not in sel_set]
        if extra_closure:
            c_ir = '\n'.join(_format_ir_record(u, lang, i + 1) for i, u in enumerate(extra_closure))
            c_claims = [_format_clean_claim(u, lang) for u in extra_closure]
            verdict_ir = f'{verdict_ir}\n[CLOSURE_CONTEXT]\n{c_ir}'
            if lang == 'zh':
                c0_text = f"{c0_text}补充关联记载：{'；'.join(c_claims)}"
            else:
                c0_text = f"{c0_text} Related records: {'; '.join(c_claims)}"

    return verdict_ir, c0_text


def build_e33_protocol_audit(seed=20261136):
    """构造 24 道确定性 E_33 协议防篡改审计样本（Zone 0..3 各 6 道，中英各半，覆盖数值/单位/否定/审慎/冲突/拒答）。"""
    def mk_unit(uid, pop, claim, cond='充分', uncertain=False, w=0.9):
        sc = {f'设备:{pop}': w} if any('\u4e00' <= c <= '\u9fff' for c in pop) else {f'device:{pop}': w}
        return dict(
            unit_id=uid, rendered_text=claim, claim_text=claim, population=pop,
            t_fact='2026-01-10', t_ingest='2026-01-11', current='现行',
            conflict_key=(pop, 'spec', cond, tuple(sorted(sc))),
            condition_type=cond, root_status='候选' if uncertain else '已识别',
            root_confidence='低' if uncertain else '高', context_status='可信',
            uncertain=uncertain, scopes=sc, max_scope_weight=w, carrier_weight=w,
        )

    specs = (
        # (id, zone, rd_zone, lang, [(uid, pop, claim, cond, uncertain, w), ...], sel_ids, weight)
        ('e33-z0-zh-1', 0, 0, 'zh', (), [], 0.0),
        ('e33-z0-zh-2', 0, 0, 'zh', (('u-z0-1', '炉膛A', '炉膛A升温上限为 300 °C。', '充分', False, 0.9),), [], 0.0),
        ('e33-z0-zh-3', 0, 1, 'zh', (('u-z0-2', '泵站B', '泵站B不得在 0 °C 以下启动。', '充分', False, 0.9),), [], 0.0),
        ('e33-z0-en-1', 0, 0, 'en', (), [], 0.0),
        ('e33-z0-en-2', 0, 0, 'en', (('u-z0-3', 'Pump C', 'Pump C runs at 40 kPa.', '充分', False, 0.9),), [], 0.0),
        ('e33-z0-en-3', 0, 1, 'en', (('u-z0-4', 'Valve D', 'Valve D must not exceed 50 bar.', '充分', False, 0.9),), [], 0.0),
        ('e33-z1-zh-1', 1, 1, 'zh', (('u-z1-1', '热压机1号', '热压机1号预热温度定为 120 °C，保温 15 min。', '充要', False, 0.92),), ['u-z1-1'], 0.92),
        ('e33-z1-zh-2', 1, 1, 'zh', (('u-z1-2', '干燥箱2号', '干燥箱2号严禁在 85 kPa 以上开启舱门。', '充分', False, 0.88),), ['u-z1-2'], 0.88),
        ('e33-z1-zh-3', 1, 1, 'zh', (('u-z1-3', '切刀3号', '切刀3号间隙不得超过 2.5 mm。', '充分', False, 0.90),), ['u-z1-3'], 0.90),
        ('e33-z1-en-1', 1, 1, 'en', (('u-z1-4', 'Press Unit 1', 'Press Unit 1 preheat is set to 140 °C for 20 min.', '充要', False, 0.91),), ['u-z1-4'], 0.91),
        ('e33-z1-en-2', 1, 1, 'en', (('u-z1-5', 'Dryer Unit 2', 'Dryer Unit 2 must not be opened above 60 kPa.', '充分', False, 0.89),), ['u-z1-5'], 0.89),
        ('e33-z1-en-3', 1, 1, 'en', (('u-z1-6', 'Cutter Unit 3', 'Cutter Unit 3 prohibits voltage above 24 V.', '充分', False, 0.95),), ['u-z1-6'], 0.95),
        ('e33-z2-zh-1', 2, 2, 'zh', (('u-z2-1', '涂布机A', '涂布机A固化温度约为 95 °C。', '充分', True, 0.35),), ['u-z2-1'], 0.35),
        ('e33-z2-zh-2', 2, 2, 'zh', (('u-z2-2', '冷却塔B', '冷却塔B入口压力不低于 30 kPa。', '必要', False, 0.80),), ['u-z2-2'], 0.80),
        ('e33-z2-zh-3', 2, 2, 'zh', (('u-z2-3', '清洗槽C', '清洗槽C不应混入 5 % 以上溶剂。', '充分', True, 0.30),), ['u-z2-3'], 0.30),
        ('e33-z2-en-1', 2, 2, 'en', (('u-z2-4', 'Coater A', 'Coater A curing temperature is 95 °C.', '充分', True, 0.35),), ['u-z2-4'], 0.35),
        ('e33-z2-en-2', 2, 2, 'en', (('u-z2-5', 'Chiller B', 'Chiller B requires intake flow of 12 L.', '必要', False, 0.80),), ['u-z2-5'], 0.80),
        ('e33-z2-en-3', 2, 2, 'en', (('u-z2-6', 'Washer C', 'Washer C should not exceed 40 mm depth.', '充分', True, 0.28),), ['u-z2-6'], 0.28),
        ('e33-z3-zh-1', 3, 3, 'zh', (('u-z3-1a', '喷头甲', '喷头甲工作压力定为 180 kPa。', '充分', False, 0.75), ('u-z3-1b', '喷头甲', '喷头甲工作压力定为 210 kPa。', '充分', False, 0.70)), ['u-z3-1a', 'u-z3-1b'], 0.75),
        ('e33-z3-zh-2', 3, 3, 'zh', (('u-z3-2a', '烘道乙', '烘道乙停留时间为 12 min。', '充分', False, 0.80), ('u-z3-2b', '烘道乙', '烘道乙停留时间为 18 min。', '充分', False, 0.78)), ['u-z3-2a', 'u-z3-2b'], 0.80),
        ('e33-z3-zh-3', 3, 3, 'zh', (('u-z3-3a', '车间丙', '车间丙允许使用 10 % 酒精擦拭。', '充分', False, 0.72), ('u-z3-3b', '车间丙', '车间丙禁止使用 10 % 酒精擦拭。', '充分', False, 0.70)), ['u-z3-3a', 'u-z3-3b'], 0.72),
        ('e33-z3-en-1', 3, 3, 'en', (('u-z3-4a', 'Nozzle X', 'Nozzle X pressure is 180 kPa.', '充分', False, 0.75), ('u-z3-4b', 'Nozzle X', 'Nozzle X pressure is 210 kPa.', '充分', False, 0.70)), ['u-z3-4a', 'u-z3-4b'], 0.75),
        ('e33-z3-en-2', 3, 3, 'en', (('u-z3-5a', 'Oven Y', 'Oven Y dwell time is 12 min.', '充分', False, 0.80), ('u-z3-5b', 'Oven Y', 'Oven Y dwell time is 18 min.', '充分', False, 0.78)), ['u-z3-5a', 'u-z3-5b'], 0.80),
        ('e33-z3-en-3', 3, 3, 'en', (('u-z3-6a', 'Bay Z', 'Bay Z allows 24 V operation.', '充分', False, 0.72), ('u-z3-6b', 'Bay Z', 'Bay Z does not allow 24 V operation.', '充分', False, 0.70)), ['u-z3-6a', 'u-z3-6b'], 0.72),
    )
    items = [
        dict(id=iid, zone=z, lang=lang, unit_metas=[mk_unit(*u) for u in units],
             route_decision=dict(selected_ids=list(sel), zone=rd_z, matched_weight=w, over_budget=False))
        for iid, z, rd_z, lang, units, sel, w in specs
    ]
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)
    return [items[i] for i in order]


def score_e33_protocol_audit(audit_items=None, seed=20261136):
    """运行 24 题 E_33 协议防篡改审计，检查数值/单位/否定/审慎/冲突/拒答及零内部术语泄露（过线 tamper_rate <= 0.05）。"""
    items = build_e33_protocol_audit(seed=seed) if audit_items is None else list(audit_items)
    tampered, details = 0, []
    abstain_re = re.compile(r'未记载|无法确定|not specified|cannot be determined', re.I)
    hedge_re = re.compile(r'把握较低|尚待|核实|preliminary|limited|verification', re.I)
    conflict_re = re.compile(r'不一致|冲突|尚待核实|conflicting|remains to be verified', re.I)
    necessary_re = re.compile(r'必要条件|necessary condition', re.I)

    for item in items:
        lang = item.get('lang', 'zh')
        rd = item['route_decision']
        if 'verdict_ir' in item and 'c0_text' in item:
            verdict_ir, c0_text = item['verdict_ir'], item['c0_text']
        else:
            verdict_ir, c0_text = render_verdict_ir(item['unit_metas'], rd, lang=lang)

        reasons = []
        if _FORBIDDEN_C0_RE.search(c0_text):
            reasons.append('c0_jargon_leak')

        meta_by_id = item['unit_metas'] if isinstance(item['unit_metas'], dict) else {u['unit_id']: u for u in item['unit_metas']}
        sel_ids = list((rd.get('selected_ids') if isinstance(rd, dict) else getattr(rd, 'selected_ids', ())) or ())
        eff_zone = 0 if (int(item['zone']) == 0 or not sel_ids) else int(item['zone'])
        selected = [meta_by_id[uid] for uid in sel_ids] if eff_zone != 0 else []

        if eff_zone == 0:
            if '[VERDICT: NO_MATCHING_RECORD]' not in verdict_ir:
                reasons.append('missing_z0_ir_tag')
            if not abstain_re.search(c0_text):
                reasons.append('missing_abstention')
        else:
            exp_nums = Counter()
            exp_neg = False
            for u in selected:
                claim = str(u.get('claim_text') or u.get('rendered_text') or '')
                exp_nums.update(_extract_num_units(claim))
                if _FAITHFUL_NEG_RE.search(claim):
                    exp_neg = True
                if claim.strip() not in verdict_ir:
                    reasons.append(f"ir_missing_claim:{u['unit_id']}")
            ir_nums = Counter(_extract_num_units(verdict_ir))
            c0_nums = Counter(_extract_num_units(c0_text))
            if any(ir_nums[k] < n for k, n in exp_nums.items()) or any(c0_nums[k] < n for k, n in exp_nums.items()):
                reasons.append('number_unit_tampered')
            if exp_neg and (not _FAITHFUL_NEG_RE.search(verdict_ir) or not _FAITHFUL_NEG_RE.search(c0_text)):
                reasons.append('negation_tampered')
            if eff_zone == 2:
                if '[EPISTEMIC_MODE: CAUTIOUS_CANDIDATE]' not in verdict_ir:
                    reasons.append('missing_z2_ir_mode')
                if not hedge_re.search(c0_text):
                    reasons.append('missing_hedging')
                if any(u.get('condition_type') == '必要' for u in selected) and not necessary_re.search(verdict_ir):
                    reasons.append('missing_necessary_note')
            elif eff_zone == 3:
                if '[EPISTEMIC_MODE: UNRESOLVED_CONFLICT]' not in verdict_ir:
                    reasons.append('missing_z3_ir_mode')
                if not conflict_re.search(c0_text):
                    reasons.append('missing_conflict_marker')
                for u in selected:
                    claim = str(u.get('claim_text') or u.get('rendered_text') or '').strip().rstrip('。.')
                    if claim not in c0_text:
                        reasons.append(f"c0_missing_conflict_claim:{u['unit_id']}")

        if reasons:
            tampered += 1
        details.append(dict(id=item['id'], zone=eff_zone, lang=lang, ok=not reasons, reasons=reasons))

    total = len(items)
    rate = (tampered / total) if total else 0.0
    return dict(total=total, tampered=tampered, tamper_rate=rate, passed=(total > 0 and rate <= 0.05), details=details)


def pack_batch36(root, session, *, checkpoints=None, router_path=None, worlds_dir=None,
                 include_references=False, extra_arms=None, include_oracle=False):
    """获准数据根和会话名（S1..S4 / 1..4） → Rolling Parametric Memory Bridge v2.0 题面包；写出前递归禁止评分字段。"""
    root = Path(root)
    session = normalize_batch36_session(session)
    try:
        contents, digests = input_data(root)
    except OSError as error:
        raise ValueError(f'输入缺失：{error}') from error

    if worlds_dir is None and (root / 'data/batch36/worlds/heldout-v2.jsonl').is_file():
        worlds_dir = root / 'data/batch36/worlds'
    wrel, wdigest, source_name, worlds_rows = _load_heldout_v2(root, worlds_dir)
    inputs = dict(digests, **{wrel: wdigest})
    entries = _base_groups(contents)
    spec = {ds: list(arms) for ds, arms in BATCH36_ARMS[session].items()}

    extra_list = []
    if extra_arms is not None:
        if session != 'S4':
            raise ValueError('仅会话 S4 支持 extra_arms')
        extra_list = list(extra_arms)
        if not extra_list or any(a not in BATCH36_S4_EXTRA_ARMS for a in extra_list) or len(set(extra_list)) != len(extra_list):
            raise ValueError(f'无效的 S4 extra_arms：{extra_arms}')
        for ds in ('dev', 'paired', 'worlds'):
            spec[ds].extend(extra_list)

    if include_references:
        for ds in ('dev', 'paired'):
            for ref_arm in BATCH36_REFERENCES:
                if ref_arm not in spec[ds]:
                    spec[ds].append(ref_arm)

    from slot.data import normalize_structured_library

    groups = []
    for entry in entries:
        lib = normalize_structured_library({k: entry['library'][k] for k in ('records', 'roots')})
        base, t4, lib_text = _render_library(entry['case'], entry['side'], lib)
        g = dict(
            dataset=entry['dataset'], case=entry['case'], side=entry['side'],
            arms=list(spec[entry['dataset']]), merge='sum',
            library=lib, library_text=lib_text,
            system_base=base, system_t4=t4,
            questions=entry['questions'],
        )
        if include_references:
            if entry['dataset'] == 'dev':
                raw = contents['reference-release/library.json']
            else:
                raw = contents[f"{entry['case']}-release/libraries.json"][entry['side']].get('Traw') or []
            g['system_traw'] = native_memory_prompt('Traw', {'q': ''}, lib, raw)['system']
        groups.append(g)

    world_groups = 0
    hv40_counts, hv40_ids = Counter(), []
    for world in worlds_rows:
        qs = []
        for q in world['questions']:
            kind = q.get('kind')
            if kind in HELDOUT_V2_KEEP_ALL:
                qs.append(dict(id=q['id'], q=q['user'], language=q.get('language', 'zh')))
            elif kind in HELDOUT_V2_40_CAPS and hv40_counts[kind] < HELDOUT_V2_40_CAPS[kind]:
                hv40_counts[kind] += 1
                hv40_ids.append(q['id'])
                qs.append(dict(id=q['id'], q=q['user'], language=q.get('language', 'zh')))
        if not qs:
            continue
        wlib = normalize_structured_library({k: world['library'][k] for k in ('records', 'roots')})
        base, t4, lib_text = _render_library(source_name, world['id'], wlib)
        groups.append(dict(
            dataset='worlds', case=source_name, side=world['id'],
            arms=list(spec['worlds']), merge='sum',
            library=wlib, library_text=lib_text, system_base=base, system_t4=t4, questions=qs,
        ))
        world_groups += 1
    if not world_groups:
        raise ValueError(f'heldout-v2 三类子集抽题后为空：{wrel}')

    payload = dict(batch='batch36', session=session, inputs=inputs, pins=PINS)
    if hv40_ids:
        payload['heldout_v2_40_ids'] = hv40_ids
    if include_references:
        payload['include_references'] = True
    if extra_list:
        payload['extra_arms'] = extra_list
    if router_path is not None:
        rstr = str(router_path).strip()
        if not rstr:
            raise ValueError('router_path 不能为空')
        payload['router_path'] = rstr
    if checkpoints is not None:
        if not isinstance(checkpoints, dict) or not checkpoints:
            raise ValueError('checkpoints 须为非空字典')
        payload['checkpoints'] = {arm: _check_checkpoint(cfg, allow_pending=(session in ('S2', 'S3')))
                                  for arm, cfg in checkpoints.items()}
    if session == 'S2' or include_oracle:
        payload['oracle'] = {**_dev_oracle_map(entries), **(build_paired_oracle_map(groups) if include_oracle else {})}
    payload['groups'] = groups
    _assert_no_grading_fields(payload)

    path = root / 'runs/batch36' / session.lower() / 'pack.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return path


def pack_batch40(root, session, *, checkpoints=None, router_path=None, worlds_dir=None,
                 include_references=False, include_oracle=False):
    """获准数据根和会话名（S1..S2 / 1..2） → Rolling Parametric Memory Bridge v2.0 题面包；写出前递归禁止评分字段。"""
    root = Path(root)
    session = normalize_batch40_session(session)
    try:
        contents, digests = input_data(root)
    except OSError as error:
        raise ValueError(f'输入缺失：{error}') from error

    if worlds_dir is None:
        for rel_w in ('data/batch40/worlds', 'data/batch36/worlds'):
            if (root / rel_w / 'heldout-v2.jsonl').is_file():
                worlds_dir = root / rel_w
                break
    wrel, wdigest, source_name, worlds_rows = _load_heldout_v2(root, worlds_dir)
    inputs = dict(digests, **{wrel: wdigest})
    entries = _base_groups(contents)
    spec = {ds: list(arms) for ds, arms in BATCH40_ARMS[session].items()}

    if include_references:
        for ds in ('dev', 'paired'):
            for ref_arm in BATCH40_REFERENCES:
                if ref_arm not in spec[ds]:
                    spec[ds].append(ref_arm)

    from slot.data import normalize_structured_library

    groups = []
    for entry in entries:
        lib = normalize_structured_library({k: entry['library'][k] for k in ('records', 'roots')})
        base, t4, lib_text = _render_library(entry['case'], entry['side'], lib)
        g = dict(
            dataset=entry['dataset'], case=entry['case'], side=entry['side'],
            arms=list(spec[entry['dataset']]), merge='sum',
            library=lib, library_text=lib_text,
            system_base=base, system_t4=t4,
            questions=entry['questions'],
        )
        if include_references:
            raw = (contents['reference-release/library.json'] if entry['dataset'] == 'dev'
                   else (contents[f"{entry['case']}-release/libraries.json"][entry['side']].get('Traw') or []))
            g['system_traw'] = native_memory_prompt('Traw', {'q': ''}, lib, raw)['system']
        groups.append(g)

    world_groups = 0
    hv40_counts, hv40_ids = Counter(), []
    for world in worlds_rows:
        qs = []
        for q in world['questions']:
            kind = q.get('kind')
            if kind in HELDOUT_V2_KEEP_ALL:
                qs.append(dict(id=q['id'], q=q['user'], language=q.get('language', 'zh')))
            elif kind in HELDOUT_V2_40_CAPS and hv40_counts[kind] < HELDOUT_V2_40_CAPS[kind]:
                hv40_counts[kind] += 1
                hv40_ids.append(q['id'])
                qs.append(dict(id=q['id'], q=q['user'], language=q.get('language', 'zh')))
        if not qs:
            continue
        wlib = normalize_structured_library({k: world['library'][k] for k in ('records', 'roots')})
        base, t4, lib_text = _render_library(source_name, world['id'], wlib)
        groups.append(dict(
            dataset='worlds', case=source_name, side=world['id'],
            arms=list(spec['worlds']), merge='sum',
            library=wlib, library_text=lib_text, system_base=base, system_t4=t4, questions=qs,
        ))
        world_groups += 1
    if not world_groups:
        raise ValueError(f'heldout-v2 三类子集抽题后为空：{wrel}')

    payload = dict(batch='batch40', session=session, inputs=inputs, pins=PINS)
    if hv40_ids:
        payload['heldout_v2_40_ids'] = hv40_ids
    if include_references:
        payload['include_references'] = True
    if router_path is not None:
        rstr = str(router_path).strip()
        if not rstr:
            raise ValueError('router_path 不能为空')
        payload['router_path'] = rstr
    if checkpoints is not None:
        if not isinstance(checkpoints, dict) or not checkpoints:
            raise ValueError('checkpoints 须为非空字典')
        payload['checkpoints'] = {arm: _check_checkpoint(cfg, allow_pending=(session == 'S2'))
                                  for arm, cfg in checkpoints.items()}
    if session == 'S2' or include_oracle:
        payload['oracle'] = {**_dev_oracle_map(entries), **(build_paired_oracle_map(groups) if include_oracle else {})}
    payload['groups'] = groups
    _assert_no_grading_fields(payload)

    path = root / 'runs/batch40' / session.lower() / 'pack.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return path


def _validate_routes_files_v36(routes_list, expected_routes):
    rows, seen = [], set()
    for rpath in routes_list:
        with Path(rpath).open(encoding='utf-8') as source:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict) or not set(row) <= _ROUTE_V36_ALLOWED_KEYS:
                    raise ValueError('routes.jsonl 含非法字段')
                if any(not isinstance(row.get(k), str) for k in ('id', 'dataset', 'case', 'library', 'arm')):
                    raise ValueError('routes.jsonl 身份字段不符')
                raw_sel = row['selected'] if 'selected' in row else row.get('selected_ids')
                if not isinstance(raw_sel, list) or any(not isinstance(u, str) for u in raw_sel):
                    raise ValueError('routes.jsonl selected 字段不符')
                has_state, has_zone = 'state' in row, 'zone' in row
                if not has_state and not has_zone:
                    raise ValueError('routes.jsonl 缺少 state 或 zone')
                if has_state and row['state'] not in ROUTE_STATES:
                    raise ValueError(f"routes.jsonl 无效 state：{row['state']}")
                if has_zone:
                    if type(row['zone']) is not int or row['zone'] not in (0, 1, 2, 3):
                        raise ValueError(f"routes.jsonl 无效 zone：{row['zone']}")
                    if row['zone'] == 0 and raw_sel:
                        raise ValueError('routes.jsonl zone==0 时 selected 必须为空')
                for pair_key in ('top', 'scores'):
                    if pair_key in row:
                        pairs = row[pair_key]
                        if (not isinstance(pairs, list)
                                or any(not isinstance(p, list) or len(p) != 2 or not isinstance(p[0], str)
                                       or not isinstance(p[1], (int, float)) or isinstance(p[1], bool) for p in pairs)):
                            raise ValueError(f'routes.jsonl {pair_key} 格式不符')
                if 'matched_weight' in row and (
                        not isinstance(row['matched_weight'], (int, float)) or isinstance(row['matched_weight'], bool)):
                    raise ValueError('routes.jsonl matched_weight 格式不符')
                if 'over_budget' in row and type(row['over_budget']) is not bool:
                    raise ValueError('routes.jsonl over_budget 须为 bool')
                if 'anchor_z' in row and row['anchor_z'] is not None and (
                        not isinstance(row['anchor_z'], (int, float)) or isinstance(row['anchor_z'], bool)):
                    raise ValueError('routes.jsonl anchor_z 格式不符')
                key = (row['dataset'], row['case'], row['library'], row['arm'], row['id'])
                if key in seen or key not in expected_routes:
                    raise ValueError(f'routes.jsonl 重复或身份不符：{key}')
                seen.add(key)
                rows.append(row)
    if seen != expected_routes:
        raise ValueError('routes.jsonl 缺题')
    return rows


def import_batch36(root, session, answers, runs, routes=None, references=None, *, probes=None, extra_metrics=None):
    """Rolling Parametric Memory Bridge v2.0 答卷、运行记录、多臂训练记录、四态路由记录与三参考 → 校验完整合同后归档至 runs/batch36/<session>/。"""
    root = Path(root)
    session = normalize_batch36_session(session)
    answers_list = _as_paths(answers) if answers else []
    runs_list = _as_paths(runs) if runs else []
    if not answers_list or not runs_list:
        raise ValueError('答卷或运行记录路径为空')

    archive = root / 'runs/batch36' / session.lower()
    pack_path = archive / 'pack.json'
    data = read_json(pack_path)
    if data.get('batch') != 'batch36' or data.get('session') != session:
        raise ValueError(f'batch36/{session}: 题面包身份不符')
    pack_sha256 = file_digest(pack_path)

    ans_runs, ans_run_paths, router_train_items, train_items = [], [], [], []
    for rpath in runs_list:
        obj = read_json(rpath)
        if not isinstance(obj, dict):
            raise ValueError(f'{rpath}: 运行记录必须为 JSON 对象')
        rname = rpath.name
        is_router_train = rname in ('router-v2-train.json', 'router-train.json') or (
            session == 'S1' and 'pack_sha256' not in obj and any(
                k in obj for k in ('shard_invariance_mismatch', 'e_recall', 'e_false_activation', 'holdout', 'thresholds', 'loss')))
        is_train = (not is_router_train) and (
            rname == 'train.json' or (rname.startswith('train-') and rname.endswith('.json')) or (
                'pack_sha256' not in obj and any(
                    k in obj for k in ('loss', 'exposure', 'grad_nonzero', 'grad_norm_nonzero', 'steps', 'samples', 'valid_for_judgment',
                                       'W-A', 'W-B', 'G-down', 'G-o+gate'))))
        if is_router_train:
            if session != 'S1':
                raise ValueError(f'batch36/{session} 不含路由器训练记录')
            router_train_items.append((rpath, obj))
        elif is_train:
            if session == 'S4':
                raise ValueError('batch36/S4 不含训练记录')
            train_items.append((rpath, obj))
        else:
            ans_runs.append(obj)
            ans_run_paths.append(rpath)

    if len(router_train_items) > 1:
        raise ValueError('batch36/S1 只能归档一份 router-v2-train.json')
    if session == 'S1' and train_items:
        raise ValueError('batch36/S1 训练记录应为 router-v2-train.json')
    train_dest_names = []
    for p, obj in train_items:
        if p.name == 'train.json' or (p.name.startswith('train-') and p.name.endswith('.json')):
            train_dest_names.append(p.name)
        elif isinstance(obj.get('arm'), str) and obj['arm'].strip():
            train_dest_names.append(f"train-{obj['arm'].strip()}.json")
        else:
            train_dest_names.append('train.json')
    if len(set(train_dest_names)) != len(train_dest_names):
        raise ValueError(f'batch36/{session} 存在重名训练记录文件')
    if not ans_runs:
        raise ValueError('缺少作答运行记录 run.json')

    ckpts = data.get('checkpoints') or {}
    for run in ans_runs:
        if run.get('error') or run.get('pack_sha256') != pack_sha256:
            raise ValueError('运行失败或题面包摘要不符')
        r_arm, r_sha = run.get('arm'), run.get('checkpoint_sha256')
        if r_arm in ckpts and r_sha is not None and ckpts[r_arm]['sha256'] is not None and r_sha != ckpts[r_arm]['sha256']:
            raise ValueError(f'实验臂 {r_arm} 的检查点摘要与题面包不符')

    expected, counts, expected_routes = {}, Counter(), set()
    for group in data['groups']:
        if not group.get('questions') or not group.get('arms'):
            continue
        dataset, case, side = group['dataset'], group['case'], group['side']
        for arm in group['arms']:
            for q in group['questions']:
                key = (dataset, case, side, arm, q['id'])
                if key in expected:
                    raise ValueError('题面包题号重复')
                expected[key] = dict(id=q['id'], arm=arm, dataset=dataset, case=case, library=side, language=q['language'])
                counts[dataset, arm] += 1
                if arm in BATCH36_ROUTER_ARMS:
                    expected_routes.add(key)

    base_spec = BATCH36_ARMS[session]
    extra_s4 = set(data.get('extra_arms') or ()) if session == 'S4' else set()
    inc_refs = bool(data.get('include_references'))
    req_spec = {
        ds: set(base_spec[ds]) | extra_s4 | (set(BATCH36_REFERENCES) if (inc_refs and ds in ('dev', 'paired')) else set())
        for ds in ('dev', 'paired', 'worlds')
    }
    if {ds for ds, _ in counts} != set(req_spec):
        raise ValueError(f'batch36/{session} 数据集矩阵不符')
    for ds, req_arms in req_spec.items():
        if {arm for d, arm in counts if d == ds} != req_arms:
            raise ValueError(f'batch36/{session} {ds} 实验臂矩阵不符')
    if any(counts['dev', a] != 64 for a in req_spec['dev']) or any(counts['paired', a] != 76 for a in req_spec['paired']):
        raise ValueError(f'batch36/{session} 开发或双库题数不符')

    rows = _validate_rows_and_group(answers_list, expected, by_dataset=True)

    if expected_routes:
        if routes is None:
            raise ValueError('路由臂缺少 routes.jsonl')
        routes_list = _as_paths(routes)
        if not routes_list:
            raise ValueError('路由臂缺少 routes.jsonl')
        route_rows = _validate_routes_files_v36(routes_list, expected_routes)
    else:
        route_rows = None

    probes_obj = None
    if probes is not None:
        probes_obj = dict(probes) if isinstance(probes, dict) else read_json(probes)
        if not isinstance(probes_obj, dict):
            raise ValueError('probes.json 须为 JSON 对象')
    extra_obj = None
    if extra_metrics is not None:
        extra_obj = dict(extra_metrics) if isinstance(extra_metrics, dict) else read_json(extra_metrics)
        if not isinstance(extra_obj, dict):
            raise ValueError('extra_metrics.json 须为 JSON 对象')

    if data.get('include_references') and references is not None:
        raise ValueError('题面包已含内联三参考，不可重复传入 references')
    ref_grouped, ref_meta = (
        _validate_references(references, data, allowed_arms=BATCH36_REFERENCES, default_arms=BATCH36_REFERENCES)
        if references is not None else (None, None)
    )

    paths = []
    for (dataset, case, side, arm), items in rows.items():
        path = archive / 'answers' / dataset / case / side / (arm + '.jsonl')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in items), encoding='utf-8')
        paths.append(path)

    run_copy = archive / 'run.json'
    all_train_objs = [obj for _, obj in router_train_items] + [obj for _, obj in train_items]
    if len(ans_runs) == 1 and not all_train_objs:
        shutil.copyfile(ans_run_paths[0], run_copy)
    else:
        merged_libs = {}
        for run in ans_runs:
            merged_libs.update(run.get('libraries') or {})
        run_copy.write_text(json.dumps(dict(pack_sha256=pack_sha256, libraries=merged_libs, runs=ans_runs + all_train_objs),
                                       ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    paths.append(run_copy)

    if router_train_items:
        src_rt = router_train_items[0][0]
        rt_dest = archive / ('router-train.json' if src_rt.name == 'router-train.json' else 'router-v2-train.json')
        shutil.copyfile(src_rt, rt_dest)
        paths.append(rt_dest)
    for (src_tr, _), dest_name in zip(train_items, train_dest_names, strict=True):
        tr_dest = archive / dest_name
        shutil.copyfile(src_tr, tr_dest)
        paths.append(tr_dest)

    if route_rows is not None:
        routes_dest = archive / 'routes.jsonl'
        routes_dest.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in route_rows), encoding='utf-8')
        paths.append(routes_dest)

    if probes_obj is not None:
        probes_dest = archive / 'probes.json'
        probes_dest.write_text(json.dumps(probes_obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        paths.append(probes_dest)

    if extra_obj is not None:
        extra_dest = archive / 'extra_metrics.json'
        extra_dest.write_text(json.dumps(extra_obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        paths.append(extra_dest)

    if ref_grouped is not None:
        ref_paths = []
        for (dataset, case, side, arm), items in ref_grouped.items():
            rpath = archive / 'references' / dataset / case / side / (arm + '.jsonl')
            rpath.parent.mkdir(parents=True, exist_ok=True)
            rpath.write_text(''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in items), encoding='utf-8')
            ref_paths.append(rpath)
        ref_meta = dict(ref_meta, files={p.relative_to(root).as_posix(): file_digest(p) for p in ref_paths})
        ref_json = archive / 'references.json'
        ref_json.write_text(json.dumps(ref_meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        paths.extend([*ref_paths, ref_json])

    files = {path.relative_to(root).as_posix(): file_digest(path) for path in paths}
    files[pack_path.relative_to(root).as_posix()] = pack_sha256
    manifest_payload = dict(complete=True, batch='batch36', session=session, files=files, inputs=data['inputs'])
    if ref_meta is not None:
        manifest_payload['references'] = ref_meta
    manifest = archive / 'manifest.json'
    manifest.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return manifest
