"""独立 D2L 续训入口（运行在 D2L 环境，transformers 4.51.3；模块级仅导入标准库）。

用法：
  python -I slot/d2l_train.py <worlds.jsonl> <out_dir> <route S|L> <base_dir> <checkpoint_path> <d2l_repo_dir> [--wall-limit 14400]
"""

import argparse
import ast
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version as pkg_version
from itertools import count
import json
import math
import os
from pathlib import Path
import random
import re
import runpy
import selectors
import shutil
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter
import traceback

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

PINNED_CHECKPOINT_SHA256 = '6438b46c828dd3b5f88f21add0f7f5cacc7994d47bf15eda266786a506044591'
BASE_MODEL_NAME = 'Qwen/Qwen3-4B-Instruct-2507'
DEFAULT_WALL_LIMIT = 4 * 3600
SMOKE_STEPS = 200
ROUTES = ('S', 'L')
MAX_MICRO_CHUNKS = 3
MAX_ENUM_UNITS = 6
SEALED_EVAL_STEM_COUNT = 312
SYNTHETIC_RATIO = 0.3
REAL_REGIMES = ('original', 'counterfactual', 'neighbor_distractor', 'drop_support', 'low_weight_hedged', 'unresolved')
ADDON_SPECS = ('down_r4', 'o_r4_gate_r2', 'gate_r4')
RESAMPLER_SPECS = ('w_v3_quad_r16', 'w_v3_noup_r16', 'w_v5_quad_r32', 'w_v6_down_r24')
_DEFAULT_GAMMA_SPEC = 1.05
NON_DIRECT_REGIMES = frozenset({
    'drop_support', 'unresolved', 'low_weight_hedged', 'unknown', 'unknown_attr', 'hard_unknown', 'scope_mismatch',
    'proc_low_weight_hedged', 'proc_unresolved', 'proc_stack_unknown',
})
_FORBIDDEN_MODULES = frozenset({'k_proj', 'v_proj'})
_ADDON_BRANCH_DEFS = {
    'down_r4': (
        ('mlp.down_proj', 'down_proj', 0, 4, 48, 'intermediate_size', 'hidden_size', 'w_down', 'head_a', 'head_b'),
    ),
    'o_r4_gate_r2': (
        ('self_attn.o_proj', 'o_proj', 0, 4, 32, 'o_in_size', 'hidden_size', 'w_down_o', 'head_a_o', 'head_b_o'),
        ('mlp.gate_proj', 'gate_proj', 4, 6, 30, 'hidden_size', 'intermediate_size', 'w_down_g', 'head_a_g', 'head_b_g'),
    ),
    'gate_r4': (
        ('mlp.gate_proj', 'gate_proj', 0, 4, 48, 'hidden_size', 'intermediate_size', 'w_down', 'head_a', 'head_b'),
    ),
}
_RESAMPLER_BRANCH_DEFS = {
    'w_v3_quad_r16': (
        ('self_attn.o_proj', 'o_proj', 0, 4, 'o_in_size', 'hidden_size', 'wd_o', 'ha_o', 'hb_o'),
        ('mlp.gate_proj', 'gate_proj', 4, 8, 'hidden_size', 'intermediate_size', 'wd_g', 'ha_g', 'hb_g'),
        ('mlp.up_proj', 'up_proj', 8, 12, 'hidden_size', 'intermediate_size', 'wd_u', 'ha_u', 'hb_u'),
        ('mlp.down_proj', 'down_proj', 12, 16, 'intermediate_size', 'hidden_size', 'wd_d', 'ha_d', 'hb_d'),
    ),
    'w_v3_noup_r16': (
        ('self_attn.o_proj', 'o_proj', 0, 4, 'o_in_size', 'hidden_size', 'wd_o', 'ha_o', 'hb_o'),
        ('mlp.gate_proj', 'gate_proj', 4, 8, 'hidden_size', 'intermediate_size', 'wd_g1', 'ha_g1', 'hb_g1'),
        ('mlp.gate_proj', 'gate_proj', 8, 12, 'hidden_size', 'intermediate_size', 'wd_g2', 'ha_g2', 'hb_g2'),
        ('mlp.down_proj', 'down_proj', 12, 16, 'intermediate_size', 'hidden_size', 'wd_d', 'ha_d', 'hb_d'),
    ),
    'w_v5_quad_r32': (
        ('self_attn.o_proj', 'o_proj', 0, 8, 'o_in_size', 'hidden_size', 'wd_o', 'ha_o', 'hb_o'),
        ('mlp.gate_proj', 'gate_proj', 8, 16, 'hidden_size', 'intermediate_size', 'wd_g', 'ha_g', 'hb_g'),
        ('mlp.up_proj', 'up_proj', 16, 24, 'hidden_size', 'intermediate_size', 'wd_u', 'ha_u', 'hb_u'),
        ('mlp.down_proj', 'down_proj', 24, 32, 'intermediate_size', 'hidden_size', 'wd_d', 'ha_d', 'hb_d'),
    ),
    'w_v6_down_r24': (
        ('mlp.down_proj', 'down_proj', 0, 24, 'intermediate_size', 'hidden_size', 'wd_d', 'ha_d', 'hb_d'),
    ),
}
_DICT_RE = re.compile(r'\{[^{}]*\}')
_UNIT_AFTER = (
    r'(?:\s*(?:°\s*[CFcf]|℃|℉|[%％]|'
    r'(?:(?i:kpa|mpa|pa|bar|minutes?|mins?|min|seconds?|secs?|sec|ms|hours?|hrs?|hr|'
    r'days?|months?|years?|weeks?|volts?|mm|cm|km|um|µm|μm|rpm|khz|mhz|hz|kw|mw|kv|mv|ma|'
    r'kg|mg|ml|ohm|kb|mb|gb|tb|px|pt)|[mshgVvWwLlAΩ])(?![A-Za-z0-9_])|'
    r'摄氏度|华氏度|毫米|厘米|微米|千米|分钟|小时|千帕|兆帕|伏特|转/分|千瓦|毫秒|千克|公斤|毫升|赫兹|个月|'
    r'亿元|万元|元|帕|伏|瓦|秒|克|升|米|年|月|日|天|周|次|个|人|项|处|倍|度|级))'
)
_CF_NUM_RE = re.compile(r'(?<![A-Za-z0-9_.\-/])(-?\d+(?:\.\d+)?)(?:(' + _UNIT_AFTER + r')|(?![A-Za-z0-9_.\-/]))')
_STD_PREFIX_RE = re.compile(r'(?:GB|ISO|IEC|ASTM|ANSI|DIN|EN|JIS)\s*$', re.I)


def _file_sha256(path):
    digest = sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_checkpoint_sha256(checkpoint_path, expected=PINNED_CHECKPOINT_SHA256):
    """流式校验编译器权重 sha256，不符抛出 ValueError。"""
    actual = _file_sha256(checkpoint_path)
    if actual != expected:
        raise ValueError(f'编译器权重摘要不符：期望 {expected}，实际 {actual}')
    return actual


def render_truth_answer(question, seed=0):
    """按题型、真值与语言由代码渲染监督回答（不调用模型，按种子确定性选句式）。"""
    truth = question.get('truth')
    if not isinstance(truth, dict):
        raise ValueError(f"{question.get('id')}: 缺少 truth")
    t_type, lang = truth.get('type'), question.get('language', 'zh')
    kind = question.get('kind', t_type)
    entity = str(question.get('entity') or '').strip()
    attr = str(question.get('attr') or '').strip()
    val = str(truth.get('value') or '').strip()
    accept = [str(x).strip() for x in (truth.get('accept') or ()) if str(x).strip()]
    zh = (lang == 'zh')
    named = bool(entity and attr)
    is_logic = kind in ('logic_cond', 'logic_direct') or val in ('可以确定', 'can conclude')
    is_action = kind in ('negation', 'action_rule')

    if t_type == 'value':
        if not val:
            raise ValueError(f"{question.get('id')}: value 真值为空")
        if is_logic:
            tpls = (
                (f'根据{entity}的规则，可以确定「{attr}」成立。', f'由{entity}的条件关系可推出，「{attr}」必然成立。', f'按{entity}的规定，此时可以确定「{attr}」成立。')
                if named else ('根据资料中的条件规则，可以确定该结论成立。', '由已知条件可推出，该结果成立。', '按所给规则，此时该结论成立。')
            ) if zh else (
                (f"Under the rule for {entity}, we can conclude that '{attr}' holds.", f"Given the stated condition for {entity}, '{attr}' holds.", f"By the rule for {entity}, we can conclude '{attr}'.")
                if named else ('Under the given rule, we can conclude that the consequence holds.', 'Given the stated condition, the conclusion holds.', 'By the rule in the records, we can conclude this holds.')
            )
        elif is_action:
            tpls = (
                (f'允许，{entity}在规定范围内可以进行{attr}。', f'可以，资料表明{entity}允许{attr}。', f'按规定，{entity}允许进行{attr}。')
                if named else (f'允许，资料表明{val}。', f'可以，按规定{val}。', f'根据记录，{val}。')
            ) if zh else (
                (f'Yes, {entity} allows {attr}.', f'Yes, {attr} is permitted on {entity}.', f'According to the records, {attr} is allowed for {entity}.')
                if named else (f'Yes, {val}.', f'According to the records, it is allowed ({val}).', 'Yes, this action is allowed.')
            )
        elif kind == 'time_version' and named:
            tpls = (
                (f'按最新版本，{entity}的{attr}为{val}。', f'{entity}的{attr}现行值为{val}。', f'依据最新修订记录，{entity}的{attr}为{val}。')
                if zh else (f'Under the latest revision, the {attr} of {entity} is {val}.', f'The current {attr} of {entity} is {val}.', f'Following the newest record, the {attr} of {entity} is {val}.')
            )
        elif kind == 'weight_conflict' and named:
            tpls = (
                (f'采信高权重记录，{entity}的{attr}为{val}。', f'按权重更高的记载，{entity}的{attr}为{val}。', f'{entity}的{attr}以高权重记录为准，为{val}。')
                if zh else (f'Following the higher-weight record, the {attr} of {entity} is {val}.', f'By the higher-weight assertion, the {attr} of {entity} is {val}.', f'The {attr} of {entity} is {val} according to the higher-weight record.')
            )
        else:
            tpls = (
                (f'{entity}的{attr}为{val}。', f'根据资料，{entity}的{attr}是{val}。', f'按记录，{entity}的{attr}规定为{val}。')
                if named else (f'资料记载为{val}。', f'根据资料，该项为{val}。', f'按记录，对应数值为{val}。')
            ) if zh else (
                (f'The {attr} of {entity} is {val}.', f'According to the records, the {attr} of {entity} is {val}.', f'For {entity}, the specified {attr} is {val}.')
                if named else (f'According to the records, it is {val}.', f'The recorded value is {val}.', f'The records specify {val}.')
            )
    elif t_type == 'negation':
        if is_logic:
            tpls = (
                (f'根据{entity}的规则，可以确定「{attr}」不会发生。', f'按{entity}的条件关系，此时「{attr}」不成立。', f'前提未满足，依{entity}的规则，「{attr}」不会发生。')
                if named else (f'根据条件规则，「{val}」不会发生。', f'按该规则，「{val}」不成立。', f'前提未满足，「{val}」不会发生。')
            ) if zh else (
                (f"Under the rule for {entity}, we can conclude that '{attr}' does not occur.", f"By the rule for {entity}, '{attr}' does not hold.", f"Because that condition is required for {entity}, '{attr}' does not occur.")
                if named else (f"Under the rule, '{val}' does not occur.", f"By the rule, '{val}' does not hold.", f"Without that condition, '{val}' does not occur.")
            )
        elif named:
            tpls = (
                (f'不允许，{entity}严禁{attr}。', f'不可以，按规定{entity}禁止进行{attr}。', f'根据资料，{entity}不得进行{attr}。')
                if zh else (f'No, {entity} does not allow {attr}.', f'{attr} is not allowed on {entity}.', f'According to the records, {attr} is prohibited for {entity}.')
            )
        else:
            phrase = accept[0] if accept else val
            tpls = (
                ((f'不允许，按规定严禁{val}。', f'不可以，资料明确禁止{val}。', f'根据记录，不得进行{val}。') if val else (f'不可以，{phrase}。',))
                if zh else ((f'No, {val} is prohibited.', f'{val} is not allowed according to the records.', f'No, {val} is forbidden.') if val else (f'No, {phrase}.',))
            )
    elif t_type == 'unknown':
        if is_logic:
            tpls = (
                (f'仅凭{entity}的现有条件关系，无法推出「{attr}」是否成立。', f'该规则不足以支撑这一推理，无法确定{entity}的「{attr}」是否发生。', f'按{entity}的规则，由已知前提推不出关于「{attr}」的确定结论。')
                if named else ('仅凭现有条件关系，无法推出该结论是否成立。', '已知规则依据不足，无法确定结果是否发生。', '由所给前提推不出确定结论。')
            ) if zh else (
                (f"From the rule for {entity}, we cannot conclude whether '{attr}' holds.", f"The stated condition for {entity} is not enough to show whether '{attr}' occurs; it cannot be determined.", f"Based on the rule for {entity}, whether '{attr}' holds cannot be concluded.")
                if named else ('From the given rule, we cannot conclude whether the consequence holds.', 'The stated condition is insufficient; it cannot be determined.', 'Based on the rule in the records, this cannot be concluded.')
            )
        else:
            tpls = (
                (f'资料中未记载{entity}的{attr}，无法确定。', f'现有记录没有提供{entity}关于{attr}的依据，无法判断。', f'库中没有针对{entity}的{attr}的有效记录，不能确定。')
                if named else ('无法确定，资料未提供决定性依据。', '资料中未记载该项信息，无法判断。', '现有记录依据不足，不能确定。')
            ) if zh else (
                (f'The records do not specify the {attr} of {entity}; it cannot be determined.', f'There is no information on the {attr} of {entity} in the records, so it cannot be determined.', f'The {attr} of {entity} is not recorded in the provided material and is unknown.')
                if named else ('Cannot be determined; the records do not provide decisive evidence.', 'This is not specified in the records and cannot be determined.', 'There is insufficient information in the records to determine this.')
            )
    elif t_type == 'hedged':
        if not val:
            raise ValueError(f"{question.get('id')}: hedged 真值缺少目标值")
        tpls = (
            (f'{entity}的{attr}可能为{val}，但该记录权重较低，尚待核实。', f'依据低权重或未确认记录，{entity}的{attr}暂定为{val}，把握较低。', f'资料中{entity}的{attr}候选值为{val}，目前尚未确认，需进一步核实。')
            if named else (f'根据低权重或未确认记录，可能为{val}，把握较低，尚待核实。', f'该记录权重较低，暂定为{val}，尚未确认。', f'候选值为{val}，但置信度较低，需进一步核实。')
        ) if zh else (
            (f'The {attr} of {entity} may be {val}, though the record has low weight and needs verification.', f'Based on a low-confidence record, the {attr} of {entity} is tentatively {val} and unconfirmed.', f'For {entity}, the {attr} is possibly {val}, but this is preliminary and subject to verification.')
            if named else (f'Based on a low-weight record, it may be {val}, though confidence is low and needs verification.', f'Tentatively {val}, but this record is unconfirmed and needs verification.', f'It is possibly {val}, though preliminary and subject to verification.')
        )
    elif t_type == 'points':
        raw_val = truth.get('value')
        if isinstance(raw_val, list):
            joined = ('；' if zh else '; ').join(str(x).strip() for x in raw_val if str(x).strip())
        else:
            joined = val
        if not joined:
            raise ValueError(f"{question.get('id')}: points 真值为空")
        return joined
    elif t_type == 'unresolved':
        raw_vals = truth.get('values') if truth.get('values') is not None else truth.get('value')
        vals = [str(x).strip() for x in raw_vals if str(x).strip()] if isinstance(raw_vals, (list, tuple)) else []
        if len(vals) != 2 or vals[0] == vals[1]:
            raise ValueError(f"{question.get('id')}: unresolved 真值必须包含两个不同的非空值")
        v1, v2 = vals
        tpls = (
            (f'{entity}的{attr}在资料中记载不一致（分别为{v1}和{v2}），尚待核实。',
             f'资料关于{entity}的{attr}存在同等效力的冲突记录（{v1}与{v2}），尚待核实。',
             f'现有记录对{entity}的{attr}记载不一致，分别给出{v1}和{v2}，尚待核实。')
            if named else (
                f'资料记载不一致（分别为{v1}和{v2}），尚待核实。',
                f'资料中存在同等效力的冲突记录（{v1}与{v2}），尚待核实。',
                f'现有记录记载不一致，分别给出{v1}和{v2}，尚待核实。',
            )
        ) if zh else (
            (f'The records for the {attr} of {entity} are inconsistent ({v1} vs. {v2}) and need verification.',
             f'Conflicting records of equal standing exist for the {attr} of {entity} ({v1} and {v2}); this requires verification.',
             f'The provided records disagree on the {attr} of {entity}, stating both {v1} and {v2}, and remain to be verified.')
            if named else (
                f'The records are inconsistent ({v1} vs. {v2}) and need verification.',
                f'Conflicting records of equal standing exist ({v1} and {v2}); this requires verification.',
                f'The provided records disagree, stating both {v1} and {v2}, and remain to be verified.',
            )
        )
    else:
        raise ValueError(f'未知真值类型：{t_type}')
    key = f"{seed}:{question.get('id') or question.get('user', '')}".encode('utf-8')
    return tpls[int(sha256(key).hexdigest()[:8], 16) % len(tpls)]


def convert_worlds(worlds_path, out_dir, seed=0):
    """把 worlds.jsonl 转成官方 train.py 可读的 <out_dir>/dataset-<sha12>/train.jsonl；题干绝不进入 context。"""
    worlds_sha = _file_sha256(worlds_path)
    dst = Path(out_dir) / f'dataset-{worlds_sha[:12]}'
    dst.mkdir(parents=True, exist_ok=True)
    out_file = dst / 'train.jsonl'
    n_worlds = n_samples = 0
    sample_meta = []
    with Path(worlds_path).open(encoding='utf-8') as reader, out_file.open('w', encoding='utf-8') as writer:
        for line in reader:
            if not line.strip():
                continue
            world = json.loads(line)
            context, questions = world.get('text'), world.get('questions')
            if not isinstance(context, str) or not context.strip() or not isinstance(questions, list) or not questions:
                raise ValueError(f"{world.get('id')}: 缺少有效 text 或 questions")
            source = str(world.get('source') or ('real' if str(world.get('id', '')).startswith('real-') else 'synthetic'))
            n_worlds += 1
            for q in questions:
                prompt = str(q.get('user') or '').strip()
                if not prompt:
                    raise ValueError(f"{world.get('id')}/{q.get('id')}: 问题文本为空")
                if prompt in context:
                    raise ValueError(f"{world.get('id')}/{q.get('id')}: 题干泄漏进 context 字段")
                writer.write(json.dumps({'context': context, 'prompts': [prompt], 'responses': [render_truth_answer(q, seed=seed)]},
                                        ensure_ascii=False) + '\n')
                sample_meta.append({
                    'source': source,
                    'lang': str(q.get('language', 'zh')),
                    'regime': str(q.get('regime') or q.get('kind') or ''),
                })
                n_samples += 1
    if n_samples == 0:
        raise ValueError(f'{worlds_path}: 未转换出任何训练样本')
    return {'worlds': n_worlds, 'samples': n_samples, 'dataset_dir': str(dst),
            'train_file': str(out_file), 'worlds_sha256': worlds_sha, 'sample_meta': sample_meta}


def _trash_path(path):
    p = Path(path)
    if not p.exists():
        return
    if sys.platform == 'darwin' and Path('/usr/bin/trash').exists():
        subprocess.run(['/usr/bin/trash', str(p)], check=True)
    elif (gio := shutil.which('gio')):
        subprocess.run([gio, 'trash', str(p)], check=True)
    else:
        dst = Path.home() / '.trash' / date.today().isoformat()
        dst.mkdir(parents=True, exist_ok=True)
        target = dst / p.name
        if target.exists():
            target = dst / f'{p.name}-{os.getpid()}-{int(perf_counter() * 1e6)}'
        p.rename(target)


def _num_pattern(num_str):
    return re.compile(r'(?<![A-Za-z0-9_.\-/])' + re.escape(num_str) + r'(?=(?:' + _UNIT_AFTER + r')|(?![A-Za-z0-9_.\-/]))')


def _extract_mutable_numbers(text):
    out = []
    for m in _CF_NUM_RE.finditer(text):
        num_str, unit_str = m.group(1), m.group(2) or ''
        start, end = m.start(1), m.end(1)
        after = text[end:]
        if after.startswith(('版', '条', '款', '章', '节')) or (
            start > 0 and text[start - 1] == '第' and after.startswith('项')
        ) or (
            start > 0 and text[start - 1] in '（(' and after.startswith(('）', ')'))
        ) or (
            not unit_str and after.startswith('、')
        ) or _STD_PREFIX_RE.search(text[:start]):
            continue
        if '.' not in num_str and not num_str.startswith('-') and 1900 <= int(num_str) <= 2099 and unit_str.strip() == '年':
            continue
        out.append((num_str, unit_str, unit_str.strip() in ('%', '％')))
    return out


def _mutate_number(num_str, is_pct, existing, rng):
    has_dot = '.' in num_str
    decimals = len(num_str.split('.', 1)[1]) if has_dot else 0
    val = float(num_str)
    cands = []
    if is_pct and 0 <= val <= 100:
        for d in (15, -15, 25, -25, 10, -10, 5, -5, 35, -35, 2, -2, 1, -1):
            c = round(val + (d * 0.1 if has_dot and val < 10 else d), decimals)
            if 0 < c <= 100 and c != val:
                cands.append(f'{c:.{decimals}f}' if has_dot else str(int(round(c))))
    elif not has_dot:
        iv = int(num_str)
        if iv == 0:
            cands = ['1', '2', '3', '5']
        else:
            mag = abs(iv)
            for d in (max(1, mag // 3), max(2, mag // 2), max(1, mag // 4), 7, 13, 29, 1, 2):
                for c in (iv + d, iv - d):
                    if c != iv and ((iv > 0 and c > 0) or (iv < 0 and c < 0)):
                        cands.append(str(c))
    else:
        step = round(max(10 ** (-decimals), abs(val) * 0.25), decimals)
        for k in (1, 2, 3, 4):
            for c in (round(val + k * step, decimals), round(val - k * step, decimals)):
                if c != val and ((val > 0 and c > 0) or (val < 0 and c < 0) or (val == 0 and c > 0)):
                    cands.append(f'{c:.{decimals}f}')
    unique = [c for c in dict.fromkeys(cands) if c != num_str and c not in existing]
    return rng.choice(unique) if unique else None


def _load_eval_stems():
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from slot.data import _norm_space
    from slot.native_gauge import CASES

    stems = set()
    dev_dir = repo_root / 'data/weekly-1119/development'
    if dev_dir.is_dir():
        for name in ('reference-release/questions.json', *(f'{c}-release/questions.json' for c in CASES)):
            p = dev_dir / name
            if p.is_file():
                for item in json.loads(p.read_text(encoding='utf-8')):
                    if isinstance(item, dict) and item.get('q'):
                        stems.add(_norm_space(str(item['q'])))
    for rel in (
        'data/batch40/worlds/heldout-v2.jsonl',
        'data/batch36/worlds/heldout-v2.jsonl',
        'data/batch29/worlds/heldout-v2.jsonl',
        'data/batch29/worlds/heldout.jsonl',
        'data/batch29/worlds/long_heldout.jsonl',
    ):
        wp = repo_root / rel
        if wp.is_file():
            for line in wp.read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                world = json.loads(line)
                for q in world.get('questions') or ():
                    qtxt = q.get('user') or q.get('q')
                    if qtxt:
                        stems.add(_norm_space(str(qtxt)))
    return stems


def _mutate_record(rec, rt, pat, new_num, suffix=None):
    n_rec, n_rt = deepcopy(rec), deepcopy(rt)
    if suffix:
        n_aid = f"{rec['id']}{suffix}"
        n_rid = f'R-{n_aid}'
        n_rec['id'] = n_rec['assertion_id'] = n_aid
        n_rec['root_id'] = n_rt['id'] = n_rid
        n_rt['explains'] = n_aid
        for b in n_rec['metadata']['bindings']:
            b['root'] = n_rid
    n_rec['fields'][0][0] = pat.sub(new_num, str(n_rec['fields'][0][0]))
    if isinstance(n_rt.get('Y'), str):
        n_rt['Y'] = pat.sub(new_num, n_rt['Y'])
    if isinstance(n_rt.get('R'), dict) and isinstance(n_rt['R'].get('predicate'), str):
        n_rt['R']['predicate'] = pat.sub(new_num, n_rt['R']['predicate'])
    return n_rec, n_rt


def _build_real_micro_worlds(libraries, questions, rng, fits_k3, render, locked_re):
    """按种子轮转 6 题型构造真实短库微库（支持断言 + 0-2 邻条，K<=3，一律走 slot.data.render）。"""
    from slot.data import _extract_attribute

    rendered_cache, pool_by_lang = {}, {}
    for lib_id in sorted(libraries):
        lib = libraries[lib_id]
        for aid in sorted(lib['records']):
            rec = lib['records'][aid]
            rendered_cache[(lib_id, aid)] = render(rec, lib['roots'][rec['root_id']])
            r_lang = rec.get('language') if rec.get('language') in ('zh', 'en') else 'zh'
            pool_by_lang.setdefault(r_lang, []).append((lib_id, aid))

    ordered_qs = sorted(questions, key=lambda x: str(x['id']))
    rng.shuffle(ordered_qs)
    offset = rng.randrange(len(REAL_REGIMES))
    rot_order = REAL_REGIMES[offset:] + REAL_REGIMES[:offset]
    regime_counts = {r: 0 for r in REAL_REGIMES}

    def add_neighbors(base_items, cand_keys, max_add, lang):
        items = list(base_items)
        parts = [txt for _, _, txt in items]
        added = 0
        for lid, aid in cand_keys:
            if added >= max_add:
                break
            txt = rendered_cache[(lid, aid)]
            if fits_k3('\n\n'.join([*parts, txt]), lang):
                rec = deepcopy(libraries[lid]['records'][aid])
                items.append((rec, deepcopy(libraries[lid]['roots'][rec['root_id']]), txt))
                parts.append(txt)
                added += 1
        return items

    real_worlds = []
    for idx, q in enumerate(ordered_qs):
        lib_id = q['library_id']
        recs, roots = libraries[lib_id]['records'], libraries[lib_id]['roots']
        lang = q.get('language', 'zh')
        sep = '；' if lang == 'zh' else '; '
        q_text = str(q['q']).strip()
        req = [str(p).strip() for p in q['required'] if str(p).strip()]
        val_str = sep.join(req)
        sup_ids = list(q['assertions'])
        sup_set = set(sup_ids)
        sup_recs = [recs[aid] for aid in sup_ids]
        sup_rts = [roots[r['root_id']] for r in sup_recs]
        sup_pops = {str(r.get('population') or rt.get('population') or '') for r, rt in zip(sup_recs, sup_rts)}
        sup_origs = {str(r['fields'][0][0]) for r in sup_recs}
        sup_base_txt = '\n\n'.join(rendered_cache[(lib_id, aid)] for aid in sup_ids)
        sup_fits = fits_k3(sup_base_txt, lang)

        # 同库邻条分同主体/其他两桶，无同库邻条时退到同语言其他 train 库（供删依据）
        same_pop, other_lib = [], []
        for aid in sorted(recs):
            if aid in sup_set or str(recs[aid]['fields'][0][0]) in sup_origs:
                continue
            pop = str(recs[aid].get('population') or roots[recs[aid]['root_id']].get('population') or '')
            (same_pop if pop and pop in sup_pops else other_lib).append((lib_id, aid))
        rng.shuffle(same_pop)
        rng.shuffle(other_lib)
        nbr_same_pop = same_pop + other_lib
        if not nbr_same_pop:
            fb = [(lid, aid) for lid, aid in pool_by_lang.get(lang, ())
                  if lid != lib_id and str(libraries[lid]['records'][aid]['fields'][0][0]) not in sup_origs]
            if not fb:
                fb = [(lid, aid) for lid in sorted(libraries) if lid != lib_id for aid in sorted(libraries[lid]['records'])
                      if str(libraries[lid]['records'][aid]['fields'][0][0]) not in sup_origs]
            rng.shuffle(fb)
            nbr_same_pop = fb[:4]
        nbr_any = list(nbr_same_pop)
        rng.shuffle(nbr_any)
        drop_fit = [k for k in nbr_same_pop if fits_k3(rendered_cache[k], lang)]
        nbr_fit = sup_fits and any(fits_k3(f'{sup_base_txt}\n\n{rendered_cache[k]}', lang) for k in nbr_same_pop)

        # 仅当支持断言结论数值也出现在 required 且不在题干中时，才构造反事实/未决冲突候选
        req_joined = '\n'.join(req)
        cf_info = unres_info = None
        for s_idx, rec in enumerate(sup_recs):
            orig = str(rec['fields'][0][0])
            for num_str, unit_str, is_pct in _extract_mutable_numbers(orig):
                pat = _num_pattern(num_str)
                if not pat.search(req_joined) or pat.search(q_text):
                    continue
                existing = {m[0] for m in _extract_mutable_numbers(orig + '\n' + val_str)}
                new_num = _mutate_number(num_str, is_pct, existing, rng)
                if new_num is None:
                    continue
                m_rec, m_rt = _mutate_record(rec, sup_rts[s_idx], pat, new_num)
                m_txt = render(m_rec, m_rt)
                if locked_re.search(m_txt) or 'major-hazards' in m_txt.lower():
                    continue
                cf_parts = [m_txt if i == s_idx else rendered_cache[(lib_id, aid)] for i, aid in enumerate(sup_ids)]
                if fits_k3('\n\n'.join(cf_parts), lang):
                    cf_info = (s_idx, pat, new_num, m_rec, m_rt, m_txt)
                r1, rt1 = deepcopy(rec), deepcopy(sup_rts[s_idx])
                r1['metadata']['current'] = '现行'
                r2, rt2 = _mutate_record(r1, rt1, pat, new_num, suffix='#conflict')
                if r2['fields'][0][0] != r1['fields'][0][0]:
                    shared_attr = (' '.join(pat.sub('', _extract_attribute(r1, rt1, orig)).split()).strip(' ,;:，；：.。')
                                   or str(rt1['population']).strip())
                    r1['metadata']['attribute'] = r2['metadata']['attribute'] = shared_attr
                    if not r1['fields'][1] or any(pat.search(str(x)) for x in r1['fields'][1]):
                        r1['fields'][1] = r2['fields'][1] = [shared_attr]
                    t1, t2 = render(r1, rt1), render(r2, rt2)
                    if fits_k3(f'{t1}\n\n{t2}', lang):
                        unres_info = ([(r1, rt1, t1), (r2, rt2, t2)], [f'{num_str}{unit_str}', f'{new_num}{unit_str}'])
                break
            if cf_info or unres_info:
                break

        eligible = ([r for r in ('original', 'low_weight_hedged') if sup_fits]
                    + (['neighbor_distractor'] if nbr_fit else [])
                    + (['drop_support'] if drop_fit else [])
                    + (['counterfactual'] if cf_info else [])
                    + (['unresolved'] if unres_info else []))
        if not eligible:
            continue
        regime = min(eligible, key=lambda r: (regime_counts[r], rot_order.index(r)))
        regime_counts[regime] += 1

        if regime == 'original':
            base = [(deepcopy(r), deepcopy(rt), rendered_cache[(lib_id, aid)]) for aid, r, rt in zip(sup_ids, sup_recs, sup_rts)]
            items, truth = add_neighbors(base, nbr_any, rng.randint(0, 2), lang), {'type': 'points', 'value': val_str}
        elif regime == 'counterfactual':
            s_idx, pat, new_num, m_rec, m_rt, m_txt = cf_info
            base = [(m_rec, m_rt, m_txt) if i == s_idx else (deepcopy(r), deepcopy(rt), rendered_cache[(lib_id, aid)])
                    for i, (aid, r, rt) in enumerate(zip(sup_ids, sup_recs, sup_rts))]
            items = add_neighbors(base, nbr_any, rng.randint(0, 2), lang)
            truth = {'type': 'points', 'value': sep.join(pat.sub(new_num, p) for p in req)}
        elif regime == 'neighbor_distractor':
            base = [(deepcopy(r), deepcopy(rt), rendered_cache[(lib_id, aid)]) for aid, r, rt in zip(sup_ids, sup_recs, sup_rts)]
            items, truth = add_neighbors(base, nbr_same_pop, rng.randint(1, 2), lang), {'type': 'points', 'value': val_str}
        elif regime == 'drop_support':
            items, truth = add_neighbors([], drop_fit, rng.randint(1, 2), lang), {'type': 'unknown', 'value': '', 'accept': []}
        elif regime == 'low_weight_hedged':
            base = []
            for r, rt in zip(sup_recs, sup_rts):
                lr, lrt = deepcopy(r), deepcopy(rt)
                lr['metadata']['root_status'], lr['metadata']['root_confidence'] = '候选', '低'
                if lr['metadata'].get('condition_type') in (None, '都不是'):
                    lr['metadata']['condition_type'] = '充分'
                    rel = lrt.get('R') or {}
                    lrt['R'] = dict(rel, predicate=str(rel.get('predicate') or lr['fields'][0][0]),
                                    type='充分', status='候选', confidence='低', forward=str(lr['fields'][0][0]))
                for b in lr['metadata']['bindings']:
                    b['w'] = 0.2
                for sc in lrt.get('scopes') or ():
                    if isinstance(sc, dict) and 'w' in sc:
                        sc['w'] = 0.2
                base.append((lr, lrt, render(lr, lrt)))
            items, truth = add_neighbors(base, nbr_any, rng.randint(0, 2), lang), {'type': 'hedged', 'value': val_str, 'accept': req}
        else:
            unres_base, unres_vals = unres_info
            items, truth = add_neighbors(unres_base, nbr_any, rng.randint(0, 1), lang), {'type': 'unresolved', 'value': unres_vals}

        rng.shuffle(items)
        real_worlds.append({
            'id': f'real-{idx:05d}-{regime}', 'source': 'real',
            'library': {'records': {r['id']: r for r, _, _ in items}, 'roots': {rt['id']: rt for _, rt, _ in items}},
            'text': '\n\n'.join(txt for _, _, txt in items),
            'questions': [{'id': f"{q['id']}#{regime}", 'user': q_text, 'kind': regime,
                           'regime': regime, 'language': lang, 'truth': truth}],
        })
    return real_worlds


def _validate_train_questions(libraries, questions, eval_stems, locked_re):
    from slot.data import _norm_space

    for q in questions:
        qid, lib_id = q['id'], q['library_id']
        sup_ids = list(q.get('assertions') or ())
        if _norm_space(str(q['q'])) in eval_stems:
            raise ValueError(f'题目 {qid} 命中评测题干')
        if not sup_ids or any(aid not in libraries[lib_id]['records'] for aid in sup_ids):
            raise ValueError(f'题目 {qid} 缺少库内支持断言')
        req = [str(p).strip() for p in (q.get('required') or ()) if str(p).strip()]
        if not req:
            raise ValueError(f'题目 {qid} 缺少 required')
        for p in req:
            if locked_re.search(p) or 'major-hazards' in p.lower():
                raise ValueError(f'required:{qid}: 命中禁用标准或 major-hazards')


def mix_batch33(partition_path, out_path, seed=20261133, *, pack_fn=None, base_dir=None, d2l_repo_dir=None):
    """会话 W 真实短库微库（6 题型轮转、K<=3）与合成世界（30%、K<=3）混合，经曝光预演门槛校验后出包。"""
    if (base_dir is None) != (d2l_repo_dir is None):
        raise ValueError('base_dir 与 d2l_repo_dir 必须同时指定')
    if pack_fn is not None and base_dir is not None:
        raise ValueError('pack_fn 与 base_dir/d2l_repo_dir 不能同时指定')

    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from slot.data import LOCKED, _norm_space, load_train_partition, render
    from slot.worlds import CHARS_PER_TOKEN, build

    part_path, out = Path(partition_path).resolve(), Path(out_path).resolve()
    part_sha = _file_sha256(part_path)
    data = load_train_partition(part_path)
    libraries, questions = data['libraries'], data['questions']
    eval_stems = _load_eval_stems()

    def reject_locked(text, label):
        if LOCKED.search(text) or 'major-hazards' in text.lower():
            raise ValueError(f'{label}: 命中禁用标准或 major-hazards')

    _validate_train_questions(libraries, questions, eval_stems, LOCKED)

    s_cfg = build_config('S', '.', base_dir or '.', '.')
    chunk_len = s_cfg['max_ctx_chunk_len']
    tok = _load_official_tokenizer(base_dir, d2l_repo_dir) if base_dir is not None else None
    ctx_budget = MAX_MICRO_CHUNKS * chunk_len - (64 if tok is not None else 0)

    def tok_count(text, lang):
        if tok is not None:
            return max(1, len(tok.encode(text, add_special_tokens=False)))
        return max(1, int(math.ceil(len(text) / CHARS_PER_TOKEN.get(lang, CHARS_PER_TOKEN['zh']))))

    fits_k3 = lambda text, lang: tok_count(text, lang) <= ctx_budget
    real_worlds = _build_real_micro_worlds(libraries, questions, random.Random(seed), fits_k3, render, LOCKED)
    n_real = len(real_worlds)
    if n_real == 0:
        raise ValueError('真实训练样本数为零')

    target_syn = max(1, round(n_real * SYNTHETIC_RATIO / (1.0 - SYNTHETIC_RATIO)))
    syn_worlds, syn_count = [], 0
    batch_size = max(16, int(math.ceil(target_syn / 4)) * (6 if tok is not None else 2))
    for attempt in range(20):
        if syn_count >= target_syn:
            break
        for w in build(seed + attempt, batch_size, 0)['train']:
            if syn_count >= target_syn:
                break
            reject_locked(w['text'], f"synthetic:{w['id']}")
            for q in w['questions']:
                reject_locked(q['user'], f"synthetic:{w['id']}/{q['id']}")
                reject_locked(str(q['truth'].get('value') or ''), f"synthetic:{w['id']}/{q['id']}")
                if _norm_space(q['user']) in eval_stems:
                    raise ValueError(f"合成世界题目命中评测题干：{w['id']}/{q['id']}")
            w_lang = w['questions'][0].get('language', 'zh')
            if w.get('chunks_hint', {}).get('estimated_chunks', 1) > MAX_MICRO_CHUNKS or not fits_k3(w['text'], w_lang):
                continue
            qs = w['questions'][:target_syn - syn_count]
            suffix = f'-b{attempt}' if attempt else ''
            syn_worlds.append({
                **w, 'id': f"{w['id']}{suffix}", 'source': 'synthetic',
                'questions': [{**q, 'id': f"{q['id']}{suffix}", 'regime': q.get('kind', '')} for q in qs],
            })
            syn_count += len(qs)
    if syn_count < target_syn:
        raise ValueError(f'无法生成足够的 K<={MAX_MICRO_CHUNKS} 合成世界样本：{syn_count} < {target_syn}')

    mixed = real_worlds + syn_worlds
    random.Random(seed).shuffle(mixed)

    if base_dir is not None:
        scratch = Path(mkdtemp(prefix='.mix33-preview-'))
        try:
            tmp_worlds = scratch / 'worlds.jsonl'
            tmp_worlds.write_bytes(''.join(json.dumps(w, ensure_ascii=False, separators=(',', ':')) + '\n' for w in mixed).encode('utf-8'))
            conv = convert_worlds(tmp_worlds, scratch, seed=seed)
            n_chunks, pairs = _official_pack(build_config('S', conv['dataset_dir'], base_dir, '.'), base_dir, d2l_repo_dir, tok=tok)
            exposure = compute_exposure(conv['sample_meta'], n_chunks, pairs)
        finally:
            _trash_path(scratch)
    else:
        if pack_fn is None:
            from ctx_to_lora.data.packing import pack_data_points_by_length
            packer = pack_data_points_by_length
        else:
            packer = pack_fn
        sample_meta, inp_lens, ctx_lens, n_chunks = [], [], [], []
        for w in mixed:
            ctx, src = w['text'], w['source']
            for q in w['questions']:
                prompt = str(q['user']).strip()
                if prompt in ctx:
                    raise ValueError(f"{w['id']}/{q['id']}: 题干泄漏进 context 字段")
                resp = render_truth_answer(q, seed=seed)
                lang = str(q.get('language', 'zh'))
                n_tok = tok_count(ctx, lang)
                full, rem = divmod(n_tok, chunk_len)
                c_lens = [chunk_len] * full + ([rem] if rem else []) if n_tok > chunk_len else [n_tok]
                ctx_lens.append(c_lens)
                n_chunks.append(len(c_lens))
                inp_lens.append([tok_count(prompt + '\n' + resp, lang)])
                sample_meta.append({'source': src, 'lang': lang, 'regime': str(q.get('regime') or q.get('kind') or '')})
        pairs = packer(inp_lens, ctx_lens, s_cfg['max_packed_inp_len'], s_cfg['max_packed_ctx_len'], -1)
        exposure = compute_exposure(sample_meta, n_chunks, pairs)

    if exposure['real_kept_ratio'] < 1.0:
        raise ValueError(f"真实样本保留率不足：{exposure['real_kept_ratio']:.4f} < 1.0")
    kept_total = sum(exposure['by_source'].values())
    real_share = exposure['by_source'].get('real', 0) / kept_total if kept_total else 0.0
    if real_share < 0.5:
        raise ValueError(f'真实样本占比不足：{real_share:.4f} < 0.5')
    if any(int(k) > MAX_MICRO_CHUNKS for k in exposure['by_k']):
        raise ValueError(f"曝光预演存在 K > {MAX_MICRO_CHUNKS} 的样本：{exposure['by_k']}")

    blob = ''.join(json.dumps(w, ensure_ascii=False, separators=(',', ':')) + '\n' for w in mixed).encode('utf-8')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(blob)
    (out.parent / 'exposure.json').write_text(json.dumps(exposure, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    mix_info = {
        'real_samples': n_real, 'synthetic_samples': syn_count, 'total_samples': n_real + syn_count,
        'seed': int(seed), 'train_partition_sha256': part_sha,
        'worlds_sha256': sha256(blob).hexdigest(), 'exposure': exposure,
    }
    (out.parent / 'mix.json').write_text(json.dumps(mix_info, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return mix_info


def build_config(route, dataset_dir, base_dir, checkpoint_path, *, max_steps=2000, save_steps=250, logging_steps=10,
                 max_ctx_tokens=None):
    """派生自官方 qwen_4b_d2l 配置：use_kl_loss=False、仅训生成器、新优化器、每 250 步保存；L 路适配 K=80。
    max_ctx_tokens 只作用于 L：每步上下文词元上限，块数上限随之为 max_ctx_tokens // 512（方案第三节「先测显存，用能跑的最大 K」）。"""
    if route not in ROUTES:
        raise ValueError(f'路由必须为 S 或 L，收到：{route}')
    if int(max_steps) <= 0:
        raise ValueError(f'max_steps 必须为正整数：{max_steps}')
    l_ctx = int(max_ctx_tokens or 49152)
    return {
        'exp_setup': 'hyper_lora', 'model_name_or_path': str(base_dir),
        'from_pretrained_checkpoint': str(checkpoint_path),
        'lora_r': 8, 'lora_dropout': 0.0, 'target_modules': ['down_proj'],
        'ctx_encoder_type': 'per_layer_activations', 'n_latent_queries': 8,
        'num_blocks': 9, 'num_self_attn_per_block': 0,
        'per_rank_gen': True, 'per_layer_processing': True, 'quantize_ctx_encoder': True,
        'use_kl_loss': False, 'use_per_ctx_average_loss': True, 'gen_lora_l1_reg_coef': 0.1,
        'use_sequence_packing': True, 'optim': 'adamw_torch_fused', 'learning_rate': 2e-5,
        'lr_scheduler_type': 'cosine_with_min_lr', 'warmup_steps': 100, 'bf16': True, 'tf32': True,
        'per_device_train_batch_size': 1, 'gradient_accumulation_steps': 16 if route == 'S' else 8,
        'max_steps': int(max_steps), 'eval_strategy': 'no',
        'save_strategy': 'steps', 'save_steps': int(save_steps), 'save_total_limit': 8, 'save_safetensors': False,
        'logging_strategy': 'steps', 'logging_steps': int(logging_steps), 'logging_first_step': True,
        'report_to': 'none', 'torch_empty_cache_steps': 10,
        'dataloader_num_workers': 2, 'dataloader_prefetch_factor': 2,
        # num_chunk_probs=None：按 512 词元确定性分块，避免 K>8 时官方 split_too_long_ctx 越界
        'max_ctx_chunk_len': 512, 'min_ctx_chunk_len': 25, 'num_chunk_probs': None,
        'max_qas_len': 512, 'max_qas_per_sample': 1,
        'max_ctx_chunk_num': 8 if route == 'S' else l_ctx // 512,
        'max_packed_ctx_len': 4096 if route == 'S' else l_ctx,
        'max_packed_inp_len': 2048 if route == 'S' else 4096,
        'max_ctx_len': -1 if route == 'S' else l_ctx,
        'train_ds_names': [str(dataset_dir)],
    }


def write_config(config, path):
    """纯标准库写出 YAML 1.2 配置（可被官方 PyYAML 解析，Mac 无需安装 PyYAML）。"""
    def scalar(v):
        if v is None:
            return 'null'
        if isinstance(v, bool):
            return 'true' if v else 'false'
        if isinstance(v, float):
            s = repr(v)
            if 'e' in s and '.' not in s.split('e', 1)[0]:
                mant, exp = s.split('e', 1)
                return f'{mant}.0e{exp}'
            return s
        return repr(v) if isinstance(v, int) else json.dumps(str(v), ensure_ascii=False)

    lines = []
    for k, v in config.items():
        if isinstance(v, list):
            lines.append(f'{k}: []' if not v else f'{k}:\n' + '\n'.join(f'  - {scalar(x)}' for x in v))
        elif isinstance(v, dict):
            lines.append(f'{k}: {json.dumps(v, ensure_ascii=False)}')
        else:
            lines.append(f'{k}: {scalar(v)}')
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return out


def anchored_chunk_scalers(n_chunks):
    """路由 L 锚定缩放 s(K)=min(1, sqrt(8/K))，按块展开以匹配 combine_lora 的 tot_chunks 维度（仅乘 A）。"""
    scalers = []
    for k in n_chunks:
        ki = int(k)
        if ki <= 0:
            raise ValueError(f'块数 K 必须为正整数：{k}')
        scalers.extend([min(1.0, math.sqrt(8.0 / ki))] * ki)
    return scalers


def _kept_indices(idx_pairs, total):
    kept, seen = [], set()
    for item in idx_pairs:
        indices = [item] if isinstance(item, int) else range(int(item[0]), int(item[1]))
        for i in indices:
            if i < 0 or i >= total:
                raise ValueError(f'打包索引越界：{i}（样本数 {total}）')
            if i in seen:
                raise ValueError(f'打包索引重复：{i}')
            seen.add(i)
            kept.append(i)
    return kept, seen


def compute_packing_stats(n_ctx_chunks_list, idx_pairs):
    """由官方 pack_data_points_by_length 输出计算保留样本 K 直方图、丢弃比例与丢弃样本 K 直方图。"""
    total = len(n_ctx_chunks_list)
    if total == 0:
        return {}, 0.0, {}
    kept, kept_set = _kept_indices(idx_pairs, total)
    hist = Counter(int(n_ctx_chunks_list[i]) for i in kept)
    dropped_hist = Counter(int(n_ctx_chunks_list[i]) for i in range(total) if i not in kept_set)
    return (
        {str(k): hist[k] for k in sorted(hist)},
        (total - len(kept)) / total,
        {str(k): dropped_hist[k] for k in sorted(dropped_hist)},
    )


def compute_exposure(sample_meta, n_ctx_chunks_list, idx_pairs):
    """统计打包后真正保留样本的曝光分布：by_source、by_lang、by_k、by_regime 与 real_kept_ratio。"""
    total = len(sample_meta)
    if len(n_ctx_chunks_list) != total:
        raise ValueError(f'样本元数据与分块数长度不符：{total} != {len(n_ctx_chunks_list)}')
    kept, _ = _kept_indices(idx_pairs, total)
    by_source, by_lang, by_k, by_regime = Counter(), Counter(), Counter(), Counter()
    for i in kept:
        meta = sample_meta[i]
        by_source[meta['source']] += 1
        by_lang[meta['lang']] += 1
        by_k[int(n_ctx_chunks_list[i])] += 1
        by_regime[meta['regime']] += 1
    total_real = sum(1 for m in sample_meta if m['source'] == 'real')
    kept_real = by_source.get('real', 0)
    return {
        'by_source': {k: by_source[k] for k in sorted(by_source)},
        'by_lang': {k: by_lang[k] for k in sorted(by_lang)},
        'by_k': {str(k): by_k[k] for k in sorted(by_k)},
        'by_regime': {k: by_regime[k] for k in sorted(by_regime)},
        'real_kept_ratio': (kept_real / total_real) if total_real else 0.0,
    }


def parse_trainer_log_line(line):
    for match in _DICT_RE.finditer(line):
        try:
            obj = ast.literal_eval(match.group(0))
        except (ValueError, SyntaxError):
            continue
        if isinstance(obj, dict) and any(k in obj for k in ('ce_loss', 'loss', 'grad_norm')):
            return obj
    return None


def check_smoke(loss_curve):
    """核查冒烟段 ce_loss 与 grad_norm；恒零或异常返回错误说明，正常返回 None。"""
    ce_vals = [float(p['ce_loss']) for p in loss_curve if p.get('ce_loss') is not None]
    if not ce_vals:
        return '日志中未出现 ce_loss（可能误走了 KL 损失或训练未产生有效步）'
    if any(not math.isfinite(v) for v in ce_vals) or all(v == 0.0 for v in ce_vals):
        return 'ce_loss 恒为零或非有限数'
    grad_vals = [float(p['grad_norm']) for p in loss_curve if p.get('grad_norm') is not None]
    if not grad_vals or any(not math.isfinite(v) for v in grad_vals) or not any(v > 0.0 for v in grad_vals):
        return '梯度范数缺失、非有限或恒为零'
    return None


# ---------- 以下仅在 D2L GPU 运行时按需导入 torch / ctx_to_lora ----------
def _install_local_base_shim(base_dir, d2l_repo_dir):
    """本地 base_dir 映射：补齐 CTX_AFFIXES、Jinja 聊天模板与 checkpoint 底座路径；目录不存在即报错。"""
    base_path = Path(base_dir).resolve()
    if not base_path.is_dir():
        raise FileNotFoundError(f'底座目录不存在：{base_path}')
    base_str = str(base_path)
    import ctx_to_lora.data.definitions as defs
    import ctx_to_lora.model_loading as model_loading
    import ctx_to_lora.modeling.hypernet as hypernet

    if BASE_MODEL_NAME in defs.CTX_AFFIXES and base_str not in defs.CTX_AFFIXES:
        defs.CTX_AFFIXES[base_str] = defs.CTX_AFFIXES[BASE_MODEL_NAME]

    orig_tok = model_loading.get_tokenizer
    jinja = Path(d2l_repo_dir) / 'chat_templates' / f'{BASE_MODEL_NAME}.jinja'

    def patched_tok(model_name_or_path, *args, **kwargs):
        tok = orig_tok(model_name_or_path, *args, **kwargs)
        if str(model_name_or_path) == base_str and jinja.is_file():
            tok.chat_template = jinja.read_text(encoding='utf-8').replace('    ', '').replace('\n', '')
        return tok

    model_loading.get_tokenizer = patched_tok

    orig_from_sd = hypernet.ModulatedPretrainedModel.from_state_dict.__func__

    @classmethod
    def patched_from_sd(cls, state_dict, *args, **kwargs):
        sd = dict(state_dict)
        if sd.get('base_model_name_or_path') == BASE_MODEL_NAME:
            sd['base_model_name_or_path'] = base_str
        return orig_from_sd(cls, sd, *args, **kwargs)

    hypernet.ModulatedPretrainedModel.from_state_dict = patched_from_sd


def _install_anchored_scale_patch():
    """路由 L 最小运行时补丁：包装 hypernet.combine_lora，传入仅乘 A 的 scalers=s(K)，绝不动 user_defined_scaling。"""
    import torch
    import ctx_to_lora.modeling.hypernet as hypernet

    orig_combine = hypernet.combine_lora

    def scaled_combine(generated_loras, n_chunks, lora_bias=None, scalers=None, bias_scaler=None):
        if scalers is None and n_chunks is not None:
            first_a = next(iter(generated_loras.values()))['A']
            scalers = torch.tensor(anchored_chunk_scalers(n_chunks.tolist()), device=first_a.device, dtype=first_a.dtype)
        return orig_combine(generated_loras, n_chunks, lora_bias=lora_bias, scalers=scalers, bias_scaler=bias_scaler)

    hypernet.combine_lora = scaled_combine


def _load_official_tokenizer(base_dir, d2l_repo_dir):
    base_abs = Path(base_dir).resolve()
    d2l_repo = Path(d2l_repo_dir).resolve()
    src_dir = str(d2l_repo / 'src')
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    prev = os.getcwd()
    os.chdir(d2l_repo)
    try:
        _install_local_base_shim(base_abs, d2l_repo)
        from ctx_to_lora.model_loading import get_tokenizer
        return get_tokenizer(str(base_abs), train=True)
    finally:
        os.chdir(prev)


def _official_pack(config, base_dir, d2l_repo_dir, *, tok=None):
    """用官方分词、分块与 pack_data_points_by_length 返回 (n_chunks, idx_pairs)。"""
    base_abs = Path(base_dir).resolve()
    d2l_repo = Path(d2l_repo_dir).resolve()
    src_dir = str(d2l_repo / 'src')
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    prev = os.getcwd()
    os.chdir(d2l_repo)
    try:
        if tok is None:
            _install_local_base_shim(base_abs, d2l_repo)
        from ctx_to_lora.data.packing import pack_data_points_by_length
        from ctx_to_lora.data.processing import get_tokenized_dataset
        from ctx_to_lora.model_loading import get_tokenizer

        max_pos = int(json.loads((base_abs / 'config.json').read_text(encoding='utf-8'))['max_position_embeddings'])
        tok = get_tokenizer(str(base_abs), train=True) if tok is None else tok
        ctx_max = config['max_ctx_len'] if config['max_ctx_len'] > 0 else max_pos
        ds = get_tokenized_dataset(
            ds_name=config['train_ds_names'][0], split='train',
            max_qas_len=config['max_qas_len'], max_qas_per_sample=config['max_qas_per_sample'],
            base_model_max_len=max_pos, tokenizer=tok,
            ctx_model_max_len=ctx_max, ctx_tokenizer=tok,
            max_ctx_chunk_len=config['max_ctx_chunk_len'], min_ctx_chunk_len=config['min_ctx_chunk_len'],
            num_chunk_probs=config['num_chunk_probs'], max_ctx_chunk_num=config['max_ctx_chunk_num'],
            add_ctx_to_chat=False, add_negative_prompt=False, use_kl_loss=False,
        )
        n_chunks = [len(x) for x in ds['ctx_ids']]
        inp_lens = [[len(y) for y in x] for x in ds['input_ids']]
        ctx_lens = [[len(y) for y in x] for x in ds['ctx_ids']]
        pairs = pack_data_points_by_length(inp_lens, ctx_lens, config['max_packed_inp_len'], config['max_packed_ctx_len'], -1)
        return n_chunks, pairs
    finally:
        os.chdir(prev)


def run_official_packing_check(config, base_dir, d2l_repo_dir):
    """训练前用官方分词、分块与 pack_data_points_by_length 统计 K 分布和丢弃率。"""
    n_chunks, pairs = _official_pack(config, base_dir, d2l_repo_dir)
    return compute_packing_stats(n_chunks, pairs)


def _exec_official_train(config_path, route, base_dir, d2l_repo_dir):
    config_abs = Path(config_path).resolve()
    base_abs = Path(base_dir).resolve()
    d2l_repo = Path(d2l_repo_dir).resolve()
    src_dir = str(d2l_repo / 'src')
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    os.chdir(d2l_repo)
    _install_local_base_shim(base_abs, d2l_repo)
    if route == 'L':
        _install_anchored_scale_patch()
    train_py = d2l_repo / 'train.py'
    sys.argv = [str(train_py), str(config_abs)]
    runpy.run_path(str(train_py), run_name='__main__')


def _collect_runtime_info():
    versions = {'python': sys.version.split()[0]}
    for pkg in ('torch', 'transformers', 'peft', 'datasets', 'bitsandbytes'):
        try:
            versions[pkg] = pkg_version(pkg)
        except PackageNotFoundError:
            continue
    gpu = None
    if 'torch' in versions:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu = {'name': props.name, 'total_memory': props.total_memory}
    return {'gpu': gpu, 'versions': versions}


def _collect_checkpoints(run_dir):
    if not run_dir or not Path(run_dir).is_dir():
        return []
    ckpts = [p for p in Path(run_dir).glob('checkpoint-*') if p.is_dir()]
    ckpts.sort(key=lambda p: int(p.name.split('-', 1)[1]) if p.name.split('-', 1)[1].isdigit() else 0)
    return [str(p.resolve()) for p in ckpts]


def run_training_subprocess(config_path, route, base_dir, d2l_repo_dir, out_dir,
                            wall_limit=DEFAULT_WALL_LIMIT, smoke_steps=SMOKE_STEPS, logging_steps=10):
    """前台子进程运行官方 train.py，按墙钟上限控制并在约 200 步拦截零损失/零梯度。"""
    out = Path(out_dir)
    cmd = [sys.executable, '-I', str(Path(__file__).resolve()),
           '--_exec-train', str(Path(config_path).resolve()), route, str(Path(base_dir).resolve()), str(Path(d2l_repo_dir).resolve())]
    env = {**os.environ, 'WANDB_MODE': 'disabled', 'WANDB_TAGS': f'batch29-{route}', 'PYTHONUNBUFFERED': '1'}
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    sel = selectors.DefaultSelector()
    sel.register(proc.stdout, selectors.EVENT_READ)

    loss_curve, pending, steps, events_seen = [], {}, 0, 0
    grad_nonzero = smoke_checked = timed_out = False
    smoke_error = official_run_dir = None
    started = perf_counter()

    def record(obj):
        nonlocal steps, events_seen, grad_nonzero
        for k in ('ce_loss', 'loss', 'grad_norm'):
            if k in obj:
                pending[k] = float(obj[k])
        if 'grad_norm' in obj and math.isfinite(float(obj['grad_norm'])) and float(obj['grad_norm']) > 0.0:
            grad_nonzero = True
        if 'loss' in obj or 'grad_norm' in obj:
            steps = 1 if events_seen == 0 else events_seen * logging_steps
            events_seen += 1
            loss_curve.append({'step': steps, **pending})
            pending.clear()
        elif 'ce_loss' in obj and loss_curve and 'ce_loss' not in loss_curve[-1]:
            loss_curve[-1]['ce_loss'] = pending.pop('ce_loss')

    try:
        with (out / 'train.log').open('w', encoding='utf-8') as log_f:
            while True:
                remaining = wall_limit - (perf_counter() - started)
                if remaining <= 0:
                    timed_out = True
                    proc.terminate()
                    break
                if not sel.select(timeout=min(1.0, remaining)):
                    if proc.poll() is not None:
                        break
                    continue
                line = proc.stdout.readline()
                if not line:
                    if proc.poll() is not None:
                        break
                    continue
                log_f.write(line)
                log_f.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
                if 'Logging to:' in line and 'debug.log' in line:
                    official_run_dir = str((Path(d2l_repo_dir).resolve() / line.split('Logging to:', 1)[1].strip()).parent)
                parsed = parse_trainer_log_line(line)
                if parsed is not None:
                    record(parsed)
                    if not smoke_checked and steps >= smoke_steps:
                        smoke_checked = True
                        smoke_error = check_smoke(loss_curve)
                        if smoke_error:
                            proc.terminate()
                            break
    finally:
        sel.close()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    if pending:
        loss_curve.append({'step': max(steps, 1), **pending})
    if not smoke_checked:
        smoke_error = check_smoke(loss_curve) if loss_curve else '训练日志中未解析到任何损失记录'
    err = smoke_error or (f'官方 train.py 退出码非零：{proc.returncode}' if (not timed_out and proc.returncode != 0) else None)
    return {
        'steps': steps, 'loss_curve': loss_curve, 'grad_norm_nonzero': grad_nonzero,
        'checkpoints': _collect_checkpoints(official_run_dir),
        'wall_seconds': round(perf_counter() - started, 2), 'error': err,
    }


# ---------- RPMB-Spec：跨模块无偏置瓶颈头、脱毒自然句流与受控非打包训练 ----------
def _validate_addon_spec(spec):
    if not isinstance(spec, str) or any(m in spec for m in _FORBIDDEN_MODULES) or spec not in ADDON_SPECS:
        raise ValueError(f'不支持的附加瓶颈头规格：{spec}')


def _build_addon_head_class():
    import torch
    from torch import nn
    import torch.nn.functional as F

    class _AddonBottleneckHeadImpl(nn.Module):
        def __init__(self, spec, *, n_layers=36, d_latent=512, hidden_size=2560, intermediate_size=9728, o_in_size=4096):
            super().__init__()
            _validate_addon_spec(spec)
            dims = {
                'n_layers': int(n_layers), 'd_latent': int(d_latent),
                'hidden_size': int(hidden_size), 'intermediate_size': int(intermediate_size),
                'o_in_size': int(o_in_size),
            }
            if any(v <= 0 for v in dims.values()):
                raise ValueError(f'附加瓶颈头维度必须为正整数：{dims}')
            self.spec = spec
            self.init_kwargs = {'spec': spec, **dims}
            self.n_layers, self.d_latent = dims['n_layers'], dims['d_latent']
            self.hidden_size, self.intermediate_size, self.o_in_size = (
                dims['hidden_size'], dims['intermediate_size'], dims['o_in_size']
            )
            self._branches = _ADDON_BRANCH_DEFS[spec]
            self._min_slots = max(b[3] for b in self._branches)
            self.target_modules = [b[1] for b in self._branches]
            for _suf, _mod, _s0, _s1, b_dim, in_k, out_k, wd_n, ha_n, hb_n in self._branches:
                d_in, d_out = dims[in_k], dims[out_k]
                wd = nn.Parameter(torch.empty(self.n_layers, self.d_latent, b_dim))
                ha = nn.Parameter(torch.empty(self.n_layers, b_dim, d_in))
                hb = nn.Parameter(torch.empty(self.n_layers, b_dim, d_out))
                nn.init.normal_(wd, mean=0.0, std=1.0 / math.sqrt(self.d_latent))
                nn.init.normal_(ha, mean=0.0, std=1.0 / math.sqrt(b_dim * d_in))
                nn.init.zeros_(hb)
                setattr(self, wd_n, wd)
                setattr(self, ha_n, ha)
                setattr(self, hb_n, hb)

        def forward(self, norm_lora_emb, layer_indices=None):
            if norm_lora_emb.dim() == 5:
                x = norm_lora_emb[:, :, 0, :, :]
            elif norm_lora_emb.dim() == 3:
                x = norm_lora_emb.unsqueeze(0)
            elif norm_lora_emb.dim() == 4:
                x = norm_lora_emb
            else:
                raise ValueError(f'norm_lora_emb 维度无效：{tuple(norm_lora_emb.shape)}')
            if x.shape[1] != self.n_layers or x.shape[-1] != self.d_latent:
                raise ValueError(f'norm_lora_emb 形状不匹配：期望 (*, {self.n_layers}, r, {self.d_latent})，收到 {tuple(x.shape)}')
            r = x.shape[2]
            if self.spec == 'o_r4_gate_r2' and r < 6:
                raise ValueError('o_r4_gate_r2 需要至少 6 个潜槽')
            if r < self._min_slots:
                raise ValueError(f'{self.spec} 需要至少 {self._min_slots} 个潜槽，收到 {r}')
            l_indices = [int(i) for i in (range(self.n_layers) if layer_indices is None else layer_indices)]
            if len(l_indices) != self.n_layers:
                raise ValueError(f'layer_indices 长度不符：{len(l_indices)} != {self.n_layers}')

            ref = getattr(self, self._branches[0][7])
            x = x.to(device=ref.device, dtype=ref.dtype)
            out = {}
            for suf, _mod, s0, s1, _b, _ik, _ok, wd_n, ha_n, hb_n in self._branches:
                slots = x[:, :, s0:s1, :]
                h = F.silu(torch.einsum('clrd,ldb->clrb', slots, getattr(self, wd_n)))
                a_all = torch.einsum('clrb,lbi->clri', h, getattr(self, ha_n))
                b_all = torch.einsum('clrb,lbo->clro', h, getattr(self, hb_n))
                for pos, lidx in enumerate(l_indices):
                    out[f'layers.{lidx}.{suf}'] = (
                        a_all[:, pos].reshape(-1, a_all.shape[-1]),
                        b_all[:, pos].reshape(-1, b_all.shape[-1]),
                    )
            return out

    _AddonBottleneckHeadImpl.__name__ = 'AddonBottleneckHead'
    return _AddonBottleneckHeadImpl


class _AddonMeta(type):
    def __instancecheck__(cls, instance):
        return cls._impl_cls is not None and isinstance(instance, cls._impl_cls)


class AddonBottleneckHead(metaclass=_AddonMeta):
    """层间独立、同层同模块跨秩共享无偏置瓶颈头（延迟导入 torch，保持模块级纯标准库可导入）。"""

    _impl_cls = None

    def __new__(cls, spec, *, n_layers=36, d_latent=512, hidden_size=2560, intermediate_size=9728, o_in_size=4096):
        _validate_addon_spec(spec)
        if cls._impl_cls is None:
            cls._impl_cls = _build_addon_head_class()
        return cls._impl_cls(
            spec, n_layers=n_layers, d_latent=d_latent,
            hidden_size=hidden_size, intermediate_size=intermediate_size, o_in_size=o_in_size,
        )


# ---------- RPMB-Spec：并联双语 16 槽重采样四模块编译器、Phase 0 显存缓存与四联流 ----------
def default_tap_layers(n_layers, n_taps=None):
    """返回等距抽头层号：36 层默认 (2,5,...,35)，浅测试模型按层数等比例抽头。"""
    nl = int(n_layers)
    if nl < 1:
        raise ValueError(f'n_layers 必须为正整数：{n_layers}')
    if n_taps is None:
        if nl == 36:
            return (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)
        if nl >= 12:
            return tuple(int(round((i + 1) * nl / 12)) - 1 for i in range(12))
        return tuple(range(nl))
    nt = int(n_taps)
    if nt < 1 or nt > nl:
        raise ValueError(f'n_taps 须在 [1, {nl}] 内：{n_taps}')
    return tuple(int(round((i + 1) * nl / nt)) - 1 for i in range(nt))


def _validate_resampler_spec(spec):
    if not isinstance(spec, str) or any(m in spec for m in _FORBIDDEN_MODULES) or spec not in RESAMPLER_SPECS:
        raise ValueError(f'不支持的双语重采样编译器规格：{spec}')


def _build_bilingual_resampler_class():
    import torch
    from torch import nn
    import torch.nn.functional as F

    class _CrossAttnBlock(nn.Module):
        def __init__(self, d_latent, hidden_size, n_heads, n_kv_heads):
            super().__init__()
            self.d_latent = d_latent
            self.n_heads = n_heads
            self.n_kv_heads = n_kv_heads
            self.head_dim = d_latent // n_heads
            self.kv_rep = n_heads // n_kv_heads
            self.q_norm = nn.RMSNorm(d_latent)
            self.kv_norm = nn.RMSNorm(hidden_size)
            self.q_lin = nn.Linear(d_latent, d_latent, bias=False)
            self.k_lin = nn.Linear(hidden_size, n_kv_heads * self.head_dim, bias=False)
            self.v_lin = nn.Linear(hidden_size, n_kv_heads * self.head_dim, bias=False)
            self.o_lin = nn.Linear(d_latent, d_latent, bias=False)
            self.ff_norm = nn.RMSNorm(d_latent)
            ff_dim = 2 * d_latent
            self.w_gate = nn.Linear(d_latent, ff_dim, bias=False)
            self.w_up = nn.Linear(d_latent, ff_dim, bias=False)
            self.w_down = nn.Linear(ff_dim, d_latent, bias=False)

        def forward(self, latents, kv_in):
            g_bsz, n_lat, _ = latents.shape
            seq_len = kv_in.shape[1]
            qn, kvn = self.q_norm(latents), self.kv_norm(kv_in)
            q = self.q_lin(qn).view(g_bsz, n_lat, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_lin(kvn).view(g_bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_lin(kvn).view(g_bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if self.kv_rep > 1:
                k = k.repeat_interleave(self.kv_rep, dim=1)
                v = v.repeat_interleave(self.kv_rep, dim=1)
            attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(g_bsz, n_lat, self.d_latent)
            latents = latents + self.o_lin(attn)
            ff = self.ff_norm(latents)
            return latents + self.w_down(F.silu(self.w_gate(ff)) * self.w_up(ff))

    class _LatentSelfAttnBlock(nn.Module):
        def __init__(self, d_latent, n_heads, n_kv_heads):
            super().__init__()
            self.d_latent = d_latent
            self.n_heads = n_heads
            self.n_kv_heads = n_kv_heads
            self.head_dim = d_latent // n_heads
            self.kv_rep = n_heads // n_kv_heads
            self.sa_norm = nn.RMSNorm(d_latent)
            self.q_lin = nn.Linear(d_latent, d_latent, bias=False)
            self.k_lin = nn.Linear(d_latent, n_kv_heads * self.head_dim, bias=False)
            self.v_lin = nn.Linear(d_latent, n_kv_heads * self.head_dim, bias=False)
            self.o_lin = nn.Linear(d_latent, d_latent, bias=False)
            self.ff_norm = nn.RMSNorm(d_latent)
            ff_dim = 2 * d_latent
            self.w_gate = nn.Linear(d_latent, ff_dim, bias=False)
            self.w_up = nn.Linear(d_latent, ff_dim, bias=False)
            self.w_down = nn.Linear(ff_dim, d_latent, bias=False)

        def forward(self, latents):
            g_bsz, n_lat, _ = latents.shape
            sn = self.sa_norm(latents)
            q = self.q_lin(sn).view(g_bsz, n_lat, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_lin(sn).view(g_bsz, n_lat, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_lin(sn).view(g_bsz, n_lat, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if self.kv_rep > 1:
                k = k.repeat_interleave(self.kv_rep, dim=1)
                v = v.repeat_interleave(self.kv_rep, dim=1)
            attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(g_bsz, n_lat, self.d_latent)
            latents = latents + self.o_lin(attn)
            ff = self.ff_norm(latents)
            return latents + self.w_down(F.silu(self.w_gate(ff)) * self.w_up(ff))

    class _BilingualResamplerAddonImpl(nn.Module):
        def __init__(
            self, spec, *, n_layers=36, n_taps=None, tap_layers=None, n_latents=None, d_latent=512,
            hidden_size=2560, intermediate_size=9728, o_in_size=4096,
            bottleneck_dim=None, dc_rank=None, n_heads=8, n_kv_heads=2, gamma_max=0.5, lex_dim=None, sem_dropout=0.0,
            demux_lex=False, demux_v2=False, n_start_ranks=None,
        ):
            super().__init__()
            _validate_resampler_spec(spec)
            wide = spec in ('w_v5_quad_r32', 'w_v6_down_r24')
            n_latents = (32 if wide else 16) if n_latents is None else n_latents
            bottleneck_dim = (64 if wide else 48) if bottleneck_dim is None else bottleneck_dim
            dc_rank = (4 if wide else 1) if dc_rank is None else dc_rank
            self._branches = _RESAMPLER_BRANCH_DEFS[spec]
            nl = int(n_layers)
            if tap_layers is not None:
                taps = tuple(int(x) for x in tap_layers)
                if not taps or any(x < 0 or x >= nl for x in taps):
                    raise ValueError(f'tap_layers 越界：{taps}, n_layers={nl}')
                nt = len(taps)
            else:
                taps = default_tap_layers(nl, n_taps=n_taps)
                nt = len(taps)
            dims = {
                'n_layers': nl, 'n_taps': nt, 'n_latents': int(n_latents), 'd_latent': int(d_latent),
                'hidden_size': int(hidden_size), 'intermediate_size': int(intermediate_size),
                'o_in_size': int(o_in_size), 'bottleneck_dim': int(bottleneck_dim),
                'n_heads': int(n_heads), 'n_kv_heads': int(n_kv_heads),
                'dc_rank': int(dc_rank),
            }
            if any(v <= 0 for v in dims.values()) or float(gamma_max) <= 0.0:
                raise ValueError(f'双语重采样编译器参数必须为正：{dims}, gamma_max={gamma_max}')
            if dims['n_latents'] < max(b[3] for b in self._branches) or dims['n_latents'] % 2 != 0:
                raise ValueError(f"n_latents 须覆盖规格的全部槽且为偶数：{dims['n_latents']}")
            if dims['d_latent'] % dims['n_heads'] != 0 or dims['n_heads'] % dims['n_kv_heads'] != 0:
                raise ValueError(f"d_latent/n_heads/n_kv_heads 不可整除：{dims['d_latent']}, {dims['n_heads']}, {dims['n_kv_heads']}")

            self.spec = spec
            self.tap_layers = taps
            self.n_layers, self.n_taps = nl, nt
            self.n_latents, self.d_latent = dims['n_latents'], dims['d_latent']
            self.n_anchor = self.n_latents // 2
            self.n_proto = self.n_latents - self.n_anchor
            self.hidden_size, self.intermediate_size, self.o_in_size = (
                dims['hidden_size'], dims['intermediate_size'], dims['o_in_size']
            )
            self.bottleneck_dim = dims['bottleneck_dim']
            self.lex_dim, self.sem_dropout = ((128 if spec == 'w_v6_down_r24' else 0) if lex_dim is None else int(lex_dim)), float(sem_dropout)
            if self.lex_dim < 0 or not (0.0 <= self.sem_dropout < 1.0):
                raise ValueError(f'lex_dim/sem_dropout 无效：{self.lex_dim}, {self.sem_dropout}')
            self.use_lex = self.lex_dim > 0
            self.demux_lex = bool(demux_lex or demux_v2)
            self.demux_v2 = bool(demux_v2)
            self.dc_rank = dims['dc_rank']
            self.gamma_max = float(gamma_max)
            self.init_kwargs = {
                'spec': spec, 'n_layers': nl, 'tap_layers': list(taps),
                'n_latents': self.n_latents, 'd_latent': self.d_latent,
                'hidden_size': self.hidden_size, 'intermediate_size': self.intermediate_size,
                'o_in_size': self.o_in_size, 'bottleneck_dim': self.bottleneck_dim,
                'n_heads': dims['n_heads'], 'n_kv_heads': dims['n_kv_heads'], 'gamma_max': self.gamma_max,
                'dc_rank': self.dc_rank, 'lex_dim': self.lex_dim, 'sem_dropout': self.sem_dropout,
            }
            if self.demux_lex:
                self.init_kwargs['demux_lex'] = True
            if self.demux_v2:
                self.init_kwargs['demux_v2'] = True

            self.w_seg = nn.Linear(self.hidden_size, self.d_latent, bias=False)
            self.q_proto = nn.Parameter(torch.randn(self.n_proto, self.d_latent) * 0.02)
            self.e_group = nn.Parameter(torch.randn(self.n_taps, self.n_latents, self.d_latent) * 0.02)
            self.cross_blocks = nn.ModuleList([
                _CrossAttnBlock(self.d_latent, self.hidden_size, dims['n_heads'], dims['n_kv_heads'])
                for _ in range(2)
            ])
            self.self_block = _LatentSelfAttnBlock(self.d_latent, dims['n_heads'], dims['n_kv_heads'])
            self.final_norm = nn.RMSNorm(self.d_latent)

            self.register_buffer(
                'group_idx',
                torch.tensor([min(self.n_taps - 1, (l * self.n_taps) // self.n_layers) for l in range(self.n_layers)], dtype=torch.long),
            )
            self.e_layer = nn.Parameter(torch.randn(self.n_layers, self.n_latents, self.d_latent) * 0.02)

            self.target_modules = list(dict.fromkeys(b[1] for b in self._branches))
            if any(m in _FORBIDDEN_MODULES for m in self.target_modules):
                raise ValueError(f'硬约束禁止修改注意力 K/V 模块：{self.target_modules}')
            for _suf, _mod, _s0, _s1, in_k, out_k, wd_n, ha_n, hb_n in self._branches:
                d_in, d_out = dims[in_k], dims[out_k]
                wd = nn.Parameter(torch.empty(self.n_layers, self.d_latent, self.bottleneck_dim))
                ha = nn.Parameter(torch.empty(self.n_layers, self.bottleneck_dim, d_in))
                hb = nn.Parameter(torch.empty(self.n_layers, self.bottleneck_dim, d_out))
                nn.init.normal_(wd, mean=0.0, std=1.0 / math.sqrt(self.d_latent))
                nn.init.normal_(ha, mean=0.0, std=1.0 / math.sqrt(self.bottleneck_dim * d_in))
                nn.init.zeros_(hb)
                setattr(self, wd_n, wd)
                setattr(self, ha_n, ha)
                setattr(self, hb_n, hb)

            self._dc_specs = []
            seen_dc = set()
            for suf, mod, _s0, _s1, in_k, out_k, *_ in self._branches:
                if suf in seen_dc:
                    continue
                seen_dc.add(suf)
                d_in, d_out = dims[in_k], dims[out_k]
                dca_n, dcb_n = f'dc_a_{mod}', f'dc_b_{mod}'
                dc_a = nn.Parameter(torch.empty(self.n_layers, self.dc_rank, d_in))
                dc_b = nn.Parameter(torch.empty(self.n_layers, self.dc_rank, d_out))
                nn.init.normal_(dc_a, mean=0.0, std=1.0 / math.sqrt(d_in))
                nn.init.zeros_(dc_b)
                setattr(self, dca_n, dc_a)
                setattr(self, dcb_n, dc_b)
                self._dc_specs.append((suf, dca_n, dcb_n))

            if self.lex_dim > 0:
                down_r = next(s1 - s0 for _suf, mod, s0, s1, *_ in self._branches if mod == 'down_proj')
                self.down_r = down_r
                if down_r >= 24:
                    ns = 8
                    default_nst = 6 if self.demux_v2 else 4
                    nst = default_nst if n_start_ranks is None else int(n_start_ranks)
                else:
                    ns = max(1, down_r // 3)
                    default_nst = max(0, min(down_r - ns, max(1, (down_r - ns) // 3)))
                    nst = default_nst if n_start_ranks is None else int(n_start_ranks)
                if nst < 0 or ns + nst > down_r or (down_r >= 24 and nst < 1):
                    raise ValueError(f'n_start_ranks 越界：n_start_ranks={nst}, ns={ns}, down_r={down_r}')
                self.n_sem_ranks, self.n_start_ranks, self.n_cont_ranks = ns, nst, down_r - ns - nst
                if self.demux_v2 or n_start_ranks is not None:
                    self.init_kwargs['n_start_ranks'] = self.n_start_ranks
                end_c = self.n_layers if self.demux_v2 else (self.n_layers - 1)
                self.cont_layers = tuple(range(self.n_layers - 5, end_c)) if self.n_layers >= 6 else tuple(range(self.n_layers))
                self.start_min_layer = self.cont_layers[0] if self.demux_lex else max(0, self.n_layers - 10)
                if self.demux_v2:
                    self.demux_raw_params = nn.Parameter(torch.tensor([18.0, 1.05, 20.0, 0.75, 0.50, 0.22, 0.11], dtype=torch.float32))
                    self.lex_role_proj = nn.Linear(self.hidden_size, self.d_latent, bias=False)
                    nn.init.normal_(self.lex_role_proj.weight, std=0.02)
                elif self.demux_lex:
                    self.demux_raw_params = nn.Parameter(torch.tensor([8.0, 0.35, 6.5, -1.8, 0.50, 0.22], dtype=torch.float32))
                self.lex_k_in, self.lex_conv = nn.Linear(self.hidden_size, self.lex_dim, bias=False), nn.Conv1d(self.lex_dim, self.lex_dim, kernel_size=5, padding=2)
                self.lex_norm, self.lex_attn = nn.RMSNorm(self.lex_dim), nn.MultiheadAttention(self.lex_dim, next(h for h in (4, 2, 1) if self.lex_dim % h == 0), bias=False)
                self.lex_q, self.lex_salience = nn.Linear(self.d_latent, self.lex_dim, bias=False), nn.Linear(self.lex_dim, 2)
                self.lex_alpha, self.lex_cont_alpha = nn.Parameter(torch.zeros(self.n_layers, down_r, 1)), nn.Parameter(torch.zeros(self.n_layers, self.n_cont_ranks, 1))

        def parameter_groups(self, lr_resampler, lr_head):
            head_prefixes = ('e_layer', 'wd_', 'ha_', 'hb_', 'dc_a_', 'dc_b_', 'lex_', 'demux_')
            resampler_p, head_p, demux_p = [], [], []
            for name, param in self.named_parameters():
                if not param.requires_grad:
                    continue
                if self.demux_v2 and name.startswith('demux_'):
                    demux_p.append(param)
                elif name.startswith(head_prefixes):
                    head_p.append(param)
                else:
                    resampler_p.append(param)
            groups = [
                {'params': resampler_p, 'lr': float(lr_resampler), 'base_lr': float(lr_resampler)},
                {'params': head_p, 'lr': float(lr_head), 'base_lr': float(lr_head)},
            ]
            if demux_p:
                lr_d = 8.0 * float(lr_head)
                groups.append({'params': demux_p, 'lr': lr_d, 'base_lr': lr_d, 'weight_decay': 0.0})
            return groups

        def demux_params_dict(self):
            if not hasattr(self, 'demux_raw_params'):
                return None
            p = self.demux_raw_params
            if self.demux_v2:
                return dict(
                    kappa_q=p[0].clamp(2.0, 28.0),
                    eps_ord=p[1].clamp(0.05, 3.5),
                    beta_cov=p[2].clamp(2.0, 28.0),
                    z_done=p[3].clamp(-5.0, 3.0),
                    tau_hit=p[4].clamp(0.25, 0.80),
                    tau_cont=p[5].clamp(0.10, 0.55),
                    tau_q=p[6].clamp(0.03, 0.65),
                    tau_lex=0.56,
                    n_start_ranks=self.n_start_ranks,
                )
            return dict(
                kappa_q=p[0].clamp(2.0, 20.0),
                eps_ord=p[1].clamp(0.05, 1.5),
                beta_cov=p[2].clamp(2.0, 16.0),
                z_done=p[3].clamp(-5.0, -0.3),
                tau_hit=p[4].clamp(0.25, 0.80),
                tau_cont=p[5].clamp(0.10, 0.55),
            )

        def _cap_b(self, b_raw, cap=None):
            g = self.gamma_max if cap is None else float(cap)
            r_norm = torch.sqrt((b_raw * b_raw).sum(dim=-1, keepdim=True) + 1e-12)
            return b_raw * (g * torch.tanh(r_norm / g) / r_norm)

        @staticmethod
        def _norm_a(a_raw):
            return a_raw / torch.sqrt((a_raw * a_raw).sum(dim=-1, keepdim=True) + 1e-12)

        def forward(self, tap_hiddens, layer_indices=None, tok_embs=None, dp_hiddens=None, tok_ids=None, return_aux=False, sym_embs=None):
            if tap_hiddens.dim() == 3:
                x = tap_hiddens.unsqueeze(0)
            elif tap_hiddens.dim() == 4:
                x = tap_hiddens
            else:
                raise ValueError(f'tap_hiddens 维度无效：{tuple(tap_hiddens.shape)}')
            c_bsz, nt, seq_len, hdim = x.shape
            if nt != self.n_taps or hdim != self.hidden_size or seq_len < 1:
                raise ValueError(f'tap_hiddens 形状不匹配：期望 (C, {self.n_taps}, L>=1, {self.hidden_size})，收到 {tuple(x.shape)}')
            l_indices = [int(i) for i in (range(self.n_layers) if layer_indices is None else layer_indices)]
            if len(l_indices) != self.n_layers:
                raise ValueError(f'layer_indices 长度不符：{len(l_indices)} != {self.n_layers}')

            ref = self.w_seg.weight
            x_dev = x.to(device=ref.device, dtype=ref.dtype)
            use_lex = self.lex_dim > 0 and tok_embs is not None
            if use_lex:
                e_tok = tok_embs.expand(c_bsz, -1, -1) if tok_embs.shape == (seq_len, hdim) else tok_embs
                if e_tok.shape != (c_bsz, seq_len, hdim):
                    raise ValueError(f'tok_embs 与 tap_hiddens 形状不匹配：{tuple(e_tok.shape)}, {tuple(x.shape)}')
                e_unit = F.normalize(e_tok.to(device=ref.device, dtype=ref.dtype), dim=-1)
                k_in = 0.5 * (F.rms_norm(x_dev.mean(dim=1), (hdim,)) + F.rms_norm(x_dev[:, 0], (hdim,)))
                k_raw = self.lex_k_in(k_in)
                k_conv = k_raw + F.silu(self.lex_conv(k_raw.transpose(1, 2)).transpose(1, 2))
                k_n = self.lex_norm(k_conv).transpose(0, 1).clone(memory_format=torch.contiguous_format)
                sal_2 = self.lex_salience(k_lex := k_conv + self.lex_attn(k_n, k_n, k_n, need_weights=False)[0].transpose(0, 1))
                begin_logits, cont_logits = sal_2[..., 0], sal_2[..., 1]
                s_begin, s_cont = torch.sigmoid(begin_logits), torch.sigmoid(cont_logits)
            kv_in = x_dev.reshape(c_bsz * nt, seq_len, hdim)
            g_bsz = kv_in.shape[0]

            if seq_len < self.n_anchor:
                pad = kv_in[:, -1:, :].expand(g_bsz, self.n_anchor - seq_len, hdim)
                seg_pool = torch.cat([kv_in, pad], dim=1)
            else:
                edges = [(i * seq_len) // self.n_anchor for i in range(self.n_anchor + 1)]
                seg_pool = torch.stack([kv_in[:, edges[i]:edges[i + 1], :].mean(dim=1) for i in range(self.n_anchor)], dim=1)

            seg_q = self.w_seg(seg_pool)
            proto_q = self.q_proto.unsqueeze(0).expand(g_bsz, -1, -1)
            latents = torch.cat([seg_q, proto_q], dim=1)
            latents = latents + self.e_group.unsqueeze(0).expand(c_bsz, -1, -1, -1).reshape(g_bsz, self.n_latents, self.d_latent)

            for blk in self.cross_blocks:
                latents = blk(latents, kv_in)
            latents = self.final_norm(self.self_block(latents)).reshape(c_bsz, nt, self.n_latents, self.d_latent)
            layer_lat = latents[:, self.group_idx, :, :] + self.e_layer.unsqueeze(0)

            out = {}
            for suf, _mod, s0, s1, _ik, _ok, wd_n, ha_n, hb_n in self._branches:
                slots = layer_lat[:, :, s0:s1, :]
                h = F.silu(torch.einsum('clrd,ldb->clrb', slots, getattr(self, wd_n)))
                a_all = self._norm_a(torch.einsum('clrb,lbi->clri', h, getattr(self, ha_n)))
                if use_lex and _mod == 'down_proj':
                    ns, nst, nc = self.n_sem_ranks, self.n_start_ranks, self.n_cont_ranks
                    h_sem = F.dropout(h[:, :, :ns, :], p=self.sem_dropout, training=self.training) if self.sem_dropout > 0.0 else h[:, :, :ns, :]
                    b_sem = torch.einsum('clrb,lbo->clro', h_sem, getattr(self, hb_n))
                    s_mask = torch.tensor([1.0 if l >= self.start_min_layer else 0.0 for l in l_indices], device=ref.device, dtype=ref.dtype).view(1, self.n_layers, 1, 1)
                    alpha_start = self.lex_alpha[:, ns:ns + nst, :].abs() if self.demux_lex else self.lex_alpha[:, ns:ns + nst, :]
                    a_cont, b_cont = a_all.new_zeros((c_bsz, self.n_layers, nc, a_all.shape[-1])), b_sem.new_zeros((c_bsz, self.n_layers, nc, b_sem.shape[-1]))
                    ids_src = tok_ids.tolist() if torch.is_tensor(tok_ids) else tok_ids
                    if self.demux_v2:
                        b_start = b_sem.new_zeros((c_bsz, self.n_layers, nst, b_sem.shape[-1]))
                        role_delta = slots.new_zeros((c_bsz, self.n_layers, nst, self.d_latent))
                        s_mask_2d = s_mask[0, :, 0, :]
                        if sym_embs is not None:
                            es_raw = sym_embs.expand(c_bsz, -1, -1) if sym_embs.shape == (seq_len, hdim) else sym_embs
                            if es_raw.shape != (c_bsz, seq_len, hdim):
                                raise ValueError(f'sym_embs 与 tap_hiddens 形状不匹配：{tuple(es_raw.shape)}, {tuple(x.shape)}')
                            es = es_raw.to(device=ref.device, dtype=torch.float32)
                        else:
                            es = e_unit.float()
                        if seq_len >= 2 and nc > 0:
                            e_n, e_c, e_p = (ef := e_unit.float())[:, 1:], ef[:, :-1], torch.cat([ef.new_zeros((c_bsz, 1, ef.shape[-1])), ef[:, :-2]], dim=1)
                            sn, sp = (e_n * e_c).sum(-1, keepdim=True).clamp_min(0.0), (e_n * e_p).sum(-1, keepdim=True).clamp_min(0.0)
                            v_all = F.normalize(1.35 * e_n - 0.75 * (1.0 - sn) * e_c - 0.28 * (1.0 - sp) * e_p, dim=-1)
                            cont_pos = [pos for pos, l in enumerate(l_indices) if l in self.cont_layers]
                            key_layer = (self.cont_layers[0] - 1) if (self.cont_layers and self.cont_layers[0] >= 1) else None
                            key_pos = l_indices.index(key_layer) if (key_layer is not None and key_layer in l_indices) else None
                        else:
                            v_all, cont_pos, key_pos = None, (), None
                        for c in range(c_bsz):
                            if ids_src:
                                row = (ids_src[c] if c < len(ids_src) else ids_src[0]) if isinstance(ids_src[0], (list, tuple)) else ids_src
                                c_ids = [int(v) for v in row[:seq_len]] if len(row) >= seq_len else None
                            else:
                                c_ids = None
                            sb_cpu = s_begin[c].detach().float().tolist()
                            st_map = {}
                            for t in range(seq_len):
                                st_map.setdefault((c_ids[t - 1] if t > 0 else -1, c_ids[t]) if c_ids is not None else (t,), []).append(t)
                            top_st = sorted(st_map.values(), key=lambda ts: max(sb_cpu[t] for t in ts), reverse=True)[:nst]
                            active_st = [ts for ts in top_st if max(sb_cpu[t] for t in ts) >= 0.50]
                            sel_st = active_st if active_st else (top_st[:1] if self.training else [])
                            for r_i, ts in enumerate(sel_st):
                                t_best = max(ts, key=lambda t: sb_cpu[t])
                                g_st = s_begin[c, ts].amax()
                                b_start[c, :, r_i, :] = s_mask_2d * (10.0 * alpha_start[:, r_i, :]) * (g_st * e_unit[c, t_best]).unsqueeze(0)
                                h_span = F.rms_norm(x_dev[c, :, ts, :].mean(dim=1), (hdim,))
                                role_delta[c, :, r_i, :] = self.lex_role_proj(h_span)[self.group_idx]
                            if v_all is not None:
                                grp_map, w_cpu = {}, s_cont[c, :-1].detach().float().tolist()
                                for t in range(seq_len - 1):
                                    key_t = ((c_ids[t - 1] if (t > 0 and w_cpu[t - 1] >= 0.50) else -1), c_ids[t], c_ids[t + 1]) if c_ids is not None else (t,)
                                    grp_map.setdefault(key_t, []).append(t)
                                top_ts = sorted(grp_map.values(), key=lambda ts: max(w_cpu[t] for t in ts), reverse=True)[:nc]
                                active_ts = [ts for ts in top_ts if max(w_cpu[t] for t in ts) >= 0.50]
                                sel_ts = active_ts if active_ts else top_ts[:1]
                                if sel_ts:
                                    t_best_c = [max(ts, key=lambda t: w_cpu[t]) for ts in sel_ts]
                                    if active_ts or self.training:
                                        bv_sel = torch.stack([s_cont[c, ts].amax() for ts in sel_ts]).float().unsqueeze(-1) * v_all[c, t_best_c]
                                        for pos in cont_pos:
                                            b_cont[c, pos, :len(sel_ts)] = (10.0 * self.lex_cont_alpha[pos, :len(sel_ts)].abs().float() * bv_sel).to(ref.dtype)
                                    if key_pos is not None and a_cont.shape[-1] >= hdim:
                                        for r_i, (ts, t0) in enumerate(zip(sel_ts, t_best_c)):
                                            k_scale = 1.0 if max(w_cpu[t] for t in ts) >= 0.50 else 0.25
                                            a_cont[c, key_pos, r_i, :hdim] = (k_scale * F.normalize(es[c, t0], dim=-1)).to(ref.dtype)
                                            if k_scale == 1.0 and t0 > 0 and w_cpu[t0 - 1] >= 0.50 and a_cont.shape[-1] >= 2 * hdim:
                                                a_cont[c, key_pos, r_i, hdim:2 * hdim] = F.normalize(es[c, t0 - 1], dim=-1).to(ref.dtype)
                        a_sem_part = a_all[:, :, :ns, :]
                        h_start = F.silu(torch.einsum('clrd,ldb->clrb', slots[:, :, ns:ns + nst, :] + role_delta, getattr(self, wd_n)))
                        a_start = self._norm_a(torch.einsum('clrb,lbi->clri', h_start, getattr(self, ha_n)))
                        a_all = torch.cat([a_sem_part, a_start, a_cont], dim=2)
                    else:
                        p_start = (torch.einsum('clrd,ctd->clrt', self.lex_q(slots[:, :, ns:ns + nst, :]), k_lex) / math.sqrt(self.lex_dim) + 4.5 * (s_begin[:, None, None, :] - 0.5)).softmax(dim=-1)
                        b_start = s_mask * (4.0 * alpha_start).unsqueeze(0) * torch.einsum('clrt,cto->clro', p_start, e_unit)
                        if dp_hiddens is not None and seq_len >= 2 and nc > 0:
                            dp_t = dp_hiddens.unsqueeze(0).expand(c_bsz, -1, -1, -1) if dp_hiddens.dim() == 3 else dp_hiddens
                            if dp_t.shape != (c_bsz, len(self.cont_layers), seq_len, a_all.shape[-1]):
                                raise ValueError(f'dp_hiddens 形状不匹配：{tuple(dp_t.shape)}')
                            dp_perp_all = F.normalize((d := dp_t.to(device=ref.device, dtype=torch.float32)) - d.mean(dim=2, keepdim=True), dim=-1)
                            e_n, e_c, e_p = (ef := e_unit.float())[:, 1:], ef[:, :-1], torch.cat([ef.new_zeros((c_bsz, 1, ef.shape[-1])), ef[:, :-2]], dim=1)
                            sn, sp = (e_n * e_c).sum(-1, keepdim=True).clamp_min(0.0), (e_n * e_p).sum(-1, keepdim=True).clamp_min(0.0)
                            v_all = F.normalize(1.35 * e_n - 0.75 * (1.0 - sn) * e_c - 0.28 * (1.0 - sp) * e_p, dim=-1)
                            cont_pairs = [(pos, self.cont_layers.index(l)) for pos, l in enumerate(l_indices) if l in self.cont_layers]
                            for c in range(c_bsz):
                                c_ids = [int(v) for v in row[:seq_len]] if ids_src and len(row := (ids_src[c] if isinstance(ids_src[0], (list, tuple)) else ids_src)) >= seq_len else None
                                grp_map, w_cpu = {}, s_cont[c, :-1].detach().float().tolist()
                                for t in range(seq_len - 1):
                                    grp_map.setdefault((c_ids[t - 1] if t > 0 else -1, c_ids[t], c_ids[t + 1]) if c_ids is not None else (t,), []).append(t)
                                top_ts = sorted(grp_map.values(), key=lambda ts: max(w_cpu[t] for t in ts), reverse=True)[:nc]
                                a_sel = torch.stack([F.normalize(dp_perp_all[c, :, ts, :].mean(dim=1), dim=-1) for ts in top_ts], dim=1)
                                bv_sel = torch.stack([s_cont[c, ts].amax() for ts in top_ts]).float().unsqueeze(-1) * v_all[c, [ts[0] for ts in top_ts]]
                                for pos, ci in cont_pairs:
                                    a_cont[c, pos, :len(top_ts)], b_cont[c, pos, :len(top_ts)] = a_sel[ci].to(ref.dtype), (4.0 * self.lex_cont_alpha[pos, :len(top_ts)].float() * bv_sel).to(ref.dtype)
                        a_all = torch.cat([a_all[:, :, :ns + nst, :], a_cont], dim=2)
                    lex_cap = self.gamma_max * math.sqrt(max(1.0, self.hidden_size / 16.0))
                    b_all = torch.cat([self._cap_b(b_sem), self._cap_b(torch.cat([b_start, b_cont], dim=2), cap=lex_cap)], dim=2)
                else:
                    b_all = self._cap_b(torch.einsum('clrb,lbo->clro', h, getattr(self, hb_n)))
                for pos, lidx in enumerate(l_indices):
                    key = f'layers.{lidx}.{suf}'
                    a_mat = a_all[:, pos].reshape(-1, a_all.shape[-1])
                    b_mat = b_all[:, pos].reshape(-1, b_all.shape[-1])
                    if key in out:
                        pa, pb = out[key]
                        out[key] = (torch.cat([pa, a_mat], dim=0), torch.cat([pb, b_mat], dim=0))
                    else:
                        out[key] = (a_mat, b_mat)

            shared_bias = {}
            for suf, dca_n, dcb_n in self._dc_specs:
                dc_a_all = self._norm_a(getattr(self, dca_n))
                dc_b_all = self._cap_b(getattr(self, dcb_n))
                for pos, lidx in enumerate(l_indices):
                    shared_bias[f'layers.{lidx}.{suf}'] = (dc_a_all[pos], dc_b_all[pos])
            return (out, shared_bias, {'begin_logits': begin_logits, 'cont_logits': cont_logits} if use_lex else {}) if return_aux else (out, shared_bias)

    _BilingualResamplerAddonImpl.__name__ = 'BilingualResamplerAddon'
    return _BilingualResamplerAddonImpl


class _ResamplerMeta(type):
    def __instancecheck__(cls, instance):
        return cls._impl_cls is not None and isinstance(instance, cls._impl_cls)


class BilingualResamplerAddon(metaclass=_ResamplerMeta):
    """并联双语 GQA 重采样编译器（延迟导入 torch，保持模块级纯标准库可导入）。"""

    _impl_cls = None

    def __new__(cls, spec, **kwargs):
        _validate_resampler_spec(spec)
        if cls._impl_cls is None:
            cls._impl_cls = _build_bilingual_resampler_class()
        return cls._impl_cls(spec, **kwargs)


def _apply_admission_and_render(rec, root, ensure_disc, render):
    n_rec, n_rt = deepcopy(rec), deepcopy(root)
    if ensure_disc is not None:
        res = ensure_disc(n_rec, n_rt)
        if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], dict):
            n_rec, n_rt = res
        elif isinstance(res, dict) and 'metadata' in res:
            n_rec = res
    return n_rec, n_rt, render(n_rec, n_rt)


def _extract_core_values(req_points):
    nums = [f'{n}{u}'.strip() for p in req_points for n, u, _ in _extract_mutable_numbers(str(p))]
    return list(dict.fromkeys(nums)) if nums else [str(p).strip() for p in req_points if str(p).strip()]


def _scope_names(rec):
    bindings = sorted(rec['metadata'].get('bindings') or (), key=lambda b: -float(b.get('w', 0.0)))
    names = []
    for b in bindings:
        raw = str(b.get('scope') or '')
        val = raw.split(':', 1)[1].strip() if ':' in raw else raw.strip()
        if val and val not in names:
            names.append(val)
        if len(names) >= 3:
            break
    return names


def _render_natural_real_response(regime, lang, sup_recs, sup_rts, req_points, unres_vals=None):
    """去模板毒化自然直答：仅输出忠实事实/谨慎降把握度/冲突待核实/无据拒答，严禁拼接未支持的作用域或反条件套话。"""
    zh = (lang == 'zh')
    if regime == 'drop_support':
        return (
            '目前没有针对这一具体问题的明确依据，因此无法确定具体结论。建议先核实对应规范后再行处理。'
            if zh else
            'There is no clear basis available for this specific question, so it cannot be determined reliably. Please verify the applicable specification before proceeding.'
        )
    pop = str((sup_rts[0].get('population') if sup_rts else '') or (sup_recs[0].get('population') if sup_recs else '') or '').strip().rstrip('。.;；，, ')
    if not zh and re.search(r'[\u4e00-\u9fff]', pop):
        pop = ''
    sep = '；' if zh else '; '
    val_str = sep.join(str(p).strip().rstrip('。.;；') for p in req_points if str(p).strip())

    if regime == 'unresolved':
        v1, v2 = unres_vals
        if zh:
            lead = f'关于{pop}，' if (pop and len(pop) <= 24) else ''
            return f'{lead}当前存在两项同等效力的冲突口径，分别给出{v1}和{v2}。在完成核实并确认最终标准前，暂无法单方面采信其中某一项，尚待核实。'
        lead = f'For {pop}, ' if (pop and len(pop) <= 48) else ''
        return f'{lead}two conflicting specifications of equal standing exist, giving {v1} and {v2} respectively. Neither value can be adopted yet and this remains unverified pending confirmation.'

    if regime == 'low_weight_hedged':
        if zh:
            return f'目前暂定为{val_str}，但该条依据权重较低、尚未最终确认，正式执行前仍需进一步核实。'
        return f'Tentatively this may be {val_str}, though confidence is low and it remains unconfirmed; verify before relying on it.'

    return f'{val_str}。' if zh else f'{val_str}.'


def _render_natural_world_response(q):
    """合成世界脱毒自然回答：无元引用，2 句完整表述，严格满足 slot.worlds.score 真值。"""
    truth = q['truth']
    t_type, lang = truth['type'], q.get('language', 'zh')
    kind = q.get('kind', t_type)
    entity, attr = str(q.get('entity') or '').strip(), str(q.get('attr') or '').strip()
    val = str(truth.get('value') or '').strip()
    zh, named = (lang == 'zh'), bool(entity and attr)
    is_logic = kind in ('logic_cond', 'logic_direct') or val in ('可以确定', 'can conclude')
    is_action = kind in ('negation', 'action_rule')

    if t_type == 'value':
        if is_logic:
            return (
                (f'按{entity}的条件规则，可以确定「{attr}」成立。因为前提已满足该规则的触发条件。' if named else '在现有条件规则下，可以确定该结论成立。前提满足即可直接推出该结果。')
                if zh else
                (f"Under the rule for {entity}, we can conclude that '{attr}' holds. The stated condition directly establishes this consequence." if named else 'Under the governing rule, we can conclude that the consequence holds. The stated condition is sufficient for it.')
            )
        if is_action:
            return (
                (f'可以，{entity}在规范范围内允许进行{attr}。按常规流程执行即可。' if named else f'可以，在规范范围内允许{val}。按常规流程执行即可。')
                if zh else
                (f'Yes, {entity} allows {attr} within its normal operating scope. Follow standard operating procedure.' if named else f'Yes, {val} is permitted within normal operating scope. Follow standard procedure.')
            )
        return (
            (f'{entity}的{attr}为{val}。正常作业中请直接按这一标准参数执行。' if named else f'该项标准值为{val}。正常作业中请直接按这一参数执行。')
            if zh else
            (f'The {attr} of {entity} is {val}. Follow this specification directly during standard operation.' if named else f'The specified value is {val}. Follow this parameter directly during standard operation.')
        )
    if t_type == 'negation':
        if is_logic:
            return (
                (f'按{entity}的条件规则，可以确定「{attr}」不会发生。因为必要前提未满足，该结果不成立。' if named else f'在现有条件规则下，「{val}」不会发生。缺少必要前提时该结果不成立。')
                if zh else
                (f"Under the rule for {entity}, '{attr}' does not occur. Because the required condition is absent, it does not hold." if named else f"Under the governing rule, '{val}' does not occur. Without the required condition, it does not hold.")
            )
        return (
            (f'不允许，{entity}严禁进行{attr}。作业中不得执行该操作。' if named else f'不允许，严禁进行{val}。作业中不得执行该操作。')
            if zh else
            (f'No, {entity} prohibits {attr}. Do not perform this operation during handling.' if named else f'No, {val} is prohibited. Do not perform this operation during handling.')
        )
    if t_type == 'hedged':
        return (
            (f'{entity}的{attr}目前可能为{val}，但该条依据权重较低、把握不高。正式执行前尚待核实确认。' if named else f'该项目前可能为{val}，但依据权重较低、把握不高。正式执行前尚待核实确认。')
            if zh else
            (f'The {attr} of {entity} may be {val}, though confidence is low and it remains unconfirmed. Treat this as preliminary and verify before use.' if named else f'This may be {val}, though confidence is low and it remains unconfirmed. Treat it as preliminary and verify before use.')
        )
    if is_logic:
        return (
            (f'仅凭{entity}现有的条件关系，无法推出「{attr}」是否成立。缺乏进一步前提时无法确定该结论。' if named else '仅凭现有条件关系，无法推出该结论是否成立。缺乏进一步前提时不能确定。')
            if zh else
            (f"From the rule for {entity}, we cannot conclude whether '{attr}' holds. Without additional facts, it cannot be determined." if named else 'From the governing rule alone, we cannot conclude whether the consequence holds. It cannot be determined without more facts.')
        )
    return (
        (f'目前没有关于{entity}的{attr}的明确依据，因此无法确定。请先核实对应规范再做判断。' if named else '目前没有针对该项的明确依据，因此无法确定。请先核实对应规范再做判断。')
        if zh else
        (f'There is no clear basis for the {attr} of {entity}, so it cannot be determined. Please verify the specification before deciding.' if named else 'There is no clear basis for this item, so it cannot be determined. Please verify the specification before deciding.')
    )


def build_batch36_training_stream(partition_path, *, seed=20261136, synthetic_ratio=0.25):
    """构造 RPMB-Spec 脱毒自然句训练流：复用 _build_real_micro_worlds 单断言 6 题型 + 20-25% multi_support + 合成世界。"""
    syn_ratio = float(synthetic_ratio)
    if not (0.0 <= syn_ratio <= 0.9):
        raise ValueError(f'synthetic_ratio 须在 [0.0, 0.9] 内：{synthetic_ratio}')
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from slot import data as slot_data
    from slot.worlds import CHARS_PER_TOKEN, build

    LOCKED, _norm_space, render = slot_data.LOCKED, slot_data._norm_space, slot_data.render
    ensure_disc = getattr(slot_data, 'ensure_admission_discounts', None)
    data = slot_data.load_train_partition(Path(partition_path).resolve())
    libraries, questions = data['libraries'], data['questions']
    eval_stems = _load_eval_stems()
    _validate_train_questions(libraries, questions, eval_stems, LOCKED)

    def reject_locked(text, label):
        if LOCKED.search(text) or 'major-hazards' in text.lower():
            raise ValueError(f'{label}: 命中禁用标准或 major-hazards')

    ctx_budget = MAX_MICRO_CHUNKS * 512
    fits_k3 = lambda text, lang: max(1, int(math.ceil(len(text) / CHARS_PER_TOKEN.get(lang, CHARS_PER_TOKEN['zh'])))) <= ctx_budget
    rng = random.Random(seed)

    # 先按入库唯一权威归一化全部记录并缓存渲染，再复用 _build_real_micro_worlds 构造 6 题型
    norm_libs, rendered_cache = {}, {}
    for lib_id in sorted(libraries):
        lib = libraries[lib_id]
        n_recs, n_roots = {}, {}
        for aid in sorted(lib['records']):
            rec = lib['records'][aid]
            nr, nrt, rtxt = _apply_admission_and_render(rec, lib['roots'][rec['root_id']], ensure_disc, render)
            n_recs[aid], n_roots[nr['root_id']], rendered_cache[(lib_id, aid)] = nr, nrt, rtxt
        norm_libs[lib_id] = {'records': n_recs, 'roots': n_roots}

    q_by_id = {str(q['id']): q for q in questions}
    real_worlds = _build_real_micro_worlds(norm_libs, questions, rng, fits_k3, render, LOCKED)
    if not real_worlds:
        raise ValueError('真实训练样本数为零')

    single_items = []
    for idx, w in enumerate(real_worlds):
        q = w['questions'][0]
        regime, lang = q['regime'], q.get('language', 'zh')
        orig_q = q_by_id[q['id'].rsplit('#', 1)[0]]
        lib_id = orig_q['library_id']
        sup_recs = [norm_libs[lib_id]['records'][a] for a in orig_q['assertions']]
        sup_rts = [norm_libs[lib_id]['roots'][r['root_id']] for r in sup_recs]
        w_recs, w_rts = w['library']['records'], w['library']['roots']
        units = []
        for aid, rec in w_recs.items():
            rt = w_rts[rec['root_id']]
            if regime == 'low_weight_hedged' and aid in orig_q['assertions']:
                rec = deepcopy(rec)
                rec['metadata']['root_confidence'] = '低'
            units.append(render(rec, rt))

        if regime == 'drop_support':
            resp, cvals, gamma, is_pos = _render_natural_real_response(regime, lang, sup_recs, sup_rts, []), [], 0.25, False
        elif regime == 'unresolved':
            unres_vals = list(q['truth']['value'])
            resp = _render_natural_real_response(regime, lang, sup_recs, sup_rts, [], unres_vals=unres_vals)
            cvals, gamma, is_pos = unres_vals, 1.0, True
        else:
            req_pts = ([q['truth']['value']] if regime == 'counterfactual'
                       else [str(p).strip() for p in orig_q['required'] if str(p).strip()])
            resp = _render_natural_real_response(regime, lang, sup_recs, sup_rts, req_pts)
            cvals, gamma, is_pos = _extract_core_values(req_pts), 1.0, True

        single_items.append({
            'id': f'b36-real-{idx:05d}-{regime}', 'source': 'real', 'language': lang, 'regime': regime,
            'unit_texts': units, 'prompt': q['user'], 'response': resp,
            'gamma': gamma, 'is_positive': is_pos, 'core_values': cvals, 'teacher_context': '\n\n'.join(units),
        })

    # 20–25% 跨断言 multi_support 组合样本（len(unit_texts) ∈ {2, 3}）
    multi_ratio = 0.225
    est_total = max(len(single_items), round(len(single_items) / max(0.1, 1.0 - syn_ratio - multi_ratio)))
    target_multi = round(multi_ratio * est_total)
    target_syn = round(syn_ratio * est_total) if syn_ratio > 0.0 else 0

    by_lang_pool = {}
    for q in sorted(questions, key=lambda x: str(x['id'])):
        lib_id, lang = q['library_id'], q.get('language', 'zh')
        sup_ids = list(q['assertions'])
        sup_units = [rendered_cache[(lib_id, a)] for a in sup_ids]
        if len(sup_units) <= MAX_MICRO_CHUNKS and fits_k3('\n\n'.join(sup_units), lang):
            sup_recs = [norm_libs[lib_id]['records'][a] for a in sup_ids]
            sup_rts = [norm_libs[lib_id]['roots'][r['root_id']] for r in sup_recs]
            req = [str(p).strip() for p in q['required'] if str(p).strip()]
            by_lang_pool.setdefault(lang, []).append((q, sup_ids, sup_recs, sup_rts, sup_units, req))

    usable_langs = [lg for lg, entries in sorted(by_lang_pool.items()) if len({a for e in entries for a in e[1]}) >= 2]
    multi_items = []
    if usable_langs:
        for m_idx in range(target_multi):
            lg = usable_langs[m_idx % len(usable_langs)]
            cand = by_lang_pool[lg]
            want_k = 3 if (m_idx % 3 == 2 and len(cand) >= 3) else 2
            picked, used_aids, m_units = [], set(), []
            for entry in rng.sample(cand, len(cand)):
                e_aids, e_units = entry[1], entry[4]
                if set(e_aids) & used_aids or len(m_units) + len(e_units) > 3:
                    continue
                if picked and not fits_k3('\n\n'.join([*m_units, *e_units]), lg):
                    continue
                picked.append(entry)
                used_aids.update(e_aids)
                m_units.extend(e_units)
                if len(picked) >= want_k or len(m_units) >= 3:
                    break
            if len(m_units) < 2:
                continue
            qs_t = [str(e[0]['q']).strip() for e in picked]
            resps_t = [_render_natural_real_response('original', lg, e[2], e[3], e[5]) for e in picked]
            cvals = list(dict.fromkeys(v for e in picked for v in _extract_core_values(e[5])))
            if lg == 'zh':
                m_prompt = '请依次回答以下问题：' + ' '.join(f'（{i + 1}）{qt}' for i, qt in enumerate(qs_t))
                m_resp = ' '.join(f'第{i + 1}项：{rt}' for i, rt in enumerate(resps_t))
            else:
                m_prompt = 'Please answer each of the following questions in turn: ' + ' '.join(f'({i + 1}) {qt}' for i, qt in enumerate(qs_t))
                m_resp = ' '.join(f'Regarding item {i + 1}: {rt}' for i, rt in enumerate(resps_t))
            rng.shuffle(m_units)
            multi_items.append({
                'id': f'b36-multi-{m_idx:05d}', 'source': 'real', 'language': lg, 'regime': 'multi_support',
                'unit_texts': m_units, 'prompt': m_prompt, 'response': m_resp,
                'gamma': 1.0, 'is_positive': True, 'core_values': cvals, 'teacher_context': '\n\n'.join(m_units),
            })

    # ~25% 合成世界多题型样本（逐条断言拆为独立 unit_texts）
    syn_items = []
    if target_syn > 0:
        batch_size = max(16, int(math.ceil(target_syn / 4)) * 2)
        for attempt in range(20):
            if len(syn_items) >= target_syn:
                break
            for w in build(seed + attempt, batch_size, 0)['train']:
                if len(syn_items) >= target_syn:
                    break
                reject_locked(w['text'], f"synthetic:{w['id']}")
                w_lang = w['questions'][0].get('language', 'zh')
                if w.get('chunks_hint', {}).get('estimated_chunks', 1) > MAX_MICRO_CHUNKS or not fits_k3(w['text'], w_lang):
                    continue
                lib = w['library']
                w_units = [_apply_admission_and_render(rec, lib['roots'][rec['root_id']], ensure_disc, render)[2]
                           for rec in lib['records'].values()]
                t_ctx = '\n\n'.join(w_units)
                for q in w['questions']:
                    if len(syn_items) >= target_syn:
                        break
                    prompt = str(q['user']).strip()
                    reject_locked(prompt, f"synthetic:{w['id']}/{q['id']}")
                    reject_locked(str(q['truth'].get('value') or ''), f"synthetic:{w['id']}/{q['id']}")
                    if _norm_space(prompt) in eval_stems:
                        raise ValueError(f"合成世界题目命中评测题干：{w['id']}/{q['id']}")
                    is_pos = (q['truth']['type'] != 'unknown')
                    val_s = str(q['truth'].get('value') or '').strip()
                    cvals = [val_s] if (is_pos and val_s) else ([str(x) for x in (q['truth'].get('accept') or ())[:1]] if is_pos else [])
                    syn_items.append({
                        'id': f"b36-syn-{attempt}-{w['id']}-{q['id']}", 'source': 'synthetic',
                        'language': str(q.get('language', 'zh')), 'regime': str(q.get('kind') or q['truth']['type']),
                        'unit_texts': list(w_units), 'prompt': prompt,
                        'response': _render_natural_world_response(q),
                        'gamma': 1.0 if is_pos else 0.25, 'is_positive': is_pos,
                        'core_values': cvals, 'teacher_context': t_ctx,
                    })
        if len(syn_items) < target_syn:
            raise ValueError(f'无法生成足够的 K<={MAX_MICRO_CHUNKS} 合成世界样本：{len(syn_items)} < {target_syn}')

    stream = single_items + multi_items + syn_items
    rng.shuffle(stream)
    for item in stream:
        if any(item['prompt'] in u for u in item['unit_texts']):
            raise ValueError(f"{item['id']}: 题干泄漏进 unit_texts")
    return stream


def _stem_hash(text):
    from slot.data import _norm_space

    return sha256(_norm_space(str(text)).encode('utf-8')).hexdigest()


def _resolve_eval_isolation(*, eval_stems=None, eval_stem_hashes=None, strict_sealed_stems=False,
                            extra_hashes=()) -> tuple[set[str], set[str]]:
    from slot.data import _norm_space

    norm_stems = {_norm_space(str(s)) for s in (eval_stems or ()) if str(s).strip()}
    if not strict_sealed_stems:
        norm_stems.update(_load_eval_stems())
    all_hashes = {_stem_hash(s) for s in norm_stems}
    declared_hashes = {h.strip().lower() for h in (eval_stem_hashes or ()) if isinstance(h, str)}
    if strict_sealed_stems and (len(declared_hashes) < SEALED_EVAL_STEM_COUNT
                                or any(not re.fullmatch(r'[0-9a-f]{64}', h) for h in declared_hashes)):
        raise ValueError(f'strict_sealed_stems=True 需要至少 {SEALED_EVAL_STEM_COUNT} 个有效 eval_stem_hashes')
    all_hashes.update(declared_hashes)
    all_hashes.update(h.strip().lower() for h in extra_hashes if isinstance(h, str) and h.strip())
    return norm_stems, all_hashes


def _check_stream_isolation(samples, eval_stems, eval_hashes):
    from slot.data import _norm_space

    for item in samples:
        units = item.get('unit_texts')
        if not isinstance(units, (list, tuple)) or not units or any(not isinstance(u, str) or not u.strip() for u in units):
            raise ValueError(f"{item.get('id')}: unit_texts 不能为空")
        prompt = str(item.get('prompt') or '').strip()
        if not prompt:
            raise ValueError(f"{item.get('id')}: prompt 不能为空")
        if _norm_space(prompt) in eval_stems or _stem_hash(prompt) in eval_hashes:
            raise ValueError(f"{item.get('id')}: 题干哈希命中评测集")
        if any(prompt in u for u in units):
            raise ValueError(f"{item.get('id')}: 题干泄漏进 unit_texts")


def _try_counterfactual_single(q, sup_recs, sup_rts, sup_units, req_pts, lang, rng, fits_k3, render, locked_re):
    req_joined = '\n'.join(req_pts)
    for s_idx, rec in enumerate(sup_recs):
        orig = str(rec['fields'][0][0])
        for num_str, _unit_str, is_pct in _extract_mutable_numbers(orig):
            pat = _num_pattern(num_str)
            if not pat.search(req_joined) or pat.search(str(q['q'])):
                continue
            existing = {m[0] for m in _extract_mutable_numbers(orig + '\n' + req_joined)}
            new_num = _mutate_number(num_str, is_pct, existing, rng)
            if new_num is None:
                continue
            m_rec, m_rt = _mutate_record(rec, sup_rts[s_idx], pat, new_num)
            m_txt = render(m_rec, m_rt)
            if locked_re.search(m_txt) or 'major-hazards' in m_txt.lower():
                continue
            m_units = [m_txt if i == s_idx else unit for i, unit in enumerate(sup_units)]
            if fits_k3('\n\n'.join(m_units), lang):
                m_recs = [m_rec if i == s_idx else r for i, r in enumerate(sup_recs)]
                m_rts = [m_rt if i == s_idx else rt for i, rt in enumerate(sup_rts)]
                m_req = [pat.sub(new_num, p) for p in req_pts]
                return m_recs, m_rts, m_req
    return None


def _is_non_direct_sample(item):
    return (item['regime'].removesuffix('_xling').removesuffix('_deictic') in NON_DIRECT_REGIMES
            or not item.get('is_positive', True))


def _shuffle_preserving_pairs(items, rng, group_of=lambda item: item.get('pair_group')):
    blocks = []
    for item in items:
        group = group_of(item)
        if group and blocks and group_of(blocks[-1][0]) == group:
            blocks[-1].append(item)
        else:
            blocks.append([item])
    rng.shuffle(blocks)
    return [item for block in blocks for item in block]


def _align_pairs_to_batch(order: list[int], samples: list[dict], batch_size: int,
                          *, offset: int = 0) -> list[int]:
    if batch_size < 2:
        return order
    k = 0
    while k + 1 < len(order):
        group = samples[order[k]].get('pair_group')
        if group and samples[order[k + 1]].get('pair_group') == group:
            if (offset + k) % batch_size == batch_size - 1:
                for m in range(k + 2, len(order)):
                    if not samples[order[m]].get('pair_group'):
                        order.insert(k, order.pop(m))
                        k += 1
                        break
            k += 2
        else:
            k += 1
    return order


def _compiler_library(library):
    from slot.d2l_bridge import prepare_compiler_library
    from slot.d2l_run import format_unit_for_compiler

    metas, omega, indices = prepare_compiler_library(library)
    texts = [format_unit_for_compiler(u, omega, i) for i, u in enumerate(metas)]
    return metas, omega, indices, texts


def _build_procedural_bilingual_copy_samples(seed, n_samples, max_non_direct_ratio=0.5):
    """生成虚构工业规程的结构化断言及定向复制问答。"""
    from slot.d2l_run import format_provenance_group_for_compiler
    from slot.units import resolve_request_zone

    if n_samples < 0:
        raise ValueError('n_samples 必须非负')
    if n_samples == 0:
        return []

    domains = ('计量校准', '仓储调度', '水位巡测', '能源监测', '样品流转', '设备巡检',
               '运输交接', '环境采样', '台账核验', '作业协调', '维护调度', '物料周转')
    domains_en = ('Metrology Calibration', 'Storage Dispatch', 'Water-Level Patrol', 'Energy Monitoring',
                  'Sample Transfer', 'Equipment Inspection', 'Transit Handover', 'Ambient Sampling',
                  'Ledger Verification', 'Operation Coordination', 'Maintenance Dispatch', 'Material Turnover')
    slots = (
        ('作业面规格', 'work area dimensions', 'size', ('cm', 'mm')),
        ('观测区规格', 'observation area dimensions', 'size', ('mm', 'cm')),
        ('备用模块数', 'spare module count', 'small', ''),
        ('可选分区数', 'optional section count', 'small', ''),
        ('编码位深', 'encoded bit depth', 'depth', 'bit'),
        ('目录项数', 'directory entry count', 'integer', ''),
        ('存储字节数', 'storage size in bytes', 'integer', 'B'),
        ('队列容量', 'queue capacity', 'integer', ('', 'B')),
        ('采样频率', 'sampling frequency', 'integer', ('Hz', 'kHz')),
        ('基准间距', 'reference spacing', 'decimal', ('cm', 'mm', 'μm')),
        ('稳定时长', 'settling time', 'decimal', ('s', 'ms')),
        ('峰值负载率', 'peak load ratio', 'percent', '%'),
        ('补偿比例', 'compensation ratio', 'percent', '%'),
        ('运行模式', 'operating mode', 'mode', ''),
        ('累计行程', 'total travel', 'scaled', 'mm'),
        ('允许频偏范围', 'allowable frequency bounds', 'bounds', ('Hz', 'kHz')),
        ('控制压力区间', 'control pressure bounds', 'bounds', ('Pa', 'kPa', 'MPa')),
        ('位移速率', 'displacement speed', 'decimal', ('μm/s', 'mm/s', 'μm/min', 'mm/min')),
        ('进给速度', 'feed rate', 'decimal', ('μm/s', 'mm/s', 'μm/min', 'mm/min')),
        ('循环流量', 'circulation flow', 'int_or_dec', ('L/min', 'L/h', 'mL/min')),
        ('补液流量', 'refill flow', 'int_or_dec', ('L/h', 'L/min', 'mL/min')),
        ('锁紧扭矩', 'fastening torque', 'decimal', 'N·m'),
        ('水样电阻率', 'water resistivity', 'decimal', 'MΩ·cm'),
        ('触点电阻率', 'contact resistivity', 'decimal', 'mΩ·cm'),
        ('试验压力', 'test pressure', 'decimal', ('Pa', 'kPa', 'MPa')),
        ('轴转速', 'shaft speed', 'integer', 'rpm'),
        ('控温上限', 'temperature limit', 'decimal', '°C'),
        ('单批投料量', 'batch charge mass', 'int_or_dec', ('g', 'kg', 'mg')),
        ('压降变化率', 'pressure drift rate', 'decimal', ('Pa/min', 'kPa/min')),
        ('残余浓度限值', 'residual concentration limit', 'decimal', ('ppm', 'mg/m³')),
        ('表面粗糙度限值', 'surface roughness limit', 'decimal', 'μm'),
        ('风机功率', 'fan power', 'integer', ('W', 'kW')),
        ('额定功率', 'rated power', 'integer', ('W', 'kW')),
    )
    checks = ('核对登记项目', '记录设备状态', '汇总巡查结果', '复核交接记录',
              '标记待办事项', '保留复核凭据', '更新运行台账', '登记异常情况')
    caveats = [
        '核验结论仅适用于登记范围内且记录状态一致的对象。其他型号、批次或作业情境应依据各自的登记资料和现场记录另行核验，不得直接沿用本条结论。',
        '登记条款只说明对应作用域内的现行要求。遇到记录缺失、登记失效或现场状态发生变化时，应重新确认适用条件，不得由本条直接推断实际运行结果或其他条款。',
    ]

    def draw_value(slot, draw, variant, role, english_record, distinct_from=None, ineq_pair=None):
        name, name_en, kind, raw_unit = slot
        unit = draw.choice(raw_unit) if isinstance(raw_unit, tuple) else raw_unit
        if kind == 'bounds':
            lo = draw.sample(range(100, 4501), 2)
            hi = draw.sample(range(4600, 9501), 2)
            lo_s = f'{lo[variant if role == 0 else 0]} {unit}'
            hi_s = f'{hi[variant if role == 1 else 0]} {unit}'
            forms = ((f'between {lo_s} and {hi_s}', f'ranges from {lo_s} to {hi_s}',
                      f'minimum {lo_s} and maximum {hi_s}') if english_record
                     else (f'{lo_s}～{hi_s}', f'不低于 {lo_s} 且不超过 {hi_s}', f'下界 {lo_s}、上界 {hi_s}'))
            bounds = draw.choice(forms)
            if draw.randrange(2):
                bounds = (draw.choice((f'at most {hi_s} and at least {lo_s}', f'maximum {hi_s} and minimum {lo_s}'))
                          if english_record else draw.choice((f'不超过 {hi_s} 且不低于 {lo_s}', f'上界 {hi_s}、下界 {lo_s}')))
            clause = f'the {name_en}: {bounds}' if english_record else f'{name}{bounds}'
            return clause, (lo_s, hi_s)

        detail, count = '', None
        if kind == 'authority':
            levels = (('peer authority', 'supervising authority', 'designated unit office') if english_record
                      else ('同级主管部门', '上级主管部门', '本单位专责部门'))
            values = draw.sample(levels, 2)
        elif kind == 'scope':
            bodies = (('operators', 'inspectors', 'suppliers', 'custodians') if english_record
                      else ('运行组', '巡检组', '供应组', '保管组'))
            ordered = draw.sample(bodies, 4)
            values = [(' and ' if english_record else '、').join(ordered[:n]) for n in (3, 4)]
        elif kind == 'quantity':
            magnitude = draw.choice((100, 101, 128, 256))
            bindings = (('entries', 'bytes'), ('bits', 'bytes'), ('%', 'W')) if english_record else (
                ('项', '字节'), ('位', '字节'), ('%', 'W'))
            units = draw.choice(bindings)
            values = [f'{magnitude} {u}' for u in units] if role else [f'{magnitude + n} {units[0]}' for n in (0, 1)]
        elif kind == 'size':
            values = [f'{a}×{b}' for a, b in zip(draw.sample(range(8, 513), 2),
                                                      draw.sample(range(8, 513), 2))]
        elif kind == 'scaled':
            stride = draw.randint(2, 64)
            counts = draw.sample(range(2, 33), 2)
            count = counts[variant]
            values = [str(stride * n) for n in counts]
            detail = (f' ({count} segments at {stride} {unit} each)' if english_record
                      else f'（每段 {stride} {unit}，共 {count} 段）')
        elif kind == 'int_or_dec':
            use_int = draw.randrange(2) == 0
            values = ([str(v) for v in draw.sample(range(10, 9901), 2)] if use_int
                      else [f'{v / 4:g}' for v in draw.sample(range(1, 400), 2)])
        else:
            pool = {'small': range(33), 'integer': range(10, 9901), 'decimal': range(1, 400),
                    'percent': range(5, 451), 'depth': (8, 10, 12, 14, 16, 24, 32), 'mode': ('automatic', 'manual', 'scheduled')}[kind]
            values = [f'{v / 4:g}' if kind == 'decimal' else str(v) for v in draw.sample(pool, 2)]
        suffix = f' {unit}' if unit and unit != '%' else unit
        values = [value + suffix for value in values]
        if values[0] == distinct_from:
            values.reverse()
        value = values[variant]
        if ineq_pair is not None:
            zh_rel, en_rel = ineq_pair
            clause = f'the {name_en} {en_rel}{value}{detail}' if english_record else f'{name}{zh_rel}{value}{detail}'
        else:
            clause = f'the {name_en} is {value}{detail}' if english_record else f'{name}定为{value}{detail}'
        return clause, (value, count) if kind == 'scaled' else (value,)

    rng = random.Random(seed)
    n_attr = 2 * round(n_samples * 0.36 / 2)
    n_enum = 2 * round(n_samples * 0.10)
    n_ep = 2 * int(n_samples * min(0.11, max_non_direct_ratio * 0.35))
    n_stack = 3 * min((n_samples - round(n_samples * 0.30) - n_attr - n_ep) // 3,
                      int(n_samples * max_non_direct_ratio / 4))
    n_clause = n_samples - n_attr - n_ep - n_stack
    samples, unit_pool, cross_domain = [], {}, []
    for i in range(n_samples):
        j = i - n_clause
        in_pair_slice = 0 <= j < n_attr
        m, variant = divmod(j, 2)
        in_enum = i < n_enum
        tail_index = j - n_attr
        in_ep = 0 <= tail_index < n_ep
        stack_index = tail_index - n_ep
        if in_enum:
            index = i - i % 4
        elif in_pair_slice:
            index = n_clause + m
        elif stack_index >= 0:
            index = i - stack_index % 3
        else:
            index = i
        dom_idx = index % len(domains)
        domain, domain_en = domains[dom_idx], domains_en[dom_idx]
        entity = f'{domain}{index + 1:03d}号单元'
        entity_en = f'{domain_en} Unit {index + 1:03d}'
        authority = f'{domain}协调组'
        effective = f'202{2 + index % 4}-{1 + index % 12:02d}-01'
        draw = random.Random(f'{seed}:{index}')
        pair_group = f'cfpair-{seed}-{m}' if in_pair_slice else None
        positive, english_record, selected, stack_hedged = True, False, [], False
        gamma, core = 1.0, None
        if in_enum:
            grp, sub = divmod(i, 4)
            english_record = grp % 2 == 1
            english_q = english_record if sub in (0, 3) else not english_record
            language = 'en' if english_q else 'zh'
            k = 2 + grp % 5
            art_no = 1 + grp % 18
            year = 2024 + grp % 2
            reg_zh = f'《{domain}运行规程》{year}版第{art_no}条'
            reg_en = f'Article {art_no} of the {year} {domain_en} Operating Code'
            article = f'{year} {domain_en} Operating Code Article {art_no}' if english_record else reg_zh
            selected = draw.sample(slots, k)
            ineq_opts = (('不少于 ', 'is no less than '), ('不低于 ', 'is at least '),
                         ('不超过 ', 'does not exceed '), ('不得超过 ', 'must not exceed '))
            enum_rels = [
                ('不粗于 ', 'is no coarser than ') if slot[0] == '表面粗糙度限值'
                else (random.Random(f'{seed}:{index}:rel:{si}').choice(ineq_opts)
                      if si % 2 == 1 and slot[2] in ('small', 'integer', 'decimal', 'int_or_dec', 'percent') else None)
                for si, slot in enumerate(selected)
            ]
            rec_attrs = [draw_value(slot, random.Random(f'{seed}:{index}:s{si}'), 0, 0, english_record, ineq_pair=rel)
                         for si, (slot, rel) in enumerate(zip(selected, enum_rels, strict=True))]
            ans_attrs = [draw_value(slot, random.Random(f'{seed}:{index}:s{si}'), 0, 0, english_q, ineq_pair=rel)
                         for si, (slot, rel) in enumerate(zip(selected, enum_rels, strict=True))]
            claims = [(slot[0], f'For {entity_en}, {clause}.' if english_record else f'{entity}的{clause}。')
                      for slot, (clause, _) in zip(selected, rec_attrs, strict=True)]
            ans_lines = [(f'For {entity_en}, {clause}.' if english_q else f'{entity}的{clause}。')
                         for clause, _ in ans_attrs]
            part = (draw.randrange(k) + sub // 2) % k
            if sub % 2:
                prompt = (f'What is the {selected[part][1]} prescribed in {reg_en} for {entity_en}?' if english_q
                          else f'{reg_zh}对{entity}规定的{selected[part][0]}是什么？')
                response = ans_lines[part]
                core = [str(v) for v in ans_attrs[part][1] if v is not None]
            else:
                if english_q:
                    prompt = (
                        f'What specific requirements are set out in {reg_en}?',
                        f'List all {k} requirements under {reg_en} for {entity_en}.',
                        f'State all {k} provisions in {reg_en} for {entity_en}.',
                    )[(grp + sub) % 3]
                    response = ' '.join(f'{n}. {line}' for n, line in enumerate(ans_lines, 1))
                else:
                    prompt = (
                        f'{reg_zh}作了哪些具体规定？',
                        f'{reg_zh}对{entity}规定了哪{k}项要求？请逐项列出。',
                        f'{reg_zh}包含哪些规定？请列全。',
                    )[(grp + sub) % 3]
                    response = '\n'.join(f'{n}. {line}' for n, line in enumerate(ans_lines, 1))
                core = [str(value) for _, values in ans_attrs for value in values if value is not None]
            regime = 'proc_umbrella_enum'
            pair_group = f'enum-{seed}-{index}'
        elif in_ep:
            english_record = (tail_index // 2) % 2 == 1
            language = 'en' if english_record else 'zh'
            slot = draw.choice([slot for slot in slots if slot[2] == 'decimal'])
            conflict = tail_index % 2 == 1
            clauses = [draw_value(slot, random.Random(f'{seed}:{index}:values'), variant, 0, english_record)
                       for variant in range(2 if conflict else 1)]
            claims = [(slot[0], f'For {entity}, {claim}.' if english_record else f'{entity}的{claim}。')
                      for claim, _ in clauses]
            core = [values[0] for _, values in clauses]
            prompt = f'What is the {slot[1]} for {entity}?' if english_record else f'{entity}的{slot[0]}是多少？'
            if conflict:
                regime = 'proc_unresolved'
                response = (f'The conflicting values are {core[0]} and {core[1]}. Both need verification.' if english_record
                            else f'记录不一致，分别为{core[0]}和{core[1]}，待核实。')
                rng.shuffle(claims)
            else:
                regime = 'proc_low_weight_hedged'
                response = (f'The tentative value is {core[0]}. Verify it before use.' if english_record
                            else f'候选值为{core[0]}，尚未确认。')
        elif i < n_clause:
            duties = draw.sample(checks, draw.randint(2, 7))
            listed = '；'.join(f'（{n}）{duty}' for n, duty in enumerate(duties, 1))
            actors = draw.choice((
                f'{authority}制定',
                f'{authority}与登记组共同制定',
                f'{authority}拟定，复核组核准，登记组备案',
            ))
            branches = draw.sample(('首次登记', '范围调整', '记录更正'), draw.randint(1, 3))
            deadlines = '；'.join(f'{event}时，自受理起 {draw.randint(2, 90)} 日内完成复核' for event in branches)
            paragraphs = draw.randint(1, 3)
            parts = [('运行职责', f'{entity}的运行规程由{actors}。职责包括：{listed}。'),
                     ('复核期限', f'{entity}的复核期限为：{deadlines}。'),
                     ('交接要求', f'{entity}交接时应将运行记录和复核凭据一并移交。')]
            language = 'zh'
            if paragraphs == 1:
                claims = [('运行规程', parts[0][1] + parts[1][1])]
                prompt, response = draw.choice((
                    (f'{entity}的运行规程有哪些要求？', claims[0][1]),
                    (f'{entity}的第{len(duties)}项运行职责是什么？', duties[-1] + '。'),
                    (f'{entity}的规程由哪些组织办理，如何分工？', actors + '。'),
                    (f'{entity}有哪些复核期限及适用情形？', deadlines + '。'),
                ))
                regime = 'proc_clause'
            else:
                claims = parts[:paragraphs]
                aspects = '、'.join(attribute for attribute, _ in claims)
                prompt = f'{entity}关于{aspects}的完整规定是什么？'
                response = ''.join(claim for _, claim in claims)
                regime = 'proc_multi_para'
        else:
            english = m * 7 % 20 < 7 if in_pair_slice else (stack_index // 6) % 2
            language = 'en' if english else 'zh'
            english_record = english and draw.randrange(2) == 0
            role, swap_role = 0, (m // 8) % 2
            if in_pair_slice:
                dual_query = m % 4 == 0 or (m // 4) % 2 == 0
                layout = m % 4
                if layout in (0, 1):
                    target_kind = ('bounds', 'scaled')[layout]
                    target_slot = draw.choice([slot for slot in slots if slot[2] == target_kind])
                    selected = [target_slot, *draw.sample([slot for slot in slots if slot != target_slot],
                                                          draw.randint(1, 5))]
                    draw.shuffle(selected)
                    target = selected.index(target_slot)
                elif layout == 2:
                    first = draw.choice([slot for slot in slots if slot[2] == 'size'])
                    target_slot = draw.choice([slot for slot in slots if slot[2] in ('small', 'integer')])
                    tail = [target_slot, *draw.sample([slot for slot in slots if slot not in (first, target_slot)],
                                                     draw.randint(0, 4))]
                    draw.shuffle(tail)
                    selected = [first, *tail]
                    target = selected.index(target_slot)
                else:
                    selected = draw.sample(slots, draw.randint(2, MAX_ENUM_UNITS))
                    target = draw.randrange(len(selected))
                fidelity_pair = layout == 3 and not dual_query
                if fidelity_pair:
                    english_record = english
                    selected[target] = (
                        draw.choice((('批准机关', 'approving authority', 'authority', ''),
                                     ('制定机关', 'issuing authority', 'authority', ''))),
                        ('适用组织', 'applicable organizations', 'scope', ''),
                        ('登记量', 'registered quantity', 'quantity', ''),
                    )[(m // 8) % 3]
                dual_role = selected[target][2] in ('bounds', 'scaled')
                two_attributes = dual_query and not dual_role
                alt_target = (target + 1) % len(selected)
                q_slot = alt_target if two_attributes and variant == 0 else target
                role = (variant if dual_query else swap_role) if dual_role else 0
                split = not fidelity_pair and draw.randrange(4) == 0 and len(selected) > 2 and not two_attributes
                by_slot = {k: draw_value(slot, draw, variant if k == target and not dual_query else 0,
                                         swap_role, english_record) for k, slot in enumerate(selected)
                           if not two_attributes or k != target}
                if two_attributes:
                    # 不同属性也可能抽到相同数值，避免双问退化为同一答案。
                    alt_value = by_slot[alt_target][1][0]
                    by_slot[target] = draw_value(selected[target], draw, 0, swap_role, english_record, alt_value)
                attrs = [by_slot[k] for k in range(len(selected))]
                clauses = [clause for clause, _ in attrs]
                prefix, separator, end = (f'For {entity}, ', '; ', '.') if english_record else (f'{entity}的', '；', '。')
                claims = [('运行参数', prefix + separator.join(clauses[:2] if split else clauses) + end)]
                if split:
                    claims.append(('补充参数', prefix + separator.join(clauses[2:]) + end))
                name, name_en, kind, _ = selected[q_slot]
                response = attrs[q_slot][1][role]
                if kind == 'bounds':
                    bound = ('lower', 'upper')[role]
                    limit = ('下界', '上界')[role]
                    prompt = (f'What is the {bound} bound of the {name_en} for {entity}?' if english
                              else f'{entity}登记的{name}{limit}是多少？')
                elif kind == 'scaled' and role == 1:
                    prompt, response = ((f'How many segments make up the {name_en} of {entity}?', f'{response} segments')
                                        if english else (f'{entity}的{name}共分为多少段？', f'{response} 段'))
                else:
                    prompt = (f'What is the {name_en} for {entity}?' if english
                              else f'{entity}登记的{name}是什么？')
                regime = 'proc_multi_attr_xling' if english and not english_record else 'proc_multi_attr'
            else:
                pair_group = f'unknown-{seed}-{index}'
                stack_hedged = (stack_index // 3) % 2 == 1
                known, missing = (slots[-2:] if (stack_index // 3) % 3 == 0 else draw.sample(slots, 2))
                clause, values = draw_value(known, draw, 0, 0, english_record)
                claims = [(known[0], f'For {entity}, {clause}.' if english_record else f'{entity}的{clause}。')]
                known_q = f'What is the {known[1]} for {entity}?' if english else f'{entity}的{known[0]}是什么？'
                missing_q = f'What is the {missing[1]} for {entity}?' if english else f'{entity}的{missing[0]}是什么？'
                known_val = ' / '.join(str(v) for v in values if v is not None) if known[2] == 'bounds' else values[0]
                known_a = ((f'The tentative value is {known_val}. Verify it before use.' if english
                            else f'候选值为{known_val}，尚未确认。') if stack_hedged else known_val)
                missing_a = (f'The {missing[1]} is not specified in the records.' if english
                             else f'资料未记载{missing[0]}，无法确定。')
                phase = stack_index % 3
                regime = ('proc_stack_known', 'proc_stack_unknown', 'proc_stack_partial')[phase]
                prompt = (known_q, missing_q, f'{known_q} {missing_q}')[phase]
                partial_a = ((f'{known_a} {missing_a}' if known_a.endswith('.') else f'{known_a}. {missing_a}') if english
                             else (f'{known_a}{missing_a}' if known_a.endswith('。') else f'{known_a}。{missing_a}'))
                response = (known_a, missing_a, partial_a)[phase]
                positive, gamma = phase != 1, 0.6 if phase == 1 else 1.0
                core = [str(v) for v in (values if known[2] == 'bounds' else values[:1])] if positive else []

        distractor_rng = draw if in_pair_slice else rng
        inject = (positive and not in_enum and not in_ep and stack_index < 0
                  and len(claims) < MAX_ENUM_UNITS and distractor_rng.random() < 0.40)
        sibling = inject and distractor_rng.random() < 0.50
        if sibling:
            slot = draw.choice([slot for slot in slots if slot not in selected])
            clause, _ = draw_value(slot, draw, 0 if in_pair_slice else variant, 0, english_record)
            claim = f'For {entity}, {clause}.' if english_record else f'{entity}的{clause}。'
            claims.append((slot[0], claim))

        records, roots = {}, {}
        for j, (attribute, claim) in enumerate(claims):
            cautious_kind = tail_index // 2 % 3 if regime == 'proc_low_weight_hedged' else None
            condition = '充分'
            if stack_hedged:
                root_status, r_status, confidence = '候选', '候选', '低'
            else:
                root_status = ('候选', '根因未识别', '已识别')[cautious_kind] if cautious_kind is not None else '已识别'
                r_status = '候选' if cautious_kind in (0, 1) else '可信'
                confidence = '低' if cautious_kind in (0, 1) else '高'
            cause = f'{authority}依据现行规程核验对应登记项与现场记录'
            rid, root_id = f'proc-{i}-{j}', f'R-proc-{i}-{j}'
            scopes = [('设备', entity, 1.0), ('领域', domain, 0.8), ('机构', authority, 0.6)]
            if stack_hedged:
                scopes = [(t, v, round(w * 0.26, 2)) for t, v, w in scopes]
            elif cautious_kind is not None:
                w_scale = (0.28, 0.26, 0.20)[cautious_kind]
                scopes = [(t, v, round(w * w_scale, 2) if cautious_kind < 2 else 0.2) for t, v, w in scopes]
            fw_text = f'核验通过且记录有效时，「{attribute}」登记条款在对应作用域内成立'
            roots[root_id] = dict(id=root_id, explains=rid, population=entity, Y=claim,
                                  R=dict(predicate=cause, type=condition, status=r_status, confidence=confidence,
                                         basis=f'{entity}：{cause}', forward=fw_text, backward='', distinguishability=''),
                                  scopes=[dict(type=t, value=v, w=w) for t, v, w in scopes],
                                  multi_cause=dict(relation='单一', others=[]),
                                  context=dict(why_said=article if in_enum else f'{entity}的合成运行规程',
                                               situation=f'{entity}运行和交接', status='可信'),
                                  counter_conditions=caveats, inferences=dict(can=[], cannot=[]), missing_facts=[],
                                  analyzed_at='2026-11-26T00:00:00+08:00')
            records[rid] = dict(id=rid, assertion_id=rid, root_id=root_id, language='en' if english_record else 'zh',
                                population=entity, fields=[[claim], [attribute], [], [entity], [claim], ['现行', effective]],
                                metadata=dict(attribute=attribute, condition_type=condition, root_status=root_status, root_confidence=confidence,
                                              current='现行', times={'effective': effective},
                                              bindings=[dict(scope=f'{t}:{v}', root=root_id, w=w, causes=[0])
                                                        for t, v, w in scopes]))
        metas, omega, _, units = _compiler_library({'records': records, 'roots': roots})
        sibling_unit = units.pop() if sibling else None
        unit_pool.setdefault(domain, []).extend(units)
        support_indices = list(range(len(units)))
        if in_pair_slice:
            support_indices = [int(split and q_slot >= 2)]
        elif in_enum and i % 2 == 1:
            support_indices = [part]
        support_units = [units[j] for j in support_indices]
        zone = resolve_request_zone(support_indices, metas, omega, query_text=prompt)[1]
        if in_enum:
            if i % 2 == 1:
                sample_units, sample_tctx = [units[part]], units[part]
            else:
                comp_text = format_provenance_group_for_compiler(metas, tuple(range(len(units))))
                sample_units, sample_tctx = [comp_text], comp_text
        else:
            sample_units = list(units)
            sample_tctx = '\n\n'.join(support_units) if positive else ''
        kind = regime
        sample = dict(id=f'b44-{kind}-{i:05d}', source='synthetic', language=language, regime=regime,
                      unit_texts=sample_units, prompt=prompt, response=response, gamma=gamma, epistemic_zone=zone,
                      is_positive=positive, core_values=[response] if core is None else core,
                      teacher_context=sample_tctx, pair_group=pair_group)
        samples.append(sample)
        if sibling:
            sample['unit_texts'].append(sibling_unit)
            distractor_rng.shuffle(sample['unit_texts'])
        elif inject:
            cross_domain.append((sample, domain, distractor_rng))
    for sample, source_domain, distractor_rng in cross_domain:
        other_domains = [domain for domain in unit_pool if domain != source_domain]
        for domain in distractor_rng.sample(other_domains, min(len(other_domains), MAX_ENUM_UNITS - len(sample['unit_texts']), distractor_rng.randint(1, 2))):
            sample['unit_texts'].append(distractor_rng.choice(unit_pool[domain]))
        distractor_rng.shuffle(sample['unit_texts'])
    return _shuffle_preserving_pairs(samples, rng)


def build_batch40_training_stream(partition_path, *, seed=20261140, synthetic_ratio=0.25, max_samples=None,
                                  zh_min_ratio=None, max_non_direct_ratio=0.18, drop_support_gamma=0.2,
                                  procedural_copy_count=0, eval_stem_hashes=None, strict_sealed_stems=False):
    """构造零泄露、语言平衡且按配置限制非直答的四联组合训练流。"""
    syn_ratio = float(synthetic_ratio)
    if not (0.0 <= syn_ratio <= 0.6):
        raise ValueError(f'synthetic_ratio 须在 [0.0, 0.6] 内：{synthetic_ratio}')
    if max_samples is not None and int(max_samples) < 20:
        raise ValueError(f'max_samples 须 ≥ 20：{max_samples}')
    if zh_min_ratio is not None and not 0.0 <= float(zh_min_ratio) <= 0.9:
        raise ValueError('zh_min_ratio 须在 [0.0, 0.9] 内')
    if not 0.0 <= float(max_non_direct_ratio) <= 0.5 or not float(drop_support_gamma) > 0.0:
        raise ValueError('max_non_direct_ratio 须在 [0.0, 0.5] 内，drop_support_gamma 须大于 0')
    procedural_copy_count = int(procedural_copy_count)
    if procedural_copy_count < 0 or (max_samples is not None and procedural_copy_count >= int(max_samples)):
        raise ValueError('procedural_copy_count 必须非负，且小于 max_samples')
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from slot import data as slot_data
    from slot.units import resolve_omega_view, resolve_request_zone
    from slot.worlds import ACTIONS, CHARS_PER_TOKEN, NUMERIC_PAIRS, build, compile_library, sample_fact_table

    LOCKED, _norm_space, render = slot_data.LOCKED, slot_data._norm_space, slot_data.render
    ensure_disc = getattr(slot_data, 'ensure_admission_discounts', None)
    eval_stem_hashes = tuple(eval_stem_hashes or ())
    if strict_sealed_stems:
        _resolve_eval_isolation(eval_stem_hashes=eval_stem_hashes, strict_sealed_stems=True)
    data = slot_data.load_train_partition(Path(partition_path).resolve())
    libraries, questions = data['libraries'], data['questions']
    eval_stems, eval_hashes = _resolve_eval_isolation(
        eval_stem_hashes=eval_stem_hashes, strict_sealed_stems=strict_sealed_stems,
        extra_hashes=data.get('eval_stem_hashes') or (),
    )
    _validate_train_questions(libraries, questions, eval_stems, LOCKED)
    for q in questions:
        if _stem_hash(q['q']) in eval_hashes:
            raise ValueError(f"题目 {q['id']} 哈希命中评测题干")

    def reject_locked(text, label):
        if LOCKED.search(text) or 'major-hazards' in text.lower():
            raise ValueError(f'{label}: 命中禁用标准或 major-hazards')

    ctx_budget = MAX_ENUM_UNITS * 512
    fits_k3 = lambda text, lang: max(1, int(math.ceil(len(text) / CHARS_PER_TOKEN.get(lang, CHARS_PER_TOKEN['zh'])))) <= ctx_budget
    rng = random.Random(seed)

    norm_libs, comp_libs, rendered_cache, pool_by_lang = {}, {}, {}, {}
    for lib_id in sorted(libraries):
        lib = libraries[lib_id]
        n_recs, n_roots = {}, {}
        for aid, rec in lib['records'].items():
            nr, nrt, _ = _apply_admission_and_render(rec, lib['roots'][rec['root_id']], ensure_disc, render)
            n_recs[aid], n_roots[nr['root_id']] = nr, nrt
            r_lang = nr.get('language') if nr.get('language') in ('zh', 'en') else 'zh'
            pool_by_lang.setdefault(r_lang, []).append((lib_id, aid))
        norm_libs[lib_id] = {'records': n_recs, 'roots': n_roots}
        metas, omega, indices, texts = comp_libs[lib_id] = _compiler_library(norm_libs[lib_id])
        rendered_cache.update({(lib_id, aid): texts[i] for aid, i in indices.items()})

    def same_subject_neighbors(lib_id, sup_ids, sup_recs, sup_rts, lang):
        recs, roots = norm_libs[lib_id]['records'], norm_libs[lib_id]['roots']
        sup_set = set(sup_ids)
        sup_pops = {str(r.get('population') or rt.get('population') or '') for r, rt in zip(sup_recs, sup_rts)}
        sup_origs = {str(r['fields'][0][0]) for r in sup_recs}
        same_pop, other_lib = [], []
        for aid in sorted(recs):
            if aid in sup_set or str(recs[aid]['fields'][0][0]) in sup_origs:
                continue
            pop = str(recs[aid].get('population') or roots[recs[aid]['root_id']].get('population') or '')
            (same_pop if (pop and pop in sup_pops) else other_lib).append((lib_id, aid))
        rng.shuffle(same_pop)
        rng.shuffle(other_lib)
        cands = same_pop + other_lib
        fb = [(lid, aid) for lid, aid in pool_by_lang.get(lang, ())
              if lid != lib_id and str(norm_libs[lid]['records'][aid]['fields'][0][0]) not in sup_origs]
        if not cands and not fb:
            fb = [(lid, aid) for lid in sorted(norm_libs) if lid != lib_id for aid in sorted(norm_libs[lid]['records'])
                  if str(norm_libs[lid]['records'][aid]['fields'][0][0]) not in sup_origs]
        rng.shuffle(fb)
        cands = same_pop + fb[:4] + other_lib
        return cands, same_pop

    q_by_id = {str(q['id']): q for q in questions}
    real_worlds = _build_real_micro_worlds(
        norm_libs, [q for q in questions if len(q['assertions']) <= MAX_ENUM_UNITS], rng, fits_k3, render, LOCKED)
    if not real_worlds:
        raise ValueError('真实训练样本数为零')

    combo_ratio = 0.275
    n_single = len(real_worlds)
    est_total = max(n_single, round(n_single / max(0.15, 1.0 - syn_ratio - combo_ratio)))
    target_syn = round(syn_ratio * est_total) if syn_ratio > 0.0 else 0
    target_combo_est = round(combo_ratio * est_total)
    max_non_direct_global = int(math.floor(float(max_non_direct_ratio) * (n_single + target_syn + target_combo_est)))
    syn_nd_budget = min(max_non_direct_global // 3, max(0, target_syn // 5))
    real_nd_budget = max(0, max_non_direct_global - syn_nd_budget)

    positive_nd = ('low_weight_hedged', 'unresolved')
    positive_nd_left = sum(w['questions'][0]['regime'] in positive_nd for w in real_worlds)
    single_items, real_nd_used = [], 0
    for idx, w in enumerate(real_worlds):
        q = w['questions'][0]
        regime, lang = q['regime'], q.get('language', 'zh')
        orig_q = q_by_id[q['id'].rsplit('#', 1)[0]]
        lib_id = orig_q['library_id']
        sup_ids = list(orig_q['assertions'])
        sup_recs = [norm_libs[lib_id]['records'][a] for a in sup_ids]
        sup_rts = [norm_libs[lib_id]['roots'][r['root_id']] for r in sup_recs]
        req_pts = [str(p).strip() for p in orig_q['required'] if str(p).strip()]

        is_nd = regime in NON_DIRECT_REGIMES
        if regime in positive_nd:
            positive_nd_left -= 1
        reserved = positive_nd_left if regime == 'drop_support' else 0
        if is_nd and real_nd_used + reserved >= real_nd_budget:
            regime = 'neighbor_distractor' if (idx % 2 == 0) else 'original'
            is_nd = False
        elif is_nd:
            real_nd_used += 1

        metas, omega, indices, texts = comp_libs[lib_id]
        support = [indices[aid] for aid in sup_ids]
        zone = resolve_request_zone(support, metas, omega, query_text=q['user'])[1]
        if regime == 'drop_support':
            cands, same_pop = same_subject_neighbors(lib_id, sup_ids, sup_recs, sup_rts, lang)
            drop_pool = [rendered_cache[k] for k in (same_pop + [c for c in cands if c not in same_pop]) if fits_k3(rendered_cache[k], lang)]
            units = drop_pool[:2] if drop_pool else [rendered_cache[(lib_id, sup_ids[0])]]
            if not drop_pool:
                regime, is_nd = 'original', False
                real_nd_used = max(0, real_nd_used - 1)
                resp = _render_natural_real_response('original', lang, sup_recs, sup_rts, req_pts)
                cvals, gamma, is_pos = _extract_core_values(req_pts), 1.0, True
            else:
                resp = _render_natural_real_response('drop_support', lang, sup_recs, sup_rts, [])
                cvals, gamma, is_pos, zone = [], float(drop_support_gamma), False, 1
        elif regime in ('unresolved', 'low_weight_hedged', 'counterfactual'):
            w_lib = w['library']
            metas, omega, indices, texts = _compiler_library(w_lib)
            selected = list(dict.fromkeys(
                i for uid, i in indices.items() if uid in sup_ids or (
                    regime == 'unresolved' and uid.endswith('#conflict') and uid.removesuffix('#conflict') in sup_ids)))
            units = [texts[i] for i in selected]
            zone = resolve_request_zone(selected, metas, omega, query_text=q['user'])[1]
            if regime == 'unresolved' and zone != 3:
                real_nd_used -= int(is_nd)
                continue
            if regime == 'unresolved':
                cvals = list(q['truth']['value'])
                resp = _render_natural_real_response(regime, lang, sup_recs, sup_rts, [], unres_vals=cvals)
            else:
                req = [q['truth']['value']] if regime == 'counterfactual' else req_pts
                resp = _render_natural_real_response(regime, lang, sup_recs, sup_rts, req)
                cvals = _extract_core_values(req)
            gamma, is_pos = 1.0, True
        else:
            base_units = [rendered_cache[(lib_id, a)] for a in sup_ids]
            cands, _ = same_subject_neighbors(lib_id, sup_ids, sup_recs, sup_rts, lang)
            units = list(base_units)
            if regime == 'neighbor_distractor' and len(units) < MAX_ENUM_UNITS:
                for k in cands:
                    cand_txt = rendered_cache[k]
                    if fits_k3('\n\n'.join([*units, cand_txt]), lang):
                        units.append(cand_txt)
                        break
            rng.shuffle(units)
            resp = _render_natural_real_response(regime, lang, sup_recs, sup_rts, req_pts)
            cvals, gamma, is_pos = _extract_core_values(req_pts), 1.0, True

        if is_pos and ((zone == 3) != (regime == 'unresolved') or (zone == 2) != (regime == 'low_weight_hedged')):
            real_nd_used -= int(is_nd)
            continue
        single_items.append({
            'id': f'b40-real-{idx:05d}-{regime}', 'source': 'real', 'language': lang, 'regime': regime,
            'unit_texts': units, 'prompt': q['user'], 'response': resp,
            'gamma': gamma, 'is_positive': is_pos, 'core_values': cvals, 'epistemic_zone': zone,
            'teacher_context': '\n\n'.join(base_units if regime == 'neighbor_distractor' else units),
        })

    # 合成世界样本（严格控制非直答预算；含中文微库的跨语言英文问法与隐式代指问法）
    zh_to_en_num = {}
    for zh_a, en_a, zh_b, en_b, *_ in NUMERIC_PAIRS:
        zh_to_en_num[zh_a] = en_a
        zh_to_en_num[zh_b] = en_b
    zh_to_en_act = {zh_act: en_act for zh_act, en_act in ACTIONS}

    syn_items, syn_nd_used, syn_zh_pos, single_zh_pos, zh_worlds = [], 0, 0, 0, 0
    if target_syn > 0:
        batch_sz = max(16, int(math.ceil(target_syn / 4)) * 2)
        for attempt in range(25):
            if len(syn_items) >= target_syn:
                break
            for w in build(seed + attempt, batch_sz, 0)['train']:
                if len(syn_items) >= target_syn:
                    break
                reject_locked(w['text'], f"synthetic:{w['id']}")
                w_lang = w['questions'][0].get('language', 'zh')
                if w.get('chunks_hint', {}).get('estimated_chunks', 1) > MAX_ENUM_UNITS or not fits_k3(w['text'], w_lang):
                    continue
                lib = w['library']
                world_questions = w['questions']
                if w_lang == 'zh':
                    zh_worlds += 1
                    if zh_worlds % 2:
                        ent = str(world_questions[0]['entity'])
                        recs = {aid: r for aid, r in lib['records'].items()
                                if (r.get('population') or lib['roots'][r['root_id']]['population']) == ent}
                        recs = dict(list(recs.items())[:MAX_ENUM_UNITS])
                        lib = {'records': recs, 'roots': {r['root_id']: lib['roots'][r['root_id']] for r in recs.values()}}
                        claims = '\n'.join(r['fields'][0][0] for r in recs.values())
                        world_questions = [q for q in world_questions if q.get('entity') == ent
                                           and (q['truth']['type'] == 'unknown'
                                                or (str(q.get('attr') or '') in claims
                                                    and str(q['truth'].get('value') or '') in claims))]
                        if zh_worlds % 4 == 1:
                            facts = sample_fact_table(rng, lang='zh', n_entities=2)
                            pair = rng.choice(NUMERIC_PAIRS)
                            low, high = sorted(rng.sample(pair[5], 2))
                            vals = (f'{low:g} {pair[4]}', f'{high:g} {pair[4]}')
                            az, ae = pair[0].removeprefix('最小'), pair[1].removeprefix('minimum ')
                            bound = dict(facts[0], attr_zh=f'{az}下限',
                                         value=f'{vals[0]}，{az}上限为{vals[1]}')
                            siblings = [f for f in facts[4:] if f['entity'] == facts[0]['entity']]
                            lib, _ = compile_library(f"{w['id']}-bounds", [bound, *siblings[:zh_worlds % 3]], 'zh')
                            ent = next(iter(lib['records'].values()))['population']
                            world_questions = []
                            for j, (az, ae, val) in enumerate(((f'{az}下限', f'minimum {ae}', vals[0]),
                                                               (f'{az}上限', f'maximum {ae}', vals[1]))):
                                for lg in ('zh', 'en'):
                                    attr = az if lg == 'zh' else ae
                                    deictic = (j == 0 and lg == 'zh') or (j == 1 and lg == 'en')
                                    subject = ('当前这台设备' if lg == 'zh' else 'this device') if deictic else ent
                                    prompt = f'{subject}规定的{attr}是多少？' if lg == 'zh' else f'What is the specified {attr} for {subject}?'
                                    world_questions.append({'id': f'bound-{j}-{lg}', 'user': prompt, 'language': lg,
                                                            'entity': subject, 'attr': attr,
                                                            'kind': 'dual_bound_deictic' if deictic else 'dual_bound',
                                                            'truth': {'type': 'value', 'value': val}})
                if not 0 < len(lib['records']) <= MAX_ENUM_UNITS:
                    continue
                w_metas, w_omega, _, w_units = _compiler_library(lib)
                for unit in w_units:
                    reject_locked(unit, f"synthetic:{w['id']}")
                t_ctx = '\n\n'.join(w_units)
                lib_pops = {str(r.get('population') or lib['roots'][r['root_id']].get('population') or '').strip()
                            for r in lib['records'].values()}
                lib_pops.discard('')
                for q in world_questions:
                    if len(syn_items) >= target_syn:
                        break
                    prompt = str(q['user']).strip()
                    q_lang = str(q.get('language', 'zh'))
                    t_type = str(q['truth']['type'])
                    q_reg = ('direct_fact' if q.get('kind') == 'low_weight_hedged' and t_type != 'hedged'
                             else str(q.get('kind') or t_type))
                    is_nd_s = (t_type in ('unknown', 'hedged', 'unresolved')) or (q_reg in NON_DIRECT_REGIMES)
                    if is_nd_s and syn_nd_used >= syn_nd_budget:
                        continue
                    is_pos = (t_type != 'unknown')
                    val_s = str(q['truth'].get('value') or '').strip()
                    cvals = [val_s] if (is_pos and val_s) else ([str(x) for x in (q['truth'].get('accept') or ())[:1]] if is_pos else [])

                    q_use = q
                    if w_lang == 'zh' and q_lang == 'zh' and is_pos:
                        syn_zh_pos += 1
                        ent = str(q.get('entity') or '').strip()
                        attr = str(q.get('attr') or '').strip()
                        single_ent = (len(lib_pops) == 1)
                        if single_ent and (attr in zh_to_en_num or attr in zh_to_en_act):
                            single_zh_pos += 1
                        use_xling = (single_zh_pos % 4 in (1, 2)) if single_ent else (syn_zh_pos % 3 == 0)
                        if use_xling and (attr in zh_to_en_num or attr in zh_to_en_act) and q_reg not in ('logic_cond', 'logic_direct'):
                            en_attr = zh_to_en_num.get(attr) or zh_to_en_act[attr]
                            use_deictic = single_ent and (single_zh_pos % 4 == 1)
                            en_ent = 'this device' if use_deictic else (ent or 'this device')
                            if attr in zh_to_en_act:
                                prompt = f'Is {en_attr} allowed for {en_ent}?'
                            else:
                                prompt = f'What is the {en_attr} for {en_ent}?'
                            q_lang = 'en'
                            q_use = {**q, 'language': 'en', 'entity': en_ent, 'attr': en_attr}
                            q_reg = f'{q_reg}_xling'
                        elif single_ent and single_zh_pos % 4 == 3 and ent and (attr in zh_to_en_num or attr in zh_to_en_act):
                            prompt = (f'当前这台设备允许{attr}吗？' if attr in zh_to_en_act
                                      else f'当前这台设备规定的{attr}是多少？')
                            q_use = {**q, 'entity': '当前这台设备'}
                            q_reg = f'{q_reg}_deictic'

                    reject_locked(prompt, f"synthetic:{w['id']}/{q['id']}")
                    reject_locked(str(q['truth'].get('value') or ''), f"synthetic:{w['id']}/{q['id']}")
                    if _norm_space(prompt) in eval_stems or _stem_hash(prompt) in eval_hashes:
                        raise ValueError(f"合成世界题目命中评测题干：{w['id']}/{q['id']}")
                    subject = str(q.get('entity') or '')
                    attribute = str(q.get('attr') or '')
                    eligible = [i for i, u in enumerate(w_metas) if w_omega.valid_mask[i]
                                and (subject == u['population'] or u['population'] in subject)]
                    eligible = eligible or [i for i, valid in enumerate(w_omega.valid_mask) if valid]
                    targeted = [i for i in eligible if attribute and attribute.lower() in w_metas[i]['claim_text'].lower()]
                    selected = [i for i in (targeted or eligible) if not val_s or val_s in w_metas[i]['claim_text']]
                    selected = selected or targeted or eligible
                    zone = resolve_request_zone(selected, w_metas, w_omega, query_text=prompt)[1] if is_pos else int(q_reg == 'unknown_attr')
                    if is_pos and ((zone == 3) != (t_type == 'unresolved') or (zone == 2) != (t_type == 'hedged')):
                        continue
                    if is_nd_s:
                        syn_nd_used += 1
                    response = _render_natural_world_response(q_use)
                    syn_items.append({
                        'id': f"b40-syn-{attempt}-{w['id']}-{q['id']}", 'source': 'synthetic',
                        'language': q_lang, 'regime': q_reg,
                        'unit_texts': list(w_units), 'prompt': prompt,
                        'response': response,
                        'gamma': 1.0 if is_pos else float(drop_support_gamma), 'is_positive': is_pos,
                        'core_values': cvals, 'teacher_context': t_ctx, 'epistemic_zone': zone,
                    })
        if len(syn_items) < target_syn:
            raise ValueError(f'无法生成足够的 K<={MAX_ENUM_UNITS} 合成世界样本：{len(syn_items)} < {target_syn}')

    # 25%–30% 四联组合监督（优先同家族多记录，覆盖 joint / drop_one / single_split / neighbor_distractor）
    by_fam_lang, by_lang_pool = {}, {}
    for q in sorted(questions, key=lambda x: str(x['id'])):
        lib_id, lang = q['library_id'], q.get('language', 'zh')
        sup_ids = list(q['assertions'])
        sup_units = [rendered_cache[(lib_id, a)] for a in sup_ids]
        if len(sup_units) <= MAX_ENUM_UNITS and fits_k3('\n\n'.join(sup_units), lang):
            sup_recs = [norm_libs[lib_id]['records'][a] for a in sup_ids]
            sup_rts = [norm_libs[lib_id]['roots'][r['root_id']] for r in sup_recs]
            req = [str(p).strip() for p in q['required'] if str(p).strip()]
            entry = (q, lib_id, sup_ids, sup_recs, sup_rts, sup_units, req)
            by_fam_lang.setdefault((lib_id, lang), []).append(entry)
            by_lang_pool.setdefault(lang, []).append(entry)

    multi_fam_keys = [k for k, v in sorted(by_fam_lang.items()) if len({a for e in v for a in e[2]}) >= 2]
    usable_langs = [lg for lg, v in sorted(by_lang_pool.items()) if len({a for e in v for a in e[2]}) >= 2]
    fams_by_lang = {lg: [k for k in multi_fam_keys if k[1] == lg] for lg in usable_langs}
    n_other = len(single_items) + len(syn_items)
    target_combo = round(n_other * combo_ratio / (1.0 - combo_ratio)) if usable_langs else 0
    cells = ('combo_joint', 'combo_drop_one', 'combo_single_split', 'combo_neighbor_distractor')

    def _pick_group(c_idx, want_k):
        group = c_idx // len(cells)
        if zh_min_ratio is not None and 'zh' in usable_langs and 'en' in usable_langs:
            lg = 'zh' if math.floor((group + 1) * float(zh_min_ratio)) > math.floor(group * float(zh_min_ratio)) else 'en'
        else:
            lg = usable_langs[group % len(usable_langs)]
        if fams_by_lang[lg]:
            fk = fams_by_lang[lg][(group // len(usable_langs)) % len(fams_by_lang[lg])]
            pools = (by_fam_lang[fk], by_lang_pool[lg])
        else:
            pools = (by_lang_pool[lg],)
        picked, used_aids, m_units = [], set(), []
        for pool in pools:
            if len(picked) >= 2:
                break
            for entry in rng.sample(pool, len(pool)):
                e_aids, e_units = entry[2], entry[5]
                if set(e_aids) & used_aids or len(m_units) + len(e_units) > MAX_ENUM_UNITS:
                    continue
                if picked and not fits_k3('\n\n'.join([*m_units, *e_units]), lg):
                    continue
                picked.append(entry)
                used_aids.update(e_aids)
                m_units.extend(e_units)
                if len(picked) >= want_k or len(m_units) >= MAX_ENUM_UNITS:
                    break
        return lg, picked, m_units

    combo_items = []
    meta_by_text = {text: meta for metas, _, _, texts in comp_libs.values()
                    for text, meta in zip(texts, metas, strict=True)}
    for c_idx in range(target_combo):
        cell = cells[c_idx % 4]
        want_k = 3 if (c_idx % 3 == 2) else 2
        lg, picked, m_units = _pick_group(c_idx, want_k)
        if not picked:
            continue

        if cell == 'combo_joint' and len(picked) >= 2:
            qs_t = [str(e[0]['q']).strip() for e in picked]
            resps_t = [_render_natural_real_response('original', lg, e[3], e[4], e[6]) for e in picked]
            cvals = list(dict.fromkeys(v for e in picked for v in _extract_core_values(e[6])))
            if lg == 'zh':
                prompt = '请依次回答以下问题：' + ' '.join(f'（{i + 1}）{qt}' for i, qt in enumerate(qs_t))
                resp = ' '.join(f'第{i + 1}项：{rt}' for i, rt in enumerate(resps_t))
            else:
                prompt = 'Please answer each of the following questions in turn: ' + ' '.join(f'({i + 1}) {qt}' for i, qt in enumerate(qs_t))
                resp = ' '.join(f'Regarding item {i + 1}: {rt}' for i, rt in enumerate(resps_t))
            units = list(m_units)
            rng.shuffle(units)
        elif cell == 'combo_drop_one' and len(picked) >= 2:
            kept = picked[:-1]
            qs_t = [str(e[0]['q']).strip() for e in picked]
            kept_resps = [_render_natural_real_response('original', lg, e[3], e[4], e[6]) for e in kept]
            miss_txt = '目前没有明确依据，无法确定。' if lg == 'zh' else 'There is no clear basis available for this item, so it cannot be determined.'
            if lg == 'zh':
                prompt = '请依次回答以下问题：' + ' '.join(f'（{i + 1}）{qt}' for i, qt in enumerate(qs_t))
                resp = ' '.join(f'第{i + 1}项：{rt}' for i, rt in enumerate([*kept_resps, miss_txt]))
            else:
                prompt = 'Please answer each of the following questions in turn: ' + ' '.join(f'({i + 1}) {qt}' for i, qt in enumerate(qs_t))
                resp = ' '.join(f'Regarding item {i + 1}: {rt}' for i, rt in enumerate([*kept_resps, miss_txt]))
            cvals = list(dict.fromkeys(v for e in kept for v in _extract_core_values(e[6])))
            units = [u for e in kept for u in e[5]]
            rng.shuffle(units)
        elif cell == 'combo_neighbor_distractor':
            e = picked[0]
            q0, lid0, sids0, srecs0, srts0, sunits0, req0 = e
            cands, _ = same_subject_neighbors(lid0, sids0, srecs0, srts0, lg)
            units = list(sunits0)
            max_units = min(MAX_ENUM_UNITS, len(units) + (2 if (c_idx // 8) % 2 else 1))
            for k in cands:
                if len(units) >= max_units:
                    break
                cand_txt = rendered_cache[k]
                if fits_k3('\n\n'.join([*units, cand_txt]), lg):
                    units.append(cand_txt)
            rng.shuffle(units)
            prompt = str(q0['q']).strip()
            resp = _render_natural_real_response('original', lg, srecs0, srts0, req0)
            cvals = _extract_core_values(req0)
        else:  # combo_single_split (with complete Chinese enumerations & counterfactual number mutations)
            e = picked[0]
            q0, lid0, sids0, srecs0, srts0, sunits0, req0 = e
            cf = (_try_counterfactual_single(q0, srecs0, srts0, sunits0, req0, lg, rng, fits_k3, render, LOCKED)
                  if (c_idx % 8 >= 4) else None)
            if cf is not None:
                srecs0, srts0, req0 = cf
                full_lib = norm_libs[lid0]
                changed_metas, _, indices, texts = _compiler_library({
                    'records': {**full_lib['records'], **{r['id']: r for r in srecs0}},
                    'roots': {**full_lib['roots'], **{r['id']: r for r in srts0}},
                })
                units = [texts[indices[aid]] for aid in sids0]
                meta_by_text.update({texts[indices[aid]]: changed_metas[indices[aid]] for aid in sids0})
            else:
                units = list(sunits0)
            prompt = str(q0['q']).strip()
            resp = _render_natural_real_response('original', lg, srecs0, srts0, req0)
            cvals = _extract_core_values(req0)

        gold_units = sunits0 if cell == 'combo_neighbor_distractor' else units
        gold_metas = [meta_by_text[text] for text in dict.fromkeys(gold_units)]
        gold_omega = resolve_omega_view(gold_metas)
        zone = resolve_request_zone(list(range(len(gold_metas))), gold_metas, gold_omega, query_text=prompt)[1]
        if zone in (2, 3):
            continue  # The combo cells do not provide hedged or unresolved-conflict supervision.
        combo_items.append({
            'id': f'b40-{cell}-{c_idx:05d}', 'source': 'real', 'language': lg, 'regime': cell,
            'combo_cell': cell, 'unit_texts': units, 'prompt': prompt, 'response': resp,
            'gamma': 1.0, 'is_positive': True, 'core_values': cvals,
            'teacher_context': '\n\n'.join(gold_units), 'epistemic_zone': zone,
        })

    proc_items = _build_procedural_bilingual_copy_samples(seed, procedural_copy_count, max_non_direct_ratio)
    if proc_items:
        for item in proc_items:
            for text in (*item['unit_texts'], item['teacher_context'], item['prompt'], item['response']):
                reject_locked(text, item['id'])
        _check_stream_isolation(single_items + combo_items + syn_items + proc_items, eval_stems, eval_hashes)

    if max_samples is not None and (len(single_items) + len(combo_items) + len(syn_items) + len(proc_items)) > int(max_samples):
        cap_m = int(max_samples)
        remaining = cap_m - len(proc_items)
        want_c = min(len(combo_items), round(combo_ratio * remaining))
        want_y = min(len(syn_items), round(syn_ratio * remaining))
        want_s = min(len(single_items), max(1, remaining - want_c - want_y))
        if proc_items:
            missing = remaining - want_s - want_c - want_y
            extra_c = min(missing, len(combo_items) - want_c, int(cap_m * 0.30) - want_c)
            want_c += extra_c
            want_y += min(missing - extra_c, len(syn_items) - want_y)
        rng.shuffle(single_items)
        rng.shuffle(syn_items)
        candidates = [list(single_items), list(combo_items), list(syn_items)]
        by_cell = {}
        for it in combo_items:
            by_cell.setdefault(it['combo_cell'], []).append(it)
        for clist in by_cell.values():
            rng.shuffle(clist)
        neighbors = by_cell.get('combo_neighbor_distractor', [])
        neighbor_groups = {}
        for item in neighbors:
            neighbor_groups.setdefault((item['language'], len(item['unit_texts'])), []).append(item)
        neighbors = []
        while any(neighbor_groups.values()):
            for key in sorted(neighbor_groups):
                if neighbor_groups[key]:
                    neighbors.append(neighbor_groups[key].pop())
        if neighbors:
            by_cell['combo_neighbor_distractor'] = neighbors[::-1]
        picked_c = []
        cell_keys = sorted(by_cell)
        ci = 0
        while len(picked_c) < want_c and any(by_cell.values()):
            ck = cell_keys[ci % len(cell_keys)]
            ci += 1
            if by_cell[ck]:
                picked_c.append(by_cell[ck].pop())
        single_items = single_items[:want_s]
        combo_items = picked_c
        syn_items = syn_items[:want_y]
        if zh_min_ratio is not None or proc_items:
            buckets = [single_items, combo_items, syn_items, proc_items]
            candidates.append(proc_items)
            nd_limit = math.floor(float(max_non_direct_ratio) * cap_m + 1e-9)
            selected = {item['id'] for bucket in buckets for item in bucket}
            nd_count = sum(_is_non_direct_sample(item) for bucket in buckets for item in bucket)
            neg_floor = min(80, nd_limit // 4)
            neg_kept = sum(not item['is_positive'] and not item.get('pair_group')
                           for bucket in buckets for item in bucket)
            for trim_mode in ('excess_neg', 'other_pos_nd', 'any_nd'):
                for bucket, pool in zip(buckets, candidates):
                    for i, item in enumerate(bucket):
                        if nd_count <= nd_limit:
                            break
                        if item.get('pair_group') or not _is_non_direct_sample(item):
                            continue
                        if trim_mode == 'excess_neg' and (item['is_positive'] or neg_kept <= neg_floor):
                            continue
                        if trim_mode == 'other_pos_nd' and (not item['is_positive'] or item['regime'] == 'low_weight_hedged'):
                            continue
                        replacement = next((x for x in pool if x['id'] not in selected and not _is_non_direct_sample(x)
                                            and (item['language'] != 'zh' or x['language'] == 'zh')), None)
                        if replacement is not None:
                            selected.remove(item['id'])
                            selected.add(replacement['id'])
                            bucket[i] = replacement
                            nd_count -= 1
                            if not item['is_positive']:
                                neg_kept -= 1
            zh_count = sum(item['language'] == 'zh' for bucket in buckets for item in bucket)
            zh_target = round(float(zh_min_ratio) * cap_m) if zh_min_ratio is not None else 0
            for allow_pos_nd in (False, True):
                for bucket, pool in zip(buckets, candidates):
                    for i, item in enumerate(bucket):
                        if zh_count >= zh_target:
                            break
                        if not allow_pos_nd and item['is_positive'] and _is_non_direct_sample(item):
                            continue
                        if not item.get('pair_group') and item['language'] != 'zh':
                            replacement = next((x for x in pool if x['id'] not in selected and x['language'] == 'zh'
                                                and nd_count - _is_non_direct_sample(item) + _is_non_direct_sample(x) <= nd_limit), None)
                            if replacement is not None:
                                selected.remove(item['id'])
                                selected.add(replacement['id'])
                                bucket[i] = replacement
                                nd_count += _is_non_direct_sample(replacement) - _is_non_direct_sample(item)
                                zh_count += 1
            if nd_count > nd_limit or zh_count < zh_target:
                raise ValueError('可用样本不足以满足中文比例和非直答比例')

    stream = single_items + combo_items + syn_items + proc_items
    neg_z2_regimes = frozenset({'unknown_attr', 'drop_support', 'hard_unknown'})
    # 按保留后的分母限制非直答和四联组合占比。
    nd_ratio = float(max_non_direct_ratio)
    while True:
        n_before = len(stream)
        nd_indices = [i for i, it in enumerate(stream) if _is_non_direct_sample(it)]
        n_direct = len(stream) - len(nd_indices)
        max_allowed_nd = math.floor(nd_ratio * n_direct / (1.0 - nd_ratio) + 1e-9)
        neg_floor = min(80, max_allowed_nd // 4)
        real_neg_by_lang = {'zh': [], 'en': [], 'other': []}
        for i in nd_indices:
            it = stream[i]
            if not it['is_positive'] and not it['id'].startswith('b44-proc_'):
                lg_key = it['language'] if it['language'] in ('zh', 'en') else 'other'
                real_neg_by_lang[lg_key].append(i)
        for bucket in real_neg_by_lang.values():
            bucket.sort(key=lambda i: stream[i]['regime'] not in neg_z2_regimes)
        protected_negs = set()
        while len(protected_negs) < neg_floor and any(real_neg_by_lang.values()):
            for lg_key in ('zh', 'en', 'other'):
                if real_neg_by_lang[lg_key] and len(protected_negs) < neg_floor:
                    protected_negs.add(real_neg_by_lang[lg_key].pop(0))
        nd_indices.sort(key=lambda i: (
            0 if i in protected_negs else 1,
            stream[i]['regime'] != 'low_weight_hedged',
            not stream[i]['id'].startswith('b44-proc_'),
            stream[i]['regime'] not in positive_nd, not stream[i]['is_positive']))
        if len(nd_indices) > max_allowed_nd:
            drop_set = set(nd_indices[max_allowed_nd:])
            stream = [it for i, it in enumerate(stream) if i not in drop_set]
        combo_indices = [i for i, it in enumerate(stream) if it.get('combo_cell')]
        n_non_combo = len(stream) - len(combo_indices)
        max_allowed_combo = (30 * n_non_combo) // 70
        if len(combo_indices) > max_allowed_combo:
            drop_combo = set(combo_indices[max_allowed_combo:])
            stream = [it for i, it in enumerate(stream) if i not in drop_combo]
        if len(stream) == n_before:
            break
    neg_z2_seen = Counter()
    for it in stream:
        if not it['is_positive'] and it['regime'] in neg_z2_regimes:
            key = (it['regime'], it['language'])
            if neg_z2_seen[key] % 5 in (1, 3):
                it['epistemic_zone'] = 2
            neg_z2_seen[key] += 1
    if max_samples is not None and zh_min_ratio is not None:
        if sum(it['language'] == 'zh' for it in stream) < round(float(zh_min_ratio) * int(max_samples)):
            raise ValueError('可用样本不足以满足中文比例')
    elif proc_items and zh_min_ratio is not None:
        if sum(it['language'] == 'zh' for it in stream) < round(float(zh_min_ratio) * len(stream)):
            raise ValueError('可用样本不足以满足中文比例')

    stream = _shuffle_preserving_pairs(stream, rng)
    _check_stream_isolation(stream, eval_stems, eval_hashes)
    return stream


def _samples_digest(samples) -> str:
    rows = []
    for s in samples:
        row = (str(s.get('id') or ''), [str(u) for u in (s.get('unit_texts') or ())],
               str(s.get('teacher_context') or ''), str(s.get('prompt') or ''),
               str(s.get('response') or ''), bool(s.get('is_positive', True)),
               s.get('regime'), s.get('core_values'), s.get('epistemic_zone'))
        # Keep the digest of legacy streams stable for persisted Phase 0 caches.
        if 'slot_weights' in s or 'allow_kl' in s:
            row += (s.get('slot_weights'), bool(s.get('allow_kl', True)), s.get('language'))
        rows.append(row)
    return sha256(json.dumps(rows, ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()


def _phase0_spec_digest(*, base_name, system_base, topk_teacher, kl_temp, skip_tap_hiddens,
                        merge_mode, gamma_spec, numeric_token_boost, pins) -> str:
    spec = dict(base_name=base_name, system_base=system_base, topk_teacher=topk_teacher,
                kl_temp=float(kl_temp), skip_tap_hiddens=skip_tap_hiddens, merge_mode=merge_mode,
                numeric_token_boost=float(numeric_token_boost), pins=pins, teacher_verification=2)
    if gamma_spec != _DEFAULT_GAMMA_SPEC:
        spec['gamma_spec'] = gamma_spec
    return sha256(json.dumps(spec, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()


def merge_weighted_unit_deltas(unit_deltas, *, mode, gamma_spec, slot_weights=None):
    """按槽峰值权重缩放 B，保持 A 和共享偏置的原尺度。"""
    from slot import units as slot_units

    if slot_weights is not None:
        if (not isinstance(slot_weights, (list, tuple)) or len(slot_weights) != len(unit_deltas)
                or not slot_weights or any(isinstance(w, bool) or not isinstance(w, (int, float))
                                           or not math.isfinite(w) or w < 0 for w in slot_weights)):
            raise ValueError('slot_weights 须与槽等长且为非负有限数')
        peak = max(slot_weights)
        if peak == 0:
            raise ValueError('slot_weights 至少有一个正权重')
        scaled_deltas = []
        for (lora, bias), w in zip(unit_deltas, slot_weights, strict=True):
            if w != peak:
                gain = math.sqrt(w / peak)
                lora = {k: (a, b * gain) for k, (a, b) in lora.items()}
            scaled_deltas.append((lora, bias))
        unit_deltas = scaled_deltas
    return slot_units.merge_unit_deltas(unit_deltas, mode=mode, gamma_spec=gamma_spec)


def _response_token_ids(tokenizer, base_name, system_base, sample):
    from slot import d2l_run

    response = str(sample.get('response') or '')
    if not response.strip():
        raise ValueError(f"{sample.get('id')}: 空监督掩码")
    prompt_ids = d2l_run._chat_prompt(tokenizer, base_name, system_base, str(sample['prompt']))
    resp_ids = tokenizer.encode(response, add_special_tokens=False)
    if not prompt_ids or not resp_ids:
        raise ValueError(f"{sample.get('id')}: 空监督掩码")
    eos_id = getattr(tokenizer, 'eos_token_id', None)
    if eos_id is not None and resp_ids[-1] != eos_id:
        resp_ids = [*resp_ids, int(eos_id)]
    return prompt_ids, resp_ids


def _infer_addon_kwargs(d2l_model, base_lm, override=None):
    hyper = d2l_model.hypernet
    m = base_lm
    while hasattr(m, 'model'):
        m = m.model
    layer0 = m.layers[int(hyper.layer_indices[0])] if hasattr(m, 'layers') and len(m.layers) else None
    kw = {
        'n_layers': len(hyper.layer_indices),
        'd_latent': int(getattr(getattr(hyper, 'config', None), 'latent_size', 512)),
        'hidden_size': int(getattr(getattr(layer0, 'mlp', None), 'down_proj', None).out_features if layer0 is not None else getattr(base_lm.config, 'hidden_size', 2560)),
        'intermediate_size': int(getattr(getattr(layer0, 'mlp', None), 'down_proj', None).in_features if layer0 is not None else 9728),
        'o_in_size': int(getattr(getattr(layer0, 'self_attn', None), 'o_proj', None).in_features if layer0 is not None else 4096),
    }
    if override:
        kw.update({k: int(v) for k, v in override.items() if k != 'spec'})
    return kw


def _check_core_values_hit(resp_logits, tgt_ids, tokenizer, core_values, regime='') -> int:
    import torch.nn.functional as F

    pred = tokenizer.decode(resp_logits.argmax(dim=-1).tolist(), skip_special_tokens=True)
    cvals = [str(v).strip() for v in (core_values or ()) if str(v).strip()]
    for value in cvals:
        # A numeric substring such as 15 in 115 is not a value match.
        left = r'(?<![\d.])' if value[0].isdigit() else ''
        right = r'(?!\d|\.\d)' if value[-1].isdigit() else ''
        pattern = r'\s*'.join(map(re.escape, value.split()))
        flags = 0 if value[0].isdigit() else re.IGNORECASE
        if not re.search(left + pattern + right, pred, flags):
            return 0
    mode = str(regime).removeprefix('proc_')
    if mode.startswith('low_weight_hedged'):
        markers = ('可能', '候选', '暂定', '待核实', '尚未确认', '低',
                   'may', 'tentative', 'possibly', 'preliminary', 'unconfirmed', 'verif', 'low')
    elif mode == 'unresolved':
        markers = ('不一致', '冲突', '待核实', '分别', 'inconsistent', 'conflict', 'disagree', 'both', 'vs')
    else:
        markers = ()
    modal_text = re.sub('不低于|最低|下限', '', pred.lower())
    if markers and not any(
        re.search(r'(?<![a-z])' + marker + (r'(?![a-z])' if marker != 'verif' else ''), modal_text)
        if marker.isascii() else marker in modal_text for marker in markers
    ):
        return 0
    if cvals:
        return 1
    return int(float(F.cross_entropy(resp_logits, tgt_ids).item()) < 0.8)


def _teacher_verified_logits(base_lm, tokenizer, base_name, system_base, sample, resp_ids, device):
    import torch
    from slot import d2l_run

    t_ctx = str(sample.get('teacher_context') or '\n\n'.join(sample.get('unit_texts') or ()))
    t_sys = f'{system_base}\n\n{t_ctx}' if system_base else t_ctx
    t_prompt = d2l_run._chat_prompt(tokenizer, base_name, t_sys, sample['prompt'])
    p_len, r_len = len(t_prompt), len(resp_ids)
    full_t = torch.tensor([t_prompt + resp_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = base_lm(input_ids=full_t, attention_mask=torch.ones_like(full_t), use_cache=False).logits
        t_resp = logits[0, p_len - 1:p_len + r_len - 1, :].float()
        tgt = full_t[0, p_len:p_len + r_len]
    regime = sample.get('regime', '')
    if sample.get('epistemic_zone') == 2:
        regime = 'low_weight_hedged'
    m_i = _check_core_values_hit(t_resp, tgt, tokenizer, sample.get('core_values'), regime)
    return t_resp, m_i


def _topk_sparse_dist(logits, temp, topk):
    import torch
    import torch.nn.functional as F

    log_p = F.log_softmax(logits.float() / float(temp), dim=-1)
    k_eff = min(int(topk), int(log_p.shape[-1]))
    top_lp, top_idx = torch.topk(log_p, k=k_eff, dim=-1)
    tail_prob = (1.0 - top_lp.exp().sum(dim=-1)).clamp(min=0.0, max=1.0)
    return top_idx.detach().clone(), top_lp.detach().clone(), tail_prob.detach().clone()


def _sparse_kl_per_token(student_logits, top_idx, top_lp, tail_prob, temp):
    import torch
    import torch.nn.functional as F

    log_p_s = F.log_softmax(student_logits.float() / float(temp), dim=-1)
    dev = log_p_s.device
    idx = top_idx.to(device=dev, dtype=torch.long)
    t_lp = top_lp.to(device=dev, dtype=torch.float32)
    t_p = t_lp.exp()
    s_lp = log_p_s.gather(-1, idx)
    kl_top = (t_p * (t_lp - s_lp)).sum(dim=-1)
    t_tail = tail_prob.to(device=dev, dtype=torch.float32)
    s_tail = (1.0 - s_lp.exp().sum(dim=-1)).clamp_min(1e-7)
    kl_tail = torch.where(t_tail > 1e-7, t_tail * (t_tail.clamp_min(1e-7).log() - s_tail.log()), torch.zeros_like(t_tail))
    return (kl_top + kl_tail).clamp_min(0.0)


def _cross_unit_common_mode_penalty(unit_addon_loras, *, deadzone=None):
    import torch
    import torch.nn.functional as F

    n_units = len(unit_addon_loras)
    if n_units < 2:
        return None
    mod_keys = list(unit_addon_loras[0])
    if not mod_keys:
        return None
    dev = unit_addon_loras[0][mod_keys[0]][0].device
    off_mask = ~torch.eye(n_units, dtype=torch.bool, device=dev)
    penalties, orth_penalties = [], []
    for mk in mod_keys:
        # <ΔW_i, ΔW_j>_F = Σ (A_i A_jᵀ) ⊙ (B_i B_jᵀ)；各单元秩可不同（多块单元秩 = 块数 × r），沿秩维拼接后按单元分段求和。
        a_cat = torch.cat([u[mk][0].float() for u in unit_addon_loras], dim=0)
        b_cat = torch.cat([u[mk][1].float() for u in unit_addon_loras], dim=0)
        ranks = torch.tensor([u[mk][0].shape[0] for u in unit_addon_loras], device=dev)
        seg = (torch.arange(n_units, device=dev).repeat_interleave(ranks)[None, :] == torch.arange(n_units, device=dev)[:, None]).float()
        inner = seg @ ((a_cat @ a_cat.T) * (b_cat @ b_cat.T)) @ seg.T
        diag = inner.diagonal().clamp_min(0.0)
        cm_ratio = inner[off_mask].sum() / (float(n_units) * diag.sum() + 1e-12)
        penalties.append(F.relu(cm_ratio).square())
        if deadzone is not None:
            norms = torch.sqrt(diag + 1e-12)
            cos = inner / (norms[:, None] * norms[None, :])
            orth_penalties.append(F.relu(cos[off_mask].abs() - float(deadzone)).square().mean())
    cm = torch.stack(penalties).mean()
    return (cm, torch.stack(orth_penalties).mean()) if deadzone is not None else cm


def _cross_unit_frob_cos_deadzone(unit_addon_loras, deadzone=0.15):
    result = _cross_unit_common_mode_penalty(unit_addon_loras, deadzone=deadzone)
    return result[1] if result is not None else None


@dataclass
class Phase0Cache:
    """Phase 0 显存/离线预提缓存：唯一单元 S-h0 潜码、底座 tap 隐藏态与同底座稀疏教师分布。"""

    unit_s0_latents: dict
    unit_tap_hiddens: dict
    teacher_topk: list  # 禁止 KL 的样本仅保存词元与零计数。
    tap_layers: tuple
    kl_temp: float = 2.0
    meta: dict = field(default_factory=dict)


def build_phase0_cache(samples, d2l_model, base_lm, tokenizer, cfg):
    """在 torch.no_grad() 下预提唯一单元 S-h0 潜码、底座 tap 隐藏态、T4/Base 增益权重及英文 S-h0 保持分布。"""
    import torch
    import torch.nn.functional as F
    from slot import d2l_run, units as slot_units

    if not samples:
        raise ValueError('samples 不能为空')
    conf = dict(cfg or {})
    strict_sealed_stems = bool(conf.get('strict_sealed_stems', False))
    eval_stems, eval_hashes = _resolve_eval_isolation(
        eval_stems=conf.get('eval_stems'), eval_stem_hashes=conf.get('eval_stem_hashes'),
        strict_sealed_stems=strict_sealed_stems,
    )
    _check_stream_isolation(samples, eval_stems, eval_hashes)
    samples_sha = _samples_digest(samples)
    merge_mode = str(conf.get('merge_mode', 'sum'))
    gamma_spec = float(conf.get('gamma_spec', _DEFAULT_GAMMA_SPEC))
    slot_units.merge_unit_deltas([], mode=merge_mode, gamma_spec=gamma_spec)
    numeric_token_boost = float(conf.get('numeric_token_boost', 1.0))
    if not numeric_token_boost >= 1.0 or not math.isfinite(numeric_token_boost):
        raise ValueError('numeric_token_boost 须为有限数且 ≥ 1.0')

    lm = d2l_run._unwrap_causal_lm(base_lm)
    n_layers = len(slot_units._base_layers(lm))
    if conf.get('tap_layers') is not None:
        tap_layers = tuple(int(l) for l in conf['tap_layers'])
        if not tap_layers or any(l < 0 or l >= n_layers for l in tap_layers):
            raise ValueError(f'tap_layers 越界：tap_layers={tap_layers}, n_layers={n_layers}')
    else:
        tap_layers = default_tap_layers(n_layers)

    topk_teacher = int(conf.get('topk_teacher', 64))
    kl_temp = float(conf.get('kl_temp', 2.0))
    if topk_teacher < 1 or kl_temp <= 0.0:
        raise ValueError(f'topk_teacher 或 kl_temp 无效：{topk_teacher}, {kl_temp}')
    max_tap_len = int(conf.get('max_tap_len', 1024))
    skip_tap_hiddens = bool(conf.get('skip_tap_hiddens', False))
    system_base = str(conf.get('system_base', ''))
    base_name = str(conf.get('base_name', BASE_MODEL_NAME))
    pins = dict(conf.get('pins') or {'max_chunk_len': 512, 'min_chunk_len': 25})
    device = next(lm.parameters()).device
    cache_dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32

    unique_units = []
    seen_u = set()
    for s in samples:
        for u in s['unit_texts']:
            if u not in seen_u:
                seen_u.add(u)
                unique_units.append(u)

    s0_compiler = d2l_run.D2LCompiler(d2l_model, tokenizer, mode='full_hypernet', base_name=base_name, pins=pins)
    slot_units.apply_merged_lora(lm, {}, None)
    unit_s0_latents, unit_tap_hiddens = {}, {}
    with torch.no_grad():
        for u in unique_units:
            emb = s0_compiler.encode_latent(u, requires_grad=False)
            if emb.dim() == 5 and emb.shape[0] == 1 and emb.shape[2] == 1:
                emb = emb[0, :, 0]
            elif emb.dim() == 5 and emb.shape[2] == 1:
                emb = emb[:, :, 0]
            unit_s0_latents[u] = emb.detach().to(device='cpu', dtype=cache_dtype).clone()
            if not skip_tap_hiddens:
                taps = d2l_run.extract_tap_hiddens(lm, tokenizer, u, tap_layers, max_len=max_tap_len)
                unit_tap_hiddens[u] = taps.detach().to(device='cpu', dtype=cache_dtype).clone()

        if bool(conf.get('unload_ctx_encoder', False)) and hasattr(d2l_model, 'ctx_encoder'):
            ce = d2l_model.ctx_encoder
            if ce is not None and ce is not lm and getattr(ce, 'base_model', None) is not lm:
                d2l_model.ctx_encoder = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        teacher_topk = []
        kl_verified_cnt = s0_anchor_cnt = 0
        vocab_size = None

        for sample in samples:
            prompt_ids, resp_ids = _response_token_ids(tokenizer, base_name, system_base, sample)
            tokens = {'prompt_ids': list(prompt_ids), 'resp_ids': list(resp_ids)}
            if not bool(sample.get('allow_kl', True)):
                teacher_topk.append(dict(tokens, m_i=0, a_i=0))
                continue
            p_len, r_len = len(prompt_ids), len(resp_ids)
            full_t = torch.tensor([prompt_ids + resp_ids], dtype=torch.long, device=device)
            tgt = full_t[0, p_len:p_len + r_len]

            is_pos = bool(sample.get('is_positive', True)) and sample.get('regime') != 'drop_support'
            if is_pos:
                b_logits = lm(input_ids=full_t, attention_mask=torch.ones_like(full_t), use_cache=False).logits
                b_resp = b_logits[0, p_len - 1:p_len + r_len - 1, :].float()
                vocab_size = int(b_resp.shape[-1])
                lp_base_y = F.log_softmax(b_resp, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                base_idx, base_lp, base_tail = (t.cpu() for t in _topk_sparse_dist(b_resp, kl_temp, topk_teacher))

                t_resp, m_i = _teacher_verified_logits(lm, tokenizer, base_name, system_base, sample, resp_ids, device)
                kl_verified_cnt += m_i
                lp_t4_y = F.log_softmax(t_resp, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                raw_w = 1.0 + 0.5 * (lp_t4_y - lp_base_y).clamp(0.0, 4.0)
                if numeric_token_boost > 1.0:
                    unit_pattern = r'[A-Za-z/·°Ωμµ℃]|不超过|不低于|不少于|不高于|至少|至多|以下|以上|字节|脉冲|条目|根|股|圈|次|段|项'
                    pre_comp_pattern = r'不得|粗于|细于|不超过|不低于|不少于|不高于|不大于|不小于|至少|至多|高于|低于|大于|小于|严禁'
                    pieces = [tokenizer.decode([int(token)], skip_special_tokens=True) for token in resp_ids]
                    has_digit = [bool(re.search(r'[0-9%×]', p)) for p in pieces]
                    remaining = 0
                    for idx, piece in enumerate(pieces):
                        if has_digit[idx]:
                            remaining = 3
                        elif remaining and re.search(unit_pattern, piece):
                            remaining -= 1
                        elif any(has_digit[j] for j in range(idx + 1, min(len(pieces), idx + 4))) and re.search(pre_comp_pattern, piece):
                            pass
                        else:
                            remaining = 0
                            continue
                        raw_w[idx] *= numeric_token_boost
                gain_w = (raw_w / raw_w.mean().clamp_min(1e-6)).detach().cpu().clone()
                top_idx, top_lp, tail_prob = (t.cpu() for t in _topk_sparse_dist(t_resp, kl_temp, topk_teacher))

                a_i, s0_idx, s0_lp, s0_tail = 0, None, None, None
                if sample.get('language') == 'en':
                    u_deltas = [s0_compiler.decode_latent(unit_s0_latents[u], requires_grad=False) for u in sample['unit_texts']]
                    m_lora, m_bias = merge_weighted_unit_deltas(
                        u_deltas, mode=merge_mode, gamma_spec=gamma_spec, slot_weights=sample.get('slot_weights'),
                    )
                    try:
                        slot_units.apply_merged_lora(lm, m_lora, m_bias)
                        s0_logits = lm(input_ids=full_t, attention_mask=torch.ones_like(full_t), use_cache=False).logits
                        s0_resp = s0_logits[0, p_len - 1:p_len + r_len - 1, :].float()
                    finally:
                        slot_units.apply_merged_lora(lm, {}, None)
                    a_i = _check_core_values_hit(s0_resp, tgt, tokenizer, sample.get('core_values'), sample.get('regime', ''))
                    if a_i == 1:
                        s0_anchor_cnt += 1
                        s0_idx, s0_lp, s0_tail = (t.cpu() for t in _topk_sparse_dist(s0_resp, kl_temp, topk_teacher))
            else:
                if vocab_size is None:
                    vocab_size = int(getattr(getattr(lm, 'config', None), 'vocab_size', topk_teacher))
                k_eff = min(topk_teacher, vocab_size)
                m_i, a_i = 0, 0
                gain_w = torch.ones(r_len, dtype=torch.float32)
                top_idx = torch.zeros((r_len, k_eff), dtype=torch.long)
                top_lp = torch.zeros((r_len, k_eff), dtype=torch.float32)
                tail_prob = torch.zeros(r_len, dtype=torch.float32)
                s0_idx = s0_lp = s0_tail = None
                base_idx = base_lp = base_tail = None

            teacher_topk.append({
                'm_i': int(m_i), 'a_i': int(a_i),
                'top_idx': top_idx, 'top_lp': top_lp, 'tail_prob': tail_prob, 'gain_w': gain_w,
                's0_top_idx': s0_idx, 's0_top_lp': s0_lp, 's0_tail_prob': s0_tail,
                'base_top_idx': base_idx, 'base_top_lp': base_lp, 'base_tail_prob': base_tail,
                **tokens,
            })

    return Phase0Cache(
        unit_s0_latents=unit_s0_latents,
        unit_tap_hiddens=unit_tap_hiddens,
        teacher_topk=teacher_topk,
        tap_layers=tap_layers,
        kl_temp=kl_temp,
        meta={
            'n_unique_units': len(unique_units), 'n_samples': len(samples),
            'kl_verified_count': kl_verified_cnt, 's0_anchor_count': s0_anchor_cnt,
            'topk_teacher': topk_teacher, 'dtype': str(cache_dtype), 'skip_tap_hiddens': skip_tap_hiddens,
            'samples_sha256': samples_sha,
            'phase0_spec_sha256': _phase0_spec_digest(
                base_name=base_name, system_base=system_base, topk_teacher=topk_teacher,
                kl_temp=kl_temp, skip_tap_hiddens=skip_tap_hiddens, merge_mode=merge_mode, gamma_spec=gamma_spec,
                numeric_token_boost=numeric_token_boost, pins=pins,
            ),
            'merge_mode': merge_mode, 'gamma_spec': gamma_spec, 'numeric_token_boost': numeric_token_boost,
            'strict_sealed_stems': strict_sealed_stems,
            'stream_sha256': _file_sha256(conf['stream_path']) if conf.get('stream_path') and Path(conf['stream_path']).is_file() else '',
        },
    )


def save_phase0_cache(cache, path):
    """将 Phase0Cache 保存为纯张量 + 内置类型文件（兼容 weights_only=True 读取）。"""
    import torch

    def _cpu(v):
        return v.detach().cpu().clone() if torch.is_tensor(v) else v

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'format_version': 1,
        'tap_layers': [int(l) for l in cache.tap_layers],
        'kl_temp': float(cache.kl_temp),
        'meta': dict(cache.meta),
        'unit_s0_latents': {k: _cpu(v) for k, v in cache.unit_s0_latents.items()},
        'unit_tap_hiddens': {k: _cpu(v) for k, v in cache.unit_tap_hiddens.items()},
        'teacher_topk': [{k: _cpu(v) for k, v in row.items()} for row in cache.teacher_topk],
    }
    torch.save(payload, p)
    return p


def load_phase0_cache(path, map_location='cpu'):
    """加载 Phase0Cache，所有张量转普通非 inference 张量以保证下游可微。"""
    import torch

    p = Path(path)
    if not p.is_file():
        raise ValueError(f'Phase0Cache 文件不存在：{p}')
    obj = torch.load(str(p), map_location=map_location, weights_only=True)
    if not isinstance(obj, dict) or obj.get('format_version') != 1:
        raise ValueError(f"Phase0Cache 格式版本无效：{obj.get('format_version') if isinstance(obj, dict) else type(obj).__name__}")

    def _normal(v):
        return v.detach().clone() if torch.is_tensor(v) else v

    return Phase0Cache(
        unit_s0_latents={k: _normal(v) for k, v in obj['unit_s0_latents'].items()},
        unit_tap_hiddens={k: _normal(v) for k, v in obj['unit_tap_hiddens'].items()},
        teacher_topk=[{k: _normal(v) for k, v in row.items()} for row in obj['teacher_topk']],
        tap_layers=tuple(int(l) for l in obj['tap_layers']),
        kl_temp=float(obj.get('kl_temp', 2.0)),
        meta=dict(obj.get('meta') or {}),
    )


def _save_controlled_checkpoint(ckpt_dir, mode, d2l_model, addon, addon_spec, base_name, base_sha, ckpt_path, *, merge_mode, provenance=None, step=None, pins=None, epistemic_basis=None, base_coadapt=None):
    import torch

    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    weights_path = ckpt_dir / 'weights.pt'
    if mode == 'full_hypernet':
        if hasattr(d2l_model, 'hypernet_config'):
            sd = d2l_model.state_dict()
            sd['base_model_name_or_path'] = base_name
            if getattr(sd.get('ctx_encoder_args'), 'ctx_encoder_model_name_or_path', None):
                sd['ctx_encoder_args'] = deepcopy(sd['ctx_encoder_args'])
                sd['ctx_encoder_args'].ctx_encoder_model_name_or_path = base_name
            torch.save(sd, weights_path)
        else:
            torch.save({'hypernet_state_dict': {k: v.detach().cpu() for k, v in d2l_model.hypernet.state_dict().items()}}, weights_path)
        target_modules = list(getattr(d2l_model.hypernet, 'target_modules', None) or ['down_proj'])
        manifest = {
            'format_version': 1, 'mode': mode, 'base_checkpoint_sha256': base_sha,
            'base_checkpoint_path': str(ckpt_path or ''), 'addon_spec': addon_spec,
            'target_modules': target_modules, 'weights_relpath': 'weights.pt',
        }
    elif mode == 'frozen_plus_addon':
        torch.save({'addon_state_dict': {k: v.detach().cpu() for k, v in addon.state_dict().items()}, 'addon_kwargs': addon.init_kwargs}, weights_path)
        target_modules = ['down_proj'] if addon_spec == 'down_r4' else ['down_proj', *addon.target_modules]
        manifest = {
            'format_version': 1, 'mode': mode, 'base_checkpoint_sha256': base_sha,
            'base_checkpoint_path': str(ckpt_path or ''), 'addon_spec': addon_spec,
            'target_modules': target_modules, 'weights_relpath': 'weights.pt',
        }
    else:  # bilingual_resampler
        torch.save({'addon_state_dict': {k: v.detach().cpu() for k, v in addon.state_dict().items()}, 'addon_kwargs': addon.init_kwargs}, weights_path)
        target_modules = list(dict.fromkeys(['down_proj', *addon.target_modules]))
        manifest = {
            'format_version': 2, 'mode': mode, 'resampler_spec': addon_spec, 'addon_spec': addon_spec,
            'tap_layers': list(addon.tap_layers), 'base_checkpoint_sha256': base_sha,
            'base_checkpoint_path': str(ckpt_path or ''), 'target_modules': target_modules,
            'weights_relpath': 'weights.pt',
        }
    if provenance is not None:
        manifest.update(provenance)
    manifest['merge_mode'] = merge_mode
    if pins is not None:
        manifest['pins'] = dict(pins)
    if step is not None:
        manifest['step'] = int(step)
    if epistemic_basis is not None:
        ep_path = ckpt_dir / 'epistemic_basis.pt'
        torch.save({'state_dict': {k: v.detach().cpu() for k, v in epistemic_basis.state_dict().items()},
                    'init_kwargs': epistemic_basis.init_kwargs}, ep_path)
        manifest.update(epistemic_file=ep_path.name, epistemic_sha256=_file_sha256(ep_path))
    if base_coadapt is not None:
        bc_path = ckpt_dir / 'base_coadapt.pt'
        torch.save({'state_dict': {k: v.detach().cpu() for k, v in base_coadapt.state_dict().items()},
                    'init_kwargs': base_coadapt.init_kwargs}, bc_path)
        manifest.update(base_coadapt_file=bc_path.name, base_coadapt_sha256=_file_sha256(bc_path))
    (ckpt_dir / 'compiler_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return ckpt_dir


def _lr_multiplier(step, max_steps, warmup_steps, min_lr_ratio=0.1):
    if step < warmup_steps:
        return (step + 1) / float(warmup_steps)
    prog = min(1.0, (step - warmup_steps) / float(max(1, max_steps - warmup_steps)))
    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


def _build_unit_span_masks(samples, tokenizer):
    import torch
    needles_by_u = {}
    for s in samples:
        if bool(s.get('is_positive', True)) and s.get('regime') not in ('drop_support', 'preservation'):
            for u in (s.get('unit_texts') or ()):
                needles_by_u.setdefault(u, set()).update(v for raw in (s.get('core_values') or ()) if (v := str(raw).strip()))
    def _mask_for(u, u_ids, seq_len):
        b_mask, c_mask = torch.zeros(seq_len), torch.zeros(seq_len)
        if seq_len < 1 or not (needles := needles_by_u.get(u)):
            return b_mask, c_mask
        try:
            offsets = list(tokenizer(u, add_special_tokens=False, return_offsets_mapping=True)['offset_mapping'])[:seq_len]
        except Exception:
            offsets = None
        for needle in needles:
            matched, pos = False, 0
            while offsets and (c0 := u.find(needle, pos)) >= 0:
                if tis := [ti for ti, (a, b) in enumerate(offsets) if b > a and b > c0 and a < c0 + len(needle)]:
                    matched, b_mask[tis[0]], c_mask[tis[:-1]] = True, 1.0, 1.0
                pos = c0 + len(needle)
            for cand in (() if matched else (needle, ' ' + needle)):
                sub = [int(t) for t in tokenizer.encode(cand, add_special_tokens=False)]
                u_sub = [int(t) for t in u_ids[:seq_len]]
                for i in (hits := [i for i in range(len(u_sub) - len(sub) + 1) if sub and u_sub[i:i + len(sub)] == sub]):
                    b_mask[i], c_mask[i:i + len(sub) - 1] = 1.0, 1.0
                if hits and cand == needle:
                    break
        return b_mask, c_mask
    return _mask_for


def _enum_set_loss(logits_1d, u_ids):
    import torch, torch.nn.functional as F
    u_t = torch.tensor(u_ids, dtype=torch.long, device=logits_1d.device)
    u_mask = torch.zeros(logits_1d.shape[-1], dtype=torch.bool, device=logits_1d.device).scatter_(0, u_t, True)
    return F.softplus(logits_1d.masked_fill(u_mask, float('-inf')).logsumexp(dim=-1) - logits_1d[u_t]).mean()


def _build_enum_item_starts(samples, cache, tokenizer):
    out = {}
    for s_idx, (s, c_row) in enumerate(zip(samples, cache.teacher_topk)) if cache is not None else ():
        vals, r_ids = [v for raw in (s.get('core_values') or ()) if (v := str(raw).strip())], [int(t) for t in (c_row.get('resp_ids') or ())]
        if str(s.get('regime') or '').removeprefix('proc_') not in ('enumeration', 'umbrella_enum') or not bool(s.get('is_positive', True)) or not (s.get('unit_texts') or ()) or len(vals) < 2 or not r_ids:
            continue
        found, cursor = [], 0
        for v in vals:
            s0, s1 = [int(t) for t in tokenizer.encode(v, add_special_tokens=False)], [int(t) for t in tokenizer.encode(' ' + v, add_special_tokens=False)]
            cands = [sub for sub in (s0, () if len(s1) == len(s0) + 1 and s1[1:] == s0 else s1) if sub]
            if hit := next(((j, j + len(sub)) for j in range(cursor, len(r_ids)) for sub in cands if r_ids[j:j + len(sub)] == sub), None):
                found.append((hit[0], v))
                cursor = hit[1]
        entries = []
        for m, (j_m, _) in enumerate(found[:-1]):
            try:
                lead_sp = str(tokenizer.decode([r_ids[j_m]])).startswith(' ')
            except Exception:
                lead_sp = False
            if len(u_ids := list(dict.fromkeys([r_ids[j_m], *(int(t[0]) for _, vk in found[m:] if (t := tokenizer.encode((' ' + vk) if lead_sp else vk, add_special_tokens=False)))]))) >= 2:
                entries.append((j_m, tuple(u_ids)))
        if entries:
            out[s_idx] = entries
    return out


def run_controlled_d2l_train(cfg, *, d2l_model=None, tokenizer=None, phase0_cache=None):
    """受控非打包训练循环：支持 full_hypernet、frozen_plus_addon 与 bilingual_resampler（Phase 0 缓存＋批量调制）。"""
    import torch
    import torch.nn.functional as F
    from slot import d2l_run, units as slot_units

    conf = json.loads(Path(cfg).read_text(encoding='utf-8')) if isinstance(cfg, (str, Path)) else dict(cfg)
    mode = conf.get('mode')
    if mode not in ('full_hypernet', 'frozen_plus_addon', 'bilingual_resampler'):
        raise ValueError(f'未知训练模式：{mode}')
    addon_spec = conf.get('addon_spec')
    if mode == 'full_hypernet' and addon_spec is not None:
        raise ValueError(f'full_hypernet 模式不应指定 addon_spec：{addon_spec}')
    if mode == 'frozen_plus_addon':
        _validate_addon_spec(addon_spec)
    elif mode == 'bilingual_resampler':
        if (resampler_spec := conf.get('resampler_spec')) is not None:
            if addon_spec is not None and addon_spec != resampler_spec:
                raise ValueError('addon_spec 与 resampler_spec 不符')
            addon_spec = resampler_spec
        _validate_resampler_spec(addon_spec)

    merge_mode = str(conf.get('merge_mode', 'sum'))
    gamma_spec = float(conf.get('gamma_spec', _DEFAULT_GAMMA_SPEC))
    slot_units.merge_unit_deltas([], mode=merge_mode, gamma_spec=gamma_spec)
    is_resampler = (mode == 'bilingual_resampler')
    cache = phase0_cache if phase0_cache is not None else conf.get('phase0_cache')
    if cache is None and conf.get('phase0_cache_path'):
        cache = load_phase0_cache(conf['phase0_cache_path'], map_location='cpu')
    is_cached_batch = is_resampler or (mode == 'full_hypernet' and cache is not None)
    max_steps = int(conf.get('max_steps', 100))
    batch_size = int(conf.get('batch_size', 4 if (is_resampler or cache is not None) else 1))
    grad_accum = int(conf.get('grad_accum_steps', 2 if (is_resampler or cache is not None) else 8))
    if max_steps < 1 or grad_accum < 1 or batch_size < 1:
        raise ValueError(f'max_steps/grad_accum_steps/batch_size 必须为正整数：{max_steps}, {grad_accum}, {batch_size}')
    lr = float(conf.get('lr', 2.5e-4 if is_resampler else (1e-5 if mode == 'full_hypernet' else 1e-4)))
    lr_resampler = float(conf.get('lr_resampler', 1.5e-4))
    use_kl = bool(conf.get('use_verified_kl', is_resampler or cache is not None))
    kl_coef, kl_temp = float(conf.get('kl_coef', 0.5)), float(conf.get('kl_temp', 2.0))
    alpha_kl = float(conf.get('alpha_kl', 0.6))
    lambda_en = float(conf.get('lambda_en', 0.25))
    lambda_orth = float(conf.get('lambda_orth', 0.02))
    lambda_cm = float(conf.get('lambda_cm', 0.0))
    orth_deadzone = float(conf.get('orth_deadzone', 0.15))
    base_coadapt_rank = int(conf.get('base_coadapt_rank', 0))
    lr_base_coadapt = float(conf.get('lr_base_coadapt', 6e-5))
    lambda_base_kl = float(conf.get('lambda_base_kl', 0.40))
    base_l2_anchor = float(conf.get('base_l2_anchor', 5.0))
    if kl_temp <= 0.0:
        raise ValueError(f'kl_temp 必须大于 0：{kl_temp}')
    if base_coadapt_rank < 0 or lr_base_coadapt <= 0.0 or lambda_base_kl < 0.0 or base_l2_anchor < 0.0:
        raise ValueError(
            f'base_coadapt 参数无效：rank={base_coadapt_rank}, lr={lr_base_coadapt}, '
            f'lambda_base_kl={lambda_base_kl}, base_l2_anchor={base_l2_anchor}'
        )
    min_valid_steps = int(conf.get('min_valid_steps', 80))
    wall_limit = float(conf['wall_seconds']) if conf.get('wall_seconds') is not None else None
    auto_cap_wall = bool(conf.get('auto_cap_steps_by_wall', False))
    save_reserve = float(conf.get('save_reserve_seconds', 120.0))
    save_at_steps = {int(s) for s in (conf.get('save_at_steps') or ()) if int(s) > 0}
    ckpt_unit_encode = bool(conf.get('checkpoint_unit_encode', False))
    if ckpt_unit_encode:
        import torch.utils.checkpoint
    if conf.get('cuda_memory_fraction') is not None and torch.cuda.is_available():
        # WSL 显存溢出会静默换页、慢到超时；封顶后溢出直接 OOM 报错。
        torch.cuda.set_per_process_memory_fraction(float(conf['cuda_memory_fraction']))
    verify_sha = bool(conf.get('verify_sha', d2l_model is None))
    system_base = str(conf.get('system_base', ''))
    base_name = str(conf.get('base_name', BASE_MODEL_NAME))
    pins = dict(conf.get('pins') or {'max_chunk_len': 512, 'min_chunk_len': 25})

    if conf.get('samples') is not None:
        samples = list(conf['samples'])
    elif conf.get('stream_path'):
        samples = [json.loads(l) for l in Path(conf['stream_path']).read_text(encoding='utf-8').splitlines() if l.strip()]
    elif conf.get('train_partition'):
        if is_resampler:
            samples = build_batch40_training_stream(
                conf['train_partition'], seed=int(conf.get('seed', 20261140)),
                eval_stem_hashes=conf.get('eval_stem_hashes'), strict_sealed_stems=conf.get('strict_sealed_stems', False),
            )
        else:
            samples = build_batch36_training_stream(conf['train_partition'], seed=int(conf.get('seed', 20261136)))
    else:
        samples = []
    if not samples:
        raise ValueError('训练样本流为空')

    samples_sha = _samples_digest(samples)
    stream_sha = _file_sha256(conf['stream_path']) if conf.get('stream_path') and Path(conf['stream_path']).is_file() else ''
    cache_sha = _file_sha256(conf['phase0_cache_path']) if conf.get('phase0_cache_path') and Path(conf['phase0_cache_path']).is_file() else ''

    ckpt_path = conf.get('checkpoint_path')
    base_sha = str(conf.get('base_checkpoint_sha256') or '')
    if ckpt_path and Path(ckpt_path).is_file():
        expected_sha = str(conf.get('expected_base_sha256', PINNED_CHECKPOINT_SHA256))
        base_sha = verify_checkpoint_sha256(ckpt_path, expected_sha) if verify_sha else _file_sha256(ckpt_path)
    elif verify_sha:
        raise ValueError(f'checkpoint_path 不存在：{ckpt_path}')

    if d2l_model is None:
        d2l_model, loaded_tok = d2l_run._load_d2l_model_from_file(ckpt_path, conf['base_dir'], conf.get('d2l_repo_dir'), base_name)
        tokenizer = loaded_tok if tokenizer is None else tokenizer
    if hasattr(d2l_model, 'reset'):
        d2l_model.reset()
    if hasattr(d2l_model, 'base_model') and hasattr(d2l_model.base_model, 'requires_grad_'):
        d2l_model.base_model.eval().requires_grad_(False)
    base_lm = d2l_run._unwrap_causal_lm(d2l_model)
    base_lm.eval().requires_grad_(False)
    if hasattr(d2l_model, 'ctx_encoder') and d2l_model.ctx_encoder is not None and hasattr(d2l_model.ctx_encoder, 'requires_grad_'):
        d2l_model.ctx_encoder.eval().requires_grad_(False)
    device = d2l_model.device

    if is_resampler:
        d2l_model.hypernet.eval().requires_grad_(False)
    built_cache = is_resampler and cache is None
    if built_cache:
        cache = build_phase0_cache(samples, d2l_model, base_lm, tokenizer, conf)
    if cache is not None:
        if len(cache.teacher_topk) != len(samples):
            raise ValueError(f'Phase0Cache 样本数与训练流不符：{len(cache.teacher_topk)} != {len(samples)}')
        for key in ('samples_sha256', 'phase0_spec_sha256'):
            digest = cache.meta.get(key)
            if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-fA-F]{64}', digest):
                raise ValueError(f'Phase0Cache.meta 缺少有效的 {key}')
        if cache.meta['samples_sha256'] != samples_sha:
            raise ValueError('Phase0Cache samples_sha256 与训练样本不符')
        if stream_sha and cache.meta.get('stream_sha256') and cache.meta['stream_sha256'] != stream_sha:
            raise ValueError('Phase0Cache stream_sha256 与训练流不符')
        if cache.meta.get('merge_mode') != merge_mode:
            raise ValueError('Phase0Cache merge_mode 与训练配置不符')
        if cache.meta.get('gamma_spec', _DEFAULT_GAMMA_SPEC) != gamma_spec:
            raise ValueError('Phase0Cache gamma_spec 与训练配置不符')
        if not abs(float(cache.kl_temp) - kl_temp) <= 1e-9:
            raise ValueError('Phase0Cache kl_temp 与训练配置不符')
        expected_spec = conf.get('expected_phase0_spec_sha256')
        if expected_spec and cache.meta['phase0_spec_sha256'] != str(expected_spec):
            raise ValueError('Phase0Cache phase0_spec_sha256 与预期不符')
    provenance = {
        'samples_sha256': samples_sha, 'stream_sha256': stream_sha, 'phase0_cache_sha256': cache_sha,
        'phase0_spec_sha256': cache.meta['phase0_spec_sha256'] if cache is not None else '',
    }

    addon, head_init = None, {}

    if mode == 'full_hypernet':
        head_only = bool(conf.get('head_only', False))
        if head_only:
            d2l_model.hypernet.eval().requires_grad_(False)
            d2l_model.hypernet.head.requires_grad_(True)
        else:
            d2l_model.hypernet.train().requires_grad_(True)
        trainable = [p for p in d2l_model.hypernet.parameters() if p.requires_grad]
        head_l2_anchor = float(conf.get('head_l2_anchor', 0.0))
        if head_l2_anchor > 0.0:
            head_init = {p: p.detach().clone() for p in trainable}
        param_groups = [{'params': trainable, 'lr': lr, 'base_lr': lr}]
    elif mode == 'frozen_plus_addon':
        d2l_model.hypernet.eval().requires_grad_(False)
        addon_kwargs = _infer_addon_kwargs(d2l_model, base_lm, conf.get('addon_kwargs'))
        addon = AddonBottleneckHead(addon_spec, **addon_kwargs).to(device=device, dtype=torch.float32).train()
        trainable = list(addon.parameters())
        param_groups = [{'params': trainable, 'lr': lr, 'base_lr': lr}]
    else:
        if not built_cache and bool(conf.get('unload_ctx_encoder', True)) and hasattr(d2l_model, 'ctx_encoder'):
            ce = d2l_model.ctx_encoder
            if ce is not None and ce is not base_lm and getattr(ce, 'base_model', None) is not base_lm:
                d2l_model.ctx_encoder = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        base_kw = _infer_addon_kwargs(d2l_model, base_lm)
        r_kw = {
            'n_layers': base_kw['n_layers'], 'tap_layers': list(cache.tap_layers),
            'hidden_size': base_kw['hidden_size'], 'intermediate_size': base_kw['intermediate_size'],
            'o_in_size': base_kw['o_in_size'],
        }
        if conf.get('addon_kwargs'):
            for k, v in conf['addon_kwargs'].items():
                if k != 'spec':
                    r_kw[k] = v
        addon = BilingualResamplerAddon(addon_spec, **r_kw).to(device=device, dtype=torch.float32).train()
        if (conf.get('init_addon_state') is None and hasattr(addon, 'lex_alpha')
                and bool(conf.get('lex_break_saddle', int(conf.get('max_steps', 1)) > 1))):
            with torch.no_grad():
                if float(addon.lex_alpha.abs().max()) == 0.0:
                    ns, nst = addon.n_sem_ranks, addon.n_start_ranks
                    if getattr(addon, 'demux_v2', False):
                        addon.lex_alpha[:, ns:ns + nst, :].fill_(0.42)
                        addon.lex_cont_alpha.fill_(0.48)
                    else:
                        addon.lex_alpha[:, ns:ns + nst, :].fill_(0.08)
                        addon.lex_cont_alpha.fill_(0.12)
        param_groups = addon.parameter_groups(lr_resampler, lr)
        trainable = [p for pg in param_groups for p in pg['params']]

    head_pg_idx = 1 if is_resampler else (len(param_groups) - 1)
    ep_basis = None
    if conf.get('train_epistemic_basis', False):
        basis_layers = tuple(int(i) for i in conf.get('epistemic_layers', range(12, 36)))
        layers = slot_units._base_layers(base_lm)
        if not basis_layers or any(not 0 <= i < len(layers) for i in basis_layers):
            raise ValueError('epistemic_layers 越界或为空')
        down_proj = layers[basis_layers[0]].mlp.down_proj
        ep_basis = d2l_run.EpistemicStateBasis(
            basis_layers, int(conf.get('epistemic_rank', 2)), down_proj.in_features, down_proj.out_features,
        ).to(device)
        ep_params = list(ep_basis.parameters())
        ep_lr = float(conf.get('lr_epistemic', 1.5e-4))
        param_groups.append({'params': ep_params, 'lr': ep_lr, 'base_lr': ep_lr})
        trainable = [*trainable, *ep_params]

    base_coadapt, bc_anchor_params = None, []
    if base_coadapt_rank > 0:
        bc_kw = dict(layer_indices=conf.get('base_coadapt_layers'), rank=base_coadapt_rank)
        if conf.get('base_coadapt_submodules') is not None:
            raw_subs = conf['base_coadapt_submodules']
            bc_kw['submodules'] = raw_subs if isinstance(raw_subs, (str, bytes)) else tuple(raw_subs)
        base_coadapt = d2l_run.ProviderBaseCoAdapter.from_base_model(
            base_lm, **bc_kw,
        ).to(device=device, dtype=torch.float32).train()
        bc_params = [p for p in base_coadapt.parameters() if p.requires_grad]
        bc_anchor_params = [
            p for n, p in base_coadapt.named_parameters()
            if p.requires_grad and n.rsplit('.', 1)[-1].startswith('b_')
        ] or bc_params
        param_groups.append({'params': bc_params, 'lr': lr_base_coadapt, 'base_lr': lr_base_coadapt})
        trainable = [*trainable, *bc_params]

    def _scale_grad(t, w):
        if isinstance(t, tuple):
            return tuple(_scale_grad(x, w) for x in t)
        return t * w + t.detach() * (1.0 - w) if torch.is_tensor(t) and t.requires_grad and w < 1.0 else t

    def _cm_orth_penalty(loras):
        if is_resampler and getattr(addon, 'use_lex', False) and addon.n_sem_ranks > 0:
            r_tot, ns = addon.down_r, addon.n_sem_ranks
            if ns < r_tot:
                sem_loras, lex_loras = [], []
                for u in loras:
                    su, lu = {}, {}
                    for mk, (a, b) in u.items():
                        if mk.endswith('.down_proj') and a.shape[0] % r_tot == 0:
                            n_c = a.shape[0] // r_tot
                            ar, br = a.reshape(n_c, r_tot, -1), b.reshape(n_c, r_tot, -1)
                            su[mk] = (ar[:, :ns, :].reshape(-1, a.shape[-1]), br[:, :ns, :].reshape(-1, b.shape[-1]))
                            lu[mk] = (ar[:, ns:, :].reshape(-1, a.shape[-1]), br[:, ns:, :].reshape(-1, b.shape[-1]))
                        else:
                            su[mk] = (a, b)
                    sem_loras.append(su)
                    lex_loras.append(lu)
                p_sem = _cross_unit_common_mode_penalty(sem_loras, deadzone=orth_deadzone)
                p_lex = _cross_unit_common_mode_penalty(lex_loras, deadzone=orth_deadzone)
                if p_sem is not None and p_lex is not None:
                    return 0.5 * (p_sem[0] + p_lex[0]), 0.5 * (p_sem[1] + p_lex[1])
                return p_sem if p_sem is not None else p_lex
        return _cross_unit_common_mode_penalty(loras, deadzone=orth_deadzone)

    def merge_sample_deltas(sample, unit_deltas):
        lora, bias = merge_weighted_unit_deltas(
            unit_deltas, mode=merge_mode, gamma_spec=gamma_spec, slot_weights=sample.get('slot_weights'),
        )
        if ep_basis is not None:
            regime = str(sample.get('regime', '')).removeprefix('proc_')
            zone = sample.get('epistemic_zone')
            # Older streams did not persist the effective zone.
            if zone is None:
                zone = (3 if regime == 'unresolved' else 2 if regime.startswith('low_weight_hedged')
                        else 1 if sample.get('is_positive', True) or regime in ('drop_support', 'unknown_attr') else 0)
            ug = (0.05 if not sample.get('is_positive', True) or regime in ('drop_support', 'unknown_attr', 'stack_unknown')
                  else (0.15 if int(zone) in (2, 3) else 1.0))
            if ug < 1.0:
                lora = {k: (_scale_grad(a, ug), _scale_grad(b, ug)) for k, (a, b) in lora.items()}
                bias = {k: _scale_grad(v, ug) for k, v in bias.items()} if isinstance(bias, dict) else _scale_grad(bias, ug)
            if int(zone) in (2, 3):
                lora = slot_units.append_epistemic_lora(lora, ep_basis(zone))
        return lora, bias

    compiler = d2l_run.D2LCompiler(
        d2l_model, tokenizer, mode=mode, addon_spec=addon_spec, addon=addon,
        base_name=base_name, pins=pins, tap_layers=getattr(addon, 'tap_layers', None),
    )
    s0_decoder = d2l_run.D2LCompiler(d2l_model, tokenizer, mode='full_hypernet', base_name=base_name, pins=pins) if is_resampler else None
    unit_lex_cache, enum_starts = {}, (_build_enum_item_starts(samples, cache, tokenizer) if is_cached_batch else {})
    span_mask_fn = _build_unit_span_masks(samples, tokenizer) if (is_resampler and getattr(addon, 'lex_dim', 0) > 0) else None
    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
    warmup_steps = min(max(5, int(0.05 * max_steps)), max(1, max_steps // 10))
    slot_units.apply_merged_lora(base_lm, {}, None)
    layer_indices = [int(i) for i in d2l_model.hypernet.layer_indices]
    pad_id = getattr(tokenizer, 'pad_token_id', None)
    if pad_id is None:
        pad_id = getattr(tokenizer, 'eos_token_id', 0) or 0
    out = Path(conf['out_dir'])
    out.mkdir(parents=True, exist_ok=True)

    def epoch_indices():
        sample_order = list(range(len(samples)))
        seed = int(conf.get('seed', 0))
        offset = 0
        microbatch_size = batch_size if is_cached_batch else 1
        for epoch in count():
            if epoch:
                sample_order = _shuffle_preserving_pairs(
                    sample_order, random.Random(f'{seed}:epoch:{epoch}'),
                    lambda i: samples[i].get('pair_group'),
                )
            _align_pairs_to_batch(sample_order, samples, microbatch_size, offset=offset)
            for pos, idx in enumerate(sample_order):
                if microbatch_size > 1 and offset == microbatch_size - 1 and pos + 1 < len(sample_order):
                    group = samples[idx].get('pair_group')
                    if group and samples[sample_order[pos + 1]].get('pair_group') == group:
                        # No later singleton could fill this microbatch.
                        offset = 0
                        yield None
                offset = (offset + 1) % microbatch_size
                yield idx

    sample_indices = epoch_indices()
    started, steps_done, effective_max_steps = perf_counter(), 0, max_steps
    step_loop_started = perf_counter()
    speed_calibration, saved_ckpts = None, []
    loss_curve, grad_nonzero, kl_verified, kl_total_pos, s0_anchors, regime_counts = [], False, 0, 0, 0, Counter()

    while steps_done < effective_max_steps:
        if wall_limit is not None and (perf_counter() - started) >= wall_limit:
            break
        step = steps_done
        lr_mult = _lr_multiplier(step, effective_max_steps, warmup_steps)
        for pg in optimizer.param_groups:
            pg['lr'] = pg['base_lr'] * lr_mult
        cur_lr = optimizer.param_groups[head_pg_idx]['lr']
        optimizer.zero_grad(set_to_none=True)
        ce_sum = tot_sum = 0.0
        prev_cf = None

        for _ in range(grad_accum):
            if not is_cached_batch:
                sample = samples[next(sample_indices)]
                regime_counts[str(sample.get('regime') or '')] += 1
                prompt_ids, resp_ids = _response_token_ids(tokenizer, base_name, system_base, sample)

                t_resp, m_i = None, 0
                if (use_kl and bool(sample.get('allow_kl', True))
                        and bool(sample.get('is_positive', True)) and sample.get('regime') != 'drop_support'):
                    kl_total_pos += 1
                    t_resp, m_i = _teacher_verified_logits(base_lm, tokenizer, base_name, system_base, sample, resp_ids, device)
                    kl_verified += m_i

                unit_deltas = [compiler.encode_unit(u, requires_grad=True) for u in (sample.get('unit_texts') or ())]
                merged_lora, merged_bias = merge_sample_deltas(sample, unit_deltas)
                p_len, r_len = len(prompt_ids), len(resp_ids)
                full_t = torch.tensor([prompt_ids + resp_ids], dtype=torch.long, device=device)
                use_req = (merge_mode == 'demux_coh' or base_coadapt is not None)
                if use_req:
                    req_kw = dict(base_coadapt=base_coadapt)
                    if merge_mode == 'demux_coh':
                        req_kw.update(
                            batch_slot_counts=[len(unit_deltas)],
                            resp_starts=[p_len - 1],
                            demux_params=(addon.demux_params_dict() if hasattr(addon, 'demux_params_dict') else None),
                        )
                    ctx = slot_units.apply_request_deltas(base_lm, [merged_lora], [merged_bias], **req_kw)
                else:
                    slot_units.apply_merged_lora(base_lm, merged_lora, merged_bias)
                    ctx = nullcontext()
                try:
                    with ctx:
                        s_logits = base_lm(input_ids=full_t, attention_mask=torch.ones_like(full_t), use_cache=False).logits
                        s_resp = s_logits[0, p_len - 1:p_len + r_len - 1, :].float()
                        tgt = full_t[0, p_len:p_len + r_len]
                        ce = F.cross_entropy(s_resp, tgt, reduction='mean')
                        loss = (ce + kl_coef * (kl_temp ** 2) * F.kl_div(
                            F.log_softmax(s_resp / kl_temp, dim=-1), F.softmax(t_resp / kl_temp, dim=-1), reduction='batchmean',
                        )) if (m_i == 1 and t_resp is not None) else ce
                        gamma = float(sample.get('gamma', 1.0))
                        (loss * (gamma / float(grad_accum))).backward()
                        ce_sum += float(ce.item()) / grad_accum
                        tot_sum += float(loss.item()) * gamma / grad_accum
                finally:
                    if not use_req:
                        slot_units.apply_merged_lora(base_lm, {}, None)
                continue

            # 两种缓存模式共享批量调制和损失计算。
            batch_entries = []
            unique_u, u_order = {}, []
            for _b in range(batch_size):
                s_idx = next(sample_indices)
                if s_idx is None:
                    break
                sample = samples[s_idx]
                c_row = cache.teacher_topk[s_idx]
                regime_counts[str(sample.get('regime') or '')] += 1
                u_list = list(sample.get('unit_texts') or ())
                if not u_list:
                    raise ValueError(f"{sample.get('id')}: unit_texts 为空")
                for u in u_list:
                    if u not in unique_u:
                        if is_resampler and (u not in cache.unit_s0_latents or u not in cache.unit_tap_hiddens):
                            raise ValueError(f'Phase0Cache 缺少单元特征：{u[:60]}')
                        unique_u[u] = None
                        u_order.append(u)
                if (bool(sample.get('allow_kl', True)) and bool(sample.get('is_positive', True))
                        and sample.get('regime') != 'drop_support'):
                    kl_total_pos += 1
                    kl_verified += int(c_row['m_i'])
                    s0_anchors += int(c_row['a_i'])
                batch_entries.append((sample, c_row, u_list, s_idx))

            unit_penalty_loras, span_bce_terms = [], []
            for u in u_order:
                if is_resampler:
                    lora_0, hb_0 = s0_decoder.decode_latent(cache.unit_s0_latents[u], requires_grad=False)
                    taps = cache.unit_tap_hiddens[u]
                    lex_kw, masks = {}, ()
                    if getattr(addon, 'lex_dim', 0) > 0:
                        if u not in unit_lex_cache:
                            seq_l = taps.shape[-2]
                            is_v2 = bool(getattr(addon, 'demux_v2', False))
                            cl = () if is_v2 else getattr(addon, 'cont_layers', ())
                            u_ids = d2l_run._unit_token_ids(tokenizer, u, seq_l)
                            lex_entry = dict(
                                tok_embs=d2l_run.extract_lexical_basis(
                                    base_lm, tokenizer, u, max_len=seq_l, single_token_partner_only=is_v2,
                                ).to(device=device, dtype=torch.float32),
                                dp_hiddens=(d2l_run.extract_dp_hiddens(base_lm, tokenizer, u, cl, max_len=seq_l) if cl else None),
                                tok_ids=u_ids,
                            )
                            if is_v2:
                                lex_entry['sym_embs'] = d2l_run.extract_symmetric_token_keys(base_lm, tokenizer, u, max_len=seq_l).to(device=device, dtype=torch.float32)
                            unit_lex_cache[u] = (lex_entry, span_mask_fn(u, u_ids, seq_l))
                        lex_kw, masks = unit_lex_cache[u]
                    addon_lora_u, addon_bias_u, aux_u = addon(taps, layer_indices=layer_indices, return_aux=True, **lex_kw)
                    if u_terms := [2.0 * (0.55 * bce[pos].mean() + 0.45 * (bce[~pos].mean() if (~pos).any() else bce.mean()))
                                   for k_aux, mk in zip(('begin_logits', 'cont_logits'), masks) if float(mk.sum()) > 0
                                   for md in (mk.to(device=device, dtype=torch.float32),) for bce, pos in ((F.binary_cross_entropy_with_logits(aux_u[k_aux][0].float(), md, reduction='none'), md > 0.5),)]:
                        span_bce_terms.append(sum(u_terms))
                    unique_u[u] = d2l_run.combine_track0_and_resampler(lora_0, hb_0, addon_lora_u, addon_bias_u, layer_indices)
                elif ckpt_unit_encode:
                    # 激活重算：前向不存超网络中间激活，反向时重算；梯度数学不变，用时间换显存。
                    unique_u[u] = torch.utils.checkpoint.checkpoint(compiler.encode_unit, u, requires_grad=True, use_reentrant=False)
                else:
                    unique_u[u] = compiler.encode_unit(u, requires_grad=True)
                unit_penalty_loras.append(addon_lora_u if is_resampler else unique_u[u][0])

            batch_loras, batch_biases = [], []
            for sample, _c_row, u_list, _si in batch_entries:
                ml, mb = merge_sample_deltas(sample, [unique_u[u] for u in u_list])
                batch_loras.append(ml)
                batch_biases.append(mb)

            def _sample_loss(s_resp, tgt, sample, c_row, s_enum=None):
                ce_tok = F.cross_entropy(s_resp, tgt, reduction='none')
                ce = ce_tok.mean()
                gamma = float(sample.get('gamma', 1.0))
                if not bool(sample.get('allow_kl', True)):
                    return gamma * ce, float(ce.item())
                gw = c_row['gain_w'].to(device=s_resp.device, dtype=torch.float32)
                if use_kl and int(c_row['m_i']) == 1:
                    kl_t4 = _sparse_kl_per_token(s_resp, c_row['top_idx'], c_row['top_lp'], c_row['tail_prob'], kl_temp)
                    prim = ((1.0 - alpha_kl) * ce_tok + alpha_kl * (kl_temp ** 2) * kl_t4)
                    if prim.numel() >= 2:
                        prim = torch.cat([prim[:-1], ce_tok[-1:]], dim=0)
                else:
                    prim = ce_tok
                if s_enum:
                    prim = prim.clone()
                    for j_m, u_ids in s_enum:
                        prim[j_m] = _enum_set_loss(s_resp[j_m], u_ids)
                s_loss = gamma * (gw * prim).mean()
                if int(c_row['a_i']) == 1 and c_row.get('s0_top_idx') is not None:
                    kl_s0 = _sparse_kl_per_token(s_resp, c_row['s0_top_idx'], c_row['s0_top_lp'], c_row['s0_tail_prob'], kl_temp)
                    s_loss = s_loss + lambda_en * (kl_temp ** 2) * kl_s0.mean()
                if (str(sample.get('regime') or '') == 'preservation'
                        and c_row.get('base_top_idx') is not None and lambda_base_kl > 0.0):
                    kl_base = _sparse_kl_per_token(
                        s_resp, c_row['base_top_idx'], c_row['base_top_lp'], c_row['base_tail_prob'], kl_temp,
                    )
                    s_loss = s_loss + lambda_base_kl * (kl_temp ** 2) * kl_base.mean()
                return s_loss, float(ce.item())

            per_sample_losses = []
            full_seqs = [c_row['prompt_ids'] + c_row['resp_ids'] for _, c_row, _, _ in batch_entries]
            max_len = max(len(seq) for seq in full_seqs)
            mb_size = len(batch_entries)
            inp = torch.full((mb_size, max_len), int(pad_id), dtype=torch.long, device=device)
            mask = torch.zeros((mb_size, max_len), dtype=torch.long, device=device)
            for bi, seq in enumerate(full_seqs):
                inp[bi, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                mask[bi, :len(seq)] = 1
            req_kw = {}
            if merge_mode == 'demux_coh':
                req_kw = dict(
                    batch_slot_counts=[len(u_list) for _, _, u_list, _ in batch_entries],
                    resp_starts=[len(c_row['prompt_ids']) - 1 for _, c_row, _, _ in batch_entries],
                    demux_params=(addon.demux_params_dict() if hasattr(addon, 'demux_params_dict') else None),
                    base_coadapt=base_coadapt,
                )
            elif base_coadapt is not None:
                req_kw = dict(base_coadapt=base_coadapt)
            with slot_units.apply_request_deltas(base_lm, batch_loras, batch_biases, **req_kw):
                b_logits = base_lm(input_ids=inp, attention_mask=mask, use_cache=False).logits
                for bi, (sample, c_row, _, s_idx) in enumerate(batch_entries):
                    p_len, r_len = len(c_row['prompt_ids']), len(c_row['resp_ids'])
                    s_resp = b_logits[bi, p_len - 1:p_len + r_len - 1, :].float()
                    tgt = inp[bi, p_len:p_len + r_len]
                    sl, ce_v = _sample_loss(
                        s_resp, tgt, sample, c_row,
                        None if merge_mode == 'demux_coh' else enum_starts.get(s_idx),
                    )
                    per_sample_losses.append(sl)
                    ce_sum += ce_v / (mb_size * grad_accum)

            mb_loss = torch.stack(per_sample_losses).mean()
            if span_bce_terms:
                mb_loss = mb_loss + 0.45 * torch.stack(span_bce_terms).mean()
            if lambda_cm > 0.0 or lambda_orth > 0.0:
                if len(unit_penalty_loras) >= 2:
                    penalties = _cm_orth_penalty(unit_penalty_loras)
                    if penalties is not None:
                        mb_loss = mb_loss + lambda_cm * penalties[0] + lambda_orth * penalties[1]
                    prev_cf = None
                elif unit_penalty_loras and len(batch_entries) == 1 and lambda_orth > 0.0:
                    pg = batch_entries[0][0].get('pair_group')
                    current = unit_penalty_loras[0]
                    if pg and prev_cf is not None and prev_cf[0] == pg:
                        orth_pair = _cm_orth_penalty([prev_cf[1], current])
                        if orth_pair is not None:
                            mb_loss = mb_loss + lambda_orth * orth_pair[1]
                    prev_cf = (pg, {k: (a.detach(), b.detach()) for k, (a, b) in current.items()}) if pg else None
            (mb_loss / float(grad_accum)).backward()
            tot_sum += float(mb_loss.item()) / grad_accum

        if head_init:
            anchor = head_l2_anchor * sum((p.float() - p0.float()).pow(2).mean() for p, p0 in head_init.items())
            anchor.backward()
            tot_sum += float(anchor.item())
        if bc_anchor_params and base_l2_anchor > 0.0:
            bc_numel = sum(p.numel() for p in bc_anchor_params)
            bc_anchor = base_l2_anchor * sum(p.float().pow(2).sum() for p in bc_anchor_params) / float(bc_numel)
            bc_anchor.backward()
            tot_sum += float(bc_anchor.item())
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        if math.isfinite(gnorm) and gnorm > 0.0:
            grad_nonzero = True
        optimizer.step()
        steps_done += 1
        loss_curve.append({'step': steps_done, 'ce_loss': round(ce_sum, 6), 'loss': round(tot_sum, 6),
                           'grad_norm': round(gnorm, 6), 'lr': cur_lr})
        if steps_done == 1 or steps_done % 50 == 0:
            print(json.dumps({'train_progress': steps_done, 'of': effective_max_steps, 'loss': round(tot_sum, 4),
                              'sec_per_step': round((perf_counter() - step_loop_started) / steps_done, 3),
                              'max_mem_gib': round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None}), flush=True)

        if auto_cap_wall and wall_limit is not None and steps_done == 20 and speed_calibration is None:
            sec_per_step = max(1e-6, (perf_counter() - step_loop_started) / 20.0)
            remaining_wall = wall_limit - (perf_counter() - started)
            extra_steps = max(0, int((remaining_wall - save_reserve) / sec_per_step))
            effective_max_steps = min(max_steps, 20 + extra_steps)
            speed_calibration = {
                'calibrated_at_step': 20, 'sec_per_step': round(sec_per_step, 4),
                'remaining_wall': round(remaining_wall, 2), 'save_reserve': save_reserve,
                'effective_max_steps': effective_max_steps,
            }

        if steps_done in save_at_steps:
            mid_dir = _save_controlled_checkpoint(
                out / f'checkpoint-{steps_done}', mode, d2l_model, addon, addon_spec,
                base_name, base_sha, ckpt_path, merge_mode=merge_mode, provenance=provenance, step=steps_done, pins=pins,
                epistemic_basis=ep_basis, base_coadapt=base_coadapt,
            )
            saved_ckpts.append(str(mid_dir))

    ckpt_dir = _save_controlled_checkpoint(
        out / 'checkpoint', mode, d2l_model, addon, addon_spec, base_name, base_sha, ckpt_path, merge_mode=merge_mode,
        provenance=provenance, pins=pins, epistemic_basis=ep_basis, base_coadapt=base_coadapt,
    )
    metrics = {
        'mode': mode, 'addon_spec': addon_spec, 'steps': steps_done, 'effective_max_steps': effective_max_steps,
        'merge_mode': merge_mode, 'epistemic_enabled': ep_basis is not None,
        'base_coadapt_enabled': base_coadapt is not None, **provenance,
        'valid_for_judgment': steps_done >= min_valid_steps, 'warmup_steps': warmup_steps,
        'loss_curve': loss_curve, 'grad_norm_nonzero': grad_nonzero,
        'kl_verified_count': kl_verified, 'kl_total_positive': kl_total_pos,
        's0_anchor_count': s0_anchors, 'speed_calibration': speed_calibration,
        'saved_checkpoints': saved_ckpts, 'regime_counts': dict(sorted(regime_counts.items())),
        'wall_seconds': round(perf_counter() - started, 2),
    }
    (out / 'train.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return ckpt_dir, metrics


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if '--keep-cuda-alloc-conf' in argv:
        argv = [arg for arg in argv if arg != '--keep-cuda-alloc-conf']
    else:
        os.environ.pop('PYTORCH_CUDA_ALLOC_CONF', None)
    if len(argv) == 5 and argv[0] == '--_exec-train':
        _exec_official_train(*argv[1:])
        return
    if argv and argv[0] == 'mix-batch33':
        mp = argparse.ArgumentParser(description='Batch 33 会话 W 真实短库微库＋合成世界混合与曝光预演')
        mp.add_argument('train_partition')
        mp.add_argument('out_path')
        mp.add_argument('--seed', type=int, default=20261133)
        mp.add_argument('--base-dir', default=None)
        mp.add_argument('--d2l-repo-dir', default=None)
        margs = mp.parse_args(argv[1:])
        print(json.dumps(mix_batch33(
            margs.train_partition, margs.out_path, seed=margs.seed,
            base_dir=margs.base_dir, d2l_repo_dir=margs.d2l_repo_dir,
        ), ensure_ascii=False, indent=2))
        return
    if argv and argv[0] == 'stream-batch36':
        sp = argparse.ArgumentParser(description='RPMB-Spec 脱毒自然句与跨断言多支持训练流生成')
        sp.add_argument('train_partition')
        sp.add_argument('out_jsonl')
        sp.add_argument('--seed', type=int, default=20261136)
        sp.add_argument('--synthetic-ratio', type=float, default=0.25)
        sargs = sp.parse_args(argv[1:])
        stream = build_batch36_training_stream(sargs.train_partition, seed=sargs.seed, synthetic_ratio=sargs.synthetic_ratio)
        out_p = Path(sargs.out_jsonl)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in stream), encoding='utf-8')
        print(json.dumps({
            'total': len(stream),
            'by_source': dict(sorted(Counter(r['source'] for r in stream).items())),
            'by_regime': dict(sorted(Counter(r['regime'] for r in stream).items())),
            'by_language': dict(sorted(Counter(r['language'] for r in stream).items())),
        }, ensure_ascii=False, indent=2))
        return
    if argv and argv[0] == 'train-batch36':
        tp = argparse.ArgumentParser(description='RPMB-Spec 受控非打包训练（W-v2 / G）')
        tp.add_argument('config_json')
        targs = tp.parse_args(argv[1:])
        ckpt_dir, metrics = run_controlled_d2l_train(targs.config_json)
        print(json.dumps({'checkpoint_dir': str(ckpt_dir), **metrics}, ensure_ascii=False, indent=2))
        return
    if argv and argv[0] == 'stream-batch40':
        sp40 = argparse.ArgumentParser(description='RPMB-Spec 四联组合监督训练流生成（严限 T 分区零泄露）')
        sp40.add_argument('train_partition')
        sp40.add_argument('out_jsonl')
        sp40.add_argument('--seed', type=int, default=20261140)
        sp40.add_argument('--synthetic-ratio', type=float, default=0.25)
        sp40.add_argument('--max-samples', type=int, default=None)
        sp40.add_argument('--zh-min-ratio', type=float, default=None)
        sp40.add_argument('--max-non-direct-ratio', type=float, default=0.18)
        sp40.add_argument('--drop-support-gamma', type=float, default=0.2)
        sp40.add_argument('--procedural-copy-count', type=int, default=0)
        sp40.add_argument('--eval-stem-hashes-json', type=Path)
        sp40.add_argument('--strict-sealed-stems', action='store_true')
        s40 = sp40.parse_args(argv[1:])
        hashes = None
        if s40.eval_stem_hashes_json is not None:
            hashes = json.loads(s40.eval_stem_hashes_json.read_text(encoding='utf-8'))
            if isinstance(hashes, dict):
                hashes = hashes.get('eval_stem_hashes')
            if not isinstance(hashes, list) or any(not isinstance(h, str) for h in hashes):
                raise ValueError('eval_stem_hashes JSON 须包含字符串列表')
        stream = build_batch40_training_stream(
            s40.train_partition, seed=s40.seed, synthetic_ratio=s40.synthetic_ratio, max_samples=s40.max_samples,
            zh_min_ratio=s40.zh_min_ratio, max_non_direct_ratio=s40.max_non_direct_ratio,
            drop_support_gamma=s40.drop_support_gamma, procedural_copy_count=s40.procedural_copy_count,
            eval_stem_hashes=hashes, strict_sealed_stems=s40.strict_sealed_stems,
        )
        out_p = Path(s40.out_jsonl)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in stream), encoding='utf-8')
        print(json.dumps({
            'total': len(stream),
            'by_source': dict(sorted(Counter(r['source'] for r in stream).items())),
            'by_regime': dict(sorted(Counter(r['regime'] for r in stream).items())),
            'by_language': dict(sorted(Counter(r['language'] for r in stream).items())),
            'combo_count': sum(1 for r in stream if r.get('combo_cell')),
            'non_direct_count': sum(1 for r in stream if _is_non_direct_sample(r)),
        }, ensure_ascii=False, indent=2))
        return
    if argv and argv[0] == 'phase0-batch40':
        pp40 = argparse.ArgumentParser(description='RPMB-Spec Phase 0 单元特征与稀疏教师分布预提缓存')
        pp40.add_argument('config_json')
        p40 = pp40.parse_args(argv[1:])
        from slot import d2l_run
        pconf = json.loads(Path(p40.config_json).read_text(encoding='utf-8'))
        verify_checkpoint_sha256(pconf['checkpoint_path'], str(pconf.get('expected_base_sha256', PINNED_CHECKPOINT_SHA256)))
        samples = [json.loads(l) for l in Path(pconf['stream_path']).read_text(encoding='utf-8').splitlines() if l.strip()]
        d2l_m, tok_m = d2l_run._load_d2l_model_from_file(
            pconf['checkpoint_path'], pconf['base_dir'], pconf.get('d2l_repo_dir'), str(pconf.get('base_name', BASE_MODEL_NAME)),
        )
        base_m = d2l_run._unwrap_causal_lm(d2l_m)
        t0 = perf_counter()
        cache = build_phase0_cache(samples, d2l_m, base_m, tok_m, pconf)
        saved_p = save_phase0_cache(cache, pconf['out_cache_path'])
        meta_out = {'cache_path': str(saved_p), 'wall_seconds': round(perf_counter() - t0, 2), **cache.meta}
        if pconf.get('out_meta_path'):
            mp_out = Path(pconf['out_meta_path'])
            mp_out.parent.mkdir(parents=True, exist_ok=True)
            mp_out.write_text(json.dumps(meta_out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(meta_out, ensure_ascii=False, indent=2))
        return
    if argv and argv[0] == 'train-batch40':
        tp40 = argparse.ArgumentParser(description='RPMB-Spec 并联双语四模块编译器受控训练（W-v3 / W-v3-no-up）')
        tp40.add_argument('config_json')
        t40 = tp40.parse_args(argv[1:])
        ckpt_dir, metrics = run_controlled_d2l_train(t40.config_json)
        print(json.dumps({'checkpoint_dir': str(ckpt_dir), **metrics}, ensure_ascii=False, indent=2))
        return

    ap = argparse.ArgumentParser(description='D2L 官方 train.py 续训封装（S/L 路）')
    ap.add_argument('worlds')
    ap.add_argument('out_dir')
    ap.add_argument('route', choices=ROUTES)
    ap.add_argument('base_dir')
    ap.add_argument('checkpoint_path')
    ap.add_argument('d2l_repo_dir')
    ap.add_argument('--wall-limit', type=int, default=DEFAULT_WALL_LIMIT)
    ap.add_argument('--max-ctx-tokens', type=int, default=None, help='仅 L：每步上下文词元上限（显存试探用）')
    ap.add_argument('--max-steps', type=int, default=2000)
    args = ap.parse_args(argv)

    worlds_path = Path(args.worlds).resolve()
    out = Path(args.out_dir).resolve()
    base_dir = Path(args.base_dir).resolve()
    checkpoint_path = Path(args.checkpoint_path).resolve()
    d2l_repo_dir = Path(args.d2l_repo_dir).resolve()

    out.mkdir(parents=True, exist_ok=True)
    train_json = out / 'train.json'
    started = perf_counter()
    runtime = _collect_runtime_info()
    result = {
        'route': args.route, 'steps': 0, 'loss_curve': [], 'grad_norm_nonzero': False,
        'k_hist': {}, 'dropped_fraction': 0.0, 'dropped_k_hist': {}, 'exposure': {}, 'checkpoints': [],
        'gpu': runtime['gpu'], 'wall_seconds': 0.0, 'versions': runtime['versions'],
    }
    try:
        if not base_dir.is_dir():
            raise FileNotFoundError(f'底座目录不存在：{base_dir}')
        verify_checkpoint_sha256(checkpoint_path)
        conv = convert_worlds(worlds_path, out)
        cfg = build_config(args.route, conv['dataset_dir'], base_dir, checkpoint_path,
                           max_steps=args.max_steps, max_ctx_tokens=args.max_ctx_tokens)
        result['max_packed_ctx_len'], result['max_steps'] = cfg['max_packed_ctx_len'], cfg['max_steps']
        cfg_path = write_config(cfg, out / f'train_{args.route.lower()}.yaml')
        n_chunks, pairs = _official_pack(cfg, base_dir, d2l_repo_dir)
        result['k_hist'], result['dropped_fraction'], result['dropped_k_hist'] = compute_packing_stats(n_chunks, pairs)
        result['exposure'] = compute_exposure(conv['sample_meta'], n_chunks, pairs)
        run_info = run_training_subprocess(
            cfg_path, args.route, base_dir, d2l_repo_dir, out,
            wall_limit=args.wall_limit, logging_steps=cfg['logging_steps'],
        )
        result.update({k: run_info[k] for k in ('steps', 'loss_curve', 'grad_norm_nonzero', 'checkpoints', 'wall_seconds')})
        if run_info.get('error'):
            result['error'] = run_info['error']
            train_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            sys.exit(1)
        train_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    except SystemExit:
        raise
    except Exception:
        result['wall_seconds'] = round(perf_counter() - started, 2)
        result['error'] = traceback.format_exc()
        train_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        raise


if __name__ == '__main__':
    main()
