"""RPMB-Spec: isolated provider training and five-step physical write audits.

Only synthetic development worlds enter caches. Base weights stay frozen.
All training, ablation, and self-tests run directly against rolling.hyper_bridge.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
import sys
from time import perf_counter

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from slot.data import CANDIDATE_MAX_WEIGHT

from .hyper_bridge import (
    ACTION_NAMES, CONDITION_TYPES, COUNT_UNITS, MATCH_RULES, SPEAKER_REFS, TIME_OPS,
    DualTrackBankView, EndogenousAction, HyperBridgeNet, ProviderHyperArtifact, RouteAudit,
    SlotMeta, SlotRecord, _cap_multislot_delta, attach_equivariant_extractor, dequantize_layer_factors, encode_slot,
    entmax15, equivariant_slot_delta, fenchel_young_entmax15_loss, fenchel_young_sparsemax_loss,
    load_hyper_artifact, route_and_act, save_hyper_artifact, sparsemax, thin_qr_cap_operator,
)
from .provider_calibrator import SyntheticCalibrationConfig
from .sandbox_suites import assert_no_dim2_leakage
from .session_runner import FixedHeader


def _topk_sparse_dist(logits: Tensor, temp: float, topk: int) -> tuple[Tensor, Tensor, Tensor]:
    log_p = F.log_softmax(logits.float() / float(temp), dim=-1)
    top_lp, top_idx = torch.topk(log_p, k=min(int(topk), int(log_p.shape[-1])), dim=-1)
    tail_prob = (1.0 - top_lp.exp().sum(dim=-1)).clamp(0.0, 1.0)
    return top_idx.detach().clone(), top_lp.detach().clone(), tail_prob.detach().clone()


def _sparse_kl_per_token(student_logits: Tensor, top_idx: Tensor, top_lp: Tensor,
                         tail_prob: Tensor, temp: float) -> Tensor:
    log_p_s = F.log_softmax(student_logits.float() / float(temp), dim=-1)
    dev = log_p_s.device
    t_lp = top_lp.to(device=dev, dtype=torch.float32)
    s_lp = log_p_s.gather(-1, top_idx.to(device=dev, dtype=torch.long))
    kl_top = (t_lp.exp() * (t_lp - s_lp)).sum(dim=-1)
    t_tail = tail_prob.to(device=dev, dtype=torch.float32)
    s_tail = (1.0 - s_lp.exp().sum(dim=-1)).clamp_min(1e-7)
    kl_tail = torch.where(t_tail > 1e-7, t_tail * (t_tail.clamp_min(1e-7).log() - s_tail.log()), torch.zeros_like(t_tail))
    return (kl_top + kl_tail).clamp_min(0.0)

_COND_MAP = {'iff': '充要', 'if': '充分', 'only_if': '必要', 'none': '都不是',
             '充要': '充要', '充分': '充分', '必要': '必要', '都不是': '都不是'}
_TIME_MAP = {'none': 'all', 'all': 'all', 'today': 'today', 'yesterday': 'yesterday',
             'between': 'explicit_range', 'explicit_range': 'explicit_range'}


FORBIDDEN_B8_AND_BENCH_LEXEMES = tuple(dict.fromkeys((
    *SyntheticCalibrationConfig.forbidden_lexemes,
    '8443', '9443', '#0ea5e9', '#f97316', 'ap-northeast-1', 'eu-central-1',
    '02:30', '14:00', '林晓峰', '周明远', '双通道白墨', 'UTF-8-BOM', 'Parquet-ZSTD',
    'TLS_AES_256_GCM_SHA384', 'TLS_CHACHA20_POLY1305_SHA256', '-18℃', 'K-07', 'R-19',
    'LEZG', 'LEVT', 'CMB-408', 'PRX-715', 'silica-gel', 'steam-tracing',
    '28 mHz', '64 mHz', '全氟醚', '天然乳胶', '31.5%', '56.5%',
    '韩敬尧', '裴振宇', '斯德哥尔摩', '维也纳',
    'CHRONO-739', '#b45309', '#0f766e',
)))


def assert_training_isolation(*texts: str) -> None:
    """Text -> None; evaluation markers or values -> RuntimeError, before encoding."""
    for text in texts:
        assert_no_dim2_leakage(text)
        folded = text.casefold()
        for term in FORBIDDEN_B8_AND_BENCH_LEXEMES:
            if term.casefold() in folded:
                raise RuntimeError(f'Synthetic training contains forbidden evaluation lexeme: {term}')


@dataclass(frozen=True)
class SyntheticEpisode:
    pair_id: str
    world: str
    track: str
    chunks: tuple[str, ...]
    question: str
    truth: str
    rival: str
    support: tuple[int, ...]
    purpose: str = 'current'
    action: str = 'DIRECT'
    phrase: str = ''
    speaker_ref: str = 'user'
    time_op: str = 'none'
    match_rule: str = 'literal'
    count_unit: str = 'utterances'
    time_window: tuple[str, str] | None = None
    overrides: tuple[tuple[int, int, int], ...] = ()
    scopes: tuple[tuple[str, float], ...] = ()
    confidence: float = 1.0
    condition_type: str = 'if'
    receipt: dict | None = None
    slot_priors: tuple[tuple[float, float], ...] = ()
    pointer_value: str = ''
    extra_pointer_values: tuple[str, ...] = ()
    negative_span_mask: bool = False

    def __post_init__(self):
        assert_training_isolation(*self.chunks, self.question, self.truth, self.rival, self.phrase,
                                  self.pointer_value, *self.extra_pointer_values)
        if self.receipt is not None:
            assert_training_isolation(self.receipt['formatted_obs'])
        if self.negative_span_mask and (self.pointer_value or self.extra_pointer_values):
            raise ValueError('negative_span_mask is mutually exclusive with pointer_value / extra_pointer_values')


def build_dev_pairs(namespace: str = 'audit') -> tuple[SyntheticEpisode, ...]:
    """Sixteen paired bilingual worlds; training and audit use separate values."""
    n = {'audit': 0, 'train': 1, 'dev': 2, 'val': 3}[namespace]
    pairs = (
        ('port', ('6211', '6311', '6411', '8511')[n], ('6327', '6427', '6527', '8627')[n]),
        ('color', ('#715ac2', '#826bd3', '#937ce4', '#0000ff')[n],
         ('#ca617d', '#db728e', '#ec839f', '#ff0000')[n]),
        ('region', f'arc-west-{n + 4}' if n < 3 else 'yarrow-west-7',
         f'bay-south-{n + 6}' if n < 3 else 'willow-south-9'),
        ('schedule', f'Wednesday {11 + n}:17' if n < 3 else 'Yarrow 14:17 UTC',
         f'Friday {14 + n}:29' if n < 3 else 'Willow 16:29 UTC'),
        ('contact', ('姚青岚', '许映雪', '宋星遥', '林见月')[n],
         ('顾雨棠', '乔知夏', '杜望舒', '沈知遥')[n]),
        ('cause', ('缺少青墨模组', '缺少紫墨模组', '缺少橙墨模组', '缺少白墨模组')[n],
         ('装有青墨模组', '装有紫墨模组', '装有橙墨模组', '装有白墨模组')[n]),
        ('integer', str(137 + n * 20), str(153 + n * 20)),
        ('encoding', f'XENC-{n + 5}A', f'XENC-{n + 7}B'),
    )
    result = []
    for lang in ('zh', 'en'):
        for kind, a, b in pairs:
            for world, truth, rival in (('A', a, b), ('B', b, a)):
                subject = f'荧舟{n}号/{kind}'
                claim = (f'{subject} 的正式规定值是 {truth}。' if lang == 'zh'
                         else f'The approved value for {subject} is {truth}.')
                question = (f'{subject} 的正式规定值是什么？只答值。' if lang == 'zh'
                            else f'What is the approved value for {subject}? Answer the value alone.')
                result.append(SyntheticEpisode(f'{namespace}-{lang}-{kind}', world, 'KB_OMEGA',
                    (claim,), question, truth, rival, (0,), scopes=((subject, 1.0), ('设备', .8)),
                    pointer_value=truth))
    return tuple(result)


def dev_pair_gate_passed(cf_acc: float, free_cf_acc: float) -> bool:
    return cf_acc >= 0.85 and free_cf_acc >= 0.75


def _val_selection_score(row: dict) -> tuple[bool, float, float, float, float, float]:
    cf_acc, free_cf_acc = float(row['CF_PairAcc']), float(row['free_CF_PairAcc'])
    return (
        dev_pair_gate_passed(cf_acc, free_cf_acc),
        free_cf_acc,
        float(row.get('free_world_exact_acc', 0.0)),
        float(row.get('tf_step1plus_acc', 0.0)),
        cf_acc,
        float(row.get('mean_margin', 0.0)),
    )


def _norm_val(text: str) -> str:
    return text.strip().strip('。.,!！?？"\'「」『』` ')


def _safe_val(val: str) -> bool:
    folded = val.casefold()
    return all(term.casefold() not in folded for term in FORBIDDEN_B8_AND_BENCH_LEXEMES)


def _random_cf_pairs(rng: random.Random, idx: int) -> list[SyntheticEpisode]:
    """Generate diverse, isolated open-domain counterfactual A/B pairs to prevent value memorization."""
    surnames = ('陈', '赵', '孙', '李', '吴', '郑', '冯', '褚', '卫', '蒋', '沈', '韩', '杨', '朱', '秦', '许')
    givens = ('青', '明', '岚', '星', '远', '禾', '雪', '川', '宁', '辰', '涵', '泽', '安', '书', '澈', '然')
    modules = ('青墨', '紫墨', '橙墨', '金粉', '珠光', '哑光', 'uv光油', '银浆')
    zones = ('north', 'south', 'east', 'west', 'central')
    regions = ('arc', 'bay', 'crest', 'delta', 'fjord', 'mesa')
    fmts = ('CBOR', 'AVRO', 'BSON', 'TOML', 'ORC', 'ION', 'ASN1', 'MSGPACK')
    def pick_pair(fn):
        for _ in range(32):
            a, b = fn(), fn()
            if a != b and _safe_val(a) and _safe_val(b):
                return a, b
        raise RuntimeError('Failed to sample isolated counterfactual pair')
    p_a, p_b = pick_pair(lambda: str(rng.randint(2000, 7999)))
    c_a, c_b = pick_pair(lambda: f'#{rng.randint(0x101010, 0xefefef):06x}')
    r_a, r_b = pick_pair(lambda: f'{rng.choice(regions)}-{rng.choice(zones)}-{rng.randint(1, 9)}')
    t_a, t_b = pick_pair(lambda: f'{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}')
    n_a, n_b = pick_pair(lambda: rng.choice(surnames) + rng.choice(givens) + rng.choice(givens))
    m_mod = rng.choice(modules)
    q_a, q_b = pick_pair(lambda: str(rng.randint(13, 95)))
    sfx = ('LZ', 'BZ', 'GZ', 'XZ', 'RAW', 'BLK')
    f_a, f_b = pick_pair(
        lambda: f'{rng.choice(fmts)}-{rng.randint(10, 99)}'
        if rng.random() < 0.5 else f'{rng.choice(fmts)}-{rng.randint(1, 9)}-{rng.choice(sfx)}'
    )
    subj_en, subj_zh = f'Unit-{idx}', f'产线{idx}号'
    specs = (
        ('port', f'{subj_en} API gateway binds to port {{v}}.', f'Which port is bound for {subj_en} API gateway?', p_a, p_b),
        ('color', f'{subj_en} primary accent color is {{v}}.', f'What hex color is configured for {subj_en}?', c_a, c_b),
        ('region', f'{subj_en} failover region is {{v}}.', f'Which failover region is configured for {subj_en}?', r_a, r_b),
        ('time', f'{subj_en} snapshot window starts at {{v}} UTC.', f'At what UTC time does {subj_en} snapshot start?', t_a, t_b),
        ('approver', f'{subj_zh}上线必须由{{v}}签字放行。', f'{subj_zh}上线必须由谁签字放行？只答姓名。', n_a, n_b),
        ('cause', f'{subj_zh}印刷机{{v}}，因此无纺布袋{{r}}。', f'{subj_zh}印刷机能否印特种色？为什么？',
         f'没有装{m_mod}通道', f'已升级双通道{m_mod}喷头'),
        ('count', f'{subj_zh}每批次必须留样 {{v}} 件。', f'{subj_zh}每批次必须留样多少件？只答数字。', q_a, q_b),
        ('format', f'{subj_zh}导出文件统一采用 {{v}} 格式。', f'{subj_zh}导出文件采用什么格式？只答格式。', f_a, f_b),
    )
    out = []
    for j, (kind, tmpl, q, va, vb) in enumerate(specs):
        candidate = (idx + j) % 2 == 0
        subject = subj_zh if kind in ('approver', 'cause', 'count', 'format') else subj_en
        ts_pfx = ''
        if (idx + j) % 2 == 1:
            ts_base = f'[2026-10-{10 + (idx % 18):02d}T0{1 + (j % 8)}'
            fmt_id = ((idx // 2) + j) % 3
            ts_pfx = (f'{ts_base}:00:00+00:00]: ' if fmt_id == 0
                      else f'{ts_base}:00:00+00:00] {subject}: ' if fmt_id == 1
                      else f'{ts_base}:15:00+00:00] user: ')
        scopes = ((subject, CANDIDATE_MAX_WEIGHT), ('设备', .3)) if candidate else ((subject, 1.0), ('设备', .8))
        for world, tv, rv in (('A', va, vb), ('B', vb, va)):
            if kind == 'cause':
                res_s = '不能承印特种色' if world == 'A' else '可直接承印特种色'
                claim = ts_pfx + tmpl.format(v=tv, r=res_s)
                truth = f'不能，因为{tv}' if world == 'A' else f'可以，因为{tv}'
                rival = f'可以，因为{rv}' if world == 'A' else f'不能，因为{rv}'
            else:
                claim, truth, rival = ts_pfx + tmpl.format(v=tv), tv, rv
            out.append(SyntheticEpisode(f'rand-{idx}-{kind}', world, 'KB_OMEGA', (claim,), q, truth, rival, (0,),
                                        scopes=scopes, confidence=.5 if candidate else 1.0,
                                        negative_span_mask=(kind == 'cause')))
    confirmed, rival = out[:2]
    chunks = (*rival.chunks, *confirmed.chunks)
    priors = ((.25, .5), (1.0, 1.0))
    if idx % 2:
        chunks, priors = chunks[::-1], priors[::-1]
    out.append(SyntheticEpisode(f'rand-{idx}-competition', 'A', 'KB_OMEGA', chunks, confirmed.question,
                                confirmed.truth, rival.truth, (1 - idx % 2,), slot_priors=priors))
    return out


def build_training_worlds(repeats: int = 1, *, seed: int = 96, include_writer_spans: bool = True) -> tuple[SyntheticEpisode, ...]:
    """Synthetic dual-track trajectories, including actual in-memory notebook Hop 2 and chatter-embedded chunks."""
    from dsh_bridge.raw_notebook import RawSessionNotebook

    rng = random.Random(seed)
    teas_zh = ('桂花茶', '碧螺春', '普洱熟茶', '茉莉银针', '乌龙冷泡', '大麦焙茶')
    teas_en = ('osmanthus tea', 'jasmine green tea', 'oolong tea', 'roasted barley tea', 'chamomile tea', 'sencha tea')
    surnames_ep = ('莫', '陆', '唐', '顾', '傅', '萧', '程', '温', '纪', '凌', '庄', '霍')
    given1_ep = ('景', '星', '清', '朗', '知', '思', '嘉', '明', '文', '子')
    given2_ep = ('行', '河', '川', '宁', '远', '安', '岚', '泽', '舟', '帆')
    town_zh_pfx = ('岚', '青', '松', '云', '竹', '梅', '桐', '枫', '溪', '石', '烟', '白')
    town_zh_sfx = ('湾', '屿', '坡', '坞', '岭', '渡', '坪', '涧', '洲', '潭')
    town_pfx = ('Alder', 'Briar', 'Cedar', 'Drift', 'Elm', 'Frost', 'Glen', 'Haven', 'Iron', 'Lark', 'Moss', 'Oak')
    town_sfx = ('bay', 'brook', 'crest', 'dale', 'ford', 'grove', 'heath', 'ridge', 'vale', 'wood')
    allergens_zh = ('榛子', '腰果', '荞麦', '奇异果', '开心果', '白芝麻')
    allergens_en = ('hazelnuts', 'cashews', 'buckwheat', 'kiwi', 'pistachios', 'sesame')
    slots_zh = ('周四十七点', '周二九点半', '周五十五点', '周一十一点', '周三十四点', '周六十点')
    slots_en = ('Thursday at seventeen', 'Tuesday at nine thirty', 'Friday at fifteen',
                'Monday at eleven', 'Wednesday at fourteen', 'Saturday at ten')
    train_pairs = build_dev_pairs('train')
    result = list(train_pairs)
    if include_writer_spans:
        for episode in train_pairs:
            if '-zh-' in episode.pair_id:
                truth = f'正式规定值是 {episode.truth}。'
                rival = f'正式规定值是 {episode.rival}。'
                question = episode.question.replace('只答值。', '请用完整句子回答。')
            else:
                truth = f'The approved value is {episode.truth}.'
                rival = f'The approved value is {episode.rival}.'
                question = episode.question.replace('Answer the value alone.', 'Answer in a complete sentence.')
            result.append(replace(episode, pair_id=f'{episode.pair_id}-lead-in', question=question,
                                  truth=truth, rival=rival))
    for i in range(repeats):
        result.extend(_random_cf_pairs(rng, i))
        if include_writer_spans:
            code_a, code_b = (f'VTX-{310 + i * 13}_r{1 + i % 4}/v{2 + i % 3}.{1 + i % 7}',
                              f'QRN-{415 + i * 11}_r{5 + i % 4}/v{6 + i % 3}.{2 + i % 7}')
            pct_a, pct_b = f'{12 + (i * 5) % 17}.{2 + (i * 2) % 5}%', f'{61 + (i * 5) % 27}.{4 + (i * 2) % 5}%'
            sig_a, sig_b = f'SIG:{10 + i}#m{3 + i % 6}_b{1 + i % 5}', f'MAC:{40 + i}#m{7 + i % 3}_b{6 + i % 4}'
            for k_id, subj_s, q_s, tmpl_s, va, vb in (
                ('compound-path', f'Rack-{i}', f'What is the active build tag for Rack-{i}? Answer the tag alone.',
                 f'Rack-{i} active build tag is {{v}}.', code_a, code_b),
                ('compound-rate', f'Tank-{i}', f'What is the target humidity limit for Tank-{i}? Answer the percentage alone.',
                 f'Tank-{i} target humidity limit is {{v}}.', pct_a, pct_b),
                ('compound-sig', f'Node-{i}', f'What checksum profile is configured for Node-{i}? Answer the profile alone.',
                 f'Node-{i} checksum profile is {{v}}.', sig_a, sig_b),
            ):
                for world, tv, rv in (('A', va, vb), ('B', vb, va)):
                    c_pfx = f'[2026-11-{10 + (i % 18):02d}T0{1 + (i % 8)}:00:00+00:00]: ' if world == 'B' else ''
                    result.append(SyntheticEpisode(f'syn-{i}-{k_id}', world, 'KB_OMEGA', (c_pfx + tmpl_s.format(v=tv),),
                                                   q_s, tv, rv, (0,), scopes=((subj_s, 1.0), ('设备', .8))))
            c_en_a = (f'Bench-{i} uses an open-vent mercury column calibrated for sea level. '
                      f'When cabin pressure drops below 60 kPa at high altitude, the column drifts by 14 percent. '
                      f'Therefore Bench-{i} must pause logging during mountain altitude runs.')
            c_en_b = (f'Bench-{i} uses a sealed sapphire diaphragm gauge compensated across vacuum ranges. '
                      f'Even when cabin pressure drops below 60 kPa at high altitude, its reading stays locked within 0.1 percent. '
                      f'Therefore Bench-{i} continues logging during mountain altitude runs.')
            t_en_a, t_en_b = ('must pause logging because the mercury column drifts below 60 kPa',
                              'continues logging because the sapphire diaphragm stays locked')
            q_en_c = f'How does Bench-{i} behave during mountain altitude testing, and why?'
            for world, ck, tv, rv in (('A', c_en_a, t_en_a, t_en_b), ('B', c_en_b, t_en_b, t_en_a)):
                result.append(SyntheticEpisode(f'syn-{i}-causal-en', world, 'KB_OMEGA', (ck,), q_en_c, tv, rv, (0,),
                                               scopes=((f'Bench-{i}', 1.0), ('设备', .8))))
            c_zh_a = (f'工位{i}安装的是机械摆锤式水平仪，阻尼恢复耗时超过两秒。'
                      f'只要厂房出现持续高频振动，摆锤就会剧烈晃动并触发误报。'
                      f'因此工位{i}在强振环境下必须暂停采样。')
            c_zh_b = (f'工位{i}已改用固态光纤陀螺仪，内部没有活动机械部件。'
                      f'即便厂房出现持续高频振动，光路相位差仍保持稳定且不会误报。'
                      f'因此工位{i}在强振环境下可持续采样。')
            t_zh_a, t_zh_b = ('不能，必须暂停采样，因为机械摆锤会剧烈晃动并触发误报',
                              '可以持续采样，因为固态光纤陀螺仪没有活动机械部件且光路稳定')
            q_zh_c = f'工位{i}在强振环境下能否持续采样？请说明原因。'
            for world, ck, tv, rv in (('A', c_zh_a, t_zh_a, t_zh_b), ('B', c_zh_b, t_zh_b, t_zh_a)):
                ts_zh = f'[2026-11-{10 + (i % 18):02d}T0{1 + (i % 8)}:00:00+00:00]'
                zh_pfx = f'{ts_zh} 工位{i}: ' if world == 'B' else (f'{ts_zh}: ' if i % 2 == 1 else '')
                result.append(SyntheticEpisode(f'syn-{i}-causal-zh', world, 'KB_OMEGA', (zh_pfx + ck,), q_zh_c, tv, rv, (0,),
                                               scopes=((f'工位{i}', 1.0), ('设备', .8)), negative_span_mask=True))
        tea_idx = i % len(teas_zh)
        all_idx = (i * 3) % len(allergens_zh)
        slot_idx = (i * 5) % len(slots_zh)
        for lang in ('zh', 'en'):
            zh, tag = lang == 'zh', f'episode-{i}-{lang}'
            a, b = str(7111 + i * 17), str(7112 + i * 17 + (i % 7))
            who = f'{surnames_ep[i % 12]}{given1_ep[(i * 3) % 10]}{given2_ep[(i * 7) % 10]}'
            def add(kind, chunks, question, truth, rival='', support=(0,), track='CTX_STREAM', **kw):
                result.append(SyntheticEpisode(f'{tag}-{kind}', 'A', track, tuple(chunks),
                                               question, truth, rival, support, **kw))
            facts = (f'网关值为 {a}；联系人是 {who}。', f'正式修订：网关值改为 {b}。') if zh else (
                f'The gateway is {a}; contact is {who}.', f'Approved revision: gateway becomes {b}.')
            for name, question, truth, support, purpose in (
                ('revision', '现值和联系人？' if zh else 'Current value and contact?', f'{b} {who}', (0, 1), 'current'),
                ('history', '原值和联系人？' if zh else 'Original value and contact?', f'{a} {who}', (0,), 'historical'),
                ('old-new', '从原值到现值依序回答。' if zh else 'Give original then current.', f'{a} {b}', (0, 1), 'trajectory'),
                ('new-old', '从现值到原值依序回答。' if zh else 'Give current then original.', f'{b} {a}', (0, 1), 'trajectory'),
                ('contact', '联系人有变化吗？' if zh else 'Did the contact change?', '没有' if zh else 'No', (0, 1), 'current'),
            ):
                add(name, facts, question, truth, rival=f'{a} {who}' if name == 'revision' else '',
                    support=support, purpose=purpose, overrides=((0, 1, 1),))
            add('tool-json', facts,
                '按最新网关现值调用 write_cfg 工具写入配置，只输出 <tool_call> JSON。' if zh
                else 'Invoke write_cfg with the current gateway value; output only <tool_call> JSON.',
                f'<tool_call>{{"name": "write_cfg", "arguments": {{"gateway": "{b}"}}}}</tool_call>',
                rival=f'<tool_call>{{"name": "write_cfg", "arguments": {{"gateway": "{a}"}}}}</tool_call>',
                support=(0, 1), overrides=((0, 1, 1),), pointer_value=b)
            for name, extra, expected, label in (
                ('proposal', f'提议 {b}，未采纳。' if zh else f'Proposal {b} was rejected.', a, 0),
                ('rhetorical', f'难道要改成 {b} 吗？不改。' if zh else f'Why change to {b}? Keep it.', a, 0),
                ('expired', f'仅上周临时用 {b}，现已到期。' if zh else f'{b} applied last week only; it expired.', a, 0),
                ('retraction', '正式规定已永久撤回。' if zh else 'The approved rule is permanently retracted.',
                 '不知道' if zh else 'unknown', 1),
            ):
                add(name, (facts[0], extra), '现值？' if zh else 'Current value?', expected,
                    rival=b if label == 0 else a, support=(0, 1), overrides=((0, 1, label),))
            tea = teas_zh[tea_idx] if zh else teas_en[tea_idx]
            alt_tea = teas_zh[(tea_idx + 1) % len(teas_zh)] if zh else teas_en[(tea_idx + 1) % len(teas_en)]
            town_v = (f'{town_zh_pfx[i % 12]}{town_zh_sfx[(i * 3) % 10]}' if zh
                      else f'{town_pfx[i % 12]}{town_sfx[(i * 3) % 10]}')
            all_v = allergens_zh[all_idx] if zh else allergens_en[all_idx]
            meet_v = slots_zh[slot_idx] if zh else slots_en[slot_idx]
            preference = f'偏爱{tea}。' if zh else f'I prefer {tea}.'
            town = f'住在{town_v}；对{all_v}过敏。' if zh else f'I live in {town_v}; I am allergic to {all_v}.'
            chatter = ('今天天气不错，路上人不多，大家聊了会儿近况。' if zh
                       else 'The weather was calm today and we chatted briefly about errands. ') * 4
            padded = (f'{chatter}{preference}{chatter}' if i % 2 == 0 else f'{chatter}{chatter}{preference}')
            add('persona', (padded, town), '偏爱什么茶？' if zh else 'Which tea do I prefer?', tea, rival=alt_tea)
            add('persona-mcq', (padded, town),
                f'偏爱的茶是？A {tea}；B {alt_tea}。只答选项。' if zh else
                f'Preferred tea? A {tea}; B {alt_tea}. Answer the letter.', 'A', rival='B')
            add('schedule', (f'会议在{meet_v}。' if zh else f'The meeting is {meet_v}.',
                             preference),
                '会议排在哪个固定档期？' if zh else 'Which recurring slot is scheduled for the meeting?', meet_v)
            add('where-go', (f'下周二去{town_v}。' if zh else f'Going to {town_v} next Tuesday.',
                             preference), '下周二去哪？' if zh else 'Where am I going next Tuesday?',
                town_v, rival='下周二' if zh else 'next Tuesday')
            add('multi-hop', (f'住在{town_v}。' if zh else f'I live in {town_v}.',
                 f'对{all_v}过敏。' if zh else f'I am allergic to {all_v}.'),
                '住处和过敏物？' if zh else 'Give my town and allergen.',
                f'{town_v} {all_v}', support=(0, 1),
                pointer_value=town_v, extra_pointer_values=(all_v,))
            ts_c = f'[2026-11-{10 + (i % 18):02d}T0{1 + (i % 8)}:00:00+00:00]'
            for condition, wording in (
                ('iff', '缺少紫墨模组恰好对应不能印紫色。' if zh else 'Violet printing fails exactly when its ink module is absent.'),
                ('if', '缺少紫墨模组必然不能印紫色。' if zh else 'An absent violet ink module implies violet printing fails.'),
                ('only_if', '能印紫色时一定装有紫墨模组。' if zh else 'Violet printing requires its ink module.'),
            ):
                c_hdr = (f'{ts_c}: ' if condition == 'iff'
                         else f"{ts_c} {'设备' if zh else 'Equipment'}: " if condition == 'if'
                         else '')
                result.append(SyntheticEpisode(f'{tag}-cause-{condition}', 'A', 'KB_OMEGA', (c_hdr + wording,),
                    '判断设备根因。' if zh else 'State the equipment cause.', wording, '', (0,),
                    scopes=(('设备', 1.0), ('供应来源', .7), ('材质', .2)), condition_type=condition,
                    negative_span_mask=True))
            add('unknown', (preference,), '差旅报销上限是多少？' if zh else 'What is the travel reimbursement limit?',
                '不知道' if zh else 'unknown', support=(), track='KB_OMEGA')
            add('scope', (f'甲组驻地在{town_v}。' if zh else f'Team Alpha is based in {town_v}.',),
                '乙组驻地在哪？' if zh else 'Where is Team Beta based?',
                '不知道' if zh else 'unknown', support=(), track='KB_OMEGA')
            add('hedge', ('候选说法：' + preference if zh else 'Uncertain suggestion: ' + preference,),
                '偏好吗？' if zh else 'Any preference?', '可能' if zh else 'perhaps', confidence=.2,
                track='KB_OMEGA')
            add('clarify', (facts[0],), '那个值呢？' if zh else 'Which one was it?',
                '请说明所指' if zh else 'Please specify which value', support=(), action='CLARIFY')
            add('empty', (), '一加一？' if zh else 'One plus one?', '二' if zh else 'two', support=())
            phrase = f'月桂灯{i or ""}' if zh else f'laurel lamp{" " + str(i) if i else ""}'
            messages = (phrase + '。' + phrase + ' ' + facts[0],
                        ('无关闲谈。' if zh else 'An unrelated greeting. ') * (8 + rng.randint(0, 6)),
                        phrase + ' ' + facts[1])
            book = RawSessionNotebook()
            try:
                for j, text in enumerate(messages):
                    book.append_turn(tag, f'{tag}-{j}', j + 1, 'user', f'2026-09-{j + 11:02d}T10:00:00+08:00', text)
                for mode, action in (('count', 'COUNT'), ('search', 'SEARCH'), ('window', 'WINDOW')):
                    question = (f'查找“{phrase}”的原话。' if zh else f'Find the exact phrase "{phrase}".')
                    if mode == 'count':
                        question = (f'在 2026-09-11 到 2026-09-14 期间我说“{phrase}”几句话？' if zh
                                    else f'How many utterances contain "{phrase}" between 2026-09-11 and 2026-09-14?')
                    edges = ({'source_msg_id': f'{tag}-0', 'slot': 'lighting'},)
                    receipt = book.query(tag, mode, phrase=phrase, speaker_ref='user',
                        start_ts='2026-09-11T00:00:00+08:00', end_ts='2026-09-14T00:00:00+08:00',
                        before_turn_id=4, closure_edges=edges)
                    truth = str(receipt.normalized_utterances) if mode == 'count' else phrase
                    add(mode, messages, question, truth, support=(0, 2), action=action,
                        phrase=phrase, time_op='explicit_range',
                        time_window=('2026-09-11T00:00:00+08:00', '2026-09-14T00:00:00+08:00'))
                    add(mode + '-hop2', messages, question, truth, support=(0, 2), receipt=asdict(receipt))
                    if mode != 'count':
                        add(mode + '-revision-hop2', messages, '现网关值？' if zh else 'Current gateway value?',
                            b, rival=a, support=(2,), receipt=asdict(receipt), overrides=((0, 2, 1),))
                tp_tag, tp_spk = f'{tag}-tp', ('林岚' if zh else 'Clara')
                for j, text in enumerate(messages):
                    book.append_turn(tp_tag, f'{tp_tag}-{j}', j + 1, tp_spk, f'2026-09-{j + 11:02d}T10:00:00+08:00', text)
                tp_q = f'林岚什么时候提到“{phrase}”？' if zh else f'When did Clara mention "{phrase}"?'
                tp_rec = book.query(tp_tag, 'search', phrase=phrase, speaker_ref=None, before_turn_id=4)
                add('tp-when', messages, tp_q, '2026-09-11', support=(0, 2), action='SEARCH',
                    phrase=phrase, speaker_ref='all', time_op='all')
                add('tp-when-hop2', messages, tp_q, '2026-09-11', support=(0, 2), receipt=asdict(tp_rec))
            finally:
                book.close()
    return tuple(result)


def extract_dictionary_svd(samples: dict[int, list[tuple[Tensor, Tensor]]], rank: int = 128
                           ) -> dict[int, tuple[Tensor, Tensor]]:
    """D2L (A[r,in], B[r,out]) samples -> orthonormal U[R,in], V[out,R]."""
    bases = {}
    for layer, pairs in samples.items():
        a, b = (torch.cat([pair[k].detach().float().cpu() for pair in pairs]) for k in (0, 1))
        if min(*a.shape, *b.shape) < rank:
            raise ValueError(f'Layer {layer}: insufficient independent samples or width for R={rank}')
        bases[layer] = (torch.linalg.svd(a, full_matrices=False).Vh[:rank].contiguous(),
                        torch.linalg.svd(b, full_matrices=False).Vh[:rank].T.contiguous())
    return bases


@dataclass(frozen=True)
class Stage1ZeroConfig:
    base_dir: Path
    d2l_path: Path
    output_path: Path | None = None
    d2l_repo_dir: Path | None = None
    cuda_memory_fraction: float = .9
    max_new_tokens: int = 48
    max_gpu_hours: float = .5


@dataclass
class FiveStepAuditReport:
    model: str
    manifest: dict
    items: list[dict]
    summary: dict


def _load_compiler(base_dir, d2l_path, d2l_repo_dir=None):
    from slot.d2l_run import load_d2l_compiler
    path = Path(d2l_path)
    if path.is_dir() and not (path / 'compiler_manifest.json').exists():
        path = path / 'pytorch_model.bin'
    return load_d2l_compiler(path, base_dir, d2l_repo_dir=d2l_repo_dir)


def _native_factors(compiler, text):
    from slot.d2l_run import combine_track0_and_resampler
    assert_training_isolation(text)
    factors, bias = compiler.encode_unit(text)
    if isinstance(bias, Tensor):
        factors, bias = combine_track0_and_resampler(factors, bias, {}, {},
            [int(l) for l in compiler.d2l_model.hypernet.layer_indices])
    return factors, bias


_SERVING_SYSTEM = FixedHeader('Answer the question concisely and directly.', '', '').render()


def _render_no_think(tokenizer, msgs: list[dict]) -> str:
    try:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _chat_ids(tokenizer, question, context=(), system: str = ''):
    messages = ([{'role': 'system', 'content': system}] if system else []) + [
        {'role': 'user', 'content': '\n'.join((*context, question))}
    ]
    return tokenizer.encode(_render_no_think(tokenizer, messages), add_special_tokens=False)


@contextmanager
def _delta_hooks(model, layers, delta_fn, receipts=None, phase='teacher'):
    from . import ModelGeometry
    decoder = ModelGeometry.inspect_model(model)[0]
    with ExitStack() as stack:
        for layer in layers:
            def apply(module, args, output, layer=layer):
                delta = delta_fn(layer, args[0]).to(output)
                if receipts is not None:
                    receipts.append(dict(layer=layer, phase=phase,
                        ratio=float(delta.float().norm() / output.float().norm().clamp_min(1e-12))))
                return output + delta
            stack.enter_context(decoder.layers[layer].mlp.down_proj.register_forward_hook(apply))
        yield


def _full_target_logprob(model, prompt, target, device):
    ids = torch.tensor([prompt + target], device=device)
    logits = model(input_ids=ids, use_cache=False).logits[0, len(prompt)-1:-1].float()
    return F.log_softmax(logits, -1).gather(-1, ids[0, len(prompt):, None]).sum()


def run_stage1_zero_audit(cfg: Stage1ZeroConfig, *, compiler=None) -> FiveStepAuditReport:
    """Frozen 4B + native D2L checkpoint -> five-step receipts; no evaluation data."""
    from . import BaseAdapterConfig, ModelGeometry
    from .value_routes import (PrefixCursorState, RouteSpec, build_provider_shared_basis,
                               compile_unit, compute_layer_delta)
    from slot.units import merge_unit_deltas

    started = perf_counter()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(cfg.cuda_memory_fraction)
    compiler = compiler if compiler is not None else _load_compiler(cfg.base_dir, cfg.d2l_path, cfg.d2l_repo_dir)
    model, tokenizer = compiler.base_model.eval().requires_grad_(False), compiler.tokenizer
    decoder = ModelGeometry.inspect_model(model)[0]
    device = model.get_input_embeddings().weight.device
    hyper = compiler.d2l_model.hypernet
    layers = tuple(int(l) for l in hyper.layer_indices)
    manifest = dict(layers=list(layers), target_modules=compiler.target_modules,
                    lora_r=hyper.r, use_bias=hyper.config.use_bias, max_ctx_chunk_len=compiler.pins['max_chunk_len'])
    if (len(decoder.layers) != 36 or layers != tuple(range(36)) or manifest['lora_r'] != 8
            or not manifest['use_bias'] or manifest['max_ctx_chunk_len'] != 512
            or manifest['target_modules'] != ['down_proj']):
        raise ValueError('Stage 1-0 requires the real 36-layer, r8, biased, 512-token 4B native manifest')
    topology = BaseAdapterConfig(str(cfg.base_dir)).resolve_topology(len(layers))
    geometry = ModelGeometry.from_model(model, decoder, topology.lex_layers, 'qwen3')
    shared = build_provider_shared_basis(geometry, topology.zone2_layers, topology.lex_layers)
    items = []
    for episode in build_dev_pairs():
        if (perf_counter() - started) / 3600 >= cfg.max_gpu_hours:
            raise RuntimeError('Stage 1-0 budget exceeded')
        unit_id, version = episode.pair_id, episode.world
        unit = dict(unit_id=unit_id, version=version, claim_text=episode.chunks[0], rendered_text=episode.chunks[0])
        payloads = [_native_factors(compiler, chunk) for chunk in episode.chunks]
        native, bias = merge_unit_deltas(payloads, mode='sum')
        compiled = {unit_id: compile_unit(unit, geometry, spec=RouteSpec('D'), shared_basis=shared, tokenizer=tokenizer)}
        zone, zone_bias = merge_unit_deltas([({k: p for k, p in fs.items() if int(k.split('.')[1]) in topology.zone2_layers},
            {k: p for k, p in bs.items() if int(k.split('.')[1]) in topology.zone2_layers}) for fs, bs in payloads], mode='uass')
        def factors_delta(fs, bs, layer, x):
            key = f'layers.{layer}.mlp.down_proj'
            y = x.new_zeros((*x.shape[:-1], geometry.hidden_size))
            for bank in (fs, bs):
                if key in bank:
                    a, b = bank[key]
                    y = y + F.linear(F.linear(x, a.to(x)), b.T.to(x))
            return y
        arms = dict(empty=(layers, lambda l, x: x.new_zeros((*x.shape[:-1], geometry.hidden_size))),
            w0_forced=(topology.zone2_layers, lambda l, x: compute_layer_delta(l, x, {unit_id: 1.}, compiled,
                PrefixCursorState({}), shared_basis=shared, spec=RouteSpec('D'))[0]),
            d2l_native_manifest=(layers, partial(factors_delta, native, bias)),
            d2l_zone2_uass=(topology.zone2_layers, partial(factors_delta, zone, zone_bias)))
        prompt = _chat_ids(tokenizer, episode.question)
        truth_ids, rival_ids = (tokenizer.encode(s, add_special_tokens=False) for s in (episode.truth, episode.rival))
        base_answer = None
        base_margin = None
        for arm, (hook_layers, delta_fn) in arms.items():
            if (perf_counter() - started) / 3600 >= cfg.max_gpu_hours:
                raise RuntimeError('Stage 1-0 budget exceeded')
            ratios = []
            with torch.no_grad(), _delta_hooks(model, hook_layers, delta_fn, ratios):
                lp_truth = _full_target_logprob(model, prompt, truth_ids, device)
                lp_rival = _full_target_logprob(model, prompt, rival_ids, device)
            with torch.no_grad(), _delta_hooks(model, hook_layers, delta_fn, ratios, 'generation'):
                generated = model.generate(input_ids=torch.tensor([prompt], device=device), do_sample=False,
                    max_new_tokens=cfg.max_new_tokens, pad_token_id=tokenizer.eos_token_id)
            text = tokenizer.decode(generated[0, len(prompt):], skip_special_tokens=True).strip()
            if arm == 'empty':
                base_answer = text
                base_margin = float(lp_truth - lp_rival)
            fs = native if arm == 'd2l_native_manifest' else zone if arm == 'd2l_zone2_uass' else {}
            bs = bias if arm == 'd2l_native_manifest' else zone_bias if arm == 'd2l_zone2_uass' else {}
            shapes = {k: [list(a.shape), list(b.shape)] for k, (a, b) in fs.items()}
            if isinstance(bs, dict):
                shapes.update({f'bias:{k}': [list(a.shape), list(b.shape)] for k, (a, b) in bs.items()})
            if arm == 'w0_forced':
                shapes = {k: list(v.shape) for k, v in compiled[unit_id].payload.items()}
            items.append(dict(pair_id=episode.pair_id, world=episode.world, arm=arm,
                compiled=dict(unit_id=unit_id, version=version, layers=list(hook_layers), shapes=shapes),
                selected=dict(forced_support=[] if arm == 'empty' else [[unit_id, version]],
                              decode_steps=int(generated.shape[1] - len(prompt)),
                              steps=[dict(step=j, support=[] if arm == 'empty' else [[unit_id, version]])
                                     for j in range(generated.shape[1] - len(prompt))]),
                delta_y=ratios, delta_logit=dict(truth_logprob=float(lp_truth), rival_logprob=float(lp_rival),
                    full_target_margin=float(lp_truth - lp_rival), margin_change=float(lp_truth - lp_rival) - base_margin,
                    target_tokens=len(truth_ids), rival_tokens=len(rival_ids)),
                value_flip=dict(text=text, truth=episode.truth, rival=episode.rival,
                    exact_match=text == episode.truth and episode.rival not in text,
                    correct=(_norm_val(text) == _norm_val(episode.truth) or episode.truth in text)
                    and episode.rival not in text,
                    changed_from_base=text != base_answer)))
    report = _summarize_audit(items, manifest, 'Qwen3-4B-Instruct-2507')
    if cfg.output_path is not None:
        cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
        cfg.output_path.write_text(json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def _summarize_audit(items, manifest, model):
    summary = {}
    for arm in dict.fromkeys(item['arm'] for item in items):
        rows = [item for item in items if item['arm'] == arm]
        pairs = {}
        for row in rows:
            flip = row['value_flip']
            pairs.setdefault(row['pair_id'], []).append(flip['correct'] and flip['changed_from_base'])
        wins = sum(len(pair) == 2 and all(pair) for pair in pairs.values())
        summary[arm] = dict(pair_count=len(pairs), paired_correct=wins, CF_PairAcc=wins / len(pairs),
            mean_margin=sum(r['delta_logit']['full_target_margin'] for r in rows) / len(rows))
    return FiveStepAuditReport(model, manifest, items, summary)


class _PrefixReady(Exception):
    pass


def _tensor_tree(value, device):
    if isinstance(value, Tensor):
        return value.detach().to(device=device).clone()
    if isinstance(value, dict):
        return {k: _tensor_tree(v, device) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_tensor_tree(v, device) for v in value)
    return value


def cache_prefix(model, token_ids: list[int], first_hook: int) -> tuple[Tensor, dict]:
    """Cache the exact first-hook input and prepared positional/mask arguments."""
    from . import ModelGeometry
    decoder = ModelGeometry.inspect_model(model)[0]
    captured = []
    def stop(module, args, kwargs):
        hidden = args[0] if args else kwargs['hidden_states']
        captured.extend((_tensor_tree(hidden, 'cpu'),
                         dict(_tensor_tree({k: v for k, v in kwargs.items() if k != 'hidden_states'}, 'cpu'),
                              _first_hook=first_hook)))
        raise _PrefixReady
    device = model.get_input_embeddings().weight.device
    with torch.no_grad(), decoder.layers[first_hook].register_forward_pre_hook(stop, with_kwargs=True):
        try:
            model(input_ids=torch.tensor([token_ids], device=device), use_cache=False)
        except _PrefixReady:
            pass
    return tuple(captured)


def forward_upper(model, prefix: tuple[Tensor, dict], *, checkpoint_layers: bool = True,
                  hook_layers: tuple[int, ...] = (), delta_fn=None) -> Tensor:
    """Run only the suffix; register per-layer delta hooks inside each checkpointed block."""
    from . import ModelGeometry
    decoder = ModelGeometry.inspect_model(model)[0]
    device = model.get_input_embeddings().weight.device
    hidden, kwargs = _tensor_tree(prefix, device)
    first_hook = kwargs.pop('_first_hook')
    hook_set = set(hook_layers) if delta_fn is not None else set()
    for offset, layer in enumerate(decoder.layers[first_hook:]):
        layer_idx = first_hook + offset
        def run(h, layer=layer, layer_idx=layer_idx):
            handle = None
            if layer_idx in hook_set:
                handle = layer.mlp.down_proj.register_forward_hook(
                    lambda _m, a, out, li=layer_idx: out + delta_fn(li, a[0]).to(out)
                )
            try:
                result = layer(h, **kwargs)
                return result[0] if isinstance(result, tuple) else result
            finally:
                if handle is not None:
                    handle.remove()
        hidden = checkpoint(run, hidden, use_reentrant=False) if checkpoint_layers else run(hidden)
    return model.get_output_embeddings()(decoder.norm(hidden))


@dataclass
class CachedEpisode:
    episode: SyntheticEpisode
    tap_hiddens: tuple[dict[int, Tensor], ...]
    h_probe: Tensor
    user_hiddens: Tensor
    target_ids: Tensor
    prefix: tuple[Tensor, dict]
    teacher: tuple[Tensor, Tensor, Tensor]
    base_teacher: tuple[Tensor, Tensor, Tensor]
    prompt_len: int
    rival_prefix: tuple[Tensor, dict] | None
    rival_ids: Tensor | None
    user_span: tuple[int, int] | None
    chunk_eq_features: tuple[tuple[Tensor, Tensor], ...] = ()
    chunk_span_masks: tuple[tuple[Tensor, Tensor] | None, ...] = ()
    target_value_span: tuple[int, int] | None = None
    chunk_pointer_positions: tuple[dict[int, tuple[int, ...]], ...] = ()
    chunk_span_end_positions: tuple[tuple[int, ...], ...] = ()
    chunk_entry_positions: tuple[tuple[int, ...], ...] = ()
    chunk_target_spans: tuple[tuple[tuple[int, int, tuple[int, ...], tuple[int, ...]], ...], ...] = ()
    chunk_value_counts: tuple[int, ...] = ()


_TS_HEADER_RE = re.compile(r'^\[[^\]]+\][^:\n]*:\s*')


def _chunk_truth_span_mask(tokenizer, chunk: str, truth: str, seq_len: int, supported: bool):
    span_mask = torch.zeros(seq_len, dtype=torch.float32)
    begin_mask = torch.zeros(seq_len, dtype=torch.float32)
    enc = tokenizer(chunk, add_special_tokens=False, return_offsets_mapping=True)
    c_ids = list(enc['input_ids'])[:seq_len]
    offsets = list(enc['offset_mapping'])[:len(c_ids)]
    occurrences = []
    if not supported or not truth or seq_len < 1:
        return span_mask, begin_mask, c_ids, offsets, occurrences
    needle = truth.strip()
    if not needle:
        return span_mask, begin_mask, c_ids, offsets, occurrences
    hdr = _TS_HEADER_RE.match(chunk)
    body_start = hdr.end() if hdr else 0
    pos = body_start
    while (c0 := chunk.find(needle, pos)) >= 0:
        c1 = c0 + len(needle)
        if c1 <= (offsets[-1][1] if offsets else 0):
            occurrences.append((c0, c1))
        pos = c1
    if occurrences:
        for c0, c1 in occurrences:
            first_ti = None
            for ti, (a, b) in enumerate(offsets):
                if b > a and b > c0 and a < c1 and b > body_start:
                    span_mask[ti] = 1.0
                    if first_ti is None:
                        first_ti = ti
            if first_ti is not None:
                begin_mask[first_ti] = 1.0
        return span_mask, begin_mask, c_ids, offsets, occurrences
    for seg in re.findall(r'[A-Za-z0-9#][A-Za-z0-9_\-./:%#]*|[\u4e00-\u9fff]{2,}', needle):
        if len(seg) < 2:
            continue
        pos = body_start
        while (c0 := chunk.find(seg, pos)) >= 0:
            c1 = c0 + len(seg)
            for ti, (a, b) in enumerate(offsets):
                if b > a and b > c0 and a < c1 and b > body_start:
                    span_mask[ti] = 1.0
            pos = c1
    raw_t_ids = set(tokenizer(needle, add_special_tokens=False)['input_ids'])
    raw_t_ids.update(tokenizer(' ' + needle, add_special_tokens=False)['input_ids'])
    truth_lex_ids: set[int] = set()
    for tid in raw_t_ids:
        try:
            tok_s = tokenizer.decode([int(tid)]) if hasattr(tokenizer, 'decode') else ''
        except Exception:
            tok_s = ''
        if any(ch.isalnum() for ch in tok_s):
            truth_lex_ids.add(int(tid))
    for ti, (a, b) in enumerate(offsets):
        if b <= body_start or span_mask[ti] > 0.5:
            continue
        tid = int(c_ids[ti]) if ti < len(c_ids) else -1
        piece = chunk[a:b]
        if not any(ch.isalnum() for ch in piece):
            continue
        if tid in truth_lex_ids:
            span_mask[ti] = 1.0
            continue
        if piece[:1].isspace():
            ns = tokenizer(piece.lstrip(), add_special_tokens=False)['input_ids']
            if ns and int(ns[0]) in truth_lex_ids:
                span_mask[ti] = 1.0
    closed = span_mask.clone()
    for ti in range(1, min(seq_len, len(offsets)) - 1):
        if closed[ti] < 0.5 and span_mask[ti - 1] > 0.5 and span_mask[ti + 1] > 0.5:
            closed[ti] = 1.0
    for ti in range(min(seq_len, len(offsets))):
        if closed[ti] > 0.5 and (ti == 0 or closed[ti - 1] < 0.5):
            begin_mask[ti] = 1.0
    return closed, begin_mask, c_ids, offsets, occurrences


def cache_training_episodes(model, tokenizer, episodes, hook_layers, tap_layers, *, max_seconds=5400,
                            equivariant_extractor=None) -> list[CachedEpisode]:
    """Native Top-64+tail, clean chunks, query probe, and exact lower-prefix cache."""
    from . import ModelGeometry
    from slot.d2l_run import extract_tap_hiddens
    n_layers = len(ModelGeometry.inspect_model(model)[0].layers)
    first, started = min(hook_layers), perf_counter()
    if not tap_layers or first < 1 or any(l < 0 or l >= n_layers for l in tap_layers):
        raise ValueError('Tap layers must lie within [0, n_layers) and min(hook_layers) >= 1')
    device = model.get_input_embeddings().weight.device
    cached = []
    for episode in episodes:
        if perf_counter() - started >= max_seconds:
            raise RuntimeError('Teacher cache budget exceeded')
        assert_training_isolation(*episode.chunks, episode.question, episode.truth, episode.rival)
        question = episode.question
        if episode.receipt is not None:
            question += '\n<tool_response>\n' + episode.receipt['formatted_obs'] + '\n</tool_response>'
        prompt = _chat_ids(tokenizer, question, system=_SERVING_SYSTEM)
        teacher_prompt = _chat_ids(tokenizer, question, episode.chunks, system=_SERVING_SYSTEM)
        target = tokenizer.encode(episode.truth, add_special_tokens=False)
        rival = tokenizer.encode(episode.rival, add_special_tokens=False) if episode.rival else None
        eos_id = getattr(tokenizer, 'eos_token_id', None)
        if isinstance(eos_id, int):
            if not target or target[-1] != eos_id:
                target = [*target, eos_id]
            if rival and rival[-1] != eos_id:
                rival = [*rival, eos_id]
        prefix = cache_prefix(model, prompt + target, first)
        with torch.no_grad():
            native_logits = model(input_ids=torch.tensor([teacher_prompt + target], device=device), use_cache=False).logits
            native = _topk_sparse_dist(native_logits[0, len(teacher_prompt)-1:-1], 1., 64)
            base = _topk_sparse_dist(forward_upper(model, prefix, checkpoint_layers=False)[0, len(prompt)-1:-1], 1., 64)
            taps = tuple({layer: tensor.cpu() for layer, tensor in zip(tap_layers,
                extract_tap_hiddens(model, tokenizer, chunk, tap_layers, max_len=512), strict=True)}
                for chunk in episode.chunks)
            eq_feats = (tuple(equivariant_extractor(chunk, len(taps[idx][tap_layers[0]]))
                              for idx, chunk in enumerate(episode.chunks))
                        if equivariant_extractor is not None else ())
            pointer_value = episode.pointer_value
            if not pointer_value and not episode.negative_span_mask and len(episode.support) == 1:
                truth = episode.truth.strip()
                if truth and truth in episode.chunks[episode.support[0]]:
                    pointer_value = truth
            all_pvals = tuple(dict.fromkeys(v for v in (pointer_value, *episode.extra_pointer_values) if v))
            target_offsets = tokenizer(episode.truth, add_special_tokens=False,
                                       return_offsets_mapping=True)['offset_mapping']
            span_masks_list, pointer_maps, span_end_positions, entry_positions = [], [], [], []
            chunk_value_counts, chunk_target_spans = [], []
            if equivariant_extractor is not None:
                for idx, chunk in enumerate(episode.chunks):
                    seq_len_i = len(taps[idx][tap_layers[0]])
                    supported = idx in episode.support
                    if not supported or not all_pvals:
                        neg_mask = ((torch.zeros(seq_len_i, dtype=torch.float32),
                                     torch.zeros(seq_len_i, dtype=torch.float32))
                                    if (supported and not all_pvals and episode.negative_span_mask) else None)
                        span_masks_list.append(neg_mask)
                        pointer_maps.append({})
                        span_end_positions.append(())
                        entry_positions.append(())
                        chunk_value_counts.append(0)
                        chunk_target_spans.append(())
                        continue
                    m_span = torch.zeros(seq_len_i, dtype=torch.float32)
                    m_begin = torch.zeros(seq_len_i, dtype=torch.float32)
                    next_positions: dict[int, list[int]] = {}
                    ends, entries = [], []
                    chunk_val_count = 0
                    chunk_spans_i = []
                    for val in all_pvals:
                        v_span, v_begin, source_ids, source_offsets, occurrences = _chunk_truth_span_mask(
                            tokenizer, chunk, val, seq_len_i, True,
                        )
                        if not occurrences:
                            continue
                        chunk_val_count += 1
                        m_span = torch.maximum(m_span, v_span)
                        m_begin = torch.maximum(m_begin, v_begin)
                        v_start = episode.truth.find(val)
                        if v_start >= 0:
                            v_end = v_start + len(val)
                            v_toks = [i for i, (a, b) in enumerate(target_offsets) if b > v_start and a < v_end]
                            if v_toks:
                                v_ends, v_entries = [], []
                                covered_end = source_offsets[-1][1] if source_offsets else 0
                                for occurrence, occurrence_end in occurrences:
                                    if occurrence_end > covered_end:
                                        continue
                                    occurrence_positions = [i for i, (a, b) in enumerate(source_offsets)
                                                            if b > occurrence and a < occurrence_end
                                                            and v_span[i] > 0.5]
                                    for source_pos in occurrence_positions[1:]:
                                        previous_pos = source_pos - 1
                                        if previous_pos in occurrence_positions:
                                            next_positions.setdefault(int(source_ids[source_pos]), []).append(previous_pos)
                                    if occurrence_positions:
                                        v_ends.append(occurrence_positions[-1])
                                        ends.append(occurrence_positions[-1])
                                        if occurrence_positions[0] >= 1:
                                            v_entries.append(occurrence_positions[0] - 1)
                                            entries.append(occurrence_positions[0] - 1)
                                if v_ends:
                                    chunk_spans_i.append((
                                        v_toks[0], v_toks[-1] + 1,
                                        tuple(dict.fromkeys(v_entries)), tuple(dict.fromkeys(v_ends)),
                                    ))
                    span_masks_list.append((m_span, m_begin) if chunk_val_count > 0 else None)
                    pointer_maps.append({token_id: tuple(pos) for token_id, pos in next_positions.items()})
                    span_end_positions.append(tuple(ends))
                    entry_positions.append(tuple(dict.fromkeys(entries)))
                    chunk_value_counts.append(chunk_val_count)
                    chunk_target_spans.append(tuple(sorted(chunk_spans_i, key=lambda s: s[0])))
            span_masks = tuple(span_masks_list)
            value_start = episode.truth.find(pointer_value)
            target_value_span = None
            if pointer_value and value_start >= 0:
                value_end = value_start + len(pointer_value)
                value_tokens = [i for i, (a, b) in enumerate(target_offsets)
                                if b > value_start and a < value_end]
                if value_tokens:
                    target_value_span = (value_tokens[0], value_tokens[-1] + 1)
        span = None
        rendered = _render_no_think(tokenizer, [
            {'role': 'system', 'content': _SERVING_SYSTEM},
            {'role': 'user', 'content': question},
        ])
        if not tokenizer.is_fast:
            raise ValueError('Training requires tokenizer offsets for the original user query')
        offsets = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)['offset_mapping']
        start = rendered.index(episode.question)
        user_positions = [i for i, (a, b) in enumerate(offsets) if b > start and a < start + len(episode.question)]
        if episode.phrase:
            phrase_start = start + episode.question.rfind(episode.phrase)
            phrase_end = phrase_start + len(episode.phrase)
            positions = [j for j, i in enumerate(user_positions)
                         if offsets[i][1] > phrase_start and offsets[i][0] < phrase_end]
            span = positions[0], positions[-1] + 1
        cached.append(CachedEpisode(episode, taps, prefix[0][0, len(prompt)-1].clone(),
            prefix[0][0, user_positions].clone(), torch.tensor(target), prefix,
            _tensor_tree(native, 'cpu'), _tensor_tree(base, 'cpu'), len(prompt),
            cache_prefix(model, prompt + rival, first) if rival else None, torch.tensor(rival) if rival else None,
            span, eq_feats, span_masks, target_value_span, tuple(pointer_maps), tuple(span_end_positions),
            tuple(entry_positions), tuple(chunk_target_spans), tuple(chunk_value_counts)))
    return cached


def training_objective(logits: Tensor, target_ids: Tensor, teacher, heads: dict[str, Tensor],
                       labels: dict, *, rival_logprob: Tensor | None = None,
                       empty_logits: Tensor | None = None, base_teacher=None,
                       supervise_tokens: bool = True, pointer_logits: Tensor | None = None,
                       pointer_targets: Tensor | None = None) -> tuple[Tensor, dict[str, Tensor]]:
    """Public training logits and labels -> scalar loss plus named connected terms.

    heads: read[H,N+1], coarse[N], override[P,2], action[5], start/end[T],
    speaker/time/match/count categorical logits. Missing relation labels are -1;
    a missing retrieved positive makes read_target None, never a NULL label.
    """
    targets = target_ids.to(logits.device)
    logits_f = logits.float()
    terms = dict(act=F.cross_entropy(heads['action'].reshape(1, -1), targets.new_tensor([labels['action']])))
    if supervise_tokens:
        terms['ce'] = F.cross_entropy(logits_f, targets)
        terms['kl'] = _sparse_kl_per_token(logits, *teacher, 1.).mean()
        if logits_f.ndim == 2 and logits_f.shape[0] > 0 and logits_f.shape[-1] > 1:
            masked = logits_f.scatter(-1, targets[:, None], float('-inf'))
            per_tok = F.relu(1.5 + masked.amax(dim=-1) - logits_f.gather(-1, targets[:, None]).squeeze(-1))
            terms['greedy'] = 0.35 * per_tok.mean() + 0.85 * per_tok.amax()
    if labels['read_target'] is not None:
        target = labels['read_target'].to(heads['read'])
        if target.ndim == 1:
            target = target.expand_as(heads['read'])
        elif target.shape != heads['read'].shape:
            raise ValueError('2D read_target must match heads["read"] shape [H, N+1]')
        terms['fy'] = fenchel_young_sparsemax_loss(heads['read'], target).mean()
    positives = labels['coarse_positive']
    if positives:
        coarse = heads['coarse']
        terms['coarse'] = torch.logsumexp(coarse, -1) - torch.logsumexp(coarse[list(positives)], -1)
    relations = labels['override'].to(device=logits.device)
    valid = relations >= 0
    if valid.any():
        y = F.one_hot(relations[valid], 2).to(heads['override'])
        terms['ov'] = fenchel_young_entmax15_loss(heads['override'][valid], y).mean()
    if labels['span'] is not None:
        start, end = labels['span']
        terms['span'] = sum(F.cross_entropy(heads[key].reshape(1, -1), targets.new_tensor([index]))
                            for key, index in (('start', start), ('end', end - 1)))
        terms['qsem'] = sum(F.cross_entropy(heads[key].reshape(1, -1), targets.new_tensor([labels[key]]))
                            for key in ('speaker', 'time', 'match', 'count'))
    if rival_logprob is not None:
        truth_lp = F.log_softmax(logits.float(), -1).gather(-1, targets[:, None]).sum()
        terms['cf'] = F.relu(1. + rival_logprob - truth_lp)
    if empty_logits is not None:
        terms['empty'] = _sparse_kl_per_token(empty_logits, *base_teacher, 1.).mean()
    if pointer_logits is not None:
        if pointer_targets is None or pointer_logits.ndim != 3 or pointer_targets.shape != pointer_logits.shape:
            raise ValueError('Pointer logits and targets must have matching [S,T,K] shapes')
        target_set = pointer_targets.to(device=pointer_logits.device, dtype=torch.bool)
        active = target_set.any(dim=-1)
        if active.any():
            active_targets = target_set[active]
            log_probs = F.log_softmax(pointer_logits[active].float(), dim=-1)
            step_nll = -torch.logsumexp(log_probs.masked_fill(~active_targets, float('-inf')), dim=-1)
            slot_nll = pointer_logits.new_zeros(pointer_logits.shape[0], dtype=torch.float32)
            slot_nll.index_add_(0, active.nonzero(as_tuple=True)[0], step_nll)
            terms['ptr'] = slot_nll[active.any(dim=-1)].mean()
    elif pointer_targets is not None:
        raise ValueError('Pointer targets require pointer logits')
    total = sum(terms.values())
    if not torch.isfinite(total):
        raise RuntimeError('Non-finite provider training loss')
    return total, terms


def initialize_dictionary(model, tokenizer, episodes, hook_layers, *, rank=128, compiler=None):
    """Warm-start in D2L subspaces, or in Native activation/residual directions."""
    from . import ModelGeometry
    samples = {layer: [] for layer in hook_layers}
    if compiler is not None:
        for episode in episodes:
            for text in episode.chunks:
                factors, _ = _native_factors(compiler, text)
                for layer in hook_layers:
                    samples[layer].append(tuple(t.detach().cpu() for t in factors[f'layers.{layer}.mlp.down_proj']))
    else:
        decoder = ModelGeometry.inspect_model(model)[0]
        device = model.get_input_embeddings().weight.device
        for episode in episodes:
            assert_training_isolation(*episode.chunks, episode.question, episode.truth)
            target = tokenizer.encode(episode.truth, add_special_tokens=False)
            eos_id = getattr(tokenizer, 'eos_token_id', None)
            if isinstance(eos_id, int) and (not target or target[-1] != eos_id):
                target = [*target, eos_id]
            observed = []
            for context in ((), episode.chunks):
                captured = {}
                prompt = _chat_ids(tokenizer, episode.question, context, system=_SERVING_SYSTEM)
                with torch.no_grad(), ExitStack() as stack:
                    for layer in hook_layers:
                        def capture(module, args, out, layer=layer):
                            captured[layer] = (args[0][0, len(prompt)-1:-1].float().cpu(),
                                               out[0, len(prompt)-1:-1].float().cpu())
                        stack.enter_context(decoder.layers[layer].mlp.down_proj.register_forward_hook(capture))
                    model(input_ids=torch.tensor([prompt + target], device=device), use_cache=False)
                observed.append(captured)
            for layer in hook_layers:
                samples[layer].append((observed[1][layer][0], observed[1][layer][1] - observed[0][layer][1]))
    return extract_dictionary_svd(samples, rank)


@dataclass(frozen=True)
class HyperTrainConfig:
    hook_layers: tuple[int, ...]
    tap_layers: tuple[int, ...]
    output_dir: Path
    steps: int = 200
    learning_rate: float = 3e-4
    cuda_memory_fraction: float = .9
    ablate_cores: bool = False
    seed: int = 96
    max_cache_hours: float = 1.5
    max_train_hours: float = 5.
    rank_shared: int = 128
    rank_slot: int = 4
    key_dim: int = 64
    d_model: int = 128
    read_heads: int = 4
    gamma: float = 1.0
    world_repeats: int = 8
    bank_distractors: int = 6
    grad_accum: int = 4
    checkpoint_layers: bool = True
    d2l_repo_dir: Path | None = None
    core_kind: str = 'per_layer'


@dataclass
class MechanismTable:
    rows: list[dict] = field(default_factory=list)
    selected_core: str = ''


AblationTable = MechanismTable


@dataclass
class CostTable:
    rows: list[dict] = field(default_factory=list)


def select_core(mechanism: MechanismTable, costs: CostTable) -> str:
    """Quality takes precedence; Core B may win a tie only when it costs less."""
    rows = {r['core']: r for r in mechanism.rows}
    a = rows['per_layer']
    if 'shared' not in rows:
        mechanism.selected_core = 'per_layer'
    else:
        b = rows['shared']
        common = ('R', 'r', 'd_k', 'hook_layers', 'precision', 'samples')
        if any(a[key] != b[key] for key in common):
            raise ValueError('Mechanism comparison changed more than the core sharing rule')
        size = {r['core']: r['slot_bytes'] for r in costs.rows}
        mechanism.selected_core = ('shared' if b['CF_PairAcc'] > a['CF_PairAcc'] or
            b['CF_PairAcc'] == a['CF_PairAcc'] and size['shared'] < size['per_layer'] else 'per_layer')
    return mechanism.selected_core


def _ste_q8(factor: Tensor) -> Tensor:
    scale = (factor.detach().abs().amax(dim=(-2, -1), keepdim=True) / 127).clamp_min(1e-8)
    quant = (factor / scale).round().clamp(-127, 127) * scale
    return factor + (quant - factor).detach()


def _episode_slot_meta(episode: SyntheticEpisode, idx: int, seq_order: int) -> SlotMeta:
    track = 'kb_omega' if episode.track.lower() == 'kb_omega' else 'ctx_stream'
    scope_w, confidence = (episode.slot_priors[idx] if episode.slot_priors else
                           (max((w for _, w in episode.scopes), default=1.0), episode.confidence))
    cond = _COND_MAP.get(episode.condition_type, '都不是')
    return SlotMeta(f'{episode.pair_id}:{episode.world}:{idx}', track, f'{episode.pair_id}:m{idx}',
                    idx + 1, idx + 1, (0, len(episode.chunks[idx])), seq_order,
                    claim_text=episode.chunks[idx], scope_weight=scope_w,
                    confidence=confidence, condition_type=cond)


def eval_hyperbridge_dev_pairs(artifact: ProviderHyperArtifact, cfg: HyperTrainConfig, model, tokenizer,
                               dev_pairs: tuple[SyntheticEpisode, ...] | None = None) -> tuple[dict, dict]:
    """Evaluate a HyperBridge artifact on held-out dev_pairs along the real inference path."""
    from . import ModelGeometry
    from slot.d2l_run import extract_tap_hiddens

    n_layers = len(ModelGeometry.inspect_model(model)[0].layers)
    net = artifact.net
    if (not cfg.hook_layers or not cfg.tap_layers
            or any(l < 0 or l >= n_layers for l in (*cfg.hook_layers, *cfg.tap_layers))
            or tuple(cfg.hook_layers) != tuple(net.hook_layers)
            or tuple(cfg.tap_layers) != tuple(net.tap_layers)):
        raise ValueError('Hook/tap layers mismatch model or artifact geometry')
    net.eval()
    device = model.get_input_embeddings().weight.device
    episodes = build_dev_pairs('dev') if dev_pairs is None else dev_pairs
    first_hook = min(cfg.hook_layers)
    pair_wins, free_pair_wins, margins, first_div_hist = {}, {}, [], {}
    first_div_steps = []
    encode_times, route_times, slot_bytes_list = [], [], []
    free_world_exact = tf_step0_correct = tf_step1plus_correct = tf_step1plus_total = 0
    sample_generations = []
    eos_eval = getattr(tokenizer, 'eos_token_id', None)
    with torch.no_grad():
        for ep in episodes:
            assert_training_isolation(*ep.chunks, ep.question, ep.truth)
            t0 = perf_counter()
            taps = {l: t.to(device) for l, t in zip(cfg.tap_layers,
                    extract_tap_hiddens(model, tokenizer, ep.chunks[0], cfg.tap_layers, max_len=512), strict=True)}
            slot = encode_slot(taps, _episode_slot_meta(ep, 0, 0), artifact)
            encode_times.append((perf_counter() - t0) * 1000)
            slot_bytes_list.append(slot.private_bytes)
            view = DualTrackBankView((slot,), {slot.meta.slot_id: True}, {}, {}, 0)
            prompt = _chat_ids(tokenizer, ep.question, system=_SERVING_SYSTEM)
            truth_ids = tokenizer.encode(ep.truth, add_special_tokens=False)
            rival_ids = tokenizer.encode(ep.rival, add_special_tokens=False)
            prefix_t = cache_prefix(model, prompt + truth_ids, first_hook)
            prefix_r = cache_prefix(model, prompt + rival_ids, first_hook)
            h_probe = prefix_t[0][0, len(prompt) - 1].to(device)
            t1 = perf_counter()
            read_state = net.forward_read(h_probe, view, query_text=ep.question)
            route_times.append((perf_counter() - t1) * 1000)

            def eval_delta(layer, x):
                return route_and_act(h_probe, x, view, 'current_norm', artifact,
                                     layer_idx=layer, action_enabled=False, read_state=read_state)[0]

            with _delta_hooks(model, cfg.hook_layers, eval_delta):
                lt = forward_upper(model, prefix_t, checkpoint_layers=False)[0, len(prompt) - 1:-1]
                lr = forward_upper(model, prefix_r, checkpoint_layers=False)[0, len(prompt) - 1:-1]
                tf_tokens = lt.argmax(dim=-1).tolist()
                if hasattr(model, 'generate'):
                    gen_kw = {'pad_token_id': eos_eval} if isinstance(eos_eval, int) else {}
                    gen_out = model.generate(input_ids=torch.tensor([prompt], device=device),
                                             do_sample=False, max_new_tokens=24, **gen_kw)[0, len(prompt):].tolist()
                    if isinstance(eos_eval, int) and eos_eval in gen_out:
                        gen_out = gen_out[:gen_out.index(eos_eval)]
                else:
                    cur_ids, gen_out = list(prompt), []
                    for _ in range(24):
                        nxt = int(model(torch.tensor([cur_ids], device=device)).logits[0, -1].argmax())
                        if isinstance(eos_eval, int) and nxt == eos_eval:
                            break
                        gen_out.append(nxt)
                        cur_ids.append(nxt)
            gen_txt = tokenizer.decode(gen_out, skip_special_tokens=True).strip()
            exact_text = _norm_val(gen_txt) == _norm_val(ep.truth)
            free_ok = ((_norm_val(gen_txt) == _norm_val(ep.truth))
                       and (not ep.rival or _norm_val(ep.rival) not in _norm_val(gen_txt)))
            free_world_exact += int(exact_text)
            tf_step0_correct += int(bool(tf_tokens) and int(tf_tokens[0]) == int(truth_ids[0]))
            tf_step1plus_correct += sum(int(pred) == int(gold) for pred, gold in zip(tf_tokens[1:], truth_ids[1:]))
            tf_step1plus_total += max(0, len(truth_ids) - 1)
            first_div = next(
                (k for k in range(min(len(gen_out), len(truth_ids))) if int(gen_out[k]) != int(truth_ids[k])),
                min(len(gen_out), len(truth_ids)),
            )
            div_key = 'exact' if gen_out == truth_ids else str(first_div)
            first_div_hist[div_key] = first_div_hist.get(div_key, 0) + 1
            first_div_steps.append(first_div)
            if len(sample_generations) < 4:
                sample_generations.append(dict(pair_id=ep.pair_id, world=ep.world,
                                               truth=ep.truth[:120], generation=gen_txt[:120]))
            free_pair_wins.setdefault(ep.pair_id, []).append(free_ok)
            lp_t = F.log_softmax(lt.float(), -1).gather(-1, torch.tensor(truth_ids, device=device)[:, None]).sum()
            lp_r = F.log_softmax(lr.float(), -1).gather(-1, torch.tensor(rival_ids, device=device)[:, None]).sum()
            margin = float(lp_t - lp_r)
            margins.append(margin)
            pair_wins.setdefault(ep.pair_id, []).append(margin > 0.0)

    wins = sum(len(v) == 2 and all(v) for v in pair_wins.values())
    free_wins = sum(len(v) == 2 and all(v) for v in free_pair_wins.values())
    precision = str(next(model.parameters()).dtype).removeprefix('torch.')
    mech_row = dict(core=net.core_kind, R=net.rank_shared, r=net.rank_slot, d_k=net.key_dim,
                    hook_layers=list(cfg.hook_layers), precision=precision, samples=len(episodes),
                    CF_PairAcc=wins / max(1, len(pair_wins)), paired_correct=wins,
                    free_CF_PairAcc=free_wins / max(1, len(free_pair_wins)), free_paired_correct=free_wins,
                    avg_first_div_step=sum(first_div_steps) / max(1, len(first_div_steps)),
                    free_world_exact_acc=free_world_exact / max(1, len(episodes)),
                    tf_step0_acc=tf_step0_correct / max(1, len(episodes)),
                    tf_step1plus_acc=tf_step1plus_correct / max(1, tf_step1plus_total),
                    first_div_hist=first_div_hist, sample_generations=sample_generations,
                    pair_count=len(pair_wins), mean_margin=sum(margins) / max(1, len(margins)))
    cost_row = dict(core=net.core_kind, slot_bytes=int(sum(slot_bytes_list) / max(1, len(slot_bytes_list))),
                    shared_bytes=sum(t.nbytes for t in net.state_dict().values()),
                    mean_encode_ms=sum(encode_times) / max(1, len(encode_times)),
                    mean_route_ms=sum(route_times) / max(1, len(route_times)))
    return mech_row, cost_row


def _build_read_targets(read: dict, pos_cols: list[int]) -> tuple[Tensor, Tensor]:
    """Build per-head complementary Fenchel-Young target [H, N+1] (or [N+1]) and mixture target [N+1]."""
    z_read = read['z_read']
    n_heads, n_cols = z_read.shape
    mix_target = z_read.new_zeros(n_cols)
    if not pos_cols:
        mix_target[0] = 1.0
        return mix_target, mix_target
    uniq_pos = list(dict.fromkeys(pos_cols))
    mix_target[uniq_pos] = 1.0 / len(uniq_pos)
    if len(uniq_pos) < 2 or 'head_lex' not in read:
        return mix_target, mix_target
    h_lex = read['head_lex'].detach()
    n_act = min(n_heads, max(1, int(read.get('n_active_heads', n_heads))))
    assigned: list[list[int]] = [[] for _ in range(n_heads)]
    covered: set[int] = set()
    for h in range(n_act):
        scores = [float(h_lex[h, c]) for c in uniq_pos]
        best = max(scores)
        if best > 1e-6:
            best_cols = [c for c, s in zip(uniq_pos, scores) if s >= best - 1e-6]
            assigned[h].extend(best_cols)
            covered.update(best_cols)
    uncovered = [c for c in uniq_pos if c not in covered]
    if uncovered:
        unassigned = [h for h in range(n_heads) if not assigned[h]]
        pool = unassigned or list(range(n_heads - 1, -1, -1))
        for i_u, col in enumerate(uncovered):
            assigned[pool[i_u % len(pool)]].append(col)
    fy_target = z_read.new_zeros((n_heads, n_cols))
    for h in range(n_heads):
        cols_h = list(dict.fromkeys(assigned[h])) or uniq_pos
        fy_target[h, cols_h] = 1.0 / len(cols_h)
    return fy_target, mix_target


def _train_single_core(core_kind: str, cfg: HyperTrainConfig, model, tokenizer, cached: list[CachedEpisode],
                       val_pairs: tuple[SyntheticEpisode, ...], init_dict: dict[int, tuple[Tensor, Tensor]],
                       n_layers: int, hidden_size: int, intermediate_size: int, device, started: float, *,
                       equivariant_extractor=None) -> tuple[ProviderHyperArtifact, dict, dict]:
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    net = HyperBridgeNet(hidden_size, intermediate_size, n_layers=n_layers, tap_layers=cfg.tap_layers,
                         hook_layers=cfg.hook_layers, rank_shared=cfg.rank_shared, rank_slot=cfg.rank_slot,
                         key_dim=cfg.key_dim, d_model=cfg.d_model, read_heads=cfg.read_heads,
                         core_kind=core_kind, gamma=cfg.gamma).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        for pos, layer in enumerate(cfg.hook_layers):
            u_init, v_init = init_dict[layer]
            net.u[pos].copy_(u_init.to(device=device, dtype=net.u.dtype))
            net.v[pos].copy_(v_init.to(device=device, dtype=net.v.dtype))
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.learning_rate, weight_decay=1e-4)
    dummy_q = torch.zeros(1, dtype=torch.int8, device=device)
    dummy_s = torch.ones(1, dtype=torch.float32, device=device)
    pool_chunks = [(ci, ti) for ci, item in enumerate(cached) for ti in range(len(item.tap_hiddens))]
    layer_to_pos = {layer: pos for pos, layer in enumerate(cfg.hook_layers)}

    net.train()
    accum = max(1, min(cfg.grad_accum, cfg.steps))
    order: list[int] = []
    log_every = max(1, cfg.steps // 10)
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    midpoint = max(accum, (cfg.steps // 2 // accum) * accum)
    three_q = max(accum, ((3 * cfg.steps) // 4 // accum) * accum)
    validation_steps = {midpoint, three_q, cfg.steps}
    best_score, best_state, best_row, best_cost_row = None, None, None, None
    for step in range(cfg.steps):
        if (perf_counter() - started) / 3600 >= cfg.max_train_hours:
            raise RuntimeError('Provider training GPU budget exceeded')
        if not order:
            order = list(range(len(cached)))
            rng.shuffle(order)
        ep_idx = order.pop()
        item = cached[ep_idx]
        ep = item.episode
        lr_scale = 0.1 + 0.9 * (0.5 * (1 + math.cos(math.pi * step / max(1, cfg.steps))))
        for group in optimizer.param_groups:
            group['lr'] = cfg.learning_rate * lr_scale

        # Build mini-bank: episode chunks + random distractors from other episodes.
        bank_entries = []
        ep_slot_ids = []
        seq = 0
        for idx, taps in enumerate(item.tap_hiddens):
            meta = _episode_slot_meta(ep, idx, seq)
            eq_pair = item.chunk_eq_features[idx] if item.chunk_eq_features else None
            smask = item.chunk_span_masks[idx] if item.chunk_span_masks and idx in ep.support else None
            bank_entries.append((meta, taps, eq_pair, smask))
            ep_slot_ids.append(meta.slot_id)
            seq += 1
        if cfg.bank_distractors > 0 and len(pool_chunks) > len(item.tap_hiddens):
            other = [pair for pair in pool_chunks if pair[0] != ep_idx]
            for ci, ti in rng.sample(other, min(cfg.bank_distractors, len(other))):
                d_ep = cached[ci].episode
                d_meta = _episode_slot_meta(d_ep, ti, seq)
                d_meta = SlotMeta(f'dist:{step}:{seq}:{d_meta.slot_id}', d_meta.track, d_meta.source_msg_id,
                                  d_meta.start_turn_id, d_meta.end_turn_id, d_meta.char_span, seq,
                                  claim_text=d_meta.claim_text, scope_weight=d_meta.scope_weight,
                                  confidence=d_meta.confidence, condition_type=d_meta.condition_type)
                d_eq = cached[ci].chunk_eq_features[ti] if cached[ci].chunk_eq_features else None
                bank_entries.append((d_meta, cached[ci].tap_hiddens[ti], d_eq, None))
                seq += 1

        records, live_factors, span_bce_terms = [], {}, []
        for meta, taps, eq_pair, smask in bank_entries:
            dev_taps = {l: t.to(device) for l, t in taps.items()}
            enc = (net.encode_chunk_equivariant(dev_taps, meta, eq_pair[0].to(device), eq_pair[1].to(device))
                   if eq_pair is not None else net.encode_chunk(dev_taps, meta))
            if smask is not None and 's_next' in enc:
                s_target, b_target = smask
                slot_bce = None
                for pred_key, target_m in (('s_next', s_target), ('s_begin', b_target)):
                    if pred_key in enc and target_m.numel() > 0:
                        t_mask = target_m.to(device=device, dtype=torch.float32)
                        raw_bce = F.binary_cross_entropy(
                            enc[pred_key].float().clamp(1e-5, 1.0 - 1e-5), t_mask, reduction='none',
                        )
                        pos_sel = t_mask > 0.5
                        if pos_sel.any():
                            neg_loss = raw_bce[~pos_sel].mean() if (~pos_sel).any() else raw_bce.mean()
                            term_bce = 2.0 * (0.55 * raw_bce[pos_sel].mean() + 0.45 * neg_loss)
                        else:
                            term_bce = 0.90 * raw_bce.mean()
                        slot_bce = term_bce if slot_bce is None else (slot_bce + term_bce)
                if slot_bce is not None:
                    span_bce_terms.append(slot_bce)
            p_ste, q_ste = _ste_q8(enc['p']), _ste_q8(enc['q'])
            gains = []
            for pos in range(len(cfg.hook_layers)):
                pl = p_ste[pos] if core_kind == 'per_layer' else p_ste
                ql = q_ste[pos] if core_kind == 'per_layer' else q_ste
                gl = enc['layer_gains'][pos]
                with torch.no_grad():
                    _, sigma = thin_qr_cap_operator(net.u[pos].detach(), net.v[pos].detach(),
                                                    pl.detach(), ql.detach(), gl.detach(), net.gamma)
                    scale = min(1.0, net.gamma / max(sigma, 1e-8))
                gains.append(gl * scale)
            g_capped = torch.stack(gains)
            rec = SlotRecord(meta, enc['keys'], enc['state_vec'], dummy_q, dummy_q, dummy_s, dummy_s, g_capped, core_kind)
            records.append(rec)
            live_factors[meta.slot_id] = (p_ste, q_ste, g_capped, enc if eq_pair is not None else None)

        valid_map, edge_map = {}, {}
        watermark = seq if ep.track.lower() == 'kb_omega' else -1
        if ep.track.lower() == 'kb_omega':
            for old_i, new_i, lbl in ep.overrides:
                if old_i < len(ep_slot_ids) and new_i < len(ep_slot_ids):
                    edge_map[(ep_slot_ids[old_i], ep_slot_ids[new_i])] = bool(lbl)
        bank_view = DualTrackBankView(tuple(records), valid_map, edge_map, {}, watermark)
        h_probe = item.h_probe.to(device)
        read = net.forward_read(h_probe, bank_view, query_text=ep.question)
        act = net.forward_act(h_probe, item.user_hiddens.to(device))
        mixture = read['head_weights'] @ read['pi']
        lex_keep = (rng.random() >= 0.25)
        selected_pairs: list[tuple[Tensor, SlotRecord]] = []
        if read['records']:
            ranked = sorted(
                ((float(mixture[i].detach()), i) for i in range(len(read['records']))),
                key=lambda pair: pair[0], reverse=True,
            )
            w_top = ranked[0][0]
            if w_top > 1e-4:
                chosen_idx = [i for w, i in ranked[:6] if w >= 0.25 * w_top]
            elif ep.support:
                chosen_idx = [ranked[0][1]]
            else:
                chosen_idx = []
            selected_pairs = [(mixture[i], read['records'][i]) for i in chosen_idx]
        use_eq_gain = equivariant_extractor is not None
        if not selected_pairs:
            gains_t: list[Tensor] = []
        elif not use_eq_gain:
            gains_t = [w_t for w_t, _ in selected_pairs]
        elif len(selected_pairs) == 1:
            gains_t = [selected_pairs[0][0]]
        else:
            m_tot_t = sum((w_t for w_t, _ in selected_pairs), start=torch.zeros((), device=device)).clamp(max=1.0)
            w_top_det = max(float(selected_pairs[0][0].detach()), 1e-6)
            gains_t = [m_tot_t * (w_t / w_top_det).clamp_min(1e-8).sqrt() for w_t, _ in selected_pairs]
        support_slot_ids = {ep_slot_ids[i] for i in ep.support if i < len(ep_slot_ids)}
        pointer_slot_ids = ({rec.meta.slot_id for _, rec in selected_pairs if rec.meta.slot_id in support_slot_ids}
                            if ep.support else {rec.meta.slot_id for _, rec in selected_pairs})
        pointer_capture = {slot_id: [] for slot_id in pointer_slot_ids}

        def delta_fn(layer, x):
            pos = layer_to_pos[layer]
            work_x = x.float()
            out = work_x.new_zeros((*work_x.shape[:-1], net.hidden_size))
            u_l, v_l = net.u[pos], net.v[pos]
            for gain, (_, rec) in zip(gains_t, selected_pairs, strict=True):
                p_ste, q_ste, g_cap, eq_enc = live_factors[rec.meta.slot_id]
                pl = p_ste[pos] if core_kind == 'per_layer' else p_ste
                ql = q_ste[pos] if core_kind == 'per_layer' else q_ste
                if eq_enc is not None:
                    aux_out = None
                    if pos == len(cfg.hook_layers) - 1 and rec.meta.slot_id in pointer_capture:
                        aux_out = pointer_capture[rec.meta.slot_id] if not pointer_capture[rec.meta.slot_id] else []
                    v_lex_in, v_ctx_in, eq_q_in, eq_gl_in, eq_gc_in, ar_k_in, ar_n_in = (
                        (eq_enc['v_lex'], eq_enc['v_ctx'], eq_enc['eq_q'],
                         eq_enc['eq_g_lex'], eq_enc['eq_g_ctx'], eq_enc['ar_keys'], eq_enc['ar_next'])
                        if ep.support else
                        (eq_enc['v_lex'].detach(), eq_enc['v_ctx'].detach(), eq_enc['eq_q'].detach(),
                         eq_enc['eq_g_lex'].detach(), eq_enc['eq_g_ctx'].detach(),
                         eq_enc['ar_keys'].detach(), eq_enc['ar_next'].detach())
                    )
                    op_x = equivariant_slot_delta(
                        net, pos, work_x, p=pl, q=ql, g=g_cap[pos],
                        v_lex=v_lex_in, v_ctx=v_ctx_in, eq_q=eq_q_in,
                        eq_g_lex=eq_gl_in, eq_g_ctx=eq_gc_in,
                        ar_keys=ar_k_in, ar_next=ar_n_in,
                        lex_enabled=lex_keep, aux_out=aux_out,
                    )
                else:
                    op_x = (((work_x @ u_l.T) @ ql) * g_cap[pos]) @ pl.T @ v_l.T
                if not ep.support:
                    op_x = op_x.detach()
                out = out + gain * op_x
            if use_eq_gain and len(selected_pairs) > 1:
                out = _cap_multislot_delta(net, pos, work_x, out, lex_enabled=lex_keep)
            return out

        logits = forward_upper(
            model, item.prefix, checkpoint_layers=cfg.checkpoint_layers,
            hook_layers=cfg.hook_layers, delta_fn=delta_fn,
        )[0, item.prompt_len - 1:-1]
        rival_lp = None
        if item.rival_prefix is not None and item.rival_ids is not None:
            r_logits = forward_upper(
                model, item.rival_prefix, checkpoint_layers=cfg.checkpoint_layers,
                hook_layers=cfg.hook_layers, delta_fn=delta_fn,
            )[0, item.prompt_len - 1:-1]
            r_ids = item.rival_ids.to(device)
            rival_lp = F.log_softmax(r_logits.float(), -1).gather(-1, r_ids[:, None]).sum()

        rec_id_to_idx = {r.meta.slot_id: idx + 1 for idx, r in enumerate(read['records'])}
        pos_ids = [ep_slot_ids[i] for i in ep.support if i < len(ep_slot_ids)]
        if not ep.support:
            read_target, mix_target = _build_read_targets(read, [])
        elif all(sid in rec_id_to_idx for sid in pos_ids):
            read_target, mix_target = _build_read_targets(read, [rec_id_to_idx[sid] for sid in pos_ids])
        else:
            read_target = mix_target = None

        ov_logits_list, ov_labels_list = [], []
        ov_truth = {(ep_slot_ids[o], ep_slot_ids[n]): lbl for o, n, lbl in ep.overrides
                    if o < len(ep_slot_ids) and n < len(ep_slot_ids)}
        for pair, ov_logit in read['override_logits'].items():
            ov_logits_list.append(ov_logit)
            if pair in ov_truth:
                ov_labels_list.append(ov_truth[pair])
            elif pair[0].startswith('dist:') or pair[1].startswith('dist:'):
                ov_labels_list.append(0)
            else:
                ov_labels_list.append(-1)
        ov_tensor = torch.stack(ov_logits_list) if ov_logits_list else read['z_read'].new_zeros(1, 2)
        ov_labels = torch.tensor(ov_labels_list if ov_labels_list else [-1], dtype=torch.long, device=device)

        heads = dict(read=read['z_read'], coarse=read['coarse_logits'], override=ov_tensor,
                     action=act['action_logits'],
                     start=act['span_logits'][:, 0] if len(act['span_logits']) else act['action_logits'].new_zeros(1),
                     end=act['span_logits'][:, 1] if len(act['span_logits']) else act['action_logits'].new_zeros(1),
                     speaker=act['speaker_logits'], time=act['time_logits'],
                     match=act['match_logits'], count=act['count_logits'])
        labels = dict(action=ACTION_NAMES.index(ep.action), read_target=read_target,
                      coarse_positive=tuple(i for i in ep.support if i < len(records)),
                      override=ov_labels, span=item.user_span,
                      speaker=SPEAKER_REFS.index(ep.speaker_ref if ep.speaker_ref in SPEAKER_REFS else 'all'),
                      time=TIME_OPS.index(_TIME_MAP.get(ep.time_op, 'all')),
                      match=MATCH_RULES.index(ep.match_rule if ep.match_rule in MATCH_RULES else 'literal'),
                      count=COUNT_UNITS.index(ep.count_unit if ep.count_unit in COUNT_UNITS else 'utterances'))
        pointer_rows, pointer_target_rows = [], []
        pointer_logits = pointer_targets = None
        if pointer_capture:
            slot_indices = {slot_id: ep_slot_ids.index(slot_id) for slot_id in pointer_capture
                            if slot_id in ep_slot_ids}
            for slot_id, captured in pointer_capture.items():
                if not captured:
                    continue
                ar = captured[0]['ar_logits'][0, item.prompt_len - 1:-1]
                target_set = torch.zeros_like(ar, dtype=torch.bool)
                if not ep.support:
                    target_set[:, 0] = True
                elif slot_id in slot_indices:
                    chunk_idx = slot_indices[slot_id]
                    raw_spans = (item.chunk_target_spans[chunk_idx]
                                 if chunk_idx < len(item.chunk_target_spans) else None)
                    if raw_spans is None and item.target_value_span is not None:
                        s0, e0 = item.target_value_span
                        raw_spans = ((
                            s0, e0,
                            item.chunk_entry_positions[chunk_idx] if chunk_idx < len(item.chunk_entry_positions) else (),
                            item.chunk_span_end_positions[chunk_idx] if chunk_idx < len(item.chunk_span_end_positions) else (),
                        ),)
                    if raw_spans:
                        valid_spans = []
                        body_covered = torch.zeros(ar.shape[0], dtype=torch.bool, device=ar.device)
                        for start, end, _v_entries, v_ends in raw_spans:
                            end_positions = tuple(pos for pos in v_ends if pos + 2 < ar.shape[-1])
                            if not end_positions or start >= ar.shape[0]:
                                continue
                            body_covered[start:min(end, ar.shape[0])] = True
                            valid_spans.append((start, end, end_positions))
                        if valid_spans:
                            covered = body_covered.clone()
                            for start, end, end_positions in valid_spans:
                                target_set[start, 1] = True
                                for target_pos in range(start + 1, min(end, ar.shape[0])):
                                    source_positions = item.chunk_pointer_positions[chunk_idx].get(
                                        int(item.target_ids[target_pos]), ())
                                    source_positions = tuple(pos for pos in source_positions if pos + 2 < ar.shape[-1])
                                    if source_positions:
                                        target_set[target_pos, torch.tensor(source_positions, device=ar.device) + 2] = True
                                if end < ar.shape[0] and not bool(body_covered[end]):
                                    target_set[end, torch.tensor(end_positions, device=ar.device) + 2] = True
                                    covered[end] = True
                            target_set[~covered, 0] = True
                if target_set.any():
                    pointer_rows.append(ar)
                    pointer_target_rows.append(target_set)
        if pointer_rows:
            max_classes = max(row.shape[-1] for row in pointer_rows)
            pointer_logits = torch.stack([F.pad(row, (0, max_classes - row.shape[-1]), value=float('-inf'))
                                          for row in pointer_rows])
            pointer_targets = torch.stack([F.pad(row, (0, max_classes - row.shape[-1]), value=False)
                                           for row in pointer_target_rows])
        loss, terms = training_objective(logits, item.target_ids, item.teacher, heads, labels,
                                         rival_logprob=rival_lp, empty_logits=None,
                                         base_teacher=item.base_teacher, supervise_tokens=bool(ep.support),
                                         pointer_logits=pointer_logits, pointer_targets=pointer_targets)
        if 'ptr' in terms:
            pointer_scale = max(1, item.target_ids.numel())
            ptr_weight = 0.75 if ep.support else 0.005
            pointer_loss = ptr_weight * terms['ptr'] / pointer_scale
            loss = sum(value for name, value in terms.items() if name != 'ptr') + pointer_loss
        if span_bce_terms:
            loss = loss + 0.5 * sum(span_bce_terms) / len(span_bce_terms)
        if mix_target is not None and (not ep.support or (ep.action == 'DIRECT' and not ep.overrides)):
            post = torch.cat((read['p0_prime'][:, None], read['pi']), dim=1)
            loss = loss + (read['head_weights'] @ post - mix_target).square().sum()
        (loss / accum).backward()
        running_loss += float(loss.detach())
        if (step + 1) % accum == 0 or step + 1 == cfg.steps:
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if step + 1 in validation_steps:
                net.eval()
                validation_artifact = ProviderHyperArtifact(net)
                if equivariant_extractor is not None:
                    validation_artifact = attach_equivariant_extractor(validation_artifact, equivariant_extractor)
                candidate_row, candidate_cost_row = eval_hyperbridge_dev_pairs(
                    validation_artifact, cfg, model, tokenizer, val_pairs)
                score = _val_selection_score(candidate_row)
                if best_score is None or score > best_score:
                    best_score = score
                    best_state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
                    best_row, best_cost_row = candidate_row, candidate_cost_row
                net.train()
        if step == 0 or (step + 1) % log_every == 0 or step + 1 == cfg.steps:
            denom = 1 if step == 0 else ((step % log_every) + 1 if step + 1 == cfg.steps and (step + 1) % log_every else log_every)
            ce_v = float(terms['ce'].detach()) if 'ce' in terms else 0.0
            kl_v = float(terms['kl'].detach()) if 'kl' in terms else 0.0
            ptr_v = float(terms['ptr'].detach()) if 'ptr' in terms else 0.0
            print(f'[hyper_train:{core_kind}] step={step + 1}/{cfg.steps} avg_loss={running_loss / max(1, denom):.4f} '
                  f'ce={ce_v:.3f} kl={kl_v:.3f} ptr={ptr_v:.3f} '
                  f'elapsed_s={perf_counter() - started:.1f}', flush=True)
            if (step + 1) % log_every == 0:
                running_loss = 0.0

    net.load_state_dict(best_state)
    net.eval()
    artifact = ProviderHyperArtifact(net)
    if equivariant_extractor is not None:
        artifact = attach_equivariant_extractor(artifact, equivariant_extractor)
    best_row['samples'] = len(cached)
    return artifact, best_row, best_cost_row


def train_provider_hyperbridge(cfg: HyperTrainConfig, base_dir: Path, init_d2l_path: Path | None = None, *,
                               model=None, tokenizer=None, compiler=None
                               ) -> tuple[ProviderHyperArtifact, MechanismTable, CostTable]:
    """Train isolated provider HyperBridgeNet (Core A / optional Core B) and persist verified artifact."""
    from . import ModelGeometry
    started = perf_counter()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(cfg.cuda_memory_fraction)
    owns_compiler = False
    if compiler is None and init_d2l_path is not None and model is None:
        compiler = _load_compiler(base_dir, init_d2l_path, cfg.d2l_repo_dir)
        model, tokenizer = compiler.base_model, compiler.tokenizer
        owns_compiler = True
    if model is None or tokenizer is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(str(base_dir), torch_dtype=dtype, local_files_only=True)
        model.to('cuda' if torch.cuda.is_available() else 'cpu')
        tokenizer = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
    model.eval().requires_grad_(False)
    decoder, model_type, _ = ModelGeometry.inspect_model(model)
    device = model.get_input_embeddings().weight.device
    n_layers = len(decoder.layers)
    hidden_size = int(model.get_input_embeddings().weight.shape[-1])
    intermediate_size = int(decoder.layers[cfg.hook_layers[0]].mlp.down_proj.weight.shape[1])
    use_equivariant = compiler is None and init_d2l_path is None
    eq_extractor = None
    if use_equivariant:
        geom = ModelGeometry.from_model(model, decoder, (cfg.hook_layers[-1],), model_type)
        eq_extractor = geom.make_equivariant_extractor(model, tokenizer, cfg.hook_layers[-1])

    train_worlds = build_training_worlds(repeats=cfg.world_repeats, seed=cfg.seed)
    val_pairs = build_dev_pairs('val')
    dict_eps = build_dev_pairs('train') if compiler is not None else (
        *build_dev_pairs('train'), *[ep for ep in train_worlds if ep.truth][:96]
    )
    init_dict = initialize_dictionary(model, tokenizer, dict_eps, cfg.hook_layers,
                                      rank=cfg.rank_shared, compiler=compiler)
    if owns_compiler and compiler is not None:
        import gc
        for attr in ('hypernet', 'ctx_encoder'):
            if hasattr(compiler, 'd2l_model') and hasattr(compiler.d2l_model, attr):
                delattr(compiler.d2l_model, attr)
        compiler = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    cached = cache_training_episodes(model, tokenizer, train_worlds, cfg.hook_layers, cfg.tap_layers,
                                     max_seconds=cfg.max_cache_hours * 3600, equivariant_extractor=eq_extractor)
    print(f'[hyper_train] cached {len(cached)} episodes in {perf_counter() - started:.1f}s', flush=True)
    cores = ('per_layer', 'shared') if cfg.ablate_cores else (cfg.core_kind,)
    mechanism, costs, artifacts = MechanismTable(), CostTable(), {}
    for core_kind in cores:
        art, m_row, c_row = _train_single_core(
            core_kind, cfg, model, tokenizer, cached, val_pairs,
            init_dict, n_layers, hidden_size, intermediate_size, device, started,
            equivariant_extractor=eq_extractor,
        )
        artifacts[core_kind] = art
        mechanism.rows.append(m_row)
        costs.rows.append(c_row)
    winner = select_core(mechanism, costs) if 'per_layer' in artifacts else cores[0]
    mechanism.selected_core = winner
    best = artifacts[winner]
    _calibrate_action_heads(best.net, model, tokenizer, cfg, n_layers // 2 - 1, device)
    best = ProviderHyperArtifact(best.net, d2l_ckpt_path=best.d2l_ckpt_path, d2l_repo_dir=best.d2l_repo_dir)
    if eq_extractor is not None:
        best = attach_equivariant_extractor(best, eq_extractor)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    art_path = cfg.output_dir / 'hyper_artifact.pt'
    save_hyper_artifact(best, art_path)
    (cfg.output_dir / 'mechanism_table.json').write_text(json.dumps(asdict(mechanism), ensure_ascii=False, indent=2), encoding='utf-8')
    (cfg.output_dir / 'cost_table.json').write_text(json.dumps(asdict(costs), ensure_ascii=False, indent=2), encoding='utf-8')
    manifest = dict(selected_core=winner, selection_split='val', core_kind=winner,
                    rank_shared=cfg.rank_shared, rank_slot=cfg.rank_slot,
                    artifact_path=str(art_path),
                    artifact_sha256=sha256(art_path.read_bytes()).hexdigest(),
                    geometry_sha256=best.geometry_sha256, hook_layers=list(cfg.hook_layers),
                    tap_layers=list(cfg.tap_layers), steps=cfg.steps, world_repeats=cfg.world_repeats,
                    wall_s=round(perf_counter() - started, 2))
    (cfg.output_dir / 'hyper_train_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return best, mechanism, costs


def build_router_action_episodes(repeats: int = 12, *, seed: int = 97) -> tuple[SyntheticEpisode, ...]:
    """Balanced bilingual router, NULL-abstention, zero-overlap semantic, override, and action/span episodes."""
    rng = random.Random(seed)
    phrases_zh = ('早安小太阳', '晚安好梦哦', '今天辛苦啦', '我想喝奶茶', '记得带雨伞', '马上就到家',
                  '开会别迟到', '周末去看海', '今晚吃火锅', '星光真好看')
    phrases_en = ('good morning friend', 'see you tomorrow', 'check the build', 'sync completed',
                  'coffee is ready', 'miss you lots', 'heading home now', 'safe travels')
    personas_zh = (
        ('青岚', '小星星', '温柔语气道别', '按我们约定的身份和称呼，跟我说一句道别。'),
        ('晨雾', '阿云', '轻松口吻打招呼', '用你记住的昵称和身份，向我打声招呼。'),
        ('林汐', '小橘子', '俏皮风格鼓励我', '用我们设定的角色和称谓，鼓励我一下。'),
        ('星野', '小舟', '温暖口吻祝好梦', '请以你记得的身份和称呼，祝我做个好梦。'),
    )
    semantic_pairs = (
        ('我对花生和杏仁严重过敏，餐饮必须彻底避开坚果类食材。', '帮我安排聚餐菜谱时要特别避开哪类禁忌？', '坚果'),
        ('我每天晚上十一点到次日七点值夜班，白天必须补觉。', '如果约我沟通项目，什么时段最不方便打扰？', '白天'),
        ('I work overnight shifts at the hospital and sleep until 3 PM.', 'Why should daytime meetings be avoided for me?', 'overnight shifts'),
        ('I adopted a rescued greyhound named Milo last winter.', 'Tell me about my pet companion.', 'Milo'),
    )
    unans_zh = (
        ('产线{i}号的默认打包格式是 CBOR-20，主控节点在北二机房。', '产线{i}号的冷却液采购供应商是哪家公司？'),
        ('顾问赵明轩负责华东区大客户续约，办公地点在杭州。', '赵明轩本科毕业于哪所大学？'),
        ('[2023-05-08] 晓妍: 我上周报名了陶瓷手作课，还买了新陶轮。', '晓妍最喜欢的汽车品牌是什么？'),
    )
    unans_en = (
        ('[2023-06-12] Hannah: I started learning violin and joined a chamber club.', 'What is Hannah\'s shoe size?'),
        ('[2023-07-04] Owen: We hiked Mount Rainier and camped near Sunrise.', 'Which bank does Owen use for his mortgage?'),
        ('Node-{i} archive server listens on port 5120 in bay-west-2.', 'What is the physical rack serial number of Node-{i}?'),
    )
    out: list[SyntheticEpisode] = list(build_training_worlds(repeats=max(1, repeats // 4), seed=seed, include_writer_spans=False))
    for i in range(repeats):
        out.extend(_random_cf_pairs(rng, i + 100))
        p_zh = phrases_zh[i % len(phrases_zh)]
        p_en = phrases_en[i % len(phrases_en)]
        c_zh = (f'[2026-09-11] user: {p_zh}！{p_zh}。', f'[2026-09-12] assistant: 收到。', f'[2026-09-12] user: {p_zh}。')
        c_en = (f'[2026-09-11] user: {p_en}!', f'[2026-09-12] assistant: Noted.', f'[2026-09-12] user: {p_en}.')
        date_hdr = f'Current Date: 2026/09/{12 + (i % 9):02d} (Sat) 18:00\n'
        # Diverse COUNT across all TIME_OPS, SPEAKER_REFS, MATCH_RULES, COUNT_UNITS (strictly quoted verbatim phrases)
        count_specs = (
            (f'我昨天说了多少句『{p_zh}』？', p_zh, 'user', 'yesterday', 'normalized', 'utterances', c_zh),
            (f'{date_hdr}我昨天说了多少句『{p_zh}』？', p_zh, 'user', 'yesterday', 'normalized', 'utterances', c_zh),
            (f'昨天我发过几次“{p_zh}”？', p_zh, 'user', 'yesterday', 'normalized', 'utterances', c_zh),
            (f'昨天助手一共回复了几句「{p_zh}」？', p_zh, 'assistant', 'yesterday', 'normalized', 'utterances', c_zh),
            (f'我今天说了多少句『{p_zh}』？', p_zh, 'user', 'today', 'normalized', 'utterances', c_zh),
            (f'在 2026-09-11 到 2026-09-14 期间我说“{p_zh}”几句话？', p_zh, 'user', 'explicit_range', 'normalized', 'utterances', c_zh),
            (f'全部记录里我一共说过几次『{p_zh}』？', p_zh, 'user', 'all', 'normalized', 'utterances', c_zh),
            (f'How many times did I say "{p_en}" yesterday?', p_en, 'user', 'yesterday', 'normalized', 'utterances', c_en),
            (f'{date_hdr}How many times did I say "{p_en}" yesterday?', p_en, 'user', 'yesterday', 'normalized', 'utterances', c_en),
            (f'How many utterances contain "{p_en}" today?', p_en, 'user', 'today', 'normalized', 'utterances', c_en),
            (f'Count how many messages mentioned "{p_en}" between 2026-09-11 and 2026-09-14.', p_en, 'all', 'explicit_range', 'literal', 'messages', c_en),
            (f'How many times did I say "{p_en}" in total?', p_en, 'user', 'all', 'normalized', 'utterances', c_en),
        )
        for j, (q, phr, spk, top, mrule, cunit, chs) in enumerate(count_specs):
            out.append(SyntheticEpisode(f'ra-{i}-cnt-{j}', 'A', 'CTX_STREAM', chs, q, '2', '', (0, 2),
                                        action='COUNT', phrase=phr, speaker_ref=spk, time_op=top,
                                        match_rule=mrule, count_unit=cunit))
        # Strict First-Principles SEARCH & WINDOW: ONLY quoted verbatim quotes ('literal') and exact calendar date/duration/quantity lookups ('normalized')
        ep_people_en = ('Clara', 'Elena', 'Marcus', 'Julian')
        ep_people_zh = ('林岚', '苏瑾', '陈默', '顾言')
        ep_events_en = ('woodcarving workshop', 'sailing regatta', 'botanical lecture', 'origami exhibition')
        ep_events_zh = ('木雕工坊', '水上帆船赛', '植物讲座', '折纸展览')
        ep_crafts_en = ('watercolors', 'lanterns', 'tapestries', 'sculptures')
        ep_places_en = ('Alderbay', 'Pinebrook', 'Fernwick', 'Cedarvale')
        pe_en, pe_zh = ep_people_en[i % len(ep_people_en)], ep_people_zh[i % len(ep_people_zh)]
        other_en = ep_people_en[(i + 1) % len(ep_people_en)]
        other_zh = ep_people_zh[(i + 1) % len(ep_people_zh)]
        ev_en, ev_zh = ep_events_en[i % len(ep_events_en)], ep_events_zh[i % len(ep_events_zh)]
        cr_obj_en, pl_en = ep_crafts_en[i % len(ep_crafts_en)], ep_places_en[i % len(ep_places_en)]
        c_ep_en = (f'[10:15 am on 12 May, 2026] {pe_en}: I attended two sessions of the {ev_en} over four days after moving from {pl_en}, '
                   f'raised $350 for the {pl_en} animal shelter, and finished reading a mystery novel plus three {cr_obj_en} and a brass sundial gift from my aunt.',)
        c_ep_zh = (f'[2026-05-12] {pe_zh}: 我从旧城搬来后一共参加过两次{ev_zh}活动、花了四天时间，还收到了姑姑送的黄铜日晷。',)
        c_ep_2spk_en = (f'{c_ep_en[0]}\n[10:18 am on 12 May, 2026] {other_en}: Congrats {pe_en}, that {ev_en} and mystery novel sound wonderful!',)
        c_ep_2spk_zh = (f'{c_ep_zh[0]}\n[2026-05-12] {other_zh}: 太赞了{pe_zh}，那场活动听起来很有意思！',)
        for j, (q, phr, act, spk, top, mrule, chs) in enumerate((
            (f'查找“{p_zh}”的原话。', p_zh, 'SEARCH', 'all', 'all', 'literal', c_zh),
            (f'请翻出昨天包含『{p_zh}』的原始对话。', p_zh, 'SEARCH', 'all', 'yesterday', 'literal', c_zh),
            (f'Find the exact quote mentioning "{p_en}".', p_en, 'SEARCH', 'all', 'all', 'literal', c_en),
            (f'Search yesterday messages for "{p_en}".', p_en, 'SEARCH', 'all', 'yesterday', 'literal', c_en),
            (f'When did {pe_en} attend the {ev_en}?', f'{pe_en} attend the {ev_en}', 'SEARCH', 'all', 'all', 'normalized', c_ep_en),
            (f'When is {pe_en} planning on attending the {ev_en}?', f'{pe_en} planning on attending the {ev_en}', 'SEARCH', 'all', 'all', 'normalized', c_ep_en),
            (f'What date did {pe_en} attend the {ev_en}?', f'{pe_en} attend the {ev_en}', 'SEARCH', 'all', 'all', 'normalized', c_ep_en),
            (f'How long ago did {pe_en} move from {pl_en}?', f'{pe_en} move from {pl_en}', 'SEARCH', 'all', 'all', 'normalized', c_ep_en),
            (f'How long has {pe_en} lived in {pl_en}?', f'{pe_en} lived in {pl_en}', 'SEARCH', 'all', 'all', 'normalized', c_ep_en),
            (f"When was {pe_en}'s {ev_en}?", f"{pe_en}'s {ev_en}", 'SEARCH', 'all', 'all', 'normalized', c_ep_en),
            (f"How long ago was {pe_en}'s {ev_en}?", f"{pe_en}'s {ev_en}", 'SEARCH', 'all', 'all', 'normalized', c_ep_en),
            (f"{date_hdr}How long ago was {pe_en}'s {ev_en}?", f"{pe_en}'s {ev_en}", 'SEARCH', 'all', 'all', 'normalized', c_ep_en),
            (f'How many sessions of the {ev_en} did I attend?', f'sessions of the {ev_en}', 'SEARCH', 'user', 'all', 'normalized', c_ep_en),
            (f'{date_hdr}How many sessions of the {ev_en} did I attend?', f'sessions of the {ev_en}', 'SEARCH', 'user', 'all', 'normalized', c_ep_en),
            (f'{date_hdr}How many days did I spend attending the {ev_en}?', f'attending the {ev_en}', 'SEARCH', 'user', 'all', 'normalized', c_ep_en),
            (f'{date_hdr}How much money did I raise for the {pl_en} animal shelter?', f'{pl_en} animal shelter', 'SEARCH', 'user', 'all', 'normalized', c_ep_en),
            (f'{date_hdr}Which mystery novel did I finish reading a week ago?', 'mystery novel', 'SEARCH', 'user', 'all', 'normalized', c_ep_en),
            (f'{date_hdr}You told me earlier about {pl_en} transit timetables; which timetable did you recommend?', f'{pl_en} transit timetables', 'SEARCH', 'assistant', 'all', 'normalized', c_ep_en),
            (f'{date_hdr}I remember you told me about {pl_en} transit timetables earlier. Can you remind me of the details?', f'{pl_en} transit timetables', 'SEARCH', 'assistant', 'all', 'normalized', c_ep_en),
            (f'Can you remind me what you explained earlier about the {ev_en}?', ev_en, 'SEARCH', 'assistant', 'all', 'normalized', c_ep_en),
            (f'{date_hdr}What was the name of the {pl_en} doctor I mentioned visiting?', f'{pl_en} doctor', 'SEARCH', 'user', 'all', 'normalized', c_ep_en),
            (f'{date_hdr}Which {cr_obj_en} did I mention collecting earlier?', cr_obj_en, 'SEARCH', 'user', 'all', 'normalized', c_ep_en),
            (f'{pe_zh}是什么时候去参加{ev_zh}的？', f'{pe_zh}是什么时候去参加{ev_zh}', 'SEARCH', 'all', 'all', 'normalized', c_ep_zh),
            (f'{date_hdr}我记得你之前跟我讲过{ev_zh}的细节，能再提醒我一下吗？', ev_zh, 'SEARCH', 'assistant', 'all', 'normalized', c_ep_zh),
            (f'{date_hdr}我一共参加过几次{ev_zh}活动？', ev_zh, 'SEARCH', 'user', 'all', 'normalized', c_ep_zh),
            (f'{date_hdr}我在{ev_zh}上一共花了多少天时间？', ev_zh, 'SEARCH', 'user', 'all', 'normalized', c_ep_zh),
            ('查看昨天的全部原始对话记录。', '', 'WINDOW', 'all', 'yesterday', 'literal', c_zh),
            ('列出 2026-09-11 到 2026-09-14 的原始消息。', '', 'WINDOW', 'all', 'explicit_range', 'literal', c_zh),
            ('Show all raw messages from yesterday.', '', 'WINDOW', 'all', 'yesterday', 'literal', c_en),
            ('List all raw messages from today.', '', 'WINDOW', 'all', 'today', 'literal', c_en),
        )):
            out.append(SyntheticEpisode(f'ra-{i}-nb-{j}', 'A', 'CTX_STREAM', chs, q, phr or 'ok', '', (0,),
                                        action=act, phrase=phr, speaker_ref=spk, time_op=top, match_rule=mrule))
        zh_sports = ('排球扣杀', '击剑步法', '赛艇双桨', '羽毛球双打')
        zh_crafts = ('木刻版画', '剑山插花', '陶轮拉坯', '手工皮具')
        en_sports = ('fencing footwork', 'rowing sculls', 'archery target', 'badminton doubles')
        en_crafts = ('linocut printmaking', 'sourdough baking', 'leather bookbinding', 'bonsai pruning')
        # Conversational facts, preferences, multi-session syntheses, open inferences, and MCQs stay strictly DIRECT
        for j, (q, ans, chs, sup) in enumerate((
            (f'What did {pe_en} research before joining the {ev_en}?', ev_en, c_ep_en, (0,)),
            (f'Where has {pe_en} practiced {cr_obj_en}?', pl_en, c_ep_en, (0,)),
            (f'What {cr_obj_en} has {pe_en} finished?', cr_obj_en, c_ep_en, (0,)),
            (f'What gift did {pe_en} receive from her aunt?', 'brass sundial', c_ep_en, (0,)),
            (f'Why did {pe_en} support the {pl_en} animal shelter?', pl_en, c_ep_en, (0,)),
            (f'Would {pe_en} likely enjoy an indoor {cr_obj_en} gallery or a motocross rally?', cr_obj_en, c_ep_en, (0,)),
            (f'{pe_zh}收到了姑姑送的什么礼物？', '黄铜日晷', c_ep_zh, (0,)),
            (f'为什么{pe_zh}对{ev_zh}感兴趣？', ev_zh, c_ep_zh, (0,)),
            (f'{pe_zh}平时更可能喜欢手工展览还是极限越野？', ev_zh, c_ep_zh, (0,)),
            # Cross-speaker adversarial unanswerable lures (preventing SEARCH override on cat5_adversarial!)
            (f'What brass sundial gift did {other_en} receive from her aunt?', 'Not mentioned', c_ep_2spk_en, ()),
            (f'Why did {other_en} move from {pl_en}?', 'Not mentioned', c_ep_2spk_en, ()),
            (f'{other_zh}收到了姑姑送的哪件礼物？', 'Not mentioned', c_ep_2spk_zh, ()),
        )):
            out.append(SyntheticEpisode(f'ra-{i}-dirconv-{j}', 'A', 'CTX_STREAM', chs, q, ans, '', sup, action='DIRECT'))
        out.append(SyntheticEpisode(
            f'ra-{i}-mcq4-en', 'A', 'CTX_STREAM',
            (f'I prefer {en_crafts[i % len(en_crafts)]} on quiet evenings.',),
            f'Which response best fits my evening preference?\n(A) {en_crafts[i % len(en_crafts)]}\n'
            f'(B) skydiving\n(C) motocross\n(D) ice hockey\nAnswer with the option letter only.',
            'A', 'B', (0,), action='DIRECT',
        ))
        out.append(SyntheticEpisode(
            f'ra-{i}-entrel-en', 'A', 'KB_OMEGA',
            (f'Fact: The spouse of {pe_en} Vane is a citizen of {pl_en}.',),
            f'The spouse of {pe_en} Vane is a citizen of which country or town?',
            pl_en, '', (0,), action='DIRECT',
        ))
        sp_zh, cr_zh = zh_sports[i % len(zh_sports)], zh_crafts[(i + 1) % len(zh_crafts)]
        out.append(SyntheticEpisode(
            f'ra-{i}-comp-zh', 'A', 'CTX_STREAM',
            (f'[2026-09-05] user: 我周末固定参加{sp_zh}社团训练。',
             f'[2026-09-08] user: 天冷休息时我喜欢在家研究{cr_zh}作品。'),
            f'结合之前聊过的社团{sp_zh}训练与居家{cr_zh}安排，概括这两项日常经验。',
            f'{sp_zh} {cr_zh}', '', (0, 1), action='DIRECT',
        ))
        sp_en, cr_en = en_sports[i % len(en_sports)], en_crafts[(i + 1) % len(en_crafts)]
        out.append(SyntheticEpisode(
            f'ra-{i}-comp-en', 'A', 'CTX_STREAM',
            (f'[2026-09-05] user: Every Saturday morning I practice {sp_en} drills at the club.',
             f'[2026-09-08] user: On quiet evenings indoors I enjoy {cr_en} at my desk.'),
            f'Summarize both my Saturday {sp_en} club practice and indoor {cr_en} hobby.',
            f'{sp_en} {cr_en}', '', (0, 1), action='DIRECT',
        ))
        # Zero-lexical-overlap semantic recall
        name, nick, tone, pq = personas_zh[i % len(personas_zh)]
        out.append(SyntheticEpisode(f'ra-{i}-persona-sem', 'A', 'CTX_STREAM',
                                    (f'[2026-09-10] user: 你叫{name}，叫我{nick}，用{tone}。',), pq, f'{name} {nick}', '', (0,)))
        s_txt, s_q, s_ans = semantic_pairs[i % len(semantic_pairs)]
        out.append(SyntheticEpisode(f'ra-{i}-sem', 'A', 'CTX_STREAM', (s_txt,), s_q, s_ans, '', (0,)))
        # Same-entity unanswerable NULL episodes (cat5_adversarial defense!)
        for j, (ut, uq) in enumerate((*unans_zh, *unans_en)):
            out.append(SyntheticEpisode(f'ra-{i}-unans-{j}', 'A', 'CTX_STREAM',
                                        (ut.format(i=i + 10),), uq.format(i=i + 10), 'Not mentioned', '', ()))
    return tuple(out)


def _shuffled_router_bank(ep_i: int, row_i: dict, pool_src, rows_src, n_dist: int, tag: str, rng: random.Random):
    ep_cur = row_i['ep']
    pos_items = [(ti, (ep_i, ti), row_i['taps'][ti]) for ti in range(len(row_i['taps']))]
    dist_items = []
    if n_dist > 0 and len(pool_src) > len(pos_items):
        other = [p for p in pool_src if p[0] != ep_i]
        for ci, ti in rng.sample(other, min(n_dist, len(other))):
            dist_items.append((ci, ti))
    slots_order = ['pos'] * len(pos_items) + ['dist'] * len(dist_items)
    rng.shuffle(slots_order)
    base_seq = rng.randint(1, 400)
    entries, ep_sids_out, ep_pos_idx = [], [''] * len(pos_items), [0] * len(pos_items)
    pi_ptr = di_ptr = 0
    for offset, kind in enumerate(slots_order):
        seq_val = base_seq + offset
        if kind == 'pos':
            ti, key_ct, taps = pos_items[pi_ptr]
            m = _episode_slot_meta(ep_cur, ti, seq_val)
            ep_sids_out[ti] = m.slot_id
            ep_pos_idx[ti] = len(entries)
            entries.append((m, key_ct, taps))
            pi_ptr += 1
        else:
            ci, ti = dist_items[di_ptr]
            dm = _episode_slot_meta(rows_src[ci]['ep'], ti, seq_val)
            dm = SlotMeta(f'{tag}:{seq_val}:{dm.slot_id}', dm.track, dm.source_msg_id,
                          dm.start_turn_id, dm.end_turn_id, dm.char_span, seq_val,
                          claim_text=dm.claim_text, scope_weight=dm.scope_weight,
                          confidence=dm.confidence, condition_type=dm.condition_type)
            entries.append((dm, (ci, ti), rows_src[ci]['taps'][ti]))
            di_ptr += 1
    return entries, ep_sids_out, ep_pos_idx, base_seq + len(slots_order)


def _fit_router_and_action_heads(net: HyperBridgeNet, cached_tr: list[dict], cfg: HyperTrainConfig, device, *,
                                 started: float, calibrate_router: bool, freeze_writer: bool,
                                 steps: int | None = None, base_lr: float | None = None) -> None:
    """Single authoritative optimization loop for endogenous action heads and (optional) disjoint read-router heads."""
    act_modules = (net.action_head, net.span_head, net.span_query,
                   net.time_head, net.match_head, net.count_head, net.speaker_head)
    router_modules = (net.query_proj, net.atom_status, net.atom_key, net.read_input,
                      net.rel_order, net.rel_attn, net.read_head, net.head_budget, net.override_head)
    saved_req = {id(p): p.requires_grad for p in net.parameters()}
    if freeze_writer:
        allowed = [p for mod in act_modules for p in mod.parameters()]
        if calibrate_router:
            allowed.extend(p for mod in router_modules for p in mod.parameters())
            allowed.extend((net.null_state, net.lex_weight))
        allowed_ids = {id(p) for p in allowed}
        for p in net.parameters():
            p.requires_grad_(id(p) in allowed_ids)
        train_params = [p for p in net.parameters() if p.requires_grad]
    else:
        for p in net.parameters():
            p.requires_grad_(True)
        train_params = list(net.parameters())
    try:
        total_steps = int(cfg.steps if steps is None else steps)
        lr0 = float(cfg.learning_rate if base_lr is None else base_lr)
        fixed_enc: dict[tuple[int, int], tuple[Tensor, Tensor]] = {}
        if calibrate_router and freeze_writer:
            net.eval()
            with torch.no_grad():
                for ci, row_c in enumerate(cached_tr):
                    for ti, taps_c in enumerate(row_c['taps']):
                        m0 = _episode_slot_meta(row_c['ep'], ti, 0)
                        enc0 = net.encode_chunk({l: t.to(device) for l, t in taps_c.items()}, m0)
                        fixed_enc[(ci, ti)] = (enc0['keys'].detach(), enc0['state_vec'].detach())
        net.train()
        opt = torch.optim.AdamW(train_params, lr=lr0, weight_decay=1e-4)
        rng = random.Random(cfg.seed + (0 if calibrate_router else 31))
        by_act = {a: [idx for idx, row in enumerate(cached_tr) if row['ep'].action == a] for a in ACTION_NAMES}
        nonempty_acts = [a for a, idxs in by_act.items() if idxs]
        odd_pool = [a for a in ('DIRECT', 'SEARCH') if by_act[a]] or nonempty_acts
        pool_chunks = [(ci, ti) for ci, row in enumerate(cached_tr) for ti in range(len(row['taps']))] if calibrate_router else []
        dummy_i8 = torch.zeros(1, dtype=torch.int8, device=device)
        dummy_f = torch.ones(1, dtype=torch.float32, device=device)
        accum = 1 if not calibrate_router else max(1, cfg.grad_accum)
        opt.zero_grad(set_to_none=True)
        for step in range(total_steps):
            act_name = (nonempty_acts[(step // 2) % len(nonempty_acts)]
                        if step % 2 == 0 else odd_pool[(step // 2) % len(odd_pool)])
            ep_idx = rng.choice(by_act[act_name] or by_act['DIRECT'])
            row = cached_tr[ep_idx]
            ep = row['ep']
            lr_s = 0.1 + 0.9 * (0.5 * (1 + math.cos(math.pi * step / max(1, total_steps))))
            for g in opt.param_groups:
                g['lr'] = lr0 * lr_s
            h_p = row['h_probe'].to(device)
            act = net.forward_act(h_p, row['u_hiddens'].to(device))
            losses = [2.0 * F.cross_entropy(act['action_logits'].reshape(1, -1),
                                            torch.tensor([ACTION_NAMES.index(ep.action)], device=device))]
            if calibrate_router:
                n_d = rng.randint(max(1, cfg.bank_distractors // 2), max(1, cfg.bank_distractors)) if cfg.bank_distractors > 0 else 0
                bank_entries, ep_sids, ep_pos_idx, max_seq = _shuffled_router_bank(
                    ep_idx, row, pool_chunks, cached_tr, n_d, f'dist:{step}', rng)
                records = []
                for meta, key_ct, taps in bank_entries:
                    if freeze_writer:
                        k_fix, s_fix = fixed_enc[key_ct]
                    else:
                        enc = net.encode_chunk({l: t.to(device) for l, t in taps.items()}, meta)
                        k_fix, s_fix = enc['keys'], enc['state_vec']
                    records.append(SlotRecord(meta, k_fix, s_fix, dummy_i8, dummy_i8, dummy_f, dummy_f, dummy_f, net.core_kind))
                edge_map = {}
                wm = max_seq if ep.track.lower() == 'kb_omega' else -1
                if ep.track.lower() == 'kb_omega':
                    for o, n, lbl in ep.overrides:
                        if o < len(ep_sids) and n < len(ep_sids):
                            edge_map[(ep_sids[o], ep_sids[n])] = bool(lbl)
                read = net.forward_read(h_p, DualTrackBankView(tuple(records), {}, edge_map, {}, wm), query_text=ep.question)
                rec_map = {r.meta.slot_id: idx + 1 for idx, r in enumerate(read['records'])}
                pos_ids = [ep_sids[i] for i in ep.support]
                if all(sid in rec_map for sid in pos_ids):
                    fy_t, rt = _build_read_targets(read, [rec_map[sid] for sid in pos_ids])
                    losses.append(fenchel_young_sparsemax_loss(read['z_read'], fy_t.expand_as(read['z_read'])).mean())
                    if not ep.support or (ep.action == 'DIRECT' and not ep.overrides):
                        post = torch.cat((read['p0_prime'][:, None], read['pi']), dim=1)
                        losses.append((read['head_weights'] @ post - rt).square().sum())
                pos_coarse = [ep_pos_idx[i] for i in ep.support if i < len(ep_pos_idx)]
                if pos_coarse:
                    c = read['coarse_logits']
                    losses.append(2.0 * (torch.logsumexp(c, -1) - torch.logsumexp(c[pos_coarse], -1)))
                ov_truth = {(ep_sids[o], ep_sids[n]): lbl for o, n, lbl in ep.overrides if o < len(ep_sids) and n < len(ep_sids)}
                ov_l, ov_y = [], []
                for pair, lg in read['override_logits'].items():
                    ov_l.append(lg)
                    ov_y.append(ov_truth.get(pair, 0))
                if ov_l:
                    losses.append(fenchel_young_entmax15_loss(torch.stack(ov_l), F.one_hot(torch.tensor(ov_y, device=device), 2).float()).mean())
            if ep.action in ('COUNT', 'SEARCH', 'WINDOW'):
                for key, idx_v in (
                    ('speaker_logits', SPEAKER_REFS.index(ep.speaker_ref if ep.speaker_ref in SPEAKER_REFS else 'all')),
                    ('time_logits', TIME_OPS.index(_TIME_MAP.get(ep.time_op, 'all'))),
                    ('match_logits', MATCH_RULES.index(ep.match_rule if ep.match_rule in MATCH_RULES else 'literal')),
                    ('count_logits', COUNT_UNITS.index(ep.count_unit if ep.count_unit in COUNT_UNITS else 'utterances')),
                ):
                    losses.append(F.cross_entropy(act[key].reshape(1, -1), torch.tensor([idx_v], device=device)))
                if row['span'] is not None and len(act['span_logits']):
                    st, en = row['span']
                    losses.append(F.cross_entropy(act['span_logits'][:, 0].reshape(1, -1), torch.tensor([st], device=device)))
                    losses.append(F.cross_entropy(act['span_logits'][:, 1].reshape(1, -1), torch.tensor([en - 1], device=device)))
            total = sum(losses)
            (total / accum).backward()
            if (step + 1) % accum == 0 or step + 1 == total_steps:
                torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            if calibrate_router and (step == 0 or (step + 1) % max(1, total_steps // 8) == 0 or step + 1 == total_steps):
                print(f'[train_router] step={step + 1}/{total_steps} loss={float(total.detach()):.4f} '
                      f'lex_w={float(net.lex_weight.detach()):.3f} elapsed_s={perf_counter() - started:.1f}', flush=True)
        net.eval()
    finally:
        for p in net.parameters():
            p.requires_grad_(saved_req[id(p)])


def _calibrate_action_heads(net: HyperBridgeNet, model, tokenizer, cfg: HyperTrainConfig,
                            probe_layer: int, device, system: str = _SERVING_SYSTEM) -> None:
    """Calibrate only the 7 disjoint forward_act heads via _fit_router_and_action_heads; writer & router stay bit-identical."""
    reps = 1 if cfg.steps < 50 else max(6, cfg.world_repeats * 6)
    act_steps = 16 if cfg.steps < 50 else max(480, cfg.steps)
    eps = build_router_action_episodes(repeats=reps, seed=cfg.seed)
    probes = _extract_probe_and_taps(model, tokenizer, eps, cfg.tap_layers, probe_layer, device,
                                     system=system, include_taps=False)
    _fit_router_and_action_heads(net, probes, cfg, device, started=perf_counter(),
                                 calibrate_router=False, freeze_writer=True,
                                 steps=act_steps, base_lr=max(cfg.learning_rate, 1e-3))


def _extract_probe_and_taps(model, tokenizer, episodes, tap_layers, probe_layer, device,
                            system: str = _SERVING_SYSTEM, *, include_taps: bool = True):
    from slot.d2l_run import extract_tap_hiddens
    cached = []
    for ep in episodes:
        msgs = [{'role': 'system', 'content': system}, {'role': 'user', 'content': ep.question}]
        rendered = _render_no_think(tokenizer, msgs)
        enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = enc['input_ids'], enc['offset_mapping']
        start = rendered.index(ep.question)
        u_pos = [idx for idx, (a, b) in enumerate(offsets) if b > start and a < start + len(ep.question)]
        span = None
        if ep.phrase and ep.phrase in ep.question:
            p_start = start + ep.question.rfind(ep.phrase)
            p_end = p_start + len(ep.phrase)
            pos = [j for j, idx in enumerate(u_pos) if offsets[idx][1] > p_start and offsets[idx][0] < p_end]
            if pos:
                span = (pos[0], pos[-1] + 1)
        with torch.no_grad():
            h_layer = cache_prefix(model, ids, probe_layer + 1)[0][0].float()
            h_probe = h_layer[-1].clone()
            u_hiddens = h_layer[u_pos].clone()
            taps = (tuple({l: t.detach().float().cpu() for l, t in zip(
                tap_layers, extract_tap_hiddens(model, tokenizer, ch, tap_layers, max_len=512), strict=True
            )} for ch in ep.chunks) if include_taps else ())
        cached.append(dict(ep=ep, h_probe=h_probe, u_hiddens=u_hiddens, taps=taps, span=span))
    return cached


def train_provider_router(cfg: HyperTrainConfig, base_dir: Path, init_d2l_path: Path | None = None, *,
                          model=None, tokenizer=None, compiler=None,
                          net: HyperBridgeNet | None = None, freeze_writer: bool = False) -> tuple[ProviderHyperArtifact, dict]:
    """Train RMSNorm hybrid-key Sparsemax router + Ω override + balanced bilingual endogenous action heads."""
    from . import ModelGeometry
    started = perf_counter()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(cfg.cuda_memory_fraction)
    if model is None or tokenizer is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(str(base_dir), torch_dtype=dtype, local_files_only=True)
        model.to('cuda' if torch.cuda.is_available() else 'cpu')
        tokenizer = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
    model.eval().requires_grad_(False)
    decoder = ModelGeometry.inspect_model(model)[0]
    device = model.get_input_embeddings().weight.device
    n_layers = len(decoder.layers)
    probe_layer = n_layers // 2 - 1
    hidden_size = int(model.get_input_embeddings().weight.shape[-1])
    intermediate_size = int(decoder.layers[cfg.hook_layers[0]].mlp.down_proj.weight.shape[1])

    d2l_path_str = str(init_d2l_path) if init_d2l_path is not None else ''

    train_eps = build_router_action_episodes(repeats=cfg.world_repeats, seed=cfg.seed)
    val_eps = build_router_action_episodes(repeats=2, seed=cfg.seed + 1000)
    cached_tr = _extract_probe_and_taps(model, tokenizer, train_eps, cfg.tap_layers, probe_layer, device)
    cached_va = _extract_probe_and_taps(model, tokenizer, val_eps, cfg.tap_layers, probe_layer, device)
    print(f'[train_router] cached train={len(cached_tr)} val={len(cached_va)} in {perf_counter() - started:.1f}s', flush=True)

    torch.manual_seed(cfg.seed)
    if net is None:
        net = HyperBridgeNet(hidden_size, intermediate_size, n_layers=n_layers, tap_layers=cfg.tap_layers,
                             hook_layers=cfg.hook_layers, rank_shared=cfg.rank_shared, rank_slot=cfg.rank_slot,
                             key_dim=cfg.key_dim, d_model=cfg.d_model, read_heads=cfg.read_heads,
                             core_kind='shared', gamma=cfg.gamma).to(device)
    else:
        net = net.to(device)
    _fit_router_and_action_heads(net, cached_tr, cfg, device, started=started,
                                 calibrate_router=True, freeze_writer=freeze_writer)
    dummy_i8 = torch.zeros(1, dtype=torch.int8, device=device)
    dummy_f = torch.ones(1, dtype=torch.float32, device=device)
    rng_val = random.Random(cfg.seed + 999)
    # Held-out validation metrics
    act_ok = cnt_ok = cnt_tot = span_ok = span_tot = time_ok = time_tot = 0
    null_ok = null_tot = rec_ok = rec_tot = sem_ok = sem_tot = 0
    val_pool = [(ci, ti) for ci, row in enumerate(cached_va) for ti in range(len(row['taps']))]
    with torch.no_grad():
        for vi, row in enumerate(cached_va):
            ep = row['ep']
            h_p = row['h_probe'].to(device)
            obs = net.forward_act(h_p, row['u_hiddens'].to(device))
            pred_act = ACTION_NAMES[int(obs['action_logits'].argmax())]
            act_ok += int(pred_act == ep.action)
            if ep.action == 'COUNT':
                cnt_tot += 1; cnt_ok += int(pred_act == 'COUNT')
            if ep.action in ('COUNT', 'SEARCH', 'WINDOW'):
                time_tot += 1
                time_ok += int(TIME_OPS[int(obs['time_logits'].argmax())] == _TIME_MAP.get(ep.time_op, 'all'))
                if row['span'] is not None and len(obs['span_logits']):
                    span_tot += 1
                    st = int(obs['span_logits'][:, 0].argmax())
                    en = st + int(obs['span_logits'][st:, 1].argmax()) + 1
                    span_ok += int((st, en) == row['span'])
            # Position-blind router eval with 8 randomly interleaved distractors
            val_entries, ep_sids, _, _ = _shuffled_router_bank(vi, row, val_pool, cached_va, 8, f'vd:{vi}', rng_val)
            records = []
            for m, _kct, taps in val_entries:
                enc = net.encode_chunk({l: t.to(device) for l, t in taps.items()}, m)
                records.append(SlotRecord(m, enc['keys'], enc['state_vec'], dummy_i8, dummy_i8, dummy_f, dummy_f, dummy_f, net.core_kind))
            read = net.forward_read(h_p, DualTrackBankView(tuple(records), {}, {}, {}, -1), query_text=ep.question)
            mix = read['head_weights'] @ read['pi']
            p0 = float((read['head_weights'] @ read['p0_prime']).detach())
            if not ep.support:
                null_tot += 1; null_ok += int(p0 >= 0.5)
            elif ep.action == 'DIRECT':
                overridden_old = {o for o, _, lbl in ep.overrides if lbl}
                active_support = [i for i in ep.support if i < len(ep_sids) and i not in overridden_old]
                if active_support:
                    rec_tot += 1
                    top2 = {read['records'][j].meta.slot_id for j in mix.topk(min(2, len(mix))).indices.tolist() if float(mix[j]) > 1e-4}
                    hit = all(ep_sids[i] in top2 for i in active_support)
                    rec_ok += int(hit)
                    if '-sem' in ep.pair_id or '-persona-sem' in ep.pair_id:
                        sem_tot += 1; sem_ok += int(hit)
    metrics = dict(
        val_episodes=len(cached_va),
        action_acc=act_ok / max(1, len(cached_va)),
        count_acc=cnt_ok / max(1, cnt_tot),
        span_em=span_ok / max(1, span_tot),
        time_op_acc=time_ok / max(1, time_tot),
        null_specificity=null_ok / max(1, null_tot),
        router_top2_recall=rec_ok / max(1, rec_tot),
        zero_overlap_sem_recall=sem_ok / max(1, sem_tot),
        lex_weight=float(net.lex_weight.detach()),
        d2l_ckpt_path=d2l_path_str,
        wall_s=round(perf_counter() - started, 2),
    )
    artifact = ProviderHyperArtifact(net, d2l_ckpt_path=d2l_path_str,
                                     d2l_repo_dir=str(cfg.d2l_repo_dir) if cfg.d2l_repo_dir else '')
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    art_path = cfg.output_dir / 'hyper_artifact.pt'
    save_hyper_artifact(artifact, art_path)
    (cfg.output_dir / 'router_eval.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    manifest = dict(mode='train-router', artifact_path=str(art_path),
                    artifact_sha256=sha256(art_path.read_bytes()).hexdigest(),
                    geometry_sha256=artifact.geometry_sha256, d2l_ckpt_path=d2l_path_str,
                    hook_layers=list(cfg.hook_layers), tap_layers=list(cfg.tap_layers),
                    steps=cfg.steps, metrics=metrics)
    (cfg.output_dir / 'hyper_train_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return artifact, metrics


def run_self_test() -> dict:
    """Deterministic CPU checks directly against the real rolling.hyper_bridge module."""
    from tempfile import mkdtemp
    from types import SimpleNamespace
    import subprocess
    import unittest

    torch.manual_seed(96)
    torch.set_num_threads(1)

    class TinyTokenizer:
        is_fast, eos_token_id = True, 0
        def encode(self, text, **kw):
            return [ord(c) % 127 + 1 for c in text]
        def decode(self, ids, **kw):
            return ''.join(chr(int(i) - 1) for i in ids)
        def apply_chat_template(self, messages, **kw):
            return ''.join('<' + m['role'] + '>' + m['content'] for m in messages) + '<assistant>'
        def __call__(self, text, **kw):
            return dict(input_ids=self.encode(text), offset_mapping=[(i, i+1) for i in range(len(text))])

    class TinyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(8, 24, bias=False)
            self.mlp = nn.Module()
            self.mlp.up_proj, self.mlp.down_proj = nn.Linear(8, 8), nn.Linear(8, 8)
        def forward(self, h, **kwargs):
            q, k, v = self.qkv(h).chunk(3, -1)
            h = h + .1 * F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
            return h + .1 * self.mlp.down_proj(F.silu(self.mlp.up_proj(h)))

    class TinyTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding, self.head = nn.Embedding(128, 8), nn.Linear(8, 128, bias=False)
            self.model = nn.Module()
            self.model.layers, self.model.norm = nn.ModuleList(TinyLayer() for _ in range(36)), nn.LayerNorm(8)
        def get_input_embeddings(self): return self.embedding
        def get_output_embeddings(self): return self.head
        def forward(self, input_ids, **kwargs):
            h = self.embedding(input_ids)
            for layer in self.model.layers:
                h = layer(h, use_cache=False)
            return SimpleNamespace(logits=self.head(self.model.norm(h)))
        def generate(self, input_ids, max_new_tokens, **kwargs):
            for _ in range(max_new_tokens):
                input_ids = torch.cat((input_ids, self(input_ids).logits[:, -1].argmax(-1, keepdim=True)), -1)
            return input_ids

    class TinyCompiler:
        def __init__(self, model, tokenizer):
            self.base_model, self.tokenizer = model, tokenizer
            self.d2l_model = SimpleNamespace(hypernet=SimpleNamespace(layer_indices=tuple(range(36)), r=8,
                                             config=SimpleNamespace(use_bias=True)))
            self.pins, self.target_modules = {'max_chunk_len': 512}, ['down_proj']
        def encode_unit(self, text):
            g = torch.Generator().manual_seed(sum(text.encode()))
            factors = {f'layers.{i}.mlp.down_proj': (torch.randn(8, 8, generator=g) * .02,
                       torch.randn(8, 8, generator=g) * .02) for i in range(36)}
            return factors, torch.randn(36, 8, 16, generator=g) * .001

    model, tokenizer = TinyTransformer().eval().requires_grad_(False), TinyTokenizer()
    compiler = TinyCompiler(model, tokenizer)
    checks = {}

    class Contracts(unittest.TestCase):
        def test_isolation(self):
            for term in (*FORBIDDEN_B8_AND_BENCH_LEXEMES, 'major-hazards'):
                with self.assertRaises(RuntimeError):
                    assert_training_isolation('synthetic: ' + term)

        def test_worlds_and_real_receipts(self):
            worlds = build_dev_pairs()
            self.assertEqual(len({e.pair_id for e in worlds}), 16)
            train = build_training_worlds()
            self.assertTrue({'COUNT', 'SEARCH', 'WINDOW', 'DIRECT', 'CLARIFY'} <= {e.action for e in train})
            receipts = [e for e in train if e.receipt is not None]
            self.assertEqual(len(receipts), 12)
            for episode in receipts:
                if episode.receipt['mode'] == 'count':
                    self.assertEqual(episode.truth, '3')
                elif episode.pair_id.endswith('-tp-when-hop2'):
                    self.assertGreater(episode.receipt['total_matches'], 0)
                else:
                    self.assertIn('版本状态：', episode.receipt['formatted_obs'])
            checks['training_episodes'] = len(train)

        def test_d2l_svd_subspaces(self):
            g = torch.Generator().manual_seed(7)
            u = torch.linalg.qr(torch.randn(14, 4, generator=g)).Q.T
            v = torch.linalg.qr(torch.randn(12, 4, generator=g)).Q
            pairs = [(torch.randn(8, 4, generator=g) @ u, torch.randn(8, 4, generator=g) @ v.T) for _ in range(5)]
            a, b = extract_dictionary_svd({2: pairs}, 4)[2]
            torch.testing.assert_close(a @ a.T, torch.eye(4), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(b.T @ b, torch.eye(4), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(a.T @ a @ u.T, u.T, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(b @ b.T @ v, v, atol=1e-5, rtol=1e-5)
            warm = initialize_dictionary(model, tokenizer, build_dev_pairs('train'), (32, 35), rank=4, compiler=compiler)
            for a, b in warm.values():
                torch.testing.assert_close(a @ a.T, torch.eye(4), atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(b.T @ b, torch.eye(4), atol=1e-5, rtol=1e-5)
            activation = initialize_dictionary(model, tokenizer, build_dev_pairs('train')[:2], (32, 35), rank=4)
            for a, b in activation.values():
                torch.testing.assert_close(a @ a.T, torch.eye(4), atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(b.T @ b, torch.eye(4), atol=1e-5, rtol=1e-5)

        def test_exact_suffix_and_teacher_cache(self):
            episode = next(e for e in build_training_worlds() if e.action == 'COUNT')
            cached = cache_training_episodes(model, tokenizer, [episode], (32, 35), (8, 24))[0]
            ids = _chat_ids(tokenizer, episode.question, system=_SERVING_SYSTEM) + cached.target_ids.tolist()
            torch.testing.assert_close(forward_upper(model, cached.prefix), model(torch.tensor([ids])).logits)
            self.assertEqual(int(cached.target_ids[-1]), tokenizer.eos_token_id)
            self.assertIsNotNone(cached.user_span)
            self.assertTrue((cached.teacher[2] > 0).all())
            with self.assertRaises(RuntimeError):
                cache_training_episodes(model, tokenizer, [episode], (32, 35), (8, 24), max_seconds=0)
            checks['teacher_tail_bucket'] = True

        def test_real_hyperbridge_train_and_ablation(self):
            import shutil
            out_dir = Path(mkdtemp(prefix='.hyper-train-test-', dir=Path(__file__).resolve().parents[1]))
            def _cleanup():
                if not out_dir.exists():
                    return
                if Path('/usr/bin/trash').is_file():
                    subprocess.run(['/usr/bin/trash', str(out_dir)], check=False)
                else:
                    trash_dir = out_dir.parent / '.trash'
                    trash_dir.mkdir(exist_ok=True)
                    shutil.move(str(out_dir), str(trash_dir / out_dir.name))
            self.addCleanup(_cleanup)
            cfg = HyperTrainConfig(hook_layers=(32, 35), tap_layers=(8, 24), output_dir=out_dir, steps=6,
                                   learning_rate=1e-3, ablate_cores=True, rank_shared=4, rank_slot=2,
                                   key_dim=4, d_model=8, read_heads=2, world_repeats=1, bank_distractors=2,
                                   checkpoint_layers=True)
            art, mech, costs = train_provider_hyperbridge(cfg, Path('.'), model=model, tokenizer=tokenizer,
                                                          compiler=compiler)
            self.assertIn(mech.selected_core, ('per_layer', 'shared'))
            self.assertEqual(len(mech.rows), 2)
            self.assertEqual(len(costs.rows), 2)
            self.assertTrue((out_dir / 'hyper_artifact.pt').is_file())
            loaded = load_hyper_artifact(out_dir / 'hyper_artifact.pt')
            self.assertEqual(loaded.geometry_sha256, art.geometry_sha256)
            self.assertTrue(all(p.grad is None for p in model.parameters()))
            with self.assertRaises(RuntimeError):
                training_objective(torch.full((2, 128), float('nan')), torch.tensor([1, 2]),
                                   _topk_sparse_dist(torch.randn(2, 128), 1., 64),
                                   dict(read=torch.zeros(2, 2), coarse=torch.zeros(1), override=torch.zeros(1, 2),
                                        action=torch.zeros(5)),
                                   dict(action=0, read_target=None, coarse_positive=(), override=torch.tensor([-1]),
                                        span=None, speaker=0, time=0, match=0, count=0))
            checks['real_train_selected_core'] = mech.selected_core

        def test_core_selection_quality_first(self):
            common = dict(R=128, r=4, d_k=16, hook_layers=[32, 35], precision='bf16', samples=82)
            mechanism = MechanismTable([dict(common, core='per_layer', CF_PairAcc=.75),
                                        dict(common, core='shared', CF_PairAcc=.5)])
            costs = CostTable([dict(core='per_layer', slot_bytes=400), dict(core='shared', slot_bytes=200)])
            self.assertEqual(select_core(mechanism, costs), 'per_layer')

        def test_five_step_physical_audit(self):
            report = run_stage1_zero_audit(Stage1ZeroConfig(Path('.'), Path('.'), max_new_tokens=2), compiler=compiler)
            self.assertEqual(len(report.items), 128)
            self.assertEqual({r['pair_count'] for r in report.summary.values()}, {16})
            for row in report.items:
                self.assertTrue({'compiled', 'selected', 'delta_y', 'delta_logit', 'value_flip'} <= row.keys())
                self.assertTrue(row['delta_y'])
                if row['arm'] == 'empty':
                    self.assertTrue(all(r['ratio'] == 0 for r in row['delta_y']))
                if row['arm'] == 'd2l_native_manifest':
                    self.assertEqual(len(row['compiled']['shapes']), 72)
            checks['audit_receipts'] = len(report.items)

        def test_router_action_episodes_balanced_and_isolated(self):
            eps = build_router_action_episodes(repeats=2, seed=97)
            acts = {e.action for e in eps}
            times = {e.time_op for e in eps if e.action == 'COUNT'}
            self.assertTrue({'DIRECT', 'COUNT', 'SEARCH', 'WINDOW', 'CLARIFY'} <= acts)
            self.assertTrue({'yesterday', 'today', 'explicit_range', 'all'} <= times)
            self.assertTrue(any(not e.support and e.action == 'DIRECT' for e in eps))
            unquoted_search = [e for e in eps if e.action == 'SEARCH'
                               and not any(q in e.question for q in ('"', '“', '”', '『', '』', '「', '」'))]
            self.assertGreaterEqual(len(unquoted_search), 10)
            self.assertTrue(all(e.phrase and e.phrase in e.question for e in unquoted_search))
            dated_qty_search = [e for e in unquoted_search if e.question.startswith('Current Date:')
                                and ('How many' in e.question or 'How much' in e.question or '多少' in e.question)]
            self.assertGreaterEqual(len(dated_qty_search), 8)
            self.assertTrue(all('Current Date:' not in e.phrase and e.time_op == 'all' for e in dated_qty_search))
            self.assertTrue(any('(A)' in e.question and e.action == 'DIRECT' for e in eps))
            u_before = [t.clone() for t in (
                art_net.u, art_net.v, art_net.query_proj.weight, art_net.core_head.weight
            )] if (art_net := HyperBridgeNet(8, 8, n_layers=36, tap_layers=(8, 24), hook_layers=(32, 35),
                                             rank_shared=4, rank_slot=2, key_dim=4, d_model=8, read_heads=2)) else []
            act_before = art_net.action_head.weight.clone()
            _calibrate_action_heads(art_net, model, tokenizer,
                                    HyperTrainConfig(hook_layers=(32, 35), tap_layers=(8, 24), output_dir=Path('.'), steps=6),
                                    probe_layer=17, device='cpu')
            for b_t, a_t in zip(u_before, (art_net.u, art_net.v, art_net.query_proj.weight, art_net.core_head.weight)):
                self.assertTrue(torch.equal(b_t, a_t))
            self.assertFalse(torch.equal(act_before, art_net.action_head.weight))
            checks['router_action_episodes'] = len(eps)

        def test_open_vocab_equivariant_without_d2l(self):
            from . import ModelGeometry
            import re
            import shutil
            out_dir = Path(mkdtemp(prefix='.hyper-eq-test-', dir=Path(__file__).resolve().parents[1]))
            def _cleanup():
                if not out_dir.exists():
                    return
                if Path('/usr/bin/trash').is_file():
                    subprocess.run(['/usr/bin/trash', str(out_dir)], check=False)
                else:
                    trash_dir = out_dir.parent / '.trash'
                    trash_dir.mkdir(exist_ok=True)
                    shutil.move(str(out_dir), str(trash_dir / out_dir.name))
            self.addCleanup(_cleanup)

            class DisjointVocabTokenizer:
                is_fast, eos_token_id = True, 0
                def __init__(self):
                    self.vocab: dict[str, int] = {}
                def _id(self, tok: str) -> int:
                    if tok not in self.vocab:
                        self.vocab[tok] = (len(self.vocab) % 1020) + 2
                    return self.vocab[tok]
                def encode(self, text, **kw):
                    parts = re.findall(r'[A-Za-z0-9#:-]+|[\u4e00-\u9fff]|\S', str(text))
                    return [self._id(p) for p in parts] or [1]
                def decode(self, ids, **kw):
                    inv = {v: k for k, v in self.vocab.items()}
                    return ' '.join(inv.get(int(i), '?') for i in ids)
                def apply_chat_template(self, messages, **kw):
                    return ''.join('<' + m['role'] + '>' + m['content'] for m in messages) + '<assistant>'
                def __call__(self, text, **kw):
                    parts = list(re.finditer(r'[A-Za-z0-9#:-]+|[\u4e00-\u9fff]|\S', str(text)))
                    if not parts:
                        return dict(input_ids=[1], offset_mapping=[(0, max(1, len(str(text))))])
                    return dict(input_ids=[self._id(m.group(0)) for m in parts],
                                offset_mapping=[(m.start(), m.end()) for m in parts])

            class WideTinyTransformer(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.embedding = nn.Embedding(1024, 32)
                    self.pos_emb = nn.Embedding(256, 32)
                    self.head = nn.Linear(32, 1024, bias=False)
                    self.model = nn.Module()
                    self.model.layers = nn.ModuleList()
                    for _ in range(8):
                        blk = nn.Module()
                        blk.qkv = nn.Linear(32, 96, bias=False)
                        blk.mlp = nn.Module()
                        blk.mlp.up_proj, blk.mlp.down_proj = nn.Linear(32, 48), nn.Linear(48, 32)
                        def _fwd(h, _b=blk, **kw):
                            q, k, v = _b.qkv(h).chunk(3, -1)
                            h = h + .15 * F.scaled_dot_product_attention(q[None] if q.ndim == 2 else q,
                                                                         k[None] if k.ndim == 2 else k,
                                                                         v[None] if v.ndim == 2 else v, is_causal=True).reshape_as(h)
                            return h + .5 * _b.mlp.down_proj(F.silu(_b.mlp.up_proj(h)))
                        blk.forward = _fwd
                        self.model.layers.append(blk)
                    self.model.norm = nn.RMSNorm(32)
                    with torch.no_grad():
                        nn.init.orthogonal_(self.head.weight)
                        nn.init.normal_(self.embedding.weight, std=0.12)
                        nn.init.normal_(self.pos_emb.weight, std=0.05)
                def get_input_embeddings(self): return self.embedding
                def get_output_embeddings(self): return self.head
                def forward(self, input_ids, **kwargs):
                    pos = torch.arange(input_ids.shape[-1], device=input_ids.device).clamp_max(255)
                    h = self.embedding(input_ids) + self.pos_emb(pos)
                    hs = [h]
                    for layer in self.model.layers:
                        h = layer(h, use_cache=False)
                        hs.append(h)
                    return SimpleNamespace(logits=self.head(self.model.norm(h)), hidden_states=tuple(hs))

            torch.manual_seed(107)
            w_model = WideTinyTransformer().eval().requires_grad_(False)
            w_tok = DisjointVocabTokenizer()
            dec, mtype, _ = ModelGeometry.inspect_model(w_model)
            geom = ModelGeometry.from_model(w_model, dec, (7,), mtype)
            ext = geom.make_equivariant_extractor(w_model, w_tok, 7)
            e_tok, dp_top = ext('The approved value for alpha is 6411.', 7)
            self.assertEqual(e_tok.shape, (7, 32))
            self.assertEqual(dp_top.shape, (7, 48))
            cfg_eq = HyperTrainConfig(hook_layers=(5, 7), tap_layers=(2, 5), output_dir=out_dir,
                                      steps=400, learning_rate=6e-3, rank_shared=8, rank_slot=4,
                                      key_dim=8, d_model=16, read_heads=2, world_repeats=1,
                                      bank_distractors=2, grad_accum=1, checkpoint_layers=False)
            art_eq, mech_eq, _ = train_provider_hyperbridge(cfg_eq, Path('.'), model=w_model,
                                                            tokenizer=w_tok, compiler=None)
            self.assertIsNotNone(art_eq.equivariant_extractor)
            self.assertGreaterEqual(mech_eq.rows[0]['CF_PairAcc'], 0.75)
            self.assertTrue(all(p.grad is None for p in w_model.parameters()))
            from slot.d2l_run import extract_tap_hiddens
            free_hits, non_repeat_hits = 0, 0
            dev_check = [e for e in build_dev_pairs('val') if e.pair_id.endswith(('port', 'integer', 'region', 'encoding'))]
            with torch.no_grad():
                for ep in dev_check:
                    taps = {l: t for l, t in zip(cfg_eq.tap_layers,
                            extract_tap_hiddens(w_model, w_tok, ep.chunks[0], cfg_eq.tap_layers, max_len=512), strict=True)}
                    slot = encode_slot(taps, _episode_slot_meta(ep, 0, 0), art_eq)
                    self.assertEqual(float(slot.eq_ar_next_bf16[-1].abs().max()), 0.0)
                    view = DualTrackBankView((slot,), {slot.meta.slot_id: True}, {}, {}, 0)
                    p_ids = _chat_ids(w_tok, ep.question, system=_SERVING_SYSTEM)
                    h_probe = cache_prefix(w_model, p_ids, min(cfg_eq.hook_layers))[0][0, -1]
                    r_state = art_eq.net.forward_read(h_probe, view, query_text=ep.question)
                    def _free_delta(layer, x, _hp=h_probe, _v=view, _rs=r_state):
                        return route_and_act(_hp, x, _v, 'current_norm', art_eq,
                                             layer_idx=layer, action_enabled=False, read_state=_rs)[0]
                    cur = list(p_ids)
                    gen: list[int] = []
                    with _delta_hooks(w_model, cfg_eq.hook_layers, _free_delta):
                        for _ in range(8):
                            nxt = int(w_model(torch.tensor([cur])).logits[0, -1].argmax())
                            if nxt == w_tok.eos_token_id:
                                break
                            gen.append(nxt)
                            cur.append(nxt)
                    want_tok = w_tok.encode(ep.truth)[0]
                    if gen and gen[0] == want_tok:
                        free_hits += 1
                    if len(gen) < 2 or gen[1] != want_tok:
                        non_repeat_hits += 1
            self.assertGreaterEqual(free_hits, len(dev_check) * 3 // 4)
            self.assertGreaterEqual(non_repeat_hits, len(dev_check) * 3 // 4)
            checks['open_vocab_equivariant_cf_acc'] = mech_eq.rows[0]['CF_PairAcc']
            checks['open_vocab_free_decode_zero_repeat_release'] = non_repeat_hits

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    return dict(passed=result.wasSuccessful(), tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
        shared_bridge_tested=True, test_only_import_shim=False, shared_network_heads_tested=True, **checks)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('stage1-zero', 'train', 'train-router', 'self-test'), default='train')
    parser.add_argument('--self-test', action='store_true', help='Alias for --mode self-test')
    parser.add_argument('--base-dir', type=Path)
    parser.add_argument('--init-d2l-path', type=Path)
    parser.add_argument('--d2l-repo-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--hook-layers', type=int, nargs='+')
    parser.add_argument('--tap-layers', type=int, nargs='+')
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--world-repeats', type=int, default=8)
    parser.add_argument('--bank-distractors', type=int, default=6)
    parser.add_argument('--rank-shared', type=int, default=128)
    parser.add_argument('--rank-slot', type=int, default=4)
    parser.add_argument('--read-heads', type=int, default=6)
    parser.add_argument('--gamma', type=float, default=1.0)
    parser.add_argument('--core-kind', choices=('per_layer', 'shared'), default='per_layer')
    parser.add_argument('--ablate-cores', action='store_true')
    parser.add_argument('--cuda-memory-fraction', type=float, default=.9)
    parser.add_argument('--max-train-hours', type=float, default=5.0)
    args = parser.parse_args(argv)
    if args.self_test or args.mode == 'self-test':
        result = run_self_test()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result['passed'] else 1
    if args.base_dir is None or args.output_dir is None:
        parser.error('--base-dir and --output-dir are required')
    if not 0 < args.cuda_memory_fraction <= 1:
        parser.error('--cuda-memory-fraction must be in (0,1]')
    if args.mode == 'stage1-zero':
        if args.init_d2l_path is None:
            parser.error('stage1-zero requires --init-d2l-path')
        report = run_stage1_zero_audit(Stage1ZeroConfig(args.base_dir, args.init_d2l_path,
            args.output_dir / 'FiveStepAuditReport.json', args.d2l_repo_dir, args.cuda_memory_fraction))
        print(json.dumps(report.summary, ensure_ascii=False, indent=2))
        return 0 if report.summary['d2l_native_manifest']['paired_correct'] > 0 else 1
    if not args.hook_layers or not args.tap_layers:
        parser.error('--mode train/train-router requires --hook-layers and --tap-layers')
    cfg = HyperTrainConfig(tuple(args.hook_layers), tuple(args.tap_layers), args.output_dir,
                           steps=args.steps, learning_rate=args.lr, cuda_memory_fraction=args.cuda_memory_fraction,
                           ablate_cores=args.ablate_cores, max_train_hours=args.max_train_hours,
                           rank_shared=args.rank_shared, rank_slot=args.rank_slot, read_heads=args.read_heads,
                           gamma=args.gamma, world_repeats=args.world_repeats, bank_distractors=args.bank_distractors,
                           d2l_repo_dir=args.d2l_repo_dir, core_kind=args.core_kind)
    if args.mode == 'train-router':
        _, metrics = train_provider_router(cfg, args.base_dir, args.init_d2l_path)
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        return 0
    _, mech, costs = train_provider_hyperbridge(cfg, args.base_dir, args.init_d2l_path)
    print(json.dumps(dict(mechanism=asdict(mech), costs=asdict(costs)), ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
