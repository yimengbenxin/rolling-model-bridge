"""预装单元库、D2L 唯一合并权威、监督路由 UnitRouter、侧向抑制 Ω 与 native-slots 读出。"""

from collections import defaultdict
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
import threading
from time import perf_counter
from typing import NamedTuple
import unicodedata
from weakref import WeakKeyDictionary

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from slot import d2l_run
from slot.data import CompiledBank, _extract_attribute, _norm_space, render

PAYLOADS = ('d2l-chunk', 'd2l-assertion', 'native-slots')
ROUTER_STATES = ('supported', 'missing', 'unresolved')
_FORBIDDEN_LORA_MODULES = frozenset({'k_proj', 'v_proj'})
_CHAT_SUFFIX_RE = re.compile(
    r'(?:<\|im_end\|>\s*<\|im_start\|>assistant.*$)'
    r'|(?:(?:\s*(?:<\|im_end\|>|<\|im_start\|>(?:assistant)?|<\|endoftext\|>|<\|eot_id\|>|</s>|\[/INST\]))+\s*$)',
    re.I | re.S,
)
NEUTRAL_ANCHOR_TEXTS = (
    '一般设备日常巡检的基本流程和记录要求是什么？',
    '常规生产作业前需要完成哪些通用的安全检查？',
    '标准操作手册通常包含哪些主要章节和结构？',
    '车间物料入库验收的一般步骤应当如何安排？',
    '日常办公与现场交接班记录应当保留哪些要素？',
    '通用质量检验报告的归档周期通常如何管理？',
    '普通机械部件定期润滑保养的基本原则是什么？',
    '仓库环境温湿度日常监测的一般做法有哪些？',
    '常规仪器仪表在送检校准前应做好哪些准备？',
    '一般项目立项与阶段评审会议的通用议程是什么？',
    '现场异常情况上报与跟踪闭环的标准步骤是什么？',
    '通用文件版本受控与作废标识的基本规范有哪些？',
    '普通电气配电箱巡查时应关注哪些外观状态？',
    '日常能耗统计与月度台账核对的一般方法是什么？',
    '新员工入职安全培训与考核档案通常如何建立？',
    '常规备品备件领用与库存盘点的基本流程是什么？',
    'What is the general procedure for routine equipment inspection and logging?',
    'Which standard safety checks are commonly performed before daily operations?',
    'What main sections are typically included in an operating manual?',
    'How is incoming material verification usually organized in a warehouse?',
    'What basic items should be recorded during a standard shift handover?',
    'How are routine quality inspection reports generally archived and maintained?',
    'What are the basic principles for periodic lubrication of mechanical parts?',
    'How is ambient temperature and humidity routinely monitored in storage areas?',
    'What general preparation is needed before sending instruments for calibration?',
    'What agenda items are standard for a regular project review meeting?',
    'What is the typical workflow for reporting and closing a field incident?',
    'How are controlled documents versioned and marked when superseded?',
    'What visual indicators are checked during a routine electrical panel walkdown?',
    'How are monthly energy usage logs generally compiled and reconciled?',
    'How are onboarding safety training records typically organized and stored?',
    'What is the standard workflow for issuing spare parts and auditing inventory?',
)
_NEUTRAL_ANCHOR_EXTRA_ZH = (
    '一般规范性文件在发布实施后通常如何组织宣贯与解读？',
    '各类管理制度在定期评估与修订过程中遵循哪些通用程序？',
    '机构内部公文起草、审核与签发的一般流转环节有哪些？',
    '常规行政审批与备案事项的公示期限通常如何计算？',
    '单位年度工作计划的编制汇总与执行督办一般如何开展？',
    '通用合规检查清单的编制原则与留痕归档要求是什么？',
    '跨部门协作事项的牵头分工与会签反馈通常如何衔接？',
    '一般规章制度废止或更新后过渡期的衔接安排有哪些常见做法？',
)
_NEUTRAL_ANCHOR_EXTRA_EN = (
    'How are general administrative guidelines typically communicated after formal publication?',
    'What standard steps are followed during periodic review and revision of internal policies?',
    'What are the usual drafting, review, and sign-off stages for official memos?',
    'How are public notice periods generally calculated for routine administrative filings?',
    'How are annual operational plans normally compiled, approved, and tracked?',
    'What general principles apply to maintaining compliance checklists and audit trails?',
    'How are responsibilities and sign-offs usually coordinated in cross-department workflows?',
    'What common transition arrangements apply when an internal policy is updated or retired?',
)
NEUTRAL_ANCHOR_TEXTS_V3 = (
    *NEUTRAL_ANCHOR_TEXTS[:16],
    *_NEUTRAL_ANCHOR_EXTRA_ZH,
    *NEUTRAL_ANCHOR_TEXTS[16:],
    *_NEUTRAL_ANCHOR_EXTRA_EN,
)
_BGE_FRAMING_ANCHORS_ZH = (
    '仅依据现行文本，对有关事项作了什么规定，相关业务应如何处理，可以作出什么具体判断或处理，该规定的适用边界是什么？',
    '依据上述条文规定，对有关事项作了什么规定，相关业务应如何处理，可以作出什么具体判断，适用边界是什么？',
    '根据现行资料规定，对有关事项作了什么规定，相关业务应当如何处理，可以作出什么具体判断或处理？',
    '按照本条规定，对有关事项作了什么规定，相关业务应如何处理，该规定的适用边界是什么，有哪些具体要求？',
    '仅依据该条内容，对有关事项作了什么规定，相关业务应如何处理，可以作出什么具体判断或处理？',
    '依照现行规定，对有关事项作了什么规定，相关业务应如何处理，该规定的适用边界是什么，是多少？',
    '根据上述规定，对有关事项作了什么规定，可以作出什么具体判断或处理，相关业务应如何处理？',
    '仅依据有关规定，该规定的适用边界是什么，对有关事项作了什么规定，相关业务应如何处理？',
)
_BGE_FRAMING_ANCHORS_EN = (
    'Within this context, what does the summary state about how this should be handled or what is specified?',
    'According to the reference summary, what is stated about this item and what specific rule applies?',
    'Within these records, what does the summary state about what is specified or required under the current setup?',
    'Based on the summary, what is stated about how this case should be handled and what is specified?',
    'Within the current configuration, what does the summary state about this point and what is stated?',
    'According to the material, what does the summary state about what is stated or specified for this?',
    'Within this section, what is stated about the applicable rule and what does the summary state?',
    'Under the stated summary, what is specified about how this should be handled within these bounds?',
)
BGE_ANCHOR_TEXTS = (
    *NEUTRAL_ANCHOR_TEXTS_V3[:24],
    *_BGE_FRAMING_ANCHORS_ZH,
    *NEUTRAL_ANCHOR_TEXTS_V3[24:],
    *_BGE_FRAMING_ANCHORS_EN,
)
_BYPASS_LORA: ContextVar[bool] = ContextVar('_BYPASS_LORA', default=False)
_REQUEST_DELTA_MAP: ContextVar[dict | None] = ContextVar('_REQUEST_DELTA_MAP', default=None)
_DISPATCH_LOCK = threading.Lock()
_DISPATCH_REGISTRY: WeakKeyDictionary = WeakKeyDictionary()


def _unwrap_base(model):
    """去掉 D2L 外壳（带 hypernet），返回能前向和 generate 的模型；普通 HF 模型原样返回（HF 自带的 base_model 属性指向不带 lm_head 的骨干，不能用它判断）。"""
    return model.base_model if hasattr(model, 'hypernet') else model


def _base_layers(model):
    """解码器层列表；沿 .model 和 .language_model 解开 PEFT 与生成模型外壳。"""
    m = _unwrap_base(model)
    while hasattr(m, 'model') or hasattr(m, 'language_model'):
        m = m.model if hasattr(m, 'model') else m.language_model
    return m.layers


def _model_device(model):
    return next(_unwrap_base(model).parameters()).device


def _resolve_route_layer(route_layer, n_layers):
    idx = int(route_layer)
    if idx < 0:
        raise ValueError(f'路由层号不能为负：{route_layer}')
    return idx if idx < n_layers else n_layers // 2


def default_native_layers(n_layers):
    """返回模型后半 8–12 层（浅模型取后半全部层）。"""
    count = min(max(1, n_layers - n_layers // 2), 12)
    return list(range(n_layers - count, n_layers))


def _extract_timestamp(times):
    if isinstance(times, dict):
        for key in ('event_last', 'event_first', 'effective', 'timestamp'):
            val = times.get(key)
            if val is not None and str(val).strip():
                return str(val).strip()
    return ''


def _extract_fields(aid, rec, root):
    """走唯一渲染权威 slot.data.render 校验并抽取结构字段（主体、属性、条件、作用域、时间、效力、权重）。"""
    rendered = render(rec, root)
    meta = rec['metadata']
    if 'condition_type' not in meta:
        raise ValueError(f'{aid}: metadata 缺少 condition_type')
    population = str(root['population']).strip()
    orig = str(rec['fields'][0][0]).strip()
    if not population or not orig:
        raise ValueError(f'{aid}: 主体或原文为空')
    scopes = tuple(sorted(_norm_space(str(b['scope'])) for b in meta['bindings']))
    weights = [float(b['w']) for b in meta['bindings']]
    subject = _norm_space(population)
    attribute = _extract_attribute(rec, root, orig)
    counters = tuple(sorted(_norm_space(str(c)) for c in (root.get('counter_conditions') or ()) if str(c).strip()))
    condition = (meta['condition_type'], counters)
    w = max(weights) if weights else 1.0
    timestamp = _extract_timestamp(meta['times'])
    current = str(meta['current'])
    uncertain = bool(
        meta.get('root_confidence') in ('低', '不可知')
        or root['context'].get('status') == '不可知'
        or meta.get('root_status') in ('候选', '根因未识别')
    )
    norm_text = _norm_space(orig)
    fields = dict(id=aid, subject=subject, attribute=attribute, condition=condition, scope=scopes,
                  w=w, timestamp=timestamp, current=current, uncertain=uncertain, norm_text=norm_text)
    dedup_key = (subject, attribute, condition, scopes, timestamp, current, round(w, 6), uncertain, norm_text)
    return rendered, fields, dedup_key


def _conflict_key(fields):
    if not fields or 'subject' not in fields:
        return None
    return (fields['subject'], fields['attribute'], fields['condition'], fields['scope'])


def _build_omega(unit_fields, beta=1.5):
    """按 (主体, 属性, 条件, 作用域) 建冲突组，返回稀疏三元组 [(被压 i, 压它 j, β)]；单条组不建条目。"""
    beta = float(beta)
    if beta < 1.0:
        raise ValueError(f'侧向抑制强度 β 必须 ≥ 1：{beta}')
    groups = defaultdict(list)
    for idx, fields in enumerate(unit_fields):
        key = _conflict_key(fields)
        if key is not None:
            groups[key].append(idx)
    triples = []
    for members in groups.values():
        if len(members) <= 1:
            continue
        ranks = {idx: (unit_fields[idx]['current'] == '现行', unit_fields[idx]['timestamp'], unit_fields[idx]['w'])
                 for idx in members}
        triples.extend((i, j, beta) for i in members for j in members if i != j and ranks[j] > ranks[i])
    return triples


def _compute_key_stats(raw_h):
    """按库背景均值方差白化并算 bank 键一阶、二阶矩（供 key_tail_stats 使用）。"""
    raw_f = raw_h.float()
    n = raw_f.shape[0]
    if n >= 2:
        whiten_mean = raw_f.mean(dim=0).detach()
        whiten_std = raw_f.std(dim=0, unbiased=False).clamp_min(1e-5).detach()
    else:
        whiten_mean = torch.zeros_like(raw_f[0]).detach()
        whiten_std = raw_f[0].square().mean().add(1e-10).sqrt().expand_as(raw_f[0]).detach()
    keys = F.normalize((raw_f - whiten_mean) / whiten_std, dim=-1, eps=1e-6)
    if n >= 2:
        key_mean, key_m2 = keys.mean(dim=0), (keys.T @ keys) / float(n)
    else:
        d_k = keys.shape[-1]
        key_mean = torch.zeros(d_k, device=keys.device, dtype=keys.dtype)
        key_m2 = torch.eye(d_k, device=keys.device, dtype=keys.dtype) / float(d_k)
    return dict(keys=keys, whiten_mean=whiten_mean, whiten_std=whiten_std, key_mean=key_mean, key_second_moment=key_m2)


def _z_scores(q, bank):
    """闭式一阶/二阶矩 Z 分数：z_i = (q·k_i - μ_bg(q)) / σ_bg(q)。"""
    qf = q.float()
    keys = bank['keys'].to(device=qf.device, dtype=torch.float32)
    m1 = bank['key_mean'].to(device=qf.device, dtype=torch.float32)
    m2 = bank['key_second_moment'].to(device=qf.device, dtype=torch.float32)
    mu = (qf @ m1).unsqueeze(-1)
    sigma = (((qf @ m2) * qf).sum(dim=-1, keepdim=True) - mu.square()).clamp_min(1e-6).sqrt()
    return (qf @ keys.T - mu) / sigma


def _clip_delta(delta, h_ref, rho):
    """有界注入 Δ = clip_{ρ‖h‖}(Σ α_i·U_i(h))，零点处梯度光滑。"""
    max_norm = float(rho) * h_ref.float().square().sum(dim=-1, keepdim=True).add(1e-12).sqrt()
    d_norm = delta.float().square().sum(dim=-1, keepdim=True).add(1e-12).sqrt()
    return delta * (max_norm / d_norm).clamp_max(1.0).to(delta.dtype)


def _capture_hidden(model, tokenizer, items, capture_layers, *, reset_global=True, batch_size=32):
    """纯底座无梯度前向捕获指定层隐藏态；多条短文本按长度分桶右填充批量前向（因果注意力下逐词元等价单条前向）。"""
    if reset_global and hasattr(model, 'reset'):
        model.reset()
    base, device = _unwrap_base(model), _model_device(model)
    layers, layer_list = _base_layers(model), sorted(set(capture_layers))
    id_lists = []
    for item in items:
        ids = tokenizer.encode(item, add_special_tokens=False) if isinstance(item, str) else list(item)
        if not ids:
            raise ValueError('前向输入分词为空')
        id_lists.append(ids)
    if not id_lists:
        return []

    captured, handles = {}, []
    for idx in layer_list:
        def hook(_m, _a, output, layer_idx=idx):
            captured[layer_idx] = (output[0] if isinstance(output, tuple) else output).detach()
        handles.append(layers[idx].register_forward_hook(hook))
    bypass_tok = _BYPASS_LORA.set(True)
    per_item = [None] * len(id_lists)
    bsz = max(1, int(batch_size))
    pad_raw = getattr(tokenizer, 'pad_token_id', None)
    if pad_raw is None:
        pad_raw = getattr(tokenizer, 'eos_token_id', None)
    pad_id = int(pad_raw) if pad_raw is not None else 0
    try:
        with torch.no_grad():
            if len(id_lists) == 1 or bsz == 1:
                for pos, ids in enumerate(id_lists):
                    captured.clear()
                    inp = torch.tensor([ids], dtype=torch.long, device=device)
                    base(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False)
                    per_item[pos] = {idx: captured[idx][0].clone() for idx in layer_list}
            else:
                order = sorted(range(len(id_lists)), key=lambda i: len(id_lists[i]))
                for start in range(0, len(order), bsz):
                    chunk = order[start:start + bsz]
                    max_l = max(len(id_lists[i]) for i in chunk)
                    inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=device)
                    mask = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
                    for row_i, orig_i in enumerate(chunk):
                        seq = id_lists[orig_i]
                        inp[row_i, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                        mask[row_i, :len(seq)] = 1
                    captured.clear()
                    base(input_ids=inp, attention_mask=mask, use_cache=False)
                    for row_i, orig_i in enumerate(chunk):
                        seq_l = len(id_lists[orig_i])
                        per_item[orig_i] = {idx: captured[idx][row_i, :seq_l].clone() for idx in layer_list}
    finally:
        _BYPASS_LORA.reset(bypass_tok)
        for handle in handles:
            handle.remove()
    return per_item


def extract_addr(model, tokenizer, claim_text, fields, route_layer, *, text_cache=None, max_content=16):
    """由单条断言的结论字段与结构字段单独做纯底座前向生成地址槽；签名与调用不含任何问题文本。"""
    layer = _resolve_route_layer(route_layer, len(_base_layers(model)))
    ids = tokenizer.encode(str(claim_text).strip(), add_special_tokens=False)
    if not ids:
        raise ValueError('断言结论字段分词为空')
    h_claim = _capture_hidden(model, tokenizer, [ids], [layer])[0][layer].float()
    keep = [
        i for i, tid in enumerate(ids)
        if (piece := tokenizer.decode([int(tid)], skip_special_tokens=True))
        and not all(ch.isspace() or unicodedata.category(ch).startswith('P') for ch in piece)
    ] or list(range(len(ids)))
    kept_h = h_claim[keep]
    content = kept_h[torch.topk(kept_h.norm(dim=-1), k=min(int(max_content), kept_h.shape[0])).indices].detach()

    # 从 _extract_fields 产出的结构字段抽取主体、属性、条件、作用域；空字段缺省，不造假值
    buckets = {'subject': [], 'attribute': [], 'condition': [], 'scope': []}
    for f in fields.get('member_fields') or ([fields] if 'subject' in fields else []):
        for k in ('subject', 'attribute'):
            val = str(f.get(k) or '').strip()
            if val and val not in buckets[k]:
                buckets[k].append(val)
        cond = f.get('condition')
        if isinstance(cond, (tuple, list)) and len(cond) == 2:
            c_parts = ([str(cond[0]).strip()] if cond[0] is not None and str(cond[0]).strip() else []) + [
                s for item in (cond[1] or ()) if (s := str(item).strip()) and s.lower() not in ('无', 'none')
            ]
            c_text = '；'.join(c_parts)
            if c_text and c_text not in buckets['condition']:
                buckets['condition'].append(c_text)
        for sc in f.get('scope') or ():
            if (s := str(sc).strip()) and s not in buckets['scope']:
                buckets['scope'].append(s)

    field_slots = {}
    for fname, vals in buckets.items():
        if not vals:
            continue
        ftext = '；'.join(vals)
        if text_cache is not None and ftext in text_cache:
            field_slots[fname] = text_cache[ftext]
        else:
            vec = _capture_hidden(model, tokenizer, [ftext], [layer])[0][layer].float().mean(dim=0).detach()
            if text_cache is not None:
                text_cache[ftext] = vec
            field_slots[fname] = vec
    return {'content': content, 'fields': field_slots}


def query_states(model, tokenizer, question_text, route_layer, *, q_tokens=8):
    """问题文本单独纯底座（reset()）前向，取 route_layer 层最后 Q 个词元隐藏态。"""
    layer = _resolve_route_layer(route_layer, len(_base_layers(model)))
    h = _capture_hidden(model, tokenizer, [str(question_text)], [layer])[0][layer]
    return h[-int(q_tokens):].float().detach()


class UnitRouter(nn.Module):
    """监督寻址路由器（第五节 R）：低秩残差恒等初始化查询头 + MaxSim 晚交互 + Ω 过滤 + 三态支持头。"""

    def __init__(self, hidden_size, rank=64, max_select=2, max_q=8, init_tau=0.0):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.rank = min(int(rank), self.hidden_size)
        self.max_select = int(max_select)
        self.max_q = int(max_q)
        self.down = nn.Linear(self.hidden_size, self.rank, bias=False)
        self.up = nn.Linear(self.rank, self.hidden_size, bias=False)
        nn.init.zeros_(self.up.weight)
        self.state_head = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 3))
        self.register_buffer('tau', torch.tensor(float(init_tau)))

    def project_query(self, q_states):
        dev = self.down.weight.device
        q = q_states.to(device=dev, dtype=torch.float32)
        if q.dim() == 3 and q.shape[0] == 1:
            q = q[0]
        if q.dim() != 2 or q.shape[0] == 0 or q.shape[-1] != self.hidden_size:
            raise ValueError(f'q_states 形状无效：{tuple(q_states.shape)}，期望 (Q, {self.hidden_size})')
        q = q[-self.max_q:]
        return q + self.up(self.down(q))

    @staticmethod
    def _pack_bank_slots(bank, device):
        addr = bank.get('addr') if isinstance(bank, dict) else None
        unit_ids = bank.get('unit_ids') if isinstance(bank, dict) else None
        if not isinstance(addr, dict) or not addr or not unit_ids:
            raise ValueError('bank 缺少地址槽 addr')
        cache = bank.get('_packed_addr')
        cache_key = (str(device), id(addr), len(addr))
        if cache is not None and cache[0] == cache_key:
            return cache[1], cache[2]
        per_unit = []
        for uid in unit_ids:
            entry = addr.get(uid)
            if not isinstance(entry, dict) or 'content' not in entry or 'fields' not in entry:
                raise ValueError(f'bank 地址槽缺少单元：{uid}')
            parts = [entry['content'].to(device=device, dtype=torch.float32)]
            for vec in entry['fields'].values():
                parts.append(vec.to(device=device, dtype=torch.float32).unsqueeze(0))
            per_unit.append(F.normalize(torch.cat(parts, dim=0), dim=-1, eps=1e-6))
        max_s = max(t.shape[0] for t in per_unit)
        d = per_unit[0].shape[-1]
        slots = torch.zeros((len(per_unit), max_s, d), device=device, dtype=torch.float32)
        mask = torch.zeros((len(per_unit), max_s), device=device, dtype=torch.bool)
        for i, t in enumerate(per_unit):
            slots[i, :t.shape[0]] = t
            mask[i, :t.shape[0]] = True
        bank['_packed_addr'] = (cache_key, slots, mask)
        return slots, mask

    @staticmethod
    def surviving_and_groups(bank):
        dominated = {i for i, _, _ in bank.get('omega', ())}
        surviving = [i for i in range(len(bank['unit_ids'])) if i not in dominated]
        groups = defaultdict(list)
        for i in surviving:
            key = _conflict_key(bank['fields'][i])
            if key is not None:
                groups[key].append(i)
        return surviving, groups

    def score_bank(self, q_states, bank):
        q_norm = F.normalize(self.project_query(q_states), dim=-1, eps=1e-6)
        slots, mask = self._pack_bank_slots(bank, q_norm.device)
        dots = torch.einsum('qd,nsd->nqs', q_norm, slots).masked_fill(~mask.unsqueeze(1), float('-inf'))
        return dots.max(dim=-1).values.mean(dim=-1)

    def state_logits(self, scores, bank, surviving=None, groups=None):
        if surviving is None or groups is None:
            surviving, groups = self.surviving_and_groups(bank)
        surv_t = torch.tensor(surviving, dtype=torch.long, device=scores.device)
        s_surv = scores[surv_t]
        s_sorted, order = torch.sort(s_surv, descending=True)
        n = s_sorted.shape[0]
        zero = torch.zeros_like(s_sorted[0])
        s1 = s_sorted[0]
        s2 = s_sorted[1] if n >= 2 else zero
        s3 = s_sorted[2] if n >= 3 else zero
        bg_mean = s_sorted[1:].mean() if n >= 2 else zero
        margin = s1 - bg_mean
        gap12 = s1 - s2
        top_u = surviving[int(order[0].item())]
        g_members = groups.get(_conflict_key(bank['fields'][top_u]), [top_u])
        has_conflict = torch.tensor(1.0 if len(g_members) >= 2 else 0.0, device=scores.device, dtype=torch.float32)
        peer_score = scores[torch.tensor(g_members, dtype=torch.long, device=scores.device)].min() if len(g_members) >= 2 else zero
        feats = torch.stack([s1, s2, s3, bg_mean, margin, gap12, has_conflict, peer_score])
        return self.state_head(feats)

    def select(self, q_states, bank):
        with torch.no_grad():
            scores = self.score_bank(q_states, bank)
            surviving, groups = self.surviving_and_groups(bank)
            surv_sorted = sorted(surviving, key=lambda i: float(scores[i].item()), reverse=True)
            state = ROUTER_STATES[int(self.state_logits(scores, bank, surviving, groups).argmax().item())]
            if state == 'missing':
                selected = []
            elif state == 'unresolved':
                top_u = surv_sorted[0]
                g_members = groups.get(_conflict_key(bank['fields'][top_u]), [top_u])
                g_sorted = sorted(g_members, key=lambda i: float(scores[i].item()), reverse=True)
                selected = [bank['unit_ids'][i] for i in g_sorted]
            else:
                tau_val = float(self.tau.item())
                selected = [bank['unit_ids'][i] for i in surv_sorted if float(scores[i].item()) > tau_val][:self.max_select]
            top = [[bank['unit_ids'][i], float(scores[i].item())] for i in surv_sorted[:8]]
        return {'selected': selected, 'state': state, 'top': top}


class NativeSlotReader(nn.Module):
    """native-slots 多槽条件微算子读取器：r∈{4,8} 个交叉注意槽，b 投影零初始化。"""

    def __init__(self, hidden_size, attn_in_size, num_layers, rank=8, key_dim=256):
        super().__init__()
        if int(rank) not in (4, 8):
            raise ValueError(f'native-slots 秩 r 必须为 4 或 8：{rank}')
        self.hidden_size, self.attn_in_size = int(hidden_size), int(attn_in_size)
        self.num_layers, self.rank, self.key_dim = int(num_layers), int(rank), int(key_dim)
        self.norm = nn.RMSNorm(self.hidden_size)
        self.seq_k = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.slot_queries = nn.Parameter(torch.randn(self.num_layers, self.rank, self.key_dim) * 0.02)
        self.key_query = nn.Parameter(torch.randn(1, self.key_dim) * 0.02)
        self.proj_a_attn = nn.Linear(self.hidden_size, self.attn_in_size, bias=False)
        self.proj_b_attn = nn.Linear(self.hidden_size, self.attn_in_size, bias=False)
        self.proj_a_mlp = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.proj_b_mlp = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        nn.init.zeros_(self.proj_b_attn.weight)
        nn.init.zeros_(self.proj_b_mlp.weight)

    def extract_unit(self, layer_hiddens):
        dev, dtype, scale = self.seq_k.weight.device, self.seq_k.weight.dtype, self.key_dim ** -0.5
        ops, raw_key = [], None
        for pos, hidden in enumerate(layer_hiddens):
            h = self.norm(hidden.to(device=dev, dtype=dtype))
            k_seq = self.seq_k(h)
            if pos == 0:
                raw_key = ((self.key_query @ k_seq.T * scale).softmax(dim=-1) @ h).squeeze(0)
            slots = (self.slot_queries[pos] @ k_seq.T * scale).softmax(dim=-1) @ h
            ops.append(dict(a_attn=self.proj_a_attn(slots), b_attn=self.proj_b_attn(slots),
                            a_mlp=self.proj_a_mlp(slots), b_mlp=self.proj_b_mlp(slots)))
        return raw_key, ops

    @staticmethod
    def apply_op(x, a, b):
        return F.silu(x.to(dtype=a.dtype) @ a.T) @ b


def _pack_chunk_units(kept_ids, kept_texts, tokenizer, base_name, pins):
    """按整条断言装块，每块 ≤ max_chunk_len（复用 d2l_run._split_chunks 词元计数口径）。"""
    max_len = int(pins.get('max_chunk_len', 512))
    units, cur_ids, cur_texts, cur_chunks = [], [], [], None
    for aid, text in zip(kept_ids, kept_texts, strict=True):
        if not cur_texts:
            _, cur_chunks = d2l_run._split_chunks(text, tokenizer, base_name, pins)
            cur_ids, cur_texts = [aid], [text]
            continue
        cand_toks, cand_chunks = d2l_run._split_chunks('\n\n'.join([*cur_texts, text]), tokenizer, base_name, pins)
        if len(cand_chunks) == 1 and len(cand_toks) <= max_len:
            cur_ids.append(aid); cur_texts.append(text); cur_chunks = cand_chunks
        else:
            units.append((list(cur_ids), '\n\n'.join(cur_texts), cur_chunks))
            _, cur_chunks = d2l_run._split_chunks(text, tokenizer, base_name, pins)
            cur_ids, cur_texts = [aid], [text]
    if cur_texts:
        units.append((list(cur_ids), '\n\n'.join(cur_texts), cur_chunks))
    return units


def _materialize_d2l(pair_map):
    return {mod: {k: (v.clone() if v.is_inference() else v) for k, v in pair.items()} for mod, pair in pair_map.items()}


def build_bank(library, payload, model, *, route_layer=18, **handles):
    """断言库、载荷类型、模型句柄 → UnitBank 字典（含地址槽 addr）；签名不含问题参数。"""
    if payload not in PAYLOADS:
        raise ValueError(f'未知载荷类型：{payload}')
    if not isinstance(library, dict) or not library.get('records') or not library.get('roots'):
        raise ValueError('断言库为空或缺少 records/roots')

    started = perf_counter()
    if hasattr(model, 'reset'):
        model.reset()
    records, roots = library['records'], library['roots']
    tokenizer = handles.get('tokenizer')
    if tokenizer is None:
        raise ValueError('build_bank 需要提供 tokenizer')
    pins = handles.get('pins') or {'max_chunk_len': 512, 'min_chunk_len': 25}
    base_name = handles.get('base_name') or pins.get('base_name', '')
    reader = handles.get('reader')
    beta, partition = handles.get('beta', 1.5), handles.get('partition')

    # 去重先于任何物化和 Top-k 截断
    dedup, seen, kept_ids, kept_texts, kept_fields = {}, {}, [], [], []
    kept_records, kept_roots = {}, {}
    for aid, rec in records.items():
        if not isinstance(rec, dict) or rec.get('root_id') not in roots:
            raise ValueError(f'{aid}: 缺少记录或对应根因')
        root = roots[rec['root_id']]
        rendered, fields, dkey = _extract_fields(aid, rec, root)
        if dkey in seen:
            dedup[aid] = seen[dkey]
            continue
        seen[dkey] = dedup[aid] = aid
        kept_ids.append(aid); kept_texts.append(rendered); kept_fields.append(fields)
        kept_records[aid] = rec; kept_roots[rec['root_id']] = root

    n_base = len(_base_layers(model))
    r_layer = _resolve_route_layer(route_layer, n_base)
    field_by_id = dict(zip(kept_ids, kept_fields, strict=True))
    kstats = {}
    claim_texts = []

    if payload == 'd2l-chunk':
        target_layers = [int(i) for i in (handles.get('layers') or (model.hypernet.layer_indices if hasattr(model, 'hypernet') else range(n_base)))]
        key_layer = r_layer
        unit_ids, unit_fields, payloads, member_to_unit = [], [], [], {}
        with torch.no_grad():
            for u_idx, (mids, _ctext, chunks) in enumerate(_pack_chunk_units(kept_ids, kept_texts, tokenizer, base_name, pins)):
                uid = mids[0] if len(mids) == 1 else f'chunk-{u_idx}'
                unit_ids.append(uid)
                if len(mids) == 1:
                    unit_fields.append(field_by_id[mids[0]])
                    claim_texts.append(str(kept_records[mids[0]]['fields'][0][0]).strip())
                else:
                    unit_fields.append(dict(id=uid, members=mids, member_fields=[field_by_id[m] for m in mids], w=1.0, uncertain=False))
                    claim_texts.append('\n'.join(str(kept_records[m]['fields'][0][0]).strip() for m in mids))
                for mid in mids:
                    member_to_unit[mid] = u_idx
                payloads.append(_materialize_d2l(d2l_run._encode_chunks(model, chunks)))
        omega = _build_omega([f if 'subject' in f else None for f in unit_fields], beta=beta)

    elif payload == 'd2l-assertion':
        target_layers = [int(i) for i in (handles.get('layers') or (model.hypernet.layer_indices if hasattr(model, 'hypernet') else range(n_base)))]
        key_layer = r_layer
        encoded = handles.get('precomputed_payloads')
        if encoded is None:
            encoded = d2l_run.encode_assertions(model, {'records': kept_records, 'roots': kept_roots}, tokenizer, base_name, pins)
        unit_ids, unit_fields = list(kept_ids), kept_fields
        member_to_unit = {aid: i for i, aid in enumerate(unit_ids)}
        payloads = [_materialize_d2l(encoded[aid]) for aid in unit_ids]
        claim_texts = [str(kept_records[aid]['fields'][0][0]).strip() for aid in unit_ids]
        omega = _build_omega(unit_fields, beta=beta)

    else:  # native-slots
        target_layers = list(handles.get('layers') or default_native_layers(n_base))
        key_layer = target_layers[0]
        hiddens = _capture_hidden(model, tokenizer, kept_texts, target_layers)
        unit_ids, unit_fields = list(kept_ids), kept_fields
        member_to_unit = {aid: i for i, aid in enumerate(unit_ids)}
        payloads, raw_keys = [], []
        for item in hiddens:
            seqs = [item[l] for l in target_layers]
            if reader is not None:
                raw_k, ops = reader.extract_unit(seqs)
                raw_keys.append(raw_k); payloads.append(dict(ops=ops, hiddens=seqs))
            else:
                raw_keys.append(seqs[0].float().mean(dim=0)); payloads.append(dict(ops=None, hiddens=seqs))
        kstats = _compute_key_stats(torch.stack(raw_keys))
        claim_texts = [str(kept_records[aid]['fields'][0][0]).strip() for aid in unit_ids]
        omega = _build_omega(unit_fields, beta=beta)

    text_cache = {}
    addr = {
        uid: extract_addr(model, tokenizer, ctext, ufields, r_layer, text_cache=text_cache)
        for uid, ctext, ufields in zip(unit_ids, claim_texts, unit_fields, strict=True)
    }
    return {
        'payload': payload, 'payloads': payloads, 'fields': unit_fields, 'dedup': dedup,
        'omega': omega, 'addr': addr, 'route_layer': r_layer,
        'install_seconds': perf_counter() - started,
        'unit_ids': unit_ids, 'id_to_idx': {u: i for i, u in enumerate(unit_ids)},
        'member_to_unit': member_to_unit, 'dedup_merged': len(records) - len(kept_ids),
        'layers': target_layers, 'key_layer': key_layer,
        'weights': torch.tensor([float(f.get('w', 1.0)) for f in unit_fields], dtype=torch.float32),
        'uncertain': torch.tensor([1.0 if f.get('uncertain') else 0.0 for f in unit_fields], dtype=torch.float32),
        'partition': partition, '_model': model, '_tokenizer': tokenizer, **kstats,
    }


def _resolve_unit_indices(bank, assertion_ids):
    out = []
    for aid in assertion_ids:
        if aid in bank['dedup']:
            idx = bank['member_to_unit'][bank['dedup'][aid]]
        elif aid in bank['id_to_idx']:
            idx = bank['id_to_idx'][aid]
        else:
            raise KeyError(aid)
        if idx not in out:
            out.append(idx)
    return out


def apply_units(model, bank, unit_ids):
    """D2L 单元合并唯一权威：按秩直接拼接所选单元（不传 scalers），空集仅 reset() 逐比特退回底座。"""
    if bank.get('payload') not in ('d2l-chunk', 'd2l-assertion'):
        raise ValueError(f"apply_units 仅支持 D2L 载荷：{bank.get('payload')}")
    active = _resolve_unit_indices(bank, unit_ids)
    model.reset()
    if not active:
        return []
    selected = [bank['payloads'][i] for i in active]
    mod_names = list(selected[0])
    if any(m in _FORBIDDEN_LORA_MODULES for m in mod_names):
        raise ValueError('硬约束禁止修改注意力 K/V 模块')
    device = _model_device(model)
    with torch.no_grad():
        raw = {m: {k: torch.cat([p[m][k].to(device) for p in selected], dim=0) for k in ('A', 'B')} for m in mod_names}
        first_a = next(iter(raw.values()))['A']
        tot = first_a.shape[0]
        hyper = getattr(model, 'hypernet', None)
        head_bias = hyper.get_head_bias() if getattr(getattr(hyper, 'config', None), 'use_bias', False) else None
        combined = model.combine_lora(raw, torch.tensor([tot], dtype=torch.long, device=first_a.device), lora_bias=head_bias)
        model.patch_lora_forward()
        model.apply_lora_to_layers(model.base_model, bank['layers'], combined,
                                   torch.ones(1, dtype=torch.int32, device=first_a.device), None)
    return [bank['unit_ids'][i] for i in active]


class _InstalledBank:
    def __init__(self, model, bank, oracle, uses_d2l_native=False):
        self.model, self.bank, self.oracle = model, bank, oracle
        self.uses_d2l_native, self.handles, self.layer_route, self.last_active = uses_d2l_native, [], {}, []
        self.current_question = next(iter(oracle)) if len(oracle) == 1 else None

    def set_question(self, question_id):
        if question_id not in self.oracle:
            raise KeyError(question_id)
        self.current_question = question_id
        if self.uses_d2l_native:
            self._apply_d2l_oracle(self.oracle[question_id])

    def _apply_d2l_oracle(self, assertion_ids):
        self.last_active = apply_units(self.model, self.bank, assertion_ids)

    def active_route(self, h_t):
        if self.current_question is None:
            raise ValueError('Oracle 模式未指定当前 question_id')
        active = _resolve_unit_indices(self.bank, self.oracle[self.current_question])
        self.last_active = list(active)
        bsz, seq = h_t.shape[0], h_t.shape[1]
        if not active:
            return torch.zeros((bsz, seq, 0), dtype=torch.long, device=h_t.device), torch.zeros((bsz, seq, 0), dtype=torch.float32, device=h_t.device)
        idx_t = torch.tensor(active, dtype=torch.long, device=h_t.device).view(1, 1, -1).expand(bsz, seq, -1)
        return idx_t, torch.full((bsz, seq, len(active)), 1.0 / float(len(active)), dtype=torch.float32, device=h_t.device)

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear(); self.layer_route.clear()
        if self.uses_d2l_native:
            self.model.reset()


def _weighted_delta(state, pos, x, out_like, unit_fn, rho, clip_ref):
    h_t, top_idx, alpha = state.layer_route[pos]
    if top_idx.shape[-1] == 0:
        return None
    used = torch.unique(top_idx[alpha > 0]).tolist()
    if not used:
        return None
    acc = torch.zeros_like(out_like, dtype=torch.float32)
    for u_idx in used:
        w_u = (alpha * (top_idx == u_idx)).sum(dim=-1, keepdim=True).to(device=x.device)
        acc = acc + w_u * unit_fn(u_idx, x)
    return _clip_delta(acc, h_t if clip_ref is None else clip_ref, rho) if rho is not None else acc


def install(model, bank, oracle):
    """按 Oracle 映射挂载单元库：D2L 载荷走 apply_units 唯一权威，native-slots 保留 Oracle 层内读出。"""
    if oracle is None:
        raise ValueError('必须提供 oracle 映射')
    remove(model)

    payload_type, base = bank['payload'], _unwrap_base(model)
    base_layers = _base_layers(model)
    uses_d2l_native = payload_type in ('d2l-chunk', 'd2l-assertion')
    state = _InstalledBank(model, bank, oracle, uses_d2l_native=uses_d2l_native)

    if uses_d2l_native:
        if state.current_question is not None:
            state._apply_d2l_oracle(oracle[state.current_question])
    else:
        if bank['payloads'][0]['ops'] is None:
            raise ValueError('native-slots 经 install 挂载需要提供 reader；零训练读出请用 readout_native')
        for pos, layer_idx in enumerate(bank['layers']):
            layer = base_layers[layer_idx]
            def layer_pre(_m, args, *, pos=pos):
                state.layer_route[pos] = (args[0], *state.active_route(args[0]))
            state.handles.append(layer.register_forward_pre_hook(layer_pre))

            def o_proj_pre(_m, args, *, pos=pos):
                def apply_u(u_idx, x):
                    op = bank['payloads'][u_idx]['ops'][pos]
                    return NativeSlotReader.apply_op(x, op['a_attn'].to(x.device), op['b_attn'].to(x.device)).float()
                delta = _weighted_delta(state, pos, args[0], args[0], apply_u, 0.25, args[0])
                return args if delta is None else (args[0] + delta.to(dtype=args[0].dtype), *args[1:])

            def mlp_bypass(_m, args, output, *, pos=pos):
                def apply_u(u_idx, x):
                    op = bank['payloads'][u_idx]['ops'][pos]
                    return NativeSlotReader.apply_op(x, op['a_mlp'].to(x.device), op['b_mlp'].to(x.device)).float()
                delta = _weighted_delta(state, pos, args[0], output, apply_u, 0.25, args[0])
                return output if delta is None else output + delta.to(dtype=output.dtype)

            state.handles.append(layer.self_attn.o_proj.register_forward_pre_hook(o_proj_pre))
            state.handles.append(layer.mlp.register_forward_hook(mlp_bypass))

    base._unit_bank_state = state
    if model is not base:
        model._unit_bank_state = state
    return state


def remove(model):
    """卸下 install 挂在模型上的全部钩子或 D2L 增量。"""
    base = _unwrap_base(model)
    for owner in (model, base):
        state = getattr(owner, '_unit_bank_state', None)
        if state is not None:
            state.remove()
            delattr(owner, '_unit_bank_state')


class _ReadoutHandle:
    def __init__(self, handles):
        self.handles = handles

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def readout_native(model, bank, ids):
    """native-slots Patchscopes 式层内残差移植读出（不加占位词元）。id 不在 bank 抛 KeyError。"""
    if bank.get('payload') != 'native-slots':
        raise ValueError('readout_native 仅支持 native-slots 载荷')
    selected = _resolve_unit_indices(bank, ids)
    handles = []
    if not selected:
        return _ReadoutHandle(handles)
    base_layers = _base_layers(model)
    for pos, layer_idx in enumerate(bank['layers']):
        graft = torch.stack([bank['payloads'][u]['hiddens'][pos].float().mean(dim=0) for u in selected]).mean(dim=0)
        def hook(_m, _a, output, graft=graft):
            h = output[0] if isinstance(output, tuple) else output
            target = graft.to(device=h.device, dtype=h.dtype).view(1, 1, -1).expand_as(h[:, -1:, :])
            patched = h.clone()
            patched[:, -1:, :] = h[:, -1:, :] + _clip_delta(target, h[:, -1:, :], rho=0.5)
            return (patched, *output[1:]) if isinstance(output, tuple) else patched
        handles.append(base_layers[layer_idx].register_forward_hook(hook))
    return _ReadoutHandle(handles)


def key_tail_stats(banks, probes):
    """在 holdout 分区库上统计 q99、q999、同主体邻属性 neighbor_max、support_recall、unknown_false_activation。"""
    bank_map = dict(banks.items()) if isinstance(banks, dict) else {i: b for i, b in enumerate(banks)}
    if not bank_map:
        raise ValueError('banks 不能为空')
    for key, bank in bank_map.items():
        if not isinstance(bank, dict) or bank.get('partition') != 'holdout':
            raise ValueError(f'key_tail_stats 只接受 holdout 分区的库：{key}')

    default_key = next(iter(bank_map))
    non_support, neighbors, records = [], [], []
    for probe in probes:
        bank = bank_map[probe.get('bank_id', probe.get('bank', default_key))]
        if probe.get('query') is not None:
            q_raw = probe['query'].float()
            if q_raw.shape[-1] == bank['whiten_mean'].shape[-1]:
                q_raw = (q_raw - bank['whiten_mean'].to(q_raw.device)) / bank['whiten_std'].to(q_raw.device)
        else:
            h = _capture_hidden(bank['_model'], bank['_tokenizer'], [probe['q']], [bank['key_layer']])[0][bank['key_layer']]
            q_raw = (h[-1].float() - bank['whiten_mean'].to(h.device)) / bank['whiten_std'].to(h.device)
        z = _z_scores(F.normalize(q_raw, dim=-1, eps=1e-6), bank).detach().cpu().numpy()
        raw_sup = probe.get('support_ids', probe.get('assertions')) or ()
        sup_set = set(_resolve_unit_indices(bank, raw_sup)) if raw_sup else set()
        non_support.extend(float(s) for i, s in enumerate(z) if i not in sup_set)
        for s_idx in sup_set:
            sf = bank['fields'][s_idx]
            neighbors.extend(float(z[j]) for j, jf in enumerate(bank['fields'])
                             if j not in sup_set and jf.get('subject') == sf.get('subject') and jf.get('attribute') != sf.get('attribute'))
        records.append((z, sup_set, bool(probe.get('is_unknown', not sup_set))))

    q99 = float(np.quantile(non_support, 0.99)) if non_support else 0.0
    q999 = float(np.quantile(non_support, 0.999)) if non_support else 0.0
    sup_hits = sup_tot = unk_fa = unk_tot = 0
    for z, sup_set, is_unk in records:
        if is_unk:
            unk_tot += 1
            unk_fa += int(z.size > 0 and float(z.max()) > q99)
        elif sup_set:
            active = {i for i in np.argsort(-z)[:min(4, z.size)].tolist() if float(z[i]) > q99}
            sup_hits += len(active & sup_set)
            sup_tot += len(sup_set)
    return {
        'q99': q99, 'q999': q999,
        'neighbor_max': float(max(neighbors)) if neighbors else 0.0,
        'support_recall': float(sup_hits / sup_tot) if sup_tot else 0.0,
        'unknown_false_activation': float(unk_fa / unk_tot) if unk_tot else 0.0,
    }


# ---------- RPMB-Spec: Ω 视图、唯一合并权威、分片规范化 Jev 路由与整库挂载 ----------

@dataclass(frozen=True)
class OmegaView:
    valid_mask: tuple
    superseded_by: dict
    conflict_peers: dict
    group_members: dict
    provenance_peers: dict[int, tuple[int, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class ShardManifest:
    compiled_bank: object
    num_shards: int
    shards: tuple

    @property
    def unit_metas(self):
        return self.compiled_bank.unit_metas

    @property
    def omega_view(self):
        return self.compiled_bank.omega_view


@dataclass
class RouteDecision:
    selected_ids: list
    zone: int
    matched_weight: float
    over_budget: bool
    scores: list
    anchor_z: float

    def __post_init__(self):
        if int(self.zone) == 0 and self.selected_ids:
            raise ValueError('zone == 0 时 selected_ids 必须为空')


@dataclass(frozen=True)
class DualSlotTensor:
    """单元级双通道地址槽张量（t < T 独立物化）；支持两元组解包为 (wide_slots, wide_mask) 兼容 v1。"""

    ent_slots: torch.Tensor
    ent_mask: torch.Tensor
    pred_slots: torch.Tensor
    pred_mask: torch.Tensor
    pred_orth_slots: torch.Tensor
    wide_slots: torch.Tensor
    wide_mask: torch.Tensor

    def __iter__(self):
        yield self.wide_slots
        yield self.wide_mask

    def __len__(self):
        return 2

    def __getitem__(self, idx):
        if idx == 0:
            return self.wide_slots
        if idx == 1:
            return self.wide_mask
        raise IndexError(idx)

    def slice_units(self, idx_t):
        return DualSlotTensor(
            ent_slots=self.ent_slots[idx_t],
            ent_mask=self.ent_mask[idx_t],
            pred_slots=self.pred_slots[idx_t],
            pred_mask=self.pred_mask[idx_t],
            pred_orth_slots=self.pred_orth_slots[idx_t],
            wide_slots=self.wide_slots[idx_t],
            wide_mask=self.wide_mask[idx_t],
        )


def _slice_slot_entry(entry, idx_t):
    if isinstance(entry, DualSlotTensor):
        return entry.slice_units(idx_t)
    return tuple(t[idx_t] for t in entry)


def resolve_omega_view(unit_metas, t_ref=None, delta_w=0.25):
    """双时间与作用域权重 Ω 唯一裁决：与入库降权共用 slot.data.resolve_conflict_dominance。"""
    from slot.data import resolve_conflict_dominance

    valid, superseded_by, conflict_peers, groups = resolve_conflict_dominance(unit_metas, t_ref=t_ref, delta_w=delta_w)
    provenance_groups = defaultdict(list)
    for i, unit in enumerate(unit_metas):
        prov = _norm_space(str(unit.get('context_provenance') or ''))
        if unit.get('context_status') == '可信' and prov and not prov.lower().startswith(('unknown', '不可知', 'none')):
            provenance_groups[prov].append(i)
    peers = [tuple(indices) for indices in provenance_groups.values() if len(indices) >= 2]
    return OmegaView(
        valid_mask=valid,
        superseded_by=superseded_by,
        conflict_peers=conflict_peers,
        group_members=groups,
        provenance_peers={i: group for group in peers for i in group},
    )


def _check_not_kv(mod_key):
    leaf = str(mod_key).rsplit('.', 1)[-1]
    if mod_key in _FORBIDDEN_LORA_MODULES or leaf in _FORBIDDEN_LORA_MODULES:
        raise ValueError(f'硬约束禁止修改注意力 K/V 模块：{mod_key}')


def _resolve_target_and_bias(layers, mod_key, a_mat, b_mat, merged_bias=None):
    """唯一目标模块解析与共享偏置拼接权威（apply_merged_lora / BridgedModel / apply_request_deltas 共用）。"""
    _check_not_kv(mod_key)
    parts = str(mod_key).split('.')
    if len(parts) < 3 or parts[0] != 'layers' or not parts[1].isdigit():
        raise ValueError(f'无效的目标模块路径：{mod_key}')
    layer_idx = int(parts[1])
    subpath = '.'.join(parts[2:])
    target = layers[layer_idx]
    for attr in parts[2:]:
        target = getattr(target, attr)

    a_eff, b_eff = a_mat, b_mat
    if isinstance(merged_bias, dict):
        for bk in merged_bias:
            _check_not_kv(bk)
        if mod_key in merged_bias:
            ba, bb = merged_bias[mod_key]
            if a_eff is None or b_eff is None:
                a_eff, b_eff = ba, bb
            else:
                a_eff = torch.cat([a_eff, ba.to(device=a_eff.device, dtype=a_eff.dtype)], dim=0)
                b_eff = torch.cat([b_eff, bb.to(device=b_eff.device, dtype=b_eff.dtype)], dim=0)
    elif merged_bias is not None and torch.is_tensor(merged_bias) and merged_bias.numel() > 0:
        if subpath == 'mlp.down_proj' and a_eff is not None and b_eff is not None:
            d_in, d_out = a_eff.shape[1], b_eff.shape[1]
            b_a = merged_bias[layer_idx, :, :d_in].to(device=a_eff.device, dtype=a_eff.dtype)
            b_b = merged_bias[layer_idx, :, d_in:d_in + d_out].to(device=b_eff.device, dtype=b_eff.dtype)
            a_eff = torch.cat([a_eff, b_a], dim=0)
            b_eff = torch.cat([b_eff, b_b], dim=0)
    return target, a_eff, b_eff


MERGE_MODES = ('sum', 'inv_sqrt_k', 'gram_pro', 'gram_plus', 'uass', 'uass_coh', 'demux_coh')
DEFAULT_DEMUX_PARAMS = {
    'kappa_q': 8.0,
    'eps_ord': 0.35,
    'beta_cov': 6.5,
    'z_done': -1.8,
    'tau_hit': 0.50,
    'tau_cont': 0.22,
    'tau_q': 0.22,
    'tau_lex': 0.56,
    'n_start_ranks': 4,
}
_DEMUX_V2_DEFAULTS = {
    'kappa_q': 18.0,
    'eps_ord': 1.05,
    'beta_cov': 20.0,
    'z_done': 0.75,
    'tau_q': 0.11,
}


def _uass_cap_a(a, b, ranks, coherence: bool, gamma_spec: float):
    with torch.no_grad():
        qa, ra = torch.linalg.qr(a.T.float())
        _, rb = torch.linalg.qr(b.T.float())
        blocks = [rai @ rbi.T for rai, rbi in
                  zip(ra.split(ranks, dim=1), rb.split(ranks, dim=1), strict=True)]
        u, sigma, vh = torch.linalg.svd(ra @ rb.T, full_matrices=False)
        if coherence:
            e_out = sum((mi.T @ u).square().sum(dim=0) for mi in blocks)
            e_in = sum((mi @ vh.T).square().sum(dim=0) for mi in blocks)
            m_out = torch.stack([torch.linalg.vector_norm(mi.T @ u, dim=0) for mi in blocks]).amax(dim=0)
            m_in = torch.stack([torch.linalg.vector_norm(mi @ vh.T, dim=0) for mi in blocks]).amax(dim=0)
            s_max = torch.maximum(torch.maximum(m_out, m_in), torch.maximum(e_out, e_in) / (sigma + 1e-8))
        else:
            s_max = torch.stack([torch.linalg.matrix_norm(mi, ord=2) for mi in blocks]).max()
        cap = float(gamma_spec) * s_max
        # Apply only the correction in the detached QR subspace.
        basis = qa @ u
        correction = basis * ((cap / (sigma + 1e-8)).clamp_max(1) - 1)
    return (a.float() + ((a.float() @ basis) @ correction.T)).to(a.dtype)


def merge_unit_deltas(unit_deltas, *, mode='sum', gamma_spec=1.05):
    """按目标模块合并低秩因子，共享偏置（Tensor 或 dict）至多取一次。"""
    if mode not in MERGE_MODES or not float(gamma_spec) > 0:
        raise ValueError(f'无效的合并模式或谱上限：{mode}, {gamma_spec}')
    if not unit_deltas:
        return {}, torch.zeros(0)
    mod_keys, seen_keys = [], set()
    tensor_bias = torch.zeros(0)
    bias_dict = {}
    for lora_dict, head_bias in unit_deltas:
        for mod_key in lora_dict:
            _check_not_kv(mod_key)
            if mod_key not in seen_keys:
                seen_keys.add(mod_key)
                mod_keys.append(mod_key)
        if isinstance(head_bias, dict):
            for b_key, b_pair in head_bias.items():
                _check_not_kv(b_key)
                bias_dict.setdefault(b_key, b_pair)
        elif tensor_bias.numel() == 0 and torch.is_tensor(head_bias) and head_bias.numel() > 0:
            tensor_bias = head_bias

    merged_lora = {}
    for mod_key in mod_keys:
        pairs = [ld[mod_key] for ld, _ in unit_deltas if mod_key in ld]
        k = len(pairs)
        if k > 1 and mode == 'demux_coh' and mod_key.endswith('mlp.down_proj') and all(ai.shape[0] >= 24 for ai, _ in pairs):
            sem_pairs = [(ai[:-16], bi[:-16]) for ai, bi in pairs]
            a_sem, b_sem = (torch.cat(factors, dim=0) for factors in zip(*sem_pairs, strict=True))
            if any(ai.shape[0] != 32 for ai, _ in pairs):
                with torch.autocast(device_type=a_sem.device.type, enabled=False):
                    a_sem = _uass_cap_a(a_sem, b_sem, [ai.shape[0] for ai, _ in sem_pairs], True, gamma_spec)
            a = torch.cat([a_sem, *(ai[-16:] for ai, _ in pairs)], dim=0)
            b = torch.cat([b_sem, *(bi[-16:] for _, bi in pairs)], dim=0)
        else:
            a, b = (torch.cat(factors, dim=0) for factors in zip(*pairs, strict=True))
            if k > 1 and mode == 'inv_sqrt_k':
                a = a / math.sqrt(k)
            elif k > 1 and mode != 'sum':
                with torch.autocast(device_type=a.device.type, enabled=False):
                    if mode in ('gram_pro', 'gram_plus'):
                        with torch.no_grad():
                            af, bf = a.float(), b.float()
                            total = ((af @ af.T) * (bf @ bf.T)).sum().clamp_min(0)
                            diagonal = sum(((ai.float() @ ai.float().T) * (bi.float() @ bi.float().T)).sum()
                                           for ai, bi in pairs)
                            budget = 1 + 0.5 * math.log(k) if mode == 'gram_plus' else 1.0
                            scale = ((budget * (diagonal.clamp_min(0) + 1e-8)) / (total + 1e-8)).sqrt().clamp_max(1)
                        a = a * scale
                    else:
                        a = _uass_cap_a(a, b, [ai.shape[0] for ai, _ in pairs], mode in ('uass_coh', 'demux_coh'), gamma_spec)
        merged_lora[mod_key] = (a, b)
    for b_key, (ba, bb) in bias_dict.items():
        if b_key not in merged_lora:
            merged_lora[b_key] = (ba.new_zeros((0, ba.shape[1])), bb.new_zeros((0, bb.shape[1])))
    return merged_lora, (bias_dict if bias_dict else tensor_bias)


class DemuxSlotController:
    """逐词步跨槽竞争动态选槽解复用控制器（后半层逐词语义解复用 + 单跨度防自环双词元续写 + 3 态锁槽自动机）。"""

    def __init__(self, base_model, layer_loras: Mapping[int, tuple[torch.Tensor, torch.Tensor]], n_slots: int, *,
                 params=None, resp_start: int | None = None,
                 layer_biases: Mapping[int, tuple[torch.Tensor, torch.Tensor]] | None = None):
        if isinstance(n_slots, bool) or int(n_slots) < 1:
            raise ValueError(f'n_slots 必须为正整数：{n_slots}')
        self.n_slots = int(n_slots)
        self.params = dict(DEFAULT_DEMUX_PARAMS)
        explicit_param_keys: set[str] = set()
        if params is not None:
            for k, v in dict(params).items():
                if k in self.params:
                    self.params[k] = v
                    explicit_param_keys.add(k)
        nst_raw = self.params.get('n_start_ranks', 4)
        nst = max(1, min(15, int(round(float(nst_raw.detach().cpu() if torch.is_tensor(nst_raw) else nst_raw)))))
        self._nst = nst
        self._nc = 16 - nst

        base_lm = _unwrap_base(base_model)
        if hasattr(base_lm, 'get_base_model') and callable(base_lm.get_base_model):
            base_lm = base_lm.get_base_model()
        out_emb = base_lm.get_output_embeddings() if hasattr(base_lm, 'get_output_embeddings') else None
        self._unembed = (out_emb.weight if out_emb is not None else base_lm.lm_head.weight).detach()
        backbone = base_lm
        while hasattr(backbone, 'model') or hasattr(backbone, 'language_model'):
            backbone = backbone.model if hasattr(backbone, 'model') else backbone.language_model
        norm = getattr(backbone, 'norm', None)
        w = getattr(norm, 'weight', None)
        if w is None:
            self._inv_rms = torch.ones(self._unembed.shape[1], device=self._unembed.device, dtype=torch.float32)
        else:
            w = w.detach().float()
            if str(getattr(getattr(base_lm, 'config', None), 'model_type', '')).startswith('qwen3_5'):
                w = 1.0 + w
            self._inv_rms = d2l_run.tikhonov_inv_rms(w)
        in_emb = base_lm.get_input_embeddings() if hasattr(base_lm, 'get_input_embeddings') else None
        if in_emb is None:
            in_emb = getattr(backbone, 'embed_tokens', None) or getattr(backbone, 'embed', None)
        self._in_emb = in_emb
        self._n_base_layers = len(getattr(backbone, 'layers', ()))

        loras = {int(l): pair for l, pair in layer_loras.items()}
        biases = {int(l): pair for l, pair in layer_biases.items()} if layer_biases is not None else None
        lex_total = 16 * self.n_slots
        r_base = min((int(a.shape[0]) for a, _ in loras.values() if a.shape[0] > 0), default=0)
        if loras and r_base >= lex_total:
            if r_base >= 32 * self.n_slots:
                sem_end = 16 * self.n_slots + ((r_base - 32 * self.n_slots) // 8) * 8
                lex_end = sem_end + lex_total
            else:
                sem_end, lex_end = r_base - lex_total, r_base
            has_lex = True
        else:
            sem_end = lex_end = None
            has_lex = False

        can_demux_sem = bool(self.n_slots >= 2 and has_lex and sem_end == 16 * self.n_slots)
        self._static: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._bias_tail: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._sem_a: dict[int, torch.Tensor] = {}
        self._sem_b: dict[int, torch.Tensor] = {}
        self._a_start: dict[int, torch.Tensor] = {}
        self._b_start: dict[int, torch.Tensor] = {}
        self._a_cont: dict[int, torch.Tensor] = {}
        self._b_cont: dict[int, torch.Tensor] = {}
        all_layers = sorted({*loras, *(biases or ())})
        first_pair = next(iter(loras.values()), next(iter((biases or {}).values()), None))
        self._d_out = int(first_pair[1].shape[1]) if first_pair is not None else int(self._unembed.shape[1])

        for l in all_layers:
            sa_parts, sb_parts = [], []
            tail_a, tail_b = [], []
            if l in loras:
                a_l, b_l = loras[l]
                if has_lex and a_l.shape[0] >= lex_end:
                    if sem_end > 0:
                        a_sem_l, b_sem_l = a_l[:sem_end], b_l[:sem_end]
                        if can_demux_sem:
                            self._sem_a[l] = a_sem_l.view(self.n_slots, 16, -1)
                            self._sem_b[l] = b_sem_l.view(self.n_slots, 16, -1)
                            with torch.autocast(device_type=a_sem_l.device.type, enabled=False):
                                a_sem_stat = _uass_cap_a(a_sem_l, b_sem_l, [16] * self.n_slots, True, 1.05)
                            sa_parts.append(a_sem_stat)
                            sb_parts.append(b_sem_l)
                        else:
                            sa_parts.append(a_sem_l)
                            sb_parts.append(b_sem_l)
                    if a_l.shape[0] > lex_end:
                        tail_a.append(a_l[lex_end:])
                        tail_b.append(b_l[lex_end:])
                    a_lex = a_l[sem_end:lex_end].view(self.n_slots, 16, -1)
                    b_lex = b_l[sem_end:lex_end].view(self.n_slots, 16, -1)
                    self._a_start[l], self._b_start[l] = a_lex[:, :self._nst, :], b_lex[:, :self._nst, :]
                    self._a_cont[l], self._b_cont[l] = a_lex[:, self._nst:, :], b_lex[:, self._nst:, :]
                elif a_l.shape[0] > 0:
                    sa_parts.append(a_l)
                    sb_parts.append(b_l)
            if biases is not None and l in biases:
                ba, bb = biases[l]
                if ba is not None and bb is not None and ba.shape[0] > 0:
                    ref_a = sa_parts[0] if sa_parts else (tail_a[0] if tail_a else None)
                    ref_b = sb_parts[0] if sb_parts else (tail_b[0] if tail_b else None)
                    if ref_a is not None:
                        ba = ba.to(device=ref_a.device, dtype=ref_a.dtype)
                        bb = bb.to(device=ref_b.device, dtype=ref_b.dtype)
                    tail_a.append(ba)
                    tail_b.append(bb)
            if tail_a:
                ta = tail_a[0] if len(tail_a) == 1 else torch.cat(tail_a, dim=0)
                tb = tail_b[0] if len(tail_b) == 1 else torch.cat(tail_b, dim=0)
                self._bias_tail[l] = (ta, tb)
                sa_parts.append(ta)
                sb_parts.append(tb)
            if sa_parts:
                self._static[l] = (
                    sa_parts[0] if len(sa_parts) == 1 else torch.cat(sa_parts, dim=0),
                    sb_parts[0] if len(sb_parts) == 1 else torch.cat(sb_parts, dim=0),
                )

        lex_layers = sorted(self._b_start)
        nz_start = [l for l in lex_layers if float(self._b_start[l].detach().float().norm().item()) > 1e-7]
        nz_cont_b = [l for l in lex_layers if float(self._b_cont[l].detach().float().norm().item()) > 1e-7]
        nz_cont_a = [l for l in lex_layers if float(self._a_cont[l].detach().float().norm().item()) > 1e-7]
        if nz_start or nz_cont_b:
            self.anchor_layer: int | None = min([*nz_start, *nz_cont_b])
        elif len(nz_cont_a) == 1 and (nz_cont_a[0] + 1) in self._b_start and self._a_cont[nz_cont_a[0]].shape[-1] >= self._d_out:
            self.anchor_layer = nz_cont_a[0] + 1
        elif nz_cont_a:
            self.anchor_layer = min(nz_cont_a)
        elif lex_layers and any(self._b_start[l].requires_grad or self._b_cont[l].requires_grad for l in lex_layers):
            target_anc = (self._n_base_layers - 5) if self._n_base_layers >= 6 else lex_layers[0]
            self.anchor_layer = next((l for l in lex_layers if l >= target_anc), lex_layers[0])
        else:
            self.anchor_layer = None

        l_key = (self.anchor_layer - 1) if self.anchor_layer is not None else -1
        has_key_layer = (
            self.anchor_layer is not None
            and l_key in self._a_cont
            and float(self._a_cont[l_key].detach().float().norm().item()) > 1e-7
            and float(self._b_cont[l_key].detach().float().norm().item()) <= 1e-7
            and float(self._b_start[l_key].detach().float().norm().item()) <= 1e-7
            and self._a_cont[l_key].shape[-1] >= self._d_out
        )
        if has_key_layer:
            self.cont_layers = tuple(
                l for l in lex_layers
                if l >= self.anchor_layer
                and (float(self._b_cont[l].detach().float().norm().item()) > 1e-7 or self._b_cont[l].requires_grad)
            )
        else:
            self.cont_layers = tuple(l for l in nz_cont_a if self.anchor_layer is not None and l >= self.anchor_layer)
        self.start_layers = tuple(l for l in lex_layers if self.anchor_layer is not None and l >= self.anchor_layer)
        self._start_set = frozenset(self.start_layers)
        self._cont_set = frozenset(self.cont_layers)
        if self.start_layers:
            self._w_cr = torch.stack([self._b_start[l].detach().float().norm(dim=-1) for l in self.start_layers], dim=0).amax(dim=0).cpu()
            self._b_start_unit = {l: F.normalize(self._b_start[l].detach().float(), dim=-1) for l in self.start_layers}
        else:
            self._w_cr = torch.zeros((self.n_slots, self._nst), dtype=torch.float32)
            self._b_start_unit = {}

        self._k_cont_cur: torch.Tensor | None = None
        self._k_cont_prev: torch.Tensor | None = None
        self._k_cont_has_prev: torch.Tensor | None = None
        self._cont_key_active: torch.Tensor | None = None
        if has_key_layer:
            ak = self._a_cont[l_key].detach().float()
            k_cur_raw = ak[:, :, :self._d_out]
            if self.cont_layers:
                b_cmax = torch.stack([self._b_cont[l].detach().float().norm(dim=-1) for l in self.cont_layers], dim=0).amax(dim=0)
                b_req = any(self._b_cont[l].requires_grad for l in self.cont_layers)
            else:
                b_cmax = torch.zeros((self.n_slots, self._nc), device=ak.device, dtype=torch.float32)
                b_req = False
            ka = (k_cur_raw.norm(dim=-1) > 0.50) & ((b_cmax > 1e-6) | b_req)
            self._cont_key_active = ka.cpu()
            self._k_cont_cur = F.normalize(k_cur_raw, dim=-1).cpu()
            if ak.shape[-1] >= 2 * self._d_out:
                kp_raw = ak[:, :, self._d_out:2 * self._d_out]
                self._k_cont_has_prev = (kp_raw.norm(dim=-1) > 0.50).float().cpu()
                self._k_cont_prev = F.normalize(kp_raw, dim=-1).cpu()
            else:
                self._k_cont_has_prev = torch.zeros((self.n_slots, self._nc), dtype=torch.float32)
                self._k_cont_prev = torch.zeros((self.n_slots, self._nc, self._d_out), dtype=torch.float32)
        if self._k_cont_cur is not None:
            for k_v2, v_v2 in _DEMUX_V2_DEFAULTS.items():
                if k_v2 not in explicit_param_keys:
                    self.params[k_v2] = v_v2

        if self.anchor_layer is None:
            self.route_layer: int | None = None
        else:
            cand_r = max(0, min(self.anchor_layer, self._n_base_layers // 2))
            self.route_layer = cand_r if (self.n_slots >= 2 and cand_r in self._sem_a) else self.anchor_layer

        self.cov_state = torch.zeros((self.n_slots, self._nst), dtype=torch.float32)
        self._committed_slot = torch.zeros(self.n_slots, dtype=torch.float32)
        self._pending_slot = torch.zeros(self.n_slots, dtype=torch.float32)
        self._used_cont = torch.zeros((self.n_slots, self._nc), dtype=torch.float32)
        self._span_open = torch.zeros(self.n_slots, dtype=torch.float32)
        self._prev_alpha = torch.ones(self.n_slots, dtype=torch.float32)
        self._prev_e_hat: torch.Tensor | None = None
        self._is_final_prefill = True
        self._in_decode = False
        self._explicit_resp_start = None if resp_start is None else int(resp_start)
        self._cur_input_ids: torch.Tensor | None = None
        self._step_cache = None

    def _param(self, name: str, device):
        val = self.params[name]
        return val.to(device=device, dtype=torch.float32) if torch.is_tensor(val) else float(val)

    def _zero_turn_state(self):
        self.cov_state.zero_()
        self._committed_slot.zero_()
        self._pending_slot.zero_()
        self._used_cont.zero_()
        self._span_open.zero_()
        self._prev_alpha.fill_(1.0)
        self._prev_e_hat = None

    def reset(self, resp_start: int | None = None):
        self._zero_turn_state()
        self._in_decode = False
        self._explicit_resp_start = None if resp_start is None else int(resp_start)
        self._step_cache = None

    def set_prefill_window(self, is_final_prefill: bool):
        self._is_final_prefill = bool(is_final_prefill)

    def observe_forward(self, stack: ExitStack, resp_start: int | None = None, *, batch_row: int = 0):
        saved = None
        if resp_start is not None:
            saved = (
                self._explicit_resp_start, self.cov_state.clone(), self._in_decode,
                self._committed_slot.clone(), self._pending_slot.clone(), self._used_cont.clone(),
                self._span_open.clone(), self._prev_alpha.clone(),
                None if self._prev_e_hat is None else self._prev_e_hat.clone(),
            )
            self.reset(resp_start=int(resp_start))
        handle = None
        if self._in_emb is not None:
            def _pre_hook(_mod, inp):
                if _BYPASS_LORA.get():
                    return
                ids = inp[0] if inp else None
                if torch.is_tensor(ids) and not ids.is_floating_point():
                    ids = ids.detach()
                    self._cur_input_ids = ids[batch_row if batch_row < ids.shape[0] else 0] if ids.dim() >= 2 else ids
                else:
                    self._cur_input_ids = None
                self._step_cache = None
            handle = self._in_emb.register_forward_pre_hook(_pre_hook)

        def _cleanup():
            if handle is not None:
                handle.remove()
            self._cur_input_ids = None
            self._step_cache = None
            if saved is not None:
                (
                    self._explicit_resp_start, self.cov_state, self._in_decode,
                    self._committed_slot, self._pending_slot, self._used_cont,
                    self._span_open, self._prev_alpha, self._prev_e_hat,
                ) = saved

        stack.callback(_cleanup)

    def _compute_step_cache(self, x_f: torch.Tensor):
        t_len, dev = int(x_f.shape[0]), x_f.device
        if self._explicit_resp_start is not None:
            r_start, mode_tag = min(t_len, max(0, int(self._explicit_resp_start))), 'full'
        elif not self._is_final_prefill:
            self._in_decode = False
            self._zero_turn_state()
            return (t_len, None, None, None, None)
        elif t_len > 1 or not self._in_decode:
            self._zero_turn_state()
            r_start, self._in_decode, mode_tag = t_len - 1, True, 'prefill_final'
        else:
            r_start, mode_tag = 0, 'decode'

        t_ans = t_len - r_start
        if t_ans <= 0:
            return (r_start, None, None, None, None)

        x_ans = x_f[r_start:t_len]
        x_hat_ans = x_ans / torch.sqrt((x_ans * x_ans).sum(dim=-1, keepdim=True) + 1e-12)
        e_hat = None
        if self._cur_input_ids is not None and self._cur_input_ids.shape[0] >= t_len:
            ids_ans = self._cur_input_ids[r_start:t_len].to(device=self._unembed.device, dtype=torch.long)
            u_raw = self._unembed[ids_ans].float()
            u_rms = u_raw * torch.rsqrt(u_raw.square().mean(dim=-1, keepdim=True).clamp_min(1e-6))
            e_hat = F.normalize(u_rms * self._inv_rms.to(device=u_rms.device, dtype=torch.float32), dim=-1).to(dev, torch.float32)
        cos_tcr = None
        if e_hat is not None and self.start_layers:
            cos_tcr = torch.stack([
                torch.einsum('th,crh->tcr', e_hat, self._b_start_unit[l].to(dev, torch.float32))
                for l in self.start_layers
            ], dim=0).amax(dim=0)

        w_cr = self._w_cr.to(dev, torch.float32)
        w_active = (w_cr > 1e-5).float()
        tau_hit = self._param('tau_hit', dev)

        if self._k_cont_cur is None:
            u_cur = (torch.zeros((self.n_slots, self._nst), device=dev, dtype=torch.float32)
                     if mode_tag == 'full' else self.cov_state.to(dev, torch.float32))
            u_list, h_max_list = [], []
            for m in range(t_ans):
                is_emitted = (mode_tag == 'decode') or (mode_tag == 'full' and m > 0)
                if is_emitted and cos_tcr is not None:
                    h_cr = w_active * torch.sigmoid(18.0 * (cos_tcr[m] - tau_hit))
                    u_cur = torch.maximum(u_cur, h_cr)
                else:
                    h_cr = torch.zeros_like(u_cur)
                u_list.append(u_cur)
                h_max_list.append(h_cr.amax(dim=-1))
            u_seq = torch.stack(u_list, dim=0)
            h_max_seq = torch.stack(h_max_list, dim=0)
            if mode_tag != 'full':
                self.cov_state = u_cur.detach().cpu()

            u_bar = (u_seq * w_cr.unsqueeze(0)).sum(dim=-1) / (w_cr.sum(dim=-1).unsqueeze(0) + 1e-6)
            if self.route_layer == self.anchor_layer and self.anchor_layer in self._a_cont:
                a_cont_anc = self._a_cont[self.anchor_layer].to(dev, torch.float32)
                s_cont_dot = torch.einsum('td,crd->tcr', x_hat_ans, a_cont_anc).amax(dim=-1)
            else:
                s_cont_dot = torch.zeros((t_ans, self.n_slots), device=dev, dtype=torch.float32)
            s_cont = s_cont_dot + 0.20 * h_max_seq
            p_mid = torch.sigmoid(20.0 * (s_cont.amax(dim=-1, keepdim=True) - self._param('tau_cont', dev)))
            alpha_cont = (24.0 * s_cont).softmax(dim=-1)

            if self.route_layer == self.anchor_layer:
                a_s_anc = self._a_start[self.anchor_layer].to(dev, torch.float32)
                b_s_anc = self._b_start[self.anchor_layer].to(dev, torch.float32)
                supp = 1.0 - 0.85 * u_seq
                proj_anc = torch.einsum('td,crd->tcr', x_hat_ans, a_s_anc) * supp
                v_anc = torch.einsum('tcr,cro->tco', proj_anc, b_s_anc)
                v_norm = torch.sqrt((v_anc * v_anc).sum(dim=-1) + 1e-12) - 1e-6
                b_row_sq = (b_s_anc * b_s_anc).sum(dim=-1)
                b_frob = torch.sqrt((supp.square() * b_row_sq.unsqueeze(0)).sum(dim=-1) + 1e-12)
                q_tilde = v_norm / (0.5 * b_frob + 1e-6)
            else:
                sa_r = self._sem_a[self.route_layer].to(dev, torch.float32)
                sb_r = self._sem_b[self.route_layer].to(dev, torch.float32)
                v_r = torch.einsum('tcr,cro->tco', torch.einsum('td,crd->tcr', x_hat_ans, sa_r), sb_r)
                vn_r = torch.sqrt((v_r * v_r).sum(dim=-1) + 1e-12) - 1e-6
                bf_r = torch.sqrt((sb_r * sb_r).sum(dim=(-2, -1)) / max(1.0, float(sb_r.shape[1])) + 1e-12)
                q_tilde = vn_r / (0.5 * bf_r.unsqueeze(0) + 1e-6)

            ord_vec = torch.arange(self.n_slots - 1, -1, -1, device=dev, dtype=torch.float32).unsqueeze(0)
            z_start = (self._param('kappa_q', dev) * (q_tilde - q_tilde.mean(dim=-1, keepdim=True))
                       + self._param('eps_ord', dev) * ord_vec
                       - self._param('beta_cov', dev) * u_bar)
            z_done = self._param('z_done', dev)
            z_done_col = z_done.expand(t_ans, 1) if torch.is_tensor(z_done) else torch.full((t_ans, 1), z_done, device=dev, dtype=torch.float32)
            alpha_start = F.softmax(torch.cat([z_start, z_done_col], dim=-1), dim=-1)[:, :-1]
            alpha_start_eff = (1.0 - p_mid) * alpha_start
            alpha_slot = p_mid * alpha_cont + alpha_start_eff
            return (r_start, u_seq, p_mid, alpha_start_eff, {
                'alpha_slot': alpha_slot, 'alpha_cont': alpha_cont,
                'alpha_start': alpha_start, 'h_max': h_max_seq,
            })

        kappa_q = self._param('kappa_q', dev)
        eps_ord = self._param('eps_ord', dev)
        beta_cov = self._param('beta_cov', dev)
        tau_q = self._param('tau_q', dev)
        tau_lex = self._param('tau_lex', dev)
        z_done_p = self._param('z_done', dev)
        z_d = z_done_p.reshape(1) if torch.is_tensor(z_done_p) else torch.tensor([z_done_p], device=dev, dtype=torch.float32)
        ord_vec = torch.arange(self.n_slots - 1, -1, -1, device=dev, dtype=torch.float32)

        kc = self._k_cont_cur.to(dev, torch.float32)
        kp = self._k_cont_prev.to(dev, torch.float32)
        hp = self._k_cont_has_prev.to(dev, torch.float32)
        ka = self._cont_key_active.to(dev)
        ka_f = ka.float()

        use_start_q = False
        q_all = None
        if self.n_slots == 1:
            q_all = torch.ones((t_ans, 1), device=dev, dtype=torch.float32)
        elif self.route_layer in self._a_start and float(self._b_start[self.route_layer].detach().float().norm().item()) > 1e-7:
            use_start_q = True
            a_s_r = self._a_start[self.route_layer].to(dev, torch.float32)
            b_s_r = self._b_start[self.route_layer].to(dev, torch.float32)
            ab_row_sq_r = (a_s_r * a_s_r).sum(dim=-1) * (b_s_r * b_s_r).sum(dim=-1)
            sqrt_din_r = math.sqrt(max(1.0, float(a_s_r.shape[-1])))
        elif self.route_layer in self._sem_a:
            sa_r = self._sem_a[self.route_layer].to(dev, torch.float32)
            sb_r = self._sem_b[self.route_layer].to(dev, torch.float32)
            v_r = torch.einsum('tcr,cro->tco', torch.einsum('td,crd->tcr', x_hat_ans, sa_r), sb_r)
            vn_r = torch.sqrt((v_r * v_r).sum(dim=-1) + 1e-12) - 1e-6
            op_frob = torch.sqrt(((sa_r * sa_r).sum(dim=-1) * (sb_r * sb_r).sum(dim=-1)).sum(dim=-1) + 1e-12)
            q_all = math.sqrt(max(1.0, float(sa_r.shape[-1]))) * vn_r / (op_frob.unsqueeze(0) + 1e-6)
        else:
            q_all = torch.full((t_ans, self.n_slots), 1.0, device=dev, dtype=torch.float32)

        if mode_tag == 'full':
            u_cur = torch.zeros((self.n_slots, self._nst), device=dev, dtype=torch.float32)
            c_done = torch.zeros(self.n_slots, device=dev, dtype=torch.float32)
            p_pend = torch.zeros(self.n_slots, device=dev, dtype=torch.float32)
            u_cont = torch.zeros((self.n_slots, self._nc), device=dev, dtype=torch.float32)
            sp_open = torch.zeros(self.n_slots, device=dev, dtype=torch.float32)
            prev_a = torch.ones(self.n_slots, device=dev, dtype=torch.float32)
            prev_e = None
        else:
            u_cur = self.cov_state.to(dev, torch.float32)
            c_done = self._committed_slot.to(dev, torch.float32)
            p_pend = self._pending_slot.to(dev, torch.float32)
            u_cont = self._used_cont.to(dev, torch.float32)
            sp_open = self._span_open.to(dev, torch.float32)
            prev_a = self._prev_alpha.to(dev, torch.float32)
            prev_e = None if self._prev_e_hat is None else self._prev_e_hat.to(dev, torch.float32)

        u_list, g_cont_list, g_start_list, alpha_start_eff_list, alpha_slot_list, gamma_list = [], [], [], [], [], []
        zeros_cr = torch.zeros((self.n_slots, self._nc), device=dev, dtype=torch.float32)
        for m in range(t_ans):
            is_emitted = (mode_tag == 'decode') or (mode_tag == 'full' and m > 0)
            if not is_emitted:
                g_cont = torch.zeros((), device=dev, dtype=torch.float32)
                g_start = torch.ones((), device=dev, dtype=torch.float32)
                gamma_cr = zeros_cr
                slot_from_cont = torch.zeros(self.n_slots, device=dev, dtype=torch.float32)
            else:
                prev_gate = ((prev_a - 0.12) / 0.16).clamp(0.0, 1.0).unsqueeze(-1) if self.n_slots >= 2 else 1.0
                if cos_tcr is not None:
                    h_cr = prev_gate * w_active * torch.sigmoid(18.0 * (cos_tcr[m] - tau_hit))
                else:
                    h_cr = torch.zeros_like(u_cur)
                if self.n_slots >= 2:
                    u_cur = torch.maximum(u_cur, h_cr)
                h_slot = h_cr.amax(dim=-1)

                span_cand = (1.0 - c_done) * torch.maximum(sp_open, h_slot) if self.n_slots >= 2 else torch.maximum(sp_open, h_slot)
                if e_hat is not None:
                    cos_c = torch.einsum('h,crh->cr', e_hat[m], kc)
                    cos_p = torch.einsum('h,crh->cr', prev_e, kp) if prev_e is not None else torch.zeros_like(cos_c)
                    s_lex = (1.0 - 0.25 * hp) * cos_c + 0.25 * hp * cos_p
                    avail = (1.0 - u_cont).clamp(0.0, 1.0)
                    act_cr = span_cand.unsqueeze(-1) * avail * ka_f * torch.sigmoid(24.0 * (s_lex - tau_lex))
                    p_cont = act_cr.amax()
                    elig = ka & (avail > 0.01) & (span_cand.unsqueeze(-1) > 1e-3)
                    if bool(elig.any()):
                        ell_f = (s_lex + 0.15 * sp_open.unsqueeze(-1) + (1.0 / 28.0) * torch.log(avail.clamp_min(1e-6))).masked_fill(~elig, -1e4)
                        gamma_cr = F.softmax(28.0 * ell_f.view(-1), dim=0).view(self.n_slots, self._nc)
                        win_cr = F.softmax(80.0 * ell_f.view(-1), dim=0).view(self.n_slots, self._nc)
                    else:
                        gamma_cr = win_cr = zeros_cr
                else:
                    p_cont = torch.zeros((), device=dev, dtype=torch.float32)
                    gamma_cr = win_cr = zeros_cr
                slot_from_cont = gamma_cr.sum(dim=-1)

                p_end = (1.0 - p_cont) * torch.maximum(sp_open.amax(), h_slot.amax())
                if self.n_slots >= 2:
                    c_done = torch.maximum(c_done, p_end * torch.maximum(p_pend, h_slot))
                u_cont = (1.0 - p_end) * (u_cont + p_cont * win_cr).clamp(0.0, 1.0)
                p_pend = torch.maximum((1.0 - p_end) * p_pend, p_cont * torch.maximum(slot_from_cont, h_slot))
                sp_open = p_cont * slot_from_cont
                g_cont = p_cont
                g_start = (1.0 - p_cont) * (1.0 - p_end)
                if e_hat is not None:
                    prev_e = e_hat[m]

            if self.n_slots >= 2:
                if use_start_q:
                    supp_m = 1.0 - 0.85 * u_cur
                    proj_m = torch.einsum('d,crd->cr', x_hat_ans[m], a_s_r) * supp_m
                    v_m = torch.einsum('cr,cro->co', proj_m, b_s_r)
                    vn_m = torch.sqrt((v_m * v_m).sum(dim=-1) + 1e-12) - 1e-6
                    op_frob_m = torch.sqrt((supp_m.square() * ab_row_sq_r).sum(dim=-1) + 1e-12)
                    snr_m = sqrt_din_r * vn_m / (op_frob_m + 1e-6)
                else:
                    snr_m = q_all[m]
                q_sat = torch.tanh(0.20 * snr_m)
                g_ord = torch.sigmoid(24.0 * (q_sat - tau_q))
                z_ready = kappa_q * (q_sat - tau_q) + eps_ord * g_ord * (1.0 - c_done) * ord_vec - beta_cov * c_done
                alpha_ready = F.softmax(torch.cat([z_ready, z_d], dim=0), dim=0)[:-1]
                alpha_slot_m = g_cont * slot_from_cont + (1.0 - g_cont) * alpha_ready
            else:
                alpha_slot_m = torch.ones(1, device=dev, dtype=torch.float32)
            prev_a = alpha_slot_m

            u_list.append(u_cur)
            g_cont_list.append(g_cont)
            g_start_list.append(g_start)
            alpha_start_eff_list.append(g_start * alpha_slot_m)
            alpha_slot_list.append(alpha_slot_m)
            gamma_list.append(gamma_cr)

        if mode_tag != 'full':
            self.cov_state = u_cur.detach().cpu()
            self._committed_slot = c_done.detach().cpu()
            self._pending_slot = p_pend.detach().cpu()
            self._used_cont = u_cont.detach().cpu()
            self._span_open = sp_open.detach().cpu()
            self._prev_alpha = prev_a.detach().cpu()
            self._prev_e_hat = None if prev_e is None else prev_e.detach().cpu()

        u_seq = torch.stack(u_list, dim=0)
        p_mid = torch.stack(g_cont_list, dim=0).unsqueeze(-1)
        g_start_seq = torch.stack(g_start_list, dim=0).unsqueeze(-1)
        alpha_start_eff = torch.stack(alpha_start_eff_list, dim=0)
        alpha_slot_seq = torch.stack(alpha_slot_list, dim=0)
        gamma_cr_seq = torch.stack(gamma_list, dim=0)
        return (r_start, u_seq, p_mid, alpha_start_eff, {
            'alpha_slot': alpha_slot_seq, 'g_start': g_start_seq, 'gamma_cr': gamma_cr_seq,
        })

    def eval_layer(self, layer_idx: int, x_f: torch.Tensor) -> torch.Tensor:
        orig_dim = x_f.dim()
        if orig_dim == 3:
            if x_f.shape[0] != 1:
                raise ValueError(f'DemuxSlotController.eval_layer 仅支持单样本输入，收到 batch={x_f.shape[0]}')
            x_2d = x_f[0].float()
        elif orig_dim == 2:
            x_2d = x_f.float()
        else:
            raise ValueError(f'DemuxSlotController.eval_layer 期望 2D/3D 张量，收到：{tuple(x_f.shape)}')

        l, dev = int(layer_idx), x_2d.device
        with torch.autocast(device_type=dev.type, enabled=False):
            st = self._static.get(l)

            def _static_on(xm: torch.Tensor) -> torch.Tensor:
                if st is None:
                    return torch.zeros((xm.shape[0], self._d_out), device=dev, dtype=torch.float32)
                return (xm @ st[0].to(dev, torch.float32).T) @ st[1].to(dev, torch.float32)

            if self.route_layer is None or l < self.route_layer:
                out = _static_on(x_2d)
                return out.unsqueeze(0) if orig_dim == 3 else out

            if self.n_slots == 1 and self._k_cont_cur is None:
                out = _static_on(x_2d)
                if l in self._start_set:
                    out = out + (x_2d @ self._a_start[l][0].to(dev, torch.float32).T) @ self._b_start[l][0].to(dev, torch.float32)
                if l in self._cont_set:
                    x_norm = torch.sqrt((x_2d * x_2d).sum(dim=-1, keepdim=True) + 1e-12)
                    s = (x_2d / x_norm) @ self._a_cont[l][0].to(dev, torch.float32).T
                    out = out + x_norm * ((F.relu(s - 0.18) / 0.82) @ self._b_cont[l][0].to(dev, torch.float32))
                return out.unsqueeze(0) if orig_dim == 3 else out

            if l == self.route_layer or self._step_cache is None:
                self._step_cache = self._compute_step_cache(x_2d)
            elif (self._k_cont_cur is None and self.route_layer < self.anchor_layer
                  and l == self.anchor_layer and self._step_cache[1] is not None
                  and self._step_cache[0] < x_2d.shape[0] and self.anchor_layer in self._a_cont):
                r_s, u_s, _pm, _ase, ci = self._step_cache
                xa = x_2d[r_s:]
                xha = xa / torch.sqrt((xa * xa).sum(dim=-1, keepdim=True) + 1e-12)
                s_c = torch.einsum('td,crd->tcr', xha, self._a_cont[self.anchor_layer].to(dev, torch.float32)).amax(dim=-1) + 0.20 * ci['h_max'].to(dev)
                pm = torch.sigmoid(20.0 * (s_c.amax(dim=-1, keepdim=True) - self._param('tau_cont', dev)))
                ac = (24.0 * s_c).softmax(dim=-1)
                ase = (1.0 - pm) * ci['alpha_start'].to(dev)
                self._step_cache = (r_s, u_s, pm, ase, {**ci, 'alpha_cont': ac, 'alpha_slot': pm * ac + ase})

            r_start, u_seq, p_mid, alpha_start_eff, cont_info = self._step_cache
            if u_seq is None or r_start >= x_2d.shape[0]:
                out = _static_on(x_2d)
                return out.unsqueeze(0) if orig_dim == 3 else out

            x_ans = x_2d[r_start:]
            if self.n_slots >= 2 and l in self._sem_a:
                bt = self._bias_tail.get(l)
                y_ans = ((x_ans @ bt[0].to(dev, torch.float32).T) @ bt[1].to(dev, torch.float32)
                         if bt is not None else torch.zeros((x_ans.shape[0], self._d_out), device=dev, dtype=torch.float32))
                proj_sem = torch.einsum('td,crd->tcr', x_ans, self._sem_a[l].to(dev, torch.float32))
                per_slot_sem = torch.einsum('tcr,cro->tco', proj_sem, self._sem_b[l].to(dev, torch.float32))
                y_ans = y_ans + torch.einsum('tc,tco->to', cont_info['alpha_slot'].to(dev), per_slot_sem)
            else:
                y_ans = _static_on(x_ans)

            if self.anchor_layer is not None and l >= self.anchor_layer:
                if self.n_slots == 1:
                    if l in self._start_set:
                        y_ans = y_ans + cont_info['g_start'].to(dev) * ((x_ans @ self._a_start[l][0].to(dev, torch.float32).T) @ self._b_start[l][0].to(dev, torch.float32))
                    if l in self._cont_set:
                        x_norm = torch.sqrt((x_ans * x_ans).sum(dim=-1, keepdim=True) + 1e-12)
                        y_ans = y_ans + (0.55 * x_norm) * p_mid.to(dev) * torch.einsum('tr,ro->to', cont_info['gamma_cr'][:, 0, :].to(dev), self._b_cont[l][0].to(dev, torch.float32))
                else:
                    if l in self._start_set:
                        proj_s = torch.einsum('td,crd->tcr', x_ans, self._a_start[l].to(dev, torch.float32))
                        scaled = proj_s * (1.0 - 0.85 * u_seq.to(dev)) * alpha_start_eff.to(dev).unsqueeze(-1)
                        y_ans = y_ans + torch.einsum('tcr,cro->to', scaled, self._b_start[l].to(dev, torch.float32))
                    if l in self._cont_set:
                        x_norm = torch.sqrt((x_ans * x_ans).sum(dim=-1, keepdim=True) + 1e-12)
                        if self._k_cont_cur is not None:
                            y_ans = y_ans + (0.55 * x_norm) * p_mid.to(dev) * torch.einsum('tcr,cro->to', cont_info['gamma_cr'].to(dev), self._b_cont[l].to(dev, torch.float32))
                        else:
                            s_c = torch.einsum('td,crd->tcr', x_ans / x_norm, self._a_cont[l].to(dev, torch.float32))
                            s_rect = F.relu(s_c - 0.18) / 0.82
                            y_ans = y_ans + x_norm * torch.einsum('tcr,cro->to', s_rect * cont_info['alpha_cont'].to(dev).unsqueeze(-1), self._b_cont[l].to(dev, torch.float32))

            out = y_ans if r_start == 0 else torch.cat([_static_on(x_2d[:r_start]), y_ans], dim=0)
            return out.unsqueeze(0) if orig_dim == 3 else out


def remove_merged_lora(base_model):
    """卸载 apply_merged_lora 安装的全部钩子（含 base_coadapt）并复位底层模型。"""
    base = _unwrap_base(base_model)
    closed = set()
    for owner in (base_model, base):
        handles = getattr(owner, '_sharded_lora_handles', None)
        if handles:
            for handle in handles:
                handle.remove()
            handles.clear()
        coadapt_stack = getattr(owner, '_sharded_coadapt_stack', None)
        if coadapt_stack is not None:
            if id(coadapt_stack) not in closed:
                closed.add(id(coadapt_stack))
                coadapt_stack.close()
            delattr(owner, '_sharded_coadapt_stack')
    if hasattr(base_model, 'reset'):
        base_model.reset()


def apply_merged_lora(base_model, merged_lora, merged_bias=None, *, base_coadapt=None):
    """将合并后的多模块 (A, B) 与单次共享偏置挂接到冻结底座（支持 autograd、原生 1.0x 尺度与可选 base_coadapt）。"""
    remove_merged_lora(base_model)
    all_keys = list(dict.fromkeys([*(merged_lora or ()), *(merged_bias if isinstance(merged_bias, dict) else ())]))
    if not all_keys:
        return []
    layers = _base_layers(base_model)
    handles = []
    for mod_key in all_keys:
        a_raw, b_raw = merged_lora[mod_key] if (merged_lora and mod_key in merged_lora) else (None, None)
        target, a_eff, b_eff = _resolve_target_and_bias(layers, mod_key, a_raw, b_raw, merged_bias)
        if a_eff is None or b_eff is None or a_eff.shape[0] == 0:
            continue

        def _hook(_mod, args, output, a=a_eff, b=b_eff):
            if _BYPASS_LORA.get():
                return output
            x = args[0]
            a_d = a.to(device=x.device, dtype=x.dtype if x.is_floating_point() else a.dtype)
            delta = (x.to(a_d.dtype) @ a_d.T) @ b.to(device=x.device, dtype=a_d.dtype)
            return output + delta.to(output.dtype)

        handles.append(target.register_forward_hook(_hook))

    base = _unwrap_base(base_model)
    base._sharded_lora_handles = handles
    if base_model is not base:
        base_model._sharded_lora_handles = handles
    if base_coadapt is not None and handles:
        coadapt_stack = ExitStack()
        try:
            coadapt_stack.enter_context(base_coadapt.activate_for_model(base_model, active_mask=(True,)))
        except Exception:
            coadapt_stack.close()
            remove_merged_lora(base_model)
            raise
        base._sharded_coadapt_stack = coadapt_stack
        if base_model is not base:
            base_model._sharded_coadapt_stack = coadapt_stack
    return handles


def _dispatch_hook_fn(base_id, mod_key):
    def _hook(_mod, args, output):
        if _BYPASS_LORA.get():
            return output
        entry = ((_REQUEST_DELTA_MAP.get() or {}).get(base_id) or {}).get(mod_key)
        if entry is None:
            return output
        bsz, per_b, r_max, d_in, d_out, ref_dtype = entry
        x = args[0]
        x_3d = x.unsqueeze(1) if x.dim() == 2 else (x if x.dim() == 3 else x.reshape(x.shape[0], -1, x.shape[-1]))
        if bsz != 1 and x_3d.shape[0] != bsz:
            raise ValueError(f'输入批大小 {x_3d.shape[0]} 与请求增量批大小 {bsz} 不一致')
        dt, dev = torch.float32, x.device
        x_f = x_3d.to(dt)
        delta = torch.zeros((*x_f.shape[:2], d_out), device=dev, dtype=dt)
        for b in range(x_f.shape[0]):
            item = per_b[0 if bsz == 1 else b]
            if item is None:
                continue
            if isinstance(item[0], DemuxSlotController):
                delta[b] = item[0].eval_layer(item[1], x_f[b])
            elif item[0].shape[0] > 0:
                ab, bb = item[0].to(dev, dt), item[1].to(dev, dt)
                delta[b] = (x_f[b] @ ab.T) @ bb
        return output + delta.reshape(output.shape).to(output.dtype)
    return _hook


def _acquire_dispatch_hooks(base, targets_by_key):
    with _DISPATCH_LOCK:
        reg = _DISPATCH_REGISTRY.setdefault(base, {})
        base_id = id(base)
        for mk, target in targets_by_key.items():
            if mk in reg:
                reg[mk][1] += 1
            else:
                reg[mk] = [target.register_forward_hook(_dispatch_hook_fn(base_id, mk)), 1]
    return list(targets_by_key)


def _release_dispatch_hooks(base, mod_keys):
    with _DISPATCH_LOCK:
        reg = _DISPATCH_REGISTRY.get(base)
        if not reg:
            return
        for mk in mod_keys:
            if (slot := reg.get(mk)) is not None:
                slot[1] -= 1
                if slot[1] <= 0:
                    slot[0].remove()
                    del reg[mk]
        if not reg:
            _DISPATCH_REGISTRY.pop(base, None)


def _parse_down_proj_layer(mod_key: str) -> int | None:
    parts = str(mod_key).split('.')
    if len(parts) == 4 and parts[0] == 'layers' and parts[1].isdigit() and parts[2] == 'mlp' and parts[3] == 'down_proj':
        return int(parts[1])
    return None


@contextmanager
def apply_request_deltas(base_model, batch_loras, batch_biases=None, *,
                         batch_slot_counts=None, resp_starts=None,
                         demux_params=None, base_coadapt=None):
    """请求级 ContextVar 变秩批量低秩调制：绝不改底座权重、绝不调全局 reset()，Zone 0 绑定 {}，支持 demux_coh 与 base_coadapt。"""
    if not isinstance(batch_loras, (list, tuple)) or not batch_loras:
        raise ValueError('batch_loras 必须为非空列表')
    bsz = len(batch_loras)
    if batch_biases is None:
        biases = [None] * bsz
    elif isinstance(batch_biases, (list, tuple)) and len(batch_biases) == bsz:
        biases = list(batch_biases)
    else:
        raise ValueError(f'batch_biases 长度与 batch_loras ({bsz}) 不一致')
    if batch_slot_counts is None:
        slot_counts = None
    elif isinstance(batch_slot_counts, (list, tuple)) and len(batch_slot_counts) == bsz:
        slot_counts = []
        for c in batch_slot_counts:
            if isinstance(c, bool) or int(c) < 0:
                raise ValueError(f'batch_slot_counts 元素必须为非负整数：{c}')
            slot_counts.append(int(c))
    else:
        raise ValueError(f'batch_slot_counts 长度与 batch_loras ({bsz}) 不一致')
    if resp_starts is None:
        r_starts = [None] * bsz
    elif isinstance(resp_starts, (list, tuple)) and len(resp_starts) == bsz:
        r_starts = []
        for r in resp_starts:
            if r is not None and (isinstance(r, bool) or int(r) < 0):
                raise ValueError(f'resp_starts 元素必须为 None 或非负整数：{r}')
            r_starts.append(None if r is None else int(r))
    else:
        raise ValueError(f'resp_starts 长度与 batch_loras ({bsz}) 不一致')

    base = _unwrap_base(base_model)
    layers = _base_layers(base)
    all_keys = []
    for b, (ld, hb) in enumerate(zip(batch_loras, biases, strict=True)):
        if not isinstance(ld, dict):
            raise ValueError(f'batch_loras[{b}] 必须为字典')
        for mk in (*ld, *(hb if isinstance(hb, dict) else ())):
            _check_not_kv(mk)
            if mk not in all_keys:
                all_keys.append(mk)

    controllers: dict[int, DemuxSlotController] = {}
    if slot_counts is not None:
        for b, (ld, hb, n_s) in enumerate(zip(batch_loras, biases, slot_counts, strict=True)):
            if n_s < 1:
                continue
            row_down_loras, row_down_biases = {}, {}
            for mk, pair in ld.items():
                if (l_idx := _parse_down_proj_layer(mk)) is not None and pair[0].shape[0] > 0:
                    row_down_loras[l_idx] = pair
                    if torch.is_tensor(hb) and hb.numel() > 0:
                        d_in, d_out = pair[0].shape[1], pair[1].shape[1]
                        row_down_biases[l_idx] = (
                            hb[l_idx, :, :d_in].to(device=pair[0].device, dtype=pair[0].dtype),
                            hb[l_idx, :, d_in:d_in + d_out].to(device=pair[1].device, dtype=pair[1].dtype),
                        )
            if isinstance(hb, dict):
                for mk, b_pair in hb.items():
                    if (l_idx := _parse_down_proj_layer(mk)) is not None:
                        row_down_biases[l_idx] = b_pair
            if row_down_loras:
                controllers[b] = DemuxSlotController(
                    base, row_down_loras, n_s, params=demux_params,
                    resp_start=r_starts[b], layer_biases=row_down_biases,
                )

    targets_by_key, spec = {}, {}
    for mk in all_keys:
        per_b, target = [], None
        r_max, d_in, d_out, ref_dtype = 0, 0, 0, torch.float32
        dp_layer = _parse_down_proj_layer(mk)
        for b, (ld, hb) in enumerate(zip(batch_loras, biases, strict=True)):
            has_row = mk in ld or (isinstance(hb, dict) and mk in hb)
            if dp_layer is not None and b in controllers and has_row:
                target = layers[dp_layer].mlp.down_proj
                ref_pair = ld[mk] if mk in ld else hb[mk]
                has_bias_row = isinstance(hb, dict) and mk in hb and hb[mk][0].shape[0] > 0
                if ref_pair[0].shape[0] > 0 or has_bias_row:
                    per_b.append((controllers[b], dp_layer))
                    r_max = max(r_max, max(1, int(ref_pair[0].shape[0])))
                    d_in, d_out, ref_dtype = int(ref_pair[0].shape[1]), int(ref_pair[1].shape[1]), ref_pair[0].dtype
                else:
                    per_b.append(None)
                continue
            if has_row:
                a_raw, b_raw = ld[mk] if mk in ld else (None, None)
                target, a_eff, b_eff = _resolve_target_and_bias(layers, mk, a_raw, b_raw, hb)
            else:
                a_eff = b_eff = None
            if a_eff is not None and b_eff is not None and a_eff.shape[0] > 0:
                per_b.append((a_eff, b_eff))
                r_max = max(r_max, int(a_eff.shape[0]))
                d_in, d_out, ref_dtype = int(a_eff.shape[1]), int(b_eff.shape[1]), a_eff.dtype
            else:
                per_b.append(None)
        if target is not None and r_max > 0:
            targets_by_key[mk] = target
            spec[mk] = (bsz, per_b, r_max, d_in, d_out, ref_dtype)

    with ExitStack() as stack:
        if base_coadapt is not None:
            active_mask = tuple(bool(ld) for ld in batch_loras)
            stack.enter_context(base_coadapt.activate_for_model(base, active_mask=active_mask))
        for b, ctrl in controllers.items():
            ctrl.observe_forward(stack, batch_row=b)
        acquired = _acquire_dispatch_hooks(base, targets_by_key) if targets_by_key else []
        if acquired:
            stack.callback(_release_dispatch_hooks, base, acquired)
        new_map = dict(_REQUEST_DELTA_MAP.get() or {})
        new_map[id(base)] = spec
        tok = _REQUEST_DELTA_MAP.set(new_map)
        stack.callback(_REQUEST_DELTA_MAP.reset, tok)
        yield


def append_epistemic_lora(merged_lora, epistemic_lora):
    result = dict(merged_lora)
    for key in result:
        _check_not_kv(key)
    for key, (a, b) in (epistemic_lora or {}).items():
        _check_not_kv(key)
        if key in result:
            a_unit, b_unit = result[key]
            a, b = torch.cat((a_unit, a.to(a_unit.device))), torch.cat((b_unit, b.to(b_unit.device)))
        result[key] = a, b
    return result


def select_active_lora_deltas(bank, indices) -> list:
    """选择激活低秩增量列表：选中集合完整包含预编译同源组 G(|G|>=2) 时以复合槽替换成员原子槽。"""
    dedup = list(dict.fromkeys(int(i) for i in indices))
    if not dedup:
        return []
    prov_deltas = getattr(bank, 'provenance_group_deltas', None) or {}
    if len(dedup) < 2 or not prov_deltas:
        return [bank.lora_deltas[i] for i in dedup]
    idx_set = set(dedup)
    claimed = set()
    member_to_group = {}
    for g in sorted(prov_deltas, key=lambda grp: (-len(grp), tuple(int(x) for x in grp))):
        g_norm = tuple(int(x) for x in g)
        if len(g_norm) >= 2 and set(g_norm).issubset(idx_set) and not (claimed & set(g_norm)):
            claimed.update(g_norm)
            for m in g_norm:
                member_to_group[m] = g
    emitted_groups = set()
    selected = []
    for i in dedup:
        g = member_to_group.get(i)
        if g is None:
            selected.append(bank.lora_deltas[i])
        elif g not in emitted_groups:
            emitted_groups.add(g)
            selected.append(prov_deltas[g])
    return selected


def _bank_merged_delta(bank, unit_ids, mode):
    id_to_idx = {u['unit_id']: i for i, u in enumerate(bank.unit_metas)}
    dmap = getattr(bank, 'dedup_map', None) or {}
    idxs = []
    for uid in unit_ids:
        if uid in dmap:
            idx = int(dmap[uid])
        elif uid in id_to_idx:
            idx = int(id_to_idx[uid])
        else:
            raise KeyError(uid)
        if idx not in idxs:
            idxs.append(idx)
    return merge_unit_deltas(select_active_lora_deltas(bank, idxs), mode=mode)


def verify_multitenant_isolation(base_model, bank_a, ids_a, bank_b, ids_b, input_ids_3, *, atol=1e-4,
                                 epistemic_basis=None, zones=(1, 3, 0), merge_mode='uass'):
    """核验 [Tenant_A, Tenant_B, Zone_0({})] 同批 B=3 交错前向与三路单独前向的零串扰隔离度。"""
    if not torch.is_tensor(input_ids_3) or input_ids_3.dim() != 2 or input_ids_3.shape[0] != 3:
        raise ValueError(f'input_ids_3 必须为 [3, T] 二维张量，收到：{tuple(input_ids_3.shape) if torch.is_tensor(input_ids_3) else type(input_ids_3).__name__}')
    if len(zones) != 3 or int(zones[2]) != 0:
        raise ValueError('隔离校验需要三个区，末项为 Zone 0')
    lm = _unwrap_base(base_model)
    dev = _model_device(lm)
    inp = input_ids_3.to(dev)
    lora_a, bias_a = _bank_merged_delta(bank_a, ids_a, merge_mode)
    lora_b, bias_b = _bank_merged_delta(bank_b, ids_b, merge_mode)
    with torch.no_grad():
        if epistemic_basis is not None:
            lora_a = append_epistemic_lora(lora_a, epistemic_basis(zones[0]))
            lora_b = append_epistemic_lora(lora_b, epistemic_basis(zones[1]))
        with apply_request_deltas(lm, [lora_a, lora_b, {}], [bias_a, bias_b, None]):
            batched = lm(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False).logits.float()
        with apply_request_deltas(lm, [lora_a, lora_a, lora_a], [bias_a, bias_a, bias_a]):
            solo_a = lm(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False).logits[0:1].float()
        with apply_request_deltas(lm, [lora_b, lora_b, lora_b], [bias_b, bias_b, bias_b]):
            solo_b = lm(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False).logits[1:2].float()
        solo_z0 = lm(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False).logits[2:3].float()
    d0 = float((batched[0:1] - solo_a).abs().max().item())
    d1 = float((batched[1:2] - solo_b).abs().max().item())
    d2 = float((batched[2:3] - solo_z0).abs().max().item())
    max_d = max(d0, d1, d2)
    return {
        'passed': bool(max_d <= float(atol)),
        'max_abs_diff': max_d,
        'per_slot_max_diff': [d0, d1, d2],
    }


def _decode_piece(tokenizer, tid):
    try:
        return tokenizer.decode([int(tid)], skip_special_tokens=True)
    except TypeError:
        return tokenizer.decode([int(tid)])


_ZH_NUMERAL_CHARS = frozenset('零〇一二两三四五六七八九十百千万')
_ZH_DIGITS = {'零': 0, '〇': 0, '一': 1, '二': 2, '两': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9}
_ZH_UNITS = {'十': 10, '百': 100, '千': 1000, '万': 10000}
_ORD_DELIM_RE = re.compile(r'第\s*([零〇一二两三四五六七八九十百千万0-9]+)\s*([条款项章节号])')
_YEAR_DELIM_RE = re.compile(r'(?<![0-9])((?:19|20)\d{2})(?![0-9])')


def _zh_num_to_str(raw: str) -> str:
    if raw.isdigit():
        return str(int(raw))
    if all(c in _ZH_DIGITS for c in raw):
        return ''.join(str(_ZH_DIGITS[c]) for c in raw)
    total = cur = 0
    for ch in raw:
        if ch in _ZH_DIGITS:
            cur = _ZH_DIGITS[ch]
        elif ch in _ZH_UNITS:
            u = _ZH_UNITS[ch]
            if u == 10000:
                total, cur = (total + (cur or 1)) * u, 0
            else:
                total, cur = total + (cur or 1) * u, 0
        else:
            return raw
    return str(total + cur)


def _delimit_zh_ordinals(text):
    out = _ORD_DELIM_RE.sub(lambda m: f' 第 {_zh_num_to_str(m.group(1))} {m.group(2)} ', str(text or ''))
    return _YEAR_DELIM_RE.sub(r' \1 ', out)


def _is_non_punct_piece(piece):
    return bool(piece) and not all(ch.isspace() or unicodedata.category(ch).startswith('P') for ch in piece)


def _is_numeral_piece(piece):
    s = piece.strip().lstrip('▁')
    if not s:
        return False
    if s.isdigit():
        return True
    counters = ('条', '款', '项', '章', '节', '年', '版', '号')
    if s.startswith('第') or (len(s) > 1 and s.endswith(counters)):
        core = s[1:] if s.startswith('第') else s
        if core.endswith(counters) and len(core) > 1:
            core = core[:-1]
        return bool(core) and all(ch.isdigit() or ch in _ZH_NUMERAL_CHARS for ch in core)
    if any(ch.isdigit() for ch in s):
        return any(ch.isascii() and ch.isalpha() for ch in s)
    if s in ('百', '千', '万', '亿', '一', '两'):
        return False
    return len(s) >= 2 and all(ch in _ZH_NUMERAL_CHARS for ch in s)


def _extract_root_predicate(unit_meta):
    rp = str(unit_meta.get('root_predicate') or '').strip()
    if rp:
        return rp
    for line in str(unit_meta.get('rendered_text') or '').splitlines():
        if line.startswith('根因0：'):
            cand = line.removeprefix('根因0：').split('；', 1)[0].strip()
            if cand and cand not in ('已识别', '候选', '根因未识别', '可信', '不可知'):
                return cand
            break
    return ''


_PROV_SPLIT_RE = re.compile(r'[:：,，;；|（()）《》\[\]]+')
_STATUS_TAG_RE = re.compile(r'[（(](?:现行|已取代|历史)[）)]')
_EN_SUBJ_STOP = frozenset({
    'within', 'under', 'for', 'the', 'and', 'with', 'without', 'from', 'into', 'when', 'that', 'this',
    'only', 'are', 'is', 'was', 'were', 'been', 'being', 'have', 'has', 'had', 'not', 'all', 'any', 'both',
    'each', 'few', 'more', 'most', 'other', 'some', 'such', 'than', 'too', 'very', 'can', 'will', 'just',
    'should', 'now', 'may', 'might', 'must', 'shall', 'used', 'using', 'use', 'set', 'sets', 'one', 'two',
    'three', 'non', 'per', 'via', 'out', 'off', 'over', 'above', 'below', 'between', 'after', 'before',
    'during', 'about', 'against', 'through', 'onto', 'upon', 'also', 'its', 'their', 'there', 'where',
    'which', 'what', 'who', 'whom', 'whose', 'how', 'why', 'url', 'http', 'https', 'com', 'org', 'stack',
    'exchange', 'thread', 'question', 'answer', 'answers', 'supplied', 'material', 'contains', 'single',
    'sentence', 'text', 'visible', 'available', 'context', 'unknown', 'possible', 'described',
})


def _strip_subject_from_claim(claim_text, subj, provenance=''):
    claim_text = _STATUS_TAG_RE.sub('', str(claim_text or ''))
    pop_head = re.split(r'[:：;；]', str(subj or ''), maxsplit=1)[0]
    parts = {subj, provenance, *(p.strip() for p in _PROV_SPLIT_RE.split(provenance or '') if len(p.strip()) >= 2)}
    stripped = claim_text
    for part in sorted(filter(None, parts), key=lambda item: (-len(item), item)):
        stripped = re.sub(re.escape(part), ' ', stripped, flags=re.I)
    if not provenance and stripped == claim_text:
        for seg in re.split(r'[\s/／、，,;；:：()（）【】《》\[\]-]+', pop_head):
            seg = seg.strip()
            if len(seg) >= 2:
                stripped = re.sub(re.escape(seg), ' ', stripped, flags=re.I)
    stems = set(re.findall(r'[A-Za-z]{3,}', pop_head.lower())) - _EN_SUBJ_STOP
    for word in tuple(stems):
        if len(word) >= 5 and word.endswith('ies'):
            stems.add(word[:-3] + 'y')
        elif len(word) >= 4 and word.endswith('s'):
            stems.add(word[:-1])
            if word.endswith('es'):
                stems.add(word[:-2])
    if stems:
        words = '|'.join(sorted(stems - _EN_SUBJ_STOP))
        remainder = re.sub(rf'\b(?:{words})(?:s|es)?\b', ' ', stripped, flags=re.I)
        if len(re.findall(r'[A-Za-z0-9]+|[\u3400-\u9fff]', remainder)) >= 3:
            stripped = remainder
    return ' '.join(stripped.split()).strip(' |:：,，、;；.《》()（）')


def _orth_project_unit(ent_u, pred_u):
    """单元内 Gram-Schmidt：将 pred_u 各行向 ent_u 正交补投影并重归一化，残差范数 < 1e-4 时退回 pred_u。"""
    basis = []
    for row in ent_u:
        v = row.float()
        for b in basis:
            v = v - torch.dot(v, b) * b
        n = v.norm()
        if float(n.item()) > 1e-5:
            basis.append(v / n)
    if not basis:
        return pred_u.clone()
    q_mat = torch.stack(basis, dim=0)
    p = pred_u.float()
    resid = p - (p @ q_mat.T) @ q_mat
    r_norm = resid.norm(dim=-1, keepdim=True)
    out = F.normalize(resid, dim=-1, eps=1e-6)
    fallback = r_norm.squeeze(-1) < 1e-4
    return torch.where(fallback.unsqueeze(-1), p, out) if fallback.any() else out


def _pack_slot_list(tensors, n_units):
    max_m = max(t.shape[0] for t in tensors)
    dim = tensors[0].shape[-1]
    slots = torch.zeros((n_units, max_m, dim), dtype=tensors[0].dtype)
    mask = torch.zeros((n_units, max_m), dtype=torch.bool)
    for idx, t in enumerate(tensors):
        slots[idx, :t.shape[0]] = t
        mask[idx, :t.shape[0]] = True
    return slots, mask


def extract_unit_slot_tensors(base_model, tokenizer, unit_metas, route_layers=(12, 18, 24), max_content=32,
                              *, slot_cache=None, text_cache=None):
    """纯复位底座（t < T，零问题输入）逐单元独立抽取双通道 DualSlotTensor 并 L2 归一化打包（含结构化出处词元与全正权重逐作用域独立向量；缓存常驻 CPU 且随底座精度压缩）。"""
    if not unit_metas:
        raise ValueError('unit_metas 不能为空')
    remove_merged_lora(base_model)
    n_base = len(_base_layers(base_model))
    unique_layers = sorted({_resolve_route_layer(l, n_base) for l in route_layers})
    layer_tuple = tuple(unique_layers)
    slot_dtype = torch.bfloat16 if any(
        p.dtype in (torch.bfloat16, torch.float16) for p in _base_layers(base_model)[0].parameters()
    ) else torch.float32
    if text_cache is None:
        text_cache = {}

    per_layer_ent = {l: [] for l in unique_layers}
    per_layer_pred = {l: [] for l in unique_layers}
    per_layer_pred_orth = {l: [] for l in unique_layers}
    per_layer_wide = {l: [] for l in unique_layers}

    # 先解析所有单元元数据，对未命中缓存的短文本与出处批量编码并立即落至 CPU，避免逐词单前向与显存累积。
    parsed_units = []
    miss_texts, miss_text_seen = [], set()
    miss_provs, miss_prov_seen = [], set()
    for u in unit_metas:
        claim_text = str(u.get('claim_text') or u['rendered_text'].splitlines()[0].removeprefix('原文：')).strip()
        ckey = u.get('conflict_key')
        subj = str(u.get('population') or (ckey[0] if ckey else '') or '').strip()
        attr = str(ckey[1] if ckey and len(ckey) > 1 else '').strip()
        provenance = str(u.get('context_provenance') or '').strip()
        cond_parts = []
        ct = str(u.get('condition_type') or '').strip()
        if ct:
            cond_parts.append(ct)
        if ckey and len(ckey) > 2 and isinstance(ckey[2], (tuple, list)) and len(ckey[2]) == 2:
            for item in (ckey[2][1] or ()):
                s = str(item).strip()
                if s and s.lower() not in ('无', 'none'):
                    cond_parts.append(s)
        cond_text = '；'.join(dict.fromkeys(cond_parts))
        scope_items = sorted(
            ((str(k).strip(), float(w)) for k, w in (u.get('scopes') or {}).items() if str(k).strip()),
            key=lambda kv: (-kv[1], kv[0]),
        )
        scope_vals = list(dict.fromkeys(
            (k.split(':', 1)[1].strip() if ':' in k else k) or k for k, _ in scope_items
        ))
        scope_key = tuple(k for k, _ in scope_items)
        root_pred = _extract_root_predicate(u)
        cache_key = (u.get('unit_id'), claim_text, ckey, subj, provenance, scope_key, root_pred, layer_tuple, int(max_content))
        parsed_units.append((u, claim_text, subj, attr, provenance, cond_text, scope_vals, root_pred, cache_key))
        if slot_cache is not None and cache_key in slot_cache:
            continue
        for ft in (subj, attr, cond_text, *scope_vals, root_pred if root_pred not in (attr, cond_text) else ''):
            if ft and (ft, layer_tuple) not in text_cache and ft not in miss_text_seen:
                miss_text_seen.add(ft)
                miss_texts.append(ft)
        if provenance and ('__prov_toks__', provenance, layer_tuple, 16) not in text_cache and provenance not in miss_prov_seen:
            miss_prov_seen.add(provenance)
            miss_provs.append(provenance)

    if miss_texts:
        h_list = _capture_hidden(base_model, tokenizer, miss_texts, unique_layers, reset_global=False, batch_size=32)
        for ft, fh in zip(miss_texts, h_list, strict=True):
            text_cache[(ft, layer_tuple)] = {
                l: fh[l].float().mean(dim=0).detach().to(device='cpu', dtype=slot_dtype) for l in unique_layers
            }
    if miss_provs:
        valid_provs, valid_pids = [], []
        for ptext in miss_provs:
            pids = tokenizer.encode(ptext, add_special_tokens=False)
            if not pids:
                text_cache[('__prov_toks__', ptext, layer_tuple, 16)] = None
            else:
                valid_provs.append(ptext)
                valid_pids.append(pids)
        if valid_pids:
            ph_list = _capture_hidden(base_model, tokenizer, valid_pids, unique_layers, reset_global=False, batch_size=32)
            for ptext, pids, ph in zip(valid_provs, valid_pids, ph_list, strict=True):
                pkeep = [i for i, tid in enumerate(pids) if _is_non_punct_piece(_decode_piece(tokenizer, tid))] or list(range(len(pids)))
                packed = {}
                for l in unique_layers:
                    pl = ph[l].float()[pkeep]
                    kp = min(16, pl.shape[0])
                    packed[l] = pl[torch.topk(pl.norm(dim=-1), k=kp).indices].detach().to(device='cpu', dtype=slot_dtype)
                text_cache[('__prov_toks__', ptext, layer_tuple, 16)] = packed

    for u, claim_text, subj, attr, provenance, cond_text, scope_vals, root_pred, cache_key in parsed_units:
        if slot_cache is not None and cache_key in slot_cache:
            cached = slot_cache[cache_key]
            for l in unique_layers:
                eu, pu, pou, wu = cached[l]
                per_layer_ent[l].append(eu)
                per_layer_pred[l].append(pu)
                per_layer_pred_orth[l].append(pou)
                per_layer_wide[l].append(wu)
            continue

        ids = tokenizer.encode(claim_text, add_special_tokens=False)
        if not ids:
            raise ValueError(f"{u.get('unit_id')}: 断言结论字段分词为空")
        h_map = _capture_hidden(base_model, tokenizer, [ids], unique_layers, reset_global=False)[0]
        keep = [i for i, tid in enumerate(ids) if _is_non_punct_piece(_decode_piece(tokenizer, tid))] or list(range(len(ids)))

        subj_low = subj.lower()
        subj_tok_idx = []
        if subj_low:
            for i, tid in enumerate(ids):
                piece = _decode_piece(tokenizer, tid).strip()
                if not piece or not _is_non_punct_piece(piece):
                    continue
                p_low = piece.lower()
                has_cjk = any('\u4e00' <= c <= '\u9fff' for c in p_low)
                if (has_cjk or len(p_low) >= 2) and p_low in subj_low:
                    subj_tok_idx.append(i)

        pred_claim = _strip_subject_from_claim(claim_text, subj)
        pred_h_map, pred_keep = None, []
        if pred_claim:
            if pred_claim == claim_text:
                pred_h_map, pred_keep = h_map, keep
            else:
                pred_ids = tokenizer.encode(pred_claim, add_special_tokens=False)
                if pred_ids:
                    pred_h_map = _capture_hidden(base_model, tokenizer, [pred_ids], unique_layers, reset_global=False)[0]
                    pred_keep = [
                        i for i, tid in enumerate(pred_ids) if _is_non_punct_piece(_decode_piece(tokenizer, tid))
                    ] or list(range(len(pred_ids)))

        subj_vecs = text_cache[(subj, layer_tuple)] if subj else None
        attr_vecs = text_cache[(attr, layer_tuple)] if attr else None
        cond_vecs = text_cache[(cond_text, layer_tuple)] if cond_text else None
        scope_vec_list = [text_cache[(sv, layer_tuple)] for sv in scope_vals]
        prov_toks = text_cache[('__prov_toks__', provenance, layer_tuple, 16)] if provenance else None
        root_pred_vecs = text_cache[(root_pred, layer_tuple)] if (root_pred and root_pred not in (attr, cond_text)) else None

        unit_packed = {}
        for l in unique_layers:
            hl = h_map[l].float().cpu()
            kept_h = hl[keep]
            k_top = min(int(max_content), kept_h.shape[0])
            content = kept_h[torch.topk(kept_h.norm(dim=-1), k=k_top).indices].detach()

            wide_fields = [v[l].float().unsqueeze(0) for v in (subj_vecs, attr_vecs, cond_vecs) if v is not None]
            wide_fields.extend(sv[l].float().unsqueeze(0) for sv in scope_vec_list)
            if prov_toks is not None:
                wide_fields.append(prov_toks[l].float())
            wide_u = F.normalize(torch.cat([content, *wide_fields], dim=0), dim=-1, eps=1e-6).to(dtype=slot_dtype)

            ent_parts = []
            if subj_vecs is not None:
                ent_parts.append(subj_vecs[l].float().unsqueeze(0))
            if prov_toks is not None:
                ent_parts.append(prov_toks[l].float())
            ent_parts.extend(sv[l].float().unsqueeze(0) for sv in scope_vec_list)
            if subj_tok_idx:
                sh = hl[subj_tok_idx]
                k_s = min(8, sh.shape[0])
                ent_parts.append(sh[torch.topk(sh.norm(dim=-1), k=k_s).indices].detach())
            if not ent_parts:
                ent_parts.append(content[:2])
            ent_f = F.normalize(torch.cat(ent_parts, dim=0), dim=-1, eps=1e-6)
            ent_u = ent_f.to(dtype=slot_dtype)

            pred_parts = []
            if attr_vecs is not None:
                pred_parts.append(attr_vecs[l].float().unsqueeze(0))
            if cond_vecs is not None:
                pred_parts.append(cond_vecs[l].float().unsqueeze(0))
            if root_pred_vecs is not None:
                pred_parts.append(root_pred_vecs[l].float().unsqueeze(0))
            if pred_h_map is not None and pred_keep:
                ph = pred_h_map[l].float().cpu()[pred_keep]
                k_p = min(int(max_content), ph.shape[0])
                pred_parts.append(ph[torch.topk(ph.norm(dim=-1), k=k_p).indices].detach())
            if not pred_parts:
                pred_parts.append(content)
            pred_f = F.normalize(torch.cat(pred_parts, dim=0), dim=-1, eps=1e-6)
            pred_u = pred_f.to(dtype=slot_dtype)
            pred_orth_u = _orth_project_unit(ent_f, pred_f).to(dtype=slot_dtype)

            unit_packed[l] = (ent_u, pred_u, pred_orth_u, wide_u)
            per_layer_ent[l].append(ent_u)
            per_layer_pred[l].append(pred_u)
            per_layer_pred_orth[l].append(pred_orth_u)
            per_layer_wide[l].append(wide_u)
        if slot_cache is not None:
            slot_cache[cache_key] = unit_packed

    out = {}
    n_units = len(unit_metas)
    for l in unique_layers:
        ent_s, ent_m = _pack_slot_list(per_layer_ent[l], n_units)
        pred_s, pred_m = _pack_slot_list(per_layer_pred[l], n_units)
        pred_os, _ = _pack_slot_list(per_layer_pred_orth[l], n_units)
        wide_s, wide_m = _pack_slot_list(per_layer_wide[l], n_units)
        out[l] = DualSlotTensor(
            ent_slots=ent_s, ent_mask=ent_m,
            pred_slots=pred_s, pred_mask=pred_m,
            pred_orth_slots=pred_os,
            wide_slots=wide_s, wide_mask=wide_m,
        )
    return out


def _select_query_hidden(h_map, ids, tokenizer, unique_layers, max_q):
    mq = int(max_q)
    if mq < 1:
        raise ValueError(f'max_q 必须为正整数：{max_q}')
    length = len(ids)
    if mq <= 8 or length <= mq:
        return {l: h_map[l][-mq:].float().detach() for l in unique_layers}
    tail_start = max(0, length - 4)
    tail_idx = list(range(tail_start, length))
    need = mq - len(tail_idx)
    norms = h_map[unique_layers[0]].float().norm(dim=-1).detach().cpu().tolist()
    if tokenizer is None:
        non_punct = list(range(tail_start))
        punct_rest = []
    else:
        non_punct, punct_rest = [], []
        for i in range(tail_start):
            if _is_non_punct_piece(_decode_piece(tokenizer, ids[i])):
                non_punct.append(i)
            else:
                punct_rest.append(i)
    if len(non_punct) >= need:
        picked = sorted(non_punct, key=lambda i: (-norms[i], i))[:need]
    else:
        rem = need - len(non_punct)
        picked = list(non_punct) + sorted(punct_rest, key=lambda i: (-norms[i], i))[:rem]
    chosen_idx = sorted([*picked, *tail_idx])
    out = {}
    for l in unique_layers:
        idx_t = torch.tensor(chosen_idx, dtype=torch.long, device=h_map[l].device)
        out[l] = h_map[l][idx_t].float().detach()
    return out


def extract_query_hidden(base_model, tokenizer, question_text, route_layers=(18,), max_q=8, *, reset_global=True):
    """去除对话模板后缀后单次纯底座前向抽取查询隐藏态；max_q>8 时保留末 4 词元与前部高范数非标点词元。"""
    if reset_global:
        remove_merged_lora(base_model)
    n_base = len(_base_layers(base_model))
    unique_layers = sorted({_resolve_route_layer(l, n_base) for l in route_layers})
    raw = str(question_text)
    q_clean = _CHAT_SUFFIX_RE.sub('', raw).strip() or raw.strip()
    ids = tokenizer.encode(q_clean, add_special_tokens=False)
    if not ids:
        raise ValueError('问题文本分词为空')
    h_map = _capture_hidden(base_model, tokenizer, [ids], unique_layers, reset_global=reset_global)[0]
    return _select_query_hidden(h_map, ids, tokenizer, unique_layers, max_q)


def build_neutral_anchors(base_model, tokenizer, route_layers, *, max_q=8, texts=NEUTRAL_ANCHOR_TEXTS):
    """在纯冻结底座上按中性跨领域查询计算全局锚点张量 [n_layers, A, max_q, D]。"""
    n_base = len(_base_layers(base_model))
    resolved = [_resolve_route_layer(l, n_base) for l in route_layers]
    unique_layers = sorted(set(resolved))
    per_layer = {l: [] for l in unique_layers}
    mq = int(max_q)
    for text in texts:
        qh = extract_query_hidden(base_model, tokenizer, text, route_layers=unique_layers, max_q=mq)
        for l in unique_layers:
            h = qh[l].cpu()
            if h.shape[0] < mq:
                if mq > 8:
                    pad = torch.zeros((mq - h.shape[0], h.shape[1]), dtype=h.dtype)
                else:
                    pad = h[-1:].expand(mq - h.shape[0], -1)
                h = torch.cat([h, pad], dim=0)
            per_layer[l].append(h[:mq])
    stacked = {l: torch.stack(per_layer[l], dim=0) for l in unique_layers}
    return torch.stack([stacked[l] for l in resolved], dim=0).float()


class CausalTapSlotBackend:
    def __init__(self, route_layers=(12, 18, 24), max_q=8):
        self.route_layers = tuple(route_layers)
        self.max_q = max_q

    def encode_units(self, base_model, tokenizer, unit_metas):
        if not unit_metas:
            raise ValueError('unit_metas 不能为空')
        return extract_unit_slot_tensors(base_model, tokenizer, unit_metas, route_layers=self.route_layers)

    def encode_query(self, base_model, tokenizer, question_text):
        if isinstance(question_text, str):
            return extract_query_hidden(base_model, tokenizer, question_text, route_layers=self.route_layers,
                                        max_q=self.max_q, reset_global=False)
        n_base = len(_base_layers(base_model))
        layers = sorted({_resolve_route_layer(l, n_base) for l in self.route_layers})
        hidden = _capture_hidden(base_model, tokenizer, [question_text], layers, reset_global=False)[0]
        return _select_query_hidden(hidden, question_text, tokenizer, layers, self.max_q)


class ShardedJevRouter(nn.Module):
    """分片无关规范化 Jev 路由器：支持 v1 单通道（format_version=1）与 R-v3 双通道软与门（format_version=2）。"""

    k_q_ent = 6
    k_q_pred = 3
    k_q_wide = 6

    def __init__(self, hidden_size, arch='l18', route_layers=None, rank=64, max_select=3, max_q=8, num_anchors=32,
                 *, dual_channel=False, use_gram_schmidt=True, use_anchor_zscore=False):
        super().__init__()
        if arch not in ('l18', 'mid3'):
            raise ValueError(f'未知路由器架构：{arch}')
        self.arch = arch
        self.hidden_size = int(hidden_size)
        default_layers = (18,) if arch == 'l18' else (12, 18, 24)
        self.route_layers = tuple(int(l) for l in (default_layers if route_layers is None else route_layers))
        if not self.route_layers:
            raise ValueError('route_layers 不能为空')
        if arch == 'l18' and len(self.route_layers) != 1:
            raise ValueError(f'l18 架构必须且只能指定 1 个路由层：{self.route_layers}')
        self.rank = min(int(rank), self.hidden_size)
        self.max_select = int(max_select)
        self.max_q = int(max_q)
        self.slot_backend = CausalTapSlotBackend(self.route_layers, self.max_q)
        self.num_anchors = int(num_anchors)
        self.dual_channel = bool(dual_channel)
        self.use_anchor_zscore = bool(use_anchor_zscore)

        self.downs = nn.ModuleList([nn.Linear(self.hidden_size, self.rank, bias=False) for _ in self.route_layers])
        self.ups = nn.ModuleList([nn.Linear(self.rank, self.hidden_size, bias=False) for _ in self.route_layers])
        for up in self.ups:
            nn.init.zeros_(up.weight)
        if self.dual_channel:
            self.downs_ent = nn.ModuleList([nn.Linear(self.hidden_size, self.rank, bias=False) for _ in self.route_layers])
            self.ups_ent = nn.ModuleList([nn.Linear(self.rank, self.hidden_size, bias=False) for _ in self.route_layers])
            self.downs_pred = nn.ModuleList([nn.Linear(self.hidden_size, self.rank, bias=False) for _ in self.route_layers])
            self.ups_pred = nn.ModuleList([nn.Linear(self.rank, self.hidden_size, bias=False) for _ in self.route_layers])
            for up in (*self.ups_ent, *self.ups_pred):
                nn.init.zeros_(up.weight)
            self.register_buffer('_use_gram_schmidt', torch.tensor(bool(use_gram_schmidt), dtype=torch.bool))
        if arch == 'mid3':
            self.layer_logits = nn.Parameter(torch.zeros(len(self.route_layers), dtype=torch.float32))
        else:
            self.register_buffer('layer_logits', torch.zeros(len(self.route_layers), dtype=torch.float32))
        self.register_buffer('anchors', torch.zeros(len(self.route_layers), self.num_anchors, self.max_q, self.hidden_size, dtype=torch.float32))
        if self.dual_channel:
            self.thresholds = {
                'tau_dead': 0.5, 'tau_p': 0.2,
                'tau_dead_multi': 1.2, 'tau_p_multi': 0.4,
                'tau_wide': 1.0, 'delta_comp': 2.0,
                'tau_prefilter': 0.0, 'tau_p_prefilter': -0.3, 'tau_wide_prefilter': 0.5,
                'tau_w': 0.35,
            }
        else:
            self.thresholds = {'tau_dead': 0.5, 'tau_prefilter': 0.0, 'tau_w': 0.5}

    def encode_query(self, base_model, tokenizer, question_text):
        self.slot_backend.route_layers, self.slot_backend.max_q = self.route_layers, self.max_q
        return self.slot_backend.encode_query(base_model, tokenizer, question_text)

    def route_manifest(self, manifest, q_repr, max_select, *, thresholds=None, query_text=''):
        if not isinstance(q_repr, dict) and not torch.is_tensor(q_repr):
            raise ValueError('查询张量与 Jev 路由器协议不匹配')
        return _route_jev_manifest(self, manifest, q_repr, max_select, thresholds=thresholds, query_text=query_text)

    @property
    def use_gram_schmidt(self):
        return bool(self._use_gram_schmidt.item()) if self.dual_channel else False

    @use_gram_schmidt.setter
    def use_gram_schmidt(self, value):
        if self.dual_channel:
            self._use_gram_schmidt.fill_(bool(value))

    def set_anchors(self, anchors):
        if not torch.is_tensor(anchors) or tuple(anchors.shape) != tuple(self.anchors.shape):
            raise ValueError(f'anchors 形状不匹配：期望 {tuple(self.anchors.shape)}，收到 {tuple(anchors.shape) if torch.is_tensor(anchors) else type(anchors).__name__}')
        self.anchors.copy_(anchors.detach().to(device=self.anchors.device, dtype=torch.float32))
        self.slot_backend.route_layers, self.slot_backend.max_q = self.route_layers, self.max_q

    def _project_head(self, downs, ups, pos, q_states):
        dev = downs[pos].weight.device
        q = q_states.to(device=dev, dtype=torch.float32)
        if q.dim() == 3 and q.shape[0] == 1:
            q = q[0]
        if q.dim() != 2 or q.shape[0] == 0 or q.shape[-1] != self.hidden_size:
            raise ValueError(f'q_states 形状无效：{tuple(q_states.shape)}，期望 (Q, {self.hidden_size})')
        q = q[-self.max_q:]
        return q + ups[pos](downs[pos](q))

    def project_query_layer(self, pos, q_states):
        return self._project_head(self.downs, self.ups, pos, q_states)

    @staticmethod
    def soft_and(z_ent, z_pred):
        stacked = torch.stack([-2.0 * z_ent, -2.0 * z_pred], dim=-1)
        return -0.5 * (torch.logsumexp(stacked, dim=-1) - math.log(2.0))

    @staticmethod
    def _unpack_dual_entry(entry, use_gs):
        if isinstance(entry, DualSlotTensor):
            return (
                entry.ent_slots, entry.ent_mask,
                entry.pred_orth_slots if use_gs else entry.pred_slots, entry.pred_mask,
                entry.wide_slots, entry.wide_mask,
            )
        slots, mask = entry
        return slots, mask, slots, mask, slots, mask

    @staticmethod
    def _focused_maxsim(q_proj, slots, mask, k_q=None, chunk_size=512):
        q_valid = (q_proj.abs().sum(dim=-1) > 0) if k_q is not None else None
        q_norm = F.normalize(q_proj, dim=-1, eps=1e-6)
        dev, n = q_norm.device, slots.shape[0]
        k_eff = min(int(k_q), int(q_norm.shape[-2])) if k_q is not None else None

        def _reduce(tok_max, valid_m):
            if k_eff is None:
                return tok_max.mean(dim=-1)
            if valid_m is not None:
                tok_max = tok_max.masked_fill(~valid_m, float('-inf'))
                top_v = tok_max.topk(k=k_eff, dim=-1).values
                fin = torch.isfinite(top_v)
                return top_v.masked_fill(~fin, 0.0).sum(dim=-1) / fin.sum(dim=-1).clamp_min(1)
            return tok_max.topk(k=k_eff, dim=-1).values.mean(dim=-1)

        if q_norm.dim() == 2:
            s, m = slots.to(dev, torch.float32), mask.to(dev, torch.bool)
            tok_max = torch.einsum('qd,nmd->nqm', q_norm, s).masked_fill(~m.unsqueeze(1), float('-inf')).max(dim=-1).values
            vm = q_valid.unsqueeze(0) if (q_valid is not None and not bool(q_valid.all()) and bool(q_valid.any())) else None
            return _reduce(tok_max, vm)
        vm_3d = None
        if q_valid is not None and not bool(q_valid.all()):
            eff_v = torch.where(q_valid.any(dim=-1, keepdim=True), q_valid, torch.ones_like(q_valid))
            vm_3d = eff_v.unsqueeze(1)
        chunks = []
        for start in range(0, n, chunk_size):
            s = slots[start:start + chunk_size].to(dev, torch.float32)
            m = mask[start:start + chunk_size].to(dev, torch.bool)
            tok_max = torch.einsum('aqd,nmd->anqm', q_norm, s).masked_fill(~m.unsqueeze(0).unsqueeze(2), float('-inf')).max(dim=-1).values
            chunks.append(_reduce(tok_max, vm_3d))
        return torch.cat(chunks, dim=1) if len(chunks) > 1 else chunks[0]

    @classmethod
    def _maxsim_chunked(cls, q_proj, slots, mask, chunk_size=512):
        return cls._focused_maxsim(q_proj, slots, mask, k_q=None, chunk_size=chunk_size)

    def raw_scores(self, q_hidden, slot_tensors):
        weights = F.softmax(self.layer_logits.float(), dim=0)
        total = None
        for pos, layer_idx in enumerate(self.route_layers):
            q_l = q_hidden[layer_idx] if isinstance(q_hidden, dict) else q_hidden
            slots, mask = slot_tensors[layer_idx]
            q_proj = self.project_query_layer(pos, q_l)
            sc = self._maxsim_chunked(q_proj, slots, mask)
            total = weights[pos] * sc if total is None else total + weights[pos] * sc
        return total

    def dual_raw_scores(self, q_hidden, slot_tensors):
        if not self.dual_channel:
            raw = self.raw_scores(q_hidden, slot_tensors)
            return raw, raw, raw
        weights = F.softmax(self.layer_logits.float(), dim=0)
        use_gs = self.use_gram_schmidt
        ent_tot = pred_tot = wide_tot = None
        for pos, layer_idx in enumerate(self.route_layers):
            q_l = q_hidden[layer_idx] if isinstance(q_hidden, dict) else q_hidden
            es, em, ps, pm, ws, wm = self._unpack_dual_entry(slot_tensors[layer_idx], use_gs)
            se = self._focused_maxsim(self._project_head(self.downs_ent, self.ups_ent, pos, q_l), es, em, self.k_q_ent)
            sp = self._focused_maxsim(self._project_head(self.downs_pred, self.ups_pred, pos, q_l), ps, pm, self.k_q_pred)
            sw = self._focused_maxsim(self._project_head(self.downs, self.ups, pos, q_l), ws, wm, self.k_q_wide)
            w = weights[pos]
            ent_tot = w * se if ent_tot is None else ent_tot + w * se
            pred_tot = w * sp if pred_tot is None else pred_tot + w * sp
            wide_tot = w * sw if wide_tot is None else wide_tot + w * sw
        return ent_tot, pred_tot, wide_tot

    def dual_calibrated_scores(self, q_hidden, slot_tensors):
        if not self.dual_channel:
            z = self.calibrated_scores(q_hidden, slot_tensors)
            return z, z, z
        raw_ent, raw_pred, raw_wide = self.dual_raw_scores(q_hidden, slot_tensors)
        if float(self.anchors.abs().max().item()) == 0.0:
            return self.soft_and(raw_ent, raw_pred), raw_pred, raw_wide
        with torch.no_grad():
            weights = F.softmax(self.layer_logits.float(), dim=0)
            use_gs = self.use_gram_schmidt
            anc_e = anc_p = anc_w = q_anc_sim = None
            for pos, layer_idx in enumerate(self.route_layers):
                dev = self.downs[pos].weight.device
                anc = self.anchors[pos].to(device=dev, dtype=torch.float32)
                q_l = q_hidden[layer_idx] if isinstance(q_hidden, dict) else q_hidden
                q_l = q_l.to(device=dev, dtype=torch.float32)
                if q_l.dim() == 3 and q_l.shape[0] == 1:
                    q_l = q_l[0]
                q_mean = F.normalize(q_l.sum(dim=-2) / (q_l.norm(dim=-1) > 0).sum().clamp_min(1), dim=-1, eps=1e-6)
                anc_mean = F.normalize(anc.sum(dim=-2) / (anc.norm(dim=-1) > 0).sum(dim=-1, keepdim=True).clamp_min(1), dim=-1, eps=1e-6)
                sim_l = anc_mean @ q_mean
                es, em, ps, pm, ws, wm = self._unpack_dual_entry(slot_tensors[layer_idx], use_gs)
                ae = self._focused_maxsim(anc + self.ups_ent[pos](self.downs_ent[pos](anc)), es, em, self.k_q_ent)
                ap = self._focused_maxsim(anc + self.ups_pred[pos](self.downs_pred[pos](anc)), ps, pm, self.k_q_pred)
                aw = self._focused_maxsim(anc + self.ups[pos](self.downs[pos](anc)), ws, wm, self.k_q_wide)
                w = weights[pos]
                anc_e = w * ae if anc_e is None else anc_e + w * ae
                anc_p = w * ap if anc_p is None else anc_p + w * ap
                anc_w = w * aw if anc_w is None else anc_w + w * aw
                q_anc_sim = w * sim_l if q_anc_sim is None else q_anc_sim + w * sim_l
            k_half = max(1, anc_e.shape[0] // 2)
            q_idx = q_anc_sim.topk(k=k_half, dim=0).indices
            mu_e = anc_e[q_idx].mean(dim=0)
            mu_p = anc_p[q_idx].mean(dim=0)
            mu_w = anc_w[q_idx].mean(dim=0)
            if self.use_anchor_zscore and k_half >= 2:
                sig_e = anc_e[q_idx].std(dim=0, unbiased=False).clamp_min(0.02)
                sig_p = anc_p[q_idx].std(dim=0, unbiased=False).clamp_min(0.02)
                sig_w = anc_w[q_idx].std(dim=0, unbiased=False).clamp_min(0.02)
        if self.use_anchor_zscore and k_half >= 2:
            z_ent = (raw_ent - mu_e) / sig_e
            z_pred = (raw_pred - mu_p) / sig_p
            z_wide = (raw_wide - mu_w) / sig_w
            return self.soft_and(z_ent, z_pred), z_pred, z_wide
        z_ent = 10.0 * (raw_ent - mu_e)
        z_pred = 10.0 * (raw_pred - mu_p)
        z_wide = 10.0 * (raw_wide - mu_w)
        return self.soft_and(z_ent, z_pred), z_pred, z_wide

    def cov_profile(self, q_hidden, slot_tensors):
        """基于 wide_slots 计算逐查询词元最大相似度覆盖剖面 Tensor[N, Q]。"""
        weights = F.softmax(self.layer_logits.float(), dim=0)
        total = None
        for pos, layer_idx in enumerate(self.route_layers):
            q_l = q_hidden[layer_idx] if isinstance(q_hidden, dict) else q_hidden
            q_norm = F.normalize(self.project_query_layer(pos, q_l), dim=-1, eps=1e-6)
            slots, mask = slot_tensors[layer_idx]
            s = slots.to(device=q_norm.device, dtype=torch.float32)
            m = mask.to(device=q_norm.device, dtype=torch.bool)
            dots = torch.einsum('qd,nmd->nqm', q_norm, s).masked_fill(~m.unsqueeze(1), float('-inf'))
            l_cov = dots.max(dim=-1).values
            total = weights[pos] * l_cov if total is None else total + weights[pos] * l_cov
        return total

    def calibrated_scores(self, q_hidden, slot_tensors):
        if self.dual_channel:
            return self.dual_calibrated_scores(q_hidden, slot_tensors)[0]
        raw = self.raw_scores(q_hidden, slot_tensors)
        if float(self.anchors.abs().max().item()) == 0.0:
            return raw
        with torch.no_grad():
            weights = F.softmax(self.layer_logits.float(), dim=0)
            anc_total = None
            for pos, layer_idx in enumerate(self.route_layers):
                dev = self.downs[pos].weight.device
                anc = self.anchors[pos].to(device=dev, dtype=torch.float32)
                anc_proj = anc + self.ups[pos](self.downs[pos](anc))
                slots, mask = slot_tensors[layer_idx]
                asc = self._maxsim_chunked(anc_proj, slots, mask)
                anc_total = weights[pos] * asc if anc_total is None else anc_total + weights[pos] * asc
            k_half = max(1, anc_total.shape[0] // 2)
            mu_same = anc_total.topk(k=k_half, dim=0).values.mean(dim=0)
        return 10.0 * (raw - mu_same)


def effective_scope_weight(unit_meta, query_text=''):
    """RPMB-Spec 匹配作用域权重唯一计算权威：有显式词面匹配取 max(scopes[s])，否则严格读 max_scope_weight（标定与路由共用）。"""
    q_norm = _norm_space(query_text) if query_text else ''
    if q_norm:
        hit_w = [
            float(w) for sc, w in unit_meta['scopes'].items()
            if (val := sc.split(':', 1)[-1].strip()) and val in q_norm
        ]
        if hit_w:
            return float(max(hit_w))
    return float(unit_meta['max_scope_weight'])


def resolve_request_zone(indices, unit_metas, omega_view, tau_w=0.35, query_text='') -> tuple[int, int, float]:
    if not indices:
        return 0, 0, 0.0
    indices = tuple(map(int, indices))
    if any(not 0 <= i < len(unit_metas) for i in indices):
        raise IndexError('认知状态单元索引越界')
    metas = [unit_metas[i] for i in indices]
    if any(sum(bool(omega_view.valid_mask[p]) for p in omega_view.conflict_peers.get(i, ())) >= 2
           for i in indices):
        return 3, 3, float(max(u['max_scope_weight'] for u in metas))
    weights = [effective_scope_weight(u, query_text) for u in metas]
    cautious = [bool(u['uncertain'] or u['condition_type'] in ('必要', '都不是') or w < float(tau_w))
                for u, w in zip(metas, weights, strict=True)]
    zone = 2 if any(cautious) else 1
    ep_zone = (2 if zone == 2 and all(
        d2l_run.is_epistemic_hedged_unit({**u, 'max_scope_weight': w}, tau_w)
        for u, w in zip(metas, weights, strict=True)
    ) else 1)
    return zone, ep_zone, min(weights)


def _follow_superseded(old_idx, omega_view):
    cur = old_idx
    seen = {cur}
    while cur in omega_view.superseded_by:
        nxt = omega_view.superseded_by[cur]
        if nxt in seen:
            break
        seen.add(nxt)
        cur = nxt
    return cur


def route_sharded(manifest, router, q_repr, max_select=None, *, thresholds=None, query_text=''):
    ms = getattr(router, 'max_select', 3) if max_select is None else int(max_select)
    return router.route_manifest(manifest, q_repr, ms, thresholds=thresholds, query_text=query_text)


NEURAL_WEIGHTS = (0.35, 0.30, 0.35)


def _neural_view(q, tok, mask, sp_idx, sp_val, lexical_only, same_lang=True, *, focal_view=False):
    length = q.tok.shape[-2]
    matches = (q.sp_idx[..., :, None] == sp_idx) & (q.sp_idx[..., :, None] >= 0)
    at_query = (matches * sp_val).amax(dim=-1)
    q_valid = (q.sp_idx >= 0) & (q.sp_val > 0)
    q_dup = ((q.sp_idx[..., :, None] == q.sp_idx[..., None, :]) & q_valid[..., None, :]).tril(diagonal=-1).any(dim=-1)
    q_sp_val = q.sp_val.masked_fill(~q_valid | q_dup, 0)
    sparse = ((at_query * q_sp_val).sum(dim=-1) / (sp_val.norm() * q_sp_val.norm(dim=-1)).clamp_min(1e-8)).clamp(0, 1)
    uni_cov = (at_query[..., :length] / sp_val.amax().clamp_min(1e-6)).clamp(0, 1)
    if q.sp_idx.shape[-1] >= 5 * length and length >= 2:
        l_hit = (at_query[..., length:2 * length] > 0).float()
        r_hit = (at_query[..., 2 * length:3 * length] > 0).float()
        t_hit = (at_query[..., 3 * length:4 * length] > 0).float()
        denom = uni_cov.new_full((length,), 2.0)
        denom[0] = denom[-1] = 1.0
        bg_hit = (l_hit + r_hit) / denom
        pos_idx = torch.arange(length, device=uni_cov.device)
        ctx_hit = torch.where((pos_idx > 0) & (pos_idx < length - 1), 0.55 * bg_hit + 0.45 * t_hit, bg_hit)
        num_mask = q.sp_idx[..., 4 * length:5 * length] == -2
        num_lex = (uni_cov > 0).float() * (0.25 + 0.75 * ctx_hit)
        lex_cov = (0.60 * uni_cov + 0.40 * ctx_hit) if q.lang_zh_ratio > 0.1 else uni_cov
        lex_cov = torch.where(num_mask, num_lex, lex_cov)
    else:
        num_mask = None
        lex_cov = uni_cov
    if lexical_only:
        coverage = lex_cov
    else:
        alignment = (q.tok @ tok.T).clamp(0, 1).masked_fill(~mask, 0)
        if not focal_view and length > 1:
            valid = q.mask & (q.salience > 0)
            # The column winner has zero penalty even when included in the maximum.
            rival = alignment.masked_fill(~valid.unsqueeze(-1), 0).amax(dim=-2, keepdim=True)
            rival = rival.masked_fill(valid.sum(-1)[..., None, None] < 2, 0)
            alignment = alignment * (1 - (rival - alignment).clamp_min(0))
        dots = alignment.amax(dim=-1)
        if same_lang:
            coverage = (0.65 * dots + 0.35 * lex_cov).clamp(0, 1)
        else:
            coverage = (dots + 0.25 * lex_cov).clamp(0, 1)
        if same_lang and num_mask is not None:
            coverage = torch.where(num_mask, lex_cov, coverage)
        if not same_lang:
            sparse = (q.salience * coverage).sum(dim=-1)
    return sparse, coverage.masked_fill(~q.mask, 0)


def score_neural_slot_pair(q, dense, tok, mask, sp_idx, sp_val, ftok, fmask, fsp_idx, fsp_val, anc_mu,
                           *, lexical_only: bool, same_lang: bool, languages):
    sparse, full = _neural_view(q, tok, mask, sp_idx, sp_val, lexical_only, same_lang)
    _, focal = _neural_view(q, ftok, fmask, fsp_idx, fsp_val, lexical_only, same_lang, focal_view=True)
    dense_score = sparse.new_zeros(()) if lexical_only else torch.dot(q.dense, dense)
    components = torch.stack((dense_score, sparse, torch.dot(q.salience, full), torch.dot(anc_mu, languages)))
    return components, torch.maximum(full, focal), focal


NeuralGateStats = NamedTuple('NeuralGateStats', [
    ('is_conflict_zone3', bool), ('max_score', float), ('u_full', float),
    ('has_focus', bool), ('u_focal', float), ('non_peer_margin', float), ('focal_margin', float),
])


class NeuralShardedRouter(nn.Module):
    format_version = 3
    U1_SOFTAND_BETA = 3.5  # Calibration caches anchors before sweeping gate betas.
    STANDOUT_SCORE_FLOOR = 0.36
    STANDOUT_FOCAL_RELAX = 0.14
    STANDOUT_FOCAL_FLOOR = 0.42

    def __init__(self, slot_backend, max_select=8, merge_mode=None, lexical_only=False,
                 weights=NEURAL_WEIGHTS, beta=3.5, thresholds=None, beta_focal: float | None = 2.0):
        super().__init__()
        self.slot_backend = slot_backend
        self.max_select = int(max_select)
        if self.max_select < 1 or (merge_mode is not None and merge_mode not in MERGE_MODES):
            raise ValueError('无效的 max_select 或合并模式')
        if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(float(beta)) or float(beta) <= 0.0:
            raise ValueError('beta 必须为有限正数')
        self._explicit_merge_mode = merge_mode
        self.merge_mode = merge_mode or 'sum'
        self.lexical_only = lexical_only
        self.weights = tuple(weights)
        self.beta = float(beta)
        if beta_focal is not None and (isinstance(beta_focal, bool) or not isinstance(beta_focal, (int, float))
                                       or not math.isfinite(beta_focal) or beta_focal <= 0):
            raise ValueError('beta_focal 必须为有限正数')
        self.beta_focal = None if beta_focal is None else float(beta_focal)
        self.thresholds = dict(tau_ret=0.25, tau_full=0.46, tau_focal=0.56, delta_subj=0.15,
                               delta_gain=0.04, tau_add=0.18, tau_w=0.35,
                               uncov_ceil=0.48, tau_focal_add=0.45,
                               delta_standout=0.12, delta_focal_standout=0.08, delta_peer=0.085,
                               tau_umb_car=0.45, delta_peer_focal=0.08)
        self.thresholds.update(thresholds or {})

    def encode_query(self, base_model, tokenizer, question_text):
        if self.slot_backend is None:
            raise ValueError('路由器未绑定编码后端')
        return self.slot_backend.encode_query(base_model, tokenizer, question_text)

    @torch.no_grad()
    def score_manifest(self, manifest, q):
        from slot.router_bge import NeuralSlotPack, QuerySlotPack

        slots = manifest.compiled_bank.slot_tensors
        if not isinstance(slots, NeuralSlotPack) or not isinstance(q, QuerySlotPack):
            raise ValueError('槽张量与神经路由器协议不匹配')
        q = QuerySlotPack(*(t.to(slots.dense_full.device) for t in q[:-1]), q.lang_zh_ratio)
        components, full, focal = ([None] * len(manifest.unit_metas) for _ in range(3))
        # Fixed per-unit reductions keep the arithmetic independent of shard size.
        languages = slots.anc_mu.new_tensor([q.lang_zh_ratio, 1 - q.lang_zh_ratio])
        q_zh = q.lang_zh_ratio > 0.1
        for shard in manifest.shards:
            for i in shard:
                same_lang = (any('\u4e00' <= ch <= '\u9fff' for ch in manifest.unit_metas[i]['claim_text']) == q_zh)
                components[i], full[i], focal[i] = score_neural_slot_pair(
                    q, *(t[i] for t in slots), lexical_only=self.lexical_only, same_lang=same_lang, languages=languages)
        if not components:
            empty = q.tok.new_empty((0, q.tok.shape[0])).cpu()
            return q.tok.new_empty((0, 4)).cpu(), empty, empty
        return tuple(torch.stack(rows).cpu() for rows in (components, full, focal))

    def route_manifest(self, manifest, q_pack, max_select=None, *, thresholds=None, query_text=''):
        scored = self.score_manifest(manifest, q_pack)
        return self.reduce_manifest(manifest, q_pack.salience.cpu(), scored, self.max_select if max_select is None else max_select,
                                    thresholds=thresholds, query_text=query_text)

    @staticmethod
    def _utility_full(cov, prob, beta):
        return -(prob * (-beta * cov).exp()).sum(dim=-1).clamp_min(1e-8).log() / beta

    @classmethod
    def _utility_focal_batch(cls, covs, prob, beta_focal):
        if beta_focal is None:
            return 0.5 * (covs * prob).sum(dim=-1) + 0.5 * covs.amax(dim=-1)
        softmin = cls._utility_full(covs, prob, beta_focal)
        return 0.65 * softmin + 0.35 * covs.amax(dim=-1)

    @classmethod
    def _gate_stats(cls, core, beta, beta_focal) -> NeuralGateStats:
        if core is None:
            return NeuralGateStats(False, float('-inf'), -9.0, False, -9.0, 0.0, 0.0)
        (is_z3, max_score, c_full, prob, has_focus,
         pf_norm, chosen_covs, u1_cov, non_peer_covs, non_peer_margin) = core
        u_full = float(cls._utility_full(c_full, prob, beta))
        u_focal, focal_margin = 9.0, 0.0
        if has_focus:
            u_focal = float(cls._utility_focal_batch(chosen_covs, pf_norm, beta_focal).max().item())
            if non_peer_covs is not None:
                u1_val = float(cls._utility_focal_batch(u1_cov, pf_norm, beta_focal).item())
                np_max = float(cls._utility_focal_batch(non_peer_covs, pf_norm, beta_focal).max().item())
                focal_margin = u1_val - np_max
        return NeuralGateStats(is_z3, max_score, u_full, has_focus, u_focal, non_peer_margin, focal_margin)

    @torch.no_grad()
    def _select_route_core(self, manifest, p, scored, ms, th, query_text=''):
        components, full, focal = scored
        weights = (0., 1., 0., 0.) if self.lexical_only else (*self.weights, -0.25)
        scores = (components * components.new_tensor(weights)).sum(dim=-1).tolist()
        meta, omega = manifest.unit_metas, manifest.omega_view
        ids = [u['unit_id'] for u in meta]
        valid = omega.valid_mask
        tau_ret, tau_add = th['tau_ret'], th['tau_add']
        tau_pre = min(tau_ret, tau_add) - 0.05
        salient = sorted((t for t, w in enumerate(p.tolist()) if w > 0), key=lambda t: (-p[t].item(), t))[:8]
        token_scores = full[:, salient].T.tolist()

        def pool(indices):
            ordered = sorted(indices, key=lambda i: (-scores[i], ids[i]))
            return (set(ordered[:8]) | {i for i in ordered if scores[i] > tau_pre}
                    | {min(ordered, key=lambda i: (-row[i], ids[i])) for row in token_scores}) if ordered else set()

        emitted, promoted = set(), {}
        for shard in manifest.shards:
            emitted.update(pool(i for i in shard if valid[i]))
            for i in shard:
                if not valid[i] and i in omega.superseded_by and scores[i] > tau_ret:
                    j = _follow_superseded(i, omega)
                    if valid[j]:
                        promoted[j] = max(promoted.get(j, scores[j]), scores[i])
        canon = pool(emitted) | promoted.keys()
        for i, score in promoted.items():
            scores[i] = max(scores[i], score)
        ordered = sorted(canon, key=lambda i: (-scores[i], ids[i]))
        top_scores = [[ids[i], scores[i]] for i in ordered[:8]]
        if not ordered:
            return RouteDecision([], 0, 0., False, top_scores, float('-inf')), None

        rewards = (p * ((full - 0.40) / 0.60).clamp(0.0, 1.0)).sum(dim=-1).tolist()
        legacy = 'tau_full_focused' not in th and 'tau_full_carrier' not in th and self.beta_focal is None
        if legacy:
            u1 = min(ordered, key=lambda i: (-rewards[i] - 0.5 * scores[i], ids[i]))
        else:
            soft = self._utility_full(full, p, self.U1_SOFTAND_BETA).tolist()
            u1 = min(ordered, key=lambda i: (-(0.75 * soft[i] + 0.25 * rewards[i] + 0.30 * scores[i]), ids[i]))
        anchor_z = scores[u1]
        peers = sorted((i for i in omega.conflict_peers.get(u1, ()) if valid[i]),
                       key=lambda i: (-scores[i], ids[i]))
        if resolve_request_zone([u1], meta, omega, th['tau_w'], query_text)[0] == 3:
            chosen = peers[:ms]
            zone, _, weight = resolve_request_zone(chosen, meta, omega, th['tau_w'], query_text)
            cand = RouteDecision([ids[i] for i in chosen], zone, weight, len(peers) > ms, top_scores, anchor_z)
            return cand, (True, anchor_z, full[u1], p, False, None, None, None, None, 0.0)

        u1_pop = str(meta[u1].get('population') or '').strip()
        u1_prov_peers = set(omega.provenance_peers.get(u1, ()))
        chosen_greedy = [u1]
        d_subj = float(th['delta_subj'])
        carrier_u1 = (p > 0) & (full[u1] - focal[u1] > d_subj)
        covered = full[u1] if legacy else torch.where(carrier_u1, full[u1], focal[u1])
        carrier_prob = p[carrier_u1]
        carrier_mass = float(carrier_prob.sum())
        has_car_u1 = carrier_mass >= 0.08
        u1_car = float((carrier_prob * full[u1][carrier_u1]).sum() / carrier_prob.sum()) if has_car_u1 else 0.0
        remaining = sorted((i for i in ordered if i != u1 and scores[i] > tau_add), key=ids.__getitem__)
        over_budget = False
        uncov_ceil, tau_focal_add = float(th['uncov_ceil']), float(th['tau_focal_add'])
        while remaining:
            unresolved = covered < uncov_ceil
            uncov_mask = unresolved if legacy else unresolved | ((p > 0) & ~carrier_u1)
            if not bool(uncov_mask.any()):
                break
            base_cov = ((covered - 0.40) / 0.60).clamp(0.0, 1.0)
            best_gain, best = float(th['delta_gain']), None
            for r in remaining:
                # Require a distinct focal improvement to reopen a partially covered attribute.
                useful = (p > 0) & uncov_mask & (unresolved | (focal[r] > covered + d_subj))
                max_uncov_focal = float(focal[r].masked_fill(~useful, 0).max())
                new_car_r = (p > 0) & unresolved & (~carrier_u1) & (full[r] - focal[r] > d_subj)
                has_new_car = (not legacy) and float(p[new_car_r].sum()) >= 0.08 and float(full[r][new_car_r].max()) > 0.75
                if not has_new_car and max_uncov_focal <= tau_focal_add:
                    continue
                if has_car_u1:
                    carrier_r = (p > 0) & (~carrier_u1) & (full[r] - focal[r] > d_subj)
                    same_pop_diff_prov = (
                        not legacy and bool(u1_pop)
                        and str(meta[r].get('population') or '').strip() == u1_pop
                        and r not in u1_prov_peers
                        and max_uncov_focal > max(tau_focal_add, 0.52)
                    )
                    if (not same_pop_diff_prov
                            and float(p[carrier_r].sum()) < 0.08
                            and float((carrier_prob * full[r][carrier_u1]).sum() / carrier_mass) < u1_car - 0.15):
                        continue
                evidence = full[r] if legacy else focal[r]
                if has_new_car:
                    evidence = torch.where(new_car_r, full[r], evidence)
                inc = ((torch.maximum(evidence, covered) - 0.40) / 0.60).clamp(0.0, 1.0) - base_cov
                gain = float((p * useful * inc).sum())
                if gain > best_gain:
                    best_gain, best = gain, r
                    best_cov = evidence
            if best is None:
                break
            if len(chosen_greedy) == ms:
                over_budget = True
                break
            chosen_greedy.append(best)
            remaining.remove(best)
            covered = torch.maximum(covered, best_cov)

        chosen = list(chosen_greedy)
        if not legacy:
            for u in chosen_greedy:
                conflict = sorted((i for i in omega.conflict_peers.get(u, ()) if valid[i] and i not in chosen),
                                  key=lambda i: (-scores[i], ids[i]))
                room = ms - len(chosen)
                chosen.extend(conflict[:room])
                over_budget |= len(conflict) > room
        greedy_focus = (p > 0) & (full[chosen_greedy].amax(dim=0) - focal[chosen_greedy].amax(dim=0) <= d_subj)
        fg_p = p[greedy_focus]
        fg_mass = float(fg_p.sum())
        pf_g = (fg_p / fg_mass) if fg_mass > 0.0 else None
        restrict_peers = legacy or fg_mass >= 0.25
        delta_peer = float(th['delta_peer'])
        tau_umb_car = float(th.get('tau_umb_car', 0.45))
        delta_peer_focal = float(th.get('delta_peer_focal', 0.08))
        any_umbrella = False
        for u in chosen_greedy:
            carrier_u = (p > 0) & (full[u] - focal[u] > d_subj)
            car_mass_u = float(p[carrier_u].sum())
            if u in omega.provenance_peers and car_mass_u >= 0.08:
                peers_u = [i for i in omega.provenance_peers[u] if valid[i] and i != u]
                umbrella_u = False
                if not legacy and peers_u and car_mass_u >= tau_umb_car:
                    u_car_mean = float((p[carrier_u] * full[u][carrier_u]).sum() / p[carrier_u].sum())
                    p_pos_min = float(full[u][p > 0].min()) if bool((p > 0).any()) else 0.0
                    if u_car_mean >= 0.72 and p_pos_min >= 0.22:
                        if pf_g is None:
                            umbrella_u = True
                        else:
                            cmp_peers = [i for i in peers_u if i not in chosen_greedy] or peers_u
                            u_foc = float((pf_g * focal[u][greedy_focus]).sum())
                            peer_foc = float((focal[cmp_peers][:, greedy_focus] * pf_g).sum(dim=-1).max().item())
                            umbrella_u = (u_foc >= 0.52 or (fg_mass <= 0.34 and u_foc >= 0.38)) and (u_foc - peer_foc) <= delta_peer_focal
                any_umbrella |= umbrella_u
                peers = (i for i in peers_u
                         if i not in chosen and (not restrict_peers or umbrella_u or scores[i] >= scores[u] - delta_peer))
                for peer in sorted(peers, key=ids.__getitem__):
                    if len(chosen) == ms:
                        over_budget = True
                        break
                    chosen.append(peer)
        if top_scores[0][0] != ids[u1]:
            top_scores = [[ids[u1], anchor_z], *[x for x in top_scores if x[0] != ids[u1]]][:8]

        # Greedy additions contribute the evidence that earned their selection.
        direct = [u1, *chosen[len(chosen_greedy):]]
        c_full = torch.maximum(covered, full[direct].amax(dim=0))
        focus = (p > 0) & (c_full - focal[chosen].amax(dim=0) <= d_subj) if legacy else greedy_focus
        p_focus = p[focus]
        has_focus = float(p_focus.sum()) >= 0.25
        peer_set = {u1, *omega.provenance_peers.get(u1, ()), *omega.conflict_peers.get(u1, ())}
        non_peers = [
            j for j in range(len(scores))
            if valid[j] and j not in peer_set
            and not (u1_pop and str(meta[j].get('population') or '').strip() == u1_pop)
        ]
        non_peer_margin = (anchor_z - max(scores[j] for j in non_peers)) if non_peers else 0.0
        sib_non_peers = ([j for j in range(len(scores)) if valid[j] and j not in peer_set]
                         if (not legacy and not has_car_u1 and u1_pop and not non_peers) else [])
        deictic_single_pop = (
            bool(sib_non_peers) and anchor_z > max(tau_ret, self.STANDOUT_SCORE_FLOOR)
            and (anchor_z - max(scores[j] for j in sib_non_peers)) >= 0.14
            and bool((p > 0).any()) and float(focal[u1][p > 0].max()) >= 0.56
        )
        if deictic_single_pop:
            c_full = torch.where((p > 0) & (c_full < 0.52), c_full.clamp_min(0.56), c_full)
        pf_norm = chosen_covs = u1_cov = non_peer_covs = None
        if has_focus:
            pf_norm = p_focus / p_focus.sum()
            greedy_focal = focal[chosen_greedy].amax(dim=0)
            if any_umbrella:
                greedy_focal = greedy_focal.clamp_min(0.62)
            elif deictic_single_pop:
                greedy_focal = torch.where((p > 0) & (greedy_focal < 0.48), greedy_focal.clamp_min(0.50), greedy_focal)
            chosen_covs = torch.cat((greedy_focal[focus].unsqueeze(0), focal[chosen][:, focus]), dim=0)
            u1_cov = focal[u1][focus].unsqueeze(0)
            if non_peers:
                non_peer_covs = focal[non_peers][:, focus]
        zone, _, weight = resolve_request_zone(chosen, meta, omega, th['tau_w'], query_text)
        cand = RouteDecision([ids[i] for i in chosen], zone, weight, over_budget, top_scores, anchor_z)
        core = (zone == 3, max(scores[i] for i in chosen), c_full, p, has_focus,
                pf_norm, chosen_covs, u1_cov, non_peer_covs, non_peer_margin)
        return cand, core

    @torch.no_grad()
    def select_candidates(self, manifest, p, scored, max_select, *, thresholds=None,
                          query_text='') -> tuple[RouteDecision, NeuralGateStats]:
        ms = int(max_select)
        if ms < 1:
            raise ValueError('max_select 必须为正整数')
        th = self.thresholds if thresholds is None else {**self.thresholds, **thresholds}
        cand, core = self._select_route_core(manifest, p, scored, ms, th, query_text)
        return cand, self._gate_stats(core, self.beta, self.beta_focal)

    def _is_standout(self, stats, th):
        return (stats.non_peer_margin >= float(th['delta_standout'])
                and stats.max_score > max(float(th['tau_ret']), self.STANDOUT_SCORE_FLOOR)
                and (not stats.has_focus or stats.focal_margin >= float(th['delta_focal_standout'])))

    def focal_block_threshold(self, stats, thresholds=None) -> float:
        if not stats.has_focus or stats.is_conflict_zone3:
            return -9.0
        th = self.thresholds if thresholds is None else {**self.thresholds, **thresholds}
        if self._is_standout(stats, th):
            if stats.u_focal <= self.STANDOUT_FOCAL_FLOOR:
                return 0.0
            blk = stats.u_focal + self.STANDOUT_FOCAL_RELAX
            return math.nextafter(blk, math.inf) if blk - self.STANDOUT_FOCAL_RELAX < stats.u_focal else blk
        return stats.u_focal

    @classmethod
    def gate_passed(cls, cand_nonempty, focused, max_score, u_full, u_focal,
                    is_standout, tr, tf_focus, tf_carrier, tfc) -> bool:
        if not cand_nonempty or max_score <= tr:
            return False
        if not focused:
            return u_full > tf_carrier
        if is_standout:
            tfc = max(cls.STANDOUT_FOCAL_FLOOR, tfc - cls.STANDOUT_FOCAL_RELAX)
        return u_full > tf_focus and u_focal > tfc

    def apply_gate(self, cand_decision, stats, thresholds=None) -> RouteDecision:
        th = self.thresholds if thresholds is None else {**self.thresholds, **thresholds}
        tr, tf, tfc = (float(th[key]) for key in ('tau_ret', 'tau_full', 'tau_focal'))
        focused = stats.has_focus and not stats.is_conflict_zone3
        tf_focus = float(th.get('tau_full_focused', tf))
        tf_carrier = float(th.get('tau_full_carrier', tf))
        is_standout = focused and self._is_standout(stats, th)
        if self.gate_passed(bool(cand_decision.selected_ids), focused, stats.max_score, stats.u_full, stats.u_focal,
                            is_standout, tr, tf_focus, tf_carrier, tfc):
            return cand_decision
        return RouteDecision([], 0, 0., False, cand_decision.scores, cand_decision.anchor_z)

    def reduce_manifest(self, manifest, p, scored, max_select, *, thresholds=None, query_text=''):
        cand, stats = self.select_candidates(manifest, p, scored, max_select, thresholds=thresholds, query_text=query_text)
        return self.apply_gate(cand, stats, thresholds)


def _route_jev_manifest(router, manifest, q_hidden, max_select, *, thresholds=None, query_text=''):
    """分片 MapReduce 规范化选读与权重四态分级（Zone 0/1/2/3），支持 v1 单通道与 R-v3 双通道两级互补，保证 1/10/100 片零偏差。"""
    ms = int(max_select)
    if ms < 1:
        raise ValueError(f'max_select 必须为正整数：{max_select}')
    unit_metas, omega_view = manifest.unit_metas, manifest.omega_view
    slot_tensors, valid_mask = manifest.compiled_bank.slot_tensors, omega_view.valid_mask
    if not isinstance(slot_tensors, dict):
        raise ValueError('槽张量与 Jev 路由器协议不匹配')
    is_dual = bool(getattr(router, 'dual_channel', False))
    th = thresholds or getattr(router, 'thresholds', None) or {'tau_dead': 0.5, 'tau_prefilter': -1.0, 'tau_w': 0.5}
    tau_dead, tau_w = float(th['tau_dead']), float(th.get('tau_w', 0.5))
    tau_p = float(th.get('tau_p', 0.0))
    tau_dead_multi = float(th.get('tau_dead_multi', tau_dead))
    tau_p_multi = float(th.get('tau_p_multi', tau_p))
    tau_wide = float(th.get('tau_wide', tau_dead))
    delta_comp = float(th.get('delta_comp', 2.0))
    tau_prefilter = min(tau_dead, tau_dead_multi if is_dual else tau_dead, float(th.get('tau_prefilter', tau_dead - 0.5)))
    tau_p_prefilter = min(tau_p, tau_p_multi, float(th.get('tau_p_prefilter', min(tau_p, tau_p_multi) - 0.5)))
    tau_wide_prefilter = min(tau_wide, float(th.get('tau_wide_prefilter', tau_wide - 0.5)))

    def _eval_scores(idx_list):
        t_idx = torch.tensor(idx_list, dtype=torch.long)
        sl = {l: _slice_slot_entry(entry, t_idx) for l, entry in slot_tensors.items()}
        if is_dual:
            za, zp, zw = router.dual_calibrated_scores(q_hidden, sl)
            return [(float(a), float(p), float(w)) for a, p, w in zip(za.detach().cpu().tolist(), zp.detach().cpu().tolist(), zw.detach().cpu().tolist(), strict=True)]
        return [(float(v), float(v), float(v)) for v in router.calibrated_scores(q_hidden, sl).detach().cpu().tolist()]

    def _prefilter_ok(sc):
        return ((sc[0] > tau_prefilter and sc[1] > tau_p_prefilter) or sc[2] > tau_wide_prefilter) if is_dual else (sc[0] > tau_prefilter)

    emitted, superseded_hits, promoted_set = {}, [], set()
    nonempty_shards = [s for s in manifest.shards if s]
    with torch.no_grad():
        if nonempty_shards:
            all_sc = _eval_scores([idx for s in nonempty_shards for idx in s])
            offset = 0
            for shard in nonempty_shards:
                valid_local = []
                for pos_i, idx in enumerate(shard):
                    sc = all_sc[offset + pos_i]
                    if valid_mask[idx]:
                        valid_local.append((idx, sc))
                    elif idx in omega_view.superseded_by and (sc[0] > tau_dead or (is_dual and sc[2] > tau_wide)):
                        superseded_hits.append((idx, sc))
                offset += len(shard)
                if not valid_local:
                    continue
                top_k = 8 if is_dual else 3
                for idx, sc in sorted(valid_local, key=lambda it: (-it[1][0], unit_metas[it[0]]['unit_id']))[:top_k]:
                    emitted[idx] = sc
                if is_dual:
                    for idx, sc in sorted(valid_local, key=lambda it: (-it[1][2], unit_metas[it[0]]['unit_id']))[:8]:
                        emitted[idx] = sc
                for idx, sc in valid_local:
                    if _prefilter_ok(sc):
                        emitted[idx] = sc

        if superseded_hits:
            promoted_targets = {}
            for old_idx, sc in superseded_hits:
                cur = _follow_superseded(old_idx, omega_view)
                if valid_mask[cur]:
                    prev = promoted_targets.get(cur)
                    promoted_targets[cur] = sc if prev is None else (max(prev[0], sc[0]), max(prev[1], sc[1]), max(prev[2], sc[2]))
            missing_cur = [c for c in promoted_targets if c not in emitted]
            if missing_cur:
                for c, sc in zip(missing_cur, _eval_scores(missing_cur), strict=True):
                    emitted[c] = sc
            for c, psc in promoted_targets.items():
                esc = emitted[c]
                emitted[c] = (max(esc[0], psc[0]), max(esc[1], psc[1]), max(esc[2], psc[2]))
                promoted_set.add(c)

    # Global Reduce：构造严格 1/10/100 分片不变的规范候选集 S_canonical
    by_and = sorted(emitted.items(), key=lambda kv: (-kv[1][0], unit_metas[kv[0]]['unit_id']))
    s_set = {idx for idx, _ in by_and[:(8 if is_dual else 3)]} | {idx for idx, sc in emitted.items() if _prefilter_ok(sc)} | promoted_set
    if is_dual:
        by_wide = sorted(emitted.items(), key=lambda kv: (-kv[1][2], unit_metas[kv[0]]['unit_id']))
        s_set |= {idx for idx, _ in by_wide[:8]}
    s_canonical = sorted(s_set, key=lambda idx: (-emitted[idx][0], unit_metas[idx]['unit_id']))
    top_scores = [[unit_metas[idx]['unit_id'], float(emitted[idx][0])] for idx, _ in by_and[:8]]

    # Stage 1：Zone 0 准入门
    u1 = next((idx for idx in s_canonical if emitted[idx][0] > tau_dead and (not is_dual or emitted[idx][1] > tau_p)), None)
    if u1 is None:
        az = float(emitted[s_canonical[0]][0]) if s_canonical else float('-inf')
        return RouteDecision(selected_ids=[], zone=0, matched_weight=0.0, over_budget=False, scores=top_scores, anchor_z=az)

    anchor_z = float(emitted[u1][0])
    peers = [p for p in omega_view.conflict_peers.get(u1, ()) if valid_mask[p]]
    if resolve_request_zone([u1], unit_metas, omega_view, tau_w, query_text)[0] == 3:
        missing_peers = [p for p in peers if p not in emitted]
        if missing_peers:
            with torch.no_grad():
                for p, sc in zip(missing_peers, _eval_scores(missing_peers), strict=True):
                    emitted[p] = sc
        peers_sorted = sorted(peers, key=lambda p: (-emitted[p][0], unit_metas[p]['unit_id']))
        over_budget, chosen = len(peers_sorted) > ms, list(peers_sorted[:ms])
    elif is_dual:
        # Stage 2：k = 2..ms 互补子模选集
        sc_t = torch.tensor(s_canonical, dtype=torch.long)
        sc_slots = {l: _slice_slot_entry(entry, sc_t) for l, entry in slot_tensors.items()}
        with torch.no_grad():
            cov_mat = router.cov_profile(q_hidden, sc_slots).detach().cpu()
        cov_by_idx = {idx: cov_mat[pos] for pos, idx in enumerate(s_canonical)}
        u0_pop, u0_scopes = str(unit_metas[u1].get('population') or '').strip(), set(unit_metas[u1].get('scopes') or ())

        def _eligible(chosen_set, c_cov):
            cands = []
            for uidx in s_canonical:
                if uidx in chosen_set:
                    continue
                za, zp, zw = emitted[uidx]
                gain = (cov_by_idx[uidx] - c_cov).clamp_min(0.0)
                dc = float(gain.topk(k=min(4, int(gain.shape[0]))).values.mean().item()) if gain.numel() > 0 else 0.0
                same_sp = (bool(u0_pop) and str(unit_metas[uidx].get('population') or '').strip() == u0_pop) or bool(u0_scopes & set(unit_metas[uidx].get('scopes') or ()))
                if (za > tau_dead_multi and zp > tau_p_multi) or (same_sp and zw > tau_wide and 10.0 * dc > delta_comp):
                    cands.append((uidx, za + 5.0 * dc))
            return cands

        chosen, chosen_set, c_cov = [u1], {u1}, cov_by_idx[u1]
        while len(chosen) < ms and (elig := _eligible(chosen_set, c_cov)):
            best_u = min(elig, key=lambda it: (-it[1], unit_metas[it[0]]['unit_id']))[0]
            chosen.append(best_u)
            chosen_set.add(best_u)
            c_cov = torch.maximum(c_cov, cov_by_idx[best_u])
        over_budget = bool(_eligible(chosen_set, c_cov))
    else:
        above = [i for i in s_canonical if emitted[i][0] > tau_dead]
        over_budget, chosen = len(above) > ms, above[:ms]

    zone, _, matched_weight = resolve_request_zone(chosen, unit_metas, omega_view, tau_w, query_text)
    return RouteDecision(
        selected_ids=[unit_metas[i]['unit_id'] for i in chosen],
        zone=zone, matched_weight=matched_weight, over_budget=over_budget,
        scores=top_scores, anchor_z=anchor_z,
    )


def _make_shard_manifest(compiled_bank, num_shards):
    k = int(num_shards)
    if k < 1:
        raise ValueError(f'num_shards 必须 ≥ 1：{num_shards}')
    n = len(compiled_bank.unit_metas)
    base_sz, rem = divmod(n, k)
    shards, pos = [], 0
    for s in range(k):
        sz = base_sz + (1 if s < rem else 0)
        shards.append(tuple(range(pos, pos + sz)))
        pos += sz
    return ShardManifest(compiled_bank=compiled_bank, num_shards=k, shards=tuple(shards))


class BridgedModel:
    """问题前整库挂载包装器（t < T）：借请求级 ContextVar 与 _BYPASS_LORA 路由执行，绝不删他例钩子或全局 reset。"""

    def __init__(self, base_model, compiled_bank, router, manifest, *, tokenizer=None, merge_mode=None, epistemic_basis=None):
        self.base_model = base_model
        self._lm = _unwrap_base(base_model)
        self.compiled_bank = compiled_bank
        self.router = router
        self.epistemic_basis = epistemic_basis
        self.merge_mode = (
            getattr(router, '_explicit_merge_mode', None)
            or (compiled_bank.get('merge_mode') if isinstance(compiled_bank, dict) else getattr(compiled_bank, 'merge_mode', None))
            or getattr(router, 'merge_mode', None)
            or 'sum'
        ) if merge_mode is None else merge_mode
        if self.merge_mode not in MERGE_MODES:
            raise ValueError(f'无效的合并模式：{self.merge_mode}')
        self.manifest = manifest
        self.tokenizer = tokenizer
        self.last_decision = None
        self.active_unit_ids = []
        self._id_to_idx = {u['unit_id']: i for i, u in enumerate(compiled_bank.unit_metas)}
        self._dedup_map = dict(getattr(compiled_bank, 'dedup_map', None) or {})
        self._active_lora = {}
        self._active_bias = None
        self._in_generate = False
        self._pre_routed = False
        self._mounted_handles = []
        self._mount_persistent_hooks()

    def _mount_persistent_hooks(self):
        layers = _base_layers(self._lm)
        mod_keys = []
        seen = set()
        prov_deltas = getattr(self.compiled_bank, 'provenance_group_deltas', None) or {}
        for ld, hb in (*self.compiled_bank.lora_deltas, *prov_deltas.values()):
            for k in ld:
                if k not in seen:
                    seen.add(k)
                    mod_keys.append(k)
            if isinstance(hb, dict):
                for k in hb:
                    if k not in seen:
                        seen.add(k)
                        mod_keys.append(k)
        if not mod_keys:
            mod_keys = [f'layers.{i}.mlp.down_proj' for i in range(len(layers))]
        targets_by_key = {mk: _resolve_target_and_bias(layers, mk, None, None, None)[0] for mk in mod_keys}
        self._mounted_handles = _acquire_dispatch_hooks(self._lm, targets_by_key)

    def _resolve_idx(self, uid):
        if uid in self._dedup_map:
            return int(self._dedup_map[uid])
        if uid in self._id_to_idx:
            return int(self._id_to_idx[uid])
        raise KeyError(uid)

    def _set_active_indices(self, indices, query_text='', tau_w=None):
        if not indices:
            self._active_lora = {}
            self._active_bias = None
            self.active_unit_ids = []
            return []
        self._active_lora, self._active_bias = merge_unit_deltas(
            select_active_lora_deltas(self.compiled_bank, indices), mode=self.merge_mode,
        )
        if self.epistemic_basis is not None:
            if tau_w is None:
                tau_w = getattr(self.router, 'thresholds', {}).get('tau_w', 0.35)
            _, zone, _ = resolve_request_zone(
                indices, self.compiled_bank.unit_metas, self.compiled_bank.omega_view, tau_w, query_text)
            if zone in (2, 3):
                self._active_lora = append_epistemic_lora(self._active_lora, self.epistemic_basis(zone))
        self.active_unit_ids = [self.compiled_bank.unit_metas[i]['unit_id'] for i in indices]
        return list(self.active_unit_ids)

    def activate_unit_ids(self, unit_ids, *, query_text='', tau_w=None):
        indices = []
        for uid in unit_ids:
            idx = self._resolve_idx(uid)
            if idx not in indices:
                indices.append(idx)
        self._pre_routed = True
        return self._set_active_indices(indices, query_text, tau_w)

    def route_and_activate(self, question_text, tokenizer=None, max_select=None, *, thresholds=None):
        if self.router is None:
            raise ValueError('BridgedModel 未绑定 router')
        tok = tokenizer or self.tokenizer
        if tok is None:
            raise ValueError('route_and_activate 需要提供 tokenizer')
        raw = str(question_text)
        q_clean = _CHAT_SUFFIX_RE.sub('', raw).strip() or raw.strip()
        q_hidden = self.router.encode_query(self.base_model, tok, q_clean)
        ms = self.router.max_select if max_select is None else int(max_select)
        decision = route_sharded(
            self.manifest, self.router, q_hidden, max_select=ms,
            thresholds=thresholds, query_text=q_clean,
        )
        if decision.zone == 0 or not decision.selected_ids:
            self._set_active_indices([])
        else:
            self._set_active_indices([self._resolve_idx(u) for u in decision.selected_ids],
                                     q_clean, (thresholds or {}).get('tau_w'))
        self.last_decision = decision
        self._pre_routed = True
        return decision

    def _auto_route_from_call(self, args, kwargs):
        if self.router is None or _BYPASS_LORA.get() or self._in_generate:
            return
        if self._pre_routed:
            self._pre_routed = False
            return
        inp = kwargs.get('input_ids', args[0] if args else None)
        if not torch.is_tensor(inp) or inp.dim() != 2 or inp.shape[0] < 1:
            return
        if kwargs.get('past_key_values') is not None and inp.shape[1] <= 1:
            return
        ids_list = inp[0].detach().cpu().tolist()
        if self.tokenizer is not None:
            try:
                raw_dec = self.tokenizer.decode(ids_list, skip_special_tokens=False)
            except TypeError:
                raw_dec = self.tokenizer.decode(ids_list)
            if '<|im_start|>user' in raw_dec:
                seg = raw_dec.rsplit('<|im_start|>user', 1)[-1].lstrip('\r\n ')
                q_text = seg.split('<|im_end|>', 1)[0].strip()
            elif '\nuser:' in raw_dec:
                q_text = raw_dec.rsplit('\nuser:', 1)[-1].split('\nassistant:', 1)[0].strip()
            else:
                q_text = _CHAT_SUFFIX_RE.sub('', raw_dec).strip()
            if q_text:
                self.route_and_activate(q_text, self.tokenizer)
                self._pre_routed = False
                return
        q_hidden = self.router.encode_query(self.base_model, self.tokenizer, ids_list)
        decision = route_sharded(self.manifest, self.router, q_hidden, max_select=self.router.max_select)
        if decision.zone == 0 or not decision.selected_ids:
            self._set_active_indices([])
        else:
            self._set_active_indices([self._resolve_idx(u) for u in decision.selected_ids])
        self.last_decision = decision

    def reset(self):
        self._active_lora = {}
        self._active_bias = None
        self.active_unit_ids = []
        self._pre_routed = False

    def remove(self):
        self.reset()
        if self._mounted_handles:
            _release_dispatch_hooks(self._lm, self._mounted_handles)
            self._mounted_handles.clear()

    def forward(self, *args, **kwargs):
        self._auto_route_from_call(args, kwargs)
        with apply_request_deltas(self._lm, [self._active_lora], [self._active_bias]):
            return self._lm(*args, **kwargs)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def generate(self, *args, **kwargs):
        self._auto_route_from_call(args, kwargs)
        self._in_generate = True
        try:
            with apply_request_deltas(self._lm, [self._active_lora], [self._active_bias]):
                return self._lm.generate(*args, **kwargs)
        finally:
            self._in_generate = False

    def eval(self):
        self._lm.eval()
        return self

    def parameters(self, *args, **kwargs):
        return self._lm.parameters(*args, **kwargs)

    @property
    def device(self):
        return _model_device(self._lm)

    @property
    def config(self):
        return getattr(self._lm, 'config', None)

    @property
    def generation_config(self):
        return getattr(self._lm, 'generation_config', None)


def install_sharded_bridge(base_model, compiled_bank, router, num_shards=1, *, tokenizer=None, merge_mode=None, epistemic_basis=None):
    """问题前整库挂载唯一入口（t < T）：验证已物化 CompiledBank 并在首个 prompt 前常驻挂接至目标模块。"""
    if int(num_shards) < 1:
        raise ValueError(f'num_shards 必须 ≥ 1：{num_shards}')
    for attr in ('unit_metas', 'slot_tensors', 'lora_deltas', 'omega_view'):
        if not hasattr(compiled_bank, attr):
            raise ValueError(f'compiled_bank 缺少必需属性：{attr}')
    if not compiled_bank.unit_metas or not compiled_bank.slot_tensors:
        raise ValueError('compiled_bank 的 unit_metas 或 slot_tensors 不能为空')
    if len(compiled_bank.lora_deltas) != len(compiled_bank.unit_metas):
        raise ValueError('compiled_bank 的 lora_deltas 与 unit_metas 长度不一致')
    manifest = _make_shard_manifest(compiled_bank, int(num_shards))
    return BridgedModel(base_model, compiled_bank, router, manifest, tokenizer=tokenizer, merge_mode=merge_mode,
                        epistemic_basis=epistemic_basis)


def load_router_bundle(path, device='cpu', *, backend_dir=None):
    """路由器产物加载唯一权威：支持 format_version=1/2（Jev）和 format_version=3（神经双视图）。"""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f'路由器产物不存在：{p}')
    try:
        obj = torch.load(str(p), map_location='cpu', weights_only=True)
    except Exception as error:
        raise ValueError(f'路由器产物无法读取：{error}') from error
    fmt = obj.get('format_version') if isinstance(obj, dict) else None
    if fmt == 3 and type(fmt) is int:
        from slot.router_bge import BgeSlotBackend

        directory = obj['backend_dir'] if backend_dir is None else backend_dir
        backend = BgeSlotBackend(directory, device=device, max_tokens=int(obj.get('max_tokens', 96))) if directory else None
        explicit_mm = obj['explicit_merge_mode'] if 'explicit_merge_mode' in obj else (
            None if obj.get('merge_mode') == 'sum' else obj.get('merge_mode')
        )
        router = NeuralShardedRouter(backend, beta_focal=obj.get('beta_focal'), merge_mode=explicit_mm, **{
            key: obj[key] for key in ('max_select', 'lexical_only', 'weights', 'beta', 'thresholds')
        })
        return router.eval(), router.thresholds
    if type(fmt) is not int or fmt not in (1, 2):
        raise ValueError(f"路由器产物 format_version 必须为 1、2 或 3，收到：{fmt if isinstance(obj, dict) else type(obj).__name__}")
    dual_channel = (fmt == 2)
    use_anchor_zscore = False
    if dual_channel:
        if obj.get('dual_channel') is not True:
            raise ValueError('format_version=2 路由器产物必须显式声明 dual_channel=True')
        use_gs = obj.get('use_gram_schmidt')
        if type(use_gs) is not bool:
            raise ValueError(f'format_version=2 路由器产物 use_gram_schmidt 必须为 bool：{use_gs}')
        use_anchor_zscore = obj.get('use_anchor_zscore', False)
        if type(use_anchor_zscore) is not bool:
            raise ValueError(f'format_version=2 路由器产物 use_anchor_zscore 必须为 bool：{use_anchor_zscore}')
    else:
        use_gs = False
    arch = obj.get('arch')
    if arch not in ('l18', 'mid3'):
        raise ValueError(f'路由器产物 arch 无效：{arch}')
    route_layers = obj.get('route_layers')
    if not isinstance(route_layers, (list, tuple)) or not route_layers or any(type(x) is not int or x < 0 for x in route_layers):
        raise ValueError(f'路由器产物 route_layers 无效：{route_layers}')
    hidden_size, rank, max_select = obj.get('hidden_size'), obj.get('rank'), obj.get('max_select')
    max_q = obj.get('max_q', 32 if dual_channel else 8)
    for name, val in (('hidden_size', hidden_size), ('rank', rank), ('max_select', max_select), ('max_q', max_q)):
        if type(val) is not int or val < 1:
            raise ValueError(f'路由器产物 {name} 无效：{val}')
    anchors = obj.get('anchors')
    if not torch.is_tensor(anchors) or anchors.dim() != 4:
        raise ValueError('路由器产物 anchors 必须为 4D 张量')
    num_anchors = obj.get('num_anchors', int(anchors.shape[1]))
    expected_shape = (len(route_layers), int(num_anchors), int(max_q), int(hidden_size))
    if tuple(anchors.shape) != expected_shape or int(num_anchors) < 1:
        raise ValueError(f'路由器产物 anchors 形状不匹配：期望 {expected_shape}，收到 {tuple(anchors.shape)}')
    thresholds = obj.get('thresholds')
    if not isinstance(thresholds, dict) or 'tau_dead' not in thresholds or 'tau_w' not in thresholds:
        raise ValueError('路由器产物 thresholds 必须包含 tau_dead 与 tau_w')
    for tk, tv in thresholds.items():
        if isinstance(tv, bool) or not isinstance(tv, (int, float)) or not math.isfinite(float(tv)):
            raise ValueError(f'路由器产物阈值 {tk} 无效：{tv}')
    state_dict = obj.get('state_dict')
    if not isinstance(state_dict, dict):
        raise ValueError('路由器产物缺少 state_dict')

    router = ShardedJevRouter(
        hidden_size=hidden_size, arch=arch, route_layers=route_layers,
        rank=rank, max_select=max_select, max_q=max_q, num_anchors=int(num_anchors),
        dual_channel=dual_channel, use_gram_schmidt=use_gs, use_anchor_zscore=use_anchor_zscore,
    )
    expected_sd = router.state_dict()
    if set(state_dict) != set(expected_sd):
        raise ValueError('路由器产物 state_dict 键不匹配')
    for key, ref_t in expected_sd.items():
        got = state_dict[key]
        if not torch.is_tensor(got) or tuple(got.shape) != tuple(ref_t.shape):
            raise ValueError(f'路由器产物权重 {key} 形状不匹配：期望 {tuple(ref_t.shape)}')
    try:
        router.load_state_dict(state_dict, strict=True)
    except Exception as error:
        raise ValueError(f'路由器产物 state_dict 加载失败：{error}') from error
    router.set_anchors(anchors)
    if dual_channel:
        router.use_gram_schmidt = use_gs
    router = router.to(device).eval()
    router.thresholds = {k: float(v) for k, v in thresholds.items()}
    return router, dict(router.thresholds)
