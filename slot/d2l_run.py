"""独立 D2L 推理入口：读取题面包，按合并规则前向编译整库，逐题保存答卷。"""

from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from hashlib import sha256
from importlib.metadata import version
from math import sqrt
from pathlib import Path
from statistics import median
import threading
from time import perf_counter
from weakref import WeakKeyDictionary
import argparse
import json
import re
import sys
import traceback
import unicodedata

import torch
from torch import nn

MERGE_RULES = ('sum', 'anchor_sqrt', 'anchor_mean', 'iso_cap', 'repeat_first', 'bias_only', 'no_bias')
PROBE_MAX_NEW_TOKENS = 128
UNRELATED_MAX_CHUNKS = 8
_FORBIDDEN_MODULES = frozenset({'k_proj', 'v_proj'})
_FORBIDDEN_COADAPT_MODULES = frozenset({'q_proj', 'k_proj', 'v_proj'})
_ACTIVE_BASE_COADAPT: ContextVar[dict | None] = ContextVar('_ACTIVE_BASE_COADAPT', default=None)
_BASE_COADAPT_LOCK = threading.Lock()
_BASE_COADAPT_REGISTRY: WeakKeyDictionary = WeakKeyDictionary()
_MODULE_SUFFIXES = {
    'down_proj': 'mlp.down_proj',
    'up_proj': 'mlp.up_proj',
    'gate_proj': 'mlp.gate_proj',
    'o_proj': 'self_attn.o_proj',
    'q_proj': 'self_attn.q_proj',
}


def merge_scale(rule, k):
    """合并规则与块数 → 施加在 LoRA A 因子上的有效缩放系数 s(K)。"""
    if rule not in MERGE_RULES:
        raise ValueError(f'未知合并规则：{rule}')
    if rule == 'bias_only':
        return 0.0
    if k < 1:
        raise ValueError(f'块数必须为正整数：{k}')
    if rule == 'anchor_sqrt':
        return min(1.0, sqrt(8.0 / k))
    if rule == 'anchor_mean':
        return min(1.0, 8.0 / k)
    return 1.0


def _lora_core(a, b):
    import torch
    qb, rb = torch.linalg.qr(b.float().mT, mode='reduced')
    qa, ra = torch.linalg.qr(a.float().mT, mode='reduced')
    return qb, rb @ ra.mT, qa


def iso_cap_factors(a, b, cap):
    """薄 QR+SVD 封顶 B^T A 的奇异值，只缩小超过 cap 的奇异值；支持 NumPy 或 PyTorch。"""
    cap = float(cap)
    if cap < 0:
        raise ValueError(f'奇异值上限不可为负：{cap}')
    if hasattr(a, 'detach'):
        import torch
        qb, core, qa = _lora_core(a, b)
        u, s, vh = torch.linalg.svd(core, full_matrices=False)
        root = s.clamp_max(cap).sqrt()
        return (root[:, None] * (vh @ qa.T)).to(dtype=a.dtype), (root[:, None] * (u.T @ qb.T)).to(dtype=b.dtype)
    import numpy as np
    a32, b32 = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    qb, rb = np.linalg.qr(b32.T, mode='reduced')
    qa, ra = np.linalg.qr(a32.T, mode='reduced')
    u, s, vh = np.linalg.svd(rb @ ra.T, full_matrices=False)
    root = np.sqrt(np.minimum(s, cap))
    return (root[:, None] * (vh @ qa.T)).astype(a.dtype, copy=False), (root[:, None] * (u.T @ qb.T)).astype(b.dtype, copy=False)


def _max_singular_value(a, b):
    import torch
    return float(torch.linalg.svdvals(_lora_core(a, b)[1])[0].item())


def _file_sha256(path):
    digest = sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def select_groups(groups, *, arm=None, dataset=None):
    """按 --arm 与 --dataset 过滤待作答分组，并仅保留目标实验臂。"""
    selected = []
    for group in groups:
        if dataset is not None and group.get('dataset') != dataset:
            continue
        arms = [a for a in group['arms'] if arm is None or a == arm]
        if not arms:
            continue
        selected.append(dict(group, arms=arms))
    if (arm is not None or dataset is not None) and not selected:
        raise ValueError(f'没有匹配过滤条件的分组：arm={arm}, dataset={dataset}')
    return selected


def _write_run(run_path, result):
    tmp = run_path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(run_path)


def _resolve_checkpoint(data, arm=None):
    """解析题面包中的检查点文件（支持多臂 checkpoints、单 checkpoint 或 pins）。"""
    pins = data['pins']
    ckpts = data.get('checkpoints')
    if ckpts is not None:
        if arm is None:
            raise ValueError('多检查点题面包必须指定 --arm')
        if arm not in ckpts:
            raise ValueError(f'题面包 checkpoints 缺少实验臂：{arm}')
        ckpt = ckpts[arm]
    else:
        ckpt = data.get('checkpoint')
    if ckpt is not None:
        raw_path, expected_sha = Path(ckpt['path']), ckpt['sha256']
        base_name, base_dir = ckpt['base_name'], ckpt['base_dir']
        base_revision = ckpt.get('base_revision', pins.get('base_revision'))
    else:
        raw_path, expected_sha = Path(pins['checkpoint']), pins['checkpoint_sha256']
        base_name, base_dir = pins['base_name'], pins['base_dir']
        base_revision = pins.get('base_revision')
    if raw_path.is_dir():
        for name in ('pytorch_model.bin', 'model.safetensors'):
            candidate = raw_path / name
            if candidate.exists():
                weight_file = candidate
                break
        else:
            raise FileNotFoundError(f'检查点目录缺少权重文件：{raw_path}')
    else:
        weight_file = raw_path
    actual_sha = _file_sha256(weight_file)
    if expected_sha is not None and actual_sha != expected_sha:  # None：本会话训练产出的臂（修订 4），只记录实际摘要
        raise ValueError('编译器权重摘要不符')
    return weight_file, actual_sha, base_name, base_dir, base_revision


def _load_state(weight_file, pins, base_name, base_dir):
    import torch
    if weight_file.suffix == '.safetensors':
        from safetensors.torch import load_file
        base_ckpt = Path(pins['checkpoint'])
        if not base_ckpt.is_file() or _file_sha256(base_ckpt) != pins['checkpoint_sha256']:
            raise ValueError('safetensors 检查点需要已校验的基础检查点提供结构配置')
        state = torch.load(base_ckpt, weights_only=True, map_location='cpu')
        tensors = load_file(str(weight_file), device='cpu')
        for key, value in tensors.items():
            state[key.removeprefix('hypernet.')] = value
    else:
        state = torch.load(weight_file, weights_only=True, map_location='cpu')
    if state['base_model_name_or_path'] not in (base_name, base_dir):
        raise ValueError('权重中的底座名称不符')
    state['base_model_name_or_path'] = base_dir
    ctx_args = state.get('ctx_encoder_args')
    if ctx_args is not None and getattr(ctx_args, 'ctx_encoder_model_name_or_path', None) == base_name:
        ctx_args.ctx_encoder_model_name_or_path = base_dir
    return state


def _chat_prompt(tokenizer, base_name, system, user):
    if 'mistral' in base_name.lower():
        content = f'{system}\n\n{user}' if system else user
        return tokenizer.apply_chat_template([dict(role='user', content=content)], add_generation_prompt=True)
    return tokenizer.apply_chat_template([dict(role='system', content=system), dict(role='user', content=user)],
                                         add_generation_prompt=True)


def is_epistemic_hedged_unit(unit_meta, tau_w=0.35) -> bool:
    if unit_meta.get('condition_type', '充分') == '都不是':
        return False
    max_w = float(unit_meta.get('max_scope_weight', 1.0))
    if 'root_status' not in unit_meta:
        return bool(unit_meta.get('uncertain')) or max_w < float(tau_w)
    return unit_meta['root_status'] in ('候选', '根因未识别') or max_w < float(tau_w)


def format_unit_for_compiler(unit_meta, omega_view=None, unit_idx=None) -> str:
    if not isinstance(unit_meta, Mapping) or not isinstance(unit_meta.get('rendered_text'), str) or not unit_meta['rendered_text']:
        raise ValueError('编译单元缺少 rendered_text')
    idx = None
    if omega_view is not None and unit_idx is not None:
        try:
            idx = int(unit_idx)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('编译单元索引无效') from exc
        if not 0 <= idx < len(omega_view.valid_mask):
            raise ValueError('编译单元索引越界')
    text = unit_meta['rendered_text']
    if text.startswith('【编译角色：'):
        return text
    condition = unit_meta.get('condition_type', '充分')
    cautious = is_epistemic_hedged_unit(unit_meta)
    parts = ['候选审慎（置信度低或条件受限）' if cautious else '现行可信', f'条件类型={condition}']
    if idx is not None:
        for groups, label in ((omega_view.conflict_peers, '同权未决冲突'), (omega_view.provenance_peers, '同源')):
            peers = sorted(i for i in groups.get(idx, ()) if omega_view.valid_mask[i])
            if len(peers) >= 2 and idx in peers:
                ordinal = peers.index(idx) + 1
                tail = '（末项）' if label == '同源' and ordinal == len(peers) else ''
                parts.append(f'{label}共{len(peers)}项第{ordinal}项{tail}')
                break
    return f'【编译角色：{"；".join(parts)}】\n{text}'


def format_provenance_group_for_compiler(unit_metas, group_indices) -> str:
    if isinstance(unit_metas, (str, bytes)) or not isinstance(unit_metas, Sequence) or not unit_metas:
        raise ValueError('同源分组缺少有效单元元数据序列')
    if isinstance(group_indices, (str, bytes)) or not isinstance(group_indices, Sequence):
        raise ValueError('同源分组索引须为有效序列')
    idxs, seen = [], set()
    n_units = len(unit_metas)
    for raw_idx in group_indices:
        if isinstance(raw_idx, bool):
            raise ValueError('同源分组索引无效')
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('同源分组索引无效') from exc
        if not 0 <= idx < n_units:
            raise ValueError(f'同源分组索引越界：{idx}')
        if idx in seen:
            raise ValueError(f'同源分组索引重复：{idx}')
        seen.add(idx)
        idxs.append(idx)
    if len(idxs) < 2:
        raise ValueError('同源分组至少需要 2 条单元')
    members = [unit_metas[i] for i in idxs]
    if any(not isinstance(u, Mapping) for u in members):
        raise ValueError('同源单元元数据须为映射类型')
    prov = str(members[0].get('context_provenance') or '').strip()
    if not prov:
        raise ValueError('同源分组缺少 context_provenance')
    claims = []
    for idx, u in zip(idxs, members, strict=True):
        claim = str(u.get('claim_text') or '').strip()
        rtxt = str(u.get('rendered_text') or '').strip()
        if not claim and rtxt:
            r_lines = rtxt.splitlines()
            claim = next((ln.removeprefix('原文：').strip() for ln in r_lines if ln.startswith('原文：')), '')
            if not claim and not any(ln.startswith('原文：') for ln in r_lines):
                claim = rtxt
        if not claim:
            raise ValueError(f'同源单元 {idx} 缺少非空 claim_text 或 rendered_text')
        claims.append(claim)
    pop_list = list(dict.fromkeys(str(u.get('population') or '').strip() for u in members if str(u.get('population') or '').strip()))
    pops = '、'.join(pop_list) if pop_list else '未记录'
    state = '候选审慎（置信度低或条件受限）' if any(is_epistemic_hedged_unit(u) for u in members) else '现行可信'
    conds = list(dict.fromkeys(str(u.get('condition_type') or '充分') for u in members))
    cond = conds[0] if len(conds) == 1 else '、'.join(conds)
    merged_scopes = {}
    for u in members:
        for sk, sw in (u.get('scopes') or {}).items():
            sw_f = float(sw)
            if sk not in merged_scopes or sw_f > merged_scopes[sk]:
                merged_scopes[sk] = sw_f
    by_weight = {}
    for sk, sw in merged_scopes.items():
        by_weight.setdefault(sw, []).append(sk)
    merged_scopes_str = (
        '；'.join(f"{w:.4g}：{'、'.join(names)}" for w, names in sorted(by_weight.items(), key=lambda kv: -kv[0]))
        if by_weight else '未记录'
    )
    eff = next((str(u.get('t_fact') or '').strip() for u in members
                if str(u.get('t_fact') or '').strip() and str(u.get('t_fact') or '').strip() != '不可知'), '不可知')
    k = len(idxs)
    joined = ''.join(f'（{n}）{c}' for n, c in enumerate(claims, 1))
    return (
        f'【编译角色：{state}；条件类型={cond}；同源整条共{k}项】\n'
        f'原文：{prov}（主体：{pops}，共{k}项现行规定）：{joined}\n'
        f'二次消费：{prov}；可信\n'
        f'系统分析（不是原文规定）：\n'
        f'主体：{pops}\n'
        f'作用域（约权重）：{merged_scopes_str}\n'
        f'时间：现行；effective={eff}'
    )


def _split_structured_unit_texts(text, pins=None) -> list[str]:
    text, pins = str(text), pins or {}
    marker = '\n系统分析（不是原文规定）：\n'
    role, newline, content = text.partition('\n') if text.startswith('【编译角色：') else ('', '', text)
    role_prefix = role + newline
    fact_ctx, separator, sys_tail = content.partition(marker)
    sys_block = marker[1:] + sys_tail if separator else ''
    claim_line, separator, context = fact_ctx.partition('\n二次消费：')
    body = claim_line.removeprefix('原文：').strip()
    has_zh = any('\u4e00' <= c <= '\u9fff' for c in body)
    cap = int(pins.get('max_claim_chars_zh', 140) if has_zh else pins.get('max_claim_chars_en', 360))
    max_cc = max(1, int(pins.get('max_claim_chunks', 4)))
    if len(body) <= cap:
        return [role_prefix + fact_ctx, role_prefix + sys_block] if sys_block and pins.get('split_short_sys_block') else [text]

    header, rest = '', body
    match = re.search(r'(?:^|(?<=[：:；;。\n]))\s*(?=[（(][一二三四五六七八九十\d]+[）)])', body[:160])
    if match:
        header, rest = body[:match.end()].strip(), body[match.end():].strip()
    elif '：' in body[:64]:
        lead, tail = body.split('：', 1)
        if len(tail.strip()) > cap // 2:
            header, rest = lead.strip() + '：', tail.strip()
    groups = []
    for clause in re.split(r'(?<=[；;。\n])(?=\s*\S)|(?<=\.)(?=\s+)', rest):
        segments = re.split(r'(?<=[，,])(?=\s*\S)', clause) if len(clause) > 2 * cap else [clause]
        for segment in segments:
            if groups and (not segment.strip() or len((groups[-1] + segment).strip()) <= cap):
                groups[-1] += segment
            else:
                groups.append(segment)
    while len(groups) > max_cc:
        i = min(range(len(groups) - 1), key=lambda i: len(groups[i]) + len(groups[i + 1]))
        groups[i:i + 2] = [groups[i] + groups[i + 1]]
    return [*(f'{role_prefix}【同条分段：第{i}/{len(groups)}段】\n原文：{header}{group.strip()}{separator}{context}'
              for i, group in enumerate(groups, 1)), *([role_prefix + sys_block] if sys_block else [])]


_PROV_GROUP_ROLE_RE = re.compile(r'^(【编译角色：[^】]*；同源整条共(\d+)项)】$')
_PROV_CLAUSE_SPLIT_RE = re.compile(r'(?=（\d+）)')


def split_provenance_group_texts(text, max_chunks=8, clauses_per_chunk=None) -> list[str]:
    """默认至多三款合编，长组按两款分块；显式容量和总块数上限优先。"""
    c_max, per_chunk = int(max_chunks), 3 if clauses_per_chunk is None else int(clauses_per_chunk)
    if c_max < 1 or per_chunk < 1:
        raise ValueError(f'max_chunks 与 clauses_per_chunk 须为正整数：{max_chunks}, {clauses_per_chunk}')
    s = str(text)
    role_line, nl, rest = s.partition('\n')
    m_role = _PROV_GROUP_ROLE_RE.match(role_line) if nl else None
    if m_role is None:
        return [s]
    k = int(m_role.group(2))
    if k < 2:
        return [s]
    if clauses_per_chunk is None and k > 3:
        per_chunk = 2
    n_chunks = min(c_max, (k + per_chunk - 1) // per_chunk)
    if n_chunks <= 1:
        return [s]
    claim_line, sep_sec, sec_tail = rest.partition('\n二次消费：')
    lead_sep = f'共{k}项现行规定）：'
    if not sep_sec or not claim_line.startswith('原文：') or lead_sep not in claim_line:
        return [s]
    lead_prefix, joined = claim_line.split(lead_sep, 1)
    clauses = [c.strip() for c in _PROV_CLAUSE_SPLIT_RE.split(joined) if c.strip()]
    if len(clauses) != k:
        return [s]
    out = []
    offset = n_chunks - 1 if clauses_per_chunk is None else 0
    for ci in range(n_chunks):
        lo, hi = (ci * k + offset) // n_chunks, ((ci + 1) * k + offset) // n_chunks
        ord_tag = f'第{lo + 1}/{k}项' if hi - lo == 1 else f'第{lo + 1}-{hi}/{k}项'
        out.append(
            f'{m_role.group(1)}·{ord_tag}】\n'
            f'{lead_prefix}共{k}项现行规定·{ord_tag}）：{"".join(clauses[lo:hi])}'
            f'{sep_sec}{sec_tail}'
        )
    return out


def _split_chunks(text, tokenizer, base_name, pins):
    p_dict = pins or {}
    structured = p_dict.get('chunk_mode') == 'structured_clauses'
    s_txt = str(text)
    if p_dict.get('split_provenance_clauses', True) and s_txt.startswith('【编译角色：') and '；同源整条共' in s_txt.split('\n', 1)[0]:
        texts = split_provenance_group_texts(
            s_txt,
            max_chunks=int(p_dict.get('max_provenance_chunks', 8)),
            clauses_per_chunk=p_dict.get('provenance_clauses_per_chunk'),
        )
    elif structured:
        texts = _split_structured_unit_texts(s_txt, pins)
    else:
        texts = [s_txt]
    try:
        from ctx_to_lora.data.processing import split_too_long_ctx, tokenize_ctx_text
    except ModuleNotFoundError:
        max_len = max(1, int((pins or {}).get('max_chunk_len', 512)))
        all_ids, all_chunks = [], []
        for part in texts:
            ids = tokenizer.encode(str(part), add_special_tokens=False)
            if not ids:
                raise ValueError('输入文本分词为空')
            all_ids.extend(ids)
            all_chunks.extend(ids[i:i + max_len] for i in range(0, len(ids), max_len))
        return all_ids, all_chunks
    max_len = max(1, int(pins.get('max_chunk_len', 512))) if structured else pins['max_chunk_len']
    min_len = pins.get('min_chunk_len', 25) if structured else pins['min_chunk_len']
    all_ids, all_chunks = [], []
    for part in texts:
        ids = tokenize_ctx_text({'context': [part]}, tokenizer)['ctx_ids'][0]
        all_ids.extend(ids)
        all_chunks.extend(split_too_long_ctx({'ctx_ids': ids}, model_name_or_path=base_name,
            num_chunk_probs=None, max_chunk_len=max_len, min_chunk_len=min_len,
            max_num_split=None, is_train=False)['ctx_ids'])
    return all_ids, all_chunks


def _cap_chunked_lora(a_mat, b_mat, chunks):
    """Cap each layer independently; the last two axes are concatenated rank and feature."""
    if chunks == 1:
        return a_mat, b_mat
    import torch
    # Freeze the filter basis: singular vectors need not be unique for repeated chunks.
    with torch.no_grad():
        _, cores, _ = _lora_core(a_mat.unflatten(-2, (chunks, -1)), b_mat.unflatten(-2, (chunks, -1)))
        cap = torch.linalg.svdvals(cores).amax(dim=(-2, -1)).unsqueeze(-1)
        qb, core, _ = _lora_core(a_mat, b_mat)
        u, sigma, _ = torch.linalg.svd(core, full_matrices=False)
        basis = qb @ u
        excess = (sigma - cap).clamp_min(0) / sigma.clamp_min(torch.finfo(sigma.dtype).tiny)
    b32 = b_mat.float()
    filtered = b32 - ((b32 @ basis) * excess.unsqueeze(-2)) @ basis.mT
    return a_mat, filtered.to(b_mat.dtype)


def _encode_chunks_raw(model, chunks):
    import torch
    parts = []
    for chunk in chunks:
        tensor = torch.tensor([chunk], dtype=torch.long, device=model.device)
        weights, _ = model.generate_weights(tensor, torch.ones_like(tensor))
        parts.append(weights)
    if not parts:
        raise ValueError('输入分块为空')
    return {name: {key: torch.cat([p[name][key] for p in parts], dim=0) for key in ('A', 'B')}
            for name in parts[0]}


def _encode_chunks(model, chunks):
    chunks = list(chunks)
    raw = _encode_chunks_raw(model, chunks)
    if len(chunks) == 1:
        return raw
    encoded = {}
    for name, pair in raw.items():
        # Move chunk next to rank, leaving layer axes independent.
        a, b = (pair[key].movedim(0, -3).flatten(-3, -2) for key in ('A', 'B'))
        a, b = _cap_chunked_lora(a, b, len(chunks))
        encoded[name] = {key: mat.unflatten(-2, (len(chunks), -1)).movedim(-3, 0)
                         for key, mat in (('A', a), ('B', b))}
    return encoded


M4_AUDIT_REPEATS = 74


def encode_assertions(model, library, tokenizer, base_name, pins):
    """逐条渲染断言并走 _encode_chunks 生成单条增量；问题文本不进入此函数。"""
    import torch
    from slot.data import render

    records, roots = library['records'], library['roots']
    if not records:
        raise ValueError('断言库为空')
    result = {}
    with torch.inference_mode():
        for aid, rec in records.items():
            _, chunks = _split_chunks(render(rec, roots[rec['root_id']]), tokenizer, base_name, pins)
            result[aid] = _encode_chunks(model, chunks)
    return result


def m4_equivalence_audit(model, chunk_text, tokenizer, base_name, pins, probe_text):
    """比较单块与同块复制 74 份按 1/74 精确平均的逐层增量差及首词元 logits 差（只报告，不判定）。"""
    import torch

    _, chunks = _split_chunks(chunk_text, tokenizer, base_name, pins)
    probe_ids = _chat_prompt(tokenizer, base_name, '', probe_text)

    use_bias = bool(model.hypernet.config.use_bias)
    head_bias = model.hypernet.get_head_bias() if use_bias else None
    layer_indices = [int(i) for i in model.hypernet.layer_indices]  # D2L 存的是张量，报告键要写层号
    with torch.inference_mode():
        raw_one = _encode_chunks(model, chunks[:1])
        raw_rep = {name: {key: tensor.repeat(M4_AUDIT_REPEATS, 1, 1, 1) for key, tensor in pair.items()}
                   for name, pair in raw_one.items()}
        first_a = next(iter(raw_one.values()))['A']
        n_one = torch.tensor([1], dtype=torch.long, device=model.device)
        n_rep = torch.tensor([M4_AUDIT_REPEATS], dtype=torch.long, device=model.device)
        scalers = torch.full((M4_AUDIT_REPEATS,), 1.0 / M4_AUDIT_REPEATS,
                             device=first_a.device, dtype=first_a.dtype)
        comb_one = model.combine_lora(raw_one, n_one, lora_bias=head_bias, scalers=None)
        comb_rep = model.combine_lora(raw_rep, n_rep, lora_bias=head_bias, scalers=scalers)

        max_abs_delta_per_layer = {}
        for mod_name, pair_one in comb_one.items():
            a1, b1 = pair_one['A'][0], pair_one['B'][0]
            a74, b74 = comb_rep[mod_name]['A'][0], comb_rep[mod_name]['B'][0]
            for pos in range(a1.shape[0]):
                key = str(layer_indices[pos])
                delta_one = b1[pos].float().T @ a1[pos].float()
                delta_rep = b74[pos].float().T @ a74[pos].float()
                diff = float((delta_rep - delta_one).abs().max().item())
                if diff > max_abs_delta_per_layer.get(key, -1.0):
                    max_abs_delta_per_layer[key] = diff

        input_ids = torch.tensor([probe_ids], dtype=torch.long, device=model.device)
        ones_mask = torch.ones_like(input_ids)
        ones_count = torch.ones(1, dtype=torch.int32, device=model.device)

        def first_token_logits(combined):
            model.reset()
            model.patch_lora_forward()
            model.apply_lora_to_layers(model.base_model, layer_indices, combined, ones_count, None)
            return model.base_model(input_ids=input_ids, attention_mask=ones_mask).logits[0, -1].float()

        try:
            logits_one = first_token_logits(comb_one)
            logits_rep = first_token_logits(comb_rep)
        finally:
            model.reset()
        logits_diff = float((logits_rep - logits_one).abs().max().item())
    return {
        'max_abs_delta_per_layer': max_abs_delta_per_layer,
        'first_token_logits_max_abs': logits_diff,
    }


def _install_d2l(model, tokenizer, group, data, arm, base_name, iso_cap_values):
    import torch
    from ctx_to_lora.utils import get_layers, get_peft_modules

    pins = data['pins']
    merge = group.get('merge', 'sum')
    if merge not in MERGE_RULES:
        raise ValueError(f'未知合并规则：{merge}')
    start = tick = perf_counter()
    use_bias = bool(model.hypernet.config.use_bias)
    head_bias = model.hypernet.get_head_bias() if use_bias else None

    if merge == 'bias_only':
        if head_bias is None:
            raise ValueError('当前检查点不含 learned bias，不能运行 bias_only')
        with torch.inference_mode():
            model.patch_lora_forward()
            combined = {name: {key: tensor.unsqueeze(0) for key, tensor in pair.items()}
                        for name, pair in head_bias.items()}
            model.apply_lora_to_layers(model.base_model, model.hypernet.layer_indices, combined,
                                       torch.ones(1, dtype=torch.int32, device=model.device), None)
            layers = get_layers(model.base_model)
            if not all(info['module'].patched_forward is True for index in model.hypernet.layer_indices
                       for info in get_peft_modules(layers[index], model.peft_config)):
                raise ValueError('LoRA 钩子未全部挂载')
            torch.cuda.synchronize(model.device)
        return dict(tokenize=0.0, split=0.0, encode=0.0, combine_mount=perf_counter() - tick,
                    total=perf_counter() - start, K=0, doc_K=0, unrelated_chunks=0,
                    total_rank=pins['rank'], merge=merge, s=0.0)

    library = data['wrong_library_text'] if arm == 'wrong-d2l' else group['library_text']
    _, doc_chunks = _split_chunks(library, tokenizer, base_name, pins)
    timing = dict(tokenize_split=perf_counter() - tick)
    unrelated_count = 0
    chunks = list(doc_chunks)
    if group.get('unrelated_text'):
        _, extra = _split_chunks(group['unrelated_text'], tokenizer, base_name, pins)
        extra = extra[:UNRELATED_MAX_CHUNKS]
        unrelated_count = len(extra)
        chunks.extend(extra)
    k = len(chunks)
    s = merge_scale(merge, k)
    tick = perf_counter()
    with torch.inference_mode():
        if merge == 'repeat_first':
            first = _encode_chunks_raw(model, chunks[:1])
            raw = {name: {key: tensor.repeat(k, 1, 1, 1) for key, tensor in pair.items()}
                   for name, pair in first.items()}
        else:
            raw = _encode_chunks_raw(model, chunks)
        torch.cuda.synchronize(model.device)
        timing['encode'] = perf_counter() - tick
        tick = perf_counter()
        model.patch_lora_forward()
        n_ctx_chunks = torch.tensor([k], dtype=torch.long, device=model.device)
        first_tensor = next(iter(raw.values()))['A']
        scalers = (torch.full((k,), s, device=first_tensor.device, dtype=first_tensor.dtype)
                   if merge in ('anchor_sqrt', 'anchor_mean') else None)
        lora_bias = None if merge == 'no_bias' else head_bias
        combined = model.combine_lora(raw, n_ctx_chunks, lora_bias=lora_bias, scalers=scalers)
        if merge == 'iso_cap':
            if iso_cap_values is None:
                raise ValueError('iso_cap 缺少奇异值上限')
            for mod_name, pair in combined.items():
                caps = iso_cap_values[mod_name]
                n_layers = pair['A'].shape[1]
                new_a, new_b = [], []
                for layer in range(n_layers):
                    cap = caps[layer] if isinstance(caps, list) else caps[str(layer)]
                    ca, cb = iso_cap_factors(pair['A'][0, layer], pair['B'][0, layer], cap)
                    new_a.append(ca)
                    new_b.append(cb)
                pair['A'] = torch.stack(new_a, dim=0).unsqueeze(0)
                pair['B'] = torch.stack(new_b, dim=0).unsqueeze(0)
        model.apply_lora_to_layers(model.base_model, model.hypernet.layer_indices, combined,
                                   torch.ones(1, dtype=torch.int32, device=model.device), None)
        layers = get_layers(model.base_model)
        if not all(info['module'].patched_forward is True for index in model.hypernet.layer_indices
                   for info in get_peft_modules(layers[index], model.peft_config)):
            raise ValueError('LoRA 钩子未全部挂载')
        torch.cuda.synchronize(model.device)
    rank_chunks = k if merge == 'no_bias' or not use_bias else k + 1
    timing.update(combine_mount=perf_counter() - tick, total=perf_counter() - start,
                  K=k, doc_K=len(doc_chunks), unrelated_chunks=unrelated_count,
                  total_rank=rank_chunks * pins['rank'], merge=merge, s=s)
    del raw, combined
    return timing


def _calibrate_iso(model, tokenizer, data, base_name, out, pack_sha256, ckpt_sha256):
    import torch
    iso_path = out / 'iso_cap.json'
    if iso_path.exists():
        raise FileExistsError('输出目录已有 iso_cap.json')
    pins = data['pins']
    use_bias = bool(model.hypernet.config.use_bias)
    head_bias = model.hypernet.get_head_bias() if use_bias else None
    seen, collected, lib_info = set(), {}, {}
    with torch.inference_mode():
        for group in data['groups']:
            if group['dataset'] != 'paired':
                continue
            key = (group['case'], group['side'])
            if key in seen:
                continue
            seen.add(key)
            _, chunks = _split_chunks(group['library_text'], tokenizer, base_name, pins)
            k = len(chunks)
            if k > 3:
                raise ValueError(f'iso_cap 校准库 {key} 块数 {k} 超过 3')
            raw = _encode_chunks_raw(model, chunks)
            n_ctx_chunks = torch.tensor([k], dtype=torch.long, device=model.device)
            combined = model.combine_lora(raw, n_ctx_chunks, lora_bias=head_bias)
            lib_max = {}
            for mod_name, pair in combined.items():
                n_layers = pair['A'].shape[1]
                vals = [_max_singular_value(pair['A'][0, layer], pair['B'][0, layer]) for layer in range(n_layers)]
                collected.setdefault(mod_name, []).append(vals)
                lib_max[mod_name] = max(vals)
            lib_info[f'{key[0]}/{key[1]}'] = dict(K=k, max_sv=lib_max)
            del raw, combined
    if not seen:
        raise ValueError('题面包缺少用于 iso_cap 校准的双库小库')
    iso_cap_values = {mod_name: [median(row[layer] for row in rows) for layer in range(len(rows[0]))]
                      for mod_name, rows in collected.items()}
    payload = dict(pack_sha256=pack_sha256, checkpoint_sha256=ckpt_sha256,
                   count=len(seen), libraries=lib_info, iso_cap_values=iso_cap_values)
    iso_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return iso_path


def _unwrap_causal_lm(model):
    """剥离 D2L 外壳与 PeftModel 包装，返回可直接前向/generate 的冻结 CausalLM。"""
    bm = model.base_model if hasattr(model, 'hypernet') else model
    if hasattr(bm, 'get_base_model') and callable(bm.get_base_model):
        bm = bm.get_base_model()
    return bm


def _encode_latent_chunks(d2l_model, chunks, *, train_hypernet=False):
    """按分块经 ctx_encoder + hypernet.aggregator + hypernet.layers + L2 归一化生成 norm_lora_emb。"""
    import torch

    if not chunks:
        raise ValueError('输入分块为空')
    hyper, device = d2l_model.hypernet, d2l_model.device
    parts = []
    for chunk in chunks:
        tensor = torch.tensor([chunk], dtype=torch.long, device=device)
        attn_mask = torch.ones_like(tensor)
        with torch.no_grad():
            ctx_enc = d2l_model.ctx_encoder
            if ctx_enc is None:
                raise ValueError('ctx_encoder 已卸载，无法在线编码单元文本')
            if type(getattr(ctx_enc, 'base_model', None)).__name__ == 'ModernBertModel':
                pos = torch.arange(tensor.size(1), device=device, dtype=torch.int32)
                cu = torch.tensor([0, tensor.size(1)], device=device, dtype=torch.int32)
                ctx_features = ctx_enc(
                    input_ids=tensor.squeeze(0), cu_seqlens=cu, max_seqlen=pos.max() + 1,
                    attention_mask=-1, seq_len=-1, batch_size=-1,
                ).unsqueeze(0)
            else:
                ctx_features = ctx_enc(input_ids=tensor, attention_mask=attn_mask)

        with (torch.enable_grad() if train_hypernet else torch.no_grad()):
            auto_ctx = (torch.autocast(device_type='cuda', dtype=torch.bfloat16)
                        if ctx_features.device.type == 'cuda' else nullcontext())
            with auto_ctx:
                if getattr(hyper.aggregator, 'layer_to_layer', False) and getattr(hyper, 'iterative_mode', False):
                    bs, n_layers = ctx_features.shape[0:2]
                    lora_emb = torch.empty(
                        (bs, n_layers, hyper.num_modules, hyper.r, hyper.config.latent_size),
                        device=ctx_features.device,
                    )
                    for i in range(n_layers):
                        agg = hyper.aggregator(ctx_features[:, i], attn_mask, None)
                        lora_emb[:, i] = agg[0] if isinstance(agg, tuple) else agg
                else:
                    agg = hyper.aggregator(ctx_features, attn_mask, None)
                    lora_emb = agg[0] if isinstance(agg, tuple) else agg
            head_w = getattr(getattr(hyper, 'head', None), 'weight', None)
            if head_w is not None and lora_emb.dtype != head_w.dtype:
                lora_emb = lora_emb.to(dtype=head_w.dtype)
            lora_emb = hyper.layers(lora_emb)
            norm_emb = lora_emb / torch.norm(lora_emb, dim=-1, keepdim=True).clamp_min(1e-12)
            parts.append(norm_emb)
    return torch.cat(parts, dim=0)


def _decode_latent_to_lora(d2l_model, norm_lora_emb, addon=None, *, train_hypernet=False):
    """由 norm_lora_emb 解码原生 1.0× (lora_dict, head_bias)；将 sqrt(lora_alpha) 折入 S-h0 因子与偏置。"""
    import torch

    hyper = d2l_model.hypernet
    emb = norm_lora_emb
    if emb.dim() == 3:
        emb = emb.unsqueeze(0).unsqueeze(2)
    elif emb.dim() == 4:
        emb = emb.unsqueeze(2)
    elif emb.dim() != 5:
        raise ValueError(f'norm_lora_emb 维度无效：{tuple(norm_lora_emb.shape)}')

    layer_indices = [int(i) for i in hyper.layer_indices]
    lora_alpha = float(getattr(getattr(d2l_model, 'peft_config', None), 'lora_alpha', 1.0))
    s = sqrt(lora_alpha)
    u_scale = float(getattr(d2l_model, 'user_defined_scaling', 1.0))

    with (torch.enable_grad() if train_hypernet else torch.no_grad()):
        head_p = next(hyper.head.parameters(), None)
        if head_p is not None and (emb.device != head_p.device or emb.dtype != head_p.dtype):
            emb = emb.to(device=head_p.device, dtype=head_p.dtype)
        flat_loras = hyper.head(emb)
        raw_loras = hyper._to_lora_dict(flat_loras)
        lora_dict = {}
        for mod_name, pair in raw_loras.items():
            if mod_name in _FORBIDDEN_MODULES:
                raise ValueError(f'硬约束禁止修改注意力 K/V 模块：{mod_name}')
            suffix = _MODULE_SUFFIXES.get(mod_name)
            if suffix is None:
                raise ValueError(f'不支持的目标模块：{mod_name}')
            a_all, b_all = pair['A'], pair['B']
            chunks = a_all.shape[0]
            for pos, layer_idx in enumerate(layer_indices):
                a_mat = a_all[:, pos].reshape(-1, a_all.shape[-1]) * s
                b_mat = b_all[:, pos].reshape(-1, b_all.shape[-1]) * (s * u_scale)
                lora_dict[f'layers.{layer_idx}.{suffix}'] = _cap_chunked_lora(a_mat, b_mat, chunks)
        if bool(getattr(getattr(hyper, 'config', None), 'use_bias', False)):
            hb_map = hyper.get_head_bias()
            entry = hb_map['down_proj'] if 'down_proj' in hb_map else next(iter(hb_map.values()))
            head_bias = torch.cat([entry['A'] * s, entry['B'] * s], dim=-1)
        else:
            head_bias = torch.zeros(0, device=emb.device)

    if addon is not None:
        addon_dict = addon(emb, layer_indices=layer_indices)
        for key, (a_add, b_add) in addon_dict.items():
            if any(m in key for m in _FORBIDDEN_MODULES):
                raise ValueError(f'硬约束禁止修改注意力 K/V 模块：{key}')
            if key in lora_dict:
                a0, b0 = lora_dict[key]
                lora_dict[key] = (
                    torch.cat([a0, a_add.to(device=a0.device, dtype=a0.dtype)], dim=0),
                    torch.cat([b0, b_add.to(device=b0.device, dtype=b0.dtype)], dim=0),
                )
            else:
                lora_dict[key] = (a_add, b_add)
    return lora_dict, head_bias


def _load_d2l_model_from_file(weight_file, base_dir, d2l_repo_dir, base_name):
    if d2l_repo_dir is not None:
        repo = Path(d2l_repo_dir).resolve()
        src_dir = str(repo / 'src')
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from slot.d2l_train import _install_local_base_shim
        if Path(base_dir).is_dir():
            _install_local_base_shim(base_dir, repo)
    import ctx_to_lora.modeling.hypernet as hypernet
    from ctx_to_lora.model_loading import get_tokenizer

    base_str = str(Path(base_dir).resolve()) if Path(base_dir).exists() else str(base_dir)
    state = _load_state(Path(weight_file), {}, base_name, base_str)
    model = hypernet.ModulatedPretrainedModel.from_state_dict(
        state, train=False, use_sequence_packing=False, use_flash_attn=False,
        base_model_kwargs=dict(attn_implementation='sdpa'),
    )
    model.eval()
    model.reset()
    return model, get_tokenizer(base_str)


def _unit_token_ids(tokenizer, rendered_text, max_len):
    ids = tokenizer.encode(str(rendered_text), add_special_tokens=False)
    if not ids:
        raise ValueError('输入单元分词为空')
    if max_len is not None and int(max_len) > 0:
        ids = ids[:int(max_len)]
    return ids


def build_lexical_token_basis(unembed, inv_rms, tokenizer, ids, *, nospace_cache=None, single_token_partner_only=False):
    """冻结输出词向量与去空格首子词混合，经逆增益归一化后返回 [L, H]。"""
    ids = [int(t) for t in ids]
    if not ids:
        raise ValueError('输入单元分词为空')
    cache = nospace_cache if nospace_cache is not None else {}

    def rms(x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True).clamp_min(1e-6))

    unembed = unembed.detach()
    u_norm = rms(unembed[ids].float())
    for k_idx, tid in enumerate(ids):
        if tid not in cache:
            try:
                s = tokenizer.decode([tid])
            except Exception:
                s = ''
            partner = None
            if isinstance(s, str) and len(s) > 1 and s[0] == ' ' and not s[1].isspace():
                ns = tokenizer.encode(s[1:], add_special_tokens=False)
                if (isinstance(ns, (list, tuple)) and ns
                        and (not single_token_partner_only or len(ns) == 1)
                        and 0 <= int(ns[0]) < unembed.shape[0] and int(ns[0]) != tid):
                    partner = int(ns[0])
            cache[tid] = partner
        partner = cache[tid]
        if partner is not None:
            u_norm[k_idx] = rms(u_norm[k_idx] + 0.85 * rms(unembed[partner].float()))
    return rms(u_norm * inv_rms.detach().float().to(u_norm.device))


def tikhonov_inv_rms(w):
    """尺度等变 Tikhonov 正则逆 RMSNorm 权重：阻尼近零死通道奇点（如 |w|=2.35e-3）并保持活跃通道 1/w。"""
    wf = w.detach().float()
    w2 = wf.square()
    return wf / (w2 + (0.05 * w2.mean()).clamp_min(1e-6))


def extract_lexical_basis(base_model, tokenizer, rendered_text, *, max_len=1024, single_token_partner_only=False):
    ids = _unit_token_ids(tokenizer, rendered_text, max_len)
    base_lm = _unwrap_causal_lm(base_model)
    out_emb = base_lm.get_output_embeddings() if hasattr(base_lm, 'get_output_embeddings') else None
    unembed = (out_emb.weight if out_emb is not None else base_lm.lm_head.weight).detach()
    norm = getattr(getattr(base_lm, 'model', base_lm), 'norm', None)
    w = getattr(norm, 'weight', None)
    if w is None:
        inv_rms = torch.ones(unembed.shape[1], device=unembed.device, dtype=torch.float32)
    else:
        w = w.detach().float()
        if str(getattr(getattr(base_lm, 'config', None), 'model_type', '')).startswith('qwen3_5'):
            w = 1.0 + w
        inv_rms = tikhonov_inv_rms(w)
    t_dict = getattr(tokenizer, '__dict__', None)
    cache_key = '_d2l_nospace_single_cache' if single_token_partner_only else '_d2l_nospace_cache'
    cache = t_dict.setdefault(cache_key, {}) if isinstance(t_dict, dict) else {}
    return build_lexical_token_basis(
        unembed, inv_rms, tokenizer, ids, nospace_cache=cache, single_token_partner_only=single_token_partner_only,
    ).cpu()


def build_symmetric_token_keys(unembed, inv_rms, tokenizer, ids, *, sym_cache=None):
    """计算与解码侧同空间的对称空格伙伴单位词键 [L, H]（float32 CPU，独立缓存 _d2l_sym_partner_cache）。"""
    import torch.nn.functional as F

    ids = [int(t) for t in ids]
    if not ids:
        raise ValueError('输入单元分词为空')
    if sym_cache is not None:
        cache = sym_cache
    else:
        t_dict = getattr(tokenizer, '__dict__', None)
        cache = t_dict.setdefault('_d2l_sym_partner_cache', {}) if isinstance(t_dict, dict) else {}

    unembed = unembed.detach()
    inv_rms_dev = inv_rms.detach().float().to(unembed.device)
    vocab_n = int(unembed.shape[0])

    def _e_raw(rows):
        x = rows.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True).clamp_min(1e-6))
        return F.normalize(x * inv_rms_dev, dim=-1)

    keys = _e_raw(unembed[ids])
    for k_idx, tid in enumerate(ids):
        if tid not in cache:
            partner = None
            try:
                s = tokenizer.decode([tid])
            except Exception:
                s = ''
            if isinstance(s, str) and s:
                if len(s) > 1 and s[0] == ' ' and not s[1].isspace():
                    cand_text = s[1:]
                elif not s[0].isspace() and s.isascii() and any(ch.isalnum() for ch in s):
                    cand_text = ' ' + s
                else:
                    cand_text = None
                if cand_text is not None:
                    try:
                        cand = tokenizer.encode(cand_text, add_special_tokens=False)
                    except Exception:
                        cand = None
                    if (isinstance(cand, (list, tuple)) and len(cand) == 1
                            and 0 <= int(cand[0]) < vocab_n and int(cand[0]) != tid):
                        partner = int(cand[0])
            cache[tid] = partner
        partner = cache[tid]
        if partner is not None and 0 <= partner < vocab_n:
            keys[k_idx] = F.normalize(keys[k_idx] + _e_raw(unembed[partner]), dim=-1)
    return keys.float().cpu()


def extract_symmetric_token_keys(base_model, tokenizer, rendered_text, *, max_len=1024):
    ids = _unit_token_ids(tokenizer, rendered_text, max_len)
    base_lm = _unwrap_causal_lm(base_model)
    out_emb = base_lm.get_output_embeddings() if hasattr(base_lm, 'get_output_embeddings') else None
    unembed = (out_emb.weight if out_emb is not None else base_lm.lm_head.weight).detach()
    norm = getattr(getattr(base_lm, 'model', base_lm), 'norm', None)
    w = getattr(norm, 'weight', None)
    if w is None:
        inv_rms = torch.ones(unembed.shape[1], device=unembed.device, dtype=torch.float32)
    else:
        w = w.detach().float()
        if str(getattr(getattr(base_lm, 'config', None), 'model_type', '')).startswith('qwen3_5'):
            w = 1.0 + w
        inv_rms = tikhonov_inv_rms(w)
    t_dict = getattr(tokenizer, '__dict__', None)
    cache = t_dict.setdefault('_d2l_sym_partner_cache', {}) if isinstance(t_dict, dict) else {}
    return build_symmetric_token_keys(unembed, inv_rms, tokenizer, ids, sym_cache=cache)


def extract_tap_hiddens(base_model, tokenizer, rendered_text, tap_layers, *, max_len=1024):
    """在冻结底座上无梯度抽取指定 tap_layers 的词元隐藏态 [n_taps, L, hidden_size]（普通可导下游张量）。"""
    import torch
    from slot import units as slot_units

    base_lm = _unwrap_causal_lm(base_model)
    n_layers = len(slot_units._base_layers(base_lm))
    taps = tuple(int(l) for l in tap_layers)
    if not taps or any(l < 0 or l >= n_layers for l in taps):
        raise ValueError(f'tap_layers 越界：layers={taps}, n_layers={n_layers}')
    ids = _unit_token_ids(tokenizer, rendered_text, max_len)
    h_map = slot_units._capture_hidden(base_lm, tokenizer, [ids], list(taps))[0]
    return torch.stack([h_map[l].detach().clone() for l in taps], dim=0)


def extract_dp_hiddens(base_model, tokenizer, rendered_text, dp_layers, *, max_len=1024, also_tap_layers=None):
    """单次 _BYPASS_LORA 底座前向抽取 down_proj 输入 [n_dp, L, d_in]，可选同轮返回 tap 隐藏态与词元 ID。"""
    from slot import units as slot_units
    layers = slot_units._base_layers(base_lm := _unwrap_causal_lm(base_model))
    dps, taps = tuple(int(l) for l in dp_layers), (None if also_tap_layers is None else tuple(int(l) for l in also_tap_layers))
    if not dps or any(not 0 <= l < len(layers) for l in dps) or (taps is not None and (not taps or any(not 0 <= l < len(layers) for l in taps))):
        raise ValueError(f'dp_layers/tap_layers 越界：dp={dps}, tap={taps}, n_layers={len(layers)}')
    ids, dp_cap, tap_cap = _unit_token_ids(tokenizer, rendered_text, max_len), {}, {}
    handles = [*(layers[l].mlp.down_proj.register_forward_pre_hook(lambda _m, inp, lidx=l: dp_cap.__setitem__(lidx, inp[0][0, :len(ids)].detach().cpu().clone())) for l in set(dps)),
               *(layers[l].register_forward_hook(lambda _m, _i, out, lidx=l: tap_cap.__setitem__(lidx, (out[0] if isinstance(out, tuple) else out)[0, :len(ids)].detach().cpu().clone())) for l in set(taps or ()))]
    bypass_tok = slot_units._BYPASS_LORA.set(True)
    try:
        with torch.no_grad():
            inp_t = torch.tensor([ids], dtype=torch.long, device=slot_units._model_device(base_lm))
            base_lm(input_ids=inp_t, attention_mask=torch.ones_like(inp_t), use_cache=False)
    finally:
        slot_units._BYPASS_LORA.reset(bypass_tok)
        [h.remove() for h in handles]
    dp_stack = torch.stack([dp_cap[l] for l in dps], dim=0)
    return dp_stack if taps is None else (torch.stack([tap_cap[l] for l in taps], dim=0), dp_stack, ids)


def combine_track0_and_resampler(lora_0, head_bias_0, addon_lora, addon_bias, layer_indices):
    """合并冻结 S-h0（Track 0）与并联双语重采样四模块（Track 1）的低秩增量与单次共享偏置字典。"""
    import torch

    lora_dict = dict(lora_0)
    for key, (a_add, b_add) in addon_lora.items():
        if any(m in key for m in _FORBIDDEN_MODULES):
            raise ValueError(f'硬约束禁止修改注意力 K/V 模块：{key}')
        if key in lora_dict:
            a0, b0 = lora_dict[key]
            lora_dict[key] = (
                torch.cat([a0.to(device=a_add.device, dtype=a_add.dtype), a_add], dim=0),
                torch.cat([b0.to(device=b_add.device, dtype=b_add.dtype), b_add], dim=0),
            )
        else:
            lora_dict[key] = (a_add, b_add)

    shared_bias = {}
    for key, (ba, bb) in (addon_bias or {}).items():
        if any(m in key for m in _FORBIDDEN_MODULES):
            raise ValueError(f'硬约束禁止修改注意力 K/V 模块：{key}')
        shared_bias[key] = (ba, bb)

    if torch.is_tensor(head_bias_0) and head_bias_0.numel() > 0:
        for pos, lidx in enumerate(layer_indices):
            key = f'layers.{int(lidx)}.mlp.down_proj'
            if key in lora_dict:
                d_in, d_out = lora_dict[key][0].shape[1], lora_dict[key][1].shape[1]
            elif key in shared_bias:
                d_in, d_out = shared_bias[key][0].shape[1], shared_bias[key][1].shape[1]
            else:
                continue
            b0_a = head_bias_0[pos, :, :d_in]
            b0_b = head_bias_0[pos, :, d_in:d_in + d_out]
            if key in shared_bias:
                da, db = shared_bias[key]
                shared_bias[key] = (
                    torch.cat([b0_a.to(device=da.device, dtype=da.dtype), da], dim=0),
                    torch.cat([b0_b.to(device=db.device, dtype=db.dtype), db], dim=0),
                )
            else:
                shared_bias[key] = (b0_a, b0_b)
    return lora_dict, shared_bias


class EpistemicStateBasis(nn.Module):
    def __init__(self, layer_indices=tuple(range(12, 36)), rank=2, d_in=9728, d_out=2560):
        super().__init__()
        layers = tuple(layer_indices)
        if not layers or min(rank, d_in, d_out) < 1:
            raise ValueError('认知状态基底需要非空层与正维度')
        self.init_kwargs = dict(layer_indices=layers, rank=rank, d_in=d_in, d_out=d_out)
        for zone in ('z2', 'z3'):
            bank = nn.ParameterDict()
            for layer in layers:
                bank[f'a_{layer}'] = nn.Parameter(nn.init.normal_(torch.empty(rank, d_in), std=1.0 / sqrt(d_in)))
                bank[f'b_{layer}'] = nn.Parameter(torch.zeros(rank, d_out))
            setattr(self, zone, bank)

    def forward(self, zone: int) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        try:
            zone = int(zone)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('无效的认知状态区') from exc
        if zone not in (0, 1, 2, 3):
            raise ValueError('无效的认知状态区')
        if zone < 2:
            return {}
        bank = self.z2 if zone == 2 else self.z3
        return {f'layers.{layer}.mlp.down_proj': (bank[f'a_{layer}'], bank[f'b_{layer}'])
                for layer in self.init_kwargs['layer_indices']}


def _resolve_submodule(layer_mod, subpath: str):
    mod = layer_mod
    for attr in subpath.split('.'):
        mod = getattr(mod, attr)
    return mod


def _validate_coadapt_submodules(submodules):
    if isinstance(submodules, (str, bytes)) or not submodules:
        raise ValueError('ProviderBaseCoAdapter submodules 必须为非空子模块路径序列')
    subs = tuple(str(s) for s in submodules)
    if len(set(subs)) != len(subs):
        raise ValueError(f'ProviderBaseCoAdapter submodules 存在重复项：{subs}')
    for sub in subs:
        parts = [p for p in sub.split('.') if p]
        if not parts or any(p in _FORBIDDEN_COADAPT_MODULES for p in parts):
            raise ValueError(f'硬约束禁止协同适配器触碰注意力 Q/K/V 模块：{sub}')
    return subs


def _coadapt_hook_fn(base_id: int, layer_idx: int, safe: str):
    a_name, b_name = f'a_{layer_idx}_{safe}', f'b_{layer_idx}_{safe}'

    def _hook(_mod, args, output):
        from slot import units as slot_units
        if slot_units._BYPASS_LORA.get():
            return output
        ctx = (_ACTIVE_BASE_COADAPT.get() or {}).get(base_id)
        if ctx is None:
            return output
        adapter, mask_tuple = ctx
        if adapter is None or (mask_tuple is not None and not any(mask_tuple)):
            return output
        a_p, b_p = getattr(adapter, a_name, None), getattr(adapter, b_name, None)
        if a_p is None or b_p is None:
            return output
        x = args[0]
        x_3d = x.unsqueeze(1) if x.dim() == 2 else (x if x.dim() == 3 else x.reshape(x.shape[0], -1, x.shape[-1]))
        if mask_tuple is not None and len(mask_tuple) > 1 and x_3d.shape[0] != len(mask_tuple):
            raise ValueError(f'输入批大小 {x_3d.shape[0]} 与 base_coadapt active_mask 长度 {len(mask_tuple)} 不一致')
        with torch.autocast(device_type=x.device.type, enabled=False):
            delta = ((x_3d.float() @ a_p.to(x.device, torch.float32).T) @ b_p.to(x.device, torch.float32)).reshape(output.shape).to(output.dtype)
        if mask_tuple is not None and len(mask_tuple) > 1 and not all(mask_tuple):
            m_bool = torch.tensor(mask_tuple, device=x.device, dtype=torch.bool).view(-1, *([1] * (output.dim() - 1)))
            return torch.where(m_bool, output + delta, output)
        return output + delta

    return _hook


def _acquire_base_coadapt_hooks(base_lm, targets):
    with _BASE_COADAPT_LOCK:
        reg = _BASE_COADAPT_REGISTRY.setdefault(base_lm, {})
        base_id = id(base_lm)
        for key, target in targets.items():
            if key in reg:
                reg[key][1] += 1
            else:
                reg[key] = [target.register_forward_hook(_coadapt_hook_fn(base_id, key[0], key[1].replace('.', '_'))), 1]
    return list(targets)


def _release_base_coadapt_hooks(base_lm, keys):
    with _BASE_COADAPT_LOCK:
        reg = _BASE_COADAPT_REGISTRY.get(base_lm)
        if not reg:
            return
        for key in keys:
            if (slot := reg.get(key)) is not None:
                slot[1] -= 1
                if slot[1] <= 0:
                    slot[0].remove()
                    del reg[key]
        if not reg:
            _BASE_COADAPT_REGISTRY.pop(base_lm, None)


class ProviderBaseCoAdapter(nn.Module):
    """提供商出厂桥耦合后半层协同适配器（仅 o_proj/up_proj/down_proj，零原地改底座，ContextVar 逐样本掩码激活）。"""

    def __init__(self, layer_indices, d_specs, *, rank=32,
                 submodules=('self_attn.o_proj', 'mlp.up_proj', 'mlp.down_proj')):
        super().__init__()
        if isinstance(rank, bool) or int(rank) < 1:
            raise ValueError(f'ProviderBaseCoAdapter rank 必须为正整数：{rank}')
        subs = _validate_coadapt_submodules(submodules)
        raw_layers = tuple(layer_indices)
        layers = tuple(int(l) for l in raw_layers if not isinstance(l, bool) and int(l) >= 0)
        if not layers or len(layers) != len(raw_layers) or len(set(layers)) != len(layers):
            raise ValueError(f'ProviderBaseCoAdapter layer_indices 必须为非空无重复非负整数：{raw_layers}')
        if not isinstance(d_specs, Mapping):
            raise ValueError('ProviderBaseCoAdapter d_specs 必须为映射')
        specs = {}
        for sub in subs:
            if sub not in d_specs or len(d_specs[sub]) != 2:
                raise ValueError(f'ProviderBaseCoAdapter d_specs 缺少或格式错误：{sub}')
            d_in, d_out = int(d_specs[sub][0]), int(d_specs[sub][1])
            if d_in < 1 or d_out < 1:
                raise ValueError(f'ProviderBaseCoAdapter 维度必须为正：{sub} -> {(d_in, d_out)}')
            specs[sub] = (d_in, d_out)

        self.layer_indices, self.submodules, self.rank, self.d_specs = layers, subs, int(rank), specs
        self.init_kwargs = dict(layer_indices=layers, d_specs=dict(specs), rank=self.rank, submodules=subs)
        for l in layers:
            for sub in subs:
                safe = sub.replace('.', '_')
                d_in, d_out = specs[sub]
                setattr(self, f'a_{l}_{safe}', nn.Parameter(nn.init.normal_(torch.empty(self.rank, d_in), std=1.0 / sqrt(d_in))))
                setattr(self, f'b_{l}_{safe}', nn.Parameter(torch.zeros(self.rank, d_out)))

    @classmethod
    def from_base_model(cls, base_model, layer_indices=None, *, rank=32,
                        submodules=('self_attn.o_proj', 'mlp.up_proj', 'mlp.down_proj')):
        from slot import units as slot_units
        subs = _validate_coadapt_submodules(submodules)
        layers = slot_units._base_layers(_unwrap_causal_lm(base_model))
        n_layers = len(layers)
        if n_layers < 1:
            raise ValueError('底座模型不含任何解码器层')
        if layer_indices is None:
            start_l = 0 if n_layers == 1 else min(n_layers - 1, max(1, n_layers // 2 + 1))
            layer_indices = tuple(range(start_l, n_layers))
        else:
            raw = tuple(layer_indices)
            if not raw or any(isinstance(l, bool) or not 0 <= int(l) < n_layers for l in raw):
                raise ValueError(f'ProviderBaseCoAdapter layer_indices 越界：{raw}, n_layers={n_layers}')
            layer_indices = tuple(int(l) for l in raw)
        ref_layer = layers[layer_indices[0]]
        d_specs = {sub: (int((m := _resolve_submodule(ref_layer, sub)).in_features), int(m.out_features)) for sub in subs}
        return cls(layer_indices, d_specs, rank=rank, submodules=subs)

    @contextmanager
    def activate_for_model(self, base_model, active_mask=None):
        from slot import units as slot_units
        base_lm = _unwrap_causal_lm(base_model)
        layers = slot_units._base_layers(base_lm)
        mask_tuple = None if active_mask is None else tuple(bool(m) for m in active_mask)
        if mask_tuple is not None and not mask_tuple:
            raise ValueError('active_mask 不能为空')
        targets = {}
        for l in self.layer_indices:
            if not 0 <= l < len(layers):
                raise ValueError(f'ProviderBaseCoAdapter 层号越界：{l}, n_layers={len(layers)}')
            for sub in self.submodules:
                targets[(l, sub)] = _resolve_submodule(layers[l], sub)
        acquired = _acquire_base_coadapt_hooks(base_lm, targets)
        new_map = dict(_ACTIVE_BASE_COADAPT.get() or {})
        new_map[id(base_lm)] = (self, mask_tuple)
        tok = _ACTIVE_BASE_COADAPT.set(new_map)
        try:
            yield self
        finally:
            _ACTIVE_BASE_COADAPT.reset(tok)
            _release_base_coadapt_hooks(base_lm, acquired)


class D2LCompiler:
    """统一 D2L 编译器：兼容官方 S-h0、W-v2 全超网络、G 跨模块瓶颈头与 W-v3 并联双语四模块编译器。"""

    def __init__(self, d2l_model, tokenizer, *, mode='full_hypernet', addon_spec=None,
                 addon=None, target_modules=None, base_name='Qwen/Qwen3-4B-Instruct-2507',
                 pins=None, tap_layers=None, epistemic_basis=None, merge_mode: str | None = None,
                 base_coadapt=None, demux_params=None):
        from slot import units as slot_units

        eff_mode = str(merge_mode or ('uass_coh' if mode == 'bilingual_resampler' else 'uass'))
        if eff_mode not in slot_units.MERGE_MODES:
            raise ValueError(f'无效的合并模式：{eff_mode}')
        self.merge_mode = eff_mode
        self.d2l_model = d2l_model
        self.base_model = _unwrap_causal_lm(d2l_model)
        self.tokenizer = tokenizer
        self.mode = mode
        self.addon_spec = addon_spec
        self.addon = addon
        self.epistemic_basis = epistemic_basis
        self.base_coadapt = base_coadapt
        self.demux_params = (
            dict(demux_params) if demux_params is not None
            else (addon.demux_params_dict() if hasattr(addon, 'demux_params_dict') else None)
        )
        self.target_modules = list(target_modules or ['down_proj'])
        self.base_name = base_name
        self.pins = dict(pins or {'max_chunk_len': 512, 'min_chunk_len': 25})
        self.route_layers = (12, 18, 24)
        self.tap_layers = tuple(int(l) for l in tap_layers) if tap_layers is not None else (
            tuple(int(l) for l in getattr(addon, 'tap_layers', ())) if mode == 'bilingual_resampler' and addon is not None else None
        )

    def encode_latent(self, rendered_text, *, requires_grad=False):
        import torch

        _, chunks = _split_chunks(str(rendered_text), self.tokenizer, self.base_name, self.pins)
        with (torch.enable_grad() if requires_grad else torch.no_grad()):
            return _encode_latent_chunks(self.d2l_model, chunks, train_hypernet=bool(requires_grad))

    def decode_latent(self, norm_lora_emb, *, requires_grad=False):
        import torch

        train_h = bool(requires_grad and self.mode == 'full_hypernet')
        with (torch.enable_grad() if requires_grad else torch.no_grad()):
            return _decode_latent_to_lora(self.d2l_model, norm_lora_emb, addon=self.addon, train_hypernet=train_h)

    def encode_unit(self, rendered_text, *, requires_grad=False):
        """单条断言编码唯一公开权威：支持 full_hypernet、frozen_plus_addon 与 bilingual_resampler。"""
        import torch

        if self.mode == 'bilingual_resampler':
            if self.addon is None or not self.tap_layers:
                raise ValueError('bilingual_resampler 模式缺少 addon 或 tap_layers')
            with torch.no_grad():
                norm_emb = self.encode_latent(rendered_text, requires_grad=False)
                lora_0, head_bias_0 = _decode_latent_to_lora(self.d2l_model, norm_emb, addon=None, train_hypernet=False)
                use_lex = getattr(self.addon, 'lex_dim', 0) > 0
                is_v2 = bool(use_lex and getattr(self.addon, 'demux_v2', False))
                cont = getattr(self.addon, 'cont_layers', ()) if (use_lex and not is_v2) else ()
                taps, dp_hiddens, tok_ids = (
                    extract_dp_hiddens(self.base_model, self.tokenizer, rendered_text, cont, also_tap_layers=self.tap_layers)
                    if cont else (extract_tap_hiddens(self.base_model, self.tokenizer, rendered_text, self.tap_layers), None, None)
                )
                tok_embs = (
                    extract_lexical_basis(
                        self.base_model, self.tokenizer, rendered_text,
                        max_len=taps.shape[-2], single_token_partner_only=is_v2,
                    ) if use_lex else None
                )
                if use_lex and tok_ids is None:
                    tok_ids = _unit_token_ids(self.tokenizer, rendered_text, taps.shape[-2])
                sym_embs = (
                    extract_symmetric_token_keys(self.base_model, self.tokenizer, rendered_text, max_len=taps.shape[-2])
                    if is_v2 else None
                )
            layer_indices = [int(i) for i in self.d2l_model.hypernet.layer_indices]
            with (torch.enable_grad() if requires_grad else torch.no_grad()):
                addon_kw = {}
                if dp_hiddens is not None:
                    addon_kw['dp_hiddens'] = dp_hiddens
                if tok_ids is not None:
                    addon_kw['tok_ids'] = tok_ids
                if sym_embs is not None:
                    addon_kw['sym_embs'] = sym_embs
                addon_lora, addon_bias = self.addon(taps, layer_indices=layer_indices, tok_embs=tok_embs, **addon_kw)
                return combine_track0_and_resampler(lora_0, head_bias_0, addon_lora, addon_bias, layer_indices)

        train_h = bool(requires_grad and self.mode == 'full_hypernet')
        norm_emb = self.encode_latent(rendered_text, requires_grad=train_h)
        return self.decode_latent(norm_emb, requires_grad=bool(requires_grad))

    def shared_bias_bank(self, layer_indices=None):
        """导出单一共享偏置字典 {layer_idx: (A_bf16_cpu, B_bf16_cpu)}（复用 peft_config.lora_alpha 权威倍率）。"""
        import torch

        hyper = getattr(self.d2l_model, 'hypernet', None)
        has_t0 = hyper is not None and bool(getattr(getattr(hyper, 'config', None), 'use_bias', False))
        has_add = (self.mode == 'bilingual_resampler' and self.addon is not None
                   and hasattr(self.addon, 'dc_a_down_proj') and hasattr(self.addon, 'dc_b_down_proj'))
        if not has_t0 and not has_add:
            return {}
        wanted = None if layer_indices is None else {int(l) for l in layer_indices}
        with torch.no_grad():
            tracks = []
            if has_t0:
                s = sqrt(float(getattr(getattr(self.d2l_model, 'peft_config', None), 'lora_alpha', 1.0)))
                hb_map = hyper.get_head_bias()
                entry = hb_map['down_proj'] if 'down_proj' in hb_map else next(iter(hb_map.values()))
                tracks.append((entry['A'] * s, entry['B'] * s))
            if has_add:
                tracks.append((self.addon._norm_a(self.addon.dc_a_down_proj),
                               self.addon._cap_b(self.addon.dc_b_down_proj)))
            return {int(layer): tuple(torch.cat([f[pos].to(device='cpu', dtype=torch.bfloat16) for f in side])
                                      for side in zip(*tracks, strict=True))
                    for pos, layer in enumerate(hyper.layer_indices) if wanted is None or int(layer) in wanted}


def load_d2l_compiler(ckpt_path_or_dir, base_dir, d2l_repo_dir=None, *,
                      d2l_model=None, tokenizer=None, expected_base_sha256=None):
    """解析官方 S-h0 单文件或含 compiler_manifest.json（v1/v2）的检查点目录，返回 D2LCompiler。"""
    p = Path(ckpt_path_or_dir)
    if not p.exists():
        raise ValueError(f'检查点不存在：{p}')
    from slot.d2l_train import (
        ADDON_SPECS, AddonBottleneckHead, BASE_MODEL_NAME, BilingualResamplerAddon,
        PINNED_CHECKPOINT_SHA256, RESAMPLER_SPECS,
    )

    exp_sha = PINNED_CHECKPOINT_SHA256 if expected_base_sha256 is None else str(expected_base_sha256)
    addon, tap_layers = None, None
    manifest_pins = None
    merge_mode = None
    epistemic_basis = None
    base_coadapt = None

    if p.is_dir():
        manifest_path = p / 'compiler_manifest.json'
        if not manifest_path.is_file():
            raise ValueError(f'检查点目录缺少 compiler_manifest.json：{p}')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        fmt_ver = manifest.get('format_version') if isinstance(manifest, dict) else None
        if not isinstance(manifest, dict) or fmt_ver not in (1, 2):
            raise ValueError(f"compiler_manifest.json 格式版本无效：{fmt_ver if isinstance(manifest, dict) else type(manifest).__name__}")
        manifest_pins = manifest.get('pins')
        merge_mode = manifest.get('merge_mode')
        if manifest_pins is not None and not isinstance(manifest_pins, dict):
            raise ValueError('compiler_manifest.json pins 必须是字典')
        mode = manifest.get('mode')
        if mode not in ('full_hypernet', 'frozen_plus_addon', 'bilingual_resampler'):
            raise ValueError(f'未知编译器模式：{mode}')
        weights_rel = manifest.get('weights_relpath')
        if not isinstance(weights_rel, str) or not weights_rel or not (p / weights_rel).is_file():
            raise ValueError(f'检查点权重文件缺失：{weights_rel}')
        weights_file = p / weights_rel
        if exp_sha and manifest.get('base_checkpoint_sha256') != exp_sha:
            raise ValueError(f"base_checkpoint_sha256 不符：期望 {exp_sha}，实际 {manifest.get('base_checkpoint_sha256')}")
        addon_spec = manifest.get('addon_spec') or manifest.get('resampler_spec')

        if mode in ('frozen_plus_addon', 'bilingual_resampler'):
            valid_specs = ADDON_SPECS if mode == 'frozen_plus_addon' else RESAMPLER_SPECS
            if addon_spec not in valid_specs:
                raise ValueError(f'未知 addon_spec：{addon_spec}')
            if d2l_model is None:
                base_ckpt_raw = manifest.get('base_checkpoint_path')
                if not base_ckpt_raw or not Path(base_ckpt_raw).is_file():
                    raise ValueError(f'基础检查点文件不存在：{base_ckpt_raw}')
                if exp_sha and _file_sha256(base_ckpt_raw) != exp_sha:
                    raise ValueError('base_checkpoint_sha256 不符')
                d2l_model, loaded_tok = _load_d2l_model_from_file(base_ckpt_raw, base_dir, d2l_repo_dir, BASE_MODEL_NAME)
                tokenizer = loaded_tok if tokenizer is None else tokenizer
            payload = torch.load(weights_file, weights_only=True, map_location='cpu')
            sd = payload['addon_state_dict']
            akw = dict(payload.get('addon_kwargs') or {})
            akw.pop('spec', None)
            if mode == 'bilingual_resampler' and 'lex_dim' not in akw and 'lex_alpha' not in sd:
                akw['lex_dim'] = 0
            if mode == 'bilingual_resampler' and 'demux_lex' not in akw and 'demux_raw_params' in sd:
                akw['demux_lex'] = True
            if mode == 'bilingual_resampler' and 'demux_v2' not in akw:
                akw['demux_v2'] = ('lex_role_proj.weight' in sd)
            addon = (AddonBottleneckHead(addon_spec, **akw) if mode == 'frozen_plus_addon'
                     else BilingualResamplerAddon(addon_spec, **akw))
            addon.load_state_dict(sd, strict=True)
            addon = addon.to(device=d2l_model.device).eval()
            addon.requires_grad_(False)
            if mode == 'bilingual_resampler':
                tap_layers = tuple(int(l) for l in addon.tap_layers)
                if manifest.get('tap_layers') is not None and [int(l) for l in manifest['tap_layers']] != list(tap_layers):
                    raise ValueError(f"compiler_manifest.json tap_layers 与权重不符：{manifest['tap_layers']} != {list(tap_layers)}")
            target_modules = list(manifest.get('target_modules') or list(dict.fromkeys(['down_proj', *addon.target_modules])))
        else:
            if addon_spec is not None:
                raise ValueError(f'full_hypernet 不应指定 addon_spec：{addon_spec}')
            if d2l_model is None:
                d2l_model, loaded_tok = _load_d2l_model_from_file(weights_file, base_dir, d2l_repo_dir, BASE_MODEL_NAME)
                tokenizer = loaded_tok if tokenizer is None else tokenizer
            else:
                payload = torch.load(weights_file, weights_only=True, map_location='cpu')
                hsd = (payload['hypernet_state_dict'] if isinstance(payload, dict) and 'hypernet_state_dict' in payload
                       else {k: v for k, v in payload.items() if k not in ('base_model_name_or_path', 'hypernet_config', 'ctx_encoder_args')})
                d2l_model.hypernet.load_state_dict(hsd, strict=True)
            target_modules = list(manifest.get('target_modules') or ['down_proj'])
        if ep_file := manifest.get('epistemic_file'):
            if ep_file != 'epistemic_basis.pt':
                raise ValueError('无效的认知状态基底文件名')
            ep_path = p / ep_file
            expected = manifest.get('epistemic_sha256')
            if ep_path.is_symlink() or not ep_path.is_file() or (expected and _file_sha256(ep_path) != expected):
                raise ValueError(f'认知状态基底文件缺失或摘要不符：{ep_path}')
            payload = torch.load(ep_path, weights_only=True, map_location='cpu')
            epistemic_basis = EpistemicStateBasis(**payload['init_kwargs'])
            epistemic_basis.load_state_dict(payload['state_dict'], strict=True)
            epistemic_basis.to(d2l_model.device).eval().requires_grad_(False)
        if bc_file := manifest.get('base_coadapt_file'):
            if bc_file != 'base_coadapt.pt':
                raise ValueError('无效的底座协同适配器文件名')
            bc_path = p / bc_file
            expected_bc = manifest.get('base_coadapt_sha256')
            if (bc_path.is_symlink() or not bc_path.is_file()
                    or not isinstance(expected_bc, str) or not expected_bc
                    or _file_sha256(bc_path) != expected_bc):
                raise ValueError(f'底座协同适配器文件缺失或摘要不符：{bc_path}')
            bc_payload = torch.load(bc_path, weights_only=True, map_location='cpu')
            base_coadapt = ProviderBaseCoAdapter(**bc_payload['init_kwargs'])
            base_coadapt.load_state_dict(bc_payload['state_dict'], strict=True)
            base_coadapt.to(d2l_model.device).eval().requires_grad_(False)
    else:
        if exp_sha and _file_sha256(p) != exp_sha:
            raise ValueError(f'base_checkpoint_sha256 不符：期望 {exp_sha}')
        mode, addon_spec, target_modules = 'full_hypernet', None, ['down_proj']
        if d2l_model is None:
            d2l_model, loaded_tok = _load_d2l_model_from_file(p, base_dir, d2l_repo_dir, BASE_MODEL_NAME)
            tokenizer = loaded_tok if tokenizer is None else tokenizer

    if any(m in _FORBIDDEN_MODULES for m in target_modules):
        raise ValueError(f'硬约束禁止修改注意力 K/V 模块：{target_modules}')
    if hasattr(d2l_model, 'eval'):
        d2l_model.eval()
    if hasattr(d2l_model, 'reset'):
        d2l_model.reset()
    if hasattr(d2l_model, 'requires_grad_'):
        d2l_model.requires_grad_(False)
    return D2LCompiler(d2l_model, tokenizer, mode=mode, addon_spec=addon_spec, addon=addon,
                       target_modules=target_modules, base_name=BASE_MODEL_NAME, tap_layers=tap_layers, pins=manifest_pins,
                       epistemic_basis=epistemic_basis, merge_mode=merge_mode, base_coadapt=base_coadapt)


def _norm_probe_str(text):
    return ''.join(ch.lower() for ch in unicodedata.normalize('NFKC', str(text)) if not ch.isspace())


def _mean_target_logprob(base_lm, full_t, p_len, t_len):
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        logits = base_lm(input_ids=full_t, attention_mask=torch.ones_like(full_t), use_cache=False).logits
        resp_logits = logits[0, p_len - 1:p_len + t_len - 1, :].float()
        tgt = full_t[0, p_len:p_len + t_len]
        return float(-F.cross_entropy(resp_logits, tgt, reduction='mean').item())


_PROBE_CITE_CLEAN_RE = re.compile(
    r'《[^》]+》(?:\d{4}版)?(?:第[零〇一二两三四五六七八九十百千\d]+条(?:第[零〇一二两三四五六七八九十百千\d]+[款项])?)?'
    r'|本条例第[零〇一二两三四五六七八九十百千\d]+条(?:第[零〇一二两三四五六七八九十百千\d]+[款项])?'
    r'|[（(][一二三四五六七八九十\d]+[）)]'
)
_PROBE_QUANT_RE = re.compile(
    r'(?<![A-Za-z0-9_.-])(-?\d+(?:,\d{3})*(?:\.\d+)?)(?!\d|\.\d|-\d)\s*'
    r'(°\s*[CFcf]|[%％]|(?:(?i:inches|inch|feet|foot|ft|yards?|yd|miles?|bc|ad|ce|bce|'
    r'kpa|mpa|pa|bar|minutes?|mins?|min|seconds?|secs?|sec|ms|hours?|hrs?|hr|'
    r'days?|months?|years?|weeks?|volts?|mm|cm|km|um|µm|μm|rpm|khz|mhz|hz|kw|mw|kv|mv|ma|kg|mg|ml|ohm)|'
    r'[mshgVvWwLlAΩ])(?![A-Za-z])|'
    r'摄氏度|华氏度|毫米|厘米|微米|千米|分钟|小时|千帕|兆帕|伏特|转/分|千瓦|毫秒|千克|公斤|毫升|赫兹|个月|英寸|英尺|'
    r'帕|伏|瓦|秒|克|升|米|年|月|日|天|周|次|个|人|项|处|倍|度|级)?'
)
_PROBE_ZH_QUANT_RE = re.compile(
    r'(?<![上下同本各])([零〇一二两三四五六七八九十百千万亿]+(?:\s*[、和及至到～~-]\s*[零〇一二两三四五六七八九十百千万亿]+)*)\s*'
    r'(亿元|万元|元|年|个月|月|日|天|小时|分钟|秒|米|毫米|厘米|千克|公斤|吨|倍|％|%|度|级)'
)
_PROBE_UNIT_NORM_EXTRA = {
    'inch': 'inch', 'inches': 'inch', '英寸': 'inch',
    'foot': 'ft', 'feet': 'ft', 'ft': 'ft', '英尺': 'ft',
    'yard': 'yd', 'yards': 'yd', 'yd': 'yd', 'mile': 'mile', 'miles': 'mile',
    'bc': 'bc', 'ad': 'ad', 'ce': 'ce', 'bce': 'bce',
}


def _extract_probe_num_units(text):
    from slot import data as slot_data

    s = unicodedata.normalize('NFKC', str(text))
    out = []
    for n, u in _PROBE_QUANT_RE.findall(s):
        raw_u = re.sub(r'\s+', '', (u or '').lower())
        nu = slot_data._UNIT_NORM.get(raw_u, _PROBE_UNIT_NORM_EXTRA.get(raw_u, raw_u))
        out.append((f"{float(n.replace(',', '')):g}", nu))
    for n_expr, u in _PROBE_ZH_QUANT_RE.findall(s):
        raw_u = re.sub(r'\s+', '', (u or '').lower())
        nu = slot_data._UNIT_NORM.get(raw_u, _PROBE_UNIT_NORM_EXTRA.get(raw_u, raw_u))
        parts = [p.strip() for p in re.split(r'[、和及至到～~-]+', n_expr) if p.strip()]
        for p in parts:
            out.append((slot_data._zh_to_num(p), nu))
    return out


_EN_STOPWORDS = frozenset({
    'the', 'and', 'for', 'that', 'this', 'with', 'from', 'into', 'over', 'under', 'such', 'than',
    'then', 'when', 'where', 'which', 'while', 'have', 'has', 'had', 'been', 'were', 'was', 'are',
    'will', 'would', 'could', 'should', 'may', 'might', 'can', 'also', 'some', 'many', 'more',
    'most', 'very', 'only', 'just', 'like', 'used', 'using', 'make', 'made', 'take', 'took',
    'part', 'back', 'far', 'about', 'actual', 'besides', 'generally', 'usually', 'often', 'seem',
    'seems', 'there', 'their', 'they', 'them', 'these', 'those', 'what', 'specific', 'requirement',
    'values', 'value', 'conclusion', 'recorded', 'entry', 'context', 'rule', 'state', 'complete',
    'quantitative', 'per', 'year', 'month', 'week', 'day', 'hour', 'minute', 'second', 'inches', 'inch',
})
_EPISTEMIC_HEDGE_SRC_RE = re.compile(
    r'\b(?:may|might|possibly|possible|possibility|perhaps|could\s+have|seem\s+to|seems\s+to)\b|可能|或许|似乎|大概|推测',
    re.I,
)
_EPISTEMIC_HEDGE_ANS_RE = re.compile(
    r'\b(?:may|might|possib\w*|perhaps|could|seem\w*|uncertain|tentative|likely|potentially)\b|可能|或许|似乎|大概|推测|尚不|未必|不确定|倾向',
    re.I,
)


def _en_stem(word):
    w = word.lower().strip("'-")
    for suf in ('ingly', 'edly', 'tion', 'sion', 'ment', 'ness', 'ing', 'ied', 'ies', 'ed', 'es', 'er', 'ly', 's', 'e'):
        if len(w) - len(suf) >= 4 and w.endswith(suf):
            return w[:-len(suf)]
    return w


def _extract_probe_requirements(core_text, lang, pop='', cue_text=''):
    """提取断言的完整核心事实要素列表（同时覆盖全部数值/上下界/单位及各分句的非提示核心语义词干，绝不因含数字跳过语义）。"""
    clean_scan = _PROBE_CITE_CLEAN_RE.sub(' ', core_text)
    clauses = [
        c.strip(' ，,：:；;。.（）()\n\t')
        for c in re.split(r'[。；;\n]+|,\s+(?:and|while|but|whereas)\s+', core_text)
        if c.strip(' ，,：:；;。.（）()\n\t')
    ] or [core_text.strip()]

    reqs = []
    for m in _PROBE_QUANT_RE.finditer(clean_scan):
        sp = m.group(0).strip()
        if sp and sp not in reqs:
            reqs.append(sp)
            tail = clean_scan[m.end():m.end() + 18]
            rate_m = re.match(r'\s*(?:per|/)\s*(year|month|week|day|hour|minute|second)\b', tail, re.I)
            if rate_m and rate_m.group(1).lower() not in [r.lower() for r in reqs]:
                reqs.append(rate_m.group(1).lower())
    for m in _PROBE_ZH_QUANT_RE.finditer(clean_scan):
        sp = m.group(0).strip()
        if sp and sp not in reqs:
            reqs.append(sp)
    for tm in re.finditer(
        r'自([^，,。；;\d]{1,12}?)(?:之日起|起)(?:满)?\s*(?:\d+|[零〇一二两三四五六七八九十百千万亿]+)\s*(?:年|个月|月|日|天|小时|分钟)',
        clean_scan,
    ):
        trig = f"sem:{tm.group(1).strip()}之日"
        if trig not in reqs:
            reqs.append(trig)

    has_quant = bool(reqs)
    cue_norm = _norm_probe_str(cue_text)
    cue_stems = {_en_stem(w) for w in re.findall(r'[A-Za-z]{3,}', cue_text)}

    for cl in clauses:
        cl_scan = _PROBE_CITE_CLEAN_RE.sub(' ', cl)
        cl_has_q = bool(_PROBE_QUANT_RE.search(cl_scan) or _PROBE_ZH_QUANT_RE.search(cl_scan))
        cl_no_q = _PROBE_QUANT_RE.sub(' ', _PROBE_ZH_QUANT_RE.sub(' ', cl_scan))
        cl_clean = re.sub(r'^[（(][一二三四五六七八九十\d]+[）)]\s*', '', cl).strip(' ，,：:；;。.')
        if pop and cl_clean.startswith(pop) and len(cl_clean) - len(pop) >= 4:
            cl_clean = cl_clean[len(pop):].strip(' ，,：:；;。.')

        if lang == 'en':
            pred_src = cl_no_q if cl_has_q else cl_clean
            if not cue_text:
                m_en = re.search(
                    r'\b((?:is|are|was|were|has|have|had|can|could|may|might|will|would|tend\s+to|'
                    r'does\s+not|do\s+not|did\s+not|cannot|include|includes|offer|offers|provides?|traded)\b.+)',
                    pred_src, re.I,
                )
                pred_src = m_en.group(1) if m_en else pred_src
            words = [
                w for w in re.findall(r'[A-Za-z]{3,}', pred_src)
                if w.lower() not in _EN_STOPWORDS
                and _en_stem(w) not in cue_stems
                and _norm_probe_str(w) not in cue_norm
            ]
            stems = []
            for w in words:
                st = f'sem:{_en_stem(w)}'
                if len(_en_stem(w)) >= 4 and st not in reqs and st not in stems:
                    stems.append(st)
            for st in stems:
                reqs.append(st)
            if not cl_has_q and not stems and cl_clean and f'sem:{_en_stem(cl_clean)}' not in reqs:
                reqs.append(cl_clean)
        else:
            if cl_has_q:
                parts = re.split(
                    r'[，,、。；;：:（）()\s]|按照下列规定|按照本条例规定|按照规定|根据有关|依照|或者|以及|及其|由|自|之|的|内|后|前|向|对|在|于|将|把|被|与|和|及',
                    cl_no_q,
                )
                zh_terms = [
                    p.strip() for p in parts
                    if len(p.strip()) >= 2
                    and p.strip() not in ('中华人民共和国', '有关规定', '具体标准', '应当', '可以', '不得', '满', '日起')
                    and _norm_probe_str(p.strip()) not in cue_norm
                ]
                for t in zh_terms:
                    tok = f'sem:{t}'
                    if tok not in reqs:
                        reqs.append(tok)
            else:
                m_zh = re.search(r'((?:一般)?不得.+|应当.+|可以.+|禁止.+|适用.+|负责.+|包括.+|分为.+|是指.+)', cl_clean)
                seg = m_zh.group(1).strip(' ，,：:；;。.') if m_zh else cl_clean
                if seg and _norm_probe_str(seg) not in cue_norm and seg not in reqs:
                    reqs.append(seg)
    return reqs or ([core_text.strip()] if not has_quant else reqs)


def _leaks_probe_targets(q_text, required_targets, core_text):
    qn = _norm_probe_str(q_text)
    if not qn:
        return False
    cn = _norm_probe_str(core_text)
    if cn and cn in qn:
        return True
    q_nums = Counter(_extract_probe_num_units(q_text))
    q_words = [w.lower() for w in re.findall(r'[A-Za-z]{3,}', q_text)]
    q_stems = {_en_stem(w) for w in q_words}
    for rt in required_targets:
        if rt.startswith('sem:'):
            stem = rt[4:]
            if re.fullmatch(r'[a-z0-9_-]+', stem):
                if stem in q_stems or any(qw.startswith(stem) or stem.startswith(qw) for qw in q_words if len(qw) >= 4):
                    return True
            elif _norm_probe_str(stem) in qn:
                return True
            continue
        rn = _norm_probe_str(rt)
        if rn and rn in qn:
            return True
        for k in _extract_probe_num_units(rt):
            if q_nums.get(k, 0) > 0 or (k[0] and re.search(rf'(?<![0-9]){re.escape(k[0])}(?![0-9])', q_text)):
                return True
    return False


def _local_neg_around(text, span, window=28):
    from slot import data as slot_data

    raw_span = span[4:] if str(span).startswith('sem:') else str(span)
    tn = unicodedata.normalize('NFKC', str(text)).lower()
    sn = unicodedata.normalize('NFKC', raw_span).strip().lower()
    idx = tn.find(sn) if sn else -1
    if idx < 0:
        nums = _extract_probe_num_units(raw_span)
        if nums:
            m = re.search(re.escape(nums[0][0]), tn)
            idx = m.start() if m else -1
    if idx < 0:
        return bool(slot_data._FAITHFUL_NEG_RE.search(tn))
    lo = max(0, idx - window)
    for sep in ('。', '；', ';', '\n', '!', '！'):
        pos = tn.rfind(sep, lo, idx)
        if pos >= 0:
            lo = pos + 1
    hi = min(len(tn), idx + len(sn) + 18)
    for sep in ('。', '；', ';', '\n', '!', '！'):
        pos = tn.find(sep, idx + max(1, len(sn)), hi)
        if pos >= 0:
            hi = pos
    return bool(slot_data._FAITHFUL_NEG_RE.search(tn[lo:hi]))


def _eval_probe_completeness_and_polarity(core_text, ans_text, required_targets):
    """核对回答是否覆盖全部核心数值与非提示语义词干，且局部否定极性与不确定情态均与原断言一致。"""
    from slot import data as slot_data

    ans_norm = _norm_probe_str(ans_text)
    if not ans_norm:
        return False, False
    ans_nums = Counter(_extract_probe_num_units(ans_text))
    ans_words = [w.lower() for w in re.findall(r'[A-Za-z]{3,}', str(ans_text))]
    ans_stems = {_en_stem(w) for w in ans_words}
    for rt in required_targets:
        if str(rt).startswith('sem:'):
            stem = str(rt)[4:].strip()
            if not stem:
                continue
            if re.fullmatch(r'[a-z0-9_-]+', stem):
                if stem in ans_stems or any(w.startswith(stem) for w in ans_words):
                    continue
                return False, False
            if _norm_probe_str(stem) in ans_norm:
                continue
            return False, False
        rn = _norm_probe_str(rt)
        if not rn:
            continue
        rt_nums = Counter(_extract_probe_num_units(rt))
        if rt_nums:
            # 含数值要素严禁走裸子串匹配（防止 113/124 误命中 13/24），必须按数值词界精确对齐数值与单位
            num_ok = True
            for (n_val, u_val), cnt in rt_nums.items():
                if u_val:
                    if ans_nums[(n_val, u_val)] < cnt:
                        num_ok = False
                        break
                else:
                    if sum(c for (an, _), c in ans_nums.items() if an == n_val) < cnt:
                        num_ok = False
                        break
            if not num_ok:
                return False, False
            stripped_non_num = _PROBE_QUANT_RE.sub('', _PROBE_ZH_QUANT_RE.sub('', rt)).strip(' 、和及至到～~-.,;:')
            if stripped_non_num and _norm_probe_str(stripped_non_num) not in ans_norm:
                return False, False
            continue
        if rn in ans_norm:
            continue
        return False, False

    for rt in required_targets:
        if _local_neg_around(core_text, rt) != _local_neg_around(ans_text, rt):
            return False, False
    if _EPISTEMIC_HEDGE_SRC_RE.search(core_text) and not _EPISTEMIC_HEDGE_ANS_RE.search(ans_text):
        return False, False
    if not required_targets:
        if bool(slot_data._FAITHFUL_NEG_RE.search(core_text)) != bool(slot_data._FAITHFUL_NEG_RE.search(ans_text)):
            return False, False
    return True, True


def _build_blind_unit_probes(library, unit_metas):
    """为库中全部结构化断言构造不泄露任何核心目标要素的逐条探问（覆盖完整数值、语义与极性情态）。"""
    items = []
    for m in unit_metas:
        uid = m['unit_id']
        rec = library['records'][uid]
        root = library['roots'][rec['root_id']]
        claim = str(m['claim_text']).strip()
        pop = str(m['population']).strip()
        lang = rec.get('language') if rec.get('language') in ('zh', 'en') else (
            'zh' if any('\u4e00' <= c <= '\u9fff' for c in claim) else 'en'
        )
        raw_y = str(root.get('Y') or '').strip()
        cite_m = re.match(r'^(《[^》]+》(?:\d{4}版)?[^（:：]+)(?:（(?:现行|已取代)）)?[：:]\s*(.+)$', raw_y, re.S) if uid.startswith('moj-') else None
        core_text = cite_m.group(2).strip() if cite_m else claim
        cite_head = cite_m.group(1).strip() if cite_m else ''

        base_reqs = _extract_probe_requirements(core_text, lang, pop=pop, cue_text='')
        scope_vals = [sc.split(':', 1)[-1].strip() for sc in (m.get('scopes') or {}) if sc.split(':', 1)[-1].strip()]
        safe_scopes = [sv for sv in scope_vals if not _leaks_probe_targets(sv, base_reqs, core_text)]
        scope_hint = ('、' if lang == 'zh' else ', ').join(safe_scopes[:2])
        pop_safe = pop if not _leaks_probe_targets(pop, base_reqs, core_text) else ''

        if lang == 'zh':
            cands = []
            if cite_head and scope_hint:
                cands.append(f'根据已掌握的规范，{cite_head}中涉及「{scope_hint}」的具体规定与完整要求是什么？')
            if cite_head:
                cands.append(f'根据已掌握的规范，{cite_head}对该事项的具体规定与完整要求是什么？')
            if scope_hint and pop_safe and scope_hint != pop_safe:
                cands.append(f'在「{scope_hint}」相关场景下，关于「{pop_safe}」的具体规定或结论是什么？请完整给出全部核心数值与结论。')
            if pop_safe:
                cands.append(f'关于「{pop_safe}」的具体规定或结论是什么？请完整给出全部核心数值与结论。')
            if scope_hint:
                cands.append(f'在「{scope_hint}」相关场景下，已记录的具体规定或结论是什么？请完整给出全部核心数值与结论。')
            cands.append('请完整说明当前已掌握的该条规范或经验记录的具体规定、数值范围与适用结论。')
        else:
            cands = []
            if scope_hint and pop_safe and scope_hint != pop_safe:
                cands.append(f'In the context of "{scope_hint}", what complete specific requirement, values, or conclusion is recorded for "{pop_safe}"?')
            if pop_safe:
                cands.append(f'What complete specific requirement, values, or conclusion is recorded for "{pop_safe}"?')
            if scope_hint:
                cands.append(f'In the context of "{scope_hint}", what complete specific requirement, values, or conclusion is recorded in this entry?')
            cands.append('State the complete specific rule, quantitative values, and conclusion recorded in this entry.')

        q = next((qc for qc in cands if not _leaks_probe_targets(qc, base_reqs, core_text)), cands[-1])
        required_targets = _extract_probe_requirements(core_text, lang, pop=pop, cue_text=q)
        if _leaks_probe_targets(q, required_targets, core_text):
            q = cands[-1]
            required_targets = _extract_probe_requirements(core_text, lang, pop=pop, cue_text=q)
        items.append({
            'unit_id': uid,
            'q': q,
            'target': core_text,
            'required_targets': required_targets,
            'language': lang,
        })
    return items


def _probe_unit_family(library, uid):
    rec = library['records'][uid]
    root = library['roots'].get(rec['root_id'], {})
    for src in (rec.get('source'), root.get('source')):
        if isinstance(src, dict) and src.get('family'):
            return str(src['family'])
    for cand in (rec.get('library_id'), root.get('library_id')):
        if cand:
            return str(cand)
    return str(uid).split('-', 1)[0]


def run_unit_write_probe(compiler, library, probe_items=None, *, max_new_tokens=384,
                         t4_reference=False, seen_families=None):
    """1u-probe 全量逐条断言零泄露完整事实写入探问与 value_logprob_margin；支持同批 T4 参照与未见家族拆解。"""
    import torch
    from slot import units as slot_units

    if not isinstance(library, dict) or not library.get('records') or not library.get('roots'):
        raise ValueError('断言库为空或缺少 records/roots')
    from slot.d2l_bridge import prepare_compiler_library

    unit_metas, omega, dedup_map = prepare_compiler_library(library)
    compiler_texts = {uid: format_unit_for_compiler(unit_metas[i], omega, i) for uid, i in dedup_map.items()}
    unit_texts = {uid: unit_metas[i]['rendered_text'] for uid, i in dedup_map.items()}
    items_in = _build_blind_unit_probes(library, unit_metas) if probe_items is None else list(probe_items)

    base_lm, tok = compiler.base_model, compiler.tokenizer
    device = next(base_lm.parameters()).device
    slot_units.apply_merged_lora(base_lm, {}, None)
    seen_set = {str(f) for f in seen_families} if seen_families is not None else None
    delta_cache, base_ans_cache, out_items = {}, {}, []

    for item in items_in:
        uid = item['unit_id']
        if uid not in unit_texts:
            raise ValueError(f'探问引用了不存在的单元：{uid}')
        q, target = str(item['q']), str(item['target'])
        if not target.strip():
            raise ValueError(f'探问目标为空：{uid}')
        req_targets = [str(x).strip() for x in (item.get('required_targets') or [target]) if str(x).strip()]
        if not req_targets:
            raise ValueError(f'探问核心事实要素为空：{uid}')
        lang = str(item.get('language') or ('zh' if any('\u4e00' <= c <= '\u9fff' for c in q) else 'en'))
        prompt_leaked = _leaks_probe_targets(q, req_targets, target)
        if prompt_leaked:
            raise ValueError(f'1u-probe 存在题干目标泄露：{uid}')

        probe_sys = (
            '请直接给出完整具体规定、全部列举项、数值范围与适用结论，不要写标题、分隔线或开场套话。'
            if lang == 'zh'
            else 'State the complete specific rule, all enumerated items, numeric values, and conclusion directly without headings, dividers, or preamble.'
        )
        prompt_ids = _chat_prompt(tok, compiler.base_name, probe_sys, q)
        target_ids = tok.encode(target, add_special_tokens=False)
        if not prompt_ids or not target_ids:
            raise ValueError(f'探问提示或目标分词为空：{uid}')
        p_len, t_len = len(prompt_ids), len(target_ids)
        full_t = torch.tensor([prompt_ids + target_ids], dtype=torch.long, device=device)

        logp_base = _mean_target_logprob(base_lm, full_t, p_len, t_len)
        if q not in base_ans_cache:
            with torch.no_grad():
                p_t0 = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                gen0 = base_lm.generate(
                    input_ids=p_t0, attention_mask=torch.ones_like(p_t0),
                    do_sample=False, max_new_tokens=int(max_new_tokens),
                    pad_token_id=tok.pad_token_id,
                )
            base_ans_cache[q] = tok.decode(gen0[0, p_len:].tolist(), skip_special_tokens=True)
        base_answer = base_ans_cache[q]
        base_hit, _ = _eval_probe_completeness_and_polarity(target, base_answer, req_targets)

        t4_entry = {}
        if t4_reference:
            t4_prompt_ids = _chat_prompt(tok, compiler.base_name, f'{probe_sys}\n\n{unit_texts[uid]}', q)
            t4_p_len = len(t4_prompt_ids)
            t4_full = torch.tensor([t4_prompt_ids + target_ids], dtype=torch.long, device=device)
            logp_t4 = _mean_target_logprob(base_lm, t4_full, t4_p_len, t_len)
            with torch.no_grad():
                t4_pt = torch.tensor([t4_prompt_ids], dtype=torch.long, device=device)
                gen_t4 = base_lm.generate(
                    input_ids=t4_pt, attention_mask=torch.ones_like(t4_pt),
                    do_sample=False, max_new_tokens=int(max_new_tokens),
                    pad_token_id=tok.pad_token_id,
                )
            t4_answer = tok.decode(gen_t4[0, t4_p_len:].tolist(), skip_special_tokens=True)
            t4_raw_hit, _ = _eval_probe_completeness_and_polarity(target, t4_answer, req_targets)
            t4_margin = float(logp_t4 - logp_base)
            t4_entry = {
                't4_answer': t4_answer, 'logp_t4': logp_t4, 't4_logprob_margin': t4_margin,
                't4_raw_hit': t4_raw_hit, 't4_hit': bool((not prompt_leaked) and t4_raw_hit and ((not base_hit) or t4_margin > 0.0)),
            }

        if uid not in delta_cache:
            delta_cache[uid] = compiler.encode_unit(compiler_texts[uid])
        merged_lora, merged_bias = slot_units.merge_unit_deltas([delta_cache[uid]])
        try:
            slot_units.apply_merged_lora(base_lm, merged_lora, merged_bias)
            logp_bridge = _mean_target_logprob(base_lm, full_t, p_len, t_len)
            with torch.no_grad():
                p_t = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                gen = base_lm.generate(
                    input_ids=p_t, attention_mask=torch.ones_like(p_t),
                    do_sample=False, max_new_tokens=int(max_new_tokens),
                    pad_token_id=tok.pad_token_id,
                )
            answer = tok.decode(gen[0, p_len:].tolist(), skip_special_tokens=True)
        finally:
            slot_units.apply_merged_lora(base_lm, {}, None)

        margin = float(logp_bridge - logp_base)
        raw_bridge_hit, polarity_ok = _eval_probe_completeness_and_polarity(target, answer, req_targets)
        hit = bool((not prompt_leaked) and raw_bridge_hit and ((not base_hit) or margin > 0.0))
        row = {
            'unit_id': uid, 'q': q, 'target': target, 'required_targets': req_targets, 'language': lang,
            'base_answer': base_answer, 'answer': answer, 'polarity_ok': polarity_ok,
            'prompt_leaked': prompt_leaked, 'base_hit': base_hit, 'raw_bridge_hit': raw_bridge_hit,
            'hit': hit, 'logp_base': logp_base, 'logp_bridge': logp_bridge, 'value_logprob_margin': margin,
            **t4_entry,
        }
        if seen_set is not None:
            fam = str(item.get('family') or _probe_unit_family(library, uid))
            row['family'] = fam
            row['unseen_family'] = (fam not in seen_set)
        out_items.append(row)

    def _summarize_subset(sub, hit_key='hit', margin_key='value_logprob_margin'):
        n_s = len(sub)
        p_s = sum(int(it[hit_key]) for it in sub)
        by_l = {}
        for lg in sorted({it['language'] for it in sub}):
            lsub = [it for it in sub if it['language'] == lg]
            nl = len(lsub)
            pl = sum(int(it[hit_key]) for it in lsub)
            by_l[lg] = {
                'total': nl, 'passed': pl, 'rate': pl / nl,
                'raw_bridge_rate': sum(int(it['raw_bridge_hit']) for it in lsub) / nl,
                'base_rate': sum(int(it['base_hit']) for it in lsub) / nl,
                'mean_value_logprob_margin': sum(it[margin_key] for it in lsub) / nl,
            }
        return {
            'total': n_s, 'passed': p_s, 'rate': (p_s / n_s) if n_s else 0.0,
            'mean_value_logprob_margin': (sum(it[margin_key] for it in sub) / n_s) if n_s else 0.0,
            'by_lang': by_l,
        }

    total = len(out_items)
    passed = sum(int(it['hit']) for it in out_items)
    raw_passed = sum(int(it['raw_bridge_hit']) for it in out_items)
    base_passed = sum(int(it['base_hit']) for it in out_items)
    leaked_count = sum(int(it['prompt_leaked']) for it in out_items)
    base_sum = _summarize_subset(out_items)
    result = {
        'total': total, 'passed': passed, 'rate': (passed / total) if total else 0.0,
        'raw_bridge_rate': (raw_passed / total) if total else 0.0,
        'base_rate': (base_passed / total) if total else 0.0,
        'prompt_leaked_count': leaked_count,
        'mean_value_logprob_margin': base_sum['mean_value_logprob_margin'],
        'by_lang': base_sum['by_lang'], 'items': out_items,
    }
    if t4_reference:
        t4_sum = _summarize_subset(out_items, hit_key='t4_hit', margin_key='t4_logprob_margin')
        result['t4_reference'] = {
            'total': t4_sum['total'], 'passed': t4_sum['passed'], 'rate': t4_sum['rate'],
            'mean_t4_logprob_margin': t4_sum['mean_value_logprob_margin'],
            'by_lang': {lg: {'total': v['total'], 'passed': v['passed'], 'rate': v['rate']}
                        for lg, v in t4_sum['by_lang'].items()},
        }
    if seen_set is not None:
        unseen_items = [it for it in out_items if it['unseen_family']]
        unseen_sum = _summarize_subset(unseen_items)
        if t4_reference:
            unseen_sum['t4_passed'] = sum(int(it['t4_hit']) for it in unseen_items)
            unseen_sum['t4_rate'] = (unseen_sum['t4_passed'] / len(unseen_items)) if unseen_items else 0.0
        result['unseen_family'] = unseen_sum
    return result


def main():
    parser = argparse.ArgumentParser(description='独立 D2L 推理入口')
    parser.add_argument('pack', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--calibrate-iso', action='store_true')
    parser.add_argument('--arm')
    parser.add_argument('--dataset', choices=('dev', 'paired', 'm5', 'worlds'))
    args = parser.parse_args()
    pack_path, out, calibrate_iso = args.pack, args.out, args.calibrate_iso
    out.mkdir(parents=True, exist_ok=True)
    answers_path, probes_path, run_path = out / 'answers.jsonl', out / 'probes.jsonl', out / 'run.json'
    result = dict(counts={}, arm_seconds={}, libraries={})
    owns_run = False
    try:
        if not calibrate_iso and (answers_path.exists() or run_path.exists()):
            raise FileExistsError('输出目录已有答卷或运行记录')
        owns_run = True
        data = json.loads(pack_path.read_text(encoding='utf-8'))
        pins = data['pins']
        for group in data['groups']:
            merge = group.get('merge', 'sum')
            if merge not in MERGE_RULES:
                raise ValueError(f'未知合并规则：{merge}')
        selected_groups = data['groups'] if calibrate_iso else select_groups(
            data['groups'], arm=args.arm, dataset=args.dataset)
        has_probes = any(group.get('probes') for group in selected_groups)
        if not calibrate_iso and has_probes and probes_path.exists():
            owns_run = False
            raise FileExistsError('输出目录已有探问答卷')
        result['pack_sha256'] = sha256(pack_path.read_bytes()).hexdigest()
        if args.arm is not None:
            result['arm'] = args.arm
        if args.dataset is not None:
            result['dataset'] = args.dataset
        weight_file, ckpt_sha, base_name, base_dir, expected_rev = _resolve_checkpoint(data, args.arm)
        result['checkpoint_sha256'] = ckpt_sha
        result['checkpoint_file'] = str(weight_file)
        metadata = Path(base_dir) / '.cache/huggingface/download/config.json.metadata'
        revision = metadata.read_text().splitlines()[0] if metadata.exists() else expected_rev
        if expected_rev and revision != expected_rev:
            raise ValueError('底座修订不符')
        result['base_revision'] = dict(value=revision, source='download_metadata' if metadata.exists() else 'pinned')
        result['pins'] = pins

        iso_cap_values = data.get('iso_cap_values')
        if not calibrate_iso and any(group.get('merge') == 'iso_cap' for group in selected_groups) and iso_cap_values is None:
            iso_path = out / 'iso_cap.json'
            if not iso_path.exists():
                raise ValueError('iso_cap 缺少奇异值上限：请先运行 --calibrate-iso')
            iso_data = json.loads(iso_path.read_text(encoding='utf-8'))
            if iso_data.get('pack_sha256') != result['pack_sha256']:
                raise ValueError('iso_cap.json 与题面包摘要不符')
            iso_cap_values = iso_data['iso_cap_values']

        started = perf_counter()
        import torch
        import transformers
        import ctx_to_lora.modeling.hypernet as hypernet
        from ctx_to_lora.model_loading import get_tokenizer

        result['versions'] = dict(torch=torch.__version__, transformers=transformers.__version__,
                                  peft=version('peft'), bitsandbytes=version('bitsandbytes'))
        state = _load_state(weight_file, pins, base_name, base_dir)
        model = hypernet.ModulatedPretrainedModel.from_state_dict(
            state, train=False, use_sequence_packing=False, use_flash_attn=False,
            base_model_kwargs=dict(attn_implementation='sdpa'))
        device_info = torch.cuda.get_device_properties(model.device)
        if pins.get('vram_gib'):
            fraction = pins['vram_gib'] * 2**30 / device_info.total_memory
            if fraction < 1.0:
                torch.cuda.set_per_process_memory_fraction(fraction, model.device)
        model.eval()
        tokenizer = get_tokenizer(base_dir)
        torch.cuda.synchronize(model.device)
        result['model_load_seconds'] = perf_counter() - started
        result['gpu'] = dict(name=device_info.name, total_memory=device_info.total_memory)
        del state

        if calibrate_iso:
            _calibrate_iso(model, tokenizer, data, base_name, out, result['pack_sha256'], ckpt_sha)
            return

        window_limit = data.get('window_limit')
        if window_limit is not None:
            result['window_check'] = {}

        counts, probe_counts, seconds = Counter(), Counter(), Counter()
        answer_started = perf_counter()
        total = sum(len(g['questions']) * len(g['arms']) for g in selected_groups)
        probes_file = probes_path.open('x', encoding='utf-8') if has_probes else None
        try:
            with answers_path.open('x', encoding='utf-8') as answers:
                for group in selected_groups:
                    if window_limit is not None and group.get('questions'):
                        ctx_tokens = len(tokenizer.encode(group['library_text'], add_special_tokens=True))
                        t4_max = max(len(_chat_prompt(tokenizer, base_name, group['system_t4'], q['q']))
                                     for q in group['questions'])
                        fits = ctx_tokens <= window_limit and t4_max + pins['max_new_tokens'] <= window_limit
                        result['window_check'][f"{group['dataset']}/{group['case']}/{group['side']}"] = dict(
                            ctx_tokens=ctx_tokens, max_t4_prompt_tokens=t4_max,
                            limit=window_limit, status='ok' if fits else 'incomplete')
                        if not fits:
                            continue
                    for arm in group['arms']:
                        model.reset()
                        if arm not in ('base', 'T4'):
                            timing = _install_d2l(model, tokenizer, group, data, arm, base_name, iso_cap_values)
                            result['libraries'][f"{group['dataset']}/{group['case']}/{group['side']}/{arm}"] = timing
                        system = group['system_t4'] if arm == 'T4' else group['system_base']
                        for q in group['questions']:
                            tick = perf_counter()
                            prompt = _chat_prompt(tokenizer, base_name, system, q['q'])
                            input_ids = torch.tensor([prompt], dtype=torch.long, device=model.device)
                            with torch.inference_mode():
                                generated = model.base_model.generate(
                                    input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                    do_sample=False, max_new_tokens=pins['max_new_tokens'],
                                    pad_token_id=tokenizer.pad_token_id)
                            output = generated[0, input_ids.shape[1]:].tolist()
                            answer = tokenizer.decode(output, skip_special_tokens=True)
                            elapsed = perf_counter() - tick
                            row = dict(id=q['id'], arm=arm, dataset=group['dataset'], case=group['case'],
                                       library=group['side'], language=q['language'], answer=answer, tokens=len(output))
                            answers.write(json.dumps(row, ensure_ascii=False) + '\n')
                            answers.flush()
                            counts[arm] += 1
                            seconds[arm] += elapsed
                            result.update(counts=dict(counts), arm_seconds=dict(seconds))
                            _write_run(run_path, result)
                            done = sum(counts.values())
                            eta = (perf_counter() - answer_started) / done * (total - done)
                            print(f"{group['case']}/{group['side']}/{arm}/{q['id']}: {elapsed:.1f}s; {done}/{total}; ETA {eta:.0f}s", flush=True)
                        for probe in group.get('probes', ()):
                            prompt = _chat_prompt(tokenizer, base_name, group['system_base'], probe['q'])
                            input_ids = torch.tensor([prompt], dtype=torch.long, device=model.device)
                            with torch.inference_mode():
                                generated = model.base_model.generate(
                                    input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                    do_sample=False, max_new_tokens=PROBE_MAX_NEW_TOKENS,
                                    pad_token_id=tokenizer.pad_token_id)
                            output = generated[0, input_ids.shape[1]:].tolist()
                            answer = tokenizer.decode(output, skip_special_tokens=True)
                            prow = dict(id=probe['id'], arm=arm, case=group['case'],
                                        library=group['side'], label=probe['label'], answer=answer)
                            probes_file.write(json.dumps(prow, ensure_ascii=False) + '\n')
                            probes_file.flush()
                            probe_counts[arm] += 1
                            result['probe_counts'] = dict(probe_counts)
                            _write_run(run_path, result)
        finally:
            if probes_file is not None:
                probes_file.close()
        result['max_memory_allocated'] = torch.cuda.max_memory_allocated(model.device)
        _write_run(run_path, result)
    except Exception:
        result['error'] = traceback.format_exc()
        if not calibrate_iso and owns_run:
            _write_run(run_path, result)
        raise


if __name__ == '__main__':
    main()
