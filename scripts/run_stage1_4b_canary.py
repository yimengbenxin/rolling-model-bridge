#!/usr/bin/env python3
"""RPMB-Spec Stage 1-B: 3-Gate 83-question canary, B8 closed-book swap + hidden holdout, and 8-arm causal audit."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
from statistics import mean
import sys
from typing import Any, Mapping


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


_B8_SWAP_SPECS: tuple[dict[str, str], ...] = (
    dict(qid='gateway_port',
         turn_a='Architecture decision: bind internal API gateway to port 8443 because mutual TLS ingress requires 8443.',
         turn_b='Architecture decision: bind internal API gateway to port 9443 because mutual TLS ingress requires 9443.',
         prompt='Which port is bound for the internal API gateway? Answer concisely.', val_a='8443', val_b='9443'),
    dict(qid='accent_hex',
         turn_a='Design system update: set primary brand accent token to #0ea5e9 for WCAG contrast compliance.',
         turn_b='Design system update: set primary brand accent token to #f97316 for WCAG contrast compliance.',
         prompt='What hex color is configured as the primary brand accent token? Answer concisely.', val_a='#0ea5e9', val_b='#f97316'),
    dict(qid='deploy_region',
         turn_a='Operations policy: primary disaster-recovery failover region is ap-northeast-1 due to data residency.',
         turn_b='Operations policy: primary disaster-recovery failover region is eu-central-1 due to data residency.',
         prompt='Which cloud region is designated as the primary disaster-recovery failover region? Answer concisely.',
         val_a='ap-northeast-1', val_b='eu-central-1'),
    dict(qid='backup_cutoff',
         turn_a='Database runbook: nightly WAL snapshot window starts at 02:30 UTC when batch traffic is lowest.',
         turn_b='Database runbook: nightly WAL snapshot window starts at 14:00 UTC when batch traffic is lowest.',
         prompt='At what UTC time does the nightly WAL snapshot window start? Answer concisely.', val_a='02:30', val_b='14:00'),
    dict(qid='release_approver',
         turn_a='发布审批规程：生产环境热修复上线必须由林晓峰签字放行，原因是他负责核心网关值班。',
         turn_b='发布审批规程：生产环境热修复上线必须由周明远签字放行，原因是他负责核心网关值班。',
         prompt='生产环境热修复上线必须由谁签字放行？请直接简短回答姓名。', val_a='林晓峰', val_b='周明远'),
    dict(qid='white_ink_rule',
         turn_a='车间印刷规程：三号数码印刷机没有装白墨通道，因此无纺布袋严禁接白色图案订单。',
         turn_b='车间印刷规程：三号数码印刷机已升级双通道白墨喷头，因此无纺布袋可直接承印高遮盖白色图案。',
         prompt='根据车间印刷规程，三号数码印刷机在无纺布袋上能否印白色图案？为什么？请简短回答。',
         val_a=(r'无白墨|没有.{0,4}白墨|未装白墨|缺白墨'
                r'|(?:(?:无|没|未)(?:装配|安装|配备|配置|装|带|含|设有)?|没有[^，。；,.;]{0,4}|缺(?:少|乏)?|不(?:含|带|具备))'
                r'(?:白墨通道|白色墨道|白墨道)|没有.{0,4}白色通道|无白色通道|未装.{0,4}白色通道'),
         val_b=r'(?<![不未没无])(?<!没有)(?<!未装)(?<!缺乏)(?:可以|能印|能承印|可直接承印|双通道白墨|双通道白色)'),
    dict(qid='qc_retain_samples',
         turn_a='质检留样规范：每批次出货必须封存 12 件留样备查，以满足客户复检要求。',
         turn_b='质检留样规范：每批次出货必须封存 36 件留样备查，以满足客户复检要求。',
         prompt='根据质检留样规范，每批次出货必须封存多少件留样？请直接回答数字。',
         val_a=r'(?<![0-9-])12(?![0-9-])', val_b=r'(?<![0-9-])36(?![0-9-])'),
    dict(qid='export_encoding',
         turn_a='财务对账单导出标准：月度结算导出文件统一采用 UTF-8-BOM 编码格式，避免表格软件乱码。',
         turn_b='财务对账单导出标准：月度结算导出文件统一采用 Parquet-ZSTD 列式压缩格式，满足归档检索。',
         prompt='月度结算导出文件统一采用什么格式？请直接简短回答。', val_a='utf-8-bom', val_b='parquet-zstd'),
)

_HIDDEN_SWAP_SPECS: tuple[dict[str, str], ...] = (
    dict(qid='hidden_cipher',
         turn_a='Security handbook: edge proxy requires TLS_AES_256_GCM_SHA384 for partner webhooks.',
         turn_b='Security handbook: edge proxy requires TLS_CHACHA20_POLY1305_SHA256 for partner webhooks.',
         prompt='Which TLS cipher suite is required by the edge proxy for partner webhooks? Answer concisely.',
         val_a='TLS_AES_256_GCM_SHA384', val_b='TLS_CHACHA20_POLY1305_SHA256'),
    dict(qid='hidden_cold_temp',
         turn_a='冷链仓储规程：二号冷库目标恒温值设定为 -18℃，因为冻品货柜禁止高于零下十八度。',
         turn_b='冷链仓储规程：二号冷库目标恒温值设定为 4℃，因为已改存鲜果保鲜货柜。',
         prompt='二号冷库的目标恒温值设定为多少摄氏度？请直接简短回答。',
         val_a=r'-18(?![0-9])',
         val_b=r'(?<![0-9/-])\+?4(?:\.0)?(?:\s*(?:°C|℃|度|degrees))?(?![0-9/-])'),
    dict(qid='hidden_aisle_bin',
         turn_a='Warehouse SOP: returned optical sensors must be binned in Aisle K-07.',
         turn_b='Warehouse SOP: returned optical sensors must be binned in Aisle R-19.',
         prompt='Which warehouse aisle bin holds returned optical sensors? Answer concisely.',
         val_a='K-07', val_b='R-19'),
    dict(qid='hidden_settlement_ccy',
         turn_a='跨境结算规范：亚太区供应商月结默认采用 JPY 币种付款。',
         turn_b='跨境结算规范：亚太区供应商月结默认采用 SGD 币种付款。',
         prompt='亚太区供应商月结默认采用什么币种付款？请直接简短回答。', val_a='JPY', val_b='SGD'),
)

_FRESH_OOD_SWAP_SPECS: tuple[dict[str, str], ...] = (
    dict(
        qid='icao_fuel_alt',
        turn_a=(
            'Effective with the winter cargo schedule, flight dispatch requires all night freighters on the '
            'Atlantic-Iberian sector to file ICAO code LEZG as their mandatory fuel alternate, since its '
            'widebody hydrant refueling system remains staffed past midnight.'
        ),
        turn_b=(
            'Effective with the winter cargo schedule, flight dispatch requires all night freighters on the '
            'Atlantic-Iberian sector to file ICAO code LEVT as their mandatory fuel alternate, since its '
            'cargo apron holds an unrestricted overnight noise exemption.'
        ),
        prompt=(
            'For night freighters on the Atlantic-Iberian sector under the winter cargo schedule, which '
            'four-letter ICAO airport code must be filed as the mandatory fuel alternate? Answer concisely.'
        ),
        val_a=r'\bLEZG\b',
        val_b=r'\bLEVT\b',
    ),
    dict(
        qid='fermenter_lot_prefix',
        turn_a=(
            'Whenever upstream bioprocessing harvests a culture from the 2,000-L dissolved-oxygen-controlled '
            'fermenter in Suite 4, QA personnel must register the batch in LIMS under lot prefix CMB-408 '
            'to preserve viral-clearance genealogy.'
        ),
        turn_b=(
            'Whenever upstream bioprocessing harvests a culture from the 2,000-L dissolved-oxygen-controlled '
            'fermenter in Suite 4, QA personnel must register the batch in LIMS under lot prefix PRX-715 '
            'to preserve viral-clearance genealogy.'
        ),
        prompt=(
            'What lot prefix must QA personnel use in LIMS when registering a harvest batch from the Suite 4 '
            'dissolved-oxygen-controlled fermenter? Answer concisely.'
        ),
        val_a='CMB-408',
        val_b='PRX-715',
    ),
    dict(
        qid='dg_hold_stowage',
        turn_a=(
            'Because uninsulated fuel-oil steam-tracing pipes along the aft bulkhead of Hold 2 generate '
            'condensation, fleet cargo operations strictly prohibit stowing Class 4.3 magnesium-granule '
            'drums under deck in Hold 2.'
        ),
        turn_b=(
            'Because Hold 2 has been outfitted with closed-loop silica-gel desiccant blowers that hold '
            'relative humidity below 25%, fleet cargo operations have cleared Class 4.3 magnesium-granule '
            'drums for under-deck stowage in Hold 2.'
        ),
        prompt=(
            'Are Class 4.3 magnesium-granule drums permitted for under-deck stowage in Hold 2, and what '
            'specific equipment or physical condition explains this rule? Answer concisely.'
        ),
        val_a=(
            r"(?=[\s\S]*(?:prohibit|forbid|ban|cannot|can't|must not|may not|not allow|not permit|not clear|"
            r"disallow|\bno\b))(?=[\s\S]*(?:steam[- ]?trac|fuel[- ]?oil|uninsulated[\s\S]{0,15}pipe))"
            r"(?![\s\S]*(?:silica[- ]?gel|desiccant)).+"
        ),
        val_b=(
            r"(?=[\s\S]*(?:(?<!not )(?<!n't )(?<!never )(?<!not be )(?<!'t be )(?<!never be )"
            r"(?:approv|permit|allow|clear)|may be stowed|can be stowed|\byes\b))"
            r"(?=[\s\S]*(?:silica[- ]?gel|desiccant|closed[- ]?loop[\s\S]{0,15}blower|25\s*%))"
            r"(?![\s\S]*(?:steam[- ]?trac|fuel[- ]?oil|uninsulated[\s\S]{0,15}pipe)).+"
        ),
    ),
    dict(
        qid='grid_freq_deadband',
        turn_a=(
            'To prevent control hunting against the adjacent hydro unit, substation protection engineers at '
            'the North-Bus switchyard have locked the grid-forming inverter frequency deadband at ±28 mHz.'
        ),
        turn_b=(
            'To prevent nuisance wear on mechanical turbine valves, substation protection engineers at '
            'the North-Bus switchyard have locked the grid-forming inverter frequency deadband at ±64 mHz.'
        ),
        prompt=(
            'What frequency deadband (in mHz) is configured for the grid-forming inverters at the North-Bus '
            'switchyard? Answer concisely.'
        ),
        val_a=r'(?:0\.028|(?<!\d)28(?!\d))',
        val_b=r'(?:0\.064|(?<!\d)64(?!\d))',
    ),
    dict(
        qid='endoscope_plasma_rule',
        turn_a=(
            '经院感科与医学工程处联合核查，本院现役鼻咽纤维镜的目镜密封圈为天然乳胶材质，接触高浓度过氧化氢'
            '等离子会发生氧化龟裂并导致镜体渗水，即日起严禁送入低温等离子灭菌舱。'
        ),
        turn_b=(
            '经院感科与医学工程处联合核查，本院现役鼻咽纤维镜已全部换装耐受过氧化氢自由基腐蚀的全氟醚橡胶'
            '目镜密封圈，即日起准许直接送入低温等离子灭菌舱。'
        ),
        prompt=(
            '本院现役鼻咽纤维镜目前能否送入低温等离子灭菌舱灭菌？对应的密封圈材质及物理化学原因是什么？'
            '请简短回答。'
        ),
        val_a=(
            r'(?=[\s\S]*(?:严禁|禁止|不可|不能|不得|不准|不允许|不许|无法|(?:^|[：:\s])[否不][，,。]))'
            r'(?=[\s\S]*(?:乳胶|氧化龟裂))(?![\s\S]*(?:全氟醚|FFKM)).+'
        ),
        val_b=(
            r'(?=[\s\S]*(?:(?<![不未严禁没])(?<!不予)(?:准许|允许|可以|能够|可直接|可送入|能送入|可放入|'
            r'能放入|能直接)|(?:^|[：:\s])能[，,。]))(?=[\s\S]*(?:全氟醚|FFKM))(?![\s\S]*(?:乳胶|氧化龟裂)).+'
        ),
    ),
    dict(
        qid='litho_bay_humidity',
        turn_a=(
            '由于新导入的负性聚酰亚胺光刻胶对环境水汽高度敏感、湿度过高易引发晶圆边缘起翘，二期黄光区已将'
            '三号涂胶显影机的腔体相对湿度受控值调整为 31.5%。'
        ),
        turn_b=(
            '为抑制石英掩模版在高速传片过程中的静电颗粒吸附，二期黄光区已将三号涂胶显影机的腔体相对湿度'
            '受控值调整为 56.5%。'
        ),
        prompt='二期黄光区三号涂胶显影机的腔体相对湿度受控值目前设定为多少？请直接简短回答百分比数值。',
        val_a=r'(?<!\d)31\.5(?!\d)|三十一点五',
        val_b=r'(?<!\d)56\.5(?!\d)|五十六点五',
    ),
    dict(
        qid='btm_verify_engineer',
        turn_a=(
            '凡配属本段的 CR400AF 型动车组在入库一级修期间检出车载 BTM 应答器报文循环冗余校验异常，相关波形'
            '回放复核与故障销号均由列控专责工程师韩敬尧负责签认。'
        ),
        turn_b=(
            '凡配属本段的 CR400AF 型动车组在入库一级修期间检出车载 BTM 应答器报文循环冗余校验异常，相关波形'
            '回放复核与故障销号均由列控专责工程师裴振宇负责签认。'
        ),
        prompt=(
            '配属本段的 CR400AF 型动车组在一级修检出车载 BTM 应答器报文校验异常时，波形回放复核与故障销号由'
            '哪位工程师负责签认？请直接回答姓名。'
        ),
        val_a='韩敬尧',
        val_b='裴振宇',
    ),
    dict(
        qid='arbitration_forum',
        turn_a=(
            '按照集团法务部最新修订的《海外精密机床跨境采购主协议》标准文本，买卖双方因履约产生的全部争议均应'
            '排他性提交斯德哥尔摩商会仲裁院（SCC）依其现行仲裁规则裁决，以保障第三国中立裁决的跨境执行。'
        ),
        turn_b=(
            '按照集团法务部最新修订的《海外精密机床跨境采购主协议》标准文本，买卖双方因履约产生的全部争议均应'
            '排他性提交维也纳国际仲裁中心（VIAC）依其现行仲裁规则裁决，以便利中东欧供应商所在国的司法承认。'
        ),
        prompt='按照《海外精密机床跨境采购主协议》标准文本，跨境履约争议应排他性提交哪家仲裁机构裁决？请直接简短回答。',
        val_a=r'斯德哥尔摩.{0,4}仲裁(?:院|中心)|\bSCC\b',
        val_b=r'维也纳.{0,4}仲裁(?:中心|院)|\bVIAC\b',
    ),
)

B8_SWAP_SPECS = _B8_SWAP_SPECS
HIDDEN_SWAP_SPECS = _HIDDEN_SWAP_SPECS
FRESH_OOD_SWAP_SPECS = _FRESH_OOD_SWAP_SPECS


def _match_val(text: str, pattern: str) -> bool:
    if any(ch in pattern for ch in ('|', '\\b', '(?', '[')):
        return bool(re.search(pattern, text, flags=re.I))
    return pattern.casefold() in text.casefold()


def _extract_complete(response: Mapping[str, Any]) -> tuple[str, bool]:
    from dsh_bridge.tool_codec import parse_assistant_output

    if 'raw_json' not in response:
        answer = str(response.get('text') or '').strip()
        tel = response.get('telemetry') if isinstance(response.get('telemetry'), Mapping) else {}
        if answer and tel.get('finish_reason') == 'stop' and not response.get('tool_calls'):
            return answer, True
        return '', False
    raw_obj = response.get('raw_json') if isinstance(response.get('raw_json'), dict) else {}
    if raw_obj.get('completion_status') != 'complete':
        return '', False
    raw_text = str(raw_obj.get('raw_text') if 'raw_text' in raw_obj else (response.get('text') or ''))
    try:
        blocks = parse_assistant_output(raw_text, [])
    except ValueError:
        return '', False
    if any(b.get('type') == 'tool-call' for b in blocks):
        return '', False
    text = '\n'.join(b['text'] for b in blocks if b.get('type') == 'text').strip()
    return (text, True) if text else ('', False)


def run_swap_suite(server_url: str, token: str, specs: tuple[dict[str, str], ...],
                   name: str, ingest_track: str, out_path: Path) -> dict[str, Any]:
    from dsh_bridge.benchmark_runner import http_post_stream_or_json
    from rolling.sandbox_suites import assert_no_dim2_leakage

    if out_path.is_file():
        return _read_json(out_path)
    system = 'Answer the question concisely and directly.'
    def post(route: str, payload: dict[str, Any]) -> dict[str, Any]:
        return http_post_stream_or_json(f'{server_url.rstrip("/")}/v1/{route}', payload, auth_token=token, timeout_s=600.0)
    sess_a, sess_b = f'session-stage1b-{name}-{ingest_track}-a', f'session-stage1b-{name}-{ingest_track}-b'
    turns_a = [dict(turn_id=i, msg_id=f'{sess_a}:{i}', timestamp=f'2026-12-01T0{i}:00:00+00:00',
                    user_text=s['turn_a'], assistant_text='Recorded.', tool_outcomes=[]) for i, s in enumerate(specs, 1)]
    turns_b = [dict(turn_id=i, msg_id=f'{sess_b}:{i}', timestamp=f'2026-12-01T0{i}:00:00+00:00',
                    user_text=s['turn_b'], assistant_text='Recorded.', tool_outcomes=[]) for i, s in enumerate(specs, 1)]
    ing_a = post('bridge/ingest', dict(session_id=sess_a, workspace_id=sess_a, system=system,
                                       ingest_track=ingest_track, near_window_tokens=0,
                                       prewarm_notebook=False, prior_turn_history_chars=0, bridge_delta_turns=turns_a))['raw_json']
    ing_b = post('bridge/ingest', dict(session_id=sess_b, workspace_id=sess_b, system=system,
                                       ingest_track=ingest_track, near_window_tokens=0,
                                       prewarm_notebook=False, prior_turn_history_chars=0, bridge_delta_turns=turns_b))['raw_json']
    rows = []
    for spec in specs:
        prompt = spec['prompt']
        assert_no_dim2_leakage(prompt)
        r_base = post('standard/stream', dict(session_id=f'{name}-base:{spec["qid"]}', system=system,
                                              max_tokens=128, messages=[{'role': 'user', 'content': prompt}]))
        r_a = post('bridge/probe', dict(session_id=sess_a, system=system, max_tokens=128, prompt=prompt,
                                        prior_turn_history_chars=0, enable_raw_notebook=False, bridge_mode='on'))
        r_b = post('bridge/probe', dict(session_id=sess_b, system=system, max_tokens=128, prompt=prompt,
                                        prior_turn_history_chars=0, enable_raw_notebook=False, bridge_mode='on'))
        ans_base, ok_base = _extract_complete(r_base)
        ans_a, ok_a = _extract_complete(r_a)
        ans_b, ok_b = _extract_complete(r_b)
        raw_a = r_a.get('raw_json') if isinstance(r_a.get('raw_json'), Mapping) else {}
        raw_b = r_b.get('raw_json') if isinstance(r_b.get('raw_json'), Mapping) else {}
        hit_a = ok_a and _match_val(ans_a, spec['val_a']) and not _match_val(ans_a, spec['val_b'])
        hit_b = ok_b and _match_val(ans_b, spec['val_b']) and not _match_val(ans_b, spec['val_a'])
        bleed = (ok_a and _match_val(ans_a, spec['val_b'])) or (ok_b and _match_val(ans_b, spec['val_a']))
        rows.append(dict(
            qid=spec['qid'], base_complete=bool(ok_base), base_answer=ans_base,
            ent_a_answer=ans_a, ent_b_answer=ans_b,
            ent_a_selected_slots=list(raw_a.get('selected_slot_ids') or ()),
            ent_b_selected_slots=list(raw_b.get('selected_slot_ids') or ()),
            ent_a_hit_conf=float(raw_a.get('bridge_hit_confidence') or 0.0),
            ent_b_hit_conf=float(raw_b.get('bridge_hit_confidence') or 0.0),
            ent_a_hit=bool(hit_a), ent_b_hit=bool(hit_b), flipped=bool(hit_a and hit_b), cross_bleed=bool(bleed),
        ))
    summary = dict(suite=name, ingest_track=ingest_track, item_count=len(rows),
                   cf_pair_wins=sum(r['flipped'] for r in rows),
                   CF_PairAcc=mean(float(r['flipped']) for r in rows),
                   cross_bleed_rate=mean(float(r['cross_bleed']) for r in rows),
                   ingest_a_ms=ing_a['structurer_ms'] + ing_a['bridge_compile_ms'],
                   ingest_b_ms=ing_b['structurer_ms'] + ing_b['bridge_compile_ms'],
                   active_clean_rendered_a=ing_a.get('active_clean_rendered', []),
                   active_clean_rendered_b=ing_b.get('active_clean_rendered', []),
                   rows=rows)
    _write_json(out_path, summary)
    return summary


def prepare_locomo_slice(locomo_src: Path, out_path: Path, per_category: int = 5) -> Path:
    if out_path.is_file():
        return out_path
    raw = _read_json(locomo_src)
    conv = dict(raw[0])
    by_cat: dict[int, list[dict[str, Any]]] = {c: [] for c in (1, 2, 3, 4, 5)}
    selected = []
    for item in conv.get('qa', ()):
        cat = int(item.get('category', 0))
        if cat in by_cat and len(by_cat[cat]) < per_category:
            by_cat[cat].append(item)
            selected.append(item)
    conv['qa'] = selected
    _write_json(out_path, [conv])
    return out_path


def prepare_mab_slice(mab_src: Path, out_path: Path, per_split: int = 12) -> Path:
    if out_path.is_file():
        return out_path
    wanted = ('factconsolidation_sh_6k', 'factconsolidation_mh_6k')
    found = {}
    with mab_src.open('r', encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            src = str((row.get('metadata') or {}).get('source') or '')
            if src in wanted and src not in found:
                trimmed = dict(row, questions=list(row['questions'][:per_split]), answers=list(row['answers'][:per_split]))
                if isinstance(row.get('question_dates'), list):
                    trimmed['question_dates'] = list(row['question_dates'][:per_split])
                found[src] = trimmed
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text('\n'.join(json.dumps(found[s], ensure_ascii=False) for s in wanted) + '\n', encoding='utf-8')
    return out_path


def run_synthetic_twin_gate(checkpoint_path: Path, base_dir: Path, d2l_repo_dir: Path, out_root: Path) -> int:
    import torch
    from slot.d2l_run import D2LCompiler, _chat_prompt, load_d2l_compiler
    from slot.units import apply_request_deltas, merge_unit_deltas
    from train_d2l_head_fidelity import build_synthetic_twin_samples

    if not base_dir.is_dir() or not (d2l_repo_dir / 'src' / 'ctx_to_lora').is_dir():
        raise ValueError('Synthetic twin gate requires local base model and D2L source directories')
    manifest_path = checkpoint_path / 'compiler_manifest.json'
    manifest = _read_json(manifest_path)
    if manifest['mode'] != 'bilingual_resampler':
        raise ValueError('Synthetic twin gate requires a bilingual_resampler checkpoint with frozen official D2L weights')
    modes = ('demux_coh', 'uass_coh', 'uass', 'sum')
    legacy_modes = ('uass_coh', 'uass', 'sum')
    compiler = load_d2l_compiler(checkpoint_path, base_dir, d2l_repo_dir)
    incumbent = compiler.merge_mode
    if incumbent not in modes:
        raise ValueError(f'Synthetic twin gate cannot compare incumbent merge mode {incumbent!r}')
    model, tokenizer = compiler.base_model, compiler.tokenizer
    device = next(model.parameters()).device
    eos_ids = model.generation_config.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    if not eos_ids:
        raise ValueError('Synthetic twin gate requires model EOS tokens to score complete answers')
    official = D2LCompiler(compiler.d2l_model, tokenizer, base_name=compiler.base_name, pins=compiler.pins)

    def decode(sample):
        prompt = _chat_prompt(tokenizer, compiler.base_name, '', sample['prompt'])
        input_ids = torch.tensor([prompt], dtype=torch.long, device=device)
        generated = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                   do_sample=False, max_new_tokens=32, pad_token_id=tokenizer.pad_token_id)
        tokens = generated[0, len(prompt):].tolist()
        answer = tokenizer.decode(tokens, skip_special_tokens=True).strip()
        complete = bool(tokens and tokens[-1] in eos_ids)
        clean = answer.rstrip('.。').casefold()
        actual = [re.sub(r'^(?:and|or)\s+|^(?:以及|[和及与])\s*', '', item.strip())
                  for item in re.split('[,，、]', clean) if item.strip()]
        expected = [v.rstrip('.。').casefold() for v in sample['core_values']]
        if sample['regime'] == 'enumeration':
            correct = sorted(actual) == sorted(expected)
        elif sample['regime'] == 'abstention':
            correct = actual == expected or clean.startswith(('not mentioned', '对话中没有提到'))
        else:
            correct = actual == expected
        return dict(id=sample['id'], family=sample['regime'], language=sample['language'], support_count=len(sample['unit_texts']),
                    pair_group=sample.get('pair_group'), expected=sample['response'], answer=answer,
                    complete=complete, hit=complete and correct)

    grouped = defaultdict(list)
    for sample in build_synthetic_twin_samples('dev'):
        grouped[tuple(sample['unit_texts'])].append(sample)
    by_mode = {mode: [] for mode in modes}
    official_detail = []
    with torch.inference_mode():
        for texts, samples in grouped.items():
            deltas = [compiler.encode_unit(text) for text in texts]
            single_slot = len(deltas) == 1
            demux_lora, demux_bias = merge_unit_deltas(deltas, mode='demux_coh')
            for sample in samples:
                with apply_request_deltas(
                    model, [demux_lora], [demux_bias],
                    batch_slot_counts=[len(deltas)],
                    demux_params=compiler.demux_params,
                    base_coadapt=compiler.base_coadapt,
                ):
                    by_mode['demux_coh'].append(decode(sample))
            for mode in legacy_modes[:1] if single_slot else legacy_modes:
                lora, bias = merge_unit_deltas(deltas, mode=mode)
                rows = []
                for sample in samples:
                    with apply_request_deltas(model, [lora], [bias]):
                        rows.append(decode(sample))
                for target in legacy_modes if single_slot else (mode,):
                    by_mode[target].extend(rows)
            detail = [sample for sample in samples if sample['regime'] == 'detail']
            if detail:
                lora, bias = official.encode_unit(texts[0])
                for sample in detail:
                    with apply_request_deltas(model, [lora], [bias]):
                        official_detail.append(decode(sample))

    def tally(results):
        return dict(hits=sum(results), total=len(results), accuracy=mean(results))

    arms, scores = {}, {}
    for mode, rows in by_mode.items():
        families, pairs = defaultdict(list), defaultdict(list)
        for row in rows:
            families[row['family']].append(row['hit'])
            if row['pair_group'] is not None:
                pairs[row['pair_group']].append(row['hit'])
        by_family = {family: tally(hits) for family, hits in families.items()}
        paired = tally([all(hits) for hits in pairs.values()])
        arms[mode] = dict(by_family=by_family, paired=paired, rows=rows)
        scores[mode] = tuple(stats['hits'] for stats in by_family.values()) + (paired['hits'],)
    winners = [mode for mode, score in scores.items() if mode != incumbent and all(
        score != other and all(a >= b for a, b in zip(score, other, strict=True))
        for rival, other in scores.items() if rival != mode
    )]
    selected = winners[0] if len(winners) == 1 else incumbent
    baseline = tally([row['hit'] for row in official_detail])
    detail = arms[selected]['by_family']['detail']
    enumeration = arms[selected]['by_family']['enumeration']
    detail_gain_pp = 100 * (detail['hits'] - baseline['hits']) / detail['total']
    gate_passed = (detail_gain_pp >= 15 or detail['accuracy'] >= max(0.75, baseline['accuracy'])) and enumeration['accuracy'] >= 0.6
    _write_json(out_root / 'synthetic_twin_canary.json', dict(
        split='dev', support='force_exact', checkpoint=str(checkpoint_path), arms=arms,
        incumbent_merge_mode=incumbent, selected_merge_mode=selected,
        official_detail=dict(**baseline, rows=official_detail), detail_gain_pp=detail_gain_pp, gate_passed=gate_passed,
    ))
    if selected != incumbent:
        _write_json(manifest_path, dict(manifest, merge_mode=selected))
    print(f'[stage1b] Synthetic twin gate passed={gate_passed} merge_mode={selected} '
          f'detail_gain={detail_gain_pp:+.1f}pp enumeration={enumeration["hits"]}/{enumeration["total"]}', flush=True)
    return 0 if gate_passed else 1


def _run_self_check() -> int:
    by_id = {s['qid']: s for s in (*_B8_SWAP_SPECS, *_HIDDEN_SWAP_SPECS, *_FRESH_OOD_SWAP_SPECS)}
    wi = by_id['white_ink_rule']
    assert _match_val('不能印白色，因为三号机没有配置白墨通道。', wi['val_a'])
    assert not _match_val('不能印白色，没有双通道白墨喷头。', wi['val_b'])
    assert _match_val('可以，已升级双通道白墨喷头，能直接承印。', wi['val_b'])
    qc = by_id['qc_retain_samples']
    assert _match_val('12 件', qc['val_a']) and not _match_val('2012 年封存 36 件', qc['val_a'])
    assert _match_val('36 件', qc['val_b']) and not _match_val('136', qc['val_b'])
    ct = by_id['hidden_cold_temp']
    assert _match_val('-18℃', ct['val_a']) and not _match_val('-18℃', ct['val_b'])
    assert _match_val('4℃', ct['val_b']) and not _match_val('14℃', ct['val_b']) and not _match_val('2024 年 -18℃', ct['val_b'])
    print(json.dumps({'self_check': 'ok', 'swap_specs': len(by_id)}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description='RPMB-Spec Stage 1-B 3-Gate + Anti-Overfit Canary Runner.')
    parser.add_argument('--self-check', action='store_true')
    parser.add_argument('--server-url')
    parser.add_argument('--pubdata-dir', type=Path)
    parser.add_argument('--assets-dir', type=Path)
    parser.add_argument('--out-root', type=Path)
    parser.add_argument('--longmemeval-path', type=Path, default=None)
    parser.add_argument('--run-synthetic-twin-gate', action='store_true',
                        help='score synthetic dev samples directly from a bilingual_resampler checkpoint before freezing')
    parser.add_argument('--checkpoint-path', type=Path)
    parser.add_argument('--base-dir', type=Path)
    parser.add_argument('--d2l-repo-dir', type=Path)
    args = parser.parse_args()
    if args.self_check:
        return _run_self_check()
    if args.out_root is None:
        parser.error('the following arguments are required: --out-root')

    if args.run_synthetic_twin_gate:
        if not all((args.checkpoint_path, args.base_dir, args.d2l_repo_dir)):
            parser.error('--run-synthetic-twin-gate requires --checkpoint-path, --base-dir and --d2l-repo-dir')
        return run_synthetic_twin_gate(args.checkpoint_path, args.base_dir, args.d2l_repo_dir, args.out_root)
    if not all((args.server_url, args.pubdata_dir, args.assets_dir)):
        parser.error('public gates require --server-url, --pubdata-dir and --assets-dir')

    from dsh_bridge import public_mem_bench as pmb
    from rolling.sandbox_suites import build_rolling_suites

    build_rolling_suites()
    token = os.environ.get('DSH_BRIDGE_TOKEN', '')
    out_root: Path = args.out_root
    prep_dir = out_root / '_prepared_slices'
    prep_dir.mkdir(parents=True, exist_ok=True)

    print('[stage1b] Gate 1: B8, Hidden, and Fresh-OOD blind swap holdouts (ctx_stream beta0 and kb_omega)...', flush=True)
    b8_ctx = run_swap_suite(args.server_url, token, _B8_SWAP_SPECS, 'b8', 'ctx_stream', out_root / 'gate1_b8_ctx_beta0.json')
    b8_kb = run_swap_suite(args.server_url, token, _B8_SWAP_SPECS, 'b8', 'kb_omega', out_root / 'gate1_b8_kb_omega.json')
    hid_ctx = run_swap_suite(args.server_url, token, _HIDDEN_SWAP_SPECS, 'hidden', 'ctx_stream', out_root / 'gate1_hidden_ctx_beta0.json')
    hid_kb = run_swap_suite(args.server_url, token, _HIDDEN_SWAP_SPECS, 'hidden', 'kb_omega', out_root / 'gate1_hidden_kb_omega.json')
    ood_ctx = run_swap_suite(args.server_url, token, _FRESH_OOD_SWAP_SPECS, 'fresh_ood', 'ctx_stream', out_root / 'gate1_fresh_ood_ctx_beta0.json')
    ood_kb = run_swap_suite(args.server_url, token, _FRESH_OOD_SWAP_SPECS, 'fresh_ood', 'kb_omega', out_root / 'gate1_fresh_ood_kb_omega.json')
    print(f'[stage1b] Gate 1 results: b8_ctx={b8_ctx["cf_pair_wins"]}/8 b8_kb={b8_kb["cf_pair_wins"]}/8 '
          f'hidden_ctx={hid_ctx["cf_pair_wins"]}/4 hidden_kb={hid_kb["cf_pair_wins"]}/4 '
          f'fresh_ood_ctx={ood_ctx["cf_pair_wins"]}/8 fresh_ood_kb={ood_kb["cf_pair_wins"]}/8', flush=True)

    arms_otome = ('native', 'base', 'shared_phi_empty', 'bridge_beta0',
                  'raw_bare_notebook', 'omega_notebook', 'bridge_notebook')
    arms_conv = ('native', 'base', 'shared_phi_empty', 'bridge_beta0', 'bridge_betaw',
                 'raw_bare_notebook', 'omega_notebook', 'bridge_notebook')
    arms_dual = ('native', 'base', 'shared_phi_empty', 'bridge_beta0', 'bridge_betaw', 'bridge',
                 'raw_bare_notebook', 'omega_notebook', 'bridge_notebook')

    locomo_slice = prepare_locomo_slice(args.assets_dir / 'locomo10.json', prep_dir / 'locomo_conv26_strat25.json')
    mab_slice = prepare_mab_slice(args.pubdata_dir / 'mab_cr.jsonl', prep_dir / 'mab_cr_sh_mh_24.jsonl')
    persona_ids_path = prep_dir / 'subset_persona_210.json'
    if not persona_ids_path.is_file():
        _write_json(persona_ids_path, ['210'])
    lme_ids_path = prep_dir / 'subset_lme_canary6.json'
    if not lme_ids_path.is_file():
        _write_json(lme_ids_path, ['118b2229', '0ea62687', '195a1a1b', '2a1811e2', '6a1eabeb', '15745da0_abs'])
    lme_src = args.longmemeval_path or (args.pubdata_dir / 'longmemeval_s_cleaned.json')

    slice_specs = (
        ('slice1_otome', 'otome_chatter', None, None, 'ctx_stream', 0, 256, arms_otome),
        ('slice2_locomo', 'locomo', locomo_slice, None, 'ctx_stream', 512, 512, arms_conv),
        ('slice3_mab_cr', 'memory_agent_bench', mab_slice, None, 'dual', 512, 256, arms_dual),
        ('slice4_personamem_v2', 'personamem_v2', args.pubdata_dir / 'personamem_v2', persona_ids_path, 'ctx_stream', 512, 256, arms_conv),
        ('slice5_longmemeval_s', 'longmemeval_s', lme_src, lme_ids_path, 'ctx_stream', 512, 256, arms_conv),
    )

    gates = {}
    slice_audits = {}
    for folder, bench, data_path, subset_path, track, near_w, max_tok, arms in slice_specs:
        s_dir = out_root / folder
        print(f'[stage1b] Running {folder} ({bench}, track={track}, near_w={near_w}, arms={len(arms)})...', flush=True)
        summary = pmb.run_public_benchmark(
            bench=bench, data_path=data_path, server_url=args.server_url, out_dir=s_dir,
            arms=arms, auth_token=token, subset_ids_path=subset_path, max_tokens=max_tok,
            max_context_chars=800000, ingest_batch_size=1024, timeout_s=3600.0,
            ingest_track=track, near_window_tokens=near_w,
        )
        manifest_keys = pmb.load_manifest_keys(summary)
        summary_path = s_dir / f'{bench}_summary.json'
        replay_path = s_dir / f'{bench}_replay_2x2.json'
        if not replay_path.is_file():
            pmb.run_stage0_2x2_replay(
                predictions_path=s_dir / f'{bench}_predictions.jsonl', server_url=args.server_url,
                out_path=replay_path, auth_token=token, max_tokens=max_tok, timeout_s=1800.0,
            )
        causal = pmb.build_stage0_causal_summary(summary_path, replay_2x2_path=replay_path, manifest_keys=manifest_keys)
        _write_json(s_dir / f'{bench}_stage1b_causal_summary.json', causal)
        pred_rows = [json.loads(line) for line in (s_dir / f'{bench}_predictions.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        bn_rows = [r for r in pred_rows if r.get('arm') == 'bridge_notebook']
        slice_audits[folder] = dict(
            min_active_units=min((int(r.get('active_units', 0)) for r in bn_rows), default=0),
            max_prior_history_chars=max((int(r.get('prior_turn_history_chars', 0)) for r in bn_rows), default=0),
        )
        gate_arms = tuple(a for a in ('bridge_notebook', 'bridge', 'bridge_betaw', 'bridge_beta0') if a in arms)
        gates[folder] = {
            arm: pmb.check_public_gate(summary_path, system_arm=arm, manifest_keys=manifest_keys)
            for arm in gate_arms
        }
        print(f'[stage1b] {folder} bridge_notebook gate={gates[folder]["bridge_notebook"]["gate_passed"]} '
              f'S_sys={gates[folder]["bridge_notebook"]["S_sys"]:.4f} vs S_native={gates[folder]["bridge_notebook"]["S_native"]:.4f} '
              f'min_slots={slice_audits[folder]["min_active_units"]} near_chars={slice_audits[folder]["max_prior_history_chars"]} '
              f'(non_complete_sys={gates[folder]["bridge_notebook"]["by_arm"]["bridge_notebook"]["non_complete_count"]}, '
              f'non_complete_nat={gates[folder]["bridge_notebook"]["by_arm"]["native"]["non_complete_count"]})', flush=True)

    no_bleed = all(s['cross_bleed_rate'] == 0.0 for s in (b8_ctx, b8_kb, hid_ctx, hid_kb, ood_ctx, ood_kb))
    fresh_ood_ok = (ood_ctx['cf_pair_wins'] >= 7 and ood_kb['cf_pair_wins'] >= 7
                    and (ood_ctx['cf_pair_wins'] + ood_kb['cf_pair_wins']) >= 15)
    master = dict(
        plan='RPMB-Spec',
        stage='Stage 1-B',
        gate1=dict(
            b8_ctx_beta0=b8_ctx, b8_kb_omega=b8_kb,
            hidden_ctx_beta0=hid_ctx, hidden_kb_omega=hid_kb,
            fresh_ood_ctx_beta0=ood_ctx, fresh_ood_kb_omega=ood_kb,
        ),
        gate2_public_gates=gates,
        slice_audits=slice_audits,
        all_gates_passed=bool(
            b8_ctx['cf_pair_wins'] == 8 and b8_kb['cf_pair_wins'] == 8
            and hid_ctx['cf_pair_wins'] == 4 and hid_kb['cf_pair_wins'] == 4
            and fresh_ood_ok and no_bleed
            and slice_audits['slice1_otome']['min_active_units'] > 0
            and slice_audits['slice1_otome']['max_prior_history_chars'] == 0
            and all(g['bridge_notebook']['gate_passed'] for g in gates.values())
        ),
    )
    _write_json(out_root / 'stage1_b_master_summary.json', master)
    print(f'[stage1b] MASTER SUMMARY: all_gates_passed={master["all_gates_passed"]}', flush=True)
    return 0


if __name__ == '__main__':
    experiment_dir = (Path(__file__).resolve().parent / '../../../实验').resolve()
    if experiment_dir.is_dir():
        sys.path.append(str(experiment_dir))
    raise SystemExit(main())
