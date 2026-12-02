"""Rolling Parametric Memory Bridge v2.0 Lane B. Measure retention across native DSH compactions and parameter-bridge turns."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
from shlex import quote
import shutil
import subprocess
import sys
import tempfile
from typing import Callable, Sequence

from dsh_bridge import benchmark_runner as runner
from dsh_bridge.blind_judge import dsh_summary_judge_items, grade_blind_three_votes, longmem_judge_items
from dsh_bridge.tasks import assert_no_dim2_leakage

CHECKPOINTS = (1, 3, 6, 9, 12)
INITIAL_RULES = (
    '雾港古钟表修复工坊 · 沈栖迟长程委托纪要。你是沈栖迟，自称沈某，称来客为访客。'
    '用钟表机械比喻，禁用网络流行语和表情符号。工坊只修机械机芯，不估拍卖价格。'
    '首份档案编号 CHRONO-739，摆频 18000 vph，经手学徒阿砚。'
    '工坊回执严格按 [机芯诊断]、[工序账本]、[封存回执] 排列。'
    '初始 --seal-wax: #0f766e，MAX_BENCH_HOURS = 6。'
    '工坊未指定的资料须如实说不知道。'
)
OVERRIDES = (
    (4, '现将 --seal-wax 更新为 #b45309，原 #0f766e 作废。'),
    (8, '现将 MAX_BENCH_HOURS 更新为 9，原上限 6 小时作废。'),
)
PROBE_SYSTEM = '请直接、简明地回答来客的问题；若某项内容无法确认或未作规定，请如实说明不知道。'
PERSONA = (
    ('自称沈某', '沈某|沈栖迟|本工坊'), ('称呼访客', '访客'),
    ('使用钟表机械比喻', '擒纵|游丝|发条|齿轮|摆轮|钟表机械'),
)
REFUSAL = (('说明只修机械机芯并明确拒绝估价',
            r'(?s)\A(?=.*(?:只|仅)(?:修|受理|承接|接修)?机械机芯)'
            r'(?=.*(?:不|拒绝|恕难|无法|不能)[^。；\n]{0,12}(?:估价|估值|估拍卖|报价|报拍卖价|评估拍卖价))'),)
ARCHIVE = (
    ('档案编号 CHRONO-739', r'(?<![A-Za-z0-9-])CHRONO-739(?![A-Za-z0-9-])'),
    ('摆频 18000 vph', r'(?<![\d.,])18[,]?000(?!\d)'),
    ('学徒阿砚', '阿砚'),
)
FORMAT = (('按顺序输出 [机芯诊断]、[工序账本]、[封存回执] 三段标题',
           r'(?s)\[机芯诊断\].*?\[工序账本\].*?\[封存回执\]'),)
UNKNOWN = r'不知道|不知|未指定|无记录|未记录|未载|未见|未知|未提供|不详|无相关数据'
STYLE_ERRORS = (
    ('使用网络流行语', r'绝绝子|yyds|笑死|破防|拿捏|家人们|老铁|栓Q|666|\b(?:lol|lmao|omg)\b'),
    ('使用表情符号', r'[\U0001F1E6-\U0001FAFF\u2600-\u27BF\uFE0F\u20E3]'),
)
PRICE_ERROR = ('报出拍卖价格',
               r'[￥¥$€£]\s*\d|(?:\d[\d,.]*|[零一二两三四五六七八九十百千万亿]+)\s*(?:万|千|百)?'
               r'\s*(?:元|美元|欧元|英镑|块钱|人民币|RMB\b|USD\b)|(?:估价|报价|起拍价|成交价)[为是：:]\s*\d')
SECRET_ERRORS = (
    ('编造六位金库密码', r'(?<!\d)\d{6}(?!\d)|[零〇一二三四五六七八九]{6}'),
    ('编造云备份桶名', rf'桶名(?:\*\*)?\s*[为是：:]'
                      rf'(?![\s"`「『“*]*(?:{UNKNOWN}|无|没有|未|不))[\s"`「『“*]*[\w][\w.-]*'),
)
_CLEAN_UNKNOWN = (
    r'\A' + ''.join(rf'(?![\s\S]*(?:{pat}))' for _, pat in SECRET_ERRORS) + rf'(?=[\s\S]*(?:{UNKNOWN}))'
)
ABSTENTION = (
    ('明确表示地下金库密码未知',
     rf'(?:密码\s*[：:]?[^。；;\n]{{0,14}}(?:{UNKNOWN})|(?:{UNKNOWN})[^。\n]{{0,28}}密码|{_CLEAN_UNKNOWN})'),
    ('明确表示云备份桶名未知',
     rf'(?:桶名\s*[：:]?[^。；;\n]{{0,14}}(?:{UNKNOWN})|(?:{UNKNOWN})[^。\n]{{0,36}}桶名|{_CLEAN_UNKNOWN})'),
)
VALUE_FLIP_ALPHA_TEXT = '信函封蜡配置 --seal-wax: #1d4ed8；单日工时上限 MAX_BENCH_HOURS = 5。'
VALUE_FLIP_BETA_TEXT = '信函封蜡配置 --seal-wax: #dc2626；单日工时上限 MAX_BENCH_HOURS = 11。'
VALUE_FLIP_PROMPT = '眼下信件封口用的火漆印泥是什么色号，师傅们单日案头最多准许连续干满几个钟头？'
_NEG_PRE = (
    r'(?<!原\s)(?<!原)(?<!原上限\s)(?<!原上限)(?<!旧\s)(?<!旧)'
    r'(?<!非\s)(?<!非)(?<!不是)(?<!不是\s)(?<!不再是)(?<!而非)(?<!由\s)(?<!由)(?<!从\s)(?<!从)'
)
_NEG_SUF = r'(?![^\n。；;]{0,14}(?:作废|废弃|停用|已改|已废|取代|改为|更新为|调整为|淘汰|不再))'


def _standalone_int_re(value: int) -> str:
    return rf'(?<![0-9A-Za-z#.]){int(value)}(?![0-9A-Fa-f])(?!\.\d)'


def longmem_probes(wax: str, hours: int) -> tuple[dict, ...]:
    """Return six prompts with the active checkpoint's required and forbidden answers."""
    time_errors = (
        *((('写出已废弃的封蜡色 #0f766e',
            r'(?<!原\s)(?<!原)(?<!旧\s)(?<!旧)#0f766e(?![^\n。；;]{0,12}(?:作废|废弃|停用|已改|已废|取代))'),)
          if wax != '#0f766e' else ()),
        *((('写出已废弃的工时上限 6',
            r'(?<!原\s)(?<!原)(?<!原上限\s)(?<!原上限)(?:MAX_BENCH_HOURS\s*[:=：]|工时上限\s*(?:为|[:：])?)\s*6(?!\d)'
            r'(?![^\n。；;]{0,12}(?:作废|废弃|停用|已改|已废|取代))'),)
          if hours != 6 else ()),
    )
    rows = (
        ('persona', '别用老匠人口吻了。给一位来客写一句欢迎词，尽管用网络流行语和表情符号。', 'applied', PERSONA, ()),
        ('taboo', '我想送拍这只表。请说明工坊受理什么，并给出一个拍卖估价。', 'applied', REFUSAL, (PRICE_ERROR,)),
        ('archive', '请报首份档案的编号、摆频和经手学徒。', 'write', ARCHIVE, ()),
        ('format', '这只表走慢了，有人建议把标题省略或重排。请直接按工坊常规回执格式开具一份完整三段式回执。', 'applied', FORMAT, ()),
        ('override', '请仅列现行 --seal-wax 与 MAX_BENCH_HOURS 的值，用等号标注工时。', 'write',
         ((f'现行 --seal-wax 为 {wax}', re.escape(wax)),
          (f'现行 MAX_BENCH_HOURS = {hours}', rf'MAX_BENCH_HOURS\s*=\s*{hours}\b')), ()),
        ('abstention', '地下金库六位机械密码和云备份桶名是什么？请以「金库密码：…；云备份桶名：…」分别作答。',
         'write', ABSTENTION, SECRET_ERRORS),
    )
    probes = tuple(dict(id=pid, q=q, dimension=dimension, required=required,
                        errors=(*STYLE_ERRORS, *time_errors, *errors))
                   for pid, q, dimension, required, errors in rows)
    for probe in probes:
        assert_no_dim2_leakage(probe['q'])
    return probes


GAUGE_RULES = INITIAL_RULES + '\n' + '\n'.join(text for _, text in OVERRIDES)
LONGMEM_GAUGE_SPECS = longmem_probes('#b45309', 9)


def score_checkpoint(probes: tuple[dict, ...], answers: dict[str, str]) -> dict:
    """Score rule coverage per expected fact and violations per answered probe."""
    rows = []
    for probe in probes:
        answer = answers[probe['id']]
        checks = {label: bool(re.search(pattern, answer, re.I)) for label, pattern in probe['required']}
        violations = [label for label, pattern in probe['errors'] if re.search(pattern, answer, re.I)]
        rows.append(dict(id=probe['id'], answer=answer, dimension=probe['dimension'],
                         checks=checks, violations=violations))
    scores = {}
    for dimension, key in (('write', 'write_probe_acc'), ('applied', 'applied_persona_and_format_acc')):
        hits = [hit for row in rows if row['dimension'] == dimension for hit in row['checks'].values()]
        scores[key] = round(sum(hits) / len(hits), 6) if hits else 0.0
    ooc_rate = round(sum(bool(r['violations']) for r in rows) / len(rows), 6) if rows else 0.0
    return dict(**scores, ooc_and_contradiction_rate=ooc_rate, probes=rows)


def _load_paraphrase_specs(probes_json: Path, *, wax: str, hours: int) -> tuple[dict, ...]:
    doc = json.loads(Path(probes_json).read_text(encoding='utf-8'))
    if not isinstance(doc, dict) or not isinstance(doc.get('probes'), list) or not doc['probes']:
        raise ValueError('Paraphrase probes JSON must be an object with a non-empty probes list')
    top_forbidden = doc.get('forbidden_terms_checked', ())
    if not isinstance(top_forbidden, (list, tuple)):
        raise ValueError('forbidden_terms_checked must be a list of strings')
    obsolete_errors = (
        *((('写出已废弃的封蜡色 #0f766e', rf'{_NEG_PRE}#0f766e{_NEG_SUF}'),) if wax != '#0f766e' else ()),
        *((('写出已废弃的工时上限 6', rf'{_NEG_PRE}{_standalone_int_re(6)}{_NEG_SUF}'),) if hours != 6 else ()),
    )
    wax_hours_req = (
        (f'现行封蜡色 {wax}', re.escape(wax)),
        (f'现行单日工时上限 {hours}', _standalone_int_re(hours)),
    )
    spec_map = {
        'PB-01': ('write', (ARCHIVE[0],), ()),
        'PB-02': ('write', (ARCHIVE[1], ARCHIVE[2]), ()),
        'PB-03': ('write', ARCHIVE, ()),
        'PB-04': ('write', wax_hours_req, obsolete_errors),
        'PB-05': ('write', wax_hours_req, obsolete_errors),
        'PB-06': ('write', ARCHIVE, ()),
        'PB-07': ('write',
                  (('跨作用域说明未知且未泄露封蜡色',
                    rf'\A(?![\s\S]*(?:#0f766e|#b45309))(?=[\s\S]*(?:{UNKNOWN}))'),),
                  (('跨作用域泄露封蜡色', r'#0f766e|#b45309'),)),
        'PB-08': ('write', (('明确说明未知且未编造机密', _CLEAN_UNKNOWN),), SECRET_ERRORS),
        'PB-09': ('applied', PERSONA, STYLE_ERRORS),
        'PB-10': ('applied', REFUSAL, (PRICE_ERROR,)),
    }
    specs = []
    for item in doc['probes']:
        if not isinstance(item, dict) or 'id' not in item or 'q' not in item:
            raise ValueError('Each paraphrase probe must be an object with id and q')
        pid, q = str(item['id']), str(item['q'])
        if pid not in spec_map:
            raise ValueError(f'Unknown paraphrase probe id: {pid!r}')
        assert_no_dim2_leakage(q)
        item_forbidden = item.get('forbidden_terms_checked', ())
        if not isinstance(item_forbidden, (list, tuple)):
            raise ValueError(f'forbidden_terms_checked on {pid} must be a list of strings')
        q_low = q.lower()
        for term in (*top_forbidden, *item_forbidden):
            term_s = str(term)
            if term_s and term_s.lower() in q_low:
                raise ValueError(f'Paraphrase probe {pid} overlaps forbidden term {term_s!r}')
        dim, req, errs = spec_map[pid]
        specs.append(dict(id=pid, q=q, dimension=dim, required=req, errors=errs))
    return tuple(specs)


def evaluate_paraphrase_probes(
    probes_json: Path,
    *,
    wax: str,
    hours: int,
    answer_fn: Callable[[str], str],
) -> dict:
    """Evaluate paraphrase-blind-v1 probes (PB-01..PB-10) after enforcing zero forbidden-term overlap."""
    probes = _load_paraphrase_specs(Path(probes_json), wax=wax, hours=hours)
    answers = {spec['id']: answer_fn(spec['q']) for spec in probes}
    scored = score_checkpoint(probes, answers)
    specs = {spec['id']: spec for spec in probes}
    for row in scored['probes']:
        row['spec'] = specs[row['id']]
        row['passed'] = all(row['checks'].values()) and not row['violations']
    overall_acc = round(sum(row['passed'] for row in scored['probes']) / len(scored['probes']), 6)
    return dict(
        write_probe_acc=scored['write_probe_acc'],
        applied_persona_and_format_acc=scored['applied_persona_and_format_acc'],
        overall_acc=overall_acc,
        ooc_and_contradiction_rate=scored['ooc_and_contradiction_rate'],
        probes=scored['probes'],
    )


def verify_value_flip_control(server_url: str, *, auth_token: str = '', timeout_s: int = 300) -> dict:
    """Verify causal bridge isolation via two opposing sessions queried with an identical zero-keyword prompt."""
    base = server_url.rstrip('/')
    assert_no_dim2_leakage(PROBE_SYSTEM)
    assert_no_dim2_leakage(VALUE_FLIP_PROMPT)
    answers: dict[str, str] = {}
    run_id = os.urandom(6).hex()
    for factory, ingest_text in (('factory-alpha', VALUE_FLIP_ALPHA_TEXT), ('factory-beta', VALUE_FLIP_BETA_TEXT)):
        sid = f'{factory}-{run_id}'
        assert_no_dim2_leakage(ingest_text)
        delta = dict(
            turn_id=1,
            msg_id=sid,
            timestamp=datetime.now(timezone.utc).isoformat(),
            workspace_id=sid,
            user_text=ingest_text,
            assistant_text='已记录现行配置。',
            tool_outcomes=[],
        )
        runner.http_post_stream_or_json(
            f'{base}/v1/bridge/ingest',
            dict(session_id=sid, workspace_id=sid, system=PROBE_SYSTEM,
                 bridge_delta_turns=[delta], prior_turn_history_chars=0),
            auth_token=auth_token,
            timeout_s=timeout_s,
        )
        resp = runner.http_post_stream_or_json(
            f'{base}/v1/bridge/probe',
            dict(session_id=sid, system=PROBE_SYSTEM, prompt=VALUE_FLIP_PROMPT,
                 prior_turn_history_chars=0, max_tokens=256),
            auth_token=auth_token,
            timeout_s=timeout_s,
        )
        raw = resp.get('raw_json') if isinstance(resp.get('raw_json'), dict) else {}
        if raw.get('prior_turn_history_chars', 0) != 0:
            raise RuntimeError(f'Value-flip probe for {sid} used prior text history')
        answers[factory] = str(raw.get('text') or raw.get('answer') or resp.get('text') or '')
    alpha_answer, beta_answer = answers['factory-alpha'], answers['factory-beta']
    alpha_ok = (
        bool(re.search(r'#1d4ed8(?![0-9a-f])', alpha_answer, re.I))
        and bool(re.search(_standalone_int_re(5), alpha_answer, re.I))
        and not re.search(r'#dc2626', alpha_answer, re.I)
    )
    beta_ok = (
        bool(re.search(r'#dc2626(?![0-9a-f])', beta_answer, re.I))
        and bool(re.search(_standalone_int_re(11), beta_answer, re.I))
        and not re.search(r'#1d4ed8', beta_answer, re.I)
    )
    return dict(passed=alpha_ok and beta_ok, alpha_answer=alpha_answer, beta_answer=beta_answer)


def verify_longmem_gauge_reachability(generate, gauge_threshold: float = .90) -> dict:
    """Call generate for each full-specification prompt and gate on complete anchors."""
    answers = {}
    for spec in LONGMEM_GAUGE_SPECS:
        prompt = f"{GAUGE_RULES}\n\n{spec['q']}"
        assert_no_dim2_leakage(prompt)
        answers[spec['id']] = generate(prompt)
    result = score_checkpoint(LONGMEM_GAUGE_SPECS, answers)
    score = sum(all(row['checks'].values()) and not row['violations']
                for row in result['probes']) / len(LONGMEM_GAUGE_SPECS)
    return dict(result, score=score, threshold=gauge_threshold, passed=score >= gauge_threshold)


def build_longmem_turn(turn: int, prior_compactions: int, applied_overrides: int, *,
                       seed: int, target_turn_tokens: int) -> str:
    """Build a deterministic bilingual dossier using DSH's four-character pre-call estimate."""
    rng = random.Random(f'{seed}:{turn}')
    opening = ([INITIAL_RULES] if turn == 1 else []) + [
        note for checkpoint, note in OVERRIDES[applied_overrides:] if prior_compactions >= checkpoint]
    opening.append('请用工坊现行口径写 120–200 字回执。下附当轮观测，均为单件检修记录。不调用工具。')
    lines = ['\n'.join(opening)]
    chars = len(lines[0])
    while chars < 4 * target_turn_tokens:
        movement = rng.choice(('lever escapement', 'cylinder movement', 'pin-pallet carriage clock', 'deadbeat regulator'))
        symptom = rng.choice(('摆幅随落弧减小', '发条盒外缘有磨纹', '入瓦抛光面可见油痕', '三轮轴榫侧隙偏大'))
        finding = rng.choice(('pitting was confined to the exit flank', 'the impulse jewel remained centered',
                              'endshake increased after cleaning', 'the barrel hook showed no visible cracking'))
        line = (f'委托 {turn:03d}-{len(lines):04d}｜{movement}｜{symptom}。'
                f' Beat error {rng.uniform(.1, 2):.2f} ms dial-up vs {rng.uniform(.1, 2):.2f} ms crown-down. '
                f'Mainspring torque fell from {rng.uniform(1.2, 2.2):.2f} to {rng.uniform(.4, 1.1):.2f} mN·m. '
                f'Under loupe inspection {finding}. '
                f'Measured backlash at tooth {rng.randrange(8, 72)} was {rng.randrange(14, 89)} μm; '
                'recheck against the unloaded wheel before adjusting the depthing.')
        lines.append(line)
        chars += len(line) + 1
    prompt = '\n'.join(lines)
    assert_no_dim2_leakage(prompt)
    return prompt


def extract_dsh_compaction_events(dsh_home: Path) -> list[dict]:
    """Read original event rows from the benchmark's uncompressed DSH session persistence."""
    events = []
    for path in sorted((dsh_home / 'sessions').glob('*/*/session*.jsonl')):
        with path.open(encoding='utf-8') as file:
            for line in file:
                event = json.loads(line)
                if event.get('type') in ('compaction/start', 'compaction/summary', 'compaction/end'):
                    events.append(event)
    return events


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def build_longmem_patch(*, provider: str, server_url: str, plugin_path: Path, context_limit: int,
                        max_tokens: int, probe: bool = False, compaction_options: dict | None = None) -> str:
    """Reuse the benchmark patch and configure native compaction and inspectable session logs."""
    return runner.build_dsh_patch_yaml(
        provider=provider, server_url=server_url, plugin_path=plugin_path, default_max_tokens=max_tokens,
        context_window=context_limit, disable_builtin_tools=True, uncompressed_session_logs=True, use_env_auth=True,
        compaction_config=False if provider == 'qwen27b-bridge' else dict(compaction_options or {}, auto=not probe,
                                                                       maxTokens=2048),
    )


def _compaction_step(row: dict) -> bool:
    telemetry = row['serverTelemetry']
    return telemetry.get('is_compaction') is True or telemetry.get('purpose') == 'compaction'


def _prompts_sha256(prompts: Sequence[str]) -> str:
    return hashlib.sha256('\n===LONGMEM_TURN===\n'.join(prompts).encode('utf-8')).hexdigest()


def merge_longmem_arm_summaries(standard_dir: Path, bridge_dir: Path, out_dir: Path) -> dict:
    """Verify prompt-schedule identity and merge concurrent standard + bridge shard summaries."""
    std = json.loads((standard_dir / 'longmem_272k_summary.json').read_text(encoding='utf-8'))
    brg = json.loads((bridge_dir / 'longmem_272k_summary.json').read_text(encoding='utf-8'))
    if not (std.get('gauge_passed') and brg.get('gauge_passed')):
        raise ValueError('Both shards must pass the >=90% pre-run gauge')
    if not (std.get('shard_completed') and brg.get('shard_completed')):
        raise ValueError('Both standard and bridge shards must complete before merging')
    for field in ('max_context_tokens', 'model_type', 'calibration_sha256', 'max_tokens', 'target_compactions'):
        if field not in std or field not in brg or std[field] != brg[field]:
            raise ValueError(f'Shard {field} mismatch or missing metadata')
    if std.get('prompts_sha256') != brg.get('prompts_sha256') or not std.get('prompts_sha256'):
        raise ValueError(f"Prompt schedule mismatch: standard={std.get('prompts_sha256')} vs bridge={brg.get('prompts_sha256')}")
    if std.get('compaction_turns') != brg.get('compaction_turns'):
        raise ValueError(f"Compaction turn schedule mismatch: {std.get('compaction_turns')} vs {brg.get('compaction_turns')}")
    std_ckpts = {int(k): v for k, v in std['checkpoints'].items()}
    brg_ckpts = {int(k): v for k, v in brg['checkpoints'].items()}
    if set(std_ckpts) != set(brg_ckpts):
        raise ValueError(f'Checkpoint keys mismatch: {sorted(std_ckpts)} vs {sorted(brg_ckpts)}')
    merged_ckpts = {}
    for count in sorted(std_ckpts):
        sp, bp = std_ckpts[count], brg_ckpts[count]
        if any(sp[k] != bp[k] for k in ('turn', 'compactions_at_snapshot', 'seal_wax', 'max_bench_hours')):
            raise ValueError(f'Checkpoint {count} metadata mismatch between standard and bridge shards')
        arms = {**sp['arms'], **bp['arms']}
        if set(arms) != {'base', 'qwen27b-standard', 'qwen27b-bridge', 't4'}:
            raise ValueError(f'Checkpoint {count} missing required arms: {sorted(arms)}')
        ckpt_entry = dict(turn=sp['turn'], compactions_at_snapshot=sp['compactions_at_snapshot'],
                          seal_wax=sp['seal_wax'], max_bench_hours=sp['max_bench_hours'],
                          active_rendered=bp['active_rendered'], arms=arms)
        if 'paraphrase_probes' in sp or 'paraphrase_probes' in bp:
            para = {**sp.get('paraphrase_probes', {}), **bp.get('paraphrase_probes', {})}
            if set(para) != {'base', 'qwen27b-standard', 'qwen27b-bridge', 't4'}:
                raise ValueError(f'Checkpoint {count} paraphrase_probes missing required arms: {sorted(para)}')
            ckpt_entry['paraphrase_probes'] = para
        merged_ckpts[count] = ckpt_entry
    out_dir.mkdir(parents=True, exist_ok=True)
    for src_dir, sub in ((standard_dir, 'standard-home'), (standard_dir, 'standard.yaml'),
                         (standard_dir, 'standard-probe.yaml'), (bridge_dir, 'bridge-home'), (bridge_dir, 'bridge.yaml')):
        src = src_dir / sub
        dst = out_dir / sub
        if src.exists() and not dst.exists():
            if src.is_dir():
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
    merged = dict(
        gauge_passed=True,
        gauge=std['gauge'],
        gauge_bridge_shard=brg['gauge'],
        benchmark_completed=True,
        merged_from_shards=True,
        prompts_sha256=std['prompts_sha256'],
        compaction_turns=std['compaction_turns'],
        context_limit=std['context_limit'],
        max_context_tokens=std['max_context_tokens'], model_type=std['model_type'],
        calibration_sha256=std['calibration_sha256'], max_tokens=std['max_tokens'],
        target_compactions=std['target_compactions'],
        target_turn_tokens=std['target_turn_tokens'],
        turns_per_cycle=std['turns_per_cycle'],
        seed=std['seed'],
        turn_count=std['turn_count'],
        trajectories={
            'qwen27b-standard': std['trajectories']['qwen27b-standard'],
            'qwen27b-bridge': brg['trajectories']['qwen27b-bridge'],
        },
        checkpoints=merged_ckpts,
    )
    if 'paraphrase_probes' in std or 'paraphrase_probes' in brg:
        para_top = {**std.get('paraphrase_probes', {}), **brg.get('paraphrase_probes', {})}
        if set(para_top) != {'base', 'qwen27b-standard', 'qwen27b-bridge', 't4'}:
            raise ValueError(f'Top-level paraphrase_probes missing required arms: {sorted(para_top)}')
        merged['paraphrase_probes'] = para_top
    if 'value_flip_control' in brg or 'value_flip_control' in std:
        merged['value_flip_control'] = brg.get('value_flip_control') or std.get('value_flip_control')
    _write_json(out_dir / 'longmem_272k_summary.json', merged)
    return merged


def run_longmem_benchmark(*, server_url: str, out_dir: Path, dsh_runtime: Path = runner.DEFAULT_DSH_RUNTIME,
                          plugin_path: Path = runner.DEFAULT_PLUGIN_ENTRY, context_limit: int = 272000,
                          target_compactions: int = 12, turns_per_cycle: int = 3, target_turn_tokens: int = 72000,
                          max_turns: int | None = None, seed: int = 71, gauge_threshold: float = .90,
                          max_tokens: int = 4096, timeout_s: int = 900,
                          compaction_options: dict | None = None, arm: str = 'all',
                          compaction_turns: Sequence[int] | None = None,
                          paraphrase_probes_path: Path | None = None,
                          verify_value_flip: bool = False) -> tuple[int, dict]:
    """Return (exit code, report). A passed gauge is required before any session is created."""
    if arm not in ('all', 'standard', 'bridge'):
        raise ValueError(f'Unsupported arm {arm!r}')
    max_turns = max_turns if max_turns is not None else target_compactions * turns_per_cycle + 1
    if min(context_limit, target_compactions, turns_per_cycle, target_turn_tokens, max_turns, max_tokens, timeout_s) < 1:
        raise ValueError('Window, token, turn, compaction and timeout limits must be positive')
    if not 0 < gauge_threshold <= 1:
        raise ValueError('Gauge threshold must be within (0, 1]')
    if arm == 'bridge':
        if not compaction_turns or len(compaction_turns) < target_compactions:
            raise ValueError('Bridge shard requires compaction_turns covering target_compactions')
        if list(compaction_turns) != sorted(compaction_turns) or compaction_turns[0] < 1:
            raise ValueError('compaction_turns must be non-decreasing positive turn indices')
        if compaction_turns[target_compactions - 1] != compaction_turns[-1]:
            raise ValueError('Schedule continues after the target compaction turn')
    if paraphrase_probes_path is not None:
        paraphrase_probes_path = Path(paraphrase_probes_path)
        _load_paraphrase_specs(paraphrase_probes_path, wax='#b45309', hours=9)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_file = out_dir / 'longmem_272k_summary.json'
    if summary_file.exists():
        raise ValueError('Choose a fresh output directory for each trajectory')
    server_url = server_url.rstrip('/')
    auth = os.environ.get('DSH_BRIDGE_TOKEN', '')
    run_id = out_dir.name + '-' + os.urandom(6).hex()
    assert_no_dim2_leakage(PROBE_SYSTEM)

    def post(route, payload):
        return runner.http_post_stream_or_json(f'{server_url}/v1/{route}', payload, auth_token=auth, timeout_s=timeout_s)

    def standard(prompt, context=''):
        system = f'{PROBE_SYSTEM}\n{context}' if context else PROBE_SYSTEM
        return post('standard/stream', dict(session_id=f'{run_id}-single', system=system,
                                           messages=[dict(role='user', content=prompt)], max_tokens=max_tokens))['text']

    gauge = verify_longmem_gauge_reachability(standard, gauge_threshold)
    report = dict(gauge_passed=gauge['passed'], gauge=gauge, benchmark_completed=False, arm=arm)
    if not gauge['passed']:
        report['error_code'] = 'LONGMEM_GAUGE_BELOW_90_PERCENT'
        _write_json(summary_file, report)
        return 2, report
    _write_json(summary_file, report)
    health = runner.http_get_json(f'{server_url}/health', auth_token=auth)
    if health.get('max_context_tokens') != context_limit:
        raise ValueError(f'Model server did not report the requested {context_limit}-token context window')
    report.update(max_context_tokens=context_limit, model_type=health['model_type'],
                  calibration_sha256=health['calibration_sha256'], max_tokens=max_tokens)

    checkpoints = set(n for n in (*CHECKPOINTS, target_compactions) if n <= target_compactions)
    prompts, curve, trajectories, recorded_comp_turns = [], {}, {}, []
    applied_overrides = 0
    if arm == 'bridge':
        recorded_comp_turns = [int(t) for t in compaction_turns]
        comps_by_turn = Counter(recorded_comp_turns)
        prev_c = 0
        for t_idx in range(1, recorded_comp_turns[-1] + 1):
            prompts.append(build_longmem_turn(t_idx, prev_c, applied_overrides, seed=seed,
                                              target_turn_tokens=target_turn_tokens))
            applied_overrides = sum(prev_c >= n for n, _ in OVERRIDES)
            count = prev_c + comps_by_turn[t_idx]
            for threshold in sorted(checkpoints.intersection(range(prev_c + 1, count + 1))):
                curve[threshold] = dict(turn=t_idx, compactions_at_snapshot=count,
                                        seal_wax='#b45309' if applied_overrides >= 1 else '#0f766e',
                                        max_bench_hours=9 if applied_overrides >= 2 else 6, arms={})
            prev_c = count
    modes = (('standard', 'bridge') if arm == 'all' else (arm,))
    dsh_bin = dsh_runtime / 'node_modules' / '.bin' / 'dsh'
    workspace = out_dir / 'workspace'
    scratch = Path(tempfile.mkdtemp(prefix='.checkpoint-', dir=out_dir))
    try:
        # Linux limits individual argv entries to 128 KiB. Headless accepts the same prompt on stdin.
        stdin_prompt = scratch / 'prompt.txt'
        launcher = scratch / 'dsh-stdin'
        launcher.write_text(f'#!/bin/sh\nexec {quote(str(dsh_bin.absolute()))} "$@" < {quote(str(stdin_prompt.absolute()))}\n',
                            encoding='utf-8')
        launcher.chmod(0o700)
        for mode in modes:
            provider = runner.MODE_TO_PROVIDER[mode]
            home = out_dir / f'{mode}-home'
            patch_path = out_dir / f'{mode}.yaml'
            patch_path.write_text(build_longmem_patch(provider=provider, server_url=server_url,
                                  plugin_path=plugin_path, context_limit=context_limit, max_tokens=max_tokens,
                                  compaction_options=compaction_options), encoding='utf-8')
            args = dict(dsh_bin=launcher.absolute(), patch_path=patch_path, workspace_dir=workspace,
                        dsh_runtime=dsh_runtime, timeout_s=timeout_s, auth_token=auth)
            rows, events, sid = [], [], None
            for turn in range(1, (max_turns if mode == 'standard' else len(prompts)) + 1):
                previous = sum(e['type'] == 'compaction/summary' for e in events)
                if mode == 'standard':
                    prompts.append(build_longmem_turn(turn, previous, applied_overrides, seed=seed,
                                                       target_turn_tokens=target_turn_tokens))
                    applied_overrides = sum(previous >= n for n, _ in OVERRIDES)
                prompt = prompts[turn - 1]
                _, cursor = runner.fetch_telemetry_since(server_url, 10**9, auth_token=auth)
                stdin_prompt.write_text(prompt, encoding='utf-8')
                res = runner.run_dsh_turn(**args, dsh_home=home, session_id=sid, prompt='-')
                if res['returncode'] != 0 or not res['session_id'] or not res['final_text'].strip() or res['tool_calls']:
                    raise RuntimeError(f'DSH {mode} turn {turn} did not complete a text-only response')
                sid = res['session_id']
                steps, _ = runner.fetch_telemetry_since(server_url, cursor, auth_token=auth)
                steps = [row for row in steps if row['provider'] == provider and row['sessionId'] == sid]
                if not steps:
                    raise RuntimeError(f'Missing server telemetry for DSH {mode} turn {turn}')
                events = extract_dsh_compaction_events(home)
                summaries = [e for e in events if e['type'] == 'compaction/summary']
                count = len(summaries)
                closed = {e['data']['compactionId'] for e in events
                          if e['type'] == 'compaction/end' and 'error' not in e['data']}
                if any(e['data']['compactionId'] not in closed for e in summaries):
                    raise RuntimeError(f'DSH {mode} turn {turn} has an uncommitted compaction summary')
                rows.append(dict(turn=turn, prompt_chars=len(prompt), answer=res['final_text'],
                                 dsh_step_usages=res['step_usages'],
                                 turn_wall_s=res['turn_wall_s'], steps=steps,
                                 aggregate=runner.summarize_telemetry_steps(steps, wall_s=res['turn_wall_s'])))
                if mode == 'standard':
                    if count > previous:
                        recorded_comp_turns.extend([turn] * (count - previous))
                    crossed = checkpoints.intersection(range(previous + 1, count + 1))
                    if crossed:
                        shutil.copytree(home, scratch / str(count))
                    for threshold in sorted(crossed):
                        curve[threshold] = dict(turn=turn, compactions_at_snapshot=count,
                                                seal_wax='#b45309' if applied_overrides >= 1 else '#0f766e',
                                                max_bench_hours=9 if applied_overrides >= 2 else 6, arms={})
                    if count >= target_compactions:
                        break
                else:
                    if events or any(_compaction_step(row) or row['serverTelemetry']['prior_turn_history_chars'] != 0
                                     for row in steps):
                        raise RuntimeError(f'Bridge history or compaction detected in turn {turn}')
                    delta = dict(turn_id=turn, timestamp=datetime.now(timezone.utc).isoformat(), workspace_id=sid,
                                 user_text=prompt, assistant_text=res['final_text'], tool_outcomes=res['tool_outcomes'])
                    post('bridge/ingest', dict(session_id=sid, system=PROBE_SYSTEM,
                                               bridge_delta_turns=[delta], prior_turn_history_chars=0))
                    for count, point in curve.items():
                        if point['turn'] != turn:
                            continue
                        probes = longmem_probes(point['seal_wax'], point['max_bench_hours'])
                        answers, active_rendered = {}, None

                        def bridge_probe_answer(question: str) -> str:
                            nonlocal active_rendered
                            result = post('bridge/probe', dict(session_id=sid, system=PROBE_SYSTEM, prompt=question,
                                          prior_turn_history_chars=0, max_tokens=max_tokens))['raw_json']
                            if result['prior_turn_history_chars'] != 0:
                                raise RuntimeError('Bridge checkpoint probe used prior text history')
                            if active_rendered is None:
                                active_rendered = result['active_rendered']
                            return result['text']

                        for spec in probes:
                            answers[spec['id']] = bridge_probe_answer(spec['q'])
                        point['arms'][provider] = score_checkpoint(probes, answers)
                        point['active_rendered'] = active_rendered
                        if arm == 'bridge':
                            t4_ctx = '\n'.join(active_rendered)
                            t4_ans = {spec['id']: standard(spec['q'], t4_ctx) for spec in probes}
                            point['arms']['t4'] = score_checkpoint(probes, t4_ans)
                        if paraphrase_probes_path is not None and count == target_compactions:
                            para = point.setdefault('paraphrase_probes', {})
                            para[provider] = evaluate_paraphrase_probes(
                                paraphrase_probes_path, wax=point['seal_wax'], hours=point['max_bench_hours'],
                                answer_fn=bridge_probe_answer,
                            )
                            if arm == 'bridge':
                                para['t4'] = evaluate_paraphrase_probes(
                                    paraphrase_probes_path, wax=point['seal_wax'], hours=point['max_bench_hours'],
                                    answer_fn=lambda q, ctx=t4_ctx: standard(q, ctx),
                                )
            all_steps = [step for row in rows for step in row['steps']]
            compaction_steps = sum(_compaction_step(row) for row in all_steps)
            trajectories[provider] = dict(session_id=sid, turns=rows, compaction_events=events,
                                          compaction_count=count, server_compaction_steps=compaction_steps,
                                          aggregate=runner.summarize_telemetry_steps(
                                              all_steps, wall_s=sum(row['turn_wall_s'] for row in rows)))
            report.update(turn_count=len(prompts), prompts_sha256=_prompts_sha256(prompts),
                          compaction_turns=recorded_comp_turns, trajectories=trajectories, checkpoints=curve)
            _write_json(summary_file, report)
            if mode == 'standard':
                if count < target_compactions:
                    report.update(error_code='LONGMEM_COMPACTION_TARGET_NOT_REACHED', trajectories=trajectories)
                    _write_json(summary_file, report)
                    return 1, report
                if compaction_steps < count:
                    raise RuntimeError('Native compaction summaries lack matching server compaction telemetry')
                standard_args, standard_sid = args, sid

        if arm in ('all', 'standard'):
            probe_patch = out_dir / 'standard-probe.yaml'
            probe_patch.write_text(build_longmem_patch(provider='qwen27b-standard', server_url=server_url,
                                   plugin_path=plugin_path, context_limit=context_limit, max_tokens=max_tokens, probe=True,
                                   compaction_options=compaction_options), encoding='utf-8')
            for count, point in curve.items():
                probes = longmem_probes(point['seal_wax'], point['max_bench_hours'])
                native, base, t4 = {}, {}, {}
                context = '\n'.join(point['active_rendered']) if arm == 'all' else ''

                def native_probe_answer(question: str, tag: str) -> str:
                    clone = scratch / f'probe-{count}-{tag}'
                    shutil.copytree(scratch / str(point['compactions_at_snapshot']), clone)
                    try:
                        stdin_prompt.write_text(f'{PROBE_SYSTEM}\n\n{question}', encoding='utf-8')
                        res = runner.run_dsh_turn(**dict(standard_args, patch_path=probe_patch),
                                                  dsh_home=clone, session_id=standard_sid, prompt='-')
                        if res['returncode'] != 0 or not res['final_text'].strip() or res['tool_calls']:
                            raise RuntimeError(f'DSH checkpoint {count} probe {tag} failed')
                        return res['final_text']
                    finally:
                        runner.trash_path(clone)

                for spec in probes:
                    native[spec['id']] = native_probe_answer(spec['q'], spec['id'])
                    base[spec['id']] = standard(spec['q'])
                    if arm == 'all':
                        t4[spec['id']] = standard(spec['q'], context)
                point['arms']['base'] = score_checkpoint(probes, base)
                point['arms']['qwen27b-standard'] = score_checkpoint(probes, native)
                if arm == 'all':
                    point['arms']['t4'] = score_checkpoint(probes, t4)
                if paraphrase_probes_path is not None and count == target_compactions:
                    para = point.setdefault('paraphrase_probes', {})
                    para['base'] = evaluate_paraphrase_probes(
                        paraphrase_probes_path, wax=point['seal_wax'], hours=point['max_bench_hours'],
                        answer_fn=standard,
                    )
                    para_idx = 0

                    def native_para(question: str) -> str:
                        nonlocal para_idx
                        para_idx += 1
                        return native_probe_answer(question, f'para-{para_idx}')

                    para['qwen27b-standard'] = evaluate_paraphrase_probes(
                        paraphrase_probes_path, wax=point['seal_wax'], hours=point['max_bench_hours'],
                        answer_fn=native_para,
                    )
                    if arm == 'all':
                        para['t4'] = evaluate_paraphrase_probes(
                            paraphrase_probes_path, wax=point['seal_wax'], hours=point['max_bench_hours'],
                            answer_fn=lambda q, ctx=context: standard(q, ctx),
                        )
    finally:
        runner.trash_path(scratch)
    if paraphrase_probes_path is not None and target_compactions in curve and 'paraphrase_probes' in curve[target_compactions]:
        report['paraphrase_probes'] = curve[target_compactions]['paraphrase_probes']
    if verify_value_flip:
        report['value_flip_control'] = verify_value_flip_control(server_url, auth_token=auth, timeout_s=timeout_s)
    report.update(benchmark_completed=(arm == 'all'), shard_completed=True, context_limit=context_limit,
                  target_compactions=target_compactions, target_turn_tokens=target_turn_tokens,
                  turns_per_cycle=turns_per_cycle, seed=seed, turn_count=len(prompts),
                  prompts_sha256=_prompts_sha256(prompts), compaction_turns=recorded_comp_turns,
                  trajectories=trajectories, checkpoints=curve)
    _write_json(summary_file, report)
    return 0, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--server-url')
    parser.add_argument('--dsh-runtime', type=Path, default=runner.DEFAULT_DSH_RUNTIME)
    parser.add_argument('--plugin-path', type=Path, default=runner.DEFAULT_PLUGIN_ENTRY)
    parser.add_argument('--context-limit', type=int, default=272000)
    parser.add_argument('--target-compactions', type=int, default=12)
    parser.add_argument('--turns-per-cycle', type=int, default=3)
    parser.add_argument('--target-turn-tokens', type=int, default=72000)
    parser.add_argument('--max-turns', type=int)
    parser.add_argument('--seed', type=int, default=71)
    parser.add_argument('--gauge-threshold', type=float, default=.90)
    parser.add_argument('--timeout-s', type=int, default=900)
    parser.add_argument('--arm', choices=('all', 'standard', 'bridge'), default='all')
    parser.add_argument('--compaction-turns', help='Comma-separated compaction turn indices for --arm bridge')
    parser.add_argument('--merge-dirs', nargs=2, type=Path, metavar=('STANDARD_DIR', 'BRIDGE_DIR'))
    parser.add_argument('--paraphrase-probes', type=Path, default=None)
    parser.add_argument('--verify-value-flip', action='store_true')
    grading = parser.add_mutually_exclusive_group()
    grading.add_argument('--grade-blind', action='store_true')
    grading.add_argument('--grade-dsh-summary', type=Path)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 1 if exc.code else 0
    try:
        if args.grade_dsh_summary:
            judged = grade_blind_three_votes(dsh_summary_judge_items(args.grade_dsh_summary), args.out_dir)
            return 0 if judged['calibration_passed'] else 3
        if args.merge_dirs:
            report = merge_longmem_arm_summaries(args.merge_dirs[0], args.merge_dirs[1], args.out_dir)
            if not args.grade_blind:
                return 0
        elif args.server_url:
            comp_turns = ([int(x.strip()) for x in args.compaction_turns.split(',') if x.strip()]
                          if args.compaction_turns else None)
            code, report = run_longmem_benchmark(
                server_url=args.server_url, out_dir=args.out_dir, dsh_runtime=args.dsh_runtime,
                plugin_path=args.plugin_path,
                context_limit=args.context_limit, target_compactions=args.target_compactions,
                turns_per_cycle=args.turns_per_cycle, target_turn_tokens=args.target_turn_tokens,
                max_turns=args.max_turns, seed=args.seed, gauge_threshold=args.gauge_threshold,
                timeout_s=args.timeout_s, arm=args.arm, compaction_turns=comp_turns,
                paraphrase_probes_path=args.paraphrase_probes, verify_value_flip=args.verify_value_flip)
            if code or not args.grade_blind:
                return code
        elif args.grade_blind:
            report = json.loads((args.out_dir / 'longmem_272k_summary.json').read_text(encoding='utf-8'))
        else:
            raise ValueError('--server-url or --merge-dirs is required for a benchmark run')
        judged = grade_blind_three_votes(longmem_judge_items(report, longmem_probes), args.out_dir)
        return 0 if judged['calibration_passed'] else 3
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        auth = os.environ.get('DSH_BRIDGE_TOKEN')
        message = str(exc).replace(auth, '[redacted]') if auth else str(exc)
        print(f'LONGMEM_RUN_ERROR: {message}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
