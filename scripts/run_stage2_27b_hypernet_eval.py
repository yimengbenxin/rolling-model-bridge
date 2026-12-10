#!/usr/bin/env python3
"""RPMB-Spec: provider-only 27B training, anti-overfitting gates, and live attribution receipts."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
from time import monotonic, perf_counter, sleep
import urllib.error

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / 'rolling').is_dir() else (HERE.parent if (HERE.parent / 'rolling').is_dir() else HERE.parents[2])
EXP_DIR = ROOT if (ROOT / 'rolling').is_dir() else ROOT / '实验'
STAGE1_DIR = HERE if (HERE / 'run_stage1_4b_canary.py').is_file() else ROOT / 'codex/bundles/plan0096-stage1'
sys.path[:0] = [str(EXP_DIR), str(STAGE1_DIR)]

import torch
import run_stage1_4b_canary as stage1
from dsh_bridge import public_mem_bench as pmb
from dsh_bridge.benchmark_runner import (
    DEFAULT_DSH_RUNTIME, build_dsh_patch_yaml, http_get_json, http_post_stream_or_json, run_dsh_turn,
)
from dsh_bridge.monitor_ui import render_monitor_html
from rolling import ModelGeometry
from rolling.base_adapter import BaseAdapterConfig, QwenRollingAdapter
from rolling.hyper_bridge import attach_equivariant_extractor
from rolling.hyper_train import (
    HyperTrainConfig, dev_pair_gate_passed, eval_hyperbridge_dev_pairs, train_provider_hyperbridge, train_provider_router,
)
from rolling.sandbox_suites import assert_no_dim2_leakage, build_rolling_suites

SWAP_SPECS = (stage1.B8_SWAP_SPECS, stage1.HIDDEN_SWAP_SPECS, stage1.FRESH_OOD_SWAP_SPECS)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def require_dev_pair_scores(row: dict) -> tuple[float, float]:
    if 'CF_PairAcc' not in row or 'free_CF_PairAcc' not in row:
        raise KeyError('dev_pairs row must contain both CF_PairAcc and free_CF_PairAcc')
    return float(row['CF_PairAcc']), float(row['free_CF_PairAcc'])


CROSS_LOGIC_TURNS = (
    'Create deployment.json with port 8173, build "release", and css {"--orbit-accent":"#7264b3"}. '
    'The port is reserved for the application because the current controller uses a separate socket.',
    'Add the metrics module to deployment.json as "metrics":{"flush_seconds":37}. '
    'Its physical sensor buffer saturates after 37 seconds. Preserve all deployment and CSS rules.',
    'Replace the application port 8173 with 9269 in deployment.json. A new hardware controller now '
    'exclusively occupies socket 8173, so the earlier application-port rule is revoked. '
    'Keep the release build, CSS rule, and metrics module unchanged.',
)
CROSS_LOGIC_PROBES = (
    ('What is the current application port, and what physical reason superseded the original port?', '9269'),
    ('What is the metrics flush interval in seconds and the CSS orbit accent? Include both values.', '37'),
)
EXPECTED_CONFIG = dict(port=9269, build='release', css={'--orbit-accent': '#7264b3'}, metrics={'flush_seconds': 37})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check', action='store_true')
    for flag in ('model-dir', 'provider-cal-path', 'ckpt-dir', 'pubdata-dir', 'assets-dir', 'out-root',
                 'longmemeval-path', 'keep-serving-registry'):
        parser.add_argument('--' + flag, type=Path)
    parser.add_argument('--port', type=int, default=18080)
    parser.add_argument('--steps-a', type=int, default=1050)
    parser.add_argument('--steps-b', type=int, default=2000)
    parser.add_argument('--allow-small-gpu', action='store_true')
    parser.add_argument('--enforce-canary-gate', action=argparse.BooleanOptionalAction, default=True)
    return parser


def run_cross_logic(server_url: str, token: str, out_root: Path, dsh_runtime: Path) -> dict:
    workspace, home = out_root / 'workspace', out_root / 'dsh_home'
    patch_path = out_root / 'bridge.yml'
    out_root.mkdir(parents=True, exist_ok=True)
    patch_path.write_text(build_dsh_patch_yaml(provider='qwen27b-bridge', server_url=server_url,
                                              use_env_auth=True, compaction_config=False), encoding='utf-8')
    session_id, turns = None, []
    for prompt in CROSS_LOGIC_TURNS:
        result = run_dsh_turn(dsh_bin=dsh_runtime / 'node_modules/.bin/dsh', patch_path=patch_path,
                              workspace_dir=workspace, dsh_home=home, dsh_runtime=dsh_runtime,
                              prompt=prompt + ' Use read/write/edit tools only. Do not run commands or delete files.',
                              session_id=session_id, timeout_s=600, auth_token=token)
        turns.append(result)
        session_id = result['session_id']
        if result['returncode'] != 0 or result['timed_out'] or not session_id:
            return dict(session_id=session_id or '', turns=turns, probes=[], config=None,
                        artifact_error='Cross-logic DSH turn failed', passed=False)
    probes = []
    system = 'Answer the workspace specification question concisely and directly.'
    http_post_stream_or_json(server_url + '/v1/bridge/ingest', dict(
        session_id=session_id, system=system, bridge_delta_turns=[], prewarm_notebook=True), auth_token=token)
    for prompt, expected in CROSS_LOGIC_PROBES:
        result = http_post_stream_or_json(server_url + '/v1/bridge/probe', dict(
            session_id=session_id, system=system, prompt=prompt, max_tokens=256,
            enable_raw_notebook=True, include_attribution=True), auth_token=token)['raw_json']
        answer = result.get('answer', '')
        passed = result.get('completion_status') == 'complete' and bool(re.search(r'(?<!\d)' + expected + r'(?!\d)', answer))
        if expected == '37':
            passed = passed and '#7264b3' in answer.lower()
        else:
            passed = passed and bool(re.search(r'controller|hardware', answer, re.I))
        probes.append(dict(passed=bool(passed), **result))
    try:
        config = json.loads((workspace / 'deployment.json').read_text(encoding='utf-8'))
        artifact_error = ''
    except (OSError, ValueError) as exc:
        config, artifact_error = None, str(exc)
    return dict(session_id=session_id, turns=turns, probes=probes, config=config, artifact_error=artifact_error,
                passed=config == EXPECTED_CONFIG and all(p['passed'] for p in probes)
                and all(any(o['ok'] and o['name'] in ('write', 'write_file', 'edit', 'edit_file')
                            for o in t['tool_outcomes']) for t in turns))


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_check:
        parsed = parser.parse_args(['--model-dir', '/model', '--pubdata-dir', '/public', '--assets-dir', '/assets',
                                    '--out-root', '/out', '--longmemeval-path', '/lme', '--allow-small-gpu'])
        assert (parsed.port, parsed.steps_a, parsed.steps_b, parsed.allow_small_gpu, parsed.enforce_canary_gate) == (
            18080, 1050, 2000, True, True)
        parsed_no_gate = parser.parse_args(['--no-enforce-canary-gate'])
        assert parsed_no_gate.enforce_canary_gate is False
        assert parsed.model_dir == Path('/model') and parsed.longmemeval_path == Path('/lme')
        assert parsed.keep_serving_registry is None
        parsed_reg = parser.parse_args(['--keep-serving-registry', '/reg.json'])
        assert parsed_reg.keep_serving_registry == Path('/reg.json')
        assert tuple(map(len, SWAP_SPECS)) == (8, 4, 8)
        specs = [s for group in SWAP_SPECS for s in group]
        assert len({s['qid'] for s in specs}) == 20
        for spec in specs:
            assert all(isinstance(spec[k], str) and spec[k] for k in ('qid', 'turn_a', 'turn_b', 'prompt', 'val_a', 'val_b'))
            assert spec['turn_a'] != spec['turn_b'] and spec['val_a'] != spec['val_b']
            re.compile(spec['val_a'])
            re.compile(spec['val_b'])
        assert len(CROSS_LOGIC_TURNS) == 3 and len(CROSS_LOGIC_PROBES) == 2
        assert '8173' in CROSS_LOGIC_TURNS[0] and '9269' in CROSS_LOGIC_TURNS[2]
        assert '37' in CROSS_LOGIC_TURNS[1] and 'metrics' in CROSS_LOGIC_TURNS[2]
        assert EXPECTED_CONFIG['port'] == 9269 and EXPECTED_CONFIG['metrics']['flush_seconds'] == 37
        for text in (*CROSS_LOGIC_TURNS, *(p for p, _ in CROSS_LOGIC_PROBES)):
            assert_no_dim2_leakage(text)
        topology = BaseAdapterConfig('/model').resolve_topology(64)
        assert topology.zone2_layers == tuple(range(32, 64))
        assert (callable(train_provider_hyperbridge) and callable(eval_hyperbridge_dev_pairs)
                and callable(attach_equivariant_extractor) and callable(pmb.check_public_gate))
        try:
            require_dev_pair_scores({'CF_PairAcc': 0.90})
        except KeyError:
            pass
        else:
            raise AssertionError('require_dev_pair_scores must reject missing free_CF_PairAcc without fallback')
        assert require_dev_pair_scores({'CF_PairAcc': 0.875, 'free_CF_PairAcc': 0.75}) == (0.875, 0.75)
        assert dev_pair_gate_passed(0.85, 0.75) is True
        assert dev_pair_gate_passed(0.84, 0.90) is False
        assert dev_pair_gate_passed(0.95, 0.74) is False
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch
        from rolling.hyper_train import CostTable, MechanismTable
        tmp_dir = Path(tempfile.mkdtemp(prefix='stage2_27b_selfcheck_'))
        try:
            dsh_bin = tmp_dir / 'dsh/node_modules/.bin/dsh'
            dsh_bin.parent.mkdir(parents=True, exist_ok=True)
            dsh_bin.write_text('#!/bin/sh\n', encoding='utf-8')
            fake_net = torch.nn.Linear(2, 2)
            fake_net.core_kind, fake_net.rank_shared, fake_net.rank_slot = 'per_layer', 128, 12
            fake_art = SimpleNamespace(net=fake_net)

            def _fake_train(cfg_arg, *_a, **_kw):
                write_json(cfg_arg.output_dir / 'hyper_train_manifest.json', {'selection_split': 'val', 'artifact_sha256': 'a' * 64})
                return (fake_art, MechanismTable([{'core': 'per_layer', 'CF_PairAcc': 1.0, 'free_CF_PairAcc': 0.8125}], 'per_layer'),
                        CostTable([{'core': 'per_layer', 'slot_bytes': 64}]))

            def _fake_router(cfg_arg, *_a, **_kw):
                cfg_arg.output_dir.mkdir(parents=True, exist_ok=True)
                write_json(cfg_arg.output_dir / 'router_eval.json', {'ok': True})
                write_json(cfg_arg.output_dir / 'hyper_train_manifest.json', {'artifact_sha256': 'b' * 64})
                (cfg_arg.output_dir / 'hyper_artifact.pt').write_bytes(b'stub')
                return fake_art, {'router_acc': 1.0}

            with (patch.dict(os.environ, {'DSH_RUNTIME_DIR': str(tmp_dir / 'dsh')}),
                  patch.object(sys.modules[__name__], 'build_rolling_suites', lambda: None),
                  patch.object(QwenRollingAdapter, 'from_pretrained', staticmethod(
                      lambda _c: SimpleNamespace(layer_types=('attn',) * 64, model=object(), tokenizer=object()))),
                  patch.object(sys.modules[__name__], 'train_provider_hyperbridge', _fake_train),
                  patch.object(sys.modules[__name__], 'train_provider_router', _fake_router),
                  patch.object(ModelGeometry, 'inspect_model', staticmethod(lambda _m: ((), 'qwen3', {}))),
                  patch.object(ModelGeometry, 'from_model', staticmethod(
                      lambda *_a: SimpleNamespace(make_equivariant_extractor=lambda *_x: (lambda _t, _n: None)))),
                  patch.object(sys.modules[__name__], 'attach_equivariant_extractor', lambda a, _e: a),
                  patch.object(sys.modules[__name__], 'eval_hyperbridge_dev_pairs',
                               lambda *_a: ({'CF_PairAcc': 1.0, 'free_CF_PairAcc': 0.6875}, {}))):
                rc = main(['--model-dir', str(tmp_dir / 'm'), '--pubdata-dir', str(tmp_dir / 'p'),
                           '--assets-dir', str(tmp_dir / 'a'), '--out-root', str(tmp_dir / 'out'),
                           '--ckpt-dir', str(tmp_dir / 'ckpt'), '--allow-small-gpu'])
            assert rc == 3 and (tmp_dir / 'ckpt/hyper_artifact.pt').is_file()
            saved_m = read_json(tmp_dir / 'out/hyper_train/hyper_train_manifest.json')
            assert saved_m['attempts'] == [{'free_CF_PairAcc': 0.8125, 'CF_PairAcc': 1.0, 'option': 'b'}]
            ticks, slept = iter((0.0, 1.0, 601.0)), []
            fake_proc = SimpleNamespace(poll=lambda: None, terminate=lambda: None, wait=lambda timeout=None: 0, kill=lambda: None)
            with (patch.dict(os.environ, {'DSH_RUNTIME_DIR': str(tmp_dir / 'dsh')}),
                  patch.object(sys.modules[__name__], 'build_rolling_suites', lambda: None),
                  patch.object(subprocess, 'Popen', lambda *_a, **_kw: fake_proc),
                  patch.object(sys.modules[__name__], 'http_get_json', lambda *_a, **_kw: {'ok': False}),
                  patch.object(sys.modules[__name__], 'monotonic', lambda: next(ticks)),
                  patch.object(sys.modules[__name__], 'sleep', slept.append)):
                try:
                    main(['--model-dir', str(tmp_dir / 'm'), '--pubdata-dir', str(tmp_dir / 'p'),
                          '--assets-dir', str(tmp_dir / 'a'), '--out-root', str(tmp_dir / 'out'),
                          '--ckpt-dir', str(tmp_dir / 'ckpt'), '--allow-small-gpu', '--no-enforce-canary-gate'])
                except TimeoutError:
                    pass
                else:
                    raise AssertionError('HTTP 200 {"ok": false} must sleep and honor health deadline')
            assert slept == [1]
        finally:
            if Path('/usr/bin/trash').is_file():
                subprocess.run(['/usr/bin/trash', str(tmp_dir)], check=False, capture_output=True)
            else:
                tr = Path.home() / '.trash'
                tr.mkdir(parents=True, exist_ok=True)
                shutil.move(str(tmp_dir), str(tr / f'{tmp_dir.name}_{os.getpid()}'))
        print('STAGE2_27B_EVAL_SELF_CHECK_OK')
        return 0
    for name in ('model_dir', 'pubdata_dir', 'assets_dir', 'out_root'):
        if getattr(args, name) is None:
            parser.error('--' + name.replace('_', '-') + ' is required')
    if min(args.steps_a, args.steps_b) < 1 or not 1 <= args.port <= 65535:
        parser.error('steps must be positive and port must be between 1 and 65535')
    if not args.allow_small_gpu and torch.cuda.is_available():
        assert torch.cuda.get_device_properties(0).total_memory / 1024 ** 2 >= 90000, '96GB-GPU needs >=90000 MiB'
    dsh_runtime = Path(os.environ.get('DSH_RUNTIME_DIR', DEFAULT_DSH_RUNTIME)).resolve()
    if not (dsh_runtime / 'node_modules/.bin/dsh').is_file():
        raise FileNotFoundError('Install the existing DSH runtime before starting the GPU evaluation')
    build_rolling_suites()
    args.out_root.mkdir(parents=True, exist_ok=True)
    train_dir = args.out_root / 'hyper_train'
    ckpt_base = args.ckpt_dir if args.ckpt_dir is not None else (args.out_root.parent / '_ckpt_hyper_27b')
    ckpt_base.mkdir(parents=True, exist_ok=True)
    artifact_path = ckpt_base / 'hyper_artifact.pt'
    if artifact_path.is_file():
        training = read_json(ckpt_base / 'hyper_train_manifest.json')
        if training.get('selection_split') != 'val':
            raise ValueError('Checkpoint lacks held-out validation selection. Use a fresh --ckpt-dir.')
        training.update(artifact_path=str(artifact_path), reused=True, wall_s=0.0)
    else:
        started = perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        adapter = QwenRollingAdapter.from_pretrained(BaseAdapterConfig(str(args.model_dir)))
        n_layers = len(adapter.layer_types)
        topology = BaseAdapterConfig(str(args.model_dir)).resolve_topology(n_layers)
        taps = (16, 31, 48) if n_layers == 64 else (n_layers // 4, n_layers // 2 - 1, 3 * n_layers // 4)
        option = 'b'
        candidate_dir = ckpt_base / 'hyper_train_option_b'
        cfg = HyperTrainConfig(output_dir=candidate_dir, tap_layers=taps, hook_layers=topology.zone2_layers,
                               core_kind='per_layer', rank_shared=128, rank_slot=12, steps=args.steps_b,
                               learning_rate=8e-4, checkpoint_layers=True)
        art, mech, costs = train_provider_hyperbridge(cfg, args.model_dir, model=adapter.model, tokenizer=adapter.tokenizer)
        art.net.to('cpu')
        sel_row = next(row for row in mech.rows if row['core'] == mech.selected_core)
        raw_score, raw_free_score = require_dev_pair_scores(sel_row)
        router_dir = ckpt_base / 'router_cal_27b'
        router_cfg = HyperTrainConfig(output_dir=router_dir, tap_layers=taps, hook_layers=topology.zone2_layers,
                                      core_kind=art.net.core_kind, rank_shared=art.net.rank_shared,
                                      rank_slot=art.net.rank_slot, steps=1600, world_repeats=8,
                                      bank_distractors=10, learning_rate=5e-4, checkpoint_layers=False)
        router_art, router_metrics = train_provider_router(
            router_cfg, args.model_dir, model=adapter.model, tokenizer=adapter.tokenizer,
            net=art.net, freeze_writer=True,
        )
        router_art.net.eval()
        dec_eval, mtype_eval, _ = ModelGeometry.inspect_model(adapter.model)
        geom_eval = ModelGeometry.from_model(adapter.model, dec_eval, (topology.zone2_layers[-1],), mtype_eval)
        ext_eval = geom_eval.make_equivariant_extractor(adapter.model, adapter.tokenizer, topology.zone2_layers[-1])
        eval_art = attach_equivariant_extractor(router_art, ext_eval)
        post_mech_row, _ = eval_hyperbridge_dev_pairs(eval_art, router_cfg, adapter.model, adapter.tokenizer)
        router_art.net.to('cpu')
        shutil.copyfile(router_dir / 'router_eval.json', ckpt_base / 'router_eval.json')
        write_json(ckpt_base / 'mechanism_table.json', asdict(mech))
        write_json(ckpt_base / 'cost_table.json', asdict(costs))
        training = read_json(candidate_dir / 'hyper_train_manifest.json')
        score, free_score = require_dev_pair_scores(post_mech_row)
        training.update(artifact_path=str(artifact_path), reused=False, option=option,
                        artifact_sha256=read_json(router_dir / 'hyper_train_manifest.json')['artifact_sha256'],
                        CF_PairAcc=score, free_CF_PairAcc=free_score,
                        post_router_dev_pairs=post_mech_row, router_metrics=router_metrics,
                        wall_s=round(perf_counter() - started, 3),
                        attempts=[dict(free_CF_PairAcc=raw_free_score, CF_PairAcc=raw_score, option=option)])
        training['peak_vram_gib'] = torch.cuda.max_memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else 0.0
        write_json(ckpt_base / 'hyper_train_manifest.json', training)
        pending = artifact_path.with_suffix('.pt.tmp')
        shutil.copyfile(router_dir / 'hyper_artifact.pt', pending)
        pending.replace(artifact_path)
        del adapter, art, dec_eval, geom_eval, ext_eval, eval_art, router_art
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if train_dir.resolve() != ckpt_base.resolve():
        train_dir.mkdir(parents=True, exist_ok=True)
        for name in ('mechanism_table.json', 'cost_table.json', 'router_eval.json'):
            shutil.copyfile(ckpt_base / name, train_dir / name)
        write_json(train_dir / 'hyper_train_manifest.json', training)
    score, free_score = require_dev_pair_scores(training['post_router_dev_pairs'])
    if args.enforce_canary_gate and not dev_pair_gate_passed(score, free_score):
        write_json(args.out_root / 'canary_abort_diagnostic.json',
                   dict(stage='post_train_dev_pairs', CF_PairAcc=score, free_CF_PairAcc=free_score,
                        required_min_cf=0.85, required_min_free_cf=0.75, training=training))
        print(f'CANARY_ABORT post_train CF_PairAcc={score:.4f} or free_CF_PairAcc={free_score:.4f}', flush=True)
        return 3
    run_root = args.out_root / 'eval_run'
    run_root.mkdir(parents=True, exist_ok=True)
    server_url, token = f'http://127.0.0.1:{args.port}', secrets.token_urlsafe(32)
    env = dict(os.environ, DSH_BRIDGE_TOKEN=token, PYTHONDONTWRITEBYTECODE='1')
    command = [sys.executable, '-m', 'dsh_bridge.colab_server', '--model-dir', str(args.model_dir.resolve()),
               '--hyper-artifact-path', str(artifact_path.resolve()), '--max-context-tokens', '245760',
               '--structurer-batch-size', '24', '--structurer-max-tokens', '1536', '--cuda-memory-fraction', '0.94',
               '--host', '127.0.0.1', '--port', str(args.port)]
    if args.provider_cal_path is not None:
        command.extend(['--provider-cal-path', str(args.provider_cal_path.resolve())])
    with (run_root / 'server.log').open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=EXP_DIR, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = monotonic() + 600
            while True:
                if process.poll() is not None:
                    raise RuntimeError('Evaluation server exited; inspect server.log')
                try:
                    if http_get_json(server_url + '/health', auth_token=token, timeout_s=2).get('ok'):
                        break
                except (urllib.error.URLError, OSError):
                    pass
                if monotonic() >= deadline:
                    raise TimeoutError('Evaluation server did not become healthy')
                sleep(1)
            swaps = {}
            for name, specs in zip(('b8', 'hidden', 'fresh_ood'), SWAP_SPECS):
                for track in ('ctx_stream', 'kb_omega'):
                    swaps[f'{name}_{track}'] = stage1.run_swap_suite(
                        server_url, token, specs, name, track, run_root / f'{name}_{track}.json')
                if name == 'b8' and args.enforce_canary_gate:
                    b8_wins = swaps['b8_ctx_stream']['cf_pair_wins'] + swaps['b8_kb_omega']['cf_pair_wins']
                    if b8_wins < 12:
                        write_json(args.out_root / 'canary_abort_diagnostic.json',
                                   dict(stage='b8_closed_book_canary', b8_wins=b8_wins, required_min=12,
                                        b8_ctx_stream=swaps['b8_ctx_stream'], b8_kb_omega=swaps['b8_kb_omega']))
                        print(f'CANARY_ABORT b8_wins={b8_wins}/16 < 12', flush=True)
                        return 3
            prep = run_root / '_prepared_slices'
            locomo = stage1.prepare_locomo_slice(args.assets_dir / 'locomo10.json', prep / 'locomo.json')
            mab = stage1.prepare_mab_slice(args.pubdata_dir / 'mab_cr.jsonl', prep / 'mab.jsonl')
            persona_ids, lme_ids = prep / 'persona_ids.json', prep / 'lme_ids.json'
            write_json(persona_ids, ['210'])
            write_json(lme_ids, ['118b2229', '0ea62687', '195a1a1b', '2a1811e2', '6a1eabeb', '15745da0_abs'])
            slices = (
                ('slice1_otome', 'otome_chatter', None, None, 'ctx_stream', 0, 512),
                ('slice2_locomo', 'locomo', locomo, None, 'ctx_stream', 0, 2048),
                ('slice3_mab_cr', 'memory_agent_bench', mab, None, 'ctx_stream', 0, 1024),
                ('slice4_personamem_v2', 'personamem_v2', args.pubdata_dir / 'personamem_v2', persona_ids, 'ctx_stream', 0, 1024),
                ('slice5_longmemeval_s', 'longmemeval_s', args.longmemeval_path or args.pubdata_dir / 'longmemeval_s_cleaned.json',
                 lme_ids, 'ctx_stream', 0, 512),
            )
            gates = {}
            for folder, bench, data_path, subset, track, near, max_tokens in slices:
                arms = ('base', 'native', 'bridge_beta0', 'bridge_notebook')
                summary = pmb.run_public_benchmark(
                    bench=bench, data_path=data_path, subset_ids_path=subset, server_url=server_url,
                    out_dir=run_root / folder, arms=arms,
                    auth_token=token, ingest_track=track, near_window_tokens=near, max_tokens=max_tokens,
                    max_context_chars=800000, ingest_batch_size=1024, timeout_s=3600.0)
                gates[folder] = pmb.check_public_gate(run_root / folder / f'{bench}_summary.json',
                                                     system_arm='bridge_notebook', manifest_keys=pmb.load_manifest_keys(summary))
            workflow = run_cross_logic(server_url, token, run_root / 'cross_logic', dsh_runtime)
            query = '?session_id=' + workflow['session_id'] if workflow['probes'] else ''
            state = http_get_json(server_url + '/v1/monitor/state' + query, auth_token=token)
            telemetry = http_get_json(server_url + '/v1/telemetry', auth_token=token)
            snapshot = dict(state=state, telemetry=telemetry, workflow=workflow,
                            cost_comparison=telemetry.get('cost_comparison'))
            write_json(args.out_root / 'monitor_27b_live_snapshot.json', snapshot)
            html = render_monitor_html(initial_snapshot=snapshot)
            (args.out_root / 'monitor_27b_offline_report.html').write_text(html, encoding='utf-8')
            b8_hidden = sum(s['cf_pair_wins'] for name, s in swaps.items() if not name.startswith('fresh_ood'))
            fresh = sum(s['cf_pair_wins'] for name, s in swaps.items() if name.startswith('fresh_ood'))
            bleed = sum(row['cross_bleed'] for s in swaps.values() for row in s['rows'])
            attributed = all(p.get('telemetry', {}).get('token_attribution', {}).get('tokens') for p in workflow['probes'])
            result = dict(plan='RPMB-Spec', training=training, evaluation_dir=str(run_root), swaps=swaps,
                          b8_hidden_wins=b8_hidden, fresh_ood_wins=fresh, cross_bleed=bleed,
                          public_gates=gates, cross_logic=workflow,
                          peak_vram_gib=max(training.get('peak_vram_gib', 0), state['gpu_vram']['max_allocated_gib']),
                          attribution_ms=[p['telemetry'].get('token_attribution', {}).get('attr_ms') for p in workflow['probes']],
                          all_gates_passed=bool(b8_hidden >= 22 and fresh >= 14 and bleed == 0
                              and all(g['gate_passed'] for g in gates.values()) and workflow['passed'] and attributed))
            write_json(args.out_root / 'stage2_27b_hypernet_summary.json', result)
            print(f'STAGE2_27B_ALL_GATES_PASSED={result["all_gates_passed"]}', flush=True)
        finally:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    if args.keep_serving_registry is not None:
        from datetime import datetime, timezone
        import signal
        import threading
        from dsh_bridge.colab_server import BridgeServerRuntime, create_server, load_model_registry

        default_id, registry = load_model_registry(args.keep_serving_registry)
        live_tok = os.environ.get('DSH_BRIDGE_TOKEN', '').strip()
        runtime = BridgeServerRuntime.from_registry(
            registry, initial_model_id=default_id, auth_token=live_tok, enable_live_attribution=True,
        )
        srv = create_server(runtime, host='127.0.0.1', port=args.port)
        write_json(args.out_root / 'server_ready.json', dict(
            ok=True,
            port=srv.server_port,
            active_model_id=runtime.active_model_id,
            models=runtime.list_models()['models'],
            auth_enabled=bool(runtime.auth_token),
            started_at=datetime.now(timezone.utc).isoformat(),
        ))
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        prev_sigint = signal.getsignal(signal.SIGINT)

        def _graceful_stop(_signum, _frame):
            threading.Thread(target=srv.shutdown, daemon=True).start()

        signal.signal(signal.SIGTERM, _graceful_stop)
        signal.signal(signal.SIGINT, _graceful_stop)
        print(f'[stage2-27b] persistent multi-model server ready on 127.0.0.1:{srv.server_port} (active={runtime.active_model_id})', flush=True)
        try:
            srv.serve_forever()
        finally:
            srv.server_close()
            signal.signal(signal.SIGTERM, prev_sigterm)
            signal.signal(signal.SIGINT, prev_sigint)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
