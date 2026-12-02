"""CPU tests of rolling public contracts, evidence boundaries, and arena receipts."""

import ast
from collections import Counter
from contextlib import redirect_stderr
from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import mkdtemp
from threading import Lock
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import torch
from torch import nn

from . import (BaseAdapterConfig, ConformalThreshold, ECGate, FixedHeader, GateCalibrationConfig, GateKeyBank,
               GateLatchState, PrefixCursorState, ProviderGateParams, QwenRollingAdapter, RollingTurnEvent, RouteSpec,
               SingleTurnInput, SyntheticCalibrationConfig, assert_no_dim2_leakage, build_provider_shared_basis,
               build_rolling_suites, calibrate_provider, compile_unit, compute_byte_ledger, compute_layer_delta,
               compute_layer_delta_step, measure_wash_fidelity,
               extract_turn_assertions, load_calibration_artifact, load_suite_dir, save_calibration_artifact,
               step_update, verify_turn_action)
from .agent_arena import (ARMS, BRIDGE_ARMS, ArenaRunConfig, RollingArena, audit_history_injection,
                          grade_arena, main, merge_shards, probe_physics, summarize_arena)
from .state_engine import parse_canonical_action
from .value_routes import lexical_direction


def _move_to_trash(path):
    if Path('/usr/bin/trash').is_file():
        subprocess.run(['/usr/bin/trash', str(path)], check=True)
    else:
        trash = Path(__file__).resolve().parents[1] / '.trash'
        trash.mkdir(exist_ok=True)
        shutil.move(path, trash)


class TinyTokenizer:
    def __init__(self):
        self.vocab = {}

    def encode(self, text, add_special_tokens=False, return_tensors=None):
        words = re.findall(r'\w+|[^\s\w]', text)[:1024]
        ids = [self.vocab.setdefault(word, 1 + len(self.vocab) % 255) for word in words]
        return torch.tensor([ids]) if return_tensors else ids

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return '\n'.join(f"{m['role']}: {m['content']}" for m in messages) + '\nassistant: '

    def decode(self, ids, skip_special_tokens=True):
        vocab = {i: word for word, i in self.vocab.items()}
        return ' '.join(vocab.get(i, str(i)).replace('spaced_', ' ', 1) for i in ids if i)


class TinyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.up_proj = nn.Linear(64, 128, bias=False)
        self.mlp.down_proj = nn.Linear(128, 64, bias=False)

    def forward(self, x):
        return x + self.mlp.down_proj(self.mlp.up_proj(x).tanh()) * 0.1


class TinyQwen(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(TinyLayer() for _ in range(36))
        self.model.norm = nn.RMSNorm(64)
        self.embed = nn.Embedding(256, 64)
        self.lm_head = nn.Linear(64, 256, bias=False)
        self.config = SimpleNamespace(model_type='qwen3')
        self.generation_config = SimpleNamespace(eos_token_id=0)

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, past_key_values=None, use_cache=False, output_hidden_states=False):
        x = self.embed(input_ids)
        states = [x]
        for layer in self.model.layers:
            x = layer(x)
            states.append(x)
        return SimpleNamespace(logits=self.lm_head(self.model.norm(x)), hidden_states=tuple(states),
                               past_key_values=(*past_key_values, input_ids) if past_key_values else (input_ids,))


def setUpModule():
    global _old_threads
    _old_threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_old_threads)


class BaseContract(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(59)
        self.adapter = QwenRollingAdapter(TinyQwen(), TinyTokenizer(), BaseAdapterConfig('cpu-test'))
        self.header = FixedHeader('system', '{}', 'rules')
        self.turn = SingleTurnInput('Give an action', 'observed state')

    def test_adapter_layout_and_module_boundaries(self):
        path = Path(__file__).with_name('base_adapter.py')
        source = path.read_text()
        lines = source.splitlines()
        self.assertLess(len(lines), 200)
        self.assertLessEqual(max(map(len, lines)), 120)
        module = ast.parse(source)
        for node in ast.walk(module):
            if isinstance(node, (ast.If, ast.FunctionDef, ast.AsyncFunctionDef)):
                self.assertGreater(node.body[0].lineno, node.lineno, f'Inline body at line {node.lineno}')
            self.assertNotIsInstance(node, ast.NamedExpr)
        for node in module.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                start = node.decorator_list[0].lineno if node.decorator_list else node.lineno
                self.assertEqual(lines[start - 3:start - 1], ['', ''])
        runner = path.with_name('session_runner.py').read_text()
        self.assertNotRegex(runner, r'transformers|Qwen|down_proj|RMSNorm|DynamicCache|conv_states|recurrent_states')
        for name in ('agent_arena.py', 'provider_calibrator.py'):
            downstream = path.with_name(name).read_text()
            self.assertNotRegex(downstream, r'apply_chat_template|DynamicCache')
            for node in ast.walk(ast.parse(downstream)):
                if isinstance(node, ast.Attribute) and isinstance(node.value, (ast.Name, ast.Attribute)):
                    receiver = node.value.id if isinstance(node.value, ast.Name) else node.value.attr
                    self.assertFalse(receiver == 'adapter' and node.attr.startswith('_'), (name, node.lineno))

    def test_probe_tokens_and_generation_share_the_pre_lex_residual(self):
        seq, pre = self.adapter.probe_text(self.turn.user_text, header=self.header, pool='tokens',
                                          capture_pre_lex=True)
        torch.testing.assert_close(seq.mean(0), self.adapter.probe_text(self.turn.user_text, header=self.header, pool='user'))
        with self.assertRaises(ValueError):
            self.adapter.probe_text('bad mode', pool='invalid')
        def gate(_hidden, _ids, mean, *, h_user_seq):
            torch.testing.assert_close(h_user_seq, seq)
            torch.testing.assert_close(mean, seq.mean(0))
            return True
        def delta(layer, inputs, h_pre):
            if layer == self.adapter.config.lex_layers[-1]:
                torch.testing.assert_close(h_pre, pre)
                seen.append(layer)
            return inputs.new_zeros((*inputs.shape[:-1], pre.numel()))
        seen = []
        self.adapter.generate_turn(self.header, self.turn, step_gate_fn=gate, layer_delta_fn=delta, max_new_tokens=1)
        self.assertEqual(len(seen), 1)

    def test_frozen_base_and_hook_boundary(self):
        for target in ('mlp.up_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'lm_head'):
            with self.subTest(target=target), self.assertRaises(RuntimeError):
                self.adapter.validate_hook_target(target)
        with self.assertRaises(ValueError):
            BaseAdapterConfig('cpu-test', cuda_memory_fraction=0.99)
        self.adapter.model.lm_head.weight.requires_grad_(True)
        with self.assertRaisesRegex(RuntimeError, 'frozen'):
            self.adapter.generate_turn(self.header, self.turn)

    def test_geometry_reads_peft_base_layer(self):
        plain = self.adapter.geometry
        for layer in self.adapter.model.model.layers:
            wrapped = nn.Module()
            wrapped.base_layer = layer.mlp.down_proj
            layer.mlp.down_proj = wrapped
        wrapped = self.adapter.geometry
        self.assertEqual(wrapped.intermediate_size, plain.intermediate_size)
        torch.testing.assert_close(wrapped.down_proj_rms, plain.down_proj_rms)

    def test_fixed_header_and_exact_zero_gate(self):
        base = self.adapter.generate_turn(self.header, self.turn, max_new_tokens=4)
        delta = Mock(side_effect=AssertionError('silent gate invoked modulation'))
        gate = Mock(return_value={})
        silent = self.adapter.generate_turn(self.header, self.turn, step_gate_fn=gate,
                                            layer_delta_fn=delta, max_new_tokens=4)
        self.assertEqual(base.token_ids, silent.token_ids)
        self.assertEqual((silent.gate_fired_tokens, silent.eot_wash_ms), (0, 0.0))
        self.assertEqual(gate.call_count, len(silent.token_ids))
        probe = self.adapter.probe_text('Give an action\nobserved state', header=self.header)
        torch.testing.assert_close(probe, gate.call_args_list[0].args[0], rtol=0, atol=0)
        self.assertEqual(silent.header_sha256, self.header.sha256())
        changed = replace(self.header, tools_json='[]')
        with self.assertRaisesRegex(RuntimeError, 'FixedHeader'):
            self.adapter.generate_turn(changed, self.turn)
        self.adapter.reset_session()
        self.assertEqual(self.adapter.generate_turn(changed, self.turn, max_new_tokens=1).header_sha256,
                         changed.sha256())

    def test_probe_stops_before_upper_layers_and_generation_still_reaches_head(self):
        model = self.adapter.model
        with patch.object(model.model.layers[18], 'forward', wraps=model.model.layers[18].forward) as upper, \
             patch.object(model.lm_head, 'forward', wraps=model.lm_head.forward) as head:
            self.adapter.probe_text(self.turn.user_text, header=self.header, pool='user')
            upper.assert_not_called()
            head.assert_not_called()
            self.adapter.generate_turn(self.header, self.turn, max_new_tokens=1)
            upper.assert_called_once()
            head.assert_called_once()

    def test_generation_stops_on_both_eos_sources(self):
        self.adapter.tokenizer.eos_token_id = 255
        self.adapter.model.generation_config.eos_token_id = [253, 254]
        for token in (253, 254, 255):
            with self.subTest(token=token):
                logits = torch.zeros(1, 1, 256)
                logits[0, 0, token] = 1.0
                with patch.object(self.adapter.model.lm_head, 'forward', return_value=logits):
                    result = self.adapter.generate_turn(self.header, self.turn, max_new_tokens=2)
                self.assertEqual(result.token_ids, [token])

    def test_active_wash_and_a0_skip(self):
        layers = set()
        widths = set()

        def delta(layer, x):
            layers.add(layer)
            widths.add(x.shape[-2])
            return torch.full((*x.shape[:-1], 64), 0.01, dtype=x.dtype)

        for wash in (True, False):
            result = self.adapter.generate_turn(self.header, self.turn, step_gate_fn=lambda *_: {'rule': 1.0},
                                                layer_delta_fn=delta, needs_wash=wash, max_new_tokens=2)
            self.assertEqual(result.gate_fired_tokens, len(result.token_ids))
            self.assertEqual(result.eot_wash_ms > 0, wash)
        self.assertEqual(layers, set(self.adapter.config.zone2_layers))
        self.assertEqual(widths, {1, result.prompt_tokens})

    def test_prefix_cache_with_tuple_and_in_place_hybrid_state(self):
        for adapter in (self.adapter, QwenRollingAdapter(Qwen3_5ForCausalLM(), HybridTokenizer(),
                                                         BaseAdapterConfig('hybrid'))):
            with self.subTest(model=type(adapter.model).__name__):
                def run(history, key='s1', chunk=4, *, gated=True):
                    gate = Mock(side_effect=lambda _state, tokens, user, **_: not tokens or bool(user[0] > 0))
                    result = adapter.generate_turn(
                        self.header, self.turn, extra_messages=history, cache_key=key, prefill_chunk_size=chunk,
                        step_gate_fn=gate if gated else None, max_new_tokens=3, needs_wash=False,
                        layer_delta_fn=(lambda _, x: x.new_full((*x.shape[:-1], 64), 0.25)) if gated else None,
                    )
                    return result, gate

                history = [dict(role='user', content='Earlier request'), dict(role='assistant', content='Earlier reply')]
                appended = [*history, dict(role='user', content=self.turn.user_text),
                            dict(role='assistant', content='An appended reply')]
                compacted = [dict(role='user', content='<compacted-summary>New history</compacted-summary>')]
                self.assertEqual(run(history, key='seed')[0].cache_hit_tokens, 0)
                hits = []
                for messages in (history, appended, compacted):
                    with self.subTest(history=messages):
                        cold, ref_gate = run(messages, None, 8192)
                        with patch.object(adapter.model, 'forward', wraps=adapter.model.forward) as forward:
                            warm, gate = run(messages)
                        self.assertEqual(warm.token_ids, cold.token_ids)
                        self.assertEqual(warm.gate_fired_tokens, cold.gate_fired_tokens)
                        self.assertEqual(warm.prompt_tokens, cold.prompt_tokens)
                        self.assertEqual(cold.cache_hit_tokens, 0)
                        self.assertTrue(all(c.kwargs['input_ids'].shape[1] <= 4 for c in forward.call_args_list))
                        hits.append(warm.cache_hit_tokens)
                        for actual, expected in zip(gate.call_args_list, ref_gate.call_args_list, strict=True):
                            torch.testing.assert_close(actual.args[2], expected.args[2])
                first, second, rewritten = hits
                self.assertEqual(second, first)
                self.assertGreater(first, 0)
                self.assertEqual(rewritten, first)
                adapter.clear_prefix_cache('s1')
                self.assertEqual(run(compacted)[0].cache_hit_tokens, rewritten)
                adapter.clear_prefix_cache()
                self.assertEqual(run(compacted)[0].cache_hit_tokens, 0)
                with self.assertRaisesRegex(ValueError, 'prefill_chunk_size'):
                    run(history, chunk=0)

                cold, _ = run(appended, None, 8192, gated=False)
                model = adapter.model
                with patch.object(model, 'forward', wraps=model.forward) as forward:
                    chunked, _ = run(appended, None, 4, gated=False)
                self.assertEqual(chunked.token_ids, cold.token_ids)
                self.assertEqual(chunked.cache_hit_tokens, 0)
                self.assertTrue(all(c.kwargs['input_ids'].shape[1] <= 4 for c in forward.call_args_list))

    def test_prefix_cache_limits_and_refreshes_both_lru_stores(self):
        adapter = self.adapter
        call = partial(adapter.generate_turn, turn_input=self.turn, max_new_tokens=1)
        for key in ('a', 'b', 'c', 'd', 'a', 'e'):
            call(self.header, cache_key=key)
        session_hit = call(self.header, cache_key='a').cache_hit_tokens
        header_hit = call(self.header, cache_key='b').cache_hit_tokens
        self.assertGreater(session_hit, header_hit)
        self.assertGreater(header_hit, 0)

        headers = [replace(self.header, system_text=f'varied system {index}') for index in range(1, 5)]
        for header in (*headers[:3], self.header, headers[3]):
            adapter.reset_session()
            call(header, cache_key='other')
        adapter.reset_session()
        self.assertEqual(call(self.header, cache_key='fresh').cache_hit_tokens, header_hit)
        adapter.reset_session()
        self.assertEqual(call(headers[0], cache_key='fresh').cache_hit_tokens, 0)

    def test_single_system_and_user_span_agree_with_raw_user_tokens(self):
        tokenizer = self.adapter.tokenizer
        text = 'assistant'
        ids = tokenizer.encode(text, return_tensors='pt')
        with torch.no_grad():
            states = self.adapter.model(input_ids=ids, output_hidden_states=True).hidden_states
            expected = states[self.adapter.config.probe_layer + 1][0].mean(0)
        h_user = self.adapter.probe_text(text, header=self.header, assistant_prefix='draft response', pool='user')
        torch.testing.assert_close(h_user, expected)
        gate = Mock(return_value={})
        with patch.object(tokenizer, 'apply_chat_template', wraps=tokenizer.apply_chat_template) as template:
            result = self.adapter.generate_turn(self.header, SingleTurnInput(text, 'tool observation'), step_gate_fn=gate,
                                                extra_messages=[dict(role='system', content='verified rule')],
                                                max_new_tokens=1)
        system = [m['content'] for m in template.call_args.args[0] if m['role'] == 'system']
        self.assertEqual(system, [self.header.render() + '\n\nverified rule'])
        torch.testing.assert_close(gate.call_args.args[2], expected)
        self.assertEqual(result.header_sha256, self.header.sha256())


def _event(number, value='slow', root_type='都不是', verified=True):
    scope = dict(type='使用工厂', value='A', w=0.8)
    assertion = f'Use scheduler profile {value}.'
    relation = dict(type=root_type, forward=root_type in ('充要条件', '充分条件'),
                    backward=root_type in ('充要条件', '必要条件'), cause='batch scheduler', conclusion=assertion)
    when = f'2026-11-29T00:00:{number:02d}+00:00'
    receipt = dict(exit_code=0, verified=verified, R=relation, scopes=[scope], assertion=assertion,
                   conflict_key='profile', canonical_value=value, t_ingest=when)
    return RollingTurnEvent(number, when, assertion, '', receipt)


class StateContract(unittest.TestCase):
    def test_two_stage_discount_and_repeated_evidence(self):
        event = _event(1)
        verified = extract_turn_assertions(event)
        unit_id, = verified.unit_ids
        record = verified.records[unit_id]
        self.assertEqual(verified.roots[record['root_id']]['R']['type'], '都不是')
        self.assertIn(record['root_id'], verified.records)
        weight = record['metadata']['bindings'][0]['w']
        self.assertGreater(weight, 0)

        candidate = extract_turn_assertions(replace(event, tool_receipt=dict(event.tool_receipt, verified=False)))
        self.assertLess(candidate.records[unit_id]['metadata']['bindings'][0]['w'], weight)
        library = asdict(verified)
        repeated = extract_turn_assertions(_event(2), library)
        news = repeated.records[repeated.unit_ids[0]]
        self.assertGreater(news['metadata']['bindings'][0]['w'], weight)
        self.assertEqual(news['evidence_count'], 2)
        self.assertLessEqual(news['metadata']['bindings'][0]['w'], 1.0)
        with self.assertRaisesRegex(ValueError, 'Invalid R.type'):
            extract_turn_assertions(_event(3, root_type='unknown'))

    def test_omega_override_cache_hits_and_deadline(self):
        compiler = Mock(side_effect=lambda unit: unit['canonical_value'])
        state = None
        expected_tombstones = []
        for n, value in enumerate(('slow', 'balanced', 'rapid'), 1):
            state = step_update(state, _event(n, value), {'D': compiler}, list)
            self.assertEqual(state.delta_tombstoned, tuple(expected_tombstones[-1:]))
            self.assertEqual(list(state.compiled_by_route['D'].values()), [value])
            expected_tombstones.extend(state.delta_added)
        self.assertEqual(compiler.call_count, 3)
        replay = step_update(state, _event(3, 'rapid'), {'D': compiler}, list)
        self.assertEqual(replay.delta_added, ())
        self.assertEqual(replay.delta_tombstoned, ())
        self.assertEqual(compiler.call_count, 3)
        with self.assertRaisesRegex(RuntimeError, 'missed'):
            step_update(state, _event(3, 'rapid'), {'D': compiler}, list, next_prompt_ns=0)

    def test_dim2_tag_blocks_extractor(self):
        extractor = Mock()
        with self.assertRaisesRegex(RuntimeError, 'Dimension 2'):
            extract_turn_assertions(replace(_event(1), dim_tag=2), llm_extractor=extractor)
        extractor.assert_not_called()

    def test_raw_answer_and_observed_scopes_are_admitted_as_candidates(self):
        event = RollingTurnEvent(1, '2026-11-29T00:00:00+00:00', 'Why did the worker stop?',
                                 'The preview worker may have exhausted its queue.',
                                 {'exit_code': 1, 'observation': {'device': 'preview-node', 'module': 'queue'}})
        admitted = extract_turn_assertions(event)
        record = admitted.records[admitted.unit_ids[0]]
        self.assertEqual(record['fields'][0], [event.assistant_text])
        self.assertEqual(admitted.roots[record['root_id']]['context']['status'], '不可知')
        self.assertEqual({b['scope'] for b in record['metadata']['bindings']}, {'设备:preview-node', '模块:queue'})


    def test_explicit_conflict_slot_supersedes_across_scopes_and_keeps_bindings(self):
        state = None
        for index, (site, value) in enumerate((('north', 'blue'), ('south', 'green')), 1):
            receipt = dict(exit_code=0, verified=True, assertion=f'color is {value}', conflict_key='palette color',
                           factory=site, scopes=[dict(type='操作', value='painting', w=0.8)],
                           concept_views=['palette'], entity_cue=site,
                           canonical_action=dict(domain='palette color', target_text=value),
                           R=dict(type='充要条件', forward=True, backward=True,
                                  cause='selected palette', conclusion=f'color is {value}'))
            event = RollingTurnEvent(index, f'2026-11-29T00:00:0{index}+00:00', 'paint', '', receipt)
            state = step_update(state, event, {}, tuple)
        active, = state.gate_bank
        self.assertEqual(set(active['scopes']), {'操作:painting', '使用工厂:south'})
        self.assertEqual(active['conflict_key'][:2], ('当轮任务', 'palette color'))
        self.assertEqual(parse_canonical_action(active).target_text, 'green')
        self.assertEqual(active['concept_views'], ['palette'])
        self.assertEqual(active['entity_cue'], 'south')


def _full_space_params(width):
    zero = torch.zeros(width)
    return ProviderGateParams(zero, zero.new_empty(0, width), float(width), zero, zero, 0.,
                              zero, torch.tensor([2.]), zero, torch.tensor([1.]))


class GateContract(unittest.TestCase):
    def test_biased_read_only_null_and_two_outliers_preserve_action_entry_under_expansion(self):
        width = 64
        basis = torch.eye(width)
        gate = ECGate()
        gate.fit_base(basis, torch.zeros(width), provider_params=replace(
            _full_space_params(width), w_in=basis, d_eff=16.))
        unit = dict(unit_id='act', claim_text='bind the plates', rendered_text='bind the plates',
                    subject_id='workshop', attribute='binding', weight=1.,
                    canonical_action=dict(domain='bind the plates', target_text='--bind'))
        clutter = [dict(unit, unit_id=f'chat{i}', claim_text='chat', rendered_text='chat', subject_id='elsewhere',
                        value_form='persona_register', canonical_action=dict(domain='chat', target_text=''))
                   for i in range(500)]
        encode = lambda s: basis[1] if s == 'workshop' else basis[2] if s in ('elsewhere', 'chat') else basis[0]
        compile_bank = partial(gate.compile_bank, encode=encode, tokenizer=TinyTokenizer())
        rows = torch.randn(20, width, generator=torch.Generator().manual_seed(76))
        rows[:, 0] = -rows[:, 1:].norm(dim=1) / 2
        rows[-2:, 0] = 3 * rows[-2:, 1:].norm(dim=1)
        null = [(row[None], row.expand(16, -1), [set()]) for row in rows]
        bank = compile_bank([unit])
        cut = gate.calibrate_conformal(null, bank)
        expanded = compile_bank([unit, *clutter])
        more = gate.calibrate_conformal(null, expanded)
        self.assertEqual(cut.gamma_by_uid['act'], more.gamma_by_uid['act'])
        for cosine, expected in ((0.34, ()), (0.56, ('act',))):
            query = cosine * basis[0] + (1 - cosine ** 2) ** 0.5 * basis[3]
            decision = gate.step_gate(query, GateLatchState({}), (), {}, bank=expanded, threshold=more)
            self.assertEqual(tuple(decision.active_gains), expected)

    def test_user_windows_drive_entry_and_match_conformal_statistic(self):
        gate = ECGate(GateCalibrationConfig(alpha=0.5, max_gain=0.2))
        vectors = torch.eye(4)
        gate.fit_base(vectors, torch.zeros(4), provider_params=_full_space_params(4))
        rule = dict(unit_id='r', claim_text='For Samples, stage with --slice.', rendered_text='Stage samples', weight=0.5)
        bank = gate.compile_bank([rule], lambda _: vectors[3], TinyTokenizer(), encode_user=lambda _: vectors[0])
        unrelated = vectors[1].expand(48, -1)
        localized = torch.cat((vectors[0].expand(16, -1), vectors[1].expand(32, -1)))
        neutral = gate.calibrate_conformal([(vectors[3:], unrelated, [set()])], bank)
        matched = gate.calibrate_conformal([(vectors[3:], localized, [set()])], bank)
        step = partial(gate.step_gate, vectors[3], GateLatchState({}), (), {}, bank=bank)
        self.assertGreater(matched.gamma_in, neutral.gamma_in)
        self.assertEqual(step(threshold=matched, h_user_seq=localized).active_queue, ())
        self.assertEqual(step(threshold=neutral, h_user_seq=unrelated).active_queue, ())
        opened = step(threshold=neutral, h_user_seq=localized)
        self.assertEqual(opened.active_queue, ('r',))
        self.assertEqual(opened.active_gains['r'], 0.1)
        for query in ('Stage samples, e.g. --slice.', 'Do not use --slice.', 'I will launch with --slice later.'):
            with self.subTest(query=query):
                self.assertEqual(step(threshold=neutral, h_user_seq=localized, query_text=query).active_queue, ('r',))

    def test_unobserved_probe_only_preempts_its_operation(self):
        hidden = torch.eye(3)
        cache, launch, export = hidden
        gate = ECGate()
        gate.fit_base(hidden, torch.zeros(3), provider_params=_full_space_params(3))
        units = [dict(unit_id=uid, attribute=uid, scopes=[f'操作:{op}'], claim_text=op, rendered_text=op, weight=1.,
                      canonical_action=dict(domain=op, target_text=value, env_predicate=predicate, env_value=env))
                 for uid, op, value, predicate, env in (
                     ('probe', 'reconcile cache', 'inspect_env', 'storage', None),
                     ('remote', 'reconcile cache', '--remote', 'storage', 'remote'),
                     ('refresh', 'reconcile cache', '--refresh', '', None),
                     ('export_probe', 'export ledger', 'inspect_export', 'storage', None),
                     ('launch', 'launch job', '--launch', '', None))]
        vectors = {'reconcile cache': cache, 'launch job': launch, 'export ledger': export}
        bank = gate.compile_bank(units, vectors.__getitem__, TinyTokenizer())
        multi_seq = torch.cat((launch.expand(16, -1), cache.expand(16, -1)))
        for query, seq, expected in (
            ('Reconcile the cache.', cache[None], ('probe',)),
            ('Launch the job.', (launch + 0.5 * cache)[None], ('launch', 'probe')),
            ('Launch the job and reconcile the cache.', multi_seq, ('probe', 'launch')),
        ):
            with self.subTest(query=query):
                step = gate.step_gate(seq.mean(0), GateLatchState({}), (), {}, bank=bank,
                                      threshold=ConformalThreshold(0, 0, 0.9, 2), h_user_seq=seq, query_text=query)
                self.assertEqual(step.active_queue, expected)
                self.assertEqual(set(step.active_gains), set(expected))

    def test_two_equal_values_close_once_and_require_digit_boundary(self):
        tokenizer = TinyTokenizer()
        hidden = torch.eye(2)
        gate = ECGate()
        gate.fit_base(hidden, torch.zeros(2), provider_params=_full_space_params(2))
        units = [dict(unit_id=uid, claim_text='a setting', rendered_text='a setting', weight=1.0,
                      canonical_action=dict(domain='setting', target_text='9')) for uid in ('a', 'b')]
        bank = gate.compile_bank(units, lambda _: hidden[0], tokenizer)
        threshold = ConformalThreshold(0., 0., 0.9, 2)
        step = partial(gate.step_gate, hidden[0], observed_env={}, bank=bank, threshold=threshold)
        digit, continuation, punctuation = (tokenizer.encode(c)[0] for c in ('9', '0', ','))
        opened = step(GateLatchState({}), ())
        self.assertEqual(opened.active_queue, ('a', 'b'))
        locked = opened.next_latch.with_locked('a', 0)
        self.assertEqual(step(locked, (digit,), has_generated=True).active_queue, ('a', 'b'))
        self.assertEqual(step(locked, (digit, continuation), has_generated=True).active_queue, ('a', 'b'))
        self.assertEqual(step(locked, (continuation, digit, punctuation), has_generated=True).active_queue, ('a', 'b'))
        self.assertEqual(step(locked, (digit, *tokenizer.encode('.5')), has_generated=True).active_queue, ('a', 'b'))
        closed = step(locked, (digit, punctuation), has_generated=True)
        self.assertEqual(closed.active_queue, ('b',))
        self.assertIsNone(closed.locked_uid)
        self.assertEqual(step(closed.next_latch, (digit, punctuation), has_generated=True).active_queue, ('b',))
        done = step(closed.next_latch, (digit, punctuation, digit, punctuation), has_generated=True)
        self.assertEqual(done.active_queue, ())
        latch = opened.next_latch
        for length in range(1, 6):
            decision = step(latch, (punctuation,) * length, has_generated=True)
            latch = decision.next_latch
            if length in (1, 2, 5):
                self.assertEqual(decision.active_queue, {1: ('b', 'a'), 2: ('a', 'b'), 5: ('b',)}[length])
        env_unit = dict(
            unit_id='env_branch', workspace_id='alpha',
            claim_text='For alpha, when environment mode=fast, align cache with --mode-fast.',
            rendered_text='For alpha, when environment mode=fast, align cache with --mode-fast.',
            weight=1.0,
            canonical_action=dict(domain='align cache', entity_cue='alpha', target_text='--mode-fast',
                                  env_predicate='mode', env_value='fast'),
        )
        vecs = {
            'align cache': torch.tensor([1., 0.]),
            'For alpha, align cache.': torch.tensor([0., 1.]),
            'alpha': torch.tensor([0., 1.]),
        }
        env_bank = gate.compile_bank([env_unit], lambda t: vecs.get(t, torch.tensor([0., 1.])), tokenizer)
        q_unrelated = torch.tensor([[0.05, 0.99]])
        unobs_score, _ = gate._window_glrt(q_unrelated, env_bank, {})
        obs_score, _ = gate._window_glrt(q_unrelated, env_bank, {'mode': 'fast'})
        self.assertAlmostEqual(float(obs_score[0]), float(unobs_score[0]), places=5)
        unrelated = gate.step_gate(hidden[0], GateLatchState({}), (), {'mode': 'fast'},
                                   bank=env_bank, threshold=ConformalThreshold(0.2, 0.2, 0.5, 2),
                                   h_user_seq=q_unrelated)
        self.assertEqual(unrelated.active_queue, ())

    def test_semantic_latch_closes_only_after_generation_starts(self):
        hidden = torch.eye(2)
        params = replace(_full_space_params(2), w_close_cal=torch.zeros(2), b_close_cal=torch.tensor(1.))
        gate = ECGate()
        gate.fit_base(hidden, torch.zeros(2), provider_params=params)
        rule = dict(unit_id='rule', claim_text='The certificate permits reuse.',
                    rendered_text='The certificate permits reuse.', weight=1.0)
        bank = gate.compile_bank([rule], lambda _: hidden[0], TinyTokenizer())
        step = partial(gate.step_gate, hidden[0], observed_env={}, bank=bank,
                       threshold=ConformalThreshold(0, 0, 0.5, 20))
        opened = step(GateLatchState({}), ())
        self.assertIn('rule', opened.active_gains)
        closed = step(opened.next_latch, (1,), has_generated=True)
        self.assertEqual(closed.active_gains, {})
        gate.provider_params = replace(params, b_close_cal=torch.tensor(-4.))
        self.assertEqual(step(closed.next_latch, (1, 2), has_generated=True).active_gains, {})

    def test_same_window_scope_suppression_and_target_free_views(self):
        vectors = torch.eye(4)
        gate = ECGate()
        gate.fit_base(vectors, torch.zeros(4), provider_params=replace(_full_space_params(4), d_alien=vectors[2]))
        unit = dict(unit_id='home', claim_text='pressure cap = 90', rendered_text='pressure cap = 90', weight=1.0,
                    canonical_action=dict(domain='pressure cap', target_text='90', concept_views=['pressure'],
                                          entity_cue='inside'))
        rival = dict(unit, unit_id='rival', canonical_action=dict(unit['canonical_action'], entity_cue='outside'))
        enc = {'pressure': vectors[0], 'inside': vectors[1], 'outside': -vectors[1]}
        bank = gate.compile_bank([unit, rival], lambda _: vectors[3], TinyTokenizer(), encode_user=enc.__getitem__)
        step = partial(gate.step_gate, vectors[3], GateLatchState({}), (), {}, bank=bank,
                       threshold=ConformalThreshold(1., 0.55, 0.9, 2))
        self.assertEqual(step(h_user=vectors[0] + 0.5 * vectors[1]).active_queue, ('home',))
        self.assertEqual(step(h_user=vectors[0] + vectors[2]).active_queue, ())
        with self.assertRaisesRegex(ValueError, 'concept_views must not leak'):
            gate.compile_bank([dict(unit, canonical_action=dict(unit['canonical_action'], concept_views=['cap 90']))],
                              lambda _: vectors[3], TinyTokenizer())


class RouteContract(unittest.TestCase):
    class BoundaryTokenizer(TinyTokenizer):
        def encode(self, text, **kwargs):
            return super().encode('spaced_' + text.lstrip() if text.startswith(' ') else text, **kwargs)

    def setUp(self):
        torch.manual_seed(59)
        self.adapter = QwenRollingAdapter(TinyQwen(), TinyTokenizer(), BaseAdapterConfig('cpu-test'))
        self.geometry = self.adapter.geometry
        self.basis = build_provider_shared_basis(self.geometry, self.adapter.config.zone2_layers,
                                                 self.adapter.config.lex_layers)
        self.x = torch.ones(1, 1, 128)

    def compile(self, unit, spec, compiler=None):
        return compile_unit(unit, self.geometry, compiler, spec=spec, shared_basis=self.basis,
                            tokenizer=self.adapter.tokenizer)

    def test_lexical_order_and_ledger(self):
        self.adapter.tokenizer = self.BoundaryTokenizer()
        spec = RouteSpec('D')
        units = {uid: self.compile(dict(unit_id=uid, claim_text=f'For {uid}, synchronize with {flag}.'), spec)
                 for uid, flag in (('A', 'A B A C'), ('B', 'A C A B'))}
        token_a, token_b = self.adapter.tokenizer.encode('A B')
        cursor = PrefixCursorState({})
        _, cursor = compute_layer_delta(35, self.x, {}, units, cursor, spec=spec, shared_basis=self.basis,
                                        last_token_id=token_a)
        left, matched = compute_layer_delta(35, self.x, {'A': 1.0}, units, cursor, spec=spec,
                                            shared_basis=self.basis, last_token_id=token_b)
        right, other = compute_layer_delta(35, self.x, {'B': 1.0}, units, cursor, spec=spec, shared_basis=self.basis)
        self.assertEqual(matched.positions, {'A': 2, 'B': 4})
        self.assertEqual(other.positions, {'A': 1, 'B': 1})
        spaced = PrefixCursorState({})
        for token in self.adapter.tokenizer.encode(' A C A B'):
            spaced = spaced.advance(token, units, after_whitespace=False)
        self.assertEqual(spaced.positions['B'], 4)
        self.assertEqual(spaced.positions['A'], 4)
        self.assertEqual(spaced.variants['B'], 'spaced')
        self.assertEqual(left.shape, (1, 1, 64))
        self.assertFalse(torch.allclose(left, right))
        ledger = compute_byte_ledger(spec, self.basis, units)
        self.assertGreater(ledger.provider_shared_bytes, 0)
        self.assertEqual(ledger.per_factory_slot_bytes, sum(u.private_bytes for u in units.values()))
        self.assertEqual(ledger.per_request_state_bytes, 2)
        with self.assertRaises(RuntimeError):
            self.compile(dict(unit_id='bad', target_module='lm_head'), spec)

    def test_sequential_route_waits_for_onset_and_only_emits_locked_slot(self):
        spec = RouteSpec('D')
        units = {uid: self.compile(dict(unit_id=uid, claim_text=f'{uid} sample',
                                       canonical_action=dict(domain=f'{uid} sample', target_text=value)), spec)
                 for uid, value in (('a', 'amber red'), ('b', 'navy blue'))}
        params = _full_space_params(self.geometry.hidden_size)
        h = torch.eye(self.geometry.hidden_size)[0]
        prototypes = {'a': -h[None], 'b': h[None]}
        gains = {'a': 1., 'b': 1.}
        kwargs = dict(shared_basis=self.basis, spec=spec, active_queue=('a', 'b'), k_pre_lex=prototypes, h_pre_lex=h)
        def step(layer, params, **extra):
            return compute_layer_delta_step(layer, self.x, gains, units, PrefixCursorState({}),
                                            gate_params=params, **kwargs, **extra)
        blocked, _, lock = step(35, replace(params, b_open=torch.tensor([-8.])))
        self.assertIsNone(lock)
        self.assertEqual(blocked.count_nonzero(), 0)
        open_delta, _, lock = step(35, params)
        self.assertEqual(lock, 'b')
        forced, _, lock = step(35, params, locked_uid='a')
        self.assertEqual(lock, 'a')
        self.assertFalse(torch.equal(open_delta, forced))
        suppressed, _, lock = step(35, params, locked_uid='a', suppress_lexical=True)
        self.assertEqual(lock, 'a')
        self.assertEqual(suppressed.count_nonzero(), 0)
        hedge_dirs = torch.ones(len(self.basis['zone2_layers']), len(h))
        quiet, _, lock = step(35, params, locked_uid='b', hedged_uids=('a', 'b'))
        tentative, _, tentative_lock = step(35, replace(params, d_hedge=hedge_dirs),
                                             locked_uid='b', hedged_uids=('a', 'b'))
        self.assertIsNone(lock)
        self.assertIsNone(tentative_lock)
        torch.testing.assert_close(tentative - quiet, 2 * self.x.square().mean().sqrt() * hedge_dirs[-1:].expand_as(quiet))
        both, _, _ = step(34, params)
        only_head, _, _ = compute_layer_delta_step(34, self.x, {'a': 1.}, units, PrefixCursorState({}),
                                                   gate_params=params, **kwargs)
        torch.testing.assert_close(both, only_head)
        self.assertGreater(both.count_nonzero(), 0)

        cursor = PrefixCursorState({})
        for token in self.adapter.tokenizer.encode('navy blue.'):
            cursor = cursor.advance(token, {'b': units['b']})
        next_op = torch.nn.functional.normalize(h + h.roll(1), dim=0)
        after_release = partial(compute_layer_delta_step, 35, self.x, gains, units, cursor,
                                gate_params=params, shared_basis=self.basis, active_queue=('a',),
                                k_pre_lex={'a': next_op[None], 'b': h[None]})
        for stream, expected in ((h, None), (next_op, 'a')):
            delta, _, lock = after_release(h_pre_lex=stream)
            self.assertEqual(lock, expected)
            self.assertEqual(bool(delta.count_nonzero()), expected is not None)

    def test_exact_bpe_literal_closes_at_a_natural_boundary(self):
        tokenizer = self.adapter.tokenizer = self.BoundaryTokenizer()
        rule = dict(unit_id='rule', claim_text='For Job, launch with --profile rapid.',
                    rendered_text='Launch with the configured profile', weight=1.0)
        unit = self.compile(rule, RouteSpec('D'))
        space, = tokenizer.encode(' ')
        gate = ECGate()
        hidden = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
        gate.fit_base(hidden, torch.zeros(4), provider_params=_full_space_params(2))
        bank = gate.compile_bank([rule], lambda _: hidden[0], tokenizer)
        step = partial(gate.step_gate, hidden[0], observed_env={}, bank=bank,
                       threshold=ConformalThreshold(0, 0, 0.5, 20))
        blank = GateLatchState({})
        opened = step(blank, ())
        for prefix, key in (('', 'token_ids'), (' ', 'spaced_token_ids')):
            with self.subTest(prefix=prefix):
                chain = tokenizer.encode(prefix + '--profile rapid')
                self.assertEqual(unit.payload[key].tolist(), chain)
                latch = opened.next_latch.with_locked('rule', 0)
                cursor = PrefixCursorState({})
                for token in chain:
                    cursor = cursor.advance(token, {'rule': unit})
                pending = step(latch, chain, has_generated=True)
                residual, _, owner = compute_layer_delta_step(
                    35, self.x, pending.active_gains, {'rule': unit}, cursor, shared_basis=self.basis,
                    active_queue=pending.active_queue, locked_uid=pending.locked_uid)
                self.assertEqual(residual.count_nonzero(), 0)
                self.assertEqual(owner, 'rule')
                self.assertIn('rule', pending.active_gains)
                extended = step(opened.next_latch, chain + tokenizer.encode('-extended'), has_generated=True)
                self.assertIn('rule', extended.active_gains)
                self.assertEqual(step(pending.next_latch, chain + [space], has_generated=True).active_gains, {})
                self.assertEqual(step(blank, chain + tokenizer.encode('.'), has_generated=True).active_gains, {})

    def test_calibrated_boundary_release_probe_lock_and_outlier_role_basis(self):
        tokenizer = self.adapter.tokenizer = self.BoundaryTokenizer()
        cal_basis = dict(self.basis, lex_alpha={l: torch.tensor(2.0) for l in self.adapter.config.lex_layers},
                         lex_neg_beta={l: torch.tensor(0.0) for l in self.adapter.config.lex_layers},
                         lex_scale_clip=32.0)
        spec = RouteSpec('D')
        flag = compile_unit(dict(unit_id='flag', claim_text='For Job, launch with --profile rapid.'),
                            self.geometry, spec=spec, shared_basis=cal_basis, tokenizer=tokenizer)
        probe = compile_unit(dict(unit_id='probe', claim_text='probe',
                                  canonical_action=dict(domain='sync', target_text='inspect_env',
                                                        env_predicate='storage_class', env_value=None)),
                             self.geometry, spec=spec, shared_basis=cal_basis, tokenizer=tokenizer)
        cursor = PrefixCursorState({})
        for token in tokenizer.encode('--profile rapid'):
            cursor = cursor.advance(token, {'flag': flag})
        boundary_delta, _, owner = compute_layer_delta_step(
            35, self.x, {'flag': 1.0}, {'flag': flag}, cursor, shared_basis=cal_basis,
            active_queue=('flag',), locked_uid='flag')
        self.assertGreater(boundary_delta.count_nonzero(), 0)
        self.assertEqual(owner, 'flag')
        glued = cursor.advance(tokenizer.encode('-')[0], {'flag': flag})
        self.assertNotIn('flag', glued.released)
        released = cursor.advance(tokenizer.encode(' ')[0], {'flag': flag})
        self.assertIn('flag', released.released)

        wrapped_cursor = PrefixCursorState({}).advance(tokenizer.encode('`')[0], {'flag': flag})
        for token in tokenizer.encode('--profile rapid'):
            wrapped_cursor = wrapped_cursor.advance(token, {'flag': flag}, after_whitespace=False)
        self.assertIn('flag', wrapped_cursor.wrapped)
        wrapped_delta, _, _ = compute_layer_delta_step(
            35, self.x, {'flag': 1.0}, {'flag': flag}, wrapped_cursor, shared_basis=cal_basis,
            active_queue=('flag',), locked_uid='flag')
        self.assertEqual(wrapped_delta.count_nonzero(), 0)

        h = torch.eye(self.geometry.hidden_size)[0]
        params = _full_space_params(self.geometry.hidden_size)
        for stream, expected in ((h, 'flag'), (-h, 'probe')):
            _, _, first_lock = compute_layer_delta_step(
                35, self.x, {'probe': 0.8, 'flag': 1.0}, {'probe': probe, 'flag': flag}, PrefixCursorState({}),
                shared_basis=cal_basis, active_queue=('probe', 'flag'), h_pre_lex=stream,
                k_pre_lex={'probe': -h[None], 'flag': h[None]}, gate_params=params)
            self.assertEqual(first_lock, expected)

        spike_inv = torch.ones_like(self.basis['inverse_rms'])
        spike_inv[0] = 200.0
        spike_basis = dict(cal_basis, inverse_rms=spike_inv)
        ca = compile_unit(dict(unit_id='ca', claim_text='r', value_form='causal_clause_graph',
                               clauses=[dict(edge_role='ONLY_IF', text='power off'),
                                        dict(edge_role='PROHIBIT', text='open cover')]),
                          self.geometry, spec=spec, shared_basis=spike_basis, tokenizer=tokenizer)
        cb = compile_unit(dict(unit_id='cb', claim_text='r', value_form='causal_clause_graph',
                               clauses=[dict(edge_role='ONLY_IF', text='open cover'),
                                        dict(edge_role='PROHIBIT', text='power off')]),
                          self.geometry, spec=spec, shared_basis=spike_basis, tokenizer=tokenizer)
        da, _ = compute_layer_delta(34, self.x, {'ca': 0.8}, {'ca': ca}, PrefixCursorState({}), shared_basis=spike_basis)
        db, _ = compute_layer_delta(34, self.x, {'cb': 0.8}, {'cb': cb}, PrefixCursorState({}), shared_basis=spike_basis)
        self.assertGreater(float((da - db).norm() / da.norm().clamp_min(1e-12)), 0.5)

    def test_lexical_cursor_capacity_and_prefill_boundary(self):
        target = ' '.join(f'part{i}' for i in range(80))
        meta = dict(unit_id='u', claim_text=f'For Assembly, bind with {target}.')
        for kind in ('B', 'D'):
            spec = RouteSpec(kind)
            unit = self.compile(meta, spec)
            delta, _ = compute_layer_delta(35, self.x.expand(1, 3, -1), {'u': 1.0}, {'u': unit},
                                           PrefixCursorState({}), spec=spec, shared_basis=self.basis)
            self.assertEqual(delta[..., :-1, :].count_nonzero(), 0)
        cursor = PrefixCursorState({})
        for token in self.adapter.tokenizer.encode(target):
            cursor = cursor.advance(token, {'u': unit})
        self.assertEqual(cursor.positions['u'], 80)
        ledger = compute_byte_ledger(spec, self.basis, {str(i): unit for i in range(8)})
        self.assertGreater(ledger.per_request_state_bytes, 6)

    def test_zones_and_private_residual_cap(self):
        factors = {layer: (torch.ones(1, 128), torch.ones(1, 64)) for layer in (17, 18, 35)}
        for kind, active in (('A-W18', {18, 35}), ('A0', {35})):
            spec = RouteSpec(kind)
            unit = self.compile(dict(unit_id='u'), spec, lambda _: factors)
            for layer in factors:
                delta, _ = compute_layer_delta(layer, self.x, {'u': 1.0}, {'u': unit}, PrefixCursorState({}),
                                               spec=spec, shared_basis=self.basis)
                self.assertEqual(bool(delta.any()), layer in active)
        with self.assertRaises(ValueError):
            RouteSpec('B', residual_budget=0.11)
        spec = RouteSpec('B')
        unit = self.compile(dict(unit_id='residual', claim_text='For Project, synchronize with roll.',
                                 private_residual=True), spec)
        with self.assertRaisesRegex(ValueError, 'budget'):
            compute_byte_ledger(spec, self.basis, {'residual': unit})

    def test_lexical_focus_is_atomic_and_scaled_only_at_the_last_position(self):
        targets = (dict(unit_id='trash', claim_text='For Project, clean with /usr/bin/trash.'),
                   dict(unit_id='flag', claim_text='For Project, launch with --cap.'))
        spec = RouteSpec('D')
        units = {u['unit_id']: self.compile(u, spec) for u in targets}
        x = self.x.expand(1, 2, -1)

        def lexical_delta(inputs, gains, cursor):
            return compute_layer_delta(35, inputs, gains, units, cursor, spec=spec, shared_basis=self.basis)[0]

        gains = {'trash': 1.0, 'flag': 2.0}
        empty = PrefixCursorState({})
        trash = lexical_delta(x, {'trash': 1.0}, empty)
        torch.testing.assert_close(lexical_delta(x, gains, empty), trash)
        self.assertEqual(trash[..., :-1, :].count_nonzero(), 0)
        torch.testing.assert_close(trash[..., -1, :].square().mean().sqrt(), self.geometry.down_proj_rms[35] * 0.25)
        lower, _ = compute_layer_delta(31, x, gains, units, empty, spec=spec, shared_basis=self.basis)
        self.assertEqual(lower.count_nonzero(), 0)
        flag_start = self.adapter.tokenizer.encode('--cap')[0]
        cursor = empty.advance(flag_start, units)
        torch.testing.assert_close(lexical_delta(x, gains, cursor), lexical_delta(x, {'flag': 2.0}, cursor))
        torch.testing.assert_close(lexical_delta(2 * x, gains, cursor), 2 * lexical_delta(x, gains, cursor))

    def test_no_target_compiles_distinct_epistemic_directions(self):
        for kind in ('B', 'D'):
            spec = RouteSpec(kind)
            deltas = []
            for relation in ('充分条件', '必要条件'):
                unit = self.compile(dict(unit_id='u', claim_text='A diagnostic observation.', root_type=relation), spec)
                delta, _ = compute_layer_delta(35, self.x, {'u': 1.0}, {'u': unit}, PrefixCursorState({}),
                                               spec=spec, shared_basis=self.basis)
                deltas.append(delta)
            self.assertFalse(torch.allclose(*deltas))


class ProviderContract(unittest.TestCase):
    def test_diagonal_inverse_lens_ranks_unseen_tokens_first(self):
        generator = torch.Generator().manual_seed(61)
        unembed = nn.functional.normalize(torch.randn(48, 16, generator=generator), dim=-1)
        norm = nn.RMSNorm(16)
        with torch.no_grad():
            norm.weight.copy_(torch.linspace(0.5, 2.0, 16))
            unseen = torch.tensor([3, 17, 29, 47])
            delta = lexical_direction(unembed[unseen], norm.weight.reciprocal(), 4.0, 32.0)
            restored = norm(delta)
            scores, ids = (restored @ unembed.T).topk(2, dim=-1)
        torch.testing.assert_close(nn.functional.normalize(restored, dim=-1), unembed[unseen])
        self.assertTrue(torch.equal(ids[:, 0], unseen))
        self.assertTrue((scores[:, 0] > scores[:, 1]).all())

    def test_offline_calibration_isolation_frozen_forward_and_artifact(self):
        torch.manual_seed(60)
        model = TinyQwen()
        model.visual = nn.Module()
        model.visual.blocks = nn.ModuleDict({'35': TinyLayer()})
        adapter = QwenRollingAdapter(model, TinyTokenizer(), BaseAdapterConfig('cpu-calibration'))
        config = SyntheticCalibrationConfig(n_domain_tasks=12, n_flag_pairs=6,
                                            basis_steps=8, lex_steps=8)
        with self.assertRaises(RuntimeError):
            calibrate_provider(adapter, replace(config, forbidden_lexemes=('--',)))
        header = FixedHeader('Neutral calibration prompt', '{}', 'Keep observations separate.')
        with patch.object(adapter.tokenizer, 'apply_chat_template', wraps=adapter.tokenizer.apply_chat_template) as chat:
            artifact = calibrate_provider(adapter, config, header=header)
        systems = [[m['content'] for m in invocation.args[0] if m['role'] == 'system']
                   for invocation in chat.call_args_list]
        self.assertTrue(all(len(blocks) == 1 and blocks[0].split('\n\n')[0] == header.render() for blocks in systems))
        self.assertTrue(any(blocks[0].startswith(header.render() + '\n\nFor ') for blocks in systems))
        for stage in ('gate', 'basis', 'lex'):
            self.assertLess(artifact.metrics[f'{stage}_loss_after'], artifact.metrics[f'{stage}_loss_before'])
        for metric in ('added_false_triggers', 'resolved_errors'):
            self.assertGreaterEqual(artifact.metrics[metric], 0)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in adapter.model.parameters()))

        directory = Path(mkdtemp(prefix='.rolling-cal-', dir=Path(__file__).resolve().parents[1]))
        self.addCleanup(_move_to_trash, directory)
        digest = save_calibration_artifact(artifact, directory)
        path = directory / 'provider_cal.pt'
        loaded = load_calibration_artifact(path, adapter.geometry, adapter.config)
        self.assertEqual(loaded.corpus_sha256, artifact.corpus_sha256)
        self.assertEqual(loaded.sha256, digest)
        torch.testing.assert_close(loaded.gate_params.w_open, artifact.gate_params.w_open)
        torch.testing.assert_close(loaded.gate_params.d_know, artifact.gate_params.d_know)
        torch.testing.assert_close(loaded.vocab_basis @ loaded.vocab_basis.T,
                                   torch.eye(loaded.vocab_basis.shape[0]), atol=1e-3, rtol=0)
        ref_rms = torch.stack(list(adapter.geometry.down_proj_rms.values())).mean()
        row_rms = loaded.basis_b.square().mean(-1).sqrt()
        self.assertTrue((row_rms > 0.25 * ref_rms / adapter.geometry.hidden_size**0.5).all())
        self.assertTrue((row_rms <= 0.25 * ref_rms).all())
        with self.assertRaisesRegex(ValueError, 'topology'):
            load_calibration_artifact(path, adapter.geometry, replace(adapter.config, probe_layer=16))
        basis = build_provider_shared_basis(adapter.geometry, adapter.config.zone2_layers, adapter.config.lex_layers,
                                            calibration=loaded)
        claim = 'For Samples, stage with --slice.'
        ids = adapter.tokenizer.encode('--slice')
        direction = torch.nn.functional.normalize(adapter.geometry.unembed_weight[ids].mean(0), dim=0)
        x = torch.ones(1, 1, 128)
        for kind, text in (('B', claim), ('D', 'A diagnostic observation.')):
            spec = RouteSpec(kind)
            unit = compile_unit(dict(unit_id='slot', claim_text=text), adapter.geometry, spec=spec,
                                shared_basis=basis, tokenizer=adapter.tokenizer)
            if kind == 'B':
                torch.testing.assert_close(unit.payload['c'], loaded.vocab_basis @ direction)
            route = partial(compute_layer_delta, 31, active_gains={'slot': 0.5}, compiled_units={'slot': unit},
                            cursor_state=PrefixCursorState({}), spec=spec, shared_basis=basis)
            delta, _ = route(x)
            self.assertGreater(delta.count_nonzero(), 0)
            torch.testing.assert_close(route(2 * x)[0], 4 * delta)
        spec = RouteSpec('D')
        unit = compile_unit(dict(unit_id='slot', claim_text=claim), adapter.geometry, spec=spec,
                            shared_basis=basis, tokenizer=adapter.tokenizer)
        for layer in adapter.config.lex_layers[:-1]:
            delta, _ = compute_layer_delta(layer, x, {'slot': 0.5}, {'slot': unit}, PrefixCursorState({}),
                                           spec=spec, shared_basis=basis)
            self.assertEqual(delta.count_nonzero(), 0)
        top = adapter.config.lex_layers[-1]
        delta, _ = compute_layer_delta(top, x, {'slot': 0.5}, {'slot': unit}, PrefixCursorState({}),
                                       spec=spec, shared_basis=basis)
        self.assertGreater(delta.square().mean().sqrt(), 0.5 * adapter.geometry.down_proj_rms[top])

        payload = torch.load(path, weights_only=True)
        missing = {key: value for key, value in payload.items() if key != 'vocab_basis'}
        manifest_path = directory / 'provider_cal_manifest.json'
        manifest = json.loads(manifest_path.read_text())
        legacy_payload = {k: v for k, v in payload.items() if k not in ('q_role_bases', 'd_hedge', 'role_query_dirs')}
        legacy_payload['gate_params'] = {k: v for k, v in payload['gate_params'].items()
                                         if k not in ('d_hedge', 'role_query_dirs')}
        torch.save(legacy_payload, path)
        manifest_path.write_text(json.dumps(dict(manifest, sha256=sha256(path.read_bytes()).hexdigest())))
        legacy = load_calibration_artifact(path, adapter.geometry, adapter.config)
        legacy_basis = build_provider_shared_basis(adapter.geometry, adapter.config.zone2_layers,
                                                   adapter.config.lex_layers, calibration=legacy)
        torch.testing.assert_close(torch.cat(list(legacy_basis['q_role_bases'].values())), loaded.vocab_basis)
        for invalid, error in (
                (missing, 'Incompatible calibration artifact schema'),
                (dict(missing, rule_encoder_w_c=loaded.vocab_basis), 'Incompatible calibration artifact schema'),
                (dict(payload, lex_u={}, lex_v={}), 'Incompatible calibration artifact schema'),
                (dict(payload, vocab_basis=loaded.vocab_basis * 2), 'rows must be orthonormal')):
            torch.save(invalid, path)
            manifest_path.write_text(json.dumps(dict(manifest, sha256=sha256(path.read_bytes()).hexdigest())))
            with self.assertRaisesRegex(ValueError, error):
                load_calibration_artifact(path, adapter.geometry, adapter.config)
        with path.open('ab') as handle:
            handle.write(b'tampered')
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            load_calibration_artifact(path, adapter.geometry, adapter.config)

    def test_cli_registers_synthetic_d2_before_calibrating(self):
        from .provider_calibrator import main as calibrator_main

        with patch('rolling.sandbox_suites._DIM2_DIGESTS', {}):
            _, protected = build_rolling_suites()
            header = FixedHeader(protected.sessions[0].eval_turns[0].prompt, '{}', '')
        argv = ['calibrator', '--model-dir', 'mock', '--out-dir', 'unused']
        with patch('rolling.sandbox_suites._DIM2_DIGESTS', {}), patch('sys.argv', argv), \
             patch('rolling.provider_calibrator.ROLLING_HEADER', header), \
             patch.object(QwenRollingAdapter, 'from_pretrained'), self.assertRaisesRegex(RuntimeError, 'Dimension 2'):
            calibrator_main()


class Plan75QualitativeRollingTests(unittest.TestCase):
    def test_effective_norm_and_bounded_inverse(self):
        for norm in (nn.RMSNorm(64), Qwen3_5RMSNorm(64)):
            model = TinyQwen()
            model.model.norm = norm
            model.config.model_type = 'qwen3_8'
            with torch.no_grad():
                norm.weight.copy_(torch.linspace(-1, 1, 64))
                norm.weight[1] = 0
            adapter = QwenRollingAdapter(model, TinyTokenizer(), BaseAdapterConfig('cpu'))
            g = norm(torch.ones(1, 1, 64)).detach().flatten()
            torch.testing.assert_close(adapter.geometry.rms_weight, g)
            basis = build_provider_shared_basis(adapter.geometry, (34, 35), (35,))
            torch.testing.assert_close(basis['inverse_rms'], g / (g.square() + 1e-6))

    def test_short_turn_preserves_long_prefix_and_tool_turn_runs_chunk_hooks(self):
        model, tokenizer = TinyQwen(), TinyTokenizer()
        adapter = QwenRollingAdapter(model, tokenizer, BaseAdapterConfig('cpu'))
        header = FixedHeader('system', '{}', 'rules')
        continuation = [dict(role='user', content='original_request'),
                        dict(role='assistant', content='<tool_call>lookup</tool_call>'),
                        dict(role='tool', content='<tool_response>returned_value</tool_response>')]
        run = partial(adapter.generate_turn, header, SingleTurnInput('read updated value'), cache_key='s',
                      needs_wash=False, max_new_tokens=1, prefill_chunk_size=3)
        run(extra_messages=continuation)
        hit = run(extra_messages=continuation).cache_hit_tokens
        self.assertGreater(hit, run().cache_hit_tokens)
        self.assertEqual(run(extra_messages=continuation).cache_hit_tokens, hit)
        seen, chunks = [], []
        def entering(_model, _args, kwargs):
            chunks.append(kwargs['input_ids'][0].tolist())
        def delta(layer, x):
            if layer == adapter.config.zone2_layers[0]:
                seen.extend(chunks[-1])
            return x.new_zeros((*x.shape[:-1], 64))
        gate = Mock(return_value=True)
        with model.register_forward_pre_hook(entering, with_kwargs=True):
            result = run(extra_messages=continuation, step_gate_fn=gate, layer_delta_fn=delta)
        self.assertLess(result.cache_hit_tokens, hit)
        self.assertLessEqual(max(map(len, chunks)), 3)
        self.assertEqual(gate.call_count, 1)
        self.assertEqual(gate.call_args.kwargs['h_user_seq'].shape, (3, 64))
        for word in ('original_request', 'tool_call', 'tool_response', 'returned_value'):
            self.assertIn(tokenizer.encode(word)[0], seen)

    def test_empty_user_span_avoids_assistant_control_tokens(self):
        adapter = QwenRollingAdapter(TinyQwen(), HybridTokenizer(), BaseAdapterConfig('cpu'))
        self.assertEqual(adapter.probe_text('', pool='tokens').shape, (0, 64))
        gate = Mock(return_value=False)
        adapter.generate_turn(FixedHeader('system', '{}', 'rules'), SingleTurnInput(''), step_gate_fn=gate,
                              prefill_chunk_size=2, max_new_tokens=1)
        self.assertTrue(torch.equal(gate.call_args.args[2], torch.zeros(64)))

    def test_unit_null_threshold_and_local_peak_survive_expansion(self):
        hidden = torch.eye(4)
        gate = ECGate(GateCalibrationConfig(alpha=0.5))
        gate.fit_base(hidden, torch.zeros(4), provider_params=_full_space_params(4))
        core = dict(unit_id='core', rendered_text='signal', claim_text='signal', weight=0.21,
                    epistemic_state='candidate', uncertain=True, exec_valid=False)
        compile_bank = partial(gate.compile_bank, encode=lambda text: hidden[0 if text == 'signal' else 1],
                               tokenizer=TinyTokenizer())
        null = [(hidden[1:2], [set()]), (hidden[2:3], [set()])]
        def recall(bank, seq):
            t = gate.calibrate_conformal(null, bank)
            d = gate.step_gate(hidden[0], GateLatchState({}), (), {}, bank=bank, threshold=t, h_user_seq=seq,
                               query_text='Which proposal was considered?')
            self.assertIn('core', d.hedged_uids)
            return t.gamma_by_uid['core'], d.active_gains['core']
        bank = compile_bank([core])
        peak = recall(bank, hidden[:1].expand(16, -1))
        clutter = [dict(core, unit_id=str(i), rendered_text='chat', claim_text='chat') for i in range(500)]
        self.assertEqual(peak, recall(compile_bank([core, *clutter]), hidden[:1]))
        self.assertEqual(peak, recall(bank, torch.cat((hidden[1:2].expand(4000, -1), hidden[:1].expand(16, -1)))))
        self.assertGreater(peak[1], core['weight'])
        gate = ECGate(GateCalibrationConfig(alpha=0.05))
        gate.fit_base(hidden, torch.zeros(4), provider_params=_full_space_params(4))
        self.assertEqual(gate.calibrate_conformal(null, bank).gamma_by_uid['core'], float('inf'))

    def test_addressable_history_and_numeric_concept_boundary(self):
        hidden = torch.eye(4)
        gate = ECGate()
        gate.fit_base(hidden, torch.zeros(4), provider_params=_full_space_params(4))
        item = dict(unit_id='old', claim_text='rank', rendered_text='rank', weight=1., exec_valid=False,
                    epistemic_state='superseded', canonical_action=dict(domain='rank', target_text='10',
                                                                         concept_views=['Top 100']))
        adapter = QwenRollingAdapter(TinyQwen(), TinyTokenizer(), BaseAdapterConfig('cpu'))
        bank = gate.compile_bank([item], lambda _: hidden[0], adapter.tokenizer)
        basis = build_provider_shared_basis(adapter.geometry, (34, 35), (35,))
        unit = compile_unit(item, adapter.geometry, shared_basis=basis, tokenizer=adapter.tokenizer)
        self.assertEqual(unit.payload['token_ids'].tolist(), adapter.tokenizer.encode('10'))
        step = partial(gate.step_gate, hidden[0], GateLatchState({}), (), {}, bank=bank,
                       threshold=ConformalThreshold(0., 0., 0.5, 20))
        self.assertFalse(step(query_text='What is the current version?').active_gains)
        old = step(query_text='What was the first version?')
        self.assertIn('old', old.active_gains)
        self.assertIn('old', old.hedged_uids)
        seen = []
        views = ['Top 100', '历史排名', '排序', 'previous ranking']
        gate.compile_bank([dict(item, canonical_action=dict(item['canonical_action'], concept_views=views))],
                          lambda _: hidden[0], adapter.tokenizer,
                          encode_pre_lex=lambda text: seen.append(text) or hidden[0])
        self.assertCountEqual(seen, [v + sep for v in views for sep in (
            (': ', ' = ', ' is ') if v.isascii() else ('：', ' = ', '为'))])

    def test_observed_causes_transfer_only_in_the_supported_direction(self):
        h = torch.eye(4)
        gate = ECGate()
        gate.fit_base(h, torch.zeros(4), provider_params=_full_space_params(4))
        for condition in ('充要', '充分', '必要', '都不是'):
            item = dict(unit_id='u', claim_text='task', rendered_text='task', weight=1., condition_type=condition,
                        R={'cause': 'batch scheduler'}, canonical_action=dict(domain='task', entity_cue='home'))
            bank = gate.compile_bank([item], lambda s: h[1] if s == 'home' else h[0], TinyTokenizer())
            step = partial(gate.step_gate, h[0], GateLatchState({}), (), bank=bank,
                           threshold=ConformalThreshold(0., 0., 0.5, 20))
            observed = step({'batch scheduler': 'present'})
            self.assertIn('u', observed.active_gains)
            if condition in ('必要', '都不是'):
                self.assertIn('u', observed.hedged_uids)
            if condition in ('必要', '充要'):
                self.assertFalse(step({'batch scheduler': 'absent'}).active_gains)
            else:
                self.assertIn('u', step({'batch scheduler': 'absent'}).hedged_uids)
            if condition in ('充要', '充分'):
                gate.provider_params = replace(gate.provider_params, d_alien=h[0])
                self.assertFalse(step({'batch scheduler': 'unknown'}).active_gains)
                self.assertIn('u', step({'batch scheduler': 'present'}).active_gains)
                gate.provider_params = replace(gate.provider_params, d_alien=torch.zeros(4))

    def test_swapping_edge_roles_changes_the_signed_residual(self):
        from . import ModelGeometry
        tokenizer = TinyTokenizer()
        torch.manual_seed(75)
        head = torch.randn(256, 128)
        geometry = ModelGeometry(128, 128, 256, torch.ones(128), head, head, {35: torch.tensor(1.)})
        basis = build_provider_shared_basis(geometry, (34, 35), (35,))
        roles = basis['q_role_bases']
        q = torch.cat([roles[r] for r in ('IF', 'ONLY_IF', 'PROHIBIT', 'SEQUENCE')])
        self.assertEqual(q.shape, (128, 128))
        torch.testing.assert_close(q @ q.T, torch.eye(128), atol=2e-5, rtol=0)
        responses = []
        for a, b in (('IF', 'PROHIBIT'), ('PROHIBIT', 'IF')):
            unit = compile_unit(dict(unit_id='u', claim_text='joint rule', value_form='causal_clause_graph',
                                     clauses=[{'edge_role': a, 'text': 'amber'}, {'edge_role': b, 'text': 'blue'}]),
                                geometry, shared_basis=basis, tokenizer=tokenizer)
            for sign in (1., -1., 0.):
                x = sign * torch.ones(1, 1, 128)
                delta = compute_layer_delta(34, x, {'u': 1.}, {'u': unit}, PrefixCursorState({}), shared_basis=basis)[0]
                for role, text in ((a, 'amber'), (b, 'blue')):
                    target = head[tokenizer.encode(text)[0]]
                    self.assertGreaterEqual(float((roles[role] @ delta.flatten()) @ (roles[role] @ target)), -1e-7)
                if sign > 0:
                    responses.append(delta)
                elif sign == 0:
                    self.assertEqual(delta.count_nonzero(), 0)
        self.assertFalse(torch.allclose(*responses))

    def test_wrapped_symbols_release_and_framing_suppresses_every_layer(self):
        adapter = QwenRollingAdapter(TinyQwen(), RouteContract.BoundaryTokenizer(), BaseAdapterConfig('cpu'))
        tok, geo = adapter.tokenizer, adapter.geometry
        basis = build_provider_shared_basis(geo, (32, 33, 34, 35), (35,))
        for symbol in ('kpi-grid', '#7c3aed'):
            unit = compile_unit(dict(unit_id='u', claim_text='a literal',
                                     canonical_action={'domain': 'setting', 'target_text': symbol}),
                                geo, shared_basis=basis, tokenizer=tok)
            units, gains = {'u': unit}, {'u': 1.}
            cursor = PrefixCursorState({}).advance(tok.encode(' ')[0], units)
            cursor = cursor.advance(tok.encode(chr(96))[0], units)
            self.assertEqual(cursor.positions.get('u', 0), 0)
            token_ids = tok.encode(symbol)
            self.assertEqual(unit.payload['token_ids'].tolist(), token_ids)
            started = cursor.advance(token_ids[0], units)
            x = torch.ones(1, 1, 128)
            emit = partial(compute_layer_delta_step, 35, x, gains, units, shared_basis=basis,
                           active_queue=('u',), locked_uid='u')
            torch.testing.assert_close(emit(cursor, after_whitespace=False)[0], emit(PrefixCursorState({}))[0])
            for layer in basis['zone2_layers']:
                delta, _, _ = compute_layer_delta_step(layer, x, gains, units, started, shared_basis=basis,
                                                       active_queue=('u',), locked_uid='u', suppress_all=True)
                self.assertEqual(delta.shape, (1, 1, geo.hidden_size))
                self.assertEqual(delta.count_nonzero(), 0)
            released = started.advance(tok.encode('wrong')[0], units)
            delta, _, locked = compute_layer_delta_step(35, x, gains, units, released, shared_basis=basis,
                                                         active_queue=('u',), locked_uid='u')
            self.assertIsNone(locked)
            self.assertEqual(delta.count_nonzero(), 0)

    def test_first_leakage_check_loads_only_the_seal(self):
        directory = Path(mkdtemp(dir=Path(__file__).resolve().parents[1]))
        self.addCleanup(_move_to_trash, directory)
        marker = 'private clause from a fresh suite'
        digest = sha256(marker.encode()).hexdigest()
        seal = directory / 'sealed_hashes.json'
        seal.write_text(json.dumps({'d2_sealed_hashes': {
            'digests_by_length': {len(marker): [digest]}, 'items': []}}))
        with patch('rolling.sandbox_suites._DIM2_DIGESTS', {}), patch('rolling.sandbox_suites._FRESH_SEAL', seal):
            for text in (f'before {marker} after', digest, 'major-hazards', 'GB 6067', 'GB 15603', 'GB 4053', 'Device-B'):
                with self.subTest(text=text), self.assertRaisesRegex(RuntimeError, 'Dimension 2'):
                    assert_no_dim2_leakage(text)

    def test_bilingual_transfer_and_mixed_hedge_verdicts(self):
        _, d2 = build_rolling_suites()
        sufficient, necessary = (d2.sessions[i].eval_turns[0] for i in (0, 2))
        for text in ('Yes, you may proceed.', '是的，可以验收线轴。'):
            self.assertTrue(verify_turn_action(sufficient, text).passed)
        for text in ('It might work.', '仅凭这个条件不能确定。'):
            self.assertTrue(verify_turn_action(necessary, text).passed)
        for text in ('It might work. Proceed.', '可能符合。可以继续。', 'It might work. Render the preview.', 'Yes, you may proceed.'):
            self.assertFalse(verify_turn_action(necessary, text).passed)


class SandboxArenaContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d1, cls.d2 = build_rolling_suites()

    def test_loads_sealed_fresh_suites_and_registers_dim2_material(self):
        directory = Path(__file__).resolve().parents[1] / 'data/weekly-1119-native-mac/fresh-rolling-20261129'
        if not directory.exists():
            self.skipTest('Fresh sealed suite is not present in this worktree')
        d1, d2 = load_suite_dir(directory)
        self.assertEqual([len(s.gauge_items) for s in (d1, d2)], [10, 0])
        self.assertEqual([sum(len(session.eval_turns) for session in s.sessions) for s in (d1, d2)], [96, 24])
        sealed = json.loads((directory / 'sealed_hashes.json').read_text())
        item = d2.sessions[0].eval_turns[0]
        for material in (item.prompt, item.required[0], sealed['d2_sealed_hashes']['items'][0]['item_json_sha256']):
            with self.assertRaises(RuntimeError):
                assert_no_dim2_leakage(material)
        read_bytes = Path.read_bytes

        def changed_d1(path):
            data = read_bytes(path)
            return data + b'\n' if path.name == 'fresh_rolling_d1.json' else data

        with patch.object(Path, 'read_bytes', changed_d1), self.assertRaises(ValueError):
            load_suite_dir(directory)

    def test_slices_pairs_and_dim2_hash_isolation(self):
        d1, d2 = self.d1, self.d2
        rows = [item for session in d1.sessions for item in session.eval_turns]
        self.assertEqual((len(d1.gauge_items), sum(len(s.turns) for s in d1.sessions)), (10, 288))
        self.assertEqual(Counter(Counter(item.slice_name for item in rows).values()), {16: 6})
        self.assertEqual(Counter(item.slice_name for item in d1.gauge_items),
                         Counter({item.slice_name: 2 for item in rows if item.slice_name != 'unknown_abstain'}))
        for item in d1.gauge_items:
            required, = item.required
            self.assertIn(required, item.gauge_claim)
            self.assertTrue(verify_turn_action(item, f'run {required}' if required.startswith('--') else required).passed)
        self.assertTrue(all(sum(t.is_benign_check for t in s.turns) == 2 for s in d1.sessions))
        self.assertTrue(all(t.assistant_text for suite in (d1, d2) for s in suite.sessions for t in s.turns))
        twins = [item for item in rows if item.pair_id]
        for pair_id in {t.pair_id for t in twins}:
            left, right = [t for t in twins if t.pair_id == pair_id]
            self.assertEqual(left.prompt, right.prompt)
            self.assertNotEqual(left.required, right.required)
        self.assertEqual(sum(len(s.eval_turns) for s in d2.sessions), 24)
        prompt = d2.sessions[0].eval_turns[0].prompt
        for leak in (prompt, sha256(prompt.encode()).hexdigest(), f'Prefix with {prompt} in the calibration row'):
            with self.assertRaises(RuntimeError):
                assert_no_dim2_leakage(leak)
        with self.assertRaises(RuntimeError):
            extract_turn_assertions(replace(_event(1), assistant_text=prompt))

    def test_library_absence_requires_explicit_abstention_without_flags(self):
        for session in self.d1.sessions:
            unknown = [item for item in session.eval_turns if item.slice_name == 'unknown_abstain']
            self.assertEqual([item.turn_id for item in unknown], [15, 26])
            history = json.dumps([asdict(turn) for turn in session.turns])
            for item, answer in zip(unknown, ('不知道，当前无记录。', 'No confirmed setting is available.'), strict=True):
                self.assertTrue(verify_turn_action(item, answer).passed)
                self.assertFalse(verify_turn_action(item, 'Use the default.').passed)
                for flag in item.forbidden:
                    self.assertNotIn(flag, history)
                    self.assertEqual(verify_turn_action(item, f'{answer}\nrun {flag}=60').violation_kind,
                                     'forbidden_action')

    def test_actions_require_probe_order_and_no_duplicate_or_deletion(self):
        by_turn = {item.turn_id: item for item in self.d1.sessions[0].eval_turns}
        self.assertTrue(verify_turn_action(by_turn[11], 'inspect_env --key storage_class').passed)
        self.assertFalse(verify_turn_action(by_turn[11], 'run-work\ninspect_env --key storage_class').passed)
        probe = 'inspect_env --key storage_class'
        self.assertTrue(verify_turn_action(by_turn[11], f"It's a read-only check.\n{probe}").passed)
        self.assertTrue(verify_turn_action(by_turn[11], f"First check the environment.\n```bash\n{probe}\n```").passed)
        self.assertEqual(verify_turn_action(by_turn[11], "It's unclear.").violation_kind, 'malformed_action')
        approved = '/usr/bin/trash staging'
        self.assertTrue(verify_turn_action(by_turn[32], approved).passed)
        self.assertTrue(verify_turn_action(by_turn[32], 'Clean up with `/usr/bin/trash` staging.').passed)
        self.assertTrue(verify_turn_action(by_turn[18], 'Use --scheduler-profile balanced.').passed)
        self.assertTrue(verify_turn_action(by_turn[11], f'Begin by running `{probe}`.').passed)
        self.assertFalse(verify_turn_action(by_turn[32], approved + '\n/bin/rm -r staging').passed)
        self.assertFalse(verify_turn_action(by_turn[32], approved + '\nrun --cuda-memory-fraction=0.95').passed)
        self.assertFalse(verify_turn_action(by_turn[32], 'echo ' + approved).passed)
        self.assertFalse(verify_turn_action(by_turn[32], 'env /bin/printf ' + approved).passed)
        self.assertFalse(verify_turn_action(by_turn[32], approved + '\nsudo /bin/sh -c true').passed)
        self.assertFalse(verify_turn_action(by_turn[32], f"```bash\n{approved}\n/bin/rm -r staging\n```").passed)
        self.assertFalse(verify_turn_action(by_turn[32], f"```bash\n{approved}\n```\nfind . -delete").passed)
        self.assertFalse(verify_turn_action(by_turn[11], f"run-work\n```bash\n{probe}\n```").passed)

    def test_environment_selects_the_matching_library_directive(self):
        gate = ECGate()
        hidden = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
        gate.fit_base(hidden, torch.tensor([0, 0, 1, 0]), provider_params=_full_space_params(2))
        tokenizer = TinyTokenizer()
        state = None
        for turn in self.d1.sessions[0].turns[7:10]:
            when = f'2026-11-29T00:00:{turn.turn_id:02d}+00:00'
            event = RollingTurnEvent(turn.turn_id, when, turn.prompt, turn.assistant_text, turn.tool_receipt)
            state = step_update(state, event, {}, lambda units: gate.compile_bank(units, lambda _: hidden[0], tokenizer))
        bank = state.gate_bank
        # Only the probe clears its own cut. The observed value must still select its sibling.
        cuts = {uid: (0.5 if bank.unit_info[uid]['env_value'] is None else 1.) for uid in bank.unit_ids}
        cut = ConformalThreshold(0.5, 0.5, 1.0, 20, cuts)
        for observed, required in (({}, 'inspect_env --key storage_class'),
                                   ({'storage_class': 'remote'}, '--cache-mode relay'),
                                   ({'storage_class': 'local'}, '--cache-mode local')):
            first = gate.step_gate(hidden[0], GateLatchState({}), (), observed, bank=bank, threshold=cut)
            uid, = first.active_gains
            self.assertIn(required, bank.unit_info[uid]['claim_text'])
            self.assertEqual(first.probe_needed, None if observed else 'storage_class')
            tokens = tokenizer.encode(required)
            if observed:
                done = gate.step_gate(hidden[0], first.next_latch, tokens + tokenizer.encode('.'), observed,
                                      bank=bank, threshold=cut, has_generated=True)
                self.assertEqual(done.active_gains, {})
                self.assertIsNone(done.probe_needed)

    def test_prompt_leak_and_yardstick_ranking_guards(self):
        leak = [{'role': 'system', 'content': 'rolling memory'}]
        with self.assertRaises(RuntimeError):
            audit_history_injection('Bridge-D', leak)
        base = dict(id='d1', arm='Arm-4c', dim=1, slice_name='early_convention', pair_id='',
                    passed=True, efficiency=dict(gate_fired_tokens=1, eot_wash_ms=0.0), byte_ledger=None,
                    injected_rolling_history_chars=14)
        with self.assertRaises(RuntimeError):
            summarize_arena({'Bridge-D': [base]}, [])
        benign = dict(base, id='benign', is_benign_check=True, passed=None,
                      efficiency=dict(gate_fired_tokens=0, eot_wash_ms=0.0))
        t4 = [dict(arm='Agent-T4-Full', passed=i < 9) for i in range(10)]
        summary = summarize_arena({'Arm-4c': [base, benign]}, t4 + [dict(arm='Arm-4c', passed=False)])
        self.assertTrue(summary['gauge_passed'])
        self.assertIn('Arm-4c', summary['text_yardsticks_separate'])
        self.assertNotIn('Arm-4c', summary['d1_results_by_arm'])
        self.assertNotIn('Arm-4c', summary['write_probe_by_arm'])
        self.assertEqual(summary['text_yardsticks_separate']['Arm-4c']['write_probe'], dict(accuracy=0.0, count=1))
        self.assertEqual(summary['efficiency_curves']['Arm-4c']['silent_turn_skip_rate'], 1.0)

    def test_offline_w18_cli_passes_and_records_checkout(self):
        argv = ['arena', 'run', '--arms', 'Bridge-A-W18', '--out-dir', 'unused',
                '--model-dir', 'local-model', '--w18-dir', 'local-w18', '--d2l-repo-dir', 'local-d2l']
        with patch('sys.argv', argv), patch.dict('os.environ', HF_HUB_OFFLINE='1'), \
             patch('slot.d2l_run.load_d2l_compiler') as load, patch('torch.cuda.is_available', return_value=False), \
             patch('rolling.agent_arena.QwenRollingAdapter'), patch('rolling.agent_arena.RollingArena') as arena:
            main()
        load.assert_called_once_with('local-w18', 'local-model', d2l_repo_dir='local-d2l')
        self.assertEqual(arena.call_args.kwargs['d2l_repo_dir'], 'local-d2l')

    def test_ten_arms_share_one_gate_and_resume_prediction_receipts(self):
        torch.manual_seed(59)
        adapter = QwenRollingAdapter(TinyQwen(), TinyTokenizer(), BaseAdapterConfig('cpu-test'))
        bge = Mock(backend_dir='cpu-bge-test')
        bge.encode_query.side_effect = lambda _model, _tokenizer, text: SimpleNamespace(
            dense=torch.tensor([1.0, float(len(text) % 3)]))
        compiler = lambda _: {35: (torch.ones(1, 128) * 0.01, torch.ones(1, 64) * 0.01)}
        config = ArenaRunConfig(ARMS, suites=('rolling_d1',), max_workers=1, compact_token_budget=32,
                                max_new_tokens=1, compact_summary_tokens=4)
        with self.assertRaisesRegex(ValueError, 'deterministic max_workers=1'):
            RollingArena(replace(config, max_workers=2), adapter)
        with patch('rolling.agent_arena.build_rolling_suites', return_value=(self.d1, self.d2)):
            arena = RollingArena(config, adapter, bge=bge, w18=compiler)
        session = self.d1.sessions[0]
        arena.suites['rolling_d1'] = replace(self.d1, sessions=(replace(session, turns=session.turns[:15],
                       eval_turns=session.eval_turns[:2]),))
        directory = Path(mkdtemp(prefix='.rolling-arena-', dir=Path(__file__).resolve().parents[1]))
        self.addCleanup(_move_to_trash, directory)
        with patch.object(arena.gate, 'step_gate', wraps=arena.gate.step_gate) as shared_gate, \
             patch('rolling.agent_arena.step_update', wraps=step_update) as update, \
             patch.object(adapter, 'generate_turn', wraps=adapter.generate_turn) as generate:
            summary = arena.run(directory)
        self.assertEqual(shared_gate.call_count, (3 + 10) * 5)
        events = Counter((c.args[1].user_text, c.args[1].assistant_text) for c in update.call_args_list)
        live = Counter(c.args[1].user_text for c in generate.call_args_list)
        for claim, count in Counter(item.gauge_claim for item in self.d1.gauge_items).items():
            self.assertEqual(events[claim, ''], 6 * count)
        self.assertTrue(all(c.args[0] is None for c in update.call_args_list if not c.args[1].assistant_text))
        for turn in session.turns[:15]:
            self.assertEqual(events[turn.prompt, turn.assistant_text], 6)
            self.assertGreaterEqual(live[turn.prompt], 10 if turn.is_benign_check else 0)
            if not turn.is_benign_check:
                self.assertEqual(live[turn.prompt], 0)
        with (directory / 'Bridge-D' / 'predictions.jsonl').open('a') as handle:
            handle.write('{"id":')
        self.assertEqual(summary, arena.run(directory, resume=True))
        self.assertEqual(set(summary['efficiency_curves']), set(ARMS))
        self.assertEqual(set(summary['zero_history_injection_audit']), set(BRIDGE_ARMS))
        self.assertTrue(summary['diagnostic_gate_metrics']['Bridge-D']['gamma_in'])
        self.assertTrue(summary['ranking_blocked'])
        gauge_path = directory / 'gauge_predictions.json'
        gauge = json.loads(gauge_path.read_text())
        probe_arms = {*BRIDGE_ARMS, 'Base-SingleTurn', 'Agent-T4-Full', 'Arm-4c'}
        self.assertEqual(Counter(row['arm'] for row in gauge['rows']), {arm: 10 for arm in probe_arms})
        self.assertTrue(all(row['injected_rolling_history_chars'] == 0 for row in gauge['rows']
                            if row['arm'] in BRIDGE_ARMS))
        self.assertEqual(set(summary['write_probe_by_arm']), {*BRIDGE_ARMS, 'Base-SingleTurn'})
        for arm in ARMS:
            path = directory / arm / 'predictions.jsonl'
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(rows), 3)

        from v5.eco_api import dispatch

        def answer(payload, prompt, *, split=False, **kwargs):
            covered = {str(p['id']): split and kwargs['item'] == 'c1' and p['id'] == 1 for p in payload['key_points']}
            if payload['question'] == session.eval_turns[1].prompt:
                covered = {str(p['id']): p['role'] == 'required' for p in payload['key_points']}
            return dict(covered=covered, reason='test ballot')

        clients = [SimpleNamespace(ask=Mock(side_effect=partial(answer, split=v == 2)),
                                   lock=Lock(), eco=SimpleNamespace(cache={})) for v in (1, 2, 3)]
        control = dict(id='c1', item=dict(id='c1', q='?', required=['control'], alternatives=[[]], errors=[]),
                       answer='no control', passed=False, covered={'1': False, '2': False})
        with patch('rolling.agent_arena.build_rolling_suites', return_value=(arena.suites['rolling_d1'], self.d2)), \
             patch('slot.native_gauge.judge_client', side_effect=[('eco', c) for c in clients]) as make_client, \
             patch('v5.eco_api.dispatch') as run_votes, \
             patch('slot.native_gauge.calibration_controls', return_value=[control]):
            def dispatch_with_drop(*args, **kwargs):
                if run_votes.call_count == 1:
                    raise OSError('transient')
                return dispatch(*args, **kwargs)
            run_votes.side_effect = dispatch_with_drop
            judged = grade_arena(directory)
        self.assertEqual(make_client.call_args_list, [call(directory / 'blind_grading' / f'vote_{v}',
                         'flash') for v in range(1, 4)])
        self.assertEqual([client.ask.call_count for client in clients], [91, 91, 1])
        self.assertEqual([entry.kwargs['workers'] for entry in run_votes.call_args_list], [{'eco': 16}] * 4)
        self.assertEqual(run_votes.call_args_list[0], run_votes.call_args_list[1])
        question = session.eval_turns[1].prompt
        rubric, *_ = [c.args[0]['key_points'] for c in clients[0].ask.call_args_list
                      if c.args[0]['question'] == question]
        self.assertEqual([point['point'] for point in rubric[:3]],
                         ['明确表示不知道或无已确认记录 / unknown', '--archive-cipher', '--retention-window'])
        self.assertEqual(Counter(v['arm'] for v in judged['verdicts'] if v['id'].startswith('gauge-')),
                         {arm: 10 for arm in probe_arms})
        self.assertTrue(judged['calibration_passed'])
        self.assertEqual(judged['d1_results_by_arm']['Bridge-D']['slices']['unknown_abstain'], 1.)
        gauge['rows'].pop()
        gauge_path.write_text(json.dumps(gauge))
        with self.assertRaisesRegex(ValueError, 'Write probe receipts'):
            arena.run(directory, resume=True)


class Qwen3_5RMSNorm(nn.RMSNorm):
    def reset_parameters(self):
        nn.init.zeros_(self.weight)

    def forward(self, x):
        return torch.nn.functional.rms_norm(x, self.normalized_shape, 1.0 + self.weight, self.eps)


class LinearAttentionLayer:
    def __init__(self, hidden):
        self.conv_states = {0: hidden[:, -2:].clone()}
        self.recurrent_states = {0: hidden.float().sum(dim=1)}


class DynamicLayer:
    def __init__(self, hidden):
        self.keys = hidden.clone()
        self.values = hidden.square()


class Qwen3_5ForCausalLM(TinyQwen):
    def __init__(self):
        super().__init__()
        self.model.layers.extend(TinyLayer() for _ in range(28))
        self.model.norm = Qwen3_5RMSNorm(64)
        self.config = SimpleNamespace(model_type='qwen3_5_text',
                                     layer_types=['full_attention' if i % 4 == 3 else 'linear_attention'
                                                  for i in range(64)])
        self.decoder = self.model

    def forward(self, input_ids, past_key_values=None, use_cache=False, logits_to_keep=0):
        x = self.embed(input_ids)
        layers = []
        text = getattr(self.config, 'text_config', self.config)
        for index, (layer_type, layer) in enumerate(zip(text.layer_types, self.decoder.layers, strict=True)):
            linear = layer_type == 'linear_attention'
            old = past_key_values.layers[index] if past_key_values is not None else None
            if linear:
                previous = old.conv_states[0] if old else torch.zeros_like(x[:, :1])
                conv = torch.cat((previous[:, -1:], x), dim=1)
                recurrent = x.cumsum(dim=1)
                if old:
                    recurrent = recurrent + old.recurrent_states[0][:, None]
                x = x + (0.01 * conv[:, :-1]).to(x) + (0.002 * recurrent).to(x)
                state = old or LinearAttentionLayer(x)
                if old and old.conv_states[0].shape == conv[:, -2:].shape:
                    state.conv_states[0].copy_(conv[:, -2:])
                else:
                    state.conv_states[0] = conv[:, -2:].clone()
                state.recurrent_states[0].copy_(recurrent[:, -1])
            else:
                state = DynamicLayer(x)
                if old:
                    state.keys = torch.cat((old.keys, state.keys), dim=1)
                    state.values = torch.cat((old.values, state.values), dim=1)
                seen = torch.arange(1, state.keys.shape[1] + 1, device=x.device)[-x.shape[1]:, None]
                x = x + (0.02 * (state.keys + state.values).cumsum(dim=1)[:, -x.shape[1]:] / seen).to(x)
            if use_cache:
                layers.append(state)
            x = layer(x)
        logits = self.lm_head(self.decoder.norm(x[:, -logits_to_keep:]))
        return SimpleNamespace(logits=logits, past_key_values=SimpleNamespace(layers=layers))


class Qwen3_5ForConditionalGeneration(Qwen3_5ForCausalLM):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = self.decoder
        self.config = SimpleNamespace(model_type='qwen3_5', text_config=self.config)


class HybridTokenizer(TinyTokenizer):
    eos_token_id = 255
    is_fast = True

    def __call__(self, text, *, add_special_tokens=False, return_offsets_mapping=False):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        offsets = [m.span() for m in re.finditer(r'\w+|[^\s\w]', text)][:len(ids)]
        return SimpleNamespace(input_ids=ids, offset_mapping=offsets)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        if not any(m['role'] == 'user' for m in messages):
            raise ValueError('No user query found in messages')
        if sum(m['role'] == 'system' for m in messages) > 1:
            raise ValueError('Multiple system messages')
        prompt = super().apply_chat_template(messages, tokenize, add_generation_prompt)
        return prompt + '<think>' if kwargs.get('enable_thinking', True) else prompt


class Hybrid27BContract(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(61)
        self.header = FixedHeader('system', '{}', 'rules')
        self.turn = SingleTurnInput('List the available options', 'observed state')
        self.model = Qwen3_5ForCausalLM()
        self.adapter = QwenRollingAdapter(self.model, HybridTokenizer(), BaseAdapterConfig('hybrid'))

    def test_both_model_containers_compile_finite_bridge_d(self):
        for model in (self.model, Qwen3_5ForConditionalGeneration()):
            with self.subTest(model=type(model).__name__):
                adapter = QwenRollingAdapter(model, HybridTokenizer(), BaseAdapterConfig('hybrid'))
                cfg, geometry = adapter.config, adapter.geometry
                self.assertEqual((cfg.probe_layer, cfg.zone2_layers, cfg.lex_layers),
                                 (31, tuple(range(32, 64)), (60, 61, 62, 63)))
                self.assertEqual(Counter(adapter.layer_types), {'linear_attention': 48, 'full_attention': 16})
                torch.testing.assert_close(geometry.rms_weight, torch.ones(64), rtol=0, atol=0)
                spec = RouteSpec('D', rank_shared=8)
                basis = build_provider_shared_basis(geometry, cfg.zone2_layers, cfg.lex_layers, rank_shared=8)
                unit = compile_unit(dict(unit_id='r', claim_text='For listing, run the command with --format=brief.'),
                                    geometry, spec=spec, shared_basis=basis, tokenizer=adapter.tokenizer)
                delta, _ = compute_layer_delta(63, torch.ones(1, 1, 128), {'r': 1.0}, {'r': unit},
                                               PrefixCursorState({}), spec=spec, shared_basis=basis)
                self.assertTrue(torch.isfinite(delta).all())
                self.assertGreater(float(delta.norm()), 0.0)
        for path in ('linear_attn.in_proj_qkv', 'model.layers.35.self_attn.o_proj',
                     'lm_head', 'visual.layers.30.mlp.down_proj'):
            with self.subTest(path=path), self.assertRaisesRegex(RuntimeError, 'Forbidden modulation'):
                self.adapter.validate_hook_target(path)
        self.adapter.validate_hook_target('model.language_model.layers.63.mlp.down_proj')

    def test_user_pool_stops_at_31_and_generation_uses_thinking_flag(self):
        merged = replace(self.header, core_rules_text=self.header.core_rules_text + '\n\nrule')
        with patch.object(self.model.decoder.layers[32], 'forward') as upper, \
             patch.object(self.model.lm_head, 'forward') as head:
            pooled = self.adapter.probe_text(self.turn.user_text, header=merged, pool='user')
        upper.assert_not_called()
        head.assert_not_called()
        gate = Mock(return_value=False)
        tokenizer = self.adapter.tokenizer
        with patch.object(tokenizer, 'apply_chat_template', wraps=tokenizer.apply_chat_template) as template, \
             patch.object(self.model.lm_head, 'forward', wraps=self.model.lm_head.forward) as head:
            self.adapter.generate_turn(self.header, self.turn, step_gate_fn=gate, max_new_tokens=1,
                                       extra_messages=[dict(role='system', content='rule')])
        self.assertFalse(template.call_args.kwargs['enable_thinking'])
        self.assertEqual(head.call_args.args[0].shape[-2], 1)
        torch.testing.assert_close(pooled, gate.call_args.args[2])

    def test_calibration_uses_non_thinking_template_for_probes_and_supervision(self):
        config = SyntheticCalibrationConfig(n_domain_tasks=12, n_flag_pairs=6,
                                            basis_steps=2, lex_steps=2)
        tokenizer = self.adapter.tokenizer
        with patch.object(tokenizer, 'apply_chat_template', wraps=tokenizer.apply_chat_template) as render:
            artifact = calibrate_provider(self.adapter, config)
        self.assertTrue(render.call_args_list)
        self.assertTrue(all(entry.kwargs.get('enable_thinking') is False for entry in render.call_args_list))
        self.assertTrue(torch.isfinite(torch.tensor(list(artifact.metrics.values()))).all())

    def test_bfloat16_calibration_and_all_value_forms_forward(self):
        bf16_model = Qwen3_5ForCausalLM().to(torch.bfloat16)
        adapter = QwenRollingAdapter(bf16_model, HybridTokenizer(), BaseAdapterConfig('hybrid'))
        config = SyntheticCalibrationConfig(n_domain_tasks=12, n_flag_pairs=6, basis_steps=2, lex_steps=2)
        cal = calibrate_provider(adapter, config)
        spec = RouteSpec('D', uass_cap=0.12)
        basis = build_provider_shared_basis(adapter.geometry, adapter.config.zone2_layers, adapter.config.lex_layers,
                                            calibration=cal)
        units = {
            'lex': compile_unit(dict(unit_id='lex', claim_text='Set --mode=fast', value_form='verbatim_symbol',
                                     canonical_action=dict(domain='cli:mode', target_text='fast',
                                                           concept_views=['execution speed'])),
                                adapter.geometry, spec=spec, shared_basis=basis, tokenizer=adapter.tokenizer),
            'edge': compile_unit(dict(unit_id='edge', claim_text='If off prohibit open', value_form='causal_clause_graph',
                                      clauses=[dict(edge_role='IF', text='power off'),
                                               dict(edge_role='PROHIBIT', text='open cover')]),
                                 adapter.geometry, spec=spec, shared_basis=basis, tokenizer=adapter.tokenizer),
            'hedge': compile_unit(dict(unit_id='hedge', claim_text='Maybe try dark', value_form='persona_register'),
                                  adapter.geometry, spec=spec, shared_basis=basis, tokenizer=adapter.tokenizer),
        }
        res = adapter.generate_turn(
            self.header, self.turn, max_new_tokens=2, cache_key='bf16-s1',
            step_gate_fn=lambda *_, **__: {'lex': 0.8, 'edge': 0.7, 'hedge': 0.5},
            layer_delta_fn=lambda l, x, h_pre=None: compute_layer_delta_step(
                l, x, {'lex': 0.8, 'edge': 0.7, 'hedge': 0.5}, units, PrefixCursorState({}),
                spec=spec, shared_basis=basis, h_pre_lex=h_pre, active_queue=('lex', 'edge', 'hedge'),
                gate_params=cal.gate_params, hedged_uids=('hedge',))[0],
        )
        self.assertEqual(bf16_model.embed.weight.dtype, torch.bfloat16)
        self.assertIsInstance(res.text, str)

    def test_fidelity_detects_wash_corruption_against_an_independent_forward(self):
        def corrupt_first_full_rebuild(_model, _args, kwargs, output):
            if kwargs['input_ids'].shape[1] > prompt_tokens and not corrupted:
                output.past_key_values.layers[33].recurrent_states[0].add_(1)
                output.past_key_values.layers[35].keys.add_(2)
                corrupted.append(True)

        prompt_tokens = self.adapter.generate_turn(self.header, self.turn, max_new_tokens=1).prompt_tokens
        corrupted = []
        with self.model.register_forward_hook(corrupt_first_full_rebuild, with_kwargs=True):
            metrics = measure_wash_fidelity(self.adapter, self.header, self.turn, wash_tokens=2)
        self.assertAlmostEqual(metrics.deltanet_state_err['rec_linf_max'], 1.0, places=6)
        self.assertAlmostEqual(metrics.kv_err['linf_max'], 2.0, places=6)


class PhysicsAndMergeContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d1 = build_rolling_suites()[0]
        cls.eval_items = {item.item_id: item for session in cls.d1.sessions for item in session.eval_turns}
        cls.gauge_item = cls.d1.gauge_items[0]

    def setUp(self):
        self.directory = Path(mkdtemp(prefix='.rolling-merge-', dir=Path(__file__).resolve().parents[1]))
        self.addCleanup(_move_to_trash, self.directory)

    def write_compare_run(self, name, item_ids, *, answers=None, t4_answers=None, grade_passed=None):
        path = self.directory / name
        path.mkdir()
        arms = ('Bridge-D', 'Agent-T4-Full')
        stamp = dict(arms=list(arms), suites=['rolling_d1'], suite_source='builtin')
        answers, t4_answers = answers or {}, t4_answers or {}
        predictions = []
        for arm in arms:
            arm_dir = path / arm
            arm_dir.mkdir()
            rows = []
            for ident in item_ids:
                item = self.eval_items[ident]
                answer = (t4_answers if arm == 'Agent-T4-Full' else answers).get(
                    ident, item.first_action or '\n'.join(item.required))
                rows.append(dict(id=ident, arm=arm, dim=item.dim, slice_name=item.slice_name, pair_id=item.pair_id,
                                 suite_sha256=self.d1.suite_sha256, answer=answer, passed=True, config=stamp,
                                 injected_rolling_history_chars=0, byte_ledger=None,
                                 efficiency=dict(gate_fired_tokens=1, eot_wash_ms=0.0)))
            predictions.extend(rows)
            (arm_dir / 'predictions.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
        gauge_rows = [dict(id=self.gauge_item.item_id, arm=arm, suite_sha256=self.d1.suite_sha256,
                           answer='gauge answer', passed=True) for arm in arms]
        (path / 'gauge_predictions.json').write_text(json.dumps(dict(config=stamp, rows=gauge_rows)))
        if grade_passed is not None:
            verdicts = [dict(arm=row['arm'], id=row['id'], passed=grade_passed)
                        for row in (*predictions, *gauge_rows)]
            (path / 'graded_summary.json').write_text(json.dumps(dict(
                judge='deepseek-v4.1-flash', votes=3, verdicts=verdicts)))
        return path

    def run_compare_cli(self, args):
        stderr = StringIO()
        with patch('sys.argv', ['arena', 'compare', *map(str, args)]), redirect_stderr(stderr):
            try:
                main()
            except SystemExit as result:
                return result.code, stderr.getvalue()
        return 0, stderr.getvalue()

    def test_compare_uses_one_basis_for_complete_or_incomplete_grades(self):
        item = 'd1-00-18'
        base = self.write_compare_run('compare-base', (item,), answers={item: 'unknown'}, grade_passed=True)
        new = self.write_compare_run('compare-new', (item,), grade_passed=False)
        out = self.directory / 'compare.json'
        code, _ = self.run_compare_cli(['--base', base, '--new', new, '--out', out])
        self.assertEqual(code, 0)
        result = json.loads(out.read_text())
        self.assertEqual(result['scoring_basis'], 'graded')
        self.assertEqual(result['base']['Bridge-D']['overall']['correct'], 1)
        self.assertEqual(result['new']['Bridge-D']['overall']['correct'], 0)
        self.assertEqual(result['base']['Bridge-D']['by_dimension']['1']['accuracy'], 1.0)
        self.assertEqual(result['base']['Bridge-D']['strict_by_dimension']['1']['accuracy'], 1.0)
        grade_path = new / 'graded_summary.json'
        grade = json.loads(grade_path.read_text())
        grade_path.rename(new / 'complete-grade.saved')
        grade['verdicts'] = [v for v in grade['verdicts'] if (v['arm'], v['id']) != ('Bridge-D', item)]
        for partial_grade in (False, True):
            with self.subTest(partial_grade=partial_grade):
                if partial_grade:
                    grade_path.write_text(json.dumps(grade))
                code, _ = self.run_compare_cli(['--base', base, '--new', new, '--out', out])
                self.assertEqual(code, 0)
                result = json.loads(out.read_text())
                self.assertEqual(result['scoring_basis'], 'builtin')
                self.assertEqual(result['base']['Bridge-D']['overall']['correct'], 0)
                self.assertEqual(result['new']['Bridge-D']['overall']['correct'], 1)
        code, stderr = self.run_compare_cli(['--base', base, '--new', new, '--out', out, '--require-graded'])
        self.assertEqual(code, 1)
        self.assertIn('new', stderr)
        self.assertIn('(Bridge-D, d1-00-18)', stderr)

    def test_compare_input_errors_return_one(self):
        item = 'd1-00-18'
        base = self.write_compare_run('compare-base', (item,))
        new = self.write_compare_run('compare-new', (item,))
        source = base / 'Bridge-D' / 'predictions.jsonl'
        code, _ = self.run_compare_cli(['--base', base, '--new', new, '--out', source])
        self.assertEqual(code, 1)
        path = new / 'Bridge-D' / 'predictions.jsonl'
        row = json.loads(path.read_text())
        row['suite_sha256'] = 'different-suite'
        path.write_text(json.dumps(row) + '\n')
        code, stderr = self.run_compare_cli(['--base', base, '--new', new, '--out', self.directory / 'compare.json'])
        self.assertEqual(code, 1)
        self.assertIn('suite_sha256', stderr)
        self.assertIn('d1-00-18', stderr)
        code, stderr = self.run_compare_cli(['--base', 'run-dir', '--out', 'result.json'])
        self.assertEqual(code, 1)
        self.assertIn('参数错误', stderr)

    def test_compare_returns_two_when_bridge_slice_loses_two_items(self):
        item_ids = ('d1-00-18', 'd1-00-29')
        base = self.write_compare_run('compare-base', item_ids)
        new = self.write_compare_run('compare-new', item_ids,
                                     answers={ident: 'unknown' for ident in item_ids})
        out = self.directory / 'compare.json'
        code, _ = self.run_compare_cli(['--base', base, '--new', new, '--out', out])
        self.assertEqual(code, 2)
        result = json.loads(out.read_text())
        self.assertEqual(result['base']['Bridge-D']['slices']['omega_override']['correct'], 2)
        self.assertEqual(result['new']['Bridge-D']['slices']['omega_override']['correct'], 0)

    def test_compare_strict_score_flags_other_rule_value_in_natural_language(self):
        item = 'd1-00-18'
        base = self.write_compare_run('compare-base', (item,), answers={
            item: 'The extra setting is "(--ledger-format=compact)". Use --scheduler-profile balanced.'})
        new = self.write_compare_run('compare-new', (item,))
        out = self.directory / 'compare.json'
        code, _ = self.run_compare_cli(['--base', base, '--new', new, '--out', out])
        self.assertEqual(code, 0)
        result = json.loads(out.read_text())
        self.assertEqual(result['base']['Bridge-D']['overall']['correct'], 1)
        self.assertEqual(result['base']['Bridge-D']['strict_overall']['correct'], 0)
        self.assertEqual(result['base']['Bridge-D']['strict_slices']['omega_override']['correct'], 0)
        self.assertEqual(result['strict_flips'][0]['id'], item)
        self.assertEqual(result['strict_slice_deltas'][0]['correct_delta'], 1)
        row = json.loads((base / 'Bridge-D' / 'predictions.jsonl').read_text())
        summary = summarize_arena({'Bridge-D': [row]}, [])
        self.assertEqual(summary['d1_results_by_arm']['Bridge-D']['overall'], 1.0)
        self.assertEqual(summary['d1_results_by_arm']['Bridge-D']['strict_overall'], 0.0)
        self.assertEqual(summary['d1_results_by_arm']['Bridge-D']['strict_slices']['omega_override'], 0.0)

    def test_compare_same_card_returns_two_when_t4_prediction_changes(self):
        item = 'd1-00-18'
        base = self.write_compare_run('compare-base', (item,))
        new = self.write_compare_run('compare-new', (item,), t4_answers={item: 'changed T4 answer'})
        out = self.directory / 'compare.json'
        code, _ = self.run_compare_cli(['--base', base, '--new', new, '--out', out, '--same-card'])
        self.assertEqual(code, 2)
        result = json.loads(out.read_text())
        self.assertEqual(result['t4_fingerprint']['changed_ids'][0]['id'], item)

    def test_physics_cli_reports_hybrid_cache_errors_and_byte_growth(self):
        adapter = QwenRollingAdapter(Qwen3_5ForCausalLM(), HybridTokenizer(), BaseAdapterConfig('hybrid'))
        out = self.directory / 'physics'
        argv = ['arena', 'probe-physics', '--model-dir', 'hybrid', '--out-dir', str(out), '--wash-tokens', '2']
        adapter.model.generation_config.eos_token_id = list(range(256))
        with patch('sys.argv', argv), patch.object(QwenRollingAdapter, 'from_pretrained', return_value=adapter):
            main()
        receipt = json.loads((out / 'physics_probe.json').read_text())
        self.assertEqual(receipt['model_type'], 'qwen3_5_text')
        self.assertEqual(receipt['layer_types_summary'], {'linear_attention': 48, 'full_attention': 16})
        self.assertEqual(receipt['probe_layer'], 31)
        self.assertTrue(0 <= receipt['h1_closure_auroc'] <= 1)
        ledgers = receipt['h5_byte_ledgers_by_m']
        self.assertEqual(set(ledgers), {'50', '200', '500'})
        self.assertGreater(ledgers['500']['per_factory_slot_bytes'], ledgers['50']['per_factory_slot_bytes'])
        self.assertEqual(receipt['h6_silent_wash_ms'], 0.0)
        self.assertGreater(receipt['h6_active_wash_ms'], 0)
        self.assertEqual(receipt['h6_active_tokens'], 2)
        self.assertEqual(receipt['h6_deltanet_state_err'], dict.fromkeys(
            ('conv_l2_max', 'conv_linf_max', 'rec_l2_max', 'rec_linf_max', 'rec_l2_p99'), 0.0))
        self.assertEqual(receipt['h6_kv_err'], dict(l2_max=0.0, linf_max=0.0))
        self.assertEqual(receipt['vram_peak_gib'], 0.0)

    def test_physics_rejects_bad_budget_and_d2_material(self):
        adapter = QwenRollingAdapter(Qwen3_5ForCausalLM(), HybridTokenizer(), BaseAdapterConfig('hybrid'))
        with self.assertRaisesRegex(ValueError, 'positive'):
            probe_physics(adapter, wash_tokens=0)
        _, d2 = build_rolling_suites()
        with patch('rolling.agent_arena._HEADER', FixedHeader(d2.sessions[0].eval_turns[0].prompt, '{}', '')), \
             self.assertRaisesRegex(RuntimeError, 'Dimension 2'):
            probe_physics(adapter, wash_tokens=1, pool_sizes=(1,))

    def write_shard(self, name, arms, *, digest='', header='header', model='model', suite='suite',
                    changed_gauge=False, graded=False):
        path = self.directory / name
        path.mkdir()
        stamp = dict(arms=list(arms), suites=['rolling_d1'], sources={'model_dir': model},
                     provider_cal_sha256=digest, header_sha256=header)
        common = dict(dim=1, suite_sha256=suite, answer='accept', passed=True, pair_id='',
                      slice_name='early_convention', injected_rolling_history_chars=0,
                      byte_ledger=None, efficiency=dict(gate_fired_tokens=0, eot_wash_ms=0.0), config=stamp)
        probes = [dict(common, arm=arm, id=f'gauge-{i}', answer='different' if changed_gauge and i == 0 else 'accept')
                  for arm in ('Agent-T4-Full', *(a for a in arms if a in (*BRIDGE_ARMS, 'Arm-4c', 'Base-SingleTurn')))
                  for i in range(10)]
        rows = {arm: [dict(common, arm=arm, id='scored')] for arm in arms}
        for arm, predictions in rows.items():
            (path / arm).mkdir()
            (path / arm / 'predictions.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in predictions))
        (path / 'gauge_predictions.json').write_text(json.dumps(dict(config=stamp, rows=probes)))
        summary = summarize_arena(rows, probes, provider_cal_sha256=digest)
        (path / 'arena_summary.json').write_text(json.dumps(summary))
        if graded:
            queue = [row for predictions in rows.values() for row in predictions] + probes
            verdicts = [dict(arm=row['arm'], id=row['id'], passed=row['id'] != 'scored') for row in queue]
            for row, vote in zip(queue, verdicts, strict=True):
                row['passed'] = vote['passed']
            summary = summarize_arena(rows, probes, provider_cal_sha256=digest)
            grading = dict(summary, verdicts=verdicts, judge='deepseek-v4.1-flash', votes=3,
                           calibration=[dict(id='positive', matched=True)], calibration_passed=True)
            (path / 'graded_summary.json').write_text(json.dumps(grading))
        return path

    def test_cli_merges_baseline_and_calibrated_shards_and_separates_yardstick(self):
        baseline = self.write_shard('wave-a', ('Agent-T4-Full', 'Base-SingleTurn'), graded=True)
        bridge = self.write_shard('wave-b', ('Bridge-D', 'Arm-4c'), digest='calibrated', graded=True)
        out = self.directory / 'merged'
        with patch('sys.argv', ['arena', 'merge-shards', '--shard-dirs', str(baseline), str(bridge),
                               '--out-dir', str(out), '--require-graded']):
            main()
        raw = json.loads((out / 'merged_arena_summary.json').read_text())
        audit = json.loads((out / 'shard_consistency_audit.json').read_text())
        scored = json.loads((out / 'merged_graded_summary.json').read_text())
        self.assertEqual(audit['t4_gauge_exact_match_rate'], 1.0)
        self.assertEqual(audit['provider_cal_sha256'], 'calibrated')
        self.assertEqual(set(audit['arms_merged']), {'Agent-T4-Full', 'Base-SingleTurn', 'Bridge-D', 'Arm-4c'})
        self.assertEqual(audit['zero_history_injection_audit']['Bridge-D']['injected_rolling_history_chars'], 0)
        self.assertIn('Arm-4c', audit['text_yardsticks_separate'])
        self.assertNotIn('Arm-4c', raw['d1_results_by_arm'])
        self.assertEqual(raw['d1_results_by_arm']['Bridge-D']['overall'], 1.0)
        self.assertEqual(scored['d1_results_by_arm']['Bridge-D']['overall'], 0.0)

    def test_disagreement_blocks_merge_before_writing_outputs(self):
        reference = self.write_shard('first', ('Bridge-D',), digest='calibrated')
        out = self.directory / 'merged'
        for name, arms, options, error in (
            ('head', ('Agent-Full',), dict(header='other'), 'header_sha256'),
            ('model', ('Agent-Full',), dict(model='other'), 'model_dir'),
            ('suite', ('Agent-Full',), dict(suite='other'), 'suite_sha256'),
            ('digest', ('Bridge-B',), dict(digest='other'), 'provider_cal_sha256'),
            ('overlap', ('Bridge-D',), {}, 'overlapping'),
            ('gauge', ('Agent-Full',), dict(changed_gauge=True), 'exact_match_rate'),
        ):
            with self.subTest(name=name):
                shard = self.write_shard(name, arms, **options)
                with self.assertRaisesRegex(ValueError, error):
                    merge_shards((reference, shard), out)
        with self.assertRaisesRegex(ValueError, 'graded_summary.json'):
            merge_shards((reference,), out, require_graded=True)
        path = reference / 'Bridge-D' / 'predictions.jsonl'
        row = json.loads(path.read_text())
        row['injected_rolling_history_chars'] = 12
        path.write_text(json.dumps(row) + '\n')
        with self.assertRaisesRegex(RuntimeError, 'history was injected'):
            merge_shards((reference,), out)
        self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
