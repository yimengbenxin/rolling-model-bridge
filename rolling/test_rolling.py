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
from .state_engine import (RollingBridgeState, advance_contiguous_watermark, build_dual_track_view,
                           parse_canonical_action, step_update_batch)
from .value_routes import lexical_direction
from .hyper_bridge import (DualTrackBankView, HyperBridgeNet, ProviderHyperArtifact, SlotMeta, SlotRecord,
                           dequantize_layer_factors, encode_slot, entmax15, fenchel_young_entmax15_loss,
                           fenchel_young_sparsemax_loss, load_hyper_artifact, prepare_active_slots, route_and_act,
                           save_hyper_artifact, sparsemax, thin_qr_cap_operator)
from .context_stream import ContextSlotPool, ingest_context_turns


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

    def generate(self, input_ids, attention_mask=None, max_new_tokens=8, pad_token_id=0, **kwargs):
        eos = self.generation_config.eos_token_id
        stops = set(eos if isinstance(eos, (tuple, list)) else [eos])
        rows = []
        for idx in range(input_ids.shape[0]):
            seq = input_ids[idx][attention_mask[idx].bool()] if attention_mask is not None else input_ids[idx]
            gen, ended = [], False
            for _ in range(max_new_tokens):
                if ended:
                    gen.append(pad_token_id)
                    continue
                cur = torch.cat((seq, seq.new_tensor(gen))) if gen else seq
                tok = int(self.forward(cur.unsqueeze(0), use_cache=False).logits[0, -1].argmax())
                gen.append(tok)
                ended = tok in stops
            rows.append(torch.cat((input_ids[idx], input_ids.new_tensor(gen))))
        return torch.stack(rows)


def setUpModule():
    global _old_threads
    _old_threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_old_threads)


class HyperBridgeContract(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(96)
        self.net = HyperBridgeNet(64, 128, tap_layers=(0, 3), hook_layers=(18, 35),
                                  rank_shared=8, rank_slot=2, key_dim=8, d_model=16, read_heads=3)
        self.artifact = ProviderHyperArtifact(self.net)
        with torch.no_grad():
            for parameter in self.net.parameters():
                parameter.zero_()
            self.net.query_proj.weight[:8, :8] = torch.eye(8)
            self.net.read_input.weight[0, 8] = 1
            self.net.read_head.weight[:, 0] = 1
            self.net.override_head.bias.copy_(torch.tensor([10., -10.]))
            self.net.action_head.bias[0] = 10
        self.h = torch.ones(64)
        self.x = torch.ones(1, 1, 128)

    def slot(self, uid, *, state=10., **meta):
        info = dict(track='kb_omega', source_msg_id=uid, start_turn_id=0, end_turn_id=0)
        info.update(meta)
        vec = torch.zeros(64)
        vec[0] = state
        return SlotRecord(SlotMeta(uid, **info), torch.ones(4, 8), vec,
                          torch.ones(2, 8, 2, dtype=torch.int8), torch.ones(2, 8, 2, dtype=torch.int8),
                          torch.tensor(0.01), torch.tensor(0.01), torch.ones(2, 2))

    def state(self, slots, revises=None, ctx_pool=None):
        metas = [dict(unit_id=s.meta.slot_id, conflict_key=('service', 'port'), current='现行',
                      t_fact=s.meta.t_valid_from or '2026-12-06', t_ingest=s.meta.t_known or '2026-12-06',
                      valid_to=s.meta.t_valid_to, max_scope_weight=1., event_kind=s.meta.event_kind,
                      epistemic_state='confirmed', seq_order=s.meta.seq_order,
                      revises_ids=(revises or {}).get(s.meta.slot_id, ())) for s in slots]
        return RollingBridgeState('test', {}, tuple(metas), None,
            {'H': {s.meta.slot_id: SimpleNamespace(unit_id=s.meta.slot_id, hyper_slot=s) for s in slots}},
            None, (), (), 0., 0,
            omega_watermark_seq=max(s.meta.seq_order for s in slots), ctx_pool=ctx_pool)

    def test_simplex_fenchel_young_losses_correct_saturated_errors(self):
        for mapping, loss in ((sparsemax, fenchel_young_sparsemax_loss), (entmax15, fenchel_young_entmax15_loss)):
            z = torch.tensor([[10., -10.], [0.2, -0.1]], requires_grad=True)
            y = torch.tensor([[0., 1.], [0.25, 0.75]])
            p = mapping(z)
            loss(z, y).sum().backward()
            torch.testing.assert_close(z.grad, p.detach() - y, rtol=0, atol=0)
            torch.testing.assert_close(z.grad[0], torch.tensor([1., -1.]), rtol=0, atol=0)
            torch.testing.assert_close(mapping(z.T, dim=0).sum(0), torch.ones(2))
            torch.testing.assert_close(loss(z.detach() + 100, y), loss(z.detach(), y), atol=1e-5, rtol=1e-5)
        z = torch.tensor([2., 0.], requires_grad=True)
        entmax15(z)[1].backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_retracted_mass_goes_to_null_without_resurrection(self):
        epsilon = 1e-5
        with torch.no_grad():
            self.net.override_head.bias.copy_(2 * torch.tensor([epsilon, 1 - epsilon]).sqrt())
        old, retract = self.slot('old'), self.slot('retract', state=0., seq_order=1, event_kind='retract')
        view = DualTrackBankView((old, retract), {}, {}, {})
        _, _, audit = route_and_act(self.h, self.x, view, 'current_norm', self.artifact)
        self.assertAlmostEqual(audit.pi_weights['old'], epsilon, places=7)
        self.assertAlmostEqual(audit.p0_prime, 1 - epsilon, places=7)
        self.assertAlmostEqual(sum(audit.pi_weights.values()) + audit.p0_prime, 1.)

    def test_omega_expiry_and_permanent_tombstones_use_the_same_time_contract(self):
        base = self.slot('8080', canonical_value='8080')
        temp = self.slot('8443', state=0., seq_order=1, t_valid_from='2026-12-07',
                         t_known='2026-12-07', t_valid_to='2026-12-08', event_kind='temp_override')
        state = self.state((base, temp), {'8443': ('8080',)})
        for day, expected in (('2026-12-07', 0.), ('2026-12-08', 1.)):
            view = build_dual_track_view(state, valid_at=day, known_at='2026-12-09')
            self.assertEqual(view.omega_edge_map['8080', '8443'], not bool(expected))
            _, _, audit = route_and_act(self.h, self.x, view, 'current_norm', self.artifact)
            self.assertEqual(audit.pi_weights['8080'], expected)
        historical = build_dual_track_view(state, purpose='prior_norm', valid_at='2026-12-08')
        self.assertEqual(route_and_act(self.h, self.x, historical, 'prior_norm', self.artifact)[2].pi_weights['8080'], 1.)
        six = self.slot('6')
        nine = self.slot('9', state=0., seq_order=1, t_valid_from='2026-12-07', event_kind='replace')
        empty = self.slot('empty', state=0., seq_order=2, t_valid_from='2026-12-08', event_kind='retract')
        state = self.state((six, nine, empty), {'9': ('6',), 'empty': ('9',)})
        state = replace(state, compiled_by_route={'H': {k: v for k, v in state.compiled_by_route['H'].items() if k != '9'}})
        view = build_dual_track_view(state, valid_at='2026-12-09')
        self.assertTrue(view.omega_edge_map['6', 'empty'])
        self.assertFalse(view.omega_valid_map['6'])
        self.assertEqual(route_and_act(self.h, self.x, view, 'current_norm', self.artifact)[2].pi_weights['6'], 0.)
        self.assertEqual(advance_contiguous_watermark(398, (400,)), (398, (400,)))
        self.assertEqual(advance_contiguous_watermark(398, (400, 399)), (400, ()))
        with self.assertRaises(ValueError):
            advance_contiguous_watermark(-2, (0,))
        distractors = tuple(self.slot(f'd{i}', state=0., seq_order=i + 1) for i in range(20))
        orthogonal = torch.tensor([1., -1., 0., 0., 0., 0., 0., 0.]).expand(4, -1)
        distractors = tuple(replace(s, keys=orthogonal) for s in distractors)
        tombstone = self.slot('closed', state=0., seq_order=30, event_kind='retract')
        tombstone = replace(tombstone, keys=-tombstone.keys)
        view = DualTrackBankView((six, *distractors, tombstone), {}, {('6', 'closed'): True}, {}, 30)
        audit = route_and_act(self.h, self.x, view, 'current_norm', self.artifact)[2]
        self.assertNotIn('closed', audit.coarse_candidates)
        self.assertIn('closed', audit.omega_completed_ids)
        self.assertEqual(audit.pi_weights['6'], 0.)

    def test_multifact_carrier_and_intramessage_corrections_keep_their_provenance(self):
        old = self.slot('port-old', state=0., canonical_value='8080')
        new = self.slot('port-new', state=0., seq_order=1, t_valid_from='2026-12-07', event_kind='replace')
        ctx = self.slot('ctx', track='ctx_stream', claim_text='正式网关 8080；联系人小陈',
                        linked_atom_ids=('port-old', 'contact'))
        state = self.state((old, new), {'port-new': ('port-old',)}, ContextSlotPool(slots=[ctx]))
        queries = (('现端口和联系人', 'current_norm', '2026-12-08', False),
                   ('原端口和联系人', 'prior_norm', '2026-12-06', True),
                   ('改端口后联系人是否变化', 'current_norm', '2026-12-08', False))
        for query, purpose, day, old_valid in queries:
            view = build_dual_track_view(state, purpose=purpose, valid_at=day)
            self.assertEqual(view.omega_valid_map['port-old'], old_valid)
            _, _, audit = route_and_act(self.h, self.x, view, purpose, self.artifact)
            self.assertGreater(audit.pi_weights['ctx'], 0., query)
        first = self.slot('first', source_msg_id='same', proposition_root_key='port', char_span=(0, 8))
        corrected = self.slot('corrected', source_msg_id='same', proposition_root_key='port',
                              char_span=(9, 18), seq_order=1)
        duplicate = replace(first, meta=replace(first.meta, slot_id='duplicate'))
        view = DualTrackBankView((first, corrected, duplicate), {}, {}, {})
        audit = route_and_act(self.h, self.x, view, 'current_norm', self.artifact)[2]
        self.assertEqual(audit.selected_ids, ('first', 'corrected'))
        weak = self.slot('weak', scope_weight=0.01, confidence=0.01)
        strong = self.slot('strong', seq_order=1)
        view = DualTrackBankView((weak, strong), {}, {}, {})
        audit = route_and_act(self.h, self.x, view, 'current_norm', self.artifact)[2]
        self.assertGreater(audit.pi_weights['strong'], audit.pi_weights['weak'])

    def test_quantized_operator_and_multihead_mixture_respect_one_spectral_budget(self):
        for kind, target in (('per_layer', 'down_proj'), ('shared', 'down_proj'), ('shared', 'o_proj')):
            net = HyperBridgeNet(64, 128, tap_layers=(0, 3), hook_layers=(18, 35), rank_shared=8,
                                 rank_slot=2, key_dim=8, d_model=16, core_kind=kind, gamma=0.01, hook_module=target)
            artifact = ProviderHyperArtifact(net)
            record = encode_slot({i: torch.randn(17, 64) for i in net.tap_layers}, SlotMeta('s', 'kb_omega', 'm', 0, 1), artifact)
            view = DualTrackBankView((record,), {}, {}, {})
            inputs = {layer: torch.randn(2, 3, net.u.shape[-1]) for layer in net.hook_layers}
            deltas, _, audit = route_and_act(self.h, inputs, view, 'current_norm', artifact)
            self.assertLessEqual(sum(audit.head_weights), 1.000001)
            for pos, layer in enumerate(net.hook_layers):
                p, q, g = dequantize_layer_factors(record, layer, net.hook_layers)
                operator = net.v[pos] @ p @ torch.diag(g) @ q.T @ net.u[pos]
                self.assertLessEqual(float(torch.linalg.svdvals(operator.detach())[0]), net.gamma + 1e-7)
                self.assertTrue((deltas[layer].norm(dim=-1) <= net.gamma * inputs[layer].norm(dim=-1) + 1e-7).all())
        capped, sigma = thin_qr_cap_operator(net.u[0], net.v[0], p, q, torch.zeros_like(g), net.gamma)
        self.assertEqual(sigma, 0.)
        self.assertTrue(torch.isfinite(capped).all())
        one = torch.ones(1, 1, dtype=torch.bfloat16)
        capped, _ = thin_qr_cap_operator(one, one, one, one, one[0], 0.1)
        self.assertLessEqual(float(capped[0]), 0.1 + 1e-8)
        with torch.no_grad():
            self.net.gamma = 0.1
            self.net.u[:, 0, 0] = self.net.v[:, 0, 0] = 10.04
            self.net.core_head.bias.fill_(1.)
            self.net.gain_head.bias.fill_(1.)
            self.net.state_head.bias[0] = 10.
        record = encode_slot({i: torch.ones(4, 64) for i in self.net.tap_layers}, SlotMeta('s', 'kb_omega', 'm', 0, 1), self.artifact)
        x_bf16 = torch.zeros(1, 1, 128, dtype=torch.bfloat16)
        x_bf16[..., 0] = 1
        delta = route_and_act(self.h, x_bf16, DualTrackBankView((record,), {}, {}, {}), 'current_norm', self.artifact)[0]
        self.assertAlmostEqual(float(delta[..., 0].detach()), 0.1, places=7)
        self.assertLessEqual(float(delta.norm().detach()), 0.1 + 1e-7)

    def test_direct_observer_is_bit_identical_and_artifacts_bind_geometry(self):
        view = DualTrackBankView((self.slot('s'),), {}, {}, {})
        rng = torch.Generator().manual_seed(96)
        before = torch.get_rng_state().clone()
        off = route_and_act(self.h, self.x, view, 'current_norm', self.artifact, action_enabled=False)[0]
        on, action, _ = route_and_act(self.h, self.x, view, 'current_norm', self.artifact, rng,
                                      user_token_hiddens=torch.randn(4, 64, generator=rng))
        self.assertEqual(action.action, 'DIRECT')
        self.assertTrue(torch.equal(off, on))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        directory = Path(mkdtemp(prefix='.hyper-test-', dir=Path(__file__).resolve().parents[1]))
        self.addCleanup(_move_to_trash, directory)
        path = directory / 'hyper.pt'
        save_hyper_artifact(self.artifact, path)
        loaded = load_hyper_artifact(path)
        self.assertTrue(torch.equal(off, route_and_act(self.h, self.x, view, 'current_norm', loaded)[0]))
        with self.assertRaisesRegex(ValueError, 'geometry SHA'):
            loaded.validate_geometry(SimpleNamespace(hidden_size=32, intermediate_size=128), 36)
        for target in ('k_proj', 'v_proj'):
            with self.assertRaises(ValueError):
                HyperBridgeNet(64, 128, hook_module=target)
        with self.assertRaises(RuntimeError):
            SlotMeta('s', 'kb_omega', 'm', 0, 1, claim_text='major-hazards')
        with self.assertRaisesRegex(ValueError, 'hyper_artifact'):
            compile_unit({'unit_id': 's'}, None, spec=RouteSpec('H'))
        with self.assertRaisesRegex(ValueError, 'Target module'):
            compile_unit({'unit_id': 's', 'target_module': 'o_proj'}, None,
                         spec=RouteSpec('H', hyper_artifact=self.artifact))

    def test_complementary_d2l_reads_follow_post_omega_head_mass(self):
        aspects = ('kiln glaze cobalt clay wheel slip', 'loom linen reed warp weft shuttle',
                   'cello bow rosin strings bridge peg')
        slots = []
        for i, claim in enumerate((*aspects, *(['unrelated'] * 8))):
            # The long, early music slot loses both top-eight recalls. It also exercises legacy q8 loading.
            rec = self.slot(str(i), state=0., claim_text=claim + (' padding' * 160 if i == 2 else ''), seq_order=i)
            a = torch.zeros(2, 1, 128, dtype=torch.bfloat16)
            a[:, 0, i * 8:(i + 1) * 8] = 16.0
            b = torch.zeros(2, 1, 64, dtype=torch.bfloat16)
            b[:, 0, i * 4:(i + 1) * 4] = i + 1
            if i == 2:
                rec = replace(rec, keys=-rec.keys, d2l_a_q8=a.char(), d2l_b_q8=b.char(),
                              d2l_a_scale=torch.tensor(1.), d2l_b_scale=torch.tensor(1.))
            else:
                rec = replace(rec, d2l_a_bf16=a, d2l_b_bf16=b)
            slots.append(rec)
        with torch.no_grad():
            self.net.lex_weight.fill_(4.)
        balanced, narrow = (0.55, 0.29, 0.16), (0.55, 0.44, 0.01)
        for query, budget, validity, expected in (
            (' '.join(aspects), balanced, {}, {'0', '1', '2'}),
            (' '.join(aspects), narrow, {}, {'0', '1', '2'}),  # active-head blend keeps all 3 complementary heads above 0.22 * w_top
            (' '.join(aspects), balanced, {'1': False}, set()),  # remaining mass is below 0.5
            (aspects[0], balanced, {}, {'0'}), (aspects[0], balanced, {'0': False}, set()),
            (aspects[0] + ' absent1 absent2 absent3 absent4 absent5 unrelated', balanced, {}, {'0'}),
        ):
            with self.subTest(query=query, budget=budget, validity=validity), torch.no_grad():
                self.net.head_budget.bias.copy_(torch.tensor(budget).log())
                view = DualTrackBankView(tuple(slots), validity, {}, {})
                read = self.net.forward_read(self.h, view, query_text=query)
                delta_fn, active = prepare_active_slots(read, self.artifact, self.h.device)
                delta, _, audit = route_and_act(self.h, self.x, view, 'current_norm', self.artifact, read_state=read)
                self.assertEqual(set(active), expected)
                self.assertEqual(audit.selected_ids, active)
                target = torch.zeros_like(delta)
                if active:
                    w_top = audit.pi_weights[active[0]]
                    for rank_i, s in enumerate(active):
                        idx = int(s)
                        gain = 1.0 if rank_i == 0 else float((audit.pi_weights[s] / w_top) ** 0.5)
                        b_eff = float(idx + 1) * gain
                        target[..., idx * 4:(idx + 1) * 4] = 128.0 * b_eff
                torch.testing.assert_close(delta, target)
                if active:
                    torch.testing.assert_close(delta_fn(18, self.x), target)
        # Single-authority 0.22 * w_top cutoff drops sub-threshold slots without overriding mixture weights
        sub_read = dict(read, records=(slots[0], slots[1]),
                        head_weights=torch.tensor([1.0, 0.0, 0.0]),
                        pi=torch.tensor([[0.82, 0.15], [0.0, 0.0], [0.0, 0.0]]))
        self.assertEqual(prepare_active_slots(sub_read, self.artifact, self.h.device)[1], ('0',))
        # 2–4 term stemmed conversational multi-aspect query activates complementary slots without >=6 word gate
        s_a = replace(self.slot('sa', state=0., claim_text='Melanie went camping in the forest', seq_order=0),
                      d2l_a_bf16=torch.ones(2, 1, 128, dtype=torch.bfloat16),
                      d2l_b_bf16=torch.ones(2, 1, 64, dtype=torch.bfloat16))
        s_b = replace(self.slot('sb', state=0., claim_text='Caroline is researching adoption agencies', seq_order=1),
                      d2l_a_bf16=torch.ones(2, 1, 128, dtype=torch.bfloat16),
                      d2l_b_bf16=torch.ones(2, 1, 64, dtype=torch.bfloat16))
        with torch.no_grad():
            self.net.head_budget.bias.copy_(torch.tensor((0.52, 0.32, 0.16)).log())
            st_read = self.net.forward_read(self.h, DualTrackBankView((s_a, s_b), {}, {}, {}),
                                            query_text='Melanie camped and Caroline researched agency')
            _, st_active = prepare_active_slots(st_read, self.artifact, self.h.device)
            self.assertEqual(set(st_active), {'sa', 'sb'})

    def test_rmsnorm_hybrid_d2l_int8_and_full_hook_layers(self):
        from .hyper_bridge import attach_d2l_compiler
        # 1. Scale-invariant RMSNorm stability on tap_hiddens and h_probe
        taps1 = {0: torch.randn(4, 64), 3: torch.randn(4, 64)}
        taps1000 = {k: v * 1000.0 for k, v in taps1.items()}
        m = SlotMeta('rmsn', 'ctx_stream', 'm1', 1, 1, claim_text='Aisle K-07 holds sensors')
        e1, e2 = self.net.encode_chunk(taps1, m), self.net.encode_chunk(taps1000, m)
        torch.testing.assert_close(e1['keys'], e2['keys'], atol=1e-4, rtol=1e-4)
        # 2. D2L INT8 CPU slot encoding + single shared bias via public shared_bias_bank + NULL zero-delta
        a_f, b_f = torch.randn(2, 128).bfloat16(), torch.randn(2, 64).bfloat16()
        fs = {'layers.18.mlp.down_proj': (a_f, b_f), 'layers.35.mlp.down_proj': (8 * a_f, 8 * b_f)}
        bias_map = {l: (a_f.to(torch.bfloat16) * 0.5, b_f.to(torch.bfloat16) * 0.5) for l in (18, 35)}
        comp = SimpleNamespace(encode_unit=lambda text: (fs, {}), shared_bias_bank=lambda layers=None: bias_map)
        art = attach_d2l_compiler(self.artifact, comp)
        rec = encode_slot(taps1, m, art)
        self.assertIsNone(rec.d2l_a_bf16)
        self.assertIsNone(rec.d2l_b_bf16)
        for quantized, scale, source in ((rec.d2l_a_q8, rec.d2l_a_scale, a_f),
                                         (rec.d2l_b_q8, rec.d2l_b_scale, b_f)):
            self.assertEqual(quantized.dtype, torch.int8)
            stacked = torch.stack([source.float(), 8 * source.float()])
            torch.testing.assert_close(scale, stacked.abs().amax(-1, keepdim=True).div(127.0).clamp_min(1e-8))
            self.assertTrue(((quantized.float() * scale - stacked).abs() <= scale / 2 + 1e-6).all())
        read_hit = art.net.forward_read(self.h, DualTrackBankView((rec,), {}, {}, {}, -1), query_text='Aisle K-07')
        dfn, active = prepare_active_slots(read_hit, art, torch.device('cpu'))
        self.assertEqual(active, ('rmsn',))
        self.assertGreater(float(dfn(18, torch.ones(1, 2, 128)).abs().sum()), 0.0)
        d_via_route, _, _ = route_and_act(self.h, torch.ones(1, 2, 128), DualTrackBankView((rec,), {}, {}, {}, -1),
                                          'current_norm', art, layer_idx=18, query_text='Aisle K-07')
        self.assertGreater(float(d_via_route.abs().sum()), 0.0)
        read_empty = art.net.forward_read(self.h, DualTrackBankView((), {}, {}, {}, -1), query_text='Aisle K-07')
        self.assertEqual(prepare_active_slots(read_empty, art, torch.device('cpu')), (None, ()))
        # 2b. NULL-to-slot seq_order invariance (no position-0 shortcut bias)
        rec_hi = replace(rec, meta=replace(rec.meta, seq_order=500))
        z_lo = art.net.forward_read(self.h, DualTrackBankView((rec,), {}, {}, {}, -1), query_text='Aisle K-07')['z_read']
        z_hi = art.net.forward_read(self.h, DualTrackBankView((rec_hi,), {}, {}, {}, -1), query_text='Aisle K-07')['z_read']
        torch.testing.assert_close(z_lo, z_hi, atol=1e-5, rtol=1e-5)
        # 2c. Base-agnostic equivariant slot compilation + ModelGeometry extractor contracts
        from .hyper_bridge import attach_equivariant_extractor, equivariant_slot_delta
        with self.assertRaises(TypeError):
            attach_equivariant_extractor(self.artifact, 'not-callable')
        tmp_ad = QwenRollingAdapter(TinyQwen(), TinyTokenizer(), BaseAdapterConfig('cpu-test'))
        with self.assertRaises(ValueError):
            tmp_ad.geometry.make_equivariant_extractor(tmp_ad.model, tmp_ad.tokenizer, 99)
        ext = tmp_ad.geometry.make_equivariant_extractor(tmp_ad.model, tmp_ad.tokenizer, 35)
        with self.assertRaises(ValueError):
            ext('Aisle K-07', 0)
        with self.assertRaises(RuntimeError):
            ext('major-hazards', 4)
        art_eq = attach_equivariant_extractor(self.artifact, ext)
        rec_eq = encode_slot(taps1, m, art_eq)
        self.assertTrue(rec_eq.has_equivariant)
        self.assertGreater(rec_eq.private_bytes, 0)
        with self.assertRaises(ValueError):
            equivariant_slot_delta(self.net, 9, torch.ones(1, 128), p=torch.ones(8, 2), q=torch.ones(8, 2),
                                   g=torch.ones(2), v_lex=torch.ones(2, 64), v_ctx=torch.ones(2, 64),
                                   eq_q=torch.ones(2, 8, 2), eq_g_lex=torch.ones(2, 2), eq_g_ctx=torch.ones(2, 2),
                                   ar_keys=torch.ones(4, 128), ar_next=torch.ones(4, 64))
        # 3. Full hook_layers support on QwenRollingAdapter.generate_turn without breaking Zone-II calibration guard
        adapter = QwenRollingAdapter(TinyQwen(), TinyTokenizer(), BaseAdapterConfig('cpu-test'))
        seen_layers = set()
        seen_tokens = []
        def rec_delta(l, x):
            seen_layers.add(l)
            if l == 0:
                seen_tokens.append(x.shape[1])
            return x.new_zeros((*x.shape[:-1], adapter.geometry.hidden_size))
        run = partial(adapter.generate_turn, FixedHeader('sys', '{}', 'rules'), SingleTurnInput('hello', ''),
                      max_new_tokens=1, cache_key='session')
        run()
        self.assertGreater(run().cache_hit_tokens, 0)
        hooked = run(layer_delta_fn=rec_delta, needs_wash=False, hook_layers=(0, 17, 18, 35))
        self.assertEqual(seen_layers, {0, 17, 18, 35})
        self.assertEqual((hooked.cache_hit_tokens, seen_tokens), (0, [hooked.prompt_tokens]))
        with self.assertRaises(ValueError):
            list(adapter.iter_zone2_down_projs((0,)))
        with self.assertRaises(ValueError):
            adapter.generate_turn(FixedHeader('sys', '{}', 'rules'), SingleTurnInput('hello', ''),
                                  layer_delta_fn=rec_delta, needs_wash=False, max_new_tokens=1, hook_layers=(99,))

    def test_context_clean_recomputation_has_no_overlap_provenance_or_partial_chunk_hole(self):
        class OffsetTokenizer(TinyTokenizer):
            def __call__(self, text, **kwargs):
                return dict(input_ids=[1 + ord(c) % 254 for c in text],
                            offset_mapping=[(i, i + 1) for i in range(len(text))])

        adapter = QwenRollingAdapter(TinyQwen(), OffsetTokenizer(), BaseAdapterConfig('cpu-test'))
        pool, calls = ContextSlotPool(), []
        def encode(taps, meta):
            calls.append((taps, meta))
            return self.slot(meta.slot_id, track=meta.track, source_msg_id=meta.source_msg_id)
        turns = [dict(turn_id=1, msg_id='m', user_text='甲' * 260, assistant_text='')]
        with patch.object(adapter.model, 'forward', wraps=adapter.model.forward) as forward:
            _, near, receipt = ingest_context_turns(turns, adapter, pool, 0, encode, tap_layers=(0, 3))
        self.assertEqual((receipt.compiled_tokens, receipt.near_window_tokens, near), (260, 0, ()))
        self.assertEqual([len(taps[0]) for taps, _ in calls], [256, 4])
        self.assertEqual([m.char_span for _, m in calls], [(0, 256), (256, 260)])
        self.assertEqual(receipt.source_spans[-1][1], (('m:user_text', 1, 256, 260),))
        self.assertEqual([c.kwargs['input_ids'].shape[1] for c in forward.call_args_list], [256, 132])
        self.assertTrue(all(c.kwargs['past_key_values'] is None and not c.kwargs['use_cache'] for c in forward.call_args_list))
        expected = adapter.model(input_ids=forward.call_args_list[1].kwargs['input_ids'], output_hidden_states=True)
        torch.testing.assert_close(calls[1][0][3], expected.hidden_states[4][0, 128:])
        original = tuple(pool.slots)
        turns.append(dict(turn_id=2, msg_id='next', user_text='乙' * 20, assistant_text=''))
        _, near, receipt = ingest_context_turns(turns, adapter, pool, 16, encode, tap_layers=(0, 3))
        self.assertEqual((receipt.compiled_tokens, receipt.near_window_tokens), (4, 16))
        self.assertTrue(all(a is b for a, b in zip(original, pool.slots)))
        self.assertEqual(sum(len(t['token_ids']) for t in near), 16)
        _, near, receipt = ingest_context_turns(turns, adapter, pool, 0, encode, tap_layers=(0, 3))
        self.assertEqual((receipt.compiled_tokens, receipt.near_window_tokens), (16, 0))
        with self.assertRaises(RuntimeError):
            ingest_context_turns([dict(turns[0], dim_tag=2)], adapter, ContextSlotPool(), 0, encode)
        with self.assertRaises(RuntimeError):
            ingest_context_turns([dict(turns[0], user_text='major-hazards')], adapter, ContextSlotPool(), 0, encode)
        for budget, chunk in ((-1, 256), (0, 0)):
            with self.assertRaises(ValueError):
                ingest_context_turns([], adapter, ContextSlotPool(), budget, encode, chunk_tokens=chunk)

        turns = [dict(turn_id=i, timestamp=ts, **columns) for i, (ts, columns) in enumerate((
            (' session-1 ', dict(speaker_ref='Alice', content='First.')),
            ('session-1', dict(speaker_ref=' Alice ', content='Second.')),
            ('session-1', dict(speaker_ref='Bob', content='Third.')),
            ('session-2', dict(user_text='Question?', assistant_text='Answer.')),
            ('', dict(user_text='Follow-up?', assistant_text='Reply.')),
        ), 1)]
        _, _, receipt = ingest_context_turns(turns, adapter, ContextSlotPool(), 0, encode,
                                              chunk_tokens=60, tap_layers=(0, 3), message_aligned=True)
        self.assertEqual([[s[0] for s in spans] for _, spans in receipt.source_spans], [
            ['turn:1', 'turn:2'], ['turn:3'], ['turn:4:user_text'], ['turn:4:assistant_text'],
            ['turn:5:user_text'], ['turn:5:assistant_text'],
        ])

    def test_kb_compilation_keeps_one_slot_and_preserves_stage_one_record(self):
        event = _event(1, root_type='充分条件')
        event.tool_receipt['R']['cause'] = ' batch\n scheduler '
        seen_d, seen_h = [], []
        def compile_d(unit):
            seen_d.append(unit['unit_id'])
            return unit['unit_id']
        def compile_slot(unit):
            uid = unit['unit_id']
            seen_h.append(uid)
            return SimpleNamespace(unit_id=uid, hyper_slot=self.slot(uid, claim_text=unit['clean_rendered_text']))
        state = step_update(None, event, {'D': compile_d, 'H': compile_slot}, list)
        [slot] = build_dual_track_view(state).slots
        self.assertIn('Use scheduler profile slow. — batch scheduler', slot.meta.claim_text)
        root_id = f'{slot.meta.slot_id}:root'
        self.assertIn(root_id, state.library['records'])
        self.assertIn(root_id, state.library['roots'])
        mirror_lib = {'records': dict(state.library['records']), 'roots': dict(state.library['roots'])}
        mirror_lib['records'][root_id] = dict(mirror_lib['records'][root_id], assertion_id=root_id)
        seen_d.clear()
        seen_h.clear()
        state2 = step_update_batch(replace(state, library=mirror_lib, compiled_by_route={}), (),
                                   {'D': compile_d, 'H': compile_slot}, list)
        self.assertIn(root_id, {u['unit_id'] for u in state2.unit_metas})
        self.assertIn(root_id, seen_d)
        self.assertNotIn(root_id, seen_h)
        self.assertEqual(len(state2.compiled_by_route['H']), 1)
        self.assertIn(root_id, state2.library['records'])
        self.assertIn(root_id, state2.library['roots'])

    def test_kb_omega_lone_candidate_and_confirmed_competition(self):
        net = HyperBridgeNet(64, 128, tap_layers=(8, 17, 26), hook_layers=(18, 35), rank_shared=8, rank_slot=2)
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            net.override_head.bias.copy_(torch.tensor([10., -10.]))
            net.lex_weight.fill_(2.2)
        artifact = ProviderHyperArtifact(net)
        taps = {l: torch.ones(4, 64) for l in (8, 17, 26)}
        a_bf16 = torch.ones(2, 8, 128, dtype=torch.bfloat16) * 0.01
        b_bf16 = torch.ones(2, 8, 64, dtype=torch.bfloat16) * 0.01
        def make_d2l_slot(sid, seq, text, w, conf):
            meta = SlotMeta(sid, 'kb_omega', f'm:{sid}', seq, seq, (0, len(text)), seq,
                            claim_text=text, scope_weight=w, confidence=conf)
            base_rec = encode_slot(taps, meta, artifact)
            return replace(base_rec, d2l_a_bf16=a_bf16, d2l_b_bf16=b_bf16)
        cand_port = make_d2l_slot('cand_port', 0, 'internal API gateway binds to port 8443', 0.25, 0.5)
        cand_unk = make_d2l_slot('cand_unk', 0, 'internal API gateway binds to port 8443', 0.125, 0.5)
        conf_other = make_d2l_slot('conf_hex', 1, 'primary brand accent color is #0ea5e9', 1.0, 1.0)
        h_q = torch.ones(64)
        for lone_cand in (cand_port, cand_unk):
            lone_view = DualTrackBankView((lone_cand, conf_other), {lone_cand.meta.slot_id: True, 'conf_hex': True}, {}, {}, 1)
            lone_read = net.forward_read(h_q, lone_view, query_text='Which port is bound for the internal API gateway?')
            dfn, chosen = prepare_active_slots(lone_read, artifact, 'cpu')
            self.assertIsNotNone(dfn)
            self.assertEqual(chosen, (lone_cand.meta.slot_id,))
        conf_port = make_d2l_slot('conf_port', 2, 'internal API gateway binds to port 9443', 1.0, 1.0)
        comp_view = DualTrackBankView((cand_port, conf_port), {'cand_port': True, 'conf_port': True}, {}, {}, 2)
        comp_read = net.forward_read(h_q, comp_view, query_text='Which port is bound for the internal API gateway?')
        mix = (comp_read['head_weights'] @ comp_read['pi']).tolist()
        by_id = {r.meta.slot_id: w for r, w in zip(comp_read['records'], mix, strict=True)}
        self.assertGreater(by_id['conf_port'], 0.85)
        self.assertLess(by_id['cand_port'], 0.05)

    def test_router_worlds_supervise_discounted_kb_rules_and_confirmed_priority(self):
        from slot.data import CANDIDATE_MAX_WEIGHT
        from .hyper_train import build_router_action_episodes

        episodes = build_router_action_episodes(repeats=2)
        self.assertTrue(any(e.track == 'KB_OMEGA' and len(e.chunks) == 1 and e.support == (0,)
                            and e.confidence == .5 and max((w for _, w in e.scopes), default=1.) == CANDIDATE_MAX_WEIGHT
                            for e in episodes))
        contests = [e for e in episodes if e.slot_priors]
        self.assertEqual({e.support for e in contests}, {(0,), (1,)})
        for e in contests:
            winner, = e.support
            self.assertEqual((e.slot_priors[winner], e.slot_priors[1 - winner]), ((1., 1.), (.25, .5)))
            self.assertIn(e.truth, e.chunks[winner])

    def test_native_d2l_keeps_all_layers_additive_merge_and_one_shared_bias(self):
        adapter = QwenRollingAdapter(TinyQwen(), TinyTokenizer(), BaseAdapterConfig('cpu-test'))
        basis = build_provider_shared_basis(adapter.geometry, adapter.config.zone2_layers, adapter.config.lex_layers)
        a, b = torch.ones(1, 128), torch.ones(1, 64)
        factors = {f'layers.{i}.mlp.down_proj': (a, b) for i in range(36)}
        bias = {key: (a * 0.5, b) for key in factors}
        compiler = SimpleNamespace(encode_unit=lambda _: (factors, bias))
        spec = RouteSpec('D2L-Native', uass_cap=0.01)
        unit = compile_unit(dict(unit_id='a', claim_text='test norm', rendered_text='test norm'), adapter.geometry, compiler,
                            spec=spec, shared_basis=basis, tokenizer=adapter.tokenizer)
        for layer in range(36):
            delta = compute_layer_delta(layer, self.x, {'a': 1., 'b': 1.}, {'a': unit, 'b': unit},
                                        PrefixCursorState({}), shared_basis=basis, spec=spec)[0]
            torch.testing.assert_close(delta, torch.full((1, 1, 64), 320.))
        with self.assertRaisesRegex(ValueError, 'w18_compiler'):
            compile_unit(dict(unit_id='a', claim_text='test norm'), adapter.geometry, spec=spec, shared_basis=basis)

    def test_bridge_h_arena_uses_compiled_slots_and_rejects_geometry_mismatch(self):
        directory = Path(mkdtemp(prefix='.hyper-arena-', dir=Path(__file__).resolve().parents[1]))
        self.addCleanup(_move_to_trash, directory)
        path = directory / 'hyper.pt'
        net = HyperBridgeNet(**dict(self.net.init_kwargs, hook_layers=(0, 35)))
        net.load_state_dict(self.net.state_dict())
        save_hyper_artifact(ProviderHyperArtifact(net), path)
        config = ArenaRunConfig(('Bridge-H',), suites=('rolling_d1',), hyper_artifact_path=str(path), max_new_tokens=1)
        adapter = QwenRollingAdapter(TinyQwen(), TinyTokenizer(), BaseAdapterConfig('cpu-test'))
        with patch('rolling.agent_arena._calibrate_base', return_value=()), \
             patch('slot.d2l_run.extract_tap_hiddens', return_value=torch.zeros(2, 4, 64)):
            arena = RollingArena(config, adapter)
            suite = arena.suites[arena.d1_id]
            session = suite.sessions[0]
            session = replace(session, turns=session.turns[:15], eval_turns=session.eval_turns[:1])
            read = arena.hyper_artifact.net.forward_read
            with patch.object(arena.hyper_artifact.net, 'forward_read', wraps=read) as route, \
                 patch.object(QwenRollingAdapter, 'generate_turn', autospec=True,
                              side_effect=QwenRollingAdapter.generate_turn) as generate:
                rows = list(arena._session('Bridge-H', suite, session, {}))
        self.assertTrue(any(row['efficiency']['gate_fired_tokens'] for row in rows))
        self.assertTrue(any(c.args[1].slots and c.kwargs['query_text'] for c in route.call_args_list))
        self.assertTrue(any(c.kwargs.get('hook_layers') == (0, 35) for c in generate.call_args_list))
        self.assertTrue(all(row['injected_rolling_history_chars'] == 0 for row in rows))
        with self.assertRaisesRegex(ValueError, 'requires a loaded compiler'):
            RollingArena(replace(config, d2l_ckpt_path='local-head'), adapter)
        wrong = HyperBridgeNet(32, 128, tap_layers=(0,), hook_layers=(35,), rank_shared=8, key_dim=8, d_model=16)
        save_hyper_artifact(ProviderHyperArtifact(wrong), path)
        with self.assertRaisesRegex(ValueError, 'geometry SHA'):
            RollingArena(config, adapter)
        with self.assertRaisesRegex(ValueError, 'hyper_artifact_path'):
            replace(config, hyper_artifact_path=str(directory / 'missing.pt'))

    def test_attach_d2l_demux_fields_and_demux_coh_prepare_active_slots(self):
        from contextlib import ExitStack, contextmanager
        from slot import units as slot_units
        from .hyper_bridge import DemuxDeltaCallable, attach_d2l_compiler

        base_model = TinyQwen()
        coadapt_events = []

        class _DummyCoAdapt:
            @contextmanager
            def activate_for_model(self, model, *, active_mask=(True,)):
                coadapt_events.append(('enter', model, active_mask))
                try:
                    yield
                finally:
                    coadapt_events.append(('exit', model, active_mask))

        coadapt = _DummyCoAdapt()
        bias_bank = {18: (torch.ones(2, 128, dtype=torch.bfloat16), torch.ones(2, 64, dtype=torch.bfloat16)),
                     35: (torch.ones(2, 128, dtype=torch.bfloat16), torch.ones(2, 64, dtype=torch.bfloat16))}
        compiler = SimpleNamespace(
            base_model=base_model,
            merge_mode='demux_coh',
            demux_params={'alpha': torch.tensor(0.75), 'tau': 1.25},
            base_coadapt=coadapt,
            shared_bias_bank=lambda layers=None: {l: bias_bank[l] for l in (layers or bias_bank) if l in bias_bank},
        )
        art = attach_d2l_compiler(self.artifact, compiler)
        self.assertEqual(art.d2l_merge_mode, 'demux_coh')
        self.assertEqual(art.d2l_demux_params, {'alpha': 0.75, 'tau': 1.25})
        self.assertIs(art.d2l_base_coadapt, coadapt)
        # Runtime-only fields are not serialized into artifact checkpoints.
        directory = Path(mkdtemp(prefix='.hyper-demux-', dir=Path(__file__).resolve().parents[1]))
        self.addCleanup(_move_to_trash, directory)
        save_hyper_artifact(art, directory / 'art.pt')
        reloaded = load_hyper_artifact(directory / 'art.pt')
        self.assertEqual(reloaded.d2l_merge_mode, 'demux_coh')
        self.assertIsNone(reloaded.d2l_demux_params)
        self.assertIsNone(reloaded.d2l_base_coadapt)
        empty_art = attach_d2l_compiler(self.artifact, SimpleNamespace(demux_params={}))
        self.assertIsNone(empty_art.d2l_demux_params)
        self.assertIsNone(empty_art.d2l_base_coadapt)

        # Build rank-32 and multi-chunk rank-40 D2L slots and verify real-layer keys, single bias inclusion, and DemuxDeltaCallable.
        s0 = replace(self.slot('d0', claim_text='slot zero'),
                     d2l_a_bf16=torch.ones(2, 40, 128, dtype=torch.bfloat16),
                     d2l_b_bf16=torch.ones(2, 40, 64, dtype=torch.bfloat16))
        s1 = replace(self.slot('d1', claim_text='slot one', seq_order=1),
                     d2l_a_bf16=torch.full((2, 32, 128), 0.5, dtype=torch.bfloat16),
                     d2l_b_bf16=torch.full((2, 32, 64), 0.5, dtype=torch.bfloat16))
        read = dict(records=(s0, s1), head_weights=torch.tensor([0.6, 0.4, 0.0]),
                    pi=torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.0, 0.0]]))
        merge_calls, ctrl_inits, observe_calls, win_calls = [], [], [], []

        def fake_merge(unit_deltas, *, mode='sum', gamma_spec=1.05):
            merge_calls.append((unit_deltas, mode, gamma_spec))
            merged = {k: (torch.cat([u[0][k][0] for u in unit_deltas], dim=0),
                          torch.cat([u[0][k][1] for u in unit_deltas], dim=0))
                      for k in unit_deltas[0][0]}
            return merged, unit_deltas[0][1]

        class _FakeCtrl:
            def __init__(self, model, layer_ab, *, n_slots, params=None, layer_biases=None):
                ctrl_inits.append((model, sorted(layer_ab), n_slots, params, sorted(layer_biases or ())))
                self.layer_ab = layer_ab
            def set_prefill_window(self, is_final: bool):
                win_calls.append(bool(is_final))
            def observe_forward(self, stack, *, resp_start=None):
                observe_calls.append(('enter', resp_start))
                stack.callback(observe_calls.append, ('exit', resp_start))
            def eval_layer(self, layer: int, x_row: torch.Tensor):
                if layer not in self.layer_ab:
                    return None
                return x_row.new_full((x_row.shape[0], 64), float(layer))

        with patch.object(slot_units, 'merge_unit_deltas', side_effect=fake_merge), \
             patch.object(slot_units, 'DemuxSlotController', _FakeCtrl, create=True):
            dfn, active = prepare_active_slots(read, art, torch.device('cpu'))
        self.assertIsInstance(dfn, DemuxDeltaCallable)
        self.assertEqual(active, ('d0', 'd1'))
        unit_deltas, mode, gamma = merge_calls[0]
        self.assertEqual((mode, gamma), ('demux_coh', 1.05))
        self.assertEqual([sorted(u[0]) for u in unit_deltas],
                         [['layers.18.mlp.down_proj', 'layers.35.mlp.down_proj']] * 2)
        self.assertEqual([u[1] for u in unit_deltas], [{}, {}])
        self.assertEqual(ctrl_inits, [(base_model, [18, 35], 2, {'alpha': 0.75, 'tau': 1.25}, [18, 35])])

        dfn.set_prefill_window(False)
        dfn.set_prefill_window(True)
        self.assertEqual(win_calls, [False, True])
        with ExitStack() as stack:
            dfn.bind_forward(stack, enabled_fn=lambda: False, resp_start=3)
            self.assertEqual((coadapt_events, observe_calls), ([], []))
            z = dfn(18, torch.ones(1, 2, 128, dtype=torch.bfloat16))
            self.assertEqual((z.shape, z.dtype, float(z.abs().sum())), ((1, 2, 64), torch.bfloat16, 0.0))
        with ExitStack() as stack:
            dfn.bind_forward(stack, enabled_fn=None, resp_start=7)
            self.assertEqual(len(coadapt_events), 1)
            self.assertEqual(observe_calls, [('enter', 7)])
            y = dfn(18, torch.ones(1, 3, 128, dtype=torch.bfloat16))
            self.assertEqual((y.shape, y.dtype), ((1, 3, 64), torch.bfloat16))
            torch.testing.assert_close(y.float(), torch.full((1, 3, 64), 18.0))
            miss = dfn(9, torch.ones(1, 3, 128, dtype=torch.bfloat16))
            self.assertEqual(float(miss.abs().sum()), 0.0)
        self.assertEqual([e[0] for e in coadapt_events], ['enter', 'exit'])
        self.assertEqual(observe_calls, [('enter', 7), ('exit', 7)])

    def test_demux_coh_live_controller_integration(self):
        from slot import units as slot_units
        from .hyper_bridge import DemuxDeltaCallable, attach_d2l_compiler

        if 'demux_coh' not in slot_units.MERGE_MODES:
            self.skipTest('awaiting plan139-a merge')
        model = TinyQwen()
        model.model.embed_tokens = model.embed
        for layer in model.model.layers:
            layer.self_attn = nn.Module()
            layer.self_attn.o_proj = nn.Linear(64, 64, bias=False)
        adapter = QwenRollingAdapter(model, TinyTokenizer(), BaseAdapterConfig('cpu-test'))
        compiler = SimpleNamespace(base_model=model, merge_mode='demux_coh', demux_params=None, base_coadapt=None)
        art = attach_d2l_compiler(self.artifact, compiler)
        slot = replace(self.slot('live0', claim_text='live demux slot'),
                       d2l_a_bf16=torch.randn(2, 40, 128, dtype=torch.bfloat16) * 0.02,
                       d2l_b_bf16=torch.randn(2, 40, 64, dtype=torch.bfloat16) * 0.02)
        read = dict(records=(slot,), head_weights=torch.tensor([1.0, 0.0, 0.0]),
                    pi=torch.tensor([[1.0], [0.0], [0.0]]))
        dfn, active = prepare_active_slots(read, art, torch.device('cpu'))
        self.assertIsInstance(dfn, DemuxDeltaCallable)
        self.assertEqual(active, ('live0',))
        hdr, turn = FixedHeader('sys', '{}', 'rules'), SingleTurnInput('recall live demux slot', '')
        adapter.generate_turn(hdr, turn, layer_delta_fn=dfn, needs_wash=True, max_new_tokens=2,
                              hook_layers=self.net.hook_layers)
        inp = adapter.tokenizer.encode('recall live demux slot ok', return_tensors='pt')
        adapter.forward_with_deltas(inp, dfn, target_layers=self.net.hook_layers, enable_grad=False, resp_start=2)
        stage_win = []
        orig_sw = dfn.set_prefill_window
        dfn.set_prefill_window = lambda flag: (stage_win.append(bool(flag)), orig_sw(flag))[1]
        adapter.cached_forward(inp, chunk=2, stages=((2, {}, ('s0',)),), delta=dfn)
        self.assertIs(stage_win[0], False)
        self.assertEqual(stage_win[-2:], [True, True])
        watched = [model.embed, *(m for l in model.model.layers for m in (
            l, l.self_attn.o_proj, l.mlp.up_proj, l.mlp.down_proj))]
        self.assertEqual(sum(len(m._forward_hooks) for m in watched), 0)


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
        short_turn = SingleTurnInput('Give', '')
        long_turn = SingleTurnInput('Give an action Give an action Give an action', 'observed state')
        batch_out = self.adapter.generate_batch(self.header, [short_turn, long_turn, self.turn],
                                                max_new_tokens=4, batch_size=2)
        expected = [self.adapter.generate_turn(self.header, t, needs_wash=False, max_new_tokens=4).text
                    for t in (short_turn, long_turn, self.turn)]
        self.assertEqual(batch_out, expected)
        self.assertEqual(self.adapter.generate_batch(self.header, (), max_new_tokens=4), [])
        with self.assertRaises(ValueError):
            self.adapter.generate_batch(self.header, [self.turn], max_new_tokens=0)
        with self.assertRaises(ValueError):
            self.adapter.generate_batch(self.header, [self.turn], batch_size=0)
        self.adapter.model.lm_head.weight.requires_grad_(True)
        try:
            with self.assertRaises(RuntimeError):
                self.adapter.generate_batch(self.header, [self.turn], max_new_tokens=2)
        finally:
            self.adapter.model.lm_head.weight.requires_grad_(False)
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
        sample_obj = SimpleNamespace(cls=TinyLayer, dev=torch.device('meta'),
                                     layers=[SimpleNamespace(k=torch.ones(2, 3), d={'v': (torch.zeros(1),)})])
        offloaded = adapter._cp(sample_obj, 'cpu')
        self.assertIs(offloaded.cls, TinyLayer)
        self.assertEqual(offloaded.dev, torch.device('cpu'))
        self.assertEqual(offloaded.layers[0].k.device.type, 'cpu')
        sample_obj.layers[0].k.add_(5.0)
        self.assertEqual(float(offloaded.layers[0].k.max()), 1.0)
        for store in (adapter._header_caches, adapter._session_caches):
            for _ids, cached_pkv in store.values():
                for tensor in cached_pkv:
                    self.assertEqual(tensor.device.type, 'cpu')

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

    def test_demux_exitstack_zero_residual_hooks_wash_isolation_and_chunked_prefill(self):
        from contextlib import contextmanager
        from .hyper_bridge import DemuxDeltaCallable

        class CausalDemuxQwen(TinyQwen):
            def __init__(self):
                super().__init__()
                self.model.embed_tokens = self.embed
                for layer in self.model.layers:
                    layer.self_attn = nn.Module()
                    layer.self_attn.o_proj = nn.Linear(64, 64, bias=False)

            def forward(self, input_ids, past_key_values=None, use_cache=False, output_hidden_states=False):
                x = self.model.embed_tokens(input_ids)
                states, next_pkv = [x], []
                for idx, layer in enumerate(self.model.layers):
                    prev = past_key_values[idx] if past_key_values is not None else torch.zeros(1, 1, 64)
                    csum = x.cumsum(dim=1) + prev
                    x = x + layer.self_attn.o_proj(csum) * 0.05
                    x = layer(x)
                    next_pkv.append(csum[:, -1:].detach())
                    states.append(x)
                return SimpleNamespace(logits=self.lm_head(self.model.norm(x)),
                                       hidden_states=tuple(states), past_key_values=tuple(next_pkv))

        torch.manual_seed(139)
        model = CausalDemuxQwen()
        adapter = QwenRollingAdapter(model, TinyTokenizer(), BaseAdapterConfig('cpu-test'))
        watched = [model.model.embed_tokens, *(m for l in model.model.layers for m in (
            l, l.self_attn.o_proj, l.mlp.up_proj, l.mlp.down_proj))]
        hook_count = lambda: sum(len(m._forward_hooks) for m in watched)

        class _DummyCoAdapt:
            def __init__(self):
                self.active_calls = 0

            @contextmanager
            def activate_for_model(self, base_model, *, active_mask=(True,)):
                self.active_calls += 1
                handles = []
                for layer in base_model.model.layers[19:36]:
                    for mod in (layer.self_attn.o_proj, layer.mlp.up_proj, layer.mlp.down_proj):
                        handles.append(mod.register_forward_hook(lambda _m, _a, o: o))
                try:
                    yield
                finally:
                    for h in handles:
                        h.remove()

        class _DummyDemuxCtrl:
            def __init__(self):
                self.prefill_final = True
                self.window_calls = []
                self.seen_resp_starts = []
                self.non_final_norms = []
                self.final_norms = []

            def set_prefill_window(self, is_final: bool):
                self.prefill_final = bool(is_final)
                self.window_calls.append(self.prefill_final)

            def observe_forward(self, stack, *, resp_start=None):
                self.seen_resp_starts.append(resp_start)
                stack.enter_context(model.model.embed_tokens.register_forward_hook(lambda _m, _a, o: o))

            def eval_layer(self, layer: int, x_row: torch.Tensor):
                out = x_row.new_zeros((x_row.shape[0], 64))
                if not self.prefill_final:
                    self.non_final_norms.append(float(out.abs().sum()))
                    return out
                if layer in (18, 35):
                    out[-1:, :] = 0.8 if layer == 18 else 1.2
                self.final_norms.append(float(out.abs().sum()))
                return out

        coadapt, ctrl = _DummyCoAdapt(), _DummyDemuxCtrl()
        demux_delta = DemuxDeltaCallable(ctrl, base_model=model, base_coadapt=coadapt, hidden_size=64)
        long_turn = SingleTurnInput('alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu', '')

        # 1. generate_turn (with wash=True): hooks active on bridged steps, zero hooks during wash & after exit.
        fwd_hooks = []
        orig_forward = model.forward
        def spy_forward(input_ids, **kw):
            fwd_hooks.append((int(input_ids.shape[1]), hook_count()))
            return orig_forward(input_ids, **kw)

        with patch.object(model, 'forward', side_effect=spy_forward):
            res_wash = adapter.generate_turn(self.header, long_turn, layer_delta_fn=demux_delta, needs_wash=True,
                                             max_new_tokens=3, hook_layers=(18, 35))
        self.assertGreater(res_wash.eot_wash_ms, 0.0)
        self.assertGreater(coadapt.active_calls, 0)
        self.assertEqual(hook_count(), 0)
        # Bridged prefill/decode steps had embed_tokens + coadapt(17*3) + down_proj(2) + pre_lex(1) hooks; wash had 0.
        self.assertTrue(all(cnt > 0 for _, cnt in fwd_hooks[:-1]))
        self.assertEqual(fwd_hooks[-1], (res_wash.prompt_tokens + len(res_wash.token_ids), 0))

        # 2. forward_with_deltas propagates resp_start and leaves zero residual hooks.
        inp = adapter.tokenizer.encode('alpha beta gamma delta epsilon zeta eta', return_tensors='pt')
        with torch.no_grad():
            base_logits = model(input_ids=inp, use_cache=False).logits
        ctrl.seen_resp_starts.clear()
        brg_logits = adapter.forward_with_deltas(inp, demux_delta, target_layers=(18, 35),
                                                 enable_grad=False, resp_start=5)
        self.assertEqual(ctrl.seen_resp_starts, [5])
        self.assertFalse(torch.allclose(base_logits, brg_logits))
        self.assertEqual(hook_count(), 0)

        # 3. Chunked prefill masks non-final chunks to exact zero delta and matches single-chunk prefill + decode.
        single = adapter.generate_turn(self.header, long_turn, layer_delta_fn=demux_delta, needs_wash=False,
                                       max_new_tokens=3, prefill_chunk_size=8192, hook_layers=(18, 35))
        ctrl.window_calls.clear()
        ctrl.non_final_norms.clear()
        ctrl.final_norms.clear()
        chunked = adapter.generate_turn(self.header, long_turn, layer_delta_fn=demux_delta, needs_wash=False,
                                        max_new_tokens=3, prefill_chunk_size=4, hook_layers=(18, 35))
        self.assertIn(False, ctrl.window_calls)
        self.assertTrue(ctrl.non_final_norms and all(n == 0.0 for n in ctrl.non_final_norms))
        self.assertTrue(ctrl.final_norms and any(n > 0.0 for n in ctrl.final_norms))
        self.assertTrue(ctrl.prefill_final)
        self.assertEqual(chunked.token_ids, single.token_ids)
        self.assertEqual(hook_count(), 0)

        # 4. Exception mid-chunk still pops all ExitStack hooks and restores set_prefill_window(True).
        with patch.object(model, 'forward', side_effect=RuntimeError('boom')):
            with self.assertRaisesRegex(RuntimeError, 'boom'):
                adapter.generate_turn(self.header, long_turn, layer_delta_fn=demux_delta, needs_wash=False,
                                      max_new_tokens=1, prefill_chunk_size=4, hook_layers=(18, 35))
        self.assertTrue(ctrl.prefill_final)
        self.assertEqual(hook_count(), 0)


def _event(number, value='slow', root_type='都不是', verified=True):
    scope = dict(type='使用企业', value='A', w=0.8)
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
        self.assertEqual(set(active['scopes']), {'操作:painting', '使用企业:south'})
        self.assertEqual(active['conflict_key'][:2], ('当轮任务', 'palette color'))
        self.assertEqual(parse_canonical_action(active).target_text, 'green')
        self.assertEqual(active['concept_views'], ['palette'])
        self.assertEqual(active['entity_cue'], 'south')

    def test_structurer_bisects_truncated_json_flags_unresolved_provenance_and_blocks_fact_lexical(self):
        from dsh_bridge.nl_structurer import structure_completed_turns

        turns = [
            {'turn_id': 1, 'msg_id': 'm1', 'speaker_ref': 'Melanie', 'timestamp': '2023-05-08T13:56+00:00',
             'user_text': 'I painted a lovely sunrise over the lake yesterday.', 'assistant_text': '', 'tool_outcomes': []},
            {'turn_id': 2, 'msg_id': 'm2', 'speaker_ref': 'Melanie', 'timestamp': '2023-05-08T13:57+00:00',
             'user_text': 'Okay thanks!', 'assistant_text': '', 'tool_outcomes': []},
            {'turn_id': 3, 'msg_id': 'm3', 'speaker_ref': 'Marie', 'timestamp': '2023-05-08T13:58+00:00',
             'user_text': 'Marie Curie was born in Warsaw.', 'assistant_text': '', 'tool_outcomes': []},
            {'turn_id': 4, 'msg_id': 'm4', 'speaker_ref': 'Dev', 'timestamp': '',
             'user_text': 'Set --brand-accent: #2563eb and remember yesterday note.', 'assistant_text': '', 'tool_outcomes': []},
        ]
        win_calls: list[int] = []

        def fake_gen(_hdr, inp):
            payload = json.loads(inp.user_text[inp.user_text.find('{'):])
            if 'turns' in payload:
                win_calls.append(len(payload['turns']))
                if len(payload['turns']) > 2:
                    # Simulate 4096-token truncation mid-window: must recursively bisect, never silently drop tail turns.
                    return '{"items":[{"turn_id":1,"assertion":"Melanie painted yesterday"},{"assertion":"trunc'
                out_items, empty_ids = [], []
                for entry in payload['turns']:
                    tid = entry['turn_id']
                    if tid == 1:
                        out_items.append({
                            'turn_id': 1, 'assertion': 'Melanie created a sunrise artwork yesterday',
                            'conflict_key': 'fact:melanie_artwork', 'canonical_value': 'sunrise artwork yesterday',
                            'subject_id': 'Melanie', 'causal_kind': 'stated_event', 'epistemic_state': 'confirmed',
                        })
                    elif tid == 2:
                        empty_ids.append(2)
                    elif tid == 3:
                        out_items.append({
                            'turn_id': 3, 'assertion': 'Marie Curie was born in Warsaw',
                            'conflict_key': 'fact:birthplace', 'canonical_value': 'Warsaw',
                            'subject_id': 'Marie Curie', 'value_form': 'verbatim_symbol', 'epistemic_state': 'confirmed',
                            'R': {'type': '充分条件', 'forward': True, 'backward': False,
                                  'cause': 'biographical record', 'conclusion': 'Warsaw'},
                        })
                    elif tid == 4:
                        out_items.append({
                            'turn_id': 4, 'assertion': '--brand-accent: #2563eb',
                            'conflict_key': 'css_var:--brand-accent', 'canonical_value': '#2563eb',
                            'subject_id': 'pub-locomo-conv-26', 'entity_cue': 'pub-locomo-conv-26',
                            'value_form': 'verbatim_symbol', 'epistemic_state': 'confirmed',
                            'R': {'type': '充分条件', 'forward': True, 'backward': False,
                                  'cause': 'theme spec', 'conclusion': '#2563eb'},
                        })
                        # Unresolved provenance: matches no turn_id, source_clause, or text in window.
                        out_items.append({
                            'assertion': 'Unattributed phantom claim', 'conflict_key': 'fact:phantom',
                            'canonical_value': 'phantom_xyz', 'epistemic_state': 'confirmed',
                            'R': {'type': '充分条件', 'forward': True, 'backward': False,
                                  'cause': 'unknown', 'conclusion': 'phantom_xyz'},
                        })
                return json.dumps({'items': out_items, 'empty_turn_ids': empty_ids}, ensure_ascii=False)
            return json.dumps({'items': []}, ensure_ascii=False)

        ledger: list[dict] = []
        events, _ = structure_completed_turns(
            turns, workspace_id='pub-locomo-conv-26', generate_fn=fake_gen, span_ledger_out=ledger,
        )
        self.assertIn(4, win_calls)
        self.assertIn(2, win_calls)
        by_key = {e.tool_receipt['conflict_key']: e for e in events}
        self.assertEqual(set(by_key), {'fact:melanie_artwork', 'fact:birthplace', 'css_var:--brand-accent', 'fact:phantom'})
        # Paraphrased stated_event stays confirmed/verified with valid Stage-1 R and anchored relative date.
        art = by_key['fact:melanie_artwork']
        self.assertEqual(art.epistemic_state, 'confirmed')
        self.assertTrue(art.tool_receipt['verified'])
        self.assertEqual(art.structured_payload['causal_kind'], 'stated_event')
        self.assertEqual(art.tool_receipt['R']['type'], '充分条件')
        self.assertIn('2023-05-07', art.tool_receipt['assertion'])
        self.assertTrue(art.structured_payload['calendar_ts_known'])
        # Open-domain fact:* never enters lexical channel; css_var:* retains verbatim_symbol.
        birth = by_key['fact:birthplace']
        self.assertEqual(birth.value_form, 'causal_clause_graph')
        self.assertEqual(birth.structured_payload['canonical_action']['target_text'], '')
        css = by_key['css_var:--brand-accent']
        self.assertEqual(css.value_form, 'verbatim_symbol')
        self.assertEqual(css.structured_payload['canonical_action']['target_text'], '#2563eb')
        self.assertEqual(css.subject_id, '当轮任务')
        self.assertNotIn('pub-locomo', css.structured_payload['entity_cue'])
        self.assertFalse(css.structured_payload['calendar_ts_known'])
        # Unresolved provenance must not fall back to window[-1] ('m4').
        phantom = by_key['fact:phantom']
        self.assertEqual(phantom.structured_payload['provenance_status'], 'unresolved')
        self.assertEqual(phantom.tool_receipt['provenance_status'], 'unresolved')
        self.assertEqual(phantom.epistemic_state, 'candidate')
        self.assertEqual(phantom.source_msg_id, '')
        self.assertFalse(phantom.tool_receipt['verified'])
        # SpanLedger covers every turn with explicit status.
        self.assertEqual({row['turn_id']: row['status'] for row in ledger},
                         {1: 'covered', 2: 'empty_verified', 3: 'covered', 4: 'covered'})

        # Long single-turn block (>300 chars) with truncated salvaged JSON bisects once so tail fact survives.
        long_text = ('Head record alpha = 101. ' + 'padding sentence. ' * 16 + '\n'
                     + 'Tail record beta = 202. ' + 'trailing sentence. ' * 12)
        long_calls = 0

        def long_gen(_hdr, inp):
            nonlocal long_calls
            long_calls += 1
            text = json.loads(inp.user_text[inp.user_text.find('{'):])['user_text']
            if 'alpha = 101' in text and 'beta = 202' in text:
                return ('{"items":[{"assertion":"alpha = 101","conflict_key":"fact:alpha","canonical_value":"101",'
                        '"R":{"type":"充分条件","forward":true,"backward":false,"cause":"log","conclusion":"101"}},'
                        '{"assertion":"beta trunc')
            items = []
            if 'alpha = 101' in text:
                items.append({'assertion': 'alpha = 101', 'conflict_key': 'fact:alpha', 'canonical_value': '101',
                              'R': {'type': '充分条件', 'forward': True, 'backward': False, 'cause': 's', 'conclusion': '101'}})
            if 'beta = 202' in text:
                items.append({'assertion': 'beta = 202', 'conflict_key': 'fact:beta', 'canonical_value': '202',
                              'R': {'type': '充分条件', 'forward': True, 'backward': False, 'cause': 's', 'conclusion': '202'}})
            return json.dumps({'items': items}, ensure_ascii=False)

        long_events, _ = structure_completed_turns(
            [{'turn_id': 9, 'msg_id': 'm9', 'timestamp': '2026-12-01', 'user_text': long_text,
              'assistant_text': '', 'tool_outcomes': []}],
            workspace_id='ws-long', generate_fn=long_gen,
        )
        self.assertEqual(long_calls, 3)
        self.assertEqual({e.tool_receipt['conflict_key'] for e in long_events}, {'fact:alpha', 'fact:beta'})

        # Multi-turn micro-windowing caps at <= 8 turns and records fallback_degraded on unparseable single turns.
        nine_turns = [{'turn_id': i, 'msg_id': f'n{i}', 'timestamp': '2026-12-01', 'user_text': f'Note {i}.',
                       'assistant_text': '', 'tool_outcomes': []} for i in range(1, 10)]
        nine_sizes, deg_ledger = [], []
        structure_completed_turns(
            nine_turns, workspace_id='ws-cap',
            generate_fn=lambda _h, inp: (
                nine_sizes.append(len(json.loads(inp.user_text[inp.user_text.find('{'):]).get('turns', [1])))
                or '{"items":[]}'
            ),
        )
        self.assertEqual(nine_sizes, [8, 1])
        structure_completed_turns(
            [nine_turns[0]], workspace_id='ws-deg', generate_fn=lambda *_: 'bad{{{', span_ledger_out=deg_ledger,
        )
        self.assertEqual(deg_ledger[0]['status'], 'fallback_degraded')

    def test_dual_atoms_sharing_event_id_and_partial_revision_with_clean_render(self):
        from dsh_bridge.nl_structurer import structure_completed_turns
        from .state_engine import render_clean_atom, step_update_batch

        turns_1 = [{
            'turn_id': 1, 'msg_id': 'msg-dual', 'event_id': 'evt-dual', 'timestamp': '2026-12-01',
            'user_text': '甲组工作上限 6 小时；乙组工作上限 9 小时。', 'assistant_text': '', 'tool_outcomes': [],
        }]

        def dual_gen(_hdr, inp):
            text = json.loads(inp.user_text[inp.user_text.find('{'):])['user_text']
            if '6 小时' in text:
                return json.dumps({'items': [
                    {'assertion': '甲组工作上限 6 小时', 'subject_id': '甲组', 'conflict_key': 'fact:hours',
                     'canonical_value': '6', 'event_kind': 'establish', 'epistemic_state': 'confirmed',
                     'R': {'type': '充分条件', 'forward': True, 'backward': False, 'cause': '排班规范', 'conclusion': '6 小时'}},
                    {'assertion': '乙组工作上限 9 小时', 'subject_id': '乙组', 'conflict_key': 'fact:hours',
                     'canonical_value': '9', 'event_kind': 'establish', 'epistemic_state': 'confirmed',
                     'R': {'type': '充分条件', 'forward': True, 'backward': False, 'cause': '排班规范', 'conclusion': '9 小时'}},
                ]}, ensure_ascii=False)
            return json.dumps({'items': [
                {'assertion': '乙组工作上限改为 12 小时', 'subject_id': '乙组', 'conflict_key': 'fact:hours',
                 'canonical_value': '12', 'event_kind': 'replace', 'revises_ids': ['evt-dual'],
                 'epistemic_state': 'confirmed',
                 'R': {'type': '充分条件', 'forward': True, 'backward': False, 'cause': '排班修订', 'conclusion': '12 小时'}},
            ]}, ensure_ascii=False)

        e1, _ = structure_completed_turns(turns_1, workspace_id='ws-dual', generate_fn=dual_gen)
        state = step_update_batch(None, e1, {}, list)
        self.assertEqual(len(state.unit_metas), 2)
        self.assertEqual(len({u['unit_id'] for u in state.unit_metas}), 2)
        self.assertEqual({(u['subject_id'], u['canonical_value']) for u in state.unit_metas if u['unit_id'] in state.exec_valid_ids},
                         {('甲组', '6'), ('乙组', '9')})
        # Replaying the exact same dual-atom message remains idempotent.
        replayed = step_update_batch(state, e1, {}, list)
        self.assertEqual(len(replayed.unit_metas), 2)
        # Revising only Atom B (sharing event_id / source_msg_id with Atom A) leaves Atom A valid.
        turns_2 = [{
            'turn_id': 2, 'msg_id': 'msg-dual-rev', 'event_id': 'evt-dual-rev', 'timestamp': '2026-12-02',
            'user_text': '乙组工作上限改为 12 小时。', 'assistant_text': '', 'tool_outcomes': [],
        }]
        e2, _ = structure_completed_turns(turns_2, workspace_id='ws-dual', generate_fn=dual_gen)
        state2 = step_update_batch(state, e2, {}, list)
        active = {(u['subject_id'], u['canonical_value']) for u in state2.unit_metas if u['unit_id'] in state2.exec_valid_ids}
        self.assertEqual(active, {('甲组', '6'), ('乙组', '12')})
        # Clean atom renderer outputs concise single-line text without bureaucratic render() headers.
        for unit in state2.unit_metas:
            clean = unit['clean_rendered_text']
            self.assertNotIn('\n', clean)
            self.assertNotIn('原文：', clean)
            self.assertNotIn('系统分析', clean)
            self.assertIn(unit['subject_id'], clean)
        undated_clean = render_clean_atom({
            'subject_id': 'Melanie', 'attribute': 'fact:city', 'claim_text': 'Melanie lives in Austin',
            't_fact': '2026-12-04T00:00:00+00:00', 'calendar_ts_known': False,
        })
        self.assertNotIn('2026-12-04', undated_clean)
        self.assertEqual(undated_clean, 'Melanie: Melanie lives in Austin')
        for machine_slot in ('slot_1_1', 'css_var:--accent', 'const:MAX_N', 'dom_id:#app',
                             'persona:tone', 'taboo:ban', 'format:order', 'constraint:cap',
                             'layout:grid', 'interaction:click', 'target_file', 'offline_policy', 'dom_structure'):
            self.assertEqual(
                render_clean_atom({'attribute': machine_slot, 'claim_text': 'clean claim'}),
                'clean claim',
            )

    def test_bitemporal_resolve_omega_half_open_expiry_and_permanent_replace(self):
        from slot.data import build_omega_ledger
        from .state_engine import step_update_batch

        def make_ev(turn_id, t_fact, t_ingest, value, *, event_kind, event_id, revises_ids=(), valid_to=''):
            receipt = {
                'exit_code': 0, 'verified': True, 'assertion': f'limit {value}', 'conflict_key': 'limit',
                'canonical_value': value, 't_ingest': t_ingest, 'event_id': event_id,
                'event_kind': event_kind, 'valid_to': valid_to, 'revises_ids': list(revises_ids),
                'scopes': [{'type': '使用企业', 'value': 'A', 'w': 0.9}],
                'R': {'type': '充分条件', 'forward': True, 'backward': False,
                      'cause': 'policy', 'conclusion': f'limit {value}'},
            }
            return RollingTurnEvent(turn_id, t_fact, f'limit {value}', '', receipt,
                                    epistemic_state='confirmed', event_kind=event_kind, valid_to=valid_to)

        v1 = make_ev(1, '2026-12-01', '2026-12-01', '6', event_kind='establish', event_id='v1')
        v2 = make_ev(2, '2026-12-02', '2026-12-03', '9', event_kind='replace', event_id='v2', revises_ids=['v1'])
        v3_temp = make_ev(3, '2026-12-05', '2026-12-05', '4', event_kind='temp_override', event_id='v3',
                          revises_ids=['v2'], valid_to='2026-12-07')
        v4_perm = make_ev(4, '2026-12-08', '2026-12-08', '12', event_kind='replace', event_id='v4',
                          revises_ids=['v2'], valid_to='2026-12-10')
        state = step_update_batch(None, [v1, v2, v3_temp, v4_perm], {}, list)

        def active_vals(valid_at, known_at=None):
            view = state.resolve_omega(valid_at=valid_at, known_at=known_at)
            return [u['canonical_value'] for u, ok in zip(state.unit_metas, view.exec_valid_mask, strict=True) if ok]

        # Bitemporal retroactive correction: Dec 2 known Dec 2 -> '6'; Dec 2 known Dec 4 -> '9'.
        self.assertEqual(active_vals('2026-12-02', '2026-12-02'), ['6'])
        self.assertEqual(active_vals('2026-12-02', '2026-12-04'), ['9'])
        # temp_override active inside [Dec 5, Dec 7), expires immediately at exact boundary Dec 7 restoring '9'.
        self.assertEqual(active_vals('2026-12-06', '2026-12-12'), ['4'])
        self.assertEqual(active_vals('2026-12-07', '2026-12-12'), ['9'])
        # Permanent replace with valid_to active inside [Dec 8, Dec 10), expires at Dec 10 WITHOUT resurrecting '9'.
        self.assertEqual(active_vals('2026-12-09', '2026-12-12'), ['12'])
        self.assertEqual(active_vals('2026-12-10', '2026-12-12'), [])
        self.assertEqual(active_vals('2026-12-12', '2026-12-12'), [])

        # Exact ISO instant boundary expires, coarse-vs-fine overlap stays distinct, unresolved revises tracked.
        u_base = {'unit_id': 'b', 'claim_text': 'b', 'conflict_key': ('s', 'k'), 'current': '现行',
                  't_fact': '2026-12-05T00:00:00+00:00', 't_ingest': '2026-12-05T00:00:00+00:00',
                  'scopes': {'a': 1.0}, 'max_scope_weight': 1.0, 'event_kind': 'establish', 'epistemic_state': 'confirmed'}
        u_iso = dict(u_base, unit_id='o', event_kind='temp_override', revises_ids=['b'],
                     valid_to='2026-12-07T00:00:00+00:00', claim_text='o')
        self.assertEqual(build_omega_ledger([u_base, u_iso], '2026-12-07T00:00:00+00:00').exec_valid_mask, (True, False))
        u_coarse = dict(u_base, unit_id='c', event_kind='temp_override', revises_ids=['b'],
                        valid_to='2026-12-07', claim_text='c')
        self.assertEqual(build_omega_ledger([u_base, u_coarse], '2026-12-07T12:00:00+00:00').exec_valid_mask, (False, True))
        u_missing = dict(u_base, unit_id='m', event_kind='replace', revises_ids=['no-such-id'], claim_text='m')
        view_missing = build_omega_ledger([u_base, u_missing], '2026-12-06')
        self.assertEqual(view_missing.unresolved_revises, {1: ('no-such-id',)})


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
        rms = self.x.square().mean().sqrt()
        max_norm = (len(h) ** 0.5) * spec.uass_cap * rms * max(1.0, float(self.geometry.down_proj_rms.get(35, 1.0)))
        self.assertFalse(torch.allclose(tentative, quiet))
        torch.testing.assert_close(tentative.float().norm(), max_norm.float())
        self.assertGreater(float((tentative.float() * hedge_dirs[-1]).sum()), float((quiet.float() * hedge_dirs[-1]).sum()))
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
        self.assertAlmostEqual(peak[1], core['weight'])
        self.assertGreater(peak[1], 0.0)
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

    def test_bridge_h_cli_shares_the_checkpoint_base_with_the_adapter(self):
        argv = ['arena', 'run', '--arms', 'Bridge-H', '--out-dir', 'unused', '--model-dir', 'local-model',
                '--hyper-artifact-path', __file__, '--d2l-ckpt-path', 'local-head', '--d2l-repo-dir', 'local-d2l']
        with patch('sys.argv', argv), patch('slot.d2l_run.load_d2l_compiler') as load, \
             patch('torch.cuda.is_available', return_value=False), \
             patch('rolling.agent_arena.QwenRollingAdapter') as adapter, patch('rolling.agent_arena.RollingArena') as arena:
            main()
        load.assert_called_once_with('local-head', 'local-model', d2l_repo_dir='local-d2l', expected_base_sha256='')
        self.assertEqual(adapter.call_args.args[:2], (load.return_value.base_model, load.return_value.tokenizer))
        self.assertIs(arena.call_args.kwargs['d2l_compiler'], load.return_value)

    def test_ten_arms_share_one_gate_and_resume_prediction_receipts(self):
        torch.manual_seed(59)
        adapter = QwenRollingAdapter(TinyQwen(), TinyTokenizer(), BaseAdapterConfig('cpu-test'))
        bge = Mock(backend_dir='cpu-bge-test')
        bge.encode_query.side_effect = lambda _model, _tokenizer, text: SimpleNamespace(
            dense=torch.tensor([1.0, float(len(text) % 3)]))
        compiler = lambda _: {35: (torch.ones(1, 128) * 0.01, torch.ones(1, 64) * 0.01)}
        legacy_arms = tuple(arm for arm in ARMS if arm != 'Bridge-H')
        legacy_bridges = set(BRIDGE_ARMS) - {'Bridge-H'}
        config = ArenaRunConfig(legacy_arms, suites=('rolling_d1',), max_workers=1, compact_token_budget=32,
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
        self.assertEqual(set(summary['efficiency_curves']), set(legacy_arms))
        self.assertEqual(set(summary['zero_history_injection_audit']), legacy_bridges)
        self.assertTrue(summary['diagnostic_gate_metrics']['Bridge-D']['gamma_in'])
        self.assertTrue(summary['ranking_blocked'])
        gauge_path = directory / 'gauge_predictions.json'
        gauge = json.loads(gauge_path.read_text())
        probe_arms = {*legacy_bridges, 'Base-SingleTurn', 'Agent-T4-Full', 'Arm-4c'}
        self.assertEqual(Counter(row['arm'] for row in gauge['rows']), {arm: 10 for arm in probe_arms})
        self.assertTrue(all(row['injected_rolling_history_chars'] == 0 for row in gauge['rows']
                            if row['arm'] in BRIDGE_ARMS))
        self.assertEqual(set(summary['write_probe_by_arm']), {*legacy_bridges, 'Base-SingleTurn'})
        for arm in legacy_arms:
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
        with self.assertRaisesRegex(ValueError if False else RuntimeError, 'history was injected'):
            merge_shards((reference,), out)
        self.assertFalse(out.exists())


class Plan0111DualTrackContractTests(unittest.TestCase):
    def test_session_aligned_ingest_tags_shared_image_and_assistant_and_cuts_sessions(self):
        from types import SimpleNamespace
        import re
        from rolling.context_stream import ContextSlotPool, ingest_context_turns
        from rolling.hyper_bridge import SlotMeta, SlotRecord

        class _FastTok:
            is_fast = True
            def __call__(self, text, **kw):
                parts = list(re.finditer(r'\S+', text))
                return dict(
                    input_ids=[i + 1 for i in range(len(parts))],
                    offset_mapping=[(m.start(), m.end()) for m in parts],
                )
            def decode(self, ids, **kw):
                return ' '.join(f't{i}' for i in ids)

        class _CleanAdapter:
            device = torch.device('cpu')
            tokenizer = _FastTok()
            @staticmethod
            def model(input_ids, **kw):
                t_len = input_ids.shape[1]
                return SimpleNamespace(hidden_states=tuple(torch.ones(1, t_len, 16) for _ in range(12)))

        seen_metas: list[SlotMeta] = []
        z8 = torch.empty(0, dtype=torch.int8)
        zf = torch.empty(0, dtype=torch.float32)

        def _enc(taps, meta: SlotMeta):
            seen_metas.append(meta)
            return SlotRecord(meta, torch.ones(4, 8), torch.zeros(64), z8, z8, zf, zf, zf)

        turns = [
            dict(msg_id='m1', turn_id=1, timestamp='2026-05-08', speaker_ref='Caroline',
                 user_text='[shared image: four clay dinosaurs]', assistant_text='Nice sculpture!'),
            dict(msg_id='m2', turn_id=2, timestamp='2026-05-08', speaker_ref='Melanie',
                 user_text='Thanks Caroline, we camped by the lake.', assistant_text=''),
            dict(msg_id='m3', turn_id=3, timestamp='2026-07-15', speaker_ref='Melanie',
                 user_text='Second summer trip camping in the mountains.', assistant_text=''),
        ]
        pool, near, _ = ingest_context_turns(
            turns, _CleanAdapter(), ContextSlotPool(), near_budget_tokens=0, encode_fn=_enc,
            chunk_tokens=120, tail_overlap_tokens=16, tap_layers=(8,), session_aligned=True,
        )
        self.assertEqual(near, ())
        self.assertEqual(len(pool.slots), 2)
        self.assertIn('[2026-05-08] Caroline: [shared image: four clay dinosaurs]', seen_metas[0].claim_text)
        self.assertIn('[2026-05-08] assistant: Nice sculpture!', seen_metas[0].claim_text)
        self.assertNotIn('2026-07-15', seen_metas[0].claim_text)
        self.assertIn('[2026-07-15] Melanie: Second summer trip', seen_metas[1].claim_text)
        self.assertNotIn('2026-05-08', seen_metas[1].claim_text)

    def test_d2l_multi_slot_uass_spectral_clamp_and_distinct_session_heads(self):
        from torch.nn import functional as F
        from rolling.hyper_bridge import (
            DualTrackBankView, HyperBridgeNet, ProviderHyperArtifact, SlotMeta, SlotRecord, prepare_active_slots,
        )

        torch.manual_seed(111)
        net = HyperBridgeNet(16, 24, n_layers=12, tap_layers=(2, 5, 8), hook_layers=(6, 11),
                             rank_shared=4, rank_slot=2, key_dim=8, d_model=16, read_heads=4)
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            net.override_head.bias.copy_(torch.tensor([10.0, -10.0]))
            net.lex_weight.fill_(3.0)
        art = ProviderHyperArtifact(net)
        a_base = F.normalize(torch.randn(1, 4, 24), dim=-1).repeat(2, 1, 1).to(torch.bfloat16)
        b_base = F.normalize(torch.randn(1, 4, 16), dim=-1).repeat(2, 1, 1).to(torch.bfloat16)
        z8 = torch.empty(0, dtype=torch.int8)
        zf = torch.empty(0, dtype=torch.float32)

        slots = []
        for idx, place in enumerate(('Ferncliff Ridge', 'Mirror Fjord', 'Aspen Hollow')):
            meta = SlotMeta(f's{idx}', 'ctx_stream', f'm{idx}', idx + 1, idx + 1, (0, 20), idx,
                            subject_id='Tessa', conflict_slot='camping_trip',
                            claim_text=f'[2026-0{idx + 4}-10] Tessa: We camped at {place}.')
            slots.append(SlotRecord(meta, torch.ones(4, 8), torch.zeros(64), z8, z8, zf, zf, zf,
                                    d2l_a_bf16=a_base.clone(), d2l_b_bf16=b_base.clone()))

        view = DualTrackBankView(tuple(slots), {}, {}, {}, -1)
        read_state = net.forward_read(torch.ones(16), view, query_text='Where has Tessa camped on her camping trip?')
        delta_fn, chosen_ids = prepare_active_slots(read_state, art, device=torch.device('cpu'), max_active=4)
        self.assertGreaterEqual(len(chosen_ids), 2)

        single_view = DualTrackBankView((slots[0],), {}, {}, {}, -1)
        single_read = net.forward_read(torch.ones(16), single_view, query_text='Where has Tessa camped?')
        single_fn, _ = prepare_active_slots(single_read, art, device=torch.device('cpu'), max_active=4)
        eye_x = torch.eye(24)
        single_spec = float(torch.linalg.matrix_norm(single_fn(6, eye_x).float(), ord=2))
        multi_spec = float(torch.linalg.matrix_norm(delta_fn(6, eye_x).float(), ord=2))
        self.assertLessEqual(multi_spec, 1.06 * single_spec)

    def test_plan0119_six_head_orthogonal_comp_gain_and_uass_retention(self):
        from torch.nn import functional as F
        from rolling.hyper_bridge import (
            DualTrackBankView, HyperBridgeNet, ProviderHyperArtifact, SlotMeta, SlotRecord, prepare_active_slots,
        )
        from rolling.hyper_train import build_router_action_episodes

        torch.manual_seed(119)
        net = HyperBridgeNet(24, 24, n_layers=12, tap_layers=(2, 5, 8), hook_layers=(6, 11),
                             rank_shared=4, rank_slot=2, key_dim=8, d_model=16, read_heads=6)
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            net.override_head.bias.copy_(torch.tensor([10.0, -10.0]))
            net.lex_weight.fill_(4.0)
            net.head_budget.bias.copy_(torch.tensor([0.50, 0.10, 0.10, 0.10, 0.10, 0.10]).log())
        art = ProviderHyperArtifact(net)
        z8, zf = torch.empty(0, dtype=torch.int8), torch.empty(0, dtype=torch.float32)

        def _orth_slot(idx: int, claim: str, slot_id: str, session_key: str) -> SlotRecord:
            a = torch.zeros(2, 1, 24, dtype=torch.bfloat16)
            b = torch.zeros(2, 1, 24, dtype=torch.bfloat16)
            if idx < 6:
                a[:, 0, idx * 4:(idx + 1) * 4] = 1.0
                b[:, 0, idx * 4:(idx + 1) * 4] = 2.0
            meta = SlotMeta(slot_id, 'ctx_stream', f'm{idx}', idx + 1, idx + 1, (0, len(claim)), idx,
                            claim_text=claim, session_key=session_key)
            return SlotRecord(meta, torch.ones(4, 8), torch.zeros(64), z8, z8, zf, zf, zf,
                              d2l_a_bf16=a, d2l_b_bf16=b)

        slots = [
            _orth_slot(0, '[2026-03-01] Tessa: Painted a lantern along the ridge trail.', 's0', '2026-03-01'),
            *(_orth_slot(i, f'[2026-0{i + 3}-01] Tessa: Carried a lantern map on ridge trail {i}' + (' pad' * (2 * i)) + '.',
                         f's{i}', f'2026-0{i + 3}-01')
              for i in range(1, 6)),
            _orth_slot(6, '[2026-09-01] Gavin: Painted a lantern along the ridge trail.', 's_cross', '2026-09-01'),
            *(_orth_slot(7 + j, f'[2026-10-0{j + 1}] Gavin: Walked the ridge trail after baking bread batch {j}.', f'bg{j}', f'2026-10-0{j + 1}')
              for j in range(6)),
        ]
        view = DualTrackBankView(tuple(slots), {}, {}, {}, -1)
        read_state = net.forward_read(torch.ones(24), view, query_text='Tessa lantern trail')
        self.assertNotIn('s_cross', read_state['coarse_candidates'])
        delta_fn, chosen_ids = prepare_active_slots(read_state, art, device=torch.device('cpu'))
        self.assertLessEqual(len(chosen_ids), 2)
        expected_ids = set(chosen_ids)
        list_read = net.forward_read(torch.ones(24), view, query_text='Tessa lantern and trail')
        _, list_ids = prepare_active_slots(list_read, art, device=torch.device('cpu'))
        self.assertGreater(len(list_ids), 2)
        for sid in chosen_ids:
            i = int(sid[1:])
            probe = torch.zeros(1, 1, 24)
            probe[0, 0, i * 4:(i + 1) * 4] = 1.0
            out = delta_fn(6, probe).float()
            # Top slot has gain == 1.0 (~8.0); secondary distinct-session slots scale smoothly by sqrt(w / w_top) (> 4.0)
            self.assertGreater(float(out[0, 0, i * 4]), 7.0 if sid == chosen_ids[0] else 4.0)

        a_shared = F.normalize(torch.randn(1, 4, 24), dim=-1).repeat(2, 1, 1).to(torch.bfloat16)
        b_shared = F.normalize(torch.randn(1, 4, 24), dim=-1).repeat(2, 1, 1).to(torch.bfloat16)
        aligned_slots = [replace(s, d2l_a_bf16=a_shared.clone(), d2l_b_bf16=b_shared.clone()) for s in slots]
        aligned_read = net.forward_read(torch.ones(24), DualTrackBankView(tuple(aligned_slots), {}, {}, {}, -1),
                                        query_text='Tessa lantern trail')
        multi_fn, aligned_ids = prepare_active_slots(aligned_read, art, device=torch.device('cpu'))
        self.assertEqual(set(aligned_ids), expected_ids)
        single_read = net.forward_read(torch.ones(24), DualTrackBankView((aligned_slots[0],), {}, {}, {}, -1),
                                       query_text='Tessa lantern trail')
        single_fn, _ = prepare_active_slots(single_read, art, device=torch.device('cpu'))
        eye_x = torch.eye(24)
        single_spec = float(torch.linalg.matrix_norm(single_fn(6, eye_x).float(), ord=2))
        multi_spec = float(torch.linalg.matrix_norm(multi_fn(6, eye_x).float(), ord=2))
        self.assertLessEqual(multi_spec, 1.06 * single_spec)

        eps = build_router_action_episodes(repeats=1, seed=97)
        poss = [e for e in eps if e.action == 'SEARCH' and e.match_rule == 'normalized' and "'s " in e.phrase]
        self.assertGreaterEqual(len(poss), 3)
        self.assertTrue(all(e.phrase in e.question and 'Current Date:' not in e.phrase for e in poss))


class Plan0112EquivariantContractTests(unittest.TestCase):
    def test_cached_27b_checkpoint_cannot_bypass_the_dev_canary(self):
        import runpy
        import sys
        root = Path(__file__).resolve().parents[1]
        entry = root / 'scripts/run_stage2_27b_hypernet_eval.py'
        with patch.object(sys, 'path', sys.path.copy()):
            run = runpy.run_path(str(entry))['main']
        work = Path(mkdtemp(dir=root))
        self.addCleanup(_move_to_trash, work)
        (work / 'node_modules/.bin').mkdir(parents=True)
        (work / 'node_modules/.bin/dsh').touch()
        ckpt = work / 'hyper_train'
        ckpt.mkdir()
        (ckpt / 'hyper_artifact.pt').touch()
        manifest = ckpt / 'hyper_train_manifest.json'
        args = ['--model-dir', str(work), '--assets-dir', str(work), '--pubdata-dir', str(work),
                '--out-root', str(work), '--ckpt-dir', str(ckpt), '--allow-small-gpu']
        with patch.dict('os.environ', DSH_RUNTIME_DIR=str(work)):
            manifest.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'held-out validation'):
                run(args)
            manifest.write_text(json.dumps(dict(selection_split='val', post_router_dev_pairs={
                'CF_PairAcc': 14 / 16, 'free_CF_PairAcc': 11 / 16})))
            self.assertEqual(run(args), 3)
        diagnostic = json.loads((work / 'canary_abort_diagnostic.json').read_text())
        self.assertEqual(diagnostic['free_CF_PairAcc'], 11 / 16)
        self.assertFalse((work / 'eval_run').exists())

    def test_space_invariant_extractor_salience_gated_ar_and_causal_span_mask(self):
        from types import SimpleNamespace
        import re
        from torch.nn import functional as F
        from rolling import ModelGeometry
        from rolling.hyper_bridge import HyperBridgeNet, SlotMeta
        from rolling.hyper_train import FORBIDDEN_B8_AND_BENCH_LEXEMES, _chunk_truth_span_mask, assert_training_isolation

        for banned in ('02:30', '14:00', 'TLS_AES_256_GCM_SHA384', 'LEZG', '31.5%', '全氟醚'):
            self.assertIn(banned, FORBIDDEN_B8_AND_BENCH_LEXEMES)
            with self.assertRaises(RuntimeError):
                assert_training_isolation(f'synthetic {banned}')

        class _BpeSpaceTok:
            is_fast = True
            vocab = {'13:17': 0, 'is': 1, ' eu': 2, 'eu': 3, '-central': 4, '-1': 5,
                     '印刷机': 6, '已升级双通道青墨喷头': 7, '，因此无纺布袋': 8, '可直接承印特种色': 9, '。': 10,
                     ' Parquet': 11, 'Par': 12, 'quet': 13, ' ': 14, 'Wednesday': 15}
            inv = {v: k for k, v in vocab.items()}

            def encode(self, text, **kw):
                out = []
                i = 0
                keys = sorted(self.vocab, key=len, reverse=True)
                while i < len(text):
                    hit = next((k for k in keys if text.startswith(k, i)), None)
                    if hit is None:
                        i += 1
                        continue
                    out.append(self.vocab[hit])
                    i += len(hit)
                return out or [1]

            def decode(self, ids, **kw):
                return ''.join(self.inv.get(int(t), '') for t in ids)

            def __call__(self, text, **kw):
                ids, offs, i = [], [], 0
                keys = sorted(self.vocab, key=len, reverse=True)
                while i < len(text):
                    hit = next((k for k in keys if text.startswith(k, i)), None)
                    if hit is None:
                        i += 1
                        continue
                    ids.append(self.vocab[hit])
                    offs.append((i, i + len(hit)))
                    i += len(hit)
                return dict(input_ids=ids, offset_mapping=offs)

        tok = _BpeSpaceTok()
        c_txt = '印刷机已升级双通道青墨喷头，因此无纺布袋可直接承印特种色。'
        smask, bmask, *_ = _chunk_truth_span_mask(tok, c_txt, '可以，因为已升级双通道青墨喷头，可直接承印特种色', 5, True)
        self.assertGreaterEqual(float(smask.sum()), 2.0)
        self.assertGreaterEqual(float(bmask.sum()), 1.0)
        # Interior whitespace inside multi-word span must stay 1.0 (never zero-holed); onset token only gets begin_mask=1
        wmask, wbmask, *_ = _chunk_truth_span_mask(tok, 'is Wednesday 13:17。', 'Wednesday 13:17', 6, True)
        self.assertEqual(wmask.tolist()[2:5], [1.0, 1.0, 1.0])
        self.assertEqual(wbmask.tolist()[2:5], [1.0, 0.0, 0.0])

        emb = torch.nn.Embedding(20, 16)
        head = torch.nn.Linear(16, 20, bias=False)
        with torch.no_grad():
            torch.nn.init.orthogonal_(head.weight)
        blk = torch.nn.Module()
        blk.mlp = torch.nn.Module()
        blk.mlp.down_proj = torch.nn.Linear(24, 16, bias=False)
        mdl = torch.nn.Module()
        mdl.model = torch.nn.Module()
        mdl.model.layers = torch.nn.ModuleList([blk])
        mdl.model.norm = torch.nn.RMSNorm(16)
        mdl.get_input_embeddings = lambda: emb
        mdl.get_output_embeddings = lambda: head
        mdl.forward = lambda input_ids, **kw: SimpleNamespace(
            logits=head(mdl.model.norm(blk.mlp.down_proj(torch.ones(1, input_ids.shape[1], 24))))
        )
        geom = ModelGeometry.from_model(mdl, mdl.model, (0,), 'qwen3')
        ext = geom.make_equivariant_extractor(mdl, tok, 0)
        e_tok, dp_top = ext('is eu-central-1', 4)
        self.assertEqual(e_tok.shape, (4, 16))
        self.assertEqual(dp_top.shape, (4, 24))
        u_eu_nospace = F.normalize(head.weight.detach()[3].float(), dim=-1)
        u_eu_space = F.normalize(head.weight.detach()[2].float(), dim=-1)
        self.assertGreater(float(F.cosine_similarity(e_tok[1], u_eu_nospace, dim=0)),
                           float(F.cosine_similarity(u_eu_space, u_eu_nospace, dim=0)) + 0.15)
        # Multi-subword space-prefixed word (' Parquet' -> ['Par', 'quet'], len(ns)==2) aligns onset subword 'Par'
        e_pq, _ = ext('is Parquet', 2)
        u_par_nospace = F.normalize(head.weight.detach()[12].float(), dim=-1)
        u_pq_space = F.normalize(head.weight.detach()[11].float(), dim=-1)
        self.assertGreater(float(F.cosine_similarity(e_pq[1], u_par_nospace, dim=0)),
                           float(F.cosine_similarity(u_pq_space, u_par_nospace, dim=0)) + 0.15)

        from rolling.hyper_train import training_objective
        lg = torch.tensor([[1.0, 2.5, 0.2]], requires_grad=True)
        tot_g, terms_g = training_objective(
            lg, torch.tensor([0]),
            (torch.tensor([[0, 1]]), torch.log(torch.tensor([[0.7, 0.3]])), torch.tensor([0.0])),
            dict(action=torch.zeros(5)), dict(action=0, read_target=None, coarse_positive=(),
                                              override=torch.tensor([-1]), span=None),
        )
        self.assertIn('greedy', terms_g)
        self.assertGreater(float(terms_g['greedy'].detach()), 2.5)
        tot_g.backward()
        self.assertTrue(torch.isfinite(lg.grad).all())

        net = HyperBridgeNet(16, 24, n_layers=4, tap_layers=(1, 3), hook_layers=(2, 3),
                             rank_shared=4, rank_slot=2, key_dim=8, d_model=16, read_heads=2)
        with torch.no_grad():
            net.next_salience.weight.zero_()
            net.next_salience.bias.fill_(-12.0)
        taps = {1: torch.randn(4, 16), 3: torch.randn(4, 16)}
        meta = SlotMeta('eq0', 'ctx_stream', 'm0', 1, 1, (0, 15), 0, claim_text='is eu-central-1')
        enc_bg = net.encode_chunk_equivariant(taps, meta, e_tok, dp_top)
        self.assertLess(float(enc_bg['ar_keys'].detach().norm(dim=-1).max()), 1e-2)
        self.assertIn('s_begin', enc_bg)
        with torch.no_grad():
            net.next_salience.bias.fill_(12.0)
        enc_fg = net.encode_chunk_equivariant(taps, meta, e_tok, dp_top)
        self.assertGreater(float(enc_fg['ar_keys'].detach().norm(dim=-1).min()), 0.99)
        # Clean END_SPAN zero-injection release: mid-span continues, span-end releases to exact zero (no dead e_eos push)
        e_rep = torch.zeros_like(e_tok)
        e_rep[:] = F.normalize(torch.tensor([1.0, -1.0] * 8), dim=0)
        enc_rep = net.encode_chunk_equivariant(taps, meta, e_rep, dp_top)
        self.assertGreater(float(enc_rep['ar_next'][0].detach().norm()), 0.5)
        self.assertAlmostEqual(float(enc_rep['ar_next'][-1].detach().norm()), 0.0, places=6)

    def test_plan0113_cycle_free_decode_speaker_scope_and_weighted_d2l_merge(self):
        import re
        from types import SimpleNamespace
        from rolling.session_runner import SessionRunner

        runner = SessionRunner()
        hdr = FixedHeader('sys', '{}', 'rules')
        _, plain_u = SessionRunner.build_turn_messages(hdr, SingleTurnInput('Q?', 'obs'))
        self.assertEqual(plain_u, 'Q?\nobs')
        _, tool_u = SessionRunner.build_turn_messages(hdr, SingleTurnInput('Q?', '<tool_response>\nrow\n</tool_response>'))
        self.assertTrue(tool_u.endswith('</tool_response>\n\nQ?'))

        cycle = [11, 12, 13, 14, 15, 16]
        step = {'n': 0}

        def _loop_step(_ids, _obs, _act):
            t = cycle[step['n'] % len(cycle)]
            step['n'] += 1
            v = torch.full((32,), -5.0)
            v[t] = 5.0
            v[31] = 1.0
            return v

        res = runner.run_turn(hdr, torch.tensor([[1, 2]]), slice(0, 2), {31},
                              step_forward_fn=_loop_step, decode_tokens_fn=lambda xs: ','.join(map(str, xs)),
                              needs_wash=False, max_new_tokens=64)
        self.assertEqual(res.finish_reason, 'stop')
        self.assertEqual(res.token_ids[-1], 31)
        self.assertLessEqual(len(res.token_ids), 13)

        class _Tok:
            def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
                parts = list(re.finditer(r'\S+', text))
                return dict(input_ids=list(range(1, len(parts) + 1)),
                            offset_mapping=[(m.start(), m.end()) for m in parts])

        class _Clean:
            device = torch.device('cpu')
            tokenizer = _Tok()
            @staticmethod
            def model(input_ids, **kw):
                return SimpleNamespace(hidden_states=tuple(torch.ones(1, input_ids.shape[1], 16) for _ in range(12)))

        z8, zf = torch.empty(0, dtype=torch.int8), torch.empty(0, dtype=torch.float32)
        pool, _, _ = ingest_context_turns(
            [
                dict(msg_id='c1', turn_id=1, timestamp='2026-05-08', speaker_ref='Caroline',
                     user_text='Thanks Melanie! My grandma is from Sweden.', assistant_text=''),
                dict(msg_id='m1', turn_id=2, timestamp='2026-05-08', speaker_ref='Melanie',
                     user_text='We went camping by the mountain lake.', assistant_text=''),
            ],
            _Clean(), ContextSlotPool(), near_budget_tokens=0,
            encode_fn=lambda _t, m: SlotRecord(m, torch.zeros(4, 8), torch.zeros(64), z8, z8, zf, zf, zf,
                                               d2l_a_bf16=torch.ones(2, 4, 24, dtype=torch.bfloat16),
                                               d2l_b_bf16=torch.ones(2, 4, 16, dtype=torch.bfloat16)),
            chunk_tokens=120, tail_overlap_tokens=16, tap_layers=(8,),
            session_aligned=True, speaker_aligned=True,
        )
        self.assertEqual([s.meta.subject_id for s in pool.slots], ['Caroline', 'Melanie'])
        net = HyperBridgeNet(16, 24, n_layers=12, tap_layers=(2, 5, 8), hook_layers=(6, 11),
                             rank_shared=4, rank_slot=2, key_dim=8, d_model=16, read_heads=4)
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            net.null_state[0] = 0.5
            net.read_head.weight[:, 0] = 1.0
            net.override_head.bias.copy_(torch.tensor([10.0, -10.0]))
            net.lex_weight.fill_(3.0)
        art = ProviderHyperArtifact(net)
        view = DualTrackBankView(tuple(pool.slots), {}, {}, {}, -1)
        rs_lure = net.forward_read(torch.ones(16), view, query_text="What country is Melanie's grandma from?")
        self.assertEqual(prepare_active_slots(rs_lure, art, torch.device('cpu'))[1], ())
        rs_hit = net.forward_read(torch.ones(16), view, query_text="What country is Caroline's grandma from?")
        self.assertEqual(prepare_active_slots(rs_hit, art, torch.device('cpu'))[1], (pool.slots[0].meta.slot_id,))

    def test_plan0115_prefill_kv_isolation_header_authority_and_frozen_writer_router(self):
        from rolling.hyper_bridge import attach_equivariant_extractor, encode_slot
        from rolling.hyper_train import _SERVING_SYSTEM, _fit_router_and_action_heads, HyperTrainConfig, SyntheticEpisode

        self.assertEqual(_SERVING_SYSTEM, FixedHeader('Answer the question concisely and directly.', '', '').render())
        net = HyperBridgeNet(16, 24, n_layers=4, tap_layers=(1, 3), hook_layers=(2, 3),
                             rank_shared=4, rank_slot=2, key_dim=8, d_model=16, read_heads=2)
        art = attach_equivariant_extractor(
            ProviderHyperArtifact(net),
            lambda _txt, n: (torch.ones(n, 16), torch.ones(n, 24)),
        )
        taps = {1: torch.randn(4, 16), 3: torch.randn(4, 16)}
        slot = encode_slot(taps, SlotMeta('eq1', 'ctx_stream', 'm1', 1, 1, (0, 10), 0, claim_text='alpha value'), art)
        view = DualTrackBankView((slot,), {}, {}, {}, -1)
        rs = net.forward_read(torch.ones(16), view, query_text='alpha value')
        dfn, chosen = prepare_active_slots(rs, art, torch.device('cpu'))
        self.assertEqual(chosen, ('eq1',))
        x5 = torch.randn(1, 5, 24)
        for layer_i in (2, 3):
            out5 = dfn(layer_i, x5)
            self.assertEqual(out5.shape, (1, 5, 16))
            self.assertGreater(out5[:, :-1, :].count_nonzero(), 0)
            self.assertGreater(out5[:, -1:, :].count_nonzero(), 0)
            torch.testing.assert_close(out5[:, :1, :], dfn(layer_i, x5[:, :1, :]), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(out5[:, -1:, :], dfn(layer_i, x5[:, -1:, :]), atol=1e-5, rtol=1e-5)

        w_before = [t.clone() for t in (net.u, net.v, net.core_head.weight, net.eq_q_head.weight)]
        q_before, a_before = net.query_proj.weight.clone(), net.action_head.weight.clone()
        ep = SyntheticEpisode('p115', 'A', 'CTX_STREAM', ('alpha note',), 'When did alpha run?', 'alpha', '', (0,),
                              action='SEARCH', phrase='alpha')
        row = dict(ep=ep, h_probe=torch.ones(16), u_hiddens=torch.ones(4, 16), taps=(taps,), span=(2, 3))
        cfg = HyperTrainConfig(hook_layers=(2, 3), tap_layers=(1, 3), output_dir=Path('.'),
                               steps=4, learning_rate=5e-3, bank_distractors=0)
        _fit_router_and_action_heads(net, [row], cfg, 'cpu', started=0.0, calibrate_router=True, freeze_writer=True)
        for b_t, a_t in zip(w_before, (net.u, net.v, net.core_head.weight, net.eq_q_head.weight)):
            self.assertTrue(torch.equal(b_t, a_t))
        self.assertFalse(torch.equal(q_before, net.query_proj.weight))
        self.assertFalse(torch.equal(a_before, net.action_head.weight))

    def test_plan0116_multi_turn_scene_speaker_exchange_scoping(self):
        from types import SimpleNamespace

        class _Tok:
            def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
                parts = list(re.finditer(r'\S+', text))
                return dict(input_ids=list(range(1, len(parts) + 1)),
                            offset_mapping=[(m.start(), m.end()) for m in parts])

        class _Clean:
            device = torch.device('cpu')
            tokenizer = _Tok()
            @staticmethod
            def model(input_ids, **kw):
                return SimpleNamespace(hidden_states=tuple(torch.ones(1, input_ids.shape[1], 16) for _ in range(12)))

        z8, zf = torch.empty(0, dtype=torch.int8), torch.empty(0, dtype=torch.float32)
        pool, _, _ = ingest_context_turns(
            [
                dict(msg_id='t1', turn_id=1, timestamp='2026-05-08', speaker_ref='Melanie',
                     user_text='Nice necklace Caroline! What do your nieces enjoy outdoors?', assistant_text=''),
                dict(msg_id='t2', turn_id=2, timestamp='2026-05-08', speaker_ref='Caroline',
                     user_text='My grandma from Sweden gave it to me! They enjoy kayaking and stargazing.', assistant_text=''),
            ],
            _Clean(), ContextSlotPool(), near_budget_tokens=0,
            encode_fn=lambda _t, m: SlotRecord(m, torch.zeros(4, 8), torch.zeros(64), z8, z8, zf, zf, zf,
                                               d2l_a_bf16=torch.ones(2, 4, 24, dtype=torch.bfloat16),
                                               d2l_b_bf16=torch.ones(2, 4, 16, dtype=torch.bfloat16)),
            chunk_tokens=240, tail_overlap_tokens=48, tap_layers=(8,),
            session_aligned=True, speaker_aligned=False,
        )
        self.assertEqual(len(pool.slots), 1)
        self.assertEqual(pool.slots[0].meta.subject_id, '')
        net = HyperBridgeNet(16, 24, n_layers=12, tap_layers=(2, 5, 8), hook_layers=(6, 11),
                             rank_shared=4, rank_slot=2, key_dim=8, d_model=16, read_heads=4)
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            net.null_state[0] = 0.5
            net.read_head.weight[:, 0] = 1.0
            net.override_head.bias.copy_(torch.tensor([10.0, -10.0]))
            net.lex_weight.fill_(3.0)
        art = ProviderHyperArtifact(net)
        view = DualTrackBankView(tuple(pool.slots), {}, {}, {}, -1)
        # Cross-speaker lure inside a single 2-party scene slot routes to NULL:
        rs_lure = net.forward_read(torch.ones(16), view, query_text="What country is Melanie's grandma from?")
        self.assertEqual(prepare_active_slots(rs_lure, art, torch.device('cpu'))[1], ())
        # Direct speaker fact AND partner-question -> speaker-reply exchange both activate the coherent scene slot:
        rs_direct = net.forward_read(torch.ones(16), view, query_text="What country is Caroline's grandma from?")
        self.assertEqual(prepare_active_slots(rs_direct, art, torch.device('cpu'))[1], (pool.slots[0].meta.slot_id,))
        rs_qa = net.forward_read(torch.ones(16), view, query_text="What do Caroline's nieces enjoy outdoors?")
        self.assertEqual(prepare_active_slots(rs_qa, art, torch.device('cpu'))[1], (pool.slots[0].meta.slot_id,))

    def test_plan0117_space_dual_dp_top_mixing_preserves_timestamps(self):
        from rolling import ModelGeometry

        class _SpaceDualTok:
            _id_to_s = {1: '[2026-12-01]', 2: ' is', 3: ' Parquet', 4: 'Parquet', 5: '\n'}
            _s_to_id = {v: k for k, v in _id_to_s.items()}
            def decode(self, ids, **kw):
                return ''.join(self._id_to_s.get(int(i), '') for i in ids)
            def encode(self, text, **kw):
                if text == 'Parquet':
                    return [4]
                if text.endswith('\n'):
                    return [5]
                return [1, 2, 3]
            def apply_chat_template(self, msgs, **kw):
                return '<user>.\n<assistant>\n'

        class _ToyLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = torch.nn.Embedding(8, 8)
                self.head = torch.nn.Linear(8, 8, bias=False)
                self.model = torch.nn.Module()
                blk = torch.nn.Module()
                blk.mlp = torch.nn.Module()
                blk.mlp.down_proj = torch.nn.Linear(12, 8, bias=False)
                self.model.layers = torch.nn.ModuleList([blk])
                self.model.norm = torch.nn.RMSNorm(8)
                with torch.no_grad():
                    self.emb.weight.zero_()
                    self.emb.weight[1, 0] = 1.0
                    self.emb.weight[3, 1] = 1.0
                    self.emb.weight[4, 2] = 1.0
                    self.emb.weight[5, 3] = 1.0
            def get_input_embeddings(self):
                return self.emb
            def get_output_embeddings(self):
                return self.head
            def forward(self, input_ids, **kw):
                h = self.emb(input_ids)
                x_in = torch.nn.functional.pad(h, (0, 4))
                out = self.model.layers[0].mlp.down_proj(x_in)
                return type('O', (), {'logits': self.head(self.model.norm(out))})()

        torch.manual_seed(117)
        lm = _ToyLM().eval()
        dec, mtype, _ = ModelGeometry.inspect_model(lm)
        geom = ModelGeometry.from_model(lm, dec, (0,), mtype)
        ext = geom.make_equivariant_extractor(lm, _SpaceDualTok(), 0)
        e_tok, dp_top = ext('[2026-12-01] is Parquet', 3)
        self.assertEqual(e_tok.shape, (3, 8))
        self.assertEqual(dp_top.shape, (3, 12))
        # Timestamp row 0 stays non-zero, and row 2 keeps 100% pure in-context dp_top (zero dp_ns mixing into axis 2):
        self.assertGreater(float(e_tok[0].norm()), 0.5)
        self.assertGreater(float(dp_top[2, 1]), 0.5)
        self.assertAlmostEqual(float(dp_top[2, 2]), 0.0, places=6)

    def test_plan0118_session_runner_blocks_non_adjacent_quasi_periodic_loops(self):
        from rolling.session_runner import FixedHeader, SessionRunner
        hdr = FixedHeader('sys', '[]', 'rules')
        prompt = torch.tensor([[1, 2, 3]])
        stop_tok = 99
        quote_17 = list(range(10, 27))
        script = quote_17 + [70, 71, 72] + quote_17 + [80, 81, 82] + quote_17
        step_i = {'k': 0}

        def step_fwd(_ids, _obs, _act):
            logits = torch.full((1, 128), -10.0)
            logits[0, stop_tok] = 1.0
            k = step_i['k']
            step_i['k'] = k + 1
            want = script[k] if k < len(script) else 10
            logits[0, want] = 5.0
            return logits

        res = SessionRunner().run_turn(
            hdr, prompt, slice(0, 3), {stop_tok},
            step_forward_fn=step_fwd, decode_tokens_fn=lambda t: ','.join(map(str, t)),
            needs_wash=False, max_new_tokens=64,
        )
        self.assertEqual(res.finish_reason, 'stop')
        self.assertEqual(res.token_ids[-1], stop_tok)
        self.assertLess(len(res.token_ids), 42)
        # Verify 11-gram is allowed twice (legitimate quotation + mention) and only blocked on 3rd occurrence:
        phrase_11 = list(range(40, 51))
        script_11 = phrase_11 + [91, 92] + phrase_11 + [93, 94] + phrase_11
        idx_11 = {'k': 0}

        def step_fwd_11(_ids, _obs, _act):
            logits = torch.full((1, 128), -10.0)
            logits[0, stop_tok] = 1.0
            k = idx_11['k']
            idx_11['k'] = k + 1
            logits[0, script_11[k] if k < len(script_11) else 40] = 5.0
            return logits

        res_11 = SessionRunner().run_turn(
            hdr, prompt, slice(0, 3), {stop_tok},
            step_forward_fn=step_fwd_11, decode_tokens_fn=lambda t: ','.join(map(str, t)),
            needs_wash=False, max_new_tokens=64,
        )
        self.assertEqual(res_11.finish_reason, 'stop')
        # Token 50 appeared twice (after two full phrase_11 occurrences) and was blocked on the 3rd attempt:
        self.assertEqual(res_11.token_ids.count(50), 2)

    def test_plan0120_null_read_zero_writer_grad_and_batched_context_stream(self):
        from rolling.hyper_train import (
            HyperTrainConfig, SyntheticEpisode, _train_single_core, build_training_worlds,
            cache_training_episodes, training_objective,
        )

        # 1. Synthetic adverbial-vs-destination counterfactual pair present in both languages
        worlds = build_training_worlds(repeats=1)
        where_eps = [e for e in worlds if e.pair_id.endswith('-where-go')]
        self.assertEqual({e.rival for e in where_eps}, {'下周二', 'next Tuesday'})

        # 2. training_objective(supervise_tokens=False) omits ce, kl, and greedy (zero-KL NULL read decoupling)
        lg = torch.tensor([[1.0, 2.5, 0.2]], requires_grad=True)
        t_dist = (torch.tensor([[0, 1]]), torch.log(torch.tensor([[0.9, 0.1]])), torch.tensor([0.0]))
        b_dist = (torch.tensor([[0, 1]]), torch.log(torch.tensor([[0.1, 0.9]])), torch.tensor([0.0]))
        ptr = torch.zeros(1, 2, 4, requires_grad=True)
        _, terms_off = training_objective(
            lg.expand(2, -1), torch.tensor([0, 0]), t_dist, dict(action=torch.zeros(5)),
            dict(action=0, read_target=None, coarse_positive=(), override=torch.tensor([-1]), span=None),
            base_teacher=b_dist, supervise_tokens=False,
            pointer_logits=ptr,
            pointer_targets=torch.tensor([[[1, 0, 0, 0], [0, 0, 1, 1]]], dtype=torch.bool),
        )
        # One NULL target at the first step, two equivalent continuations at the second.
        torch.testing.assert_close(terms_off['ptr'], -torch.tensor(0.25 * 0.50).log())
        terms_off['ptr'].backward()
        torch.testing.assert_close(ptr.grad[0, 1], torch.tensor([0.25, 0.25, -0.25, -0.25]))
        self.assertNotIn('ce', terms_off)
        self.assertNotIn('kl', terms_off)
        self.assertNotIn('greedy', terms_off)

        # An unsupported example trains routing and pointer silence while leaving value factors frozen.
        class _FastTok(TinyTokenizer):
            is_fast, eos_token_id = True, 0
            def __call__(self, text, **kw):
                parts = list(re.finditer(r'\w+|[^\s\w]', text))
                return dict(input_ids=[self.vocab.setdefault(m.group(0), 1 + len(self.vocab) % 254) for m in parts],
                            offset_mapping=[(m.start(), m.end()) for m in parts])

        class _MaskTinyQwen(TinyQwen):
            def forward(self, input_ids, attention_mask=None, **kw):
                return super().forward(input_ids, **kw)

        torch.manual_seed(120)
        model = _MaskTinyQwen().eval().requires_grad_(False)
        tok = _FastTok()
        ep_null = SyntheticEpisode('p120-null', 'A', 'KB_OMEGA', ('alpha beta note',), 'alpha beta limit?',
                                   'unknown', '', ())
        ext = lambda _txt, n: (torch.ones(n, 64), torch.ones(n, 128))
        cached = cache_training_episodes(model, tok, [ep_null], (34, 35), (0, 3), equivariant_extractor=ext)
        init_d = {l: (torch.eye(8, 128), torch.eye(64, 8)) for l in (34, 35)}
        cfg = HyperTrainConfig(hook_layers=(34, 35), tap_layers=(0, 3), output_dir=Path('.'),
                               steps=1, learning_rate=1e-3, rank_shared=8, rank_slot=2, key_dim=8,
                               d_model=16, read_heads=2, bank_distractors=0, grad_accum=1, checkpoint_layers=False)
        grads: dict[int, torch.Tensor | None] = {}
        real_clip = torch.nn.utils.clip_grad_norm_
        def _snap(params, max_norm):
            plist = list(params)
            for p in plist:
                grads[id(p)] = None if p.grad is None else p.grad.detach().clone()
            return real_clip(plist, max_norm)
        from time import perf_counter
        with patch('torch.nn.utils.clip_grad_norm_', side_effect=_snap):
            art, _, _ = _train_single_core('per_layer', cfg, model, tok, cached, (), init_d,
                                           36, 64, 128, torch.device('cpu'), perf_counter(), equivariant_extractor=ext)
        for writer_p in (art.net.v, art.net.core_head.weight, art.net.next_salience.weight, art.net.eq_g_lex_head.weight):
            g = grads[id(writer_p)]
            self.assertTrue(g is None or float(g.abs().sum()) == 0.0)
        for router_p in (art.net.read_head.weight, art.net.null_state, art.net.start_bias):
            g = grads[id(router_p)]
            self.assertIsNotNone(g)
            self.assertGreater(float(g.abs().sum()), 0.0)

        # 4. ingest_context_turns(tail_overlap_tokens=0) batched forward matches single-chunk forward
        class _CharTok:
            pad_token_id = 0
            def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
                return dict(input_ids=[1 + ord(c) % 250 for c in text],
                            offset_mapping=[(i, i + 1) for i in range(len(text))])

        class _CausalMaskedTiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(256, 16)
                self.qkv = nn.Linear(16, 48, bias=False)
                self.proj = nn.Linear(16, 16, bias=False)
                self.batch_sizes: list[int] = []

            def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False,
                        output_hidden_states=False):
                self.batch_sizes.append(int(input_ids.shape[0]))
                h0 = self.emb(input_ids)
                q, k, v = self.qkv(h0).chunk(3, dim=-1)
                scores = (q @ k.transpose(-2, -1)) / 4.0
                seq = input_ids.shape[1]
                causal = torch.triu(torch.ones(seq, seq, dtype=torch.bool), diagonal=1)
                scores = scores.masked_fill(causal[None, :, :], -1e9)
                if attention_mask is not None:
                    scores = scores.masked_fill((attention_mask == 0)[:, None, :], -1e9)
                h1 = h0 + self.proj(scores.softmax(dim=-1) @ v)
                h2 = h1 + 0.25 * self.proj(h1.tanh())
                return SimpleNamespace(hidden_states=(h0, h1, h2))

        class _UnbatchedWrap(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner
                self.batch_sizes: list[int] = []
            def forward(self, input_ids, past_key_values=None, use_cache=False, output_hidden_states=False):
                self.batch_sizes.append(int(input_ids.shape[0]))
                return self.inner(input_ids=input_ids, past_key_values=past_key_values,
                                  use_cache=use_cache, output_hidden_states=output_hidden_states)

        torch.manual_seed(121)
        batched_mdl = _CausalMaskedTiny().eval()
        single_mdl = _UnbatchedWrap(batched_mdl).eval()
        turns = [dict(turn_id=i + 1, msg_id=f'm{i}', timestamp=f't{i}',
                      content=chr(ord('a') + (i % 10)) * (3 + (i % 7)) + '.') for i in range(17)]
        b_calls, s_calls = [], []
        z8, zf = torch.empty(0, dtype=torch.int8), torch.empty(0, dtype=torch.float32)
        def _run_ing(mdl, sink):
            ad = SimpleNamespace(model=mdl, tokenizer=_CharTok(), device=torch.device('cpu'))
            return ingest_context_turns(
                turns, ad, ContextSlotPool(), 0,
                lambda h, m: (sink.append((h, m)) or SlotRecord(m, torch.zeros(4, 8), torch.zeros(64), z8, z8, zf, zf, zf)),
                chunk_tokens=16, tail_overlap_tokens=0, tap_layers=(0, 1), message_aligned=True,
            )
        _, _, b_rcpt = _run_ing(batched_mdl, b_calls)
        batched_sizes = list(batched_mdl.batch_sizes)
        _, _, s_rcpt = _run_ing(single_mdl, s_calls)
        self.assertEqual(batched_sizes, [16, 1])
        self.assertEqual(single_mdl.batch_sizes, [1] * 17)
        self.assertEqual(b_rcpt, s_rcpt)
        self.assertEqual([m for _, m in b_calls], [m for _, m in s_calls])
        for (bh, _), (sh, _) in zip(b_calls, s_calls, strict=True):
            for layer_i in (0, 1):
                torch.testing.assert_close(bh[layer_i], sh[layer_i], atol=1e-5, rtol=1e-5)

    def test_plan0121_clause_scope_anchor_comp_ids_and_two_speaker_null(self):
        from rolling.hyper_bridge import _slot_speaker_term_docs, extract_content_terms
        from rolling.hyper_train import build_router_action_episodes

        def _spk_terms(claim: str, spk: str) -> dict[str, int]:
            docs = _slot_speaker_term_docs(SlotMeta('spk', 'ctx_stream', 'm0', 1, 2, (0, len(claim)), 0, claim_text=claim))
            return docs[frozenset(extract_content_terms(spk))]

        # (a) Compound turn declarative assertions do not leak; negative replies block inheritance; affirmative Q->A inherits
        neg_reply = (
            '[2026-05-08] Melanie: I ran a 5K charity race today! Have you ever tried running?\n'
            '[2026-05-08] Caroline: Nope, never!'
        )
        caroline_neg = _spk_terms(neg_reply, 'Caroline')
        melanie_neg = _spk_terms(neg_reply, 'Melanie')
        self.assertIn('charity', melanie_neg)
        self.assertIn('rac', melanie_neg)
        for leaked in ('charity', 'rac', 'run'):
            self.assertNotIn(leaked, caroline_neg)

        polite_reply = (
            '[2026-05-08] Melanie: I ran a 5K charity race today! Have you ever tried running?\n'
            '[2026-05-08] Caroline: Good for you!'
        )
        caroline_pol = _spk_terms(polite_reply, 'Caroline')
        for leaked in ('charity', 'rac'):
            self.assertNotIn(leaked, caroline_pol)
        self.assertIn('run', caroline_pol)

        aff_reply = (
            '[2026-05-08] Caroline: Did you adopt the rescue corgi?\n'
            '[2026-05-08] Melanie: Yes, yesterday!'
        )
        self.assertIn('corgi', _spk_terms(aff_reply, 'Melanie'))

        zh_neg = (
            '[2026-05-08] 顾清禾: 我跑了慈善长跑。你参加过马拉松吗？\n'
            '[2026-05-08] 沈牧云: 从未参加过。'
        )
        shen_neg = _spk_terms(zh_neg, '沈牧云')
        self.assertNotIn('慈善', shen_neg)
        self.assertNotIn('马拉', shen_neg)

        # (b) Core-predicate anchor gating in forward_read: generic distractors excluded from comp_ids; anchor matches kept
        net = HyperBridgeNet(24, 24, n_layers=12, tap_layers=(2, 5, 8), hook_layers=(6, 11),
                             rank_shared=4, rank_slot=2, key_dim=8, d_model=16, read_heads=3)
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            net.override_head.bias.copy_(torch.tensor([10.0, -10.0]))
            net.lex_weight.fill_(4.0)
            net.head_budget.bias.copy_(torch.tensor([0.60, 0.20, 0.20]).log())
        art = ProviderHyperArtifact(net)
        z8, zf = torch.empty(0, dtype=torch.int8), torch.empty(0, dtype=torch.float32)

        def _d2l_slot(idx: int, claim: str, slot_id: str, session_key: str = '') -> SlotRecord:
            a = torch.zeros(2, 1, 24, dtype=torch.bfloat16)
            b = torch.zeros(2, 1, 24, dtype=torch.bfloat16)
            if idx < 3:
                a[:, 0, idx * 4:(idx + 1) * 4] = 1.0
                b[:, 0, idx * 4:(idx + 1) * 4] = 2.0
            meta = SlotMeta(slot_id, 'ctx_stream', f'm{idx}', idx + 1, idx + 1, (0, len(claim)), idx,
                            claim_text=claim, session_key=session_key)
            return SlotRecord(meta, torch.ones(4, 8), torch.zeros(64), z8, z8, zf, zf, zf,
                              d2l_a_bf16=a, d2l_b_bf16=b)

        dist_slots = (
            _d2l_slot(0, '[2026-03-01] Jon: Looking for Marley flooring for my dance studio.', 's0', '2026-03-01'),
            _d2l_slot(1, '[2026-04-01] Jon: Practiced jazz routines at my dance studio.', 's1', '2026-04-01'),
            _d2l_slot(2, '[2026-05-01] Jon: Painted mirrors inside my dance studio notes notes.', 's2', '2026-05-01'),
            _d2l_slot(3, '[2026-06-01] Gina: Visited the dance studio for design notes.', 's3', '2026-06-01'),
            *(_d2l_slot(4 + j, f'[2026-07-0{j + 1}] Gina: Brewed herbal tea batch {j} at home.', f'dbg{j}', f'2026-07-0{j + 1}') for j in range(4)),
        )
        rs_dist = net.forward_read(torch.ones(24), DualTrackBankView(dist_slots, {}, {}, {}, -1),
                                   query_text='Jon dance studio flooring')
        dfn_dist, chosen_dist = prepare_active_slots(rs_dist, art, device=torch.device('cpu'))
        self.assertEqual(chosen_dist[0], 's0')
        self.assertNotIn('s2', chosen_dist)
        p0, p1 = torch.zeros(1, 1, 24), torch.zeros(1, 1, 24)
        p0[0, 0, 0:4] = 1.0
        p1[0, 0, 4:8] = 1.0
        self.assertGreater(float(dfn_dist(6, p0)[0, 0, 0]), 7.0)
        self.assertLess(float(dfn_dist(6, p1)[0, 0, 4]), float(dfn_dist(6, p0)[0, 0, 0]))

        # Empty query_text on non-empty bank stays safe (evidence == [])
        rs_empty = net.forward_read(torch.ones(24), DualTrackBankView(dist_slots, {}, {}, {}, -1), query_text='')
        self.assertEqual(len(rs_empty['records']), len(dist_slots))

        # Multi-session slots across distinct session_keys all activate via head_weights @ pi with sqrt(w/w_top) gain
        camp_slots = (
            _d2l_slot(0, '[2026-04-01] Tessa: We camped at Ferncliff Ridge by the lake.', 'c0', '2026-04-01'),
            _d2l_slot(1, '[2026-06-01] Tessa: We camped at Mirror Fjord by the lake notes.', 'c1', '2026-06-01'),
            _d2l_slot(2, '[2026-08-01] Tessa: We camped at Aspen Hollow by the lake notes notes.', 'c2', '2026-08-01'),
            *(_d2l_slot(3 + j, f'[2026-09-0{j + 1}] Gavin: Rowed across the lake on day {j}.', f'lk{j}', f'2026-09-0{j + 1}') for j in range(4)),
        )
        rs_camp = net.forward_read(torch.ones(24), DualTrackBankView(camp_slots, {}, {}, {}, -1),
                                   query_text='Tessa camped lake')
        dfn_camp, chosen_camp = prepare_active_slots(rs_camp, art, device=torch.device('cpu'))
        self.assertEqual(set(chosen_camp), {'c0', 'c1', 'c2'})
        top_camp_idx = int(chosen_camp[0][1:])
        for i in range(3):
            probe = torch.zeros(1, 1, 24)
            probe[0, 0, i * 4:(i + 1) * 4] = 1.0
            self.assertGreater(float(dfn_camp(6, probe)[0, 0, i * 4]), 7.0 if i == top_camp_idx else 5.0)

        # (c) build_router_action_episodes uses 2-speaker chunks on cross-speaker support=() DIRECT lures, preserving action counts
        eps = build_router_action_episodes(repeats=2, seed=97)
        self.assertEqual(Counter(e.action for e in eps), {'DIRECT': 187, 'CLARIFY': 2, 'COUNT': 26, 'SEARCH': 56, 'WINDOW': 10})
        dirconv = [e for e in eps if '-dirconv-' in e.pair_id]
        self.assertEqual(len(dirconv), 24)
        self.assertTrue(all(e.action == 'DIRECT' for e in dirconv))
        lures = [e for e in dirconv if not e.support]
        self.assertEqual(len(lures), 6)
        with torch.no_grad():
            net.null_state[0] = 0.5
            net.read_head.weight[:, 0] = 1.0
        for idx_l, ep in enumerate(lures):
            self.assertEqual(len(ep.chunks), 1)
            meta = SlotMeta(f'lure-{idx_l}', 'ctx_stream', f'm-{idx_l}', 1, 2, (0, len(ep.chunks[0])), 0,
                            claim_text=ep.chunks[0])
            self.assertEqual(len(_slot_speaker_term_docs(meta)), 2)
            rec = SlotRecord(meta, torch.zeros(4, 8), torch.zeros(64), z8, z8, zf, zf, zf,
                             d2l_a_bf16=torch.ones(2, 1, 24, dtype=torch.bfloat16),
                             d2l_b_bf16=torch.ones(2, 1, 24, dtype=torch.bfloat16))
            rs_lure = net.forward_read(torch.ones(24), DualTrackBankView((rec,), {}, {}, {}, -1), query_text=ep.question)
            self.assertEqual(prepare_active_slots(rs_lure, art, device=torch.device('cpu'))[1], ())

    def test_plan0122_zero_kl_null_dev_pairs_helper_and_when_disambiguation(self):
        from time import perf_counter
        from rolling.hyper_train import (
            HyperTrainConfig, SyntheticEpisode, _SERVING_SYSTEM, _chat_ids, _episode_slot_meta,
            _train_single_core, build_router_action_episodes, cache_prefix, cache_training_episodes,
            eval_hyperbridge_dev_pairs,
        )
        from slot.d2l_run import extract_tap_hiddens

        class _FastTok(TinyTokenizer):
            is_fast, eos_token_id = True, 0
            def __call__(self, text, **kw):
                parts = list(re.finditer(r'\w+|[^\s\w]', text))
                return dict(input_ids=[self.vocab.setdefault(m.group(0), 1 + len(self.vocab) % 254) for m in parts],
                            offset_mapping=[(m.start(), m.end()) for m in parts])

        class _MaskTinyQwen(TinyQwen):
            def forward(self, input_ids, attention_mask=None, **kw):
                return super().forward(input_ids, **kw)
            def generate(self, input_ids, max_new_tokens=8, **kw):
                return super().generate(input_ids, max_new_tokens=min(max_new_tokens, 2), **kw)

        torch.manual_seed(122)
        model = _MaskTinyQwen()
        model.model.layers = nn.ModuleList(list(model.model.layers)[:4])
        model.eval().requires_grad_(False)
        tok = _FastTok()
        pos_a = SyntheticEpisode('p122-cf', 'A', 'KB_OMEGA', ('Unit alpha port is 6101.',),
                                 'Unit alpha port?', '6101', '6102', (0,))
        pos_b = SyntheticEpisode('p122-cf', 'B', 'KB_OMEGA', ('Unit alpha port is 6102.',),
                                 'Unit alpha port?', '6102', '6101', (0,))
        null_1 = SyntheticEpisode('p122-null-1', 'A', 'KB_OMEGA', ('Unit beta note gamma.',),
                                  'Unit zeta travel cap?', 'unknown', '', ())
        null_2 = SyntheticEpisode('p122-null-2', 'A', 'KB_OMEGA', ('Unit delta tea herbal.',),
                                  'Unit omega budget cap?', 'unknown', '', ())
        ext = lambda _txt, n: (torch.ones(n, 64), torch.ones(n, 128))
        cached = cache_training_episodes(model, tok, [pos_a, pos_b, null_1, null_2],
                                         (2, 3), (0, 1), equivariant_extractor=ext)
        init_d = {l: (torch.eye(8, 128), torch.eye(64, 8)) for l in (2, 3)}
        cfg = HyperTrainConfig(hook_layers=(2, 3), tap_layers=(0, 1), output_dir=Path('.'),
                               steps=16, learning_rate=5e-3, rank_shared=8, rank_slot=2, key_dim=8,
                               d_model=16, read_heads=2, bank_distractors=1, grad_accum=1, checkpoint_layers=True)
        eval_eps = (pos_a, pos_b)
        art, m_train, c_train = _train_single_core('per_layer', cfg, model, tok, cached, eval_eps, init_d,
                                                   4, 64, 128, torch.device('cpu'), perf_counter(),
                                                   equivariant_extractor=ext)
        for ep in eval_eps:
            taps = {l: t for l, t in zip(cfg.tap_layers,
                    extract_tap_hiddens(model, tok, ep.chunks[0], cfg.tap_layers, max_len=512), strict=True)}
            slot = encode_slot(taps, _episode_slot_meta(ep, 0, 0), art)
            view = DualTrackBankView((slot,), {slot.meta.slot_id: True}, {}, {}, 0)
            prompt = _chat_ids(tok, ep.question, system=_SERVING_SYSTEM)
            h_probe = cache_prefix(model, prompt, min(cfg.hook_layers))[0][0, -1]
            rs = art.net.forward_read(h_probe, view, query_text=ep.question)
            mix_mass = float((rs['head_weights'] @ rs['pi']).sum().detach())
            self.assertGreaterEqual(mix_mass, 0.50)
            dfn, active_ids = prepare_active_slots(rs, art, device=torch.device('cpu'))
            self.assertIsNotNone(dfn)
            self.assertTrue(active_ids)

        m_eval, c_eval = eval_hyperbridge_dev_pairs(art, cfg, model, tok, eval_eps)
        self.assertEqual(set(m_eval), set(m_train))
        self.assertEqual(set(c_eval), set(c_train))
        self.assertEqual(m_train['samples'], len(cached))
        self.assertEqual(m_eval['samples'], len(eval_eps))
        self.assertEqual(m_eval['CF_PairAcc'], m_train['CF_PairAcc'])
        self.assertEqual(m_eval['free_CF_PairAcc'], m_train['free_CF_PairAcc'])
        self.assertAlmostEqual(m_eval['mean_margin'], m_train['mean_margin'], places=5)
        # Inspect the objective actually used by a checkpointed forward. Each source occurrence can win.
        from rolling.hyper_train import training_objective
        repeated = SyntheticEpisode('repeat', 'A', 'KB_OMEGA',
                                    ('Unit alpha pattern is red blue red green, again red blue red green.',),
                                    'State the alpha pattern.', 'Approved value: red blue red green.', '', (0,),
                                    pointer_value='red blue red green')
        paired_cache = cache_training_episodes(model, tok, [repeated], (2, 3), (0, 1), equivariant_extractor=ext)
        with patch('rolling.hyper_train.training_objective', wraps=training_objective) as objective:
            _train_single_core('per_layer', replace(cfg, steps=1), model, tok, paired_cache, (), init_d,
                               4, 64, 128, torch.device('cpu'), perf_counter(), equivariant_extractor=ext)
        args, kw = objective.call_args
        self.assertEqual(kw['pointer_logits'].shape[:2], (1, len(args[1])))
        labels = [row.nonzero().flatten().tolist() for row in kw['pointer_targets'][0]]
        self.assertEqual(labels, [[0], [0], [0], [1], [6, 12], [7, 13], [8, 14], [9, 15], [0]])
        m_default, _ = eval_hyperbridge_dev_pairs(art, cfg, model, tok)
        self.assertEqual(m_default['pair_count'], 16)
        self.assertEqual(m_default['samples'], 32)
        bad_ep = SimpleNamespace(pair_id='bad', world='A', track='KB_OMEGA', chunks=('port 8443',),
                                 question='port?', truth='8443', rival='9443', support=(0,),
                                 scopes=(), confidence=1.0, condition_type='if', slot_priors=())
        with self.assertRaises(RuntimeError):
            eval_hyperbridge_dev_pairs(art, cfg, model, tok, (bad_ep,))
        with self.assertRaises(ValueError):
            eval_hyperbridge_dev_pairs(art, replace(cfg, hook_layers=(2, 99)), model, tok, ())

        # 2. Source-level When disambiguation preserves exact action counts and removes Hop-1 When->DIRECT conflict
        eps = build_router_action_episodes(repeats=2, seed=97)
        self.assertEqual(Counter(e.action for e in eps),
                         {'DIRECT': 187, 'CLARIFY': 2, 'COUNT': 26, 'SEARCH': 56, 'WINDOW': 10})
        self.assertEqual(
            [e for e in eps if e.action == 'DIRECT' and e.receipt is None
             and (e.question.startswith('When ') or '何时' in e.question)],
            [],
        )
        sched = [e for e in eps if e.pair_id.startswith('episode-') and e.pair_id.endswith('-schedule')]
        self.assertEqual({e.question for e in sched},
                         {'会议排在哪个固定档期？', 'Which recurring slot is scheduled for the meeting?'})
        self.assertTrue(all(e.action == 'DIRECT' for e in sched))

    def test_plan0126_named_speaker_grouping_coref_reportage_and_single_authority_routing(self):
        from rolling.hyper_bridge import ROLE_SUBJECTS, _ROLE_SUBJECTS, attach_d2l_compiler

        self.assertIs(_ROLE_SUBJECTS, ROLE_SUBJECTS)
        for bad_kw in (dict(session_key='major-hazards'), dict(lead_context_text='major-hazards'),
                       dict(d2l_paired_text='major-hazards')):
            with self.assertRaises(RuntimeError):
                SlotMeta('d2', 'ctx_stream', 'm0', 1, 1, **bad_kw)

        class _WordTok:
            pad_token_id = 0
            def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
                parts = list(re.finditer(r'\S+', text))
                return dict(input_ids=[1 + (sum(ord(c) for c in m.group(0)) % 240) for m in parts],
                            offset_mapping=[(m.start(), m.end()) for m in parts])

        class _TraceClean:
            device = torch.device('cpu')
            tokenizer = _WordTok()
            def __init__(self):
                self.fwd_lens: list[int] = []
            def model(self, input_ids, past_key_values=None, use_cache=False, output_hidden_states=False):
                self.fwd_lens.append(int(input_ids.shape[1]))
                return SimpleNamespace(hidden_states=tuple(torch.ones(*input_ids.shape, 24) for _ in range(12)))

        z8, zf = torch.empty(0, dtype=torch.int8), torch.empty(0, dtype=torch.float32)
        def _mk_slot(_taps, m: SlotMeta) -> SlotRecord:
            return SlotRecord(m, torch.ones(4, 8), torch.zeros(64), z8, z8, zf, zf, zf,
                              d2l_a_bf16=torch.ones(2, 2, 24, dtype=torch.bfloat16),
                              d2l_b_bf16=torch.ones(2, 2, 24, dtype=torch.bfloat16))

        # 1a. user/assistant stream is bit-identical across group_named_speakers=False/True with session_key populated
        ua_turns = [
            dict(turn_id=1, msg_id='u1', timestamp='2026-05-08T10:00:00Z', user_text='Draft spec.', assistant_text='Noted.'),
            dict(turn_id=2, msg_id='u2', timestamp='2026-05-09T11:00:00Z', user_text='Final spec.', assistant_text='Done.'),
        ]
        p_off, _, r_off = ingest_context_turns(ua_turns, _TraceClean(), ContextSlotPool(), 0, _mk_slot,
                                               chunk_tokens=64, tail_overlap_tokens=8, tap_layers=(2, 5, 8),
                                               session_aligned=True, group_named_speakers=False)
        p_on, _, r_on = ingest_context_turns(ua_turns, _TraceClean(), ContextSlotPool(), 0, _mk_slot,
                                             chunk_tokens=64, tail_overlap_tokens=8, tap_layers=(2, 5, 8),
                                             session_aligned=True, group_named_speakers=True)
        self.assertEqual([s.meta for s in p_off.slots], [s.meta for s in p_on.slots])
        self.assertEqual(r_off, r_on)
        self.assertEqual([s.meta.session_key for s in p_on.slots], ['2026-05-08', '2026-05-09'])

        # 1b. Group named speakers, preserve only adjacent questions, and pair each question with its reply.
        d2l_seen: list[str] = []
        net = HyperBridgeNet(24, 24, n_layers=12, tap_layers=(2, 5, 8), hook_layers=(6, 11),
                             rank_shared=4, rank_slot=2, key_dim=8, d_model=16, read_heads=4)
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            net.null_state[0] = 0.5
            net.read_head.weight[:, 0] = 1.0
            net.override_head.bias.copy_(torch.tensor([10.0, -10.0]))
            net.lex_weight.fill_(4.0)
            net.head_budget.bias.copy_(torch.tensor([0.70, 0.10, 0.10, 0.10]).log())
        fs_stub = {f'layers.{l}.mlp.down_proj': (torch.ones(2, 24) * 0.25, torch.ones(2, 24) * 0.25) for l in (6, 11)}
        compiler = SimpleNamespace(
            merge_mode='gram_pro',
            encode_unit=lambda txt: (d2l_seen.append(txt) or (fs_stub, {})),
        )
        art = attach_d2l_compiler(ProviderHyperArtifact(net), compiler)
        self.assertEqual(art.d2l_merge_mode, 'gram_pro')
        self.assertEqual(attach_d2l_compiler(ProviderHyperArtifact(net), compiler, merge_mode='sum').d2l_merge_mode,
                         'sum')
        named_turns = [
            dict(turn_id=1, msg_id='n1', timestamp='2026-05-08', speaker_ref='Melanie',
                 user_text='Iron Man is my favorite! I love jazz, but what do your nieces enjoy outdoors?', assistant_text=''),
            dict(turn_id=2, msg_id='n2', timestamp='2026-05-08', speaker_ref='Caroline',
                 user_text='They enjoy kayaking and stargazing.', assistant_text=''),
            dict(turn_id=3, msg_id='n3', timestamp='2026-05-08', speaker_ref='Melanie',
                 user_text='I painted a lavender sunrise. Which trail do you prefer?', assistant_text=''),
            dict(turn_id=4, msg_id='n4', timestamp='2026-05-08', speaker_ref='Caroline',
                 user_text='I prefer the lake trail.', assistant_text=''),
        ]
        tr_clean = _TraceClean()
        p_grp, _, r_grp = ingest_context_turns(
            named_turns, tr_clean, ContextSlotPool(), 0, lambda taps, m: encode_slot(taps, m, art),
            chunk_tokens=480, tail_overlap_tokens=16, tap_layers=(2, 5, 8),
            session_aligned=True, group_named_speakers=True,
        )
        self.assertEqual([(s.meta.subject_id, s.meta.session_key) for s in p_grp.slots],
                         [('Melanie', '2026-05-08'), ('Caroline', '2026-05-08')])
        # Zero cross-speaker tap bleed: each single-bucket speaker forward length equals its own token count (tail == ())
        tok = _WordTok()
        self.assertEqual(tr_clean.fwd_lens, [
            sum(len(tok(f"[{t['timestamp']}] {speaker}: {t['user_text']}")['input_ids'])
                for t in named_turns if t['speaker_ref'] == speaker) for speaker in ('Melanie', 'Caroline')])
        car_meta = p_grp.slots[1].meta
        q1, q2 = '[2026-05-08] Melanie: what do your nieces enjoy outdoors?', '[2026-05-08] Melanie: Which trail do you prefer?'
        self.assertEqual(car_meta.lead_context_text, f'{q1}\n{q2}')
        self.assertNotIn('Iron Man is my favorite!', car_meta.lead_context_text)
        self.assertEqual(car_meta.d2l_paired_text,
                         f'{q1}\n[2026-05-08] Caroline: They enjoy kayaking and stargazing.\n'
                         f'{q2}\n[2026-05-08] Caroline: I prefer the lake trail.')
        self.assertNotIn('Melanie:', car_meta.claim_text)
        all_span_msgs = [sp[0] for _, spans in r_grp.source_spans for sp in spans]
        self.assertEqual(sorted(all_span_msgs), ['n1:user_text', 'n2:user_text', 'n3:user_text', 'n4:user_text'])
        self.assertEqual(d2l_seen[1], car_meta.d2l_paired_text)
        merge_read = dict(records=tuple(p_grp.slots), head_weights=torch.ones(1),
                          pi=torch.tensor([[0.55, 0.45]]))
        from slot.units import merge_unit_deltas
        with patch('slot.units.merge_unit_deltas', wraps=merge_unit_deltas) as merge:
            merge_fn, merge_ids = prepare_active_slots(merge_read, art, torch.device('cpu'))
        self.assertEqual(set(merge_ids), {slot.meta.slot_id for slot in p_grp.slots})
        self.assertIsNotNone(merge_fn)
        self.assertEqual(merge.call_args.kwargs, {'mode': 'gram_pro', 'gamma_spec': 1.05})
        ctx_record = p_grp.slots[1]
        ctx_read = dict(records=(ctx_record,), head_weights=torch.ones(1), pi=torch.ones(1, 1))
        self.assertEqual(prepare_active_slots(ctx_read, art, torch.device('cpu'), receipt_sufficient=True),
                         (None, ()))
        kb_record = replace(p_grp.slots[0], meta=replace(p_grp.slots[0].meta, track='kb_omega'))
        mixed_read = dict(records=(kb_record, ctx_record), head_weights=torch.ones(1),
                          pi=torch.tensor([[0.55, 0.45]]))
        mixed_fn, mixed_ids = prepare_active_slots(mixed_read, art, torch.device('cpu'), receipt_sufficient=True)
        self.assertIsNotNone(mixed_fn)
        self.assertEqual(set(mixed_ids), {kb_record.meta.slot_id, ctx_record.meta.slot_id})
        # Multi-bucket same-speaker tail stays strictly within speaker (zero cross-speaker bleed) + near_budget exact
        tr_mb = _TraceClean()
        p_mb, near_mb, r_mb = ingest_context_turns(
            named_turns, tr_mb, ContextSlotPool(), 2, _mk_slot,
            chunk_tokens=10, tail_overlap_tokens=4, tap_layers=(2, 5, 8),
            session_aligned=True, group_named_speakers=True,
        )
        self.assertEqual([s.meta.subject_id for s in p_mb.slots], ['Melanie', 'Melanie', 'Caroline', 'Caroline'])
        self.assertEqual(tr_mb.fwd_lens[2], len(tok(p_mb.slots[2].meta.claim_text)['input_ids']))
        self.assertEqual(r_mb.near_window_tokens, 2)
        self.assertEqual(sum(len(t['token_ids']) for t in near_mb), 2)
        p_b0, _, r_b0 = ingest_context_turns(
            named_turns, _TraceClean(), ContextSlotPool(), 0, _mk_slot,
            chunk_tokens=480, tail_overlap_tokens=0, tap_layers=(2, 5, 8),
            session_aligned=True, group_named_speakers=True,
        )
        self.assertEqual([s.meta.slot_id for s in p_b0.slots], [s.meta.slot_id for s in p_grp.slots])
        self.assertEqual(r_b0.source_spans, r_grp.source_spans)
        # Negative reply blocks lead_context_text '?' inheritance
        from rolling.hyper_bridge import _slot_speaker_term_docs
        neg_meta = SlotMeta('neg', 'ctx_stream', 'mn', 1, 1, subject_id='Caroline',
                            claim_text='[2026-05-08] Caroline: Nope, never tried it!',
                            lead_context_text='[2026-05-08] Melanie: Have you ever tried skydiving?')
        self.assertNotIn('skydiv', _slot_speaker_term_docs(neg_meta)[frozenset({'carolin'})])

        # 2a. Pre-coarse cat5 lure hard-exclusion + lead_context_text Q->A hit
        view_grp = DualTrackBankView(tuple(p_grp.slots), {}, {}, {}, -1)
        rs_cat5 = net.forward_read(torch.ones(24), view_grp, query_text='What lavender sunrise did Caroline paint?')
        self.assertEqual(rs_cat5['coarse_candidates'], ())
        self.assertEqual(prepare_active_slots(rs_cat5, art, torch.device('cpu')), (None, ()))
        rs_qa = net.forward_read(torch.ones(24), view_grp, query_text="What do Caroline's nieces enjoy outdoors?")
        self.assertEqual(prepare_active_slots(rs_qa, art, torch.device('cpu'))[1], (car_meta.slot_id,))

        # 2b. Third-party reportage preserved ("Alice: Bob rebuilt the titanium valve") while wrong-speaker lure returns NULL
        def _rep_slot(sid, subj, text, skey, seq, key_vec):
            m = SlotMeta(sid, 'ctx_stream', sid, seq + 1, seq + 1, (0, len(text)), seq,
                         subject_id=subj, claim_text=text, session_key=skey)
            return SlotRecord(m, key_vec.expand(4, 8).clone(), torch.zeros(64), z8, z8, zf, zf, zf,
                              d2l_a_bf16=torch.ones(2, 2, 24, dtype=torch.bfloat16),
                              d2l_b_bf16=torch.ones(2, 2, 24, dtype=torch.bfloat16))
        with torch.no_grad():
            net.query_proj.weight[:8, :8] = torch.eye(8)
        k_match = torch.ones(8)
        k_orth = torch.tensor([1., -1., 1., -1., 1., -1., 1., -1.])
        rep_alice = _rep_slot('rep_a', 'Alice', '[2026-06-01] Alice: Bob rebuilt the titanium valve.', '2026-06-01', 0, k_match)
        rep_bob = _rep_slot('rep_b', 'Bob', '[2026-06-01] Bob: I hiked by the canyon.', '2026-06-01', 1, k_orth)
        rep_view = DualTrackBankView((rep_alice, rep_bob), {}, {}, {}, -1)
        rs_rep_lex = net.forward_read(torch.ones(24), rep_view, query_text='What titanium valve did Bob rebuild?')
        self.assertEqual(prepare_active_slots(rs_rep_lex, art, torch.device('cpu'))[1], ('rep_a',))
        rs_rep_verb = net.forward_read(torch.ones(24), rep_view, query_text='What did Bob rebuild?')
        self.assertNotIn('rep_a', rs_rep_verb['coarse_candidates'])
        self.assertEqual(rs_rep_verb['coarse_candidates'], ('rep_b',))
        rs_rep_lure = net.forward_read(torch.ones(24), rep_view, query_text='What titanium valve did Alice rebuild?')
        self.assertEqual(prepare_active_slots(rs_rep_lure, art, torch.device('cpu')), (None, ()))
        dyad_2p = (_rep_slot('d2a', 'Alice', '[2026-06-02] Alice: Your terrier Chestnut looks cheerful!', '2026-06-02', 0, k_match), rep_bob)
        rs_2p = net.forward_read(torch.ones(24), DualTrackBankView(dyad_2p, {}, {}, {}, -1), query_text="What is Bob's terrier named?")
        self.assertEqual(prepare_active_slots(rs_2p, art, torch.device('cpu'))[1], ('d2a',))

        # 2c. Single-session stays focused (K <= 2) while 3 cross-session "camped" slots activate via head_weights @ pi
        #     alone and match RouteAudit.pi_weights 100%
        with torch.no_grad():
            net.query_proj.weight.zero_()
            net.null_state.zero_()
        same_sess = (
            _rep_slot('ss0', 'Tessa', '[2026-04-01] Tessa: We camped at Ferncliff Ridge by the cedar waterfall.', '2026-04-01', 0, k_match),
            _rep_slot('ss1', 'Tessa', '[2026-04-01] Tessa: Packed tents and lantern before our camp trip notes.', '2026-04-01', 1, k_match),
            _rep_slot('ss2', 'Tessa', '[2026-04-01] Tessa: Cooked soup near camp before dusk notes notes.', '2026-04-01', 2, k_match),
            _rep_slot('ss3', 'Gavin', '[2026-04-01] Gavin: Read a book indoors.', '2026-04-01', 3, k_match),
        )
        rs_single = net.forward_read(torch.ones(24), DualTrackBankView(same_sess, {}, {}, {}, -1),
                                     query_text='Where has Tessa camped by the waterfall?')
        self.assertLessEqual(len(prepare_active_slots(rs_single, art, torch.device('cpu'))[1]), 2)

        cross_sess = (
            _rep_slot('cs0', 'Tessa', '[2026-04-01] Tessa: We camped at Ferncliff Ridge.', '2026-04-01', 0, k_match),
            _rep_slot('cs1', 'Tessa', '[2026-06-01] Tessa: We camped at Mirror Fjord.', '2026-06-01', 1, k_match),
            _rep_slot('cs2', 'Tessa', '[2026-08-01] Tessa: We camped at Aspen Hollow.', '2026-08-01', 2, k_match),
            _rep_slot('cs3', 'Gavin', '[2026-09-01] Gavin: We camped at Cedar Flats.', '2026-09-01', 3, k_match),
        )
        cross_view = DualTrackBankView(cross_sess, {}, {}, {}, -1)
        rs_cross = net.forward_read(torch.ones(24), cross_view, query_text='Where has Tessa camped?')
        self.assertNotIn('cs3', rs_cross['coarse_candidates'])
        _, chosen_cross = prepare_active_slots(rs_cross, art, torch.device('cpu'))
        _, _, audit_cross = route_and_act(torch.ones(24), torch.ones(1, 1, 24), cross_view, 'current_norm', art, read_state=rs_cross)
        self.assertEqual(set(chosen_cross), {'cs0', 'cs1', 'cs2'})
        self.assertEqual(audit_cross.selected_ids, chosen_cross)
        mix_expected = (rs_cross['head_weights'] @ rs_cross['pi']).detach().tolist()
        for rec, w_exp in zip(rs_cross['records'], mix_expected, strict=True):
            self.assertAlmostEqual(audit_cross.pi_weights[rec.meta.slot_id], w_exp, places=6)

    def test_plan0125_compound_mask_zero_release_checkpoint_idempotence_and_strict_eval(self):
        from torch.nn import functional as F
        from torch.utils.checkpoint import checkpoint
        from rolling.hyper_bridge import equivariant_slot_delta
        from rolling.hyper_train import (
            HyperTrainConfig, SyntheticEpisode, _chunk_truth_span_mask, build_dev_pairs, build_training_worlds,
            eval_hyperbridge_dev_pairs,
        )

        # 1. Compound-identifier (span_mask, begin_mask) preserves all internal -_./:%# connectors & onset-only begin
        class _ConnTok:
            is_fast = True
            def __call__(self, text, **kw):
                parts = list(re.finditer(r' ?[A-Za-z0-9]+|[-_./:%#]|.', text))
                return dict(input_ids=[1 + (sum(ord(c) for c in m.group(0)) % 250) for m in parts],
                            offset_mapping=[(m.start(), m.end()) for m in parts])
            def decode(self, ids, **kw):
                return ''

        ctok = _ConnTok()
        for chunk, truth in (
            ('Tag is VTX-310_r1/v2.1.', 'VTX-310_r1/v2.1'),
            ('Rate is 42.5%.', '42.5%'),
            ('Sig is SIG:10#m3_b1.', 'SIG:10#m3_b1'),
        ):
            enc = ctok(chunk, add_special_tokens=False, return_offsets_mapping=True)
            smask, bmask, *_ = _chunk_truth_span_mask(ctok, chunk, truth, len(enc['input_ids']), True)
            c0, c1 = chunk.index(truth), chunk.index(truth) + len(truth)
            want = [i for i, (a, b) in enumerate(enc['offset_mapping']) if b > a and b > c0 and a < c1]
            self.assertGreaterEqual(len(want), 4)
            self.assertEqual([i for i, v in enumerate(smask.tolist()) if v > 0.5], want)
            self.assertEqual([i for i, v in enumerate(bmask.tolist()) if v > 0.5], [want[0]])
        z_s, z_b, *_ = _chunk_truth_span_mask(ctok, 'Tag is VTX-310_r1/v2.1.', 'VTX-310_r1/v2.1', 8, False)
        self.assertEqual((float(z_s.sum()), float(z_b.sum())), (0.0, 0.0))

        # 2. END_SPAN zero-injection release, tightened 0.10 phi_ar_delta, and no dead beta_eos/e_eos
        torch.manual_seed(125)
        net = HyperBridgeNet(16, 24, n_layers=4, tap_layers=(1, 3), hook_layers=(2, 3),
                             rank_shared=4, rank_slot=2, key_dim=8, d_model=16, read_heads=2)
        self.assertFalse(hasattr(net, 'beta_eos'))
        self.assertFalse(hasattr(net, 'e_eos'))
        self.assertFalse(hasattr(net, 'u_ortho'))
        with torch.no_grad():
            net.phi_ar_delta.fill_(10.0)
        phi_eff = net.effective_phi_ar(net.phi_ar)
        phi_want = F.normalize(net.phi_ar + 0.10 * torch.tanh(net.phi_ar_delta), dim=-1)
        torch.testing.assert_close(phi_eff, phi_want, atol=1e-6, rtol=1e-6)
        with torch.no_grad():
            net.next_salience.weight.zero_()
            net.next_salience.bias.fill_(-12.0)
            net.next_salience.weight[0, 0] = 24.0
        taps = {1: torch.zeros(5, 16), 3: torch.zeros(5, 16)}
        with torch.no_grad():
            net.eq_pos_emb.zero_()
            net.eq_bi_conv.weight.zero_()
            net.eq_bi_conv.bias.zero_()
            net.eq_bi_attn.in_proj_weight.zero_()
            net.eq_bi_attn.in_proj_bias.zero_()
            net.eq_bi_attn.out_proj.weight.zero_()
            net.eq_bi_attn.out_proj.bias.zero_()
            net.tok_cond.weight.zero_()
            net.tok_cond.bias.zero_()
            net.tap_proj['1'].weight.zero_()
            net.tap_proj['1'].bias.zero_()
            net.tap_proj['3'].weight.zero_()
            net.tap_proj['3'].bias.zero_()
            net.tap_proj['1'].weight[0, 0] = 4.0
            net.tap_proj['3'].weight[0, 0] = 4.0
            taps[1][1:3, 0] = 1.0
            taps[3][1:3, 0] = 1.0
        e_tok = F.normalize(torch.randn(5, 16), dim=-1)
        dp_top = torch.randn(5, 24)
        enc_r = net.encode_chunk_equivariant(taps, SlotMeta('r0', 'ctx_stream', 'm0', 1, 1, (0, 5), 0), e_tok, dp_top)
        self.assertIn('s_begin', enc_r)
        # The value span ends at token 2 even though later nonsalient content remains in the slot.
        torch.testing.assert_close(enc_r['s_next'][1:3], torch.ones(2), atol=1e-6, rtol=0)
        self.assertEqual(float(enc_r['ar_next'][2].detach().abs().max()), 0.0)
        torch.testing.assert_close(enc_r['ar_keys'][2].detach().norm(), torch.ones(()), atol=1e-6, rtol=0)
        # The terminal shift sentinel also leaves the final chunk continuation at exact zero.
        self.assertEqual(float(enc_r['ar_next'][-1].detach().abs().max()), 0.0)

        # 3. torch.utils.checkpoint bit-exact forward/backward idempotence + lex_enabled=False isolation
        torch.manual_seed(126)
        net_cp = HyperBridgeNet(16, 24, n_layers=4, tap_layers=(1, 3), hook_layers=(2, 3),
                                rank_shared=4, rank_slot=2, key_dim=8, d_model=16, read_heads=2)
        x_in = torch.randn(1, 4, 24, requires_grad=True)
        p_t, q_t, g_t = torch.randn(4, 2), torch.randn(4, 2), torch.randn(2)
        v_lex, v_ctx = torch.randn(2, 16), torch.randn(2, 16)
        eq_q, eq_gl, eq_gc = torch.randn(2, 4, 2), torch.randn(2, 2), torch.randn(2, 2)
        ar_k, ar_n = torch.randn(5, net_cp.d_ar), torch.randn(5, 16)
        for pos_i in (0, 1):
            for lex_flag in (True, False):
                def _run(xin, _pos=pos_i, _lex=lex_flag):
                    return equivariant_slot_delta(
                        net_cp, _pos, xin, p=p_t, q=q_t, g=g_t, v_lex=v_lex, v_ctx=v_ctx,
                        eq_q=eq_q, eq_g_lex=eq_gl, eq_g_ctx=eq_gc, ar_keys=ar_k, ar_next=ar_n,
                        lex_enabled=_lex,
                    )
                x1 = x_in.detach().clone().requires_grad_(True)
                net_cp.zero_grad(set_to_none=True)
                y1 = _run(x1)
                y1.square().sum().backward()
                gx1 = x1.grad.detach().clone()
                gp1 = {n: None if p.grad is None else p.grad.detach().clone() for n, p in net_cp.named_parameters()}
                x2 = x_in.detach().clone().requires_grad_(True)
                net_cp.zero_grad(set_to_none=True)
                y2 = checkpoint(_run, x2, use_reentrant=False)
                y2.square().sum().backward()
                self.assertTrue(torch.equal(y1.detach(), y2.detach()))
                self.assertTrue(torch.equal(gx1, x2.grad.detach()))
                for n, p in net_cp.named_parameters():
                    if gp1[n] is None:
                        self.assertIsNone(p.grad)
                    else:
                        self.assertTrue(torch.equal(gp1[n], p.grad.detach()))
        with torch.no_grad():
            y_nolex_a = equivariant_slot_delta(
                net_cp, 1, x_in.detach(), p=p_t, q=q_t, g=g_t, v_lex=v_lex, v_ctx=v_ctx,
                eq_q=eq_q, eq_g_lex=eq_gl, eq_g_ctx=eq_gc, ar_keys=ar_k, ar_next=ar_n, lex_enabled=False,
            )
            y_nolex_b = equivariant_slot_delta(
                net_cp, 1, x_in.detach(), p=p_t, q=q_t, g=g_t, v_lex=v_lex * 100.0, v_ctx=v_ctx,
                eq_q=eq_q, eq_g_lex=eq_gl, eq_g_ctx=eq_gc, ar_keys=ar_k, ar_next=ar_n * 100.0, lex_enabled=False,
            )
            y_lex_on = equivariant_slot_delta(
                net_cp, 1, x_in.detach(), p=p_t, q=q_t, g=g_t, v_lex=v_lex * 100.0, v_ctx=v_ctx,
                eq_q=eq_q, eq_g_lex=eq_gl, eq_g_ctx=eq_gc, ar_keys=ar_k, ar_next=ar_n * 100.0, lex_enabled=True,
            )
        self.assertTrue(torch.equal(y_nolex_a, y_nolex_b))
        self.assertFalse(torch.equal(y_nolex_a, y_lex_on))

        # 4. Strict eval_hyperbridge_dev_pairs rejects repeated output "6101 6101" & records avg_first_div_step
        class _ScriptTok(TinyTokenizer):
            is_fast, eos_token_id = True, 0
            def encode(self, text, **kw):
                return [1 + (ord(c) % 250) for c in str(text)] or [1]
            def decode(self, ids, **kw):
                return ''.join(chr(int(i) - 1) for i in ids if int(i) > 0)
            def __call__(self, text, **kw):
                return dict(input_ids=self.encode(text), offset_mapping=[(i, i + 1) for i in range(len(text))])

        class _ScriptLM(TinyQwen):
            def __init__(self, tok, replies):
                super().__init__()
                self.model.layers = nn.ModuleList(list(self.model.layers)[:4])
                self.lm_head = nn.Linear(64, 256)
                with torch.no_grad():
                    self.lm_head.weight.zero_()
                    self.lm_head.bias.zero_()
                    self.lm_head.bias[tok.encode('6')[0]] = 1.
                self._tok = tok
                self._replies = list(replies)
            def forward(self, input_ids, attention_mask=None, **kw):
                return super().forward(input_ids, **kw)
            def generate(self, input_ids, max_new_tokens=24, **kw):
                self._last_max_new = max_new_tokens
                reply = self._replies.pop(0)
                tail = self._tok.encode(reply) + [0]
                return torch.cat((input_ids, torch.tensor([tail], dtype=input_ids.dtype)), dim=1)

        s_tok = _ScriptTok()
        ep_a = SyntheticEpisode('p125-strict', 'A', 'KB_OMEGA', ('Unit alpha port is 6101.',), 'Port?', '6101', '6102', (0,))
        ep_b = SyntheticEpisode('p125-strict', 'B', 'KB_OMEGA', ('Unit alpha port is 6102.',), 'Port?', '6102', '6101', (0,))
        net_ev = HyperBridgeNet(64, 128, n_layers=4, tap_layers=(0, 1), hook_layers=(2, 3),
                                rank_shared=4, rank_slot=2, key_dim=8, d_model=16, read_heads=2).eval()
        art_ev = ProviderHyperArtifact(net_ev)
        cfg_ev = HyperTrainConfig(hook_layers=(2, 3), tap_layers=(0, 1), output_dir=Path('.'),
                                  rank_shared=4, rank_slot=2, key_dim=8, d_model=16, read_heads=2)
        lm_repeat = _ScriptLM(s_tok, ['6101 6101', '6102']).eval()
        row_rep, _ = eval_hyperbridge_dev_pairs(art_ev, cfg_ev, lm_repeat, s_tok, (ep_a, ep_b))
        self.assertEqual(lm_repeat._last_max_new, 24)
        self.assertEqual(row_rep['free_CF_PairAcc'], 0.0)
        self.assertEqual(row_rep['free_world_exact_acc'], 0.5)
        self.assertEqual((row_rep['tf_step0_acc'], row_rep['tf_step1plus_acc']), (1., 0.))
        self.assertEqual(row_rep['first_div_hist'], {'4': 1, 'exact': 1})
        self.assertEqual([(s['world'], s['truth'], s['generation']) for s in row_rep['sample_generations']],
                         [('A', '6101', '6101 6101'), ('B', '6102', '6102')])
        self.assertEqual(row_rep['avg_first_div_step'], 4.0)
        lm_exact = _ScriptLM(s_tok, ['6101', '6102']).eval()
        row_ex, _ = eval_hyperbridge_dev_pairs(art_ev, cfg_ev, lm_exact, s_tok, (ep_a, ep_b))
        self.assertEqual(row_ex['free_CF_PairAcc'], 1.0)
        self.assertEqual(row_ex['avg_first_div_step'], 4.0)

        # 5. Synthetic multi-segment identifier & bilingual causal episodes exist and pass isolation
        worlds = build_training_worlds(repeats=1)
        val, dev = build_dev_pairs('val'), build_dev_pairs('dev')
        self.assertEqual(len({ep.pair_id for ep in val}), 16)
        self.assertTrue({ep.question for ep in val}.isdisjoint(ep.question for ep in dev))
        self.assertTrue({ep.question for ep in worlds}.isdisjoint(ep.question for ep in (*val, *dev)))
        self.assertTrue(any(ep.truth.startswith('正式规定值是 ') for ep in worlds))
        self.assertTrue(any(ep.truth.startswith('The approved value is ') for ep in worlds))
        compound = [e for e in worlds if '-compound-' in e.pair_id]
        causal = [e for e in worlds if '-causal-' in e.pair_id]
        self.assertEqual(len(compound), 6)
        self.assertEqual(len(causal), 4)
        joined_truth = ''.join(e.truth for e in compound)
        for ch in '-_./:%#':
            self.assertIn(ch, joined_truth)

    def test_plan0127_joint_null_start_continue_and_zero_shot_projection(self):
        from torch.nn import functional as F
        from rolling.hyper_bridge import equivariant_slot_delta

        torch.manual_seed(127)
        net = HyperBridgeNet(8, 8, n_layers=2, tap_layers=(0, 1), hook_layers=(1,),
                             rank_shared=2, rank_slot=1, key_dim=4, d_model=4, read_heads=1)
        with torch.no_grad():
            net.u.zero_()
            net.v.zero_()
            net.temp_ar.fill_(30.0)
            net.tau_ar.fill_(0.18)

        x = torch.randn(1, 8)
        x_hat = x / x.square().mean(dim=-1, keepdim=True).clamp_min(1e-8).sqrt()
        with torch.no_grad():
            net.u[0, 0].copy_(F.normalize(x_hat[0], dim=0))
        p, q, g = torch.zeros(2, 1), torch.zeros(2, 1), torch.zeros(1)
        v_lex, v_ctx = torch.full((1, 8), 2.0), torch.ones(1, 8)
        eq_q = torch.zeros(1, 2, 1)
        eq_q[0, 0, 0] = 1.0
        eq_g_lex, eq_g_ctx = torch.ones(1, 1), torch.zeros(1, 1)
        phi = net.effective_phi_ar(x)
        q_ar = F.normalize(x_hat @ phi.T, dim=-1)

        def apply(key, next_value, bias, *, lex_enabled=True):
            with torch.no_grad():
                net.start_bias.fill_(bias)
            aux = []
            result = equivariant_slot_delta(
                net, 0, x, p=p, q=q, g=g, v_lex=v_lex, v_ctx=v_ctx, eq_q=eq_q,
                eq_g_lex=eq_g_lex, eq_g_ctx=eq_g_ctx, ar_keys=key, ar_next=next_value,
                lex_enabled=lex_enabled, aux_out=aux,
            )
            return result, aux[0]['ar_logits']

        null_delta, null_logits = apply(torch.zeros(1, net.d_ar), torch.ones(1, 8), -10.0)
        self.assertEqual(int(null_logits.argmax(dim=-1)[0]), 0)
        torch.testing.assert_close(null_delta, torch.zeros_like(null_delta), atol=1e-7, rtol=0)

        start_delta, start_logits = apply(torch.zeros(1, net.d_ar), torch.zeros(1, 8), 10.0)
        self.assertEqual(int(start_logits.argmax(dim=-1)[0]), 1)
        self.assertGreater(float(start_delta.detach().norm()), 0.0)

        continue_delta, continue_logits = apply(q_ar.detach(), torch.full((1, 8), 3.0), -10.0)
        self.assertEqual(int(continue_logits.argmax(dim=-1)[0]), 2)
        self.assertGreater(float(continue_delta.detach().norm()), 0.0)
        torch.testing.assert_close(continue_logits[0, 2] / net.temp_ar, torch.ones(()), atol=1e-5, rtol=0)

        dropped_delta, dropped_logits = apply(q_ar.detach(), torch.full((1, 8), 3.0), -10.0,
                                               lex_enabled=False)
        torch.testing.assert_close(dropped_delta, torch.zeros_like(dropped_delta), atol=1e-7, rtol=0)
        torch.testing.assert_close(dropped_logits, continue_logits)

        taps = {0: torch.randn(2, 8), 1: torch.randn(2, 8)}
        e_tok, dp_top = torch.randn(2, 8), torch.randn(2, 8)
        encoded = net.encode_chunk_equivariant(
            taps, SlotMeta('p127', 'ctx_stream', 'm127', 1, 1), e_tok, dp_top,
        )
        dp_hat = dp_top / dp_top.square().mean(dim=-1, keepdim=True).clamp_min(1e-8).sqrt()
        expected_keys = F.normalize(dp_hat @ net.effective_phi_ar(dp_hat).T, dim=-1)
        encoded_key = encoded['ar_keys'][-1:].detach()
        torch.testing.assert_close(encoded_key[0], expected_keys[-1], atol=1e-6, rtol=1e-6)
        unseen_query = torch.randn(1, 8)
        unseen_hat = unseen_query / unseen_query.square().mean(dim=-1, keepdim=True).clamp_min(1e-8).sqrt()
        expected_query = F.normalize(unseen_hat @ net.effective_phi_ar(unseen_query).T, dim=-1)
        unseen_aux = []
        equivariant_slot_delta(
            net, 0, unseen_query, p=p, q=q, g=g, v_lex=v_lex, v_ctx=v_ctx, eq_q=eq_q,
            eq_g_lex=eq_g_lex, eq_g_ctx=eq_g_ctx, ar_keys=encoded_key,
            ar_next=torch.full((1, 8), 3.0), aux_out=unseen_aux,
        )
        expected_cosine = expected_query @ encoded_key.T
        torch.testing.assert_close(
            unseen_aux[0]['ar_logits'][0, 2] / net.temp_ar, expected_cosine[0, 0], atol=1e-6, rtol=1e-6,
        )


class Plan0127ReaderSearchContracts(unittest.TestCase):
    @torch.no_grad()
    def test_plan0133_two_step_antirepeat_worst_token_greedy_and_steps_b_default(self):
        from rolling.hyper_train import _val_selection_score, training_objective

        net = HyperBridgeNet(8, 8, n_layers=2, tap_layers=(0,), hook_layers=(1,), rank_shared=2,
                             rank_slot=1, key_dim=4, d_model=4, read_heads=1)
        net.next_salience.weight.zero_()
        net.next_salience.bias.fill_(20.)
        basis = torch.eye(4, 8)
        meta = SlotMeta('p133', 'ctx_stream', 'm0', 1, 1)
        for ids in ([0, 1, 2, 3], [0, 1, 0], [0, 1, 1]):
            with self.subTest(span=ids):
                tokens = basis[ids]
                encoded = net.encode_chunk_equivariant({0: tokens}, meta, tokens, tokens)
                transition = encoded['ar_next'][1]
                self.assertGreater(float(transition @ tokens[2]), 1.0)
                if len(ids) == 4:
                    self.assertLessEqual(float(transition @ tokens[1]), -0.7)
                    self.assertLessEqual(float(transition @ tokens[0]), -0.25)

        targets = torch.zeros(6, dtype=torch.long)
        teacher = (targets[:, None], torch.zeros(6, 1), torch.zeros(6))
        labels = dict(action=0, read_target=None, coarse_positive=(), override=torch.tensor([-1]), span=None)
        logits = torch.tensor([[2., 0.]]).repeat(6, 1)
        greedy = []
        for target_logit in (0., 2.):
            logits[-1, 0] = target_logit
            _, terms = training_objective(logits, targets, teacher, dict(action=torch.zeros(5)), labels)
            greedy.append(float(terms['greedy']))
        self.assertGreater(greedy[0] - greedy[1], 1.5 / len(targets))
        early = dict(CF_PairAcc=1.0, free_CF_PairAcc=0.4375, free_world_exact_acc=0.59375,
                     tf_step1plus_acc=0.88, mean_margin=26.7)
        later = dict(CF_PairAcc=1.0, free_CF_PairAcc=0.4375, free_world_exact_acc=0.75,
                     tf_step1plus_acc=0.94, mean_margin=31.2)
        self.assertGreater(_val_selection_score(later), _val_selection_score(early))

    def test_search_intent_and_speaker_cleaning(self):
        from rolling.hyper_bridge import ACTION_NAMES, HyperBridgeNet, ProviderHyperArtifact, predict_action

        net = HyperBridgeNet(8, 16, n_layers=4, tap_layers=(0,), hook_layers=(2,), rank_shared=2,
                             rank_slot=1, key_dim=4, d_model=8, read_heads=2)
        with torch.no_grad():
            for parameter in net.parameters():
                parameter.zero_()
            net.action_head.bias[ACTION_NAMES.index('SEARCH')] = 10.0
        artifact = ProviderHyperArtifact(net)

        class Tokenizer:
            def decode(self, ids):
                if ids and int(ids[0]) == 3:
                    return '  “Mini Cooper”?!  '
                return '小明' if ids and int(ids[0]) == 2 else 'Alice'

        def predict(query, token=1, speakers=('Alice',)):
            return predict_action(
                torch.zeros(8), artifact, user_token_hiddens=torch.zeros(1, 8), user_tokens=[token],
                tokenizer=Tokenizer(), query_text=query, seen_speakers=speakers,
            )

        self.assertEqual(predict('Tell me about Alice violin').action, 'DIRECT')
        quoted = predict('Please quote “Mini Cooper” from Alice.', speakers=iter(('Alice',)))
        self.assertEqual(quoted.action, 'SEARCH')
        self.assertEqual(quoted.phrase, 'Mini Cooper')
        self.assertEqual(predict('Please quote “Alice”.').action, 'DIRECT')
        self.assertEqual(predict('When did Alice play the violin?', speakers=('Alice Chen',)).phrase, 'play violin')
        self.assertEqual(predict("What's Alice's violin?").action, 'DIRECT')
        self.assertEqual(predict('How many did Alice say?').action, 'DIRECT')
        self.assertEqual(predict('小明什么时候？', token=2, speakers=('小明',)).action, 'DIRECT')
        self.assertEqual(predict('之前跟我讲过小明？', token=2, speakers=('小明',)).action, 'DIRECT')

        with torch.no_grad():
            net.time_head.bias[1] = 10.0
        self.assertEqual(predict('Tell me about Alice violin').action, 'SEARCH')
        with torch.no_grad():
            net.action_head.bias.zero_()
            net.action_head.bias[ACTION_NAMES.index('COUNT')] = 10.0
        counted = predict('How many did Alice say?', token=3)
        self.assertEqual(counted.action, 'COUNT')
        self.assertEqual(counted.phrase, 'Mini Cooper')
        for invalid in ('Alice', b'Alice', None, ('Alice', 2)):
            with self.assertRaisesRegex(TypeError, 'seen_speakers must be a collection of strings'):
                predict_action(torch.zeros(8), artifact, seen_speakers=invalid)

    def test_clause_speaker_selection_and_missing_topical_anchor(self):
        from rolling.hyper_bridge import HyperBridgeNet, SlotMeta, SlotRecord

        net = HyperBridgeNet(16, 24, n_layers=4, tap_layers=(1,), hook_layers=(2,), rank_shared=2,
                             rank_slot=1, key_dim=8, d_model=8, read_heads=2)
        with torch.no_grad():
            for parameter in net.parameters():
                parameter.zero_()
            net.lex_weight.fill_(4.0)
            net.override_head.bias.copy_(torch.tensor([10.0, -10.0]))
        empty_q8 = torch.zeros(1, 2, 1, dtype=torch.int8)
        unit_scale = torch.ones(1, 1, 1)

        def record(slot_id, subject, claim, order):
            meta = SlotMeta(slot_id, 'ctx_stream', slot_id, order + 1, order + 1, seq_order=order,
                            subject_id=subject, claim_text=claim, session_key=f'session-{order}')
            return SlotRecord(meta, torch.ones(4, 8), torch.zeros(64), empty_q8, empty_q8,
                              unit_scale, unit_scale, torch.ones(1, 1))

        slots = (
            record('alice', 'Alice', '[2026-01-01] Alice: I love your violin, but I play the cello.', 0),
            record('bob', 'Bob', '[2026-01-01] Bob: I play piano.', 1),
        )
        view = DualTrackBankView(slots, {}, {}, {}, -1)
        bob_violin = net.forward_read(torch.ones(16), view, query_text='Bob violin')
        self.assertIn('alice', bob_violin['coarse_candidates'])
        self.assertEqual(net.forward_read(torch.ones(16), view, query_text='Alice cello')['coarse_candidates'], ('alice',))
        self.assertEqual(net.forward_read(torch.ones(16), view, query_text='Alice violin')['coarse_candidates'], ())
        self.assertIn('alice', net.forward_read(torch.ones(16), view, query_text='Alice zebra')['coarse_candidates'])

        question_slots = (
            record('question', 'Alice', '[2026-01-01] Alice: Do you play cello and violin?', 0),
            slots[1],
        )
        question_read = net.forward_read(
            torch.ones(16), DualTrackBankView(question_slots, {}, {}, {}, -1), query_text='Bob cello',
        )
        self.assertEqual(question_read['coarse_candidates'], ('bob',))

        bilingual_slots = (
            record('alice_cn', 'Alice', '[2026-01-01] Alice: 我喜欢你的吉他，而且我弹钢琴。', 0),
            record('bob_cn', 'Bob', '[2026-01-01] Bob: 我听摇滚乐。', 1),
        )
        bilingual_view = DualTrackBankView(bilingual_slots, {}, {}, {}, -1)
        self.assertEqual(
            net.forward_read(torch.ones(16), bilingual_view, query_text='Alice 吉他')['coarse_candidates'], (),
        )
        self.assertIn(
            'alice_cn', net.forward_read(torch.ones(16), bilingual_view, query_text='Bob 吉他')['coarse_candidates'],
        )

    def test_plan0129_smooth_subthreshold_span_end_and_stateless_start_q(self):
        from torch.nn import functional as F
        from rolling.hyper_bridge import equivariant_slot_delta

        net = HyperBridgeNet(16, 24, n_layers=4, tap_layers=(1, 3), hook_layers=(2, 3),
                             rank_shared=4, rank_slot=2, key_dim=8, d_model=16, read_heads=2)
        with torch.no_grad():
            for mod in (net.tap_proj['1'], net.tap_proj['3'], net.eq_bi_conv, net.tok_cond):
                for p in mod.parameters():
                    p.zero_()
            for p in net.eq_bi_attn.parameters():
                p.zero_()
            net.eq_pos_emb.copy_(torch.eye(16, 16).repeat(16, 1))
            net.next_salience.bias.zero_()
            net.next_salience.weight.zero_()
            # Raw logits [3.0, 2.5, -0.32, -4.0] after _rms_norm (scale=4 on 16-dim one-hot) -> sigmoid ~ [0.953, 0.924, 0.421, 0.018]
            for idx, logit_val in enumerate((3.0, 2.5, -0.32, -4.0)):
                net.next_salience.weight[0, idx] = logit_val * 0.25
        taps = {1: torch.ones(4, 16), 3: torch.ones(4, 16)}
        e_tok = torch.eye(4, 16)
        dp_top = torch.randn(4, 24)
        enc = net.encode_chunk_equivariant(
            taps, SlotMeta('p129', 'ctx_stream', 'm0', 1, 1, (0, 10), 0, claim_text='port 657,'), e_tok, dp_top,
        )
        s_n = enc['s_next'].detach()
        self.assertGreater(float(s_n[1]), 0.80)
        self.assertGreater(float(s_n[2]), 0.25)
        self.assertLess(float(s_n[2]), 0.49)
        self.assertLess(float(s_n[3]), 0.05)
        # Token 1 ('5') must preserve transition toward sub-threshold final digit token 2 ('7')
        self.assertGreater(float(enc['ar_next'][1].detach().norm()), 0.25)
        self.assertGreater(float(F.cosine_similarity(enc['ar_next'][1].detach(), e_tok[2], dim=0)), 0.85)
        # Final digit token 2 ('7') must keep active release key (>0.99) and exact zero ar_next release,
        # while post-span punctuation token 3 (',') stays suppressed (<0.02)
        self.assertGreater(float(enc['ar_keys'][2].detach().norm()), 0.99)
        self.assertAlmostEqual(float(enc['ar_next'][2].detach().norm()), 0.0, places=6)
        self.assertLess(float(enc['ar_keys'][3].detach().norm()), 0.02)

        # Stateless start_q separates onset pre-activation from continuation pre-activation
        with torch.no_grad():
            net.start_q.weight.zero_()
            net.start_q.weight[0, 0] = 8.0
            net.start_bias.fill_(-0.15)
            net.tau_ar.fill_(0.28)
        x_pair = torch.zeros(1, 2, 24)
        x_pair[0, 0, 0] = 5.0
        x_pair[0, 1, 0] = -5.0
        aux_pair, aux_last = [], []
        out_pair = equivariant_slot_delta(
            net, 1, x_pair, p=torch.zeros(4, 2), q=torch.zeros(4, 2), g=torch.zeros(2),
            v_lex=e_tok[:2], v_ctx=torch.zeros(2, 16), eq_q=torch.zeros(2, 4, 2),
            eq_g_lex=torch.zeros(2, 2), eq_g_ctx=torch.zeros(2, 2),
            ar_keys=torch.zeros(4, net.d_ar), ar_next=torch.zeros(4, 16), aux_out=aux_pair,
        )
        out_last = equivariant_slot_delta(
            net, 1, x_pair[:, 1:, :], p=torch.zeros(4, 2), q=torch.zeros(4, 2), g=torch.zeros(2),
            v_lex=e_tok[:2], v_ctx=torch.zeros(2, 16), eq_q=torch.zeros(2, 4, 2),
            eq_g_lex=torch.zeros(2, 2), eq_g_ctx=torch.zeros(2, 2),
            ar_keys=torch.zeros(4, net.d_ar), ar_next=torch.zeros(4, 16), aux_out=aux_last,
        )
        logits_pair = aux_pair[0]['ar_logits'][0]
        self.assertGreater(float(logits_pair[0, 1]), float(logits_pair[0, 0]))
        self.assertGreater(float(logits_pair[1, 0]), float(logits_pair[1, 1]))
        torch.testing.assert_close(out_pair[:, 1:, :], out_last, atol=1e-5, rtol=1e-5)

    def test_plan0135_bounded_base_lead_anchor_multifact_and_null_supervision(self):
        from time import perf_counter
        from torch.nn import functional as F
        from rolling.hyper_bridge import equivariant_slot_delta
        from rolling.hyper_train import (
            HyperTrainConfig, SyntheticEpisode, _train_single_core, build_training_worlds,
            cache_training_episodes, training_objective,
        )

        # 1. Spectrally capped base_op (via thin_qr_cap_operator <= sqrt(d_in / R) * gamma * rms_x) and exact 0.0 at zero
        torch.manual_seed(135)
        net = HyperBridgeNet(16, 24, n_layers=4, tap_layers=(1, 3), hook_layers=(2, 3),
                             rank_shared=4, rank_slot=2, key_dim=8, d_model=16, read_heads=2, gamma=1.0)
        x = torch.randn(1, 3, 24)
        rms_x = x.square().mean(dim=-1, keepdim=True).clamp_min(1e-8).sqrt()
        p, q, g = torch.randn(4, 2), torch.randn(4, 2), torch.randn(2)
        g_cap, _ = thin_qr_cap_operator(net.u[0], net.v[0], p * 1e4, q * 1e4, g * 1e4, net.gamma)
        z_v, z_q, z_g = torch.zeros(2, 16), torch.zeros(2, 4, 2), torch.zeros(2, 2)
        z_k, z_n = torch.zeros(4, net.d_ar), torch.zeros(4, 16)
        with torch.no_grad():
            y_big = equivariant_slot_delta(
                net, 0, x, p=p * 1e4, q=q * 1e4, g=g_cap, v_lex=z_v, v_ctx=z_v,
                eq_q=z_q, eq_g_lex=z_g, eq_g_ctx=z_g, ar_keys=z_k, ar_next=z_n,
            )
            y_zero = equivariant_slot_delta(
                net, 0, x, p=torch.zeros_like(p), q=torch.zeros_like(q), g=torch.zeros_like(g),
                v_lex=z_v, v_ctx=z_v, eq_q=z_q, eq_g_lex=z_g, eq_g_ctx=z_g, ar_keys=z_k, ar_next=z_n,
            )
        y_big_rms = y_big.square().mean(dim=-1, keepdim=True).sqrt()
        base_env = (net.u.shape[-1] / max(1, net.rank_shared)) ** 0.5
        self.assertTrue(torch.isfinite(y_big).all())
        self.assertTrue((y_big_rms <= base_env * net.gamma * rms_x + 1e-5).all())
        self.assertTrue((y_big_rms > 0.10 * net.gamma * rms_x).all())
        self.assertTrue(torch.equal(y_zero, torch.zeros_like(y_zero)))

        # 2. Pre-span context u-1=1 key suppression (key_gate < 0.02 prevents Markov re-entry loop) while interior u=2 activates
        with torch.no_grad():
            for mod in (net.tap_proj['1'], net.tap_proj['3'], net.eq_bi_conv, net.tok_cond, net.eq_bi_attn):
                for param in mod.parameters():
                    param.zero_()
            net.eq_pos_emb.copy_(torch.eye(16, 16).repeat(16, 1))
            for head in (net.next_salience, net.begin_salience):
                head.weight.zero_()
                head.bias.fill_(-4.0)
                head.weight[0, 2] = 2.0
        e_tok = torch.eye(5, 16)
        enc = net.encode_chunk_equivariant(
            {1: torch.ones(5, 16), 3: torch.ones(5, 16)},
            SlotMeta('p135', 'ctx_stream', 'm0', 1, 1, (0, 10), 0, claim_text='Bay M-11.'),
            e_tok, torch.randn(5, 24),
        )
        self.assertGreater(float(enc['s_begin'][2]), 0.85)
        self.assertGreater(float(enc['s_next'][2]), 0.85)
        self.assertLess(float(enc['s_next'][1]), 0.05)
        self.assertLess(float(enc['ar_keys'][1].detach().norm()), 0.02)
        self.assertGreater(float(enc['ar_keys'][2].detach().norm()), 0.90)
        self.assertLess(float(enc['ar_keys'][-1].detach().norm()), 0.02)
        self.assertEqual(float(enc['ar_next'][-1].detach().abs().max()), 0.0)

        # 3. 808-episode density + deduplicated proper nouns + trainable (net.u, net.v) + non-pointer abstention
        worlds = build_training_worlds(repeats=1)
        worlds_8 = build_training_worlds(repeats=8)
        self.assertEqual(len(worlds_8), 808)
        self.assertEqual(len([e for e in worlds if '-compound-' in e.pair_id]), 6)
        self.assertEqual(len([e for e in worlds if '-causal-' in e.pair_id]), 4)
        self.assertTrue(any(e.extra_pointer_values for e in worlds))
        self.assertTrue(any(e.pointer_value and e.truth != e.pointer_value and e.pointer_value in e.truth for e in worlds))
        self.assertTrue(all('Fernwick' not in ' '.join(e.chunks) and '岑月禾' not in ' '.join(e.chunks)
                            for e in worlds_8))

        class _FastTok(TinyTokenizer):
            is_fast, eos_token_id = True, 0
            def __call__(self, text, **kw):
                parts = list(re.finditer(r'\w+|[^\s\w]', text))
                return dict(input_ids=[self.vocab.setdefault(m.group(0), 1 + len(self.vocab) % 254) for m in parts],
                            offset_mapping=[(m.start(), m.end()) for m in parts])

        class _MaskTinyQwen(TinyQwen):
            def forward(self, input_ids, attention_mask=None, **kw):
                return super().forward(input_ids, **kw)

        model = _MaskTinyQwen()
        model.model.layers = nn.ModuleList(list(model.model.layers)[:4])
        model.eval().requires_grad_(False)
        tok = _FastTok()
        mf_ep = SyntheticEpisode('p135-mf', 'A', 'CTX_STREAM',
                                 ('0. Tag of Nora is KTR205.\n1. Tag of Bram is H418.',),
                                 'Tag of Bram?', 'H418', 'KTR205', (0,),
                                 pointer_value='H418', extra_pointer_values=('KTR205',))
        np_ep = SyntheticEpisode('p135-np', 'A', 'KB_OMEGA',
                                 ('Bench column drifts during altitude run.',),
                                 'Altitude behavior?', 'must pause logging because column drifts',
                                 'continues logging', (0,))
        hist_ep = SyntheticEpisode('p137-hist', 'A', 'CTX_STREAM',
                                   ('0. Tag of Nora is KTR205.\n1. Tag of Bram is H418.',),
                                   'Both tags in order?', 'KTR205 H418', 'H418 KTR205', (0,),
                                   pointer_value='KTR205', extra_pointer_values=('H418',))
        null_ep = SyntheticEpisode('p138-null', 'A', 'KB_OMEGA',
                                   ('Team Alpha is based in Alderbay.',),
                                   'Where is Team Beta based?', 'unknown in library', '', ())
        ext = lambda _txt, n: (torch.ones(n, 64), torch.ones(n, 128))
        cached = cache_training_episodes(model, tok, [mf_ep, np_ep, hist_ep, null_ep], (2, 3), (0, 1), equivariant_extractor=ext)
        self.assertGreaterEqual(float(cached[0].chunk_span_masks[0][0].sum()), 2.0)
        self.assertTrue(cached[0].chunk_entry_positions[0])
        self.assertIsNone(cached[1].target_value_span)
        self.assertIsNone(cached[1].chunk_span_masks[0])
        self.assertEqual(len(cached[2].chunk_target_spans[0]), 2)
        init_d = {l: (torch.eye(8, 128), torch.eye(64, 8)) for l in (2, 3)}
        cfg = HyperTrainConfig(hook_layers=(2, 3), tap_layers=(0, 1), output_dir=Path('.'),
                               steps=4, learning_rate=5e-3, rank_shared=8, rank_slot=2, key_dim=8,
                               d_model=16, read_heads=2, bank_distractors=0, grad_accum=1, checkpoint_layers=False)
        seen_targets: dict[str, list[list[int]]] = {}
        orig_obj = training_objective
        def _capture_obj(logits, target_ids, *a, **kw):
            if kw.get('pointer_targets') is not None:
                n_tok = len(target_ids)
                tag = ('mf' if n_tok == len(cached[0].target_ids)
                       else 'hist' if n_tok == len(cached[2].target_ids)
                       else 'null' if n_tok == len(cached[3].target_ids) else 'np')
                seen_targets[tag] = [row.nonzero().flatten().tolist() for row in kw['pointer_targets'][0]]
            return orig_obj(logits, target_ids, *a, **kw)
        with patch('rolling.hyper_train.training_objective', side_effect=_capture_obj):
            art, _, _ = _train_single_core('per_layer', cfg, model, tok, cached, (), init_d,
                                           4, 64, 128, torch.device('cpu'), perf_counter(), equivariant_extractor=ext)
        self.assertTrue(art.net.u.requires_grad)
        self.assertTrue(art.net.v.requires_grad)
        self.assertFalse(torch.equal(art.net.u[0].detach(), init_d[2][0]))
        self.assertFalse(torch.equal(art.net.v[0].detach(), init_d[2][1]))
        self.assertNotEqual(float(art.net.start_bias.detach()), 0.0)
        self.assertGreater(float(art.net.ar_q_b.weight.detach().abs().max()), 0.0)
        mf_labels = seen_targets['mf']
        hist_labels = seen_targets['hist']
        self.assertNotIn('np', seen_targets)
        self.assertEqual(mf_labels[0], [1])
        if 'null' in seen_targets:
            self.assertTrue(all(row == [0] for row in seen_targets['null']))
        s2_start = cached[2].chunk_target_spans[0][1][0]
        self.assertEqual(hist_labels[s2_start], [1])
        self.assertNotIn(0, hist_labels[s2_start])

    def test_plan0136_hyphen_subterm_and_enumeration_complementary_head_routing(self):
        from .hyper_bridge import _lex_terms
        subterms = _lex_terms('[2026-03-01] css_var:--orbit-accent => #7264b3')
        self.assertIn('orbit-accent', subterms)
        self.assertIn('orbit', subterms)
        self.assertIn('accent', subterms)
        self.assertIn('#7264b3', subterms)
        self.assertNotIn('2026', subterms)
        net = HyperBridgeNet(24, 24, n_layers=4, tap_layers=(1,), hook_layers=(2, 3),
                             rank_shared=4, rank_slot=2, key_dim=8, d_model=16, read_heads=4)
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            net.override_head.bias.copy_(torch.tensor([10.0, -10.0]))
            net.lex_weight.fill_(4.0)
        z8, zf = torch.empty(0, dtype=torch.int8), torch.empty(0, dtype=torch.float32)
        s_port = SlotRecord(SlotMeta('s-port', 'kb_omega', 'm1', 1, 1, (0, 1), 0,
                                     conflict_slot='const:port', claim_text='deployment.json application port is 9269'),
                            torch.zeros(4, 8), torch.zeros(64), z8, z8, zf, zf, zf)
        s_flush = SlotRecord(SlotMeta('s-flush', 'kb_omega', 'm2', 2, 2, (0, 2), 1,
                                      conflict_slot='const:metrics.flush_seconds',
                                      claim_text='metrics flush_seconds interval in seconds is 37'),
                             torch.zeros(4, 8), torch.zeros(64), z8, z8, zf, zf, zf)
        s_css = SlotRecord(SlotMeta('s-css', 'kb_omega', 'm3', 2, 2, (0, 2), 2,
                                    conflict_slot='css_var:--orbit-accent',
                                    claim_text='css_var:--orbit-accent => #7264b3'),
                           torch.zeros(4, 8), torch.zeros(64), z8, z8, zf, zf, zf)
        bank = DualTrackBankView((s_port, s_flush, s_css), {}, {}, {}, -1)
        q_enum = 'What is the metrics flush interval in seconds and the CSS orbit accent? Include both values.'
        read_enum = net.forward_read(torch.zeros(24), bank, query_text=q_enum)
        self.assertEqual(read_enum['complementary_ids'], frozenset({'s-flush', 's-css'}))
        w_enum = (read_enum['head_weights'].unsqueeze(-1) * read_enum['pi']).sum(0).tolist()
        sel_ids = {rec.meta.slot_id for rec, w in zip(read_enum['records'], w_enum) if w > 1e-4}
        self.assertIn('s-flush', sel_ids)
        self.assertIn('s-css', sel_ids)
        q_single = 'What is the metrics flush interval in seconds?'
        read_single = net.forward_read(torch.zeros(24), bank, query_text=q_single)
        self.assertEqual(read_single['complementary_ids'], frozenset({'s-flush'}))


class Plan0137GateRouteAdapterContracts(unittest.TestCase):
    def test_geometry_all_zone2_rms_and_route_sqrt_h_cap(self):
        import inspect
        from . import ModelGeometry

        self.assertEqual(tuple(inspect.signature(ModelGeometry.from_model).parameters),
                         ('model', 'decoder', 'lex_layers', 'model_type'))
        torch.manual_seed(137)
        model = TinyQwen()
        with torch.no_grad():
            model.model.layers[18].mlp.down_proj.weight.mul_(6.0)
        adapter = QwenRollingAdapter(model, TinyTokenizer(), BaseAdapterConfig('cpu-test'))
        geom = ModelGeometry.from_model(model, model.model, adapter.config.lex_layers, 'qwen3')
        self.assertTrue(set(adapter.config.zone2_layers) <= set(geom.down_proj_rms))
        self.assertNotIn(18, adapter.config.lex_layers)
        expected_18 = torch.linalg.vector_norm(
            model.model.layers[18].mlp.down_proj.weight.detach(), dtype=torch.float32) / (64 ** 0.5)
        torch.testing.assert_close(geom.down_proj_rms[18], expected_18)
        self.assertGreater(float(expected_18), 1.0)
        basis = build_provider_shared_basis(geom, adapter.config.zone2_layers, adapter.config.lex_layers)
        spec = RouteSpec('D', uass_cap=1.0)
        unit = compile_unit(dict(unit_id='u', claim_text='A diagnostic observation.'), geom, spec=spec,
                            shared_basis=basis, tokenizer=adapter.tokenizer)
        x = torch.ones(1, 1, 128)
        hedge = torch.full((len(adapter.config.zone2_layers), 64), 20.0)
        delta, _, _ = compute_layer_delta_step(
            18, x, {'u': 1.0}, {'u': unit}, PrefixCursorState({}), shared_basis=basis, spec=spec,
            gate_params=replace(_full_space_params(64), d_hedge=hedge), hedged_uids=('u',))
        expected_cap = (64 ** 0.5) * spec.uass_cap * x.square().mean().sqrt() * float(expected_18)
        torch.testing.assert_close(delta[..., -1:, :].float().norm(), expected_cap.float())

    def test_ec_gate_paired_iqr_rank2_shift_and_split_conformal_floor(self):
        from math import ceil
        from statistics import NormalDist
        from .ec_gate import _IQR_STD_FACTOR

        width, n = 32, 20
        basis = torch.eye(width)
        gate = ECGate()
        gate.fit_base(basis, torch.zeros(width), provider_params=replace(
            _full_space_params(width), w_in=basis, d_eff=16.))
        enc = {'v0': basis[0], 'v1': basis[1], 'v2': basis[2], 'v3': basis[3]}
        units = [
            dict(unit_id='u_r1', claim_text='v0', rendered_text='v0', weight=1.,
                 canonical_action=dict(domain='v0', target_text='', concept_views=['v0'])),
            dict(unit_id='u_r2', claim_text='v0 v1', rendered_text='v0 v1', weight=1.,
                 canonical_action=dict(domain='v0', target_text='', concept_views=['v0', 'v1'])),
            dict(unit_id='u_emp', claim_text='v2', rendered_text='v2', weight=1.,
                 canonical_action=dict(domain='v2', target_text='', concept_views=['v2'])),
            dict(unit_id='u_tail', claim_text='v3', rendered_text='v3', weight=1.,
                 canonical_action=dict(domain='v3', target_text='', concept_views=['v3'])),
        ]
        bank = gate.compile_bank(units, lambda s: enc.get(s, basis[4]), TinyTokenizer())
        rows = torch.zeros(n, width)
        rows[:, 6:] = torch.randn(n, width - 6, generator=torch.Generator().manual_seed(137)) * 0.2
        rows[:, 0], rows[:, 5], rows[:, 3] = -0.5, 0.5, -0.3
        rows[:, 2] = torch.tensor([-0.05] * 5 + [0.0] * 5 + [0.55] * 5 + [0.58] * 5)
        rows[-1] = 0.0
        rows[-1, 3], rows[-1, 4] = 0.99, 0.14
        rows = torch.nn.functional.normalize(rows, dim=-1)
        cut = gate.calibrate_conformal([(row[None], row[None], [set()]) for row in rows], bank)

        base_shift = 16. ** -0.5
        radial_std = base_shift * 0.5 ** 0.5
        ref = (rows * (width ** 0.5 * radial_std) - base_shift).float()
        mid = ref.sort(dim=0).values[n // 4:n - n // 4]
        mid_std = float(mid.std(correction=0))
        self.assertLess(mid_std, radial_std)
        self.assertGreater(mid_std / _IQR_STD_FACTOR, radial_std)
        loc = max(float(mid.mean()), -base_shift)
        scale = mid_std / _IQR_STD_FACTOR
        tail = float(ref.flatten().kthvalue(ceil((ref.numel() + 1) * 0.95)).values)
        z = max((tail - loc) / scale, NormalDist().inv_cdf(1 - 0.05 / 2))
        iso_r1, iso_r2 = loc + z * scale, (loc + base_shift) + z * scale
        self.assertAlmostEqual(cut.gamma_by_uid['u_r1'], iso_r1, places=5)
        self.assertAlmostEqual(cut.gamma_by_uid['u_r2'], iso_r2, places=5)
        self.assertAlmostEqual(cut.gamma_by_uid['u_r2'] - cut.gamma_by_uid['u_r1'], base_shift, places=5)

        emp_vals = [float(gate._window_glrt(row[None], bank, null_units=['u_emp'])[0][0]) for row in rows]
        unit_mid = torch.tensor(emp_vals, dtype=torch.float64).sort().values[n // 4:n - n // 4]
        emp_unscaled = float(unit_mid.mean()) + z * float(unit_mid.std(correction=0))
        emp_paired = float(unit_mid.mean()) + z * (float(unit_mid.std(correction=0)) / _IQR_STD_FACTOR)
        self.assertLess(emp_unscaled, iso_r1)
        self.assertGreater(emp_paired, max(max(emp_vals), iso_r1))
        self.assertAlmostEqual(cut.gamma_by_uid['u_emp'], emp_paired, places=5)

        tail_vals = [float(gate._window_glrt(row[None], bank, null_units=['u_tail'])[0][0]) for row in rows]
        tail_q = sorted(tail_vals)[ceil((n + 1) * 0.95) - 1]
        self.assertGreater(tail_q, iso_r1)
        # 25% IQR trimming rejects single/dual validation outliers while small samples (<19) keep +inf floor
        self.assertAlmostEqual(cut.gamma_by_uid['u_tail'], iso_r1, places=5)
        small_cut = gate.calibrate_conformal([(row[None], row[None], [set()]) for row in rows[:10]], bank)
        self.assertEqual(small_cut.gamma_by_uid['u_tail'], float('inf'))

    def test_equivariant_lead_gate_grad_multislot_nan_safe_cap_and_read_targets(self):
        from .hyper_bridge import (
            DualTrackBankView, HyperBridgeNet, ProviderHyperArtifact, SlotMeta, SlotRecord,
            _cap_multislot_delta, prepare_active_slots,
        )
        from .hyper_train import _build_read_targets

        torch.manual_seed(1371)
        net = HyperBridgeNet(16, 24, n_layers=4, tap_layers=(1, 3), hook_layers=(2, 3),
                             rank_shared=4, rank_slot=2, key_dim=8, d_model=16, read_heads=4, gamma=1.0)
        # 1. lead_gate & span_end straight-through gradients are non-zero at initialization (s_next ~ 0.5)
        taps = {1: torch.randn(4, 16), 3: torch.randn(4, 16)}
        e_tok, dp_top = torch.randn(4, 16), torch.randn(4, 24)
        net.zero_grad(set_to_none=True)
        enc = net.encode_chunk_equivariant(taps, SlotMeta('lg', 'ctx_stream', 'm', 1, 1), e_tok, dp_top)
        (enc['ar_keys'].sum() + enc['ar_next'].sum()).backward()
        self.assertIsNotNone(net.next_salience.bias.grad)
        self.assertGreater(float(net.next_salience.bias.grad.abs().sum()), 0.0)

        # 2. K==1 zero-weight w_0=0 backward has zero NaN; K>=2 uses sqrt gain + _cap_multislot_delta
        w0 = torch.tensor(0.0, requires_grad=True)
        g_single = w0 * torch.ones(3)
        g_single.sum().backward()
        self.assertTrue(torch.isfinite(w0.grad).all())

        q8 = torch.ones(2, 4, 2, dtype=torch.int8)
        sc = torch.ones(2, 1, 1)
        lg = torch.ones(2, 2)
        mk_eq = lambda sid: SlotRecord(
            SlotMeta(sid, 'kb_omega', sid, 1, 1, claim_text=f'fact {sid}'),
            torch.ones(4, 8), torch.zeros(64), q8, q8, sc, sc, lg,
            eq_v_lex_bf16=torch.full((2, 16), 10.0, dtype=torch.bfloat16),
            eq_v_ctx_bf16=torch.full((2, 16), 10.0, dtype=torch.bfloat16),
            eq_q_bf16=torch.ones(2, 4, 2, dtype=torch.bfloat16),
            eq_g_lex=torch.full((2, 2), 10.0), eq_g_ctx=torch.full((2, 2), 10.0),
            eq_ar_keys_bf16=torch.ones(3, net.d_ar, dtype=torch.bfloat16),
            eq_ar_next_bf16=torch.full((3, 16), 10.0, dtype=torch.bfloat16),
        )
        r1, r2 = mk_eq('e1'), mk_eq('e2')
        art = ProviderHyperArtifact(net)
        read_two = dict(records=(r1, r2), head_weights=torch.tensor([0.5, 0.5, 0.0, 0.0]),
                        pi=torch.tensor([[0.6, 0.4], [0.4, 0.6], [0.0, 0.0], [0.0, 0.0]]))
        dfn, sel = prepare_active_slots(read_two, art, torch.device('cpu'))
        self.assertEqual(sel, ('e1', 'e2'))
        x = torch.randn(1, 2, 24)
        y = dfn(3, x)
        rms_x = x.square().mean(dim=-1, keepdim=True).sqrt()
        scale_d = (64.0 / max(64, net.hidden_size)) ** 0.5
        base_env = (net.u.shape[-1] / max(1, net.rank_shared)) ** 0.5
        cap_top = (base_env + max(0.95, 1.5 * scale_d) + max(2.4, 10.0 * scale_d)) * float(net.gamma) * rms_x
        self.assertTrue((y.square().mean(dim=-1, keepdim=True).sqrt() <= cap_top + 1e-4).all())

        # 3. _build_read_targets complementary head assignment & zero-overlap round-robin
        read_stub = dict(
            z_read=torch.zeros(4, 4),
            head_weights=torch.full((4,), 0.25),
            head_lex=torch.tensor([
                [0.0, 3.0, 0.1, 0.0],
                [0.0, 0.2, 2.5, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ]),
            n_active_heads=4,
        )
        fy, mix = _build_read_targets(read_stub, [1, 2])
        self.assertEqual(int(fy[0].argmax()), 1)
        self.assertEqual(int(fy[1].argmax()), 2)
        torch.testing.assert_close(fy.sum(dim=-1), torch.ones(4))
        self.assertIsNotNone(mix)
        fy_zero, _ = _build_read_targets(dict(read_stub, head_lex=torch.zeros(4, 4)), [1, 2])
        self.assertEqual([int(fy_zero[h].argmax()) for h in range(2)], [1, 2])
        torch.testing.assert_close(fy_zero[2], torch.tensor([0.0, 0.5, 0.5, 0.0]))
        torch.testing.assert_close(fy_zero[3], torch.tensor([0.0, 0.5, 0.5, 0.0]))

    def test_session_runner_ungated_delta_wash_and_adapter_cache_bypass(self):
        from .session_runner import SessionRunner

        hdr = FixedHeader('sys', '{}', 'rules')
        prompt = torch.tensor([[1, 2]])
        logits = torch.full((1, 16), -5.0)
        logits[0, 7] = 5.0
        wash = Mock(return_value=3.5)
        res = SessionRunner().run_turn(
            hdr, prompt, slice(0, 2), {15}, step_forward_fn=lambda *_: logits,
            decode_tokens_fn=lambda xs: str(xs), wash_fn=wash, step_gate_fn=None,
            needs_wash=True, max_new_tokens=2, has_layer_delta=True)
        wash.assert_called_once_with(res.token_ids)
        self.assertEqual(res.gate_fired_tokens, 0)
        self.assertEqual(res.eot_wash_ms, 3.5)
        for kw in (dict(step_gate_fn=None, has_layer_delta=False, needs_wash=True),
                   dict(step_gate_fn=None, has_layer_delta=True, needs_wash=False),
                   dict(step_gate_fn=lambda *_: False, has_layer_delta=True, needs_wash=True)):
            wash.reset_mock()
            skipped = SessionRunner().run_turn(
                hdr, prompt, slice(0, 2), {15}, step_forward_fn=lambda *_: logits,
                decode_tokens_fn=lambda xs: str(xs), wash_fn=wash, max_new_tokens=1, **kw)
            wash.assert_not_called()
            self.assertEqual(skipped.eot_wash_ms, 0.0)

        torch.manual_seed(137)
        adapter = QwenRollingAdapter(TinyQwen(), TinyTokenizer(), BaseAdapterConfig('cpu-test'))
        turn = SingleTurnInput('Give an action', 'observed state')
        adapter.generate_turn(hdr, turn, cache_key='s1', needs_wash=False, max_new_tokens=1)
        self.assertGreater(adapter.generate_turn(hdr, turn, cache_key='s1', needs_wash=False,
                                                 max_new_tokens=1).cache_hit_tokens, 0)
        seen_widths = []
        def delta(_layer, x):
            seen_widths.append(x.shape[-2])
            return x.new_full((*x.shape[:-1], 64), 0.05)
        ungated = adapter.generate_turn(hdr, turn, step_gate_fn=None, layer_delta_fn=delta, hook_layers=None,
                                        cache_key='s1', needs_wash=True, max_new_tokens=2)
        self.assertEqual(ungated.cache_hit_tokens, 0)
        self.assertGreater(ungated.eot_wash_ms, 0.0)
        self.assertIn(ungated.prompt_tokens, seen_widths)
        gated = adapter.generate_turn(hdr, turn, step_gate_fn=lambda *_: {'u': 1.0}, layer_delta_fn=delta,
                                      hook_layers=None, cache_key='s1', needs_wash=False, max_new_tokens=1)
        self.assertGreater(gated.cache_hit_tokens, 0)

    def test_plan0144_timestamp_header_skip_and_single_span_causal_negative_masks(self):
        from time import perf_counter
        from .hyper_train import (
            HyperTrainConfig, SyntheticEpisode, _chunk_truth_span_mask,
            _train_single_core, build_training_worlds, cache_training_episodes,
        )

        with self.assertRaises(ValueError):
            SyntheticEpisode('bad-neg', 'A', 'KB_OMEGA', ('port is 9123.',), 'Port?', '9123', '', (0,),
                             pointer_value='9123', negative_span_mask=True)
        with self.assertRaises(ValueError):
            SyntheticEpisode('bad-neg-extra', 'A', 'KB_OMEGA', ('port is 9123.',), 'Port?', '9123', '', (0,),
                             extra_pointer_values=('9123',), negative_span_mask=True)

        class _FastTok144(TinyTokenizer):
            is_fast, eos_token_id = True, 0
            def __call__(self, text, **kw):
                parts = list(re.finditer(r'\w+|[^\s\w]', text))
                return dict(input_ids=[self.vocab.setdefault(m.group(0), 1 + len(self.vocab) % 254) for m in parts],
                            offset_mapping=[(m.start(), m.end()) for m in parts])

        class _MaskTinyQwen144(TinyQwen):
            def forward(self, input_ids, attention_mask=None, **kw):
                return super().forward(input_ids, **kw)

        tok = _FastTok144()
        ts_chunk = '[2026-10-15T05:15:00+00:00] 产线1号: 产线1号每批次必须留样 15 件。'
        hdr_end = ts_chunk.index('产线1号每批次')
        raw_enc = tok(ts_chunk, add_special_tokens=False, return_offsets_mapping=True)
        s_mask, b_mask, _, offs, occs = _chunk_truth_span_mask(tok, ts_chunk, '15', len(raw_enc['input_ids']), True)
        self.assertEqual(len(occs), 1)
        self.assertGreaterEqual(occs[0][0], hdr_end)
        for ti, (a, b) in enumerate(offs):
            if b <= hdr_end:
                self.assertEqual(float(s_mask[ti]), 0.0)
                self.assertEqual(float(b_mask[ti]), 0.0)
        self.assertEqual(float(s_mask.sum()), 1.0)
        self.assertEqual(float(b_mask.sum()), 1.0)

        worlds = build_training_worlds(repeats=3)
        self.assertTrue(all(not e.negative_span_mask for e in worlds if '-causal-en' in e.pair_id))
        neg_eps = [e for e in worlds if e.negative_span_mask]
        self.assertEqual(len(neg_eps), 3 * (2 + 2 + 6))
        neg_texts = [e.chunks[0] for e in neg_eps]
        self.assertTrue(any(not t.startswith('[') for t in neg_texts))
        self.assertTrue(any(re.match(r'^\[[^\]]+\]:\s', t) for t in neg_texts))
        self.assertTrue(any(re.match(r'^\[[^\]]+\]\s+[^:\n]+:\s', t) for t in neg_texts))
        self.assertTrue(any('-en-cause-' in e.pair_id for e in neg_eps))
        self.assertTrue(any('-zh-cause-' in e.pair_id for e in neg_eps))

        model = _MaskTinyQwen144()
        model.model.layers = nn.ModuleList(list(model.model.layers)[:4])
        model.eval().requires_grad_(False)
        ext = lambda _txt, n: (torch.ones(n, 64), torch.ones(n, 128))
        subset = [
            e for e in worlds
            if any(k in e.pair_id for k in (
                'rand-0-cause', 'rand-1-cause', 'syn-0-causal-zh', 'syn-1-causal-zh',
                'episode-0-zh-cause-iff', 'episode-0-en-cause-if', 'episode-0-en-cause-only_if',
                'episode-0-zh-revision', 'episode-0-zh-multi-hop', 'episode-0-zh-tool-json',
            ))
        ]
        cached_sub = cache_training_episodes(model, tok, subset, (2, 3), (0, 1), equivariant_extractor=ext)
        for c_item in cached_sub:
            for vc in c_item.chunk_value_counts:
                self.assertLessEqual(vc, 1)
            if c_item.episode.negative_span_mask:
                self.assertIsNone(c_item.target_value_span)
                self.assertEqual(c_item.chunk_value_counts, (0,))
                self.assertIsNotNone(c_item.chunk_span_masks[0])
                sm0, bm0 = c_item.chunk_span_masks[0]
                self.assertEqual(float(sm0.sum()), 0.0)
                self.assertEqual(float(bm0.sum()), 0.0)
            if '-revision' in c_item.episode.pair_id:
                self.assertEqual(c_item.chunk_value_counts, (0, 0))

        neg_only_cached = [c for c in cached_sub if c.episode.negative_span_mask][:2]
        init_d = {l: (torch.eye(8, 128), torch.eye(64, 8)) for l in (2, 3)}
        cfg = HyperTrainConfig(hook_layers=(2, 3), tap_layers=(0, 1), output_dir=Path('.'),
                               steps=8, learning_rate=2e-2, rank_shared=8, rank_slot=2, key_dim=8,
                               d_model=16, read_heads=2, bank_distractors=0, grad_accum=1, checkpoint_layers=False)
        torch.manual_seed(42)
        art0, _, _ = _train_single_core('per_layer', replace(cfg, steps=1, learning_rate=0.0), model, tok,
                                        neg_only_cached, (), init_d, 4, 64, 128, torch.device('cpu'),
                                        perf_counter(), equivariant_extractor=ext)
        torch.manual_seed(42)
        art, _, _ = _train_single_core('per_layer', cfg, model, tok, neg_only_cached, (), init_d,
                                       4, 64, 128, torch.device('cpu'), perf_counter(), equivariant_extractor=ext)
        c0 = neg_only_cached[0]
        m0 = SlotMeta('neg-0', 'kb_omega', 'neg-0', 1, 1, (0, len(c0.episode.chunks[0])), 0,
                      claim_text=c0.episode.chunks[0])
        enc0 = art0.net.encode_chunk_equivariant(c0.tap_hiddens[0], m0, *c0.chunk_eq_features[0])
        enc1 = art.net.encode_chunk_equivariant(c0.tap_hiddens[0], m0, *c0.chunk_eq_features[0])
        self.assertLess(float(enc1['s_begin'].mean()), float(enc0['s_begin'].mean()))
        self.assertLess(float(enc1['s_next'].mean()), float(enc0['s_next'].mean()))


class Plan0145DualGranularityContracts(unittest.TestCase):
    def test_plan0145_route_h_session_key_clean_atom_speaker_docs_and_folding(self):
        from unittest import mock
        from rolling.hyper_bridge import (
            ProviderHyperArtifact,
            _raw_slot_covers_atom,
            _slot_speaker_term_docs,
            _slot_time_order,
            extract_content_terms,
        )
        from rolling.state_engine import render_clean_atom

        # 1. render_clean_atom strips internal stated_event:* placeholder while keeping real natural-language cause
        self.assertEqual(
            render_clean_atom({
                'subject_id': 'Caroline',
                'conflict_slot': 'fact:necklace',
                'claim_text': 'grandma gave Caroline a silver necklace',
                'root_cause': 'stated_event:Caroline',
                't_fact': '2023-05-08',
            }),
            '[2023-05-08] Caroline: grandma gave Caroline a silver necklace',
        )
        self.assertIn(
            '— heirloom gift',
            render_clean_atom({
                'subject_id': 'Caroline',
                'conflict_slot': 'fact:necklace',
                'claim_text': 'grandma gave Caroline a silver necklace',
                'root_cause': 'heirloom gift',
                't_fact': '2023-05-08',
            }),
        )

        # 2. compile_unit(RouteSpec('H')) reuses _session_key(t_fact) and NEVER falls back to batch t_ingest
        net = HyperBridgeNet(24, 32, n_layers=4, tap_layers=(1, 3), hook_layers=(2, 3),
                             rank_shared=4, rank_slot=2, key_dim=8, d_model=16, read_heads=4)
        art = ProviderHyperArtifact(net, d2l_merge_mode='gram_pro')
        basis = {'encode_taps': lambda _u: {1: torch.ones(2, 24), 3: torch.ones(2, 24)}}
        c_dated = compile_unit(
            {
                'unit_id': 'u_dated',
                'source_msg_id': 'conv-26:turn-4:user_text',
                'start_turn_id': 4,
                'end_turn_id': 4,
                't_fact': '1:56 pm on 8 May, 2023',
                't_ingest': '2026-12-10',
                'claim_text': 'Caroline attended an LGBTQ support group.',
            },
            None,
            spec=RouteSpec('H', hyper_artifact=art),
            shared_basis=basis,
        )
        from rolling.context_stream import _session_key
        self.assertEqual(c_dated.hyper_slot.meta.session_key, _session_key('1:56 pm on 8 May, 2023'))
        c_unk = compile_unit(
            {
                'unit_id': 'u_unk',
                'source_msg_id': 'conv-26:turn-9:user_text',
                't_fact': '不可知',
                'calendar_ts_known': False,
                't_ingest': '2026-12-10',
                'claim_text': 'Caroline loves classics.',
            },
            None,
            spec=RouteSpec('H', hyper_artifact=art),
            shared_basis=basis,
        )
        self.assertEqual(c_unk.hyper_slot.meta.session_key, 'conv-26:turn-9:user_text')
        self.assertNotEqual(c_unk.hyper_slot.meta.session_key, '2026-12-10')

        # 3. kb_omega _slot_speaker_term_docs output keys strictly <= known_speakers (zero all_subj_terms pollution)
        car_k = frozenset(extract_content_terms('Caroline'))
        mel_k = frozenset(extract_content_terms('Melanie'))
        known = (car_k, mel_k)
        m_grandma = SlotMeta(
            'g1', 'kb_omega', 'm1:user_text', 2, 2, seq_order=50,
            subject_id='grandma', conflict_slot='necklace_gift',
            claim_text='[2023-05-08] grandma | necklace_gift: gave silver necklace',
        )
        self.assertEqual(_slot_speaker_term_docs(m_grandma, known), {})
        m_task = SlotMeta(
            'g2', 'kb_omega', 'm1:user_text', 2, 2, seq_order=51,
            subject_id='当轮任务', conflict_slot='camping_trip',
            claim_text='[2023-05-08] camping_trip: camped at Mirror Fjord',
        )
        self.assertEqual(_slot_speaker_term_docs(m_task, known), {})
        m_rel = SlotMeta(
            'g3', 'kb_omega', 'm2:user_text', 3, 3, seq_order=52,
            subject_id="Caroline's grandma", conflict_slot='fact:necklace_gift',
            claim_text="[2023-05-08] Caroline's grandma: gave Caroline a silver necklace.",
        )
        docs_rel = _slot_speaker_term_docs(m_rel, known)
        self.assertEqual(set(docs_rel.keys()), {car_k})
        self.assertIn('necklac', docs_rel[car_k])

        # 3b. Co-mention ("Caroline told Melanie...", "Caroline and Melanie...") keeps Caroline eligible,
        #     whereas pure reportage with event:caroline_chat & fact:sunrise_painting exclusively attributes to Melanie
        m_told = SlotMeta(
            'g4', 'kb_omega', 'm3:user_text', 4, 4, seq_order=53,
            subject_id='Caroline', conflict_slot='event:support_group',
            claim_text='[2023-05-08] Caroline | event:support_group: Caroline told Melanie she attended an LGBTQ support group.',
        )
        docs_told = _slot_speaker_term_docs(m_told, known)
        self.assertIn('lgbtq', docs_told[car_k])
        self.assertIn('lgbtq', docs_told[mel_k])

        m_coord = SlotMeta(
            'g5', 'kb_omega', 'm4:user_text', 5, 5, seq_order=54,
            subject_id='Caroline and Melanie', conflict_slot='event:camping_trip',
            claim_text='[2023-05-08] Caroline and Melanie | event:camping_trip: Caroline and Melanie went camping at Mirror Fjord.',
        )
        docs_coord = _slot_speaker_term_docs(m_coord, known)
        self.assertEqual(set(docs_coord.keys()), {car_k, mel_k})
        self.assertIn('fjord', docs_coord[car_k])
        self.assertIn('fjord', docs_coord[mel_k])

        m_pure_rep = SlotMeta(
            'g6', 'kb_omega', 'm5:user_text', 6, 6, seq_order=55,
            subject_id='Caroline', conflict_slot='fact:sunrise_painting',
            claim_text='[2023-05-08] Caroline | event:caroline_chat: Melanie painted a lavender sunrise.',
        )
        docs_rep = _slot_speaker_term_docs(m_pure_rep, known)
        self.assertIn('sunris', docs_rep[mel_k])
        self.assertIn('paint', docs_rep[mel_k])
        self.assertNotIn('sunris', docs_rep.get(car_k, {}))
        self.assertNotIn('paint', docs_rep.get(car_k, {}))

        z8 = torch.zeros(2, 4, 2, dtype=torch.int8)
        zf = torch.ones(2, 2)
        d2l_t = torch.ones(2, 2, 24, dtype=torch.bfloat16)

        def _rec(meta: SlotMeta) -> SlotRecord:
            ks = torch.tensor([[1.0] * 8, [-1.0] * 8, [1.0, -1.0] * 4, [-1.0, 1.0] * 4])
            return SlotRecord(meta, ks, torch.zeros(64), z8, z8, zf, zf, torch.ones(2),
                              d2l_a_bf16=d2l_t, d2l_b_bf16=d2l_t)

        ctx_car = _rec(SlotMeta('c_car', 'ctx_stream', '["m1","m2"]', 1, 5, seq_order=5,
                                subject_id='Caroline', claim_text='[2023-05-08] Caroline: Hi there.', session_key='s1'))
        ctx_mel = _rec(SlotMeta('c_mel', 'ctx_stream', '["m3"]', 6, 6, seq_order=6,
                                subject_id='Melanie', claim_text='[2023-05-08] Melanie: Hello friend.', session_key='s1'))
        rec_pure_rep = _rec(m_pure_rep)
        rec_grandma = _rec(m_grandma)
        view_dual = DualTrackBankView((ctx_car, ctx_mel, rec_pure_rep, rec_grandma), {}, {}, {}, -1)
        rs_lure = net.forward_read(torch.ones(24), view_dual, query_text='What sunrise painting did Caroline paint?')
        self.assertNotIn('g6', rs_lure['coarse_candidates'])
        rs_grandma = net.forward_read(torch.ones(24), view_dual, query_text='Who gave the silver necklace to grandma?')
        self.assertIn('g1', rs_grandma['coarse_candidates'])

        # 4. RPMB-Spec: _slot_time_order, non-deleting parent+child single-authority co-existence in prepare_active_slots,
        #    per-track BM25 length normalization, track-scoped session diversity _tskey, and natural relative date anchors
        self.assertEqual(_slot_time_order(m_grandma), 2)
        raw_parent = _rec(SlotMeta('raw_p', 'ctx_stream', '["conv-26:t1","conv-26:t2"]', 1, 5, seq_order=5,
                                   subject_id='Caroline', claim_text='Caroline has classics, sci-fi, and adoption notes ' + ('detail ' * 35),
                                   session_key='s1'))
        atom_c1 = _rec(SlotMeta('atom_1', 'kb_omega', 'conv-26:t2:user_text', 2, 2, seq_order=99,
                                subject_id='Caroline', claim_text='[2023-05-08] Caroline: Caroline reads classics.', session_key='s1'))
        atom_c2 = _rec(SlotMeta('atom_2', 'kb_omega', 'conv-26:t2:user_text', 2, 2, seq_order=100,
                                subject_id='Caroline', claim_text='[2023-05-08] Caroline: Caroline reads sci-fi.', session_key='s1'))
        cross_b = _rec(SlotMeta('cross_b', 'kb_omega', 'conv-26:t9:user_text', 9, 9, seq_order=101,
                                subject_id='Caroline', claim_text='[2023-05-12] Caroline: Caroline joined book club.', session_key='s2'))
        noise_ctx = _rec(SlotMeta('noise_c', 'ctx_stream', '["conv-26:t10"]', 10, 10, seq_order=10,
                                  subject_id='Caroline', claim_text='[2023-05-15] Caroline: Hello.', session_key='s3'))
        self.assertTrue(_raw_slot_covers_atom(raw_parent.meta, atom_c1.meta))

        # Single-authority prepare_active_slots: preserves raw_parent alongside children (no parent deletion),
        # requires zero record_topical_terms field, rejects low-weight noise (< tau_keep), and enforces gain <= 1.0
        coexist_read = dict(
            records=(raw_parent, atom_c1, atom_c2, cross_b, noise_ctx),
            head_weights=torch.ones(1),
            pi=torch.tensor([[0.36, 0.24, 0.12, 0.09, 0.01]]),
        )
        with mock.patch('slot.units.merge_unit_deltas', return_value=({f'layers.{l}.mlp.down_proj': (torch.zeros(2, 24), torch.zeros(24, 2)) for l in (2, 3)}, {})) as m_merge:
            _, chosen_ids = prepare_active_slots(coexist_read, art, torch.device('cpu'), receipt_sufficient=True)
        self.assertEqual(chosen_ids, ('raw_p', 'atom_1', 'atom_2', 'cross_b'))
        self.assertNotIn('noise_c', chosen_ids)
        passed_deltas = m_merge.call_args.args[0]
        base_b_norm = float(d2l_t.float()[0].norm())
        for layer_map, _ in passed_deltas:
            self.assertLessEqual(float(layer_map['layers.2.mlp.down_proj'][1].norm()), base_b_norm + 1e-5)

        # Upstream mutation-killing contracts for RPMB-Spec:
        # (a) Per-track BM25 avg_by_track anti-dilution invariance: adding 16 short kb_omega micro-slots
        #     must NOT penalize a long ctx_stream block's BM25 lexical score relative to short kb_omega top!
        long_ctx = _rec(SlotMeta('long_ctx', 'ctx_stream', '["conv-26:t1"]', 1, 1, seq_order=1,
                                 subject_id='Henrik', claim_text='[2023-05-01] Henrik: glassblowing kiln ' + ('filler ' * 60),
                                 session_key='s_bm'))
        top_kb = _rec(SlotMeta('top_kb', 'kb_omega', 'conv-26:t3:user_text', 3, 3, seq_order=3,
                               subject_id='Henrik', claim_text='[2023-05-03] Henrik: glassblowing kiln.',
                               session_key='s_top'))
        many_atoms = tuple(
            _rec(SlotMeta(f'sh_{idx}', 'kb_omega', f'conv-26:t{idx+20}:user_text', 20 + idx, 20 + idx, seq_order=120 + idx,
                          subject_id='Henrik', claim_text='[2023-05-20] Henrik: pottery note.', session_key=f's_{idx}'))
            for idx in range(16)
        )
        view_flooded = DualTrackBankView((long_ctx, top_kb, *many_atoms), {}, {}, {}, -1)
        rs_empty = net.forward_read(torch.ones(24), view_flooded, query_text='')
        self.assertEqual(len(rs_empty['record_topical_terms']), len(rs_empty['records']))
        rs_flooded = net.forward_read(torch.ones(24), view_flooded, query_text='What glassblowing kiln did Henrik visit?')
        lex_flood = {r.meta.slot_id: float(v) for r, v in zip(rs_flooded['records'], rs_flooded['lex_norms'], strict=True)}
        # With per-track avg_by_track, both long_ctx (sole ctx_stream) and top_kb (equal length to many_atoms)
        # have length / t_avg == 1.0 and identical doc[t] == 1 -> identical BM25 score (1.0), whereas global avg_len drops long_ctx < 0.35!
        self.assertAlmostEqual(lex_flood['long_ctx'], 1.0, places=5)
        self.assertAlmostEqual(lex_flood['long_ctx'], lex_flood['top_kb'], places=5)

        # (b) Dual-track recent[:8] (ranks 5..8 per track) + independent 4-round per-track IDF completion:
        q_pos = torch.ones(24)
        idf_terms = ('bravo', 'charlie', 'delta', 'echo')
        kb_idf4 = tuple(
            _rec(SlotMeta(f'kbi_{j}', 'kb_omega', f'm:ki{j}', 1 + j, 1 + j, seq_order=1 + j,
                          subject_id='Henrik', claim_text=f'[2023-05-01] Henrik: {term} ' + ('pad ' * 30), session_key=f'ski_{j}'))
            for j, term in enumerate(idf_terms)
        )
        ctx_idf4 = tuple(
            _rec(SlotMeta(f'ctxi_{j}', 'ctx_stream', f'["m:ci{j}"]', 1 + j, 1 + j, seq_order=50 + j,
                          subject_id='Henrik', claim_text=f'[2023-05-01] Henrik: {term} ' + ('pad ' * 30), session_key=f'sci_{j}'))
            for j, term in enumerate(idf_terms)
        )
        # 8 newer 3-term slots outscore the padded 1-term idf slots (1.6934 > 1.5578), filling BOTH sem[:8] and rec[:8] per track!
        kb_hi = tuple(
            _rec(SlotMeta(f'kbh_{i}', 'kb_omega', f'm:kh{i}', 60 + i, 60 + i, seq_order=60 + i,
                          subject_id='Henrik', claim_text='[2023-05-12] Henrik: alpha zeta eta.', session_key=f'skh_{i}'))
            for i in range(8)
        )
        ctx_hi = tuple(
            _rec(SlotMeta(f'ctxh_{i}', 'ctx_stream', f'["m:ch{i}"]', 80 + i, 80 + i, seq_order=80 + i,
                          subject_id='Henrik', claim_text='[2023-05-13] Henrik: alpha zeta eta.', session_key=f'sch_{i}'))
            for i in range(8)
        )
        # Test recent[:8] when semantic[:8] takes old 2-term items while 8 newer 1-term positive-score items rely on recent[:8]
        kb_old_sem = tuple(
            _rec(SlotMeta(f'kbos_{i}', 'kb_omega', f'm:kos{i}', 1 + i, 1 + i, seq_order=1 + i,
                          subject_id='Henrik', claim_text='[2023-05-01] Henrik: alpha beta.', session_key=f'skos_{i}'))
            for i in range(8)
        )
        kb_new_rec = tuple(
            _rec(SlotMeta(f'kbnr_{i}', 'kb_omega', f'm:knr{i}', 100 + i, 100 + i, seq_order=100 + i,
                          subject_id='Henrik', claim_text='[2023-05-20] Henrik: alpha.', session_key=f'sknr_{i}'))
            for i in range(8)
        )
        ctx_old_sem = tuple(
            _rec(SlotMeta(f'ctxos_{i}', 'ctx_stream', f'["m:cos{i}"]', 1 + i, 1 + i, seq_order=200 + i,
                          subject_id='Henrik', claim_text='[2023-05-01] Henrik: alpha beta.', session_key=f'scos_{i}'))
            for i in range(8)
        )
        ctx_new_rec = tuple(
            _rec(SlotMeta(f'ctxnr_{i}', 'ctx_stream', f'["m:cnr{i}"]', 100 + i, 100 + i, seq_order=300 + i,
                          subject_id='Henrik', claim_text='[2023-05-20] Henrik: alpha.', session_key=f'scnr_{i}'))
            for i in range(8)
        )
        rs_rec8 = net.forward_read(q_pos, DualTrackBankView((*kb_old_sem, *kb_new_rec, *ctx_old_sem, *ctx_new_rec), {}, {}, {}, -1),
                                   query_text='Henrik alpha beta')
        for idx_r in range(8):
            self.assertIn(f'kbnr_{idx_r}', rs_rec8['coarse_candidates'])
            self.assertIn(f'ctxnr_{idx_r}', rs_rec8['coarse_candidates'])
        rs_idf8 = net.forward_read(q_pos, DualTrackBankView((*kb_hi, *kb_idf4, *ctx_hi, *ctx_idf4), {}, {}, {}, -1),
                                   query_text='Henrik alpha zeta eta bravo charlie delta echo')
        for idx_j in range(4):
            self.assertIn(f'kbi_{idx_j}', rs_idf8['coarse_candidates'])
            self.assertIn(f'ctxi_{idx_j}', rs_idf8['coarse_candidates'])

        # (c) Track-scoped _tskey=(track, session_key) + bidirectional same_track_focus (0.55 < rec_lex(ctx_s1_p)=0.671 < rec_lex(kb_s2_mid)=0.720 < 0.75)
        #     + (d) override_head same-utterance exemption vs cross-turn override:
        kb_lead = _rec(SlotMeta('kb_lead', 'kb_omega', 'conv-x:t2:user_text', 2, 2, seq_order=20,
                                subject_id='Henrik', claim_text='[2023-05-08] Henrik: glassblowing kiln craft glaze.', session_key='s1'))
        kb_dup_s1 = _rec(SlotMeta('kb_dup_s1', 'kb_omega', 'conv-x:t3:user_text', 3, 3, seq_order=21,
                                  subject_id='Henrik', claim_text='[2023-05-08] Henrik: glassblowing kiln craft glaze.', session_key='s1'))
        kb_s2_mid = _rec(SlotMeta('kb_s2_mid', 'kb_omega', 'conv-x:t4:user_text', 4, 4, seq_order=22,
                                  subject_id='Henrik', claim_text='[2023-05-09] Henrik: glassblowing kiln craft.', session_key='s2'))
        ctx_s1_parent = _rec(SlotMeta('ctx_s1_p', 'ctx_stream', '["conv-x:t1","conv-x:t2"]', 1, 2, seq_order=2,
                                      subject_id='Henrik', claim_text='[2023-05-08] Henrik: glassblowing kiln craft extra pad.', session_key='s1'))
        ctx_short_bg = _rec(SlotMeta('ctx_bg', 'ctx_stream', '["conv-x:t8"]', 8, 8, seq_order=8,
                                     subject_id='Henrik', claim_text='[2023-05-14] Henrik: pottery.', session_key='s8'))
        kb_newer_turn = _rec(SlotMeta('kb_newer', 'kb_omega', 'conv-x:t9:user_text', 9, 9, seq_order=30,
                                      subject_id='Henrik', claim_text='[2023-05-15] Henrik: glassblowing kiln.', session_key='s9'))
        rs_focus = net.forward_read(q_pos, DualTrackBankView((ctx_s1_parent, ctx_short_bg, kb_lead, kb_dup_s1, kb_s2_mid, kb_newer_turn, *many_atoms), {}, {}, {}, -1),
                                    query_text='What is Henrik glassblowing kiln craft glaze?')
        self.assertIn('kb_lead', rs_focus['complementary_ids'])
        self.assertIn('ctx_s1_p', rs_focus['complementary_ids'])
        self.assertNotIn('kb_dup_s1', rs_focus['complementary_ids'])
        self.assertNotIn('kb_s2_mid', rs_focus['complementary_ids'])
        self.assertGreaterEqual(rs_focus['n_active_heads'], 2)
        # Same-utterance parent/child ('ctx_s1_p', 'kb_lead') is exempted from override_logits, whereas cross-turn ('ctx_s1_p', 'kb_newer') is modeled!
        self.assertNotIn(('ctx_s1_p', 'kb_lead'), rs_focus['override_logits'])
        self.assertIn(('ctx_s1_p', 'kb_newer'), rs_focus['override_logits'])

        # (e) Natural locale-independent relative date anchoring, zero benchmark leakage & valid 2-item JSON example in STRUCTURER_HEADER
        from datetime import date
        import json as _json
        from dsh_bridge.nl_structurer import STRUCTURER_HEADER, _anchor_relative_dates
        d_day = _anchor_relative_dates('Henrik visited a studio yesterday', date(2023, 5, 8))
        self.assertEqual(d_day, 'Henrik visited a studio yesterday (on 7 May 2023, 2023-05-07)')
        self.assertEqual(_anchor_relative_dates(d_day, date(2023, 5, 8)), d_day)
        d_yr = _anchor_relative_dates('Henrik painted a landscape last year', date(2023, 5, 8))
        self.assertEqual(d_yr, 'Henrik painted a landscape last year (in 2022)')
        self.assertEqual(_anchor_relative_dates(d_yr, date(2023, 5, 8)), d_yr)
        self.assertIn('encyclopedic', STRUCTURER_HEADER.system_text)
        self.assertIn('minified single-line JSON', STRUCTURER_HEADER.system_text)
        self.assertIn('对话记忆', STRUCTURER_HEADER.core_rules_text)
        for leaked in ('Caroline', 'LGBTQ', 'counseling certification', '7 May 2023', '2022'):
            self.assertNotIn(leaked, STRUCTURER_HEADER.system_text)
            self.assertNotIn(leaked, STRUCTURER_HEADER.core_rules_text)
        ex_marker = 'Example for casual English dialogue turn'
        ex_tail = STRUCTURER_HEADER.core_rules_text.split(ex_marker, 1)[1]
        ex_json_str = ex_tail[ex_tail.index('{"items":'):ex_tail.index(' IMPORTANT:')]
        ex_parsed = _json.loads(ex_json_str)
        self.assertEqual(len(ex_parsed['items']), 2)
        for ex_it in ex_parsed['items']:
            self.assertEqual(ex_it['turn_id'], 4)
            self.assertEqual(ex_it['R']['type'], '充分条件')
            self.assertEqual({sc['role'] for sc in ex_it['scopes']}, {'root_carrier', 'contextual_medium'})
            self.assertEqual(ex_it['context']['credibility'], '可信')


if __name__ == '__main__':
    unittest.main()
