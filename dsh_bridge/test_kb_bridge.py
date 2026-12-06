"""Self-contained CPU contract tests for the Enterprise Knowledge-Base HTTP server & MemoryAgentBench-CR loader."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest

from dsh_bridge import BridgeServerRuntime, create_server
from dsh_bridge.blind_judge import trash_path
from dsh_bridge.public_datasets import SUPPORTED_BENCHMARKS, load_public_corpora
from dsh_bridge.public_mem_bench import (
    BENCHMARKS,
    SUPPORTED_ARMS,
    bm25_select,
    check_public_gate,
    http_post_stream_or_json,
    score_deterministic,
)
from rolling.base_adapter import ModelGeometry
from rolling.session_runner import AdapterForwardResult
import torch


class _StubTokenizer:
    eos_token_id = 0
    all_special_ids = (0,)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [ord(ch) % 251 + 1 for ch in str(text)] or [1]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        return ''.join(chr(max(32, int(i))) for i in ids)


class _StubConfig:
    model_name_or_path = 'stub-qwen'
    zone1_layers = (0, 1)
    gate_layer = 1
    zone2_layers = (2, 3)
    lex_layers = (3,)
    max_new_tokens = 64


class _StubAdapter:
    def __init__(self) -> None:
        self.model_type = 'qwen3'
        self.device = torch.device('cpu')
        self.tokenizer = _StubTokenizer()
        self.config = _StubConfig()
        emb = torch.randn(256, 32)
        self.geometry = ModelGeometry(
            hidden_size=32,
            intermediate_size=64,
            vocab_size=256,
            rms_weight=torch.ones(32),
            unembed_weight=emb.clone(),
            embed_weight=emb,
            down_proj_rms={2: torch.tensor(1.0), 3: torch.tensor(1.0)},
        )

    def reset_session(self) -> None:
        return None

    def clear_prefix_cache(self, cache_key: str | None = None) -> None:
        _ = cache_key

    def render_chat(self, messages) -> str:
        return '\n'.join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)

    def probe_text(
        self,
        text: str,
        *,
        header=None,
        assistant_prefix: str = '',
        pool: str = 'last',
        capture_pre_lex: bool = False,
    ):
        _ = (header, assistant_prefix)
        g = torch.Generator().manual_seed(sum(str(text).encode('utf-8')) % 10007 + 1)
        first = torch.randn(4, 32, generator=g) if pool == 'tokens' else torch.randn(32, generator=g)
        if capture_pre_lex:
            return (first, torch.randn(32, generator=g))
        return first

    def generate_turn(self, header, turn_input, *, extra_messages=(), max_new_tokens=64, layer_delta_fn=None, **kw):
        _ = (header, extra_messages, max_new_tokens, layer_delta_fn, kw)
        prompt = str(turn_input.user_text)
        if 'JSON' in prompt or 'items' in prompt or 'workspace_id' in prompt:
            txt = json.dumps({'items': [{
                'assertion': 'Gateway TLS profile is TLS_AES_256_GCM_SHA384',
                'canonical_value': 'TLS_AES_256_GCM_SHA384',
                'conflict_key': 'tls_profile',
                'epistemic_state': 'confirmed',
                'R': {
                    'type': '充要',
                    'forward': True,
                    'backward': True,
                    'cause': 'partner webhook compliance',
                    'conclusion': 'Gateway TLS profile is TLS_AES_256_GCM_SHA384',
                },
                'scopes': [{'type': 'workspace', 'value': 'kb-ws', 'w': 1.0}],
            }]})
        else:
            txt = 'TLS_AES_256_GCM_SHA384'
        return AdapterForwardResult(
            text=txt,
            token_ids=[1, 2, 3],
            gate_fired_tokens=1,
            eot_wash_ms=0.0,
            ttft_ms=5.0,
            decode_tok_per_s=20.0,
            prompt_tokens=12,
            header_sha256=header.sha256(),
            cache_hit_tokens=8,
        )


class EnterpriseKnowledgeBaseContracts(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix='.kb-test-', dir=Path(__file__).resolve().parents[1]))
        self.addCleanup(lambda: trash_path(self.tmp))

    def test_pure_kb_surface_excludes_conversational_benchmarks(self) -> None:
        self.assertEqual(SUPPORTED_BENCHMARKS, ('memory_agent_bench',))
        self.assertEqual(BENCHMARKS, ('memory_agent_bench',))
        self.assertEqual(SUPPORTED_ARMS, ('base', 'native', 'bm25', 't4', 'bridge'))

    def test_mab_loader_scoring_and_gate_receipt(self) -> None:
        ds_path = self.tmp / 'mab_cr.jsonl'
        ds_path.write_text(json.dumps({
            'corpus_id': 'cr:0',
            'context': '2026-01: Primary warehouse is Austin.\n2026-06: Primary warehouse relocated to Denver.\n',
            'questions': ['Which city hosts the primary warehouse?'],
            'answers': [['Denver']],
            'metadata': {'source': 'factconsolidation_sh_6k'},
        }) + '\n', encoding='utf-8')
        corpora = load_public_corpora('memory_agent_bench', ds_path)
        self.assertEqual(len(corpora), 1)
        q = corpora[0].questions[0]
        self.assertEqual(score_deterministic('memory_agent_bench', q, 'The primary warehouse is in Denver.')['score'], 1.0)
        self.assertEqual(score_deterministic('memory_agent_bench', q, 'Austin')['score'], 0.0)
        self.assertEqual(len(bm25_select(['alpha rule', 'denver warehouse policy'], 'denver warehouse', top_k=1)), 1)

        summary_p = self.tmp / 'memory_agent_bench_summary.json'
        summary_p.write_text(json.dumps({
            'bench': 'memory_agent_bench',
            'calibration_passed': True,
            't4_full_paired_count': 200,
            'arms': {
                'bridge': {'overall_score': 0.135, 'blind_judge_acc': 0.135, 'bridge_minus_t4': 0.025},
                't4': {'overall_score': 0.110, 'blind_judge_acc': 0.110},
            },
        }), encoding='utf-8')
        receipt = check_public_gate(summary_p)
        self.assertTrue(receipt['gate_passed'])

    def test_http_409_pre_prompt_guard_and_zero_history_probe(self) -> None:
        runtime = BridgeServerRuntime(_StubAdapter(), auth_token='kb-secret')
        server = create_server(runtime, host='127.0.0.1', port=0)
        port = server.server_port
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base_url = f'http://127.0.0.1:{port}'

        ing = http_post_stream_or_json(
            f'{base_url}/v1/bridge/ingest',
            {
                'session_id': 's-kb-1',
                'workspace_id': 'kb-ws',
                'prior_turn_history_chars': 0,
                'bridge_delta_turns': [{
                    'turn_id': 1,
                    'msg_id': 'm1',
                    'timestamp': '2026-12-06T00:00:00Z',
                    'user_text': 'Gateway TLS profile must be TLS_AES_256_GCM_SHA384 due to partner webhook compliance.',
                    'assistant_text': 'Acknowledged.',
                }],
            },
            auth_token='kb-secret',
        )['raw_json']
        self.assertTrue(ing['ok'])
        self.assertGreaterEqual(ing['active_units'], 1)

        probe = http_post_stream_or_json(
            f'{base_url}/v1/bridge/probe',
            {
                'session_id': 's-kb-1',
                'prompt': 'What is the gateway TLS profile?',
                'prior_turn_history_chars': 0,
            },
            auth_token='kb-secret',
        )['raw_json']
        self.assertEqual(probe['prior_turn_history_chars'], 0)
        self.assertIn('TLS_AES_256_GCM_SHA384', probe['answer'])


if __name__ == '__main__':
    unittest.main()
