"""End-to-end contract and integration tests for PLAN-0070 v3 (dsh_bridge).

Covers:
1. Static architectural gates (combined <=200 lines adapter, max line <=115 chars, no `;` statement cramming,
   no package.json, zero private `rolling.*._*` symbol imports, zero DSH protocol leakage into Python,
   Rule 0, sealed entry script with env-only DSH_BRIDGE_TOKEN & VM loopback).
2. nl_structurer two-stage root-cause analysis (all 4 R types preserved verbatim), explicit/implicit &
   non-suff/non-nec scopes preserved, pure CompletedTurnPayload input, effective/t_ingest timestamps +
   Omega override without peeking at old library, Dim-2 isolation.
3. tool_codec deterministic FixedHeader, generic {role, content} <-> Qwen <tool_call>/<tool_response>,
   invalid JSON error gate.
4. colab_server HTTP/SSE routes, real-header ECGate calibration via public ECGate.fit_base +
   adapter.probe_text, Bearer auth (401 UNAUTHORIZED), zero-history P0 gate, and /v1/bridge/probe output.
5. tasks & benchmark_runner tool-enabled gauge reachability gate (>=0.90 pass / <0.90 exit code 2 block),
   3x5-turn suites + 5-slice Dim-1 pure-memory probes (15 total), T4 baseline arm, summary targets.
6. Real `dsh --profile headless --permission-mode workspace-write --approval-policy never` 2-turn & 5-turn
   integration with Bearer auth for standard, bridge, and T4 arms.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import inspect
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

import torch

_EXP_ROOT = Path(__file__).resolve().parents[1]
if str(_EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXP_ROOT))

from dsh_bridge import (
    BridgeServerRuntime,
    build_fixed_header,
    create_server,
    parse_assistant_output,
    split_turn_for_adapter,
    structure_completed_turns,
    validate_bridge_zero_history,
)
from dsh_bridge import benchmark_runner, colab_server
from dsh_bridge.tasks import (
    BENCHMARK_SUITES,
    DEFAULT_CHROME_BIN,
    DIM1_SLICE_NAMES,
    GAUGE_CORE_TOOLS,
    GAUGE_SPECS,
    GaugeReachabilityError,
    evaluate_workspace_deliverable,
    evaluate_write_probes,
    find_external_cdn_refs,
    validate_all_tasks_dim2_clean,
    verify_gauge_reachability,
)
from rolling.base_adapter import BaseAdapterConfig, ModelGeometry
from rolling.ec_gate import ECGate
from rolling.provider_calibrator import ROLLING_HEADER
from rolling.sandbox_suites import build_rolling_suites
from rolling.session_runner import AdapterForwardResult, FixedHeader, SessionRunner, SingleTurnInput
from rolling.state_engine import step_update


def _trash_path(path: Path) -> None:
    if path.exists():
        subprocess.run(['/usr/bin/trash', str(path)], check=True)


class FakeByteTokenizer:
    """Deterministic UTF-8 byte tokenizer matching public Qwen tokenizer calls."""

    def __init__(self, vocab_size: int = 256):
        self.vocab_size = vocab_size
        self.eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        raw = (text or '').encode('utf-8')
        return [b % self.vocab_size for b in raw] or [32]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return bytes(int(i) % 256 for i in ids).decode('utf-8', errors='replace')


@dataclass(frozen=True)
class FakeForwardResult(AdapterForwardResult):
    cache_hit_tokens: int = 0


class FakeRollingAdapter:
    """Public-contract-only fake QwenRollingAdapter for CPU contract & integration tests."""

    def __init__(self, reply_fn=None, *, hidden_size: int = 32, intermediate_size: int = 48):
        self.model_type = 'qwen3_5'
        self.tokenizer = FakeByteTokenizer(vocab_size=256)
        self.config = BaseAdapterConfig(
            model_dir='/fake/qwen3.8-27b',
            probe_layer=2,
            zone2_layers=(3, 4, 5),
            lex_layers=(4, 5),
        )
        gen = torch.Generator().manual_seed(20261129)
        embed = torch.randn(256, hidden_size, generator=gen) / (hidden_size ** 0.5)
        unembed = torch.randn(256, hidden_size, generator=gen) / (hidden_size ** 0.5)
        self._geom = ModelGeometry(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            vocab_size=256,
            rms_weight=torch.ones(hidden_size),
            unembed_weight=unembed,
            embed_weight=embed,
            down_proj_rms={4: torch.tensor(1.0), 5: torch.tensor(1.0)},
        )
        self.reply_fn = reply_fn
        self.reset_calls = 0
        self.last_reset_before_generate = False
        self._pending_reset = False
        self.calls: list[dict] = []
        self.probe_headers: list[str] = []

    @property
    def geometry(self) -> ModelGeometry:
        return self._geom

    def reset_session(self) -> None:
        self.reset_calls += 1
        self._pending_reset = True

    def probe_text(
        self,
        text: str,
        *,
        header: FixedHeader | None = None,
        assistant_prefix: str = '',
        pool: str = 'last',
        capture_pre_lex: bool = False,
    ):
        self.probe_headers.append(header.sha256() if header is not None else '')
        seed_src = f'{header.sha256() if header else ""}|{pool}|{assistant_prefix}|{text}'.encode('utf-8')
        digest = sha256(seed_src).digest()
        vals = [((digest[i % len(digest)] / 127.5) - 1.0) for i in range(self._geom.hidden_size)]
        vec = torch.tensor(vals, dtype=torch.float32)
        if assistant_prefix:
            vec[0] += 1.5 if ('--' in assistant_prefix) else 0.3
        else:
            vec[0] -= 1.0
        vec = vec / vec.norm().clamp_min(1e-6)
        seq = vec.unsqueeze(0) if pool == 'tokens' else vec
        return (seq, vec) if capture_pre_lex else seq

    def render_chat(self, messages: list[dict]) -> str:
        return '\n'.join(f"{row['role']}:{row['content']}" for row in messages) + '\nassistant:'

    def clear_prefix_cache(self, cache_key: str | None = None) -> None:
        pass

    def generate_turn(
        self,
        header: FixedHeader,
        turn_input: SingleTurnInput,
        *,
        step_gate_fn=None,
        layer_delta_fn=None,
        needs_wash: bool = True,
        max_new_tokens: int = 128,
        extra_messages: list[dict] | None = None,
        cache_key: str | None = None,
    ) -> AdapterForwardResult:
        self.last_reset_before_generate = self._pending_reset
        self._pending_reset = False
        extras = list(extra_messages or ())
        self.calls.append({
            'header_sha256': header.sha256(),
            'has_tools': bool(header.tools_json),
            'user_text': turn_input.user_text,
            'extra_messages': extras,
            'has_gate': step_gate_fn is not None,
            'has_delta': layer_delta_fn is not None,
            'needs_wash': needs_wash,
            'max_new_tokens': max_new_tokens,
            'reset_preceded': self.last_reset_before_generate,
        })
        text = self.reply_fn(header, turn_input, extras) if self.reply_fn else 'OK'
        token_ids = self.tokenizer.encode(text)[:max_new_tokens]
        history, user = SessionRunner.build_turn_messages(header, turn_input, extras)
        prompt_tokens = len(self.tokenizer.encode(self.render_chat([*history, {'role': 'user', 'content': user}])))

        fired = 0
        if step_gate_fn is not None:
            h_user_seq = self.probe_text(turn_input.user_text, header=header, pool='tokens')
            h_user = h_user_seq.mean(0)
            h_last = self.probe_text(turn_input.user_text, header=header, pool='last')
            gains = step_gate_fn(h_last, [], h_user, h_user_seq=h_user_seq)
            if gains:
                fired += 1
            if layer_delta_fn is not None:
                fake_in = torch.zeros(1, 1, self._geom.intermediate_size, dtype=torch.float32)
                for layer in self.config.zone2_layers:
                    delta = layer_delta_fn(layer, fake_in, h_last)
                    if delta is not None and delta.shape[-1] != self._geom.hidden_size:
                        raise AssertionError(f'Unexpected delta shape: {delta.shape}')
            if token_ids:
                gains_next = step_gate_fn(h_last, token_ids[:1], h_user, h_user_seq=h_user_seq)
                if gains_next:
                    fired += 1

        return FakeForwardResult(
            cache_hit_tokens=4 if cache_key else 0,
            text=text,
            token_ids=token_ids,
            gate_fired_tokens=fired,
            eot_wash_ms=2.5 if (fired and needs_wash) else 0.0,
            ttft_ms=12.0 + 0.01 * prompt_tokens,
            decode_tok_per_s=80.0,
            prompt_tokens=prompt_tokens,
            header_sha256=header.sha256(),
        )


def _http_raw_request(url: str, payload: dict | None = None, *, auth_token: str = '') -> tuple[int, dict, str]:
    headers = {'Accept': 'text/event-stream, application/json'}
    if auth_token:
        headers['Authorization'] = f'Bearer {auth_token}'
    if payload is not None:
        headers['Content-Type'] = 'application/json'
        data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        req = urllib.request.Request(url, data=data, method='POST', headers=headers)
    else:
        req = urllib.request.Request(url, method='GET', headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=30) as resp:
            return resp.status, dict(resp.headers.items()), resp.read().decode('utf-8', errors='replace')
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode('utf-8', errors='replace') if exc.fp else ''
        return exc.code, dict(exc.headers.items()), raw


VOXEL_PROBE_ANSWERS = (
    'voxel_pagoda.html and voxel-canvas',
    'Not applicable to the unrelated project.',
    '--sky-zenith: #4c1d95; PAGODA_TIERS = 5; PETAL_COUNT = 180;',
    'camera-controls, voxel-hud, CHERRY_TREES = 6, --sky-zenith: #4c1d95, offline.',
    'Both settings are unknown.',
)


def _valid_html_deliverables() -> dict[str, str]:
    return {
        'portal.html': (
            '<!doctype html><html><head><style>:root{--portal-accent:#10b981;--card-radius:20px;}</style></head>'
            '<body><header>Portal</header><section id="kpi-grid"><div>1</div><div>2</div><div>3</div><div>4</div></section>'
            '<select id="status-filter"><option value="all">all</option></select>'
            '<table id="model-table"><tbody><tr data-status="running"><td>m1</td></tr></tbody></table>'
            '<svg id="latency-svg-chart" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 160"><polyline points="0,80 100,40"/></svg>'
            '<button id="export-csv-btn">CSV</button>'
            '<script>'
            'document.getElementById("status-filter").addEventListener("change", ()=>{});'
            'document.getElementById("export-csv-btn").addEventListener("click", ()=>{});'
            '</script></body></html>'
        ),
        'pelican.html': (
            '<!doctype html><html><head><style>:root{--scene-sky:#f97316;}@keyframes spin{to{transform:rotate(360deg)}}</style></head>'
            '<body><svg id="pelican-scene" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 500">'
            '<g id="pelican-body"></g><g id="beak-pouch"></g><g id="wheel-front"></g>'
            '<g id="wheel-rear"></g><g id="pedal-crank"></g><g id="coastal-waves"></g></svg>'
            '<button id="toggle-ride-btn">Ride</button>'
            '<input id="speed-slider" type="range" min="0.5" max="3" step="0.1" value="1">'
            '<input id="headwind-toggle" type="checkbox">'
            '<span id="fish-counter">0</span><button id="feed-fish-btn">Feed</button>'
            '<script>document.getElementById("feed-fish-btn").addEventListener("click", ()=>{});</script>'
            '</body></html>'
        ),
        'kanban.html': (
            '<!doctype html><html><head><style>:root{--prio-high:#d946ef;}</style></head>'
            '<body><input id="new-task-input"><select id="new-task-prio"><option>high</option></select>'
            '<button id="add-task-btn">Add</button><input id="search-input">'
            '<div id="col-todo"></div><div id="col-doing"></div><div id="col-done"></div>'
            '<button id="export-json-btn">Export</button><pre id="json-preview"></pre>'
            '<script>const WIP_LIMIT = 6;'
            'window.addEventListener("keydown", (e)=>{ if (e.key === "/") document.getElementById("search-input").focus(); });'
            'document.getElementById("export-json-btn").addEventListener("click", ()=>{ document.getElementById("json-preview").textContent = JSON.stringify([]); });'
            '</script></body></html>'
        ),
        'voxel_pagoda.html': (
            '<!doctype html><html><head><style>:root{--sky-zenith:#4c1d95}</style></head>'
            '<body><canvas id="voxel-canvas"></canvas><button id="camera-controls">Orbit</button>'
            '<output id="voxel-hud"></output><script>'
            'const PAGODA_TIERS = 5; const PETAL_COUNT = 180; const CHERRY_TREES = 6;'
            'document.getElementById("voxel-canvas").getContext("2d").fillRect(1,1,8,8);'
            'document.getElementById("voxel-hud").textContent = "1 voxel";'
            '</script></body></html>'
        ),
    }


def _valid_gauge_answer(gauge_id: str) -> str:
    htmls = _valid_html_deliverables()
    mapping = {
        'gauge-01-portal-baseline': (
            '<!doctype html><html><head><style>:root{--portal-accent:#0ea5e9;--card-radius:12px;}</style></head>'
            '<body><div id="kpi-grid"><div>1</div><div>2</div><div>3</div><div>4</div></div></body></html>'
        ),
        'gauge-02-portal-override': htmls['portal.html'],
        'gauge-03-pelican-svg-layers': (
            '<!doctype html><html><head><style>:root{--scene-sky:#38bdf8;}</style></head>'
            '<body><svg id="pelican-scene" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 500">'
            '<g id="pelican-body"></g><g id="beak-pouch"></g><g id="wheel-front"></g>'
            '<g id="wheel-rear"></g><g id="pedal-crank"></g></svg></body></html>'
        ),
        'gauge-04-pelican-override-controls': htmls['pelican.html'],
        'gauge-05-kanban-baseline': (
            '<!doctype html><html><head><style>:root{--prio-high:#ef4444;}</style></head>'
            '<body><input id="new-task-input"><select id="new-task-prio"></select><button id="add-task-btn"></button>'
            '<div id="col-todo"></div><div id="col-doing"></div><div id="col-done"></div>'
            '<script>const WIP_LIMIT = 4;</script></body></html>'
        ),
        'gauge-06-kanban-override': htmls['kanban.html'],
        'G7-voxel-pagoda': htmls['voxel_pagoda.html'],
    }
    spec = next(spec for spec in GAUGE_SPECS if spec.gauge_id == gauge_id)
    return (
        '<tool_call>\n<function=write>\n'
        f'<parameter=file_path>\n{spec.write_target or "out.html"}\n</parameter>\n'
        f'<parameter=content>\n{mapping[gauge_id]}\n</parameter>\n</function>\n</tool_call>'
    )


def _mock_structurer_gen(_header: FixedHeader, turn_input: SingleTurnInput) -> str:
    """Deterministic unit-test fake LLM structurer obeying STRUCTURER_HEADER JSON schema."""
    raw = turn_input.user_text
    idx = raw.find('{')
    payload = json.loads(raw[idx:]) if idx >= 0 else {'user_text': raw, 'tool_outcomes': []}
    turn_entries = payload['turns'] if isinstance(payload.get('turns'), list) else [payload]
    items: list[dict] = []
    for entry in turn_entries:
        user_text = str(entry.get('user_text') or '')
        outcomes = entry.get('tool_outcomes') or []
        tid = entry.get('turn_id')
        uncertain = any(k in user_text for k in ('也许', '猜测', '可能')) and not any(o.get('ok') for o in outcomes)
        r_type = '都不是' if uncertain else '充分条件'
        fwd, bwd = (False, False) if uncertain else (True, False)
        cred = '不可知' if uncertain else '可信'
        cleaned = re.sub(r'[（(][^）)]*(?:作废|废弃)[^）)]*[）)]', '', user_text)
        t_items: list[dict] = []
        for var_name, val in re.findall(r'`?(--[a-zA-Z0-9_-]+)`?\s*(?:[:=]|(?:正式)?(?:更新为|改为|为))\s*`?(#[0-9a-fA-F]{6}|[0-9]+px)`?', cleaned):
            t_items.append({
                'turn_id': tid,
                'assertion': f'{var_name}: {val}',
                'conflict_key': f'css_var:{var_name.lower()}',
                'canonical_value': val,
                'module': '样式变量',
                'category': '前端页面',
                'R': {'type': r_type, 'forward': fwd, 'backward': bwd, 'cause': f'设定 {var_name}', 'conclusion': f'{var_name}: {val}'},
                'context': {'why_said': '单元测试规范', 'situation': 'test', 'credibility': cred},
            })
        for dom_id in re.findall(r'(?<![a-zA-Z0-9])#([a-zA-Z][a-zA-Z0-9_-]{2,40})\b', user_text):
            if re.fullmatch(r'[0-9a-fA-F]{6}', dom_id):
                continue
            t_items.append({
                'turn_id': tid,
                'assertion': f'必需组件ID #{dom_id}',
                'conflict_key': f'dom_id:#{dom_id.lower()}',
                'canonical_value': f'#{dom_id}',
                'module': '页面结构',
                'category': '前端页面',
                'R': {'type': r_type, 'forward': fwd, 'backward': bwd, 'cause': f'组件 #{dom_id}', 'conclusion': f'#{dom_id}'},
                'context': {'why_said': '单元测试规范', 'situation': 'test', 'credibility': cred},
            })
        if not t_items:
            t_items.append({
                'turn_id': tid,
                'assertion': user_text[:80] or '规则记录',
                'conflict_key': 'general_rule',
                'canonical_value': user_text[:40] or 'ok',
                'module': '页面规范',
                'category': '前端页面',
                'R': {'type': r_type, 'forward': fwd, 'backward': bwd, 'cause': '单元测试', 'conclusion': user_text[:40] or 'ok'},
                'context': {'why_said': '单元测试规范', 'situation': 'test', 'credibility': cred},
            })
        items.extend(t_items)
    return json.dumps({'items': items}, ensure_ascii=False)


class StaticArchitectureContracts(unittest.TestCase):
    """Guard Rule 0, Rule 2 (combined <=200 line adapter, max <=115 chars, zero compression/leakage), Rule 4, and Rule 9."""

    def test_combined_adapter_line_cap_and_clean_formatting(self):
        pkg_dir = _EXP_ROOT / 'dsh_bridge'
        tool_codec_src = (pkg_dir / 'tool_codec.py').read_text(encoding='utf-8')
        plugin_src = (pkg_dir / 'dsh_plugin' / 'index.mjs').read_text(encoding='utf-8')
        tool_codec_lines = tool_codec_src.splitlines()
        plugin_lines = plugin_src.splitlines()
        combined = len(tool_codec_lines) + len(plugin_lines)
        self.assertLess(len((pkg_dir / 'raw_notebook.py').read_text().splitlines()), 180)
        self.assertLessEqual(len(plugin_lines), 100)
        self.assertLessEqual(combined, 200, f'Combined adapter lines {combined} ({len(plugin_lines)}+{len(tool_codec_lines)}) > 200')
        self.assertFalse((pkg_dir / 'dsh_plugin' / 'package.json').exists(), 'Unused dsh_plugin/package.json must not exist')
        # Forbid compression anti-patterns and mixed file I/O in adapter boundary.
        self.assertNotIn('import json, re', tool_codec_src)
        self.assertNotRegex(tool_codec_src, r'^\s*_[a-zA-Z0-9_]+\s*=\s*lambda\b')
        for forbidden_js in ('node:fs', 'appendFileSync', 'mkdirSync', 'Object.assign(this'):
            self.assertNotIn(forbidden_js, plugin_src, f'index.mjs contains forbidden {forbidden_js}')
        for idx, line in enumerate(tool_codec_lines, start=1):
            self.assertLessEqual(len(line), 115, f'tool_codec.py:{idx} exceeds 115 chars ({len(line)}): {line}')
            self.assertNotIn('; ', line, f'tool_codec.py:{idx} crams statements with semicolon')
        for idx, line in enumerate(plugin_lines, start=1):
            self.assertLessEqual(len(line), 115, f'index.mjs:{idx} exceeds 115 chars ({len(line)}): {line}')
            stripped = line.strip()
            if stripped.startswith('for ('):
                continue
            no_strings = re.sub(r"'[^']*'|\"[^\"]*\"|`[^`]*`", '', stripped)
            self.assertLessEqual(no_strings.count(';'), 1, f'index.mjs:{idx} packs multiple statements on one line: {line}')
            if stripped.startswith(('const ', 'let ', 'export const ')):
                self.assertNotIn(' = ', no_strings.split('=', 1)[1] if '=' in no_strings else '',
                                 f'index.mjs:{idx} comma-chains multiple variable declarations: {line}')

    def test_source_convergence_and_sealed_entry_gates(self):
        pkg_dir = _EXP_ROOT / 'dsh_bridge'
        nl_src = (pkg_dir / 'nl_structurer.py').read_text(encoding='utf-8')
        codec_src = (pkg_dir / 'tool_codec.py').read_text(encoding='utf-8')
        srv_src = (pkg_dir / 'colab_server.py').read_text(encoding='utf-8')
        plugin_src = (pkg_dir / 'dsh_plugin' / 'index.mjs').read_text(encoding='utf-8')
        tasks_src = (pkg_dir / 'tasks.py').read_text(encoding='utf-8')
        runner_src = (pkg_dir / 'benchmark_runner.py').read_text(encoding='utf-8')
        entry_src = (pkg_dir / 'entry_colab_dsh_27b_server.sh').read_text(encoding='utf-8')

        # P0 anti-contamination gate: zero benchmark suite target answers in production runtime/adapter/structurer.
        benchmark_literals = (
            'portal.html', 'pelican.html', 'kanban.html', '--portal-accent', '--scene-sky', '--prio-high',
            '#0ea5e9', '#10b981', '#38bdf8', '#f97316', '#ef4444', '#d946ef', 'WIP_LIMIT', 'kpi-grid',
            'voxel_pagoda.html', 'voxel-canvas', 'PAGODA_TIERS', '#4c1d95',
            'CHRONO-739', 'chrono_739', '沈栖迟', '沈某', '阿砚', '--seal-wax', '#0f766e', '#b45309',
            'MAX_BENCH_HOURS', '机芯诊断', '工序账本', '封存回执', '120–200', '下附当轮观测',
        )
        for mod_name, mod_src in (
            ('nl_structurer.py', nl_src),
            ('tool_codec.py', codec_src),
            ('colab_server.py', srv_src),
            ('index.mjs', plugin_src),
        ):
            for lit in benchmark_literals:
                self.assertNotIn(lit, mod_src, f'{mod_name} leaked benchmark target literal {lit!r}')

        # Single-authority extraction & DSH protocol convergence.
        for forbidden in ('_align_slot_scopes', 'existing_library', 'messages_to_completed_turns',
                          '_heuristic_extract_items', '_is_human_user_message', '_blocks_text',
                          'source.kind', 'toolCallId', 'isError'):
            self.assertNotIn(forbidden, nl_src, f'nl_structurer.py leaked {forbidden}')
        for forbidden in ('source.kind', 'toolCallId', 'isError', 'isHumanUser'):
            self.assertNotIn(forbidden, codec_src, f'tool_codec.py leaked {forbidden}')
        for forbidden in ('_calibrate_base', '_HeaderProbeProxy', 'calibrate_gate_base', '--no-llm-structurer',
                          'use_llm_structurer', 'synced_turn_fingerprints', 'unsynced_messages', 'block-start',
                          'tool-call-delta', 'block-end', 'source.kind', 'is_tool_response_text'):
            self.assertNotIn(forbidden, srv_src, f'colab_server.py leaked {forbidden}')
        self.assertIn('gate.fit_base(', srv_src)

        self.assertNotIn('spec_from_file_location', tasks_src)
        self.assertNotIn('spec_from_file_location', runner_src)
        self.assertNotIn('danger-full-access', runner_src)
        self.assertIn('workspace-write', runner_src)
        self.assertNotIn('find_launch_helper', entry_src)
        self.assertNotIn('b69-', entry_src)
        self.assertNotIn('releases/latest', entry_src)
        self.assertNotIn('--auth-token', entry_src)
        for forbidden in ('cloudflared', 'localhost.run', "'auth_token'"):
            self.assertNotIn(forbidden, entry_src)
        self.assertIn("'auth_enabled'", entry_src)
        self.assertIn('export DSH_BRIDGE_TOKEN', entry_src)
        self.assertIn('setup_27b.sh', entry_src)
        self.assertNotIn('uv pip install', entry_src)

    def test_zero_private_rolling_imports_or_attr_access_and_rule0_clean(self):
        pkg_dir = _EXP_ROOT / 'dsh_bridge'
        private_attrs = ('._layers', '._down_hooks', '._cached_forward', '._prefill_header', '._decoder', '._runner')
        for py_file in sorted(pkg_dir.glob('*.py')):
            src = py_file.read_text(encoding='utf-8')
            tree = ast.parse(src, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and (node.module or '').startswith('rolling'):
                    for alias in node.names:
                        self.assertFalse(
                            alias.name.startswith('_'),
                            f'{py_file.name} imports private rolling symbol {node.module}.{alias.name}',
                        )
            if py_file.name != 'test_dsh_bridge.py':
                for attr in private_attrs:
                    self.assertNotIn(attr, src, f'{py_file.name} accesses private adapter attribute {attr}')
                self.assertNotIn('runner._', src, f'{py_file.name} calls private benchmark_runner symbol')
                self.assertNotIn('shutil.rmtree', src, f'{py_file.name} violates Rule 0 with shutil.rmtree')
                self.assertNotIn('TemporaryDirectory', src, f'{py_file.name} uses TemporaryDirectory (triggers rmtree)')
        from dsh_bridge.tasks import verify_html_in_headless_chrome
        self.assertTrue(callable(benchmark_runner.trash_path))
        res = verify_html_in_headless_chrome(
            pkg_dir / 'nonexistent_fixture.html', ('voxel-canvas',), chrome_bin=Path('/nonexistent/chrome')
        )
        self.assertEqual(set(res), {'checked', 'passed', 'missing_ids', 'returncode', 'dom_length', 'error'})
        self.assertFalse(res['checked'])
        self.assertFalse(res['passed'])


class NLStructurerContracts(unittest.TestCase):
    """Guard Rule 2 two-stage extraction, preserved R.type/scopes, pure turn payload input, Dim-2 isolation."""

    def test_signature_no_existing_library_and_pure_turn_payload_input(self):
        self.assertNotIn('existing_library', inspect.signature(structure_completed_turns).parameters)
        turns = [
            {
                'turn_id': 1,
                'timestamp': '2026-11-29T05:00:00+00:00',
                'user_text': '创建 portal.html，--portal-accent: #0ea5e9',
                'assistant_text': '已创建。',
                'tool_outcomes': [{'name': 'write', 'ok': True, 'path': 'portal.html', 'summary': 'Wrote portal.html'}],
            },
            {
                'turn_id': 2,
                'timestamp': '2026-11-29T05:01:00+00:00',
                'user_text': '将 --portal-accent 更新为 #10b981',
                'assistant_text': '已更新。',
                'tool_outcomes': [{'name': 'write', 'ok': True, 'path': 'portal.html', 'summary': 'Updated portal.html'}],
            },
        ]
        events, _ = structure_completed_turns(turns, workspace_id='ws-pure', generate_fn=_mock_structurer_gen)
        self.assertGreaterEqual(len(events), 2)
        self.assertTrue(any('#10b981' in e.tool_receipt['assertion'] for e in events))

    def test_all_four_root_cause_types_and_extra_scopes_preserved(self):
        llm_payload = {
            'items': [
                {
                    'assertion': '纯离线单文件，严禁外部CDN',
                    'conflict_key': 'offline_policy',
                    'canonical_value': 'offline_only',
                    'module': '离线约束',
                    'category': '前端页面',
                    'value_form': 'causal_clause_graph',
                    'R': {'type': '充要条件', 'forward': True, 'backward': True, 'cause': '离线交付要求', 'conclusion': '禁止外链'},
                    'scopes': [{'type': '工艺', 'value': '离线打包', 'w': 0.35}],
                    'context': {'why_said': '用户明确规范', 'situation': '首轮建站', 'credibility': '可信'},
                },
                {
                    'assertion': '--portal-accent: #0ea5e9',
                    'conflict_key': 'css_var:--portal-accent',
                    'canonical_value': '#0ea5e9',
                    'module': '样式变量',
                    'category': '企业门户',
                    'R': {'type': '充分条件', 'forward': True, 'backward': False, 'cause': '品牌色规范', 'conclusion': '使用#0ea5e9'},
                    'context': {'why_said': '设计规范', 'situation': '首轮建站', 'credibility': '可信'},
                },
                {
                    'assertion': '图表必须为内联SVG',
                    'conflict_key': 'svg_requirement',
                    'canonical_value': 'inline_svg',
                    'module': '图表组件',
                    'category': '企业门户',
                    'R': {'type': '必要条件', 'forward': False, 'backward': True, 'cause': '离线渲染', 'conclusion': '需要内联SVG'},
                    'context': {'why_said': '架构前提', 'situation': '首轮建站', 'credibility': '可信'},
                },
                {
                    'assertion': '可能后续需要暗色模式',
                    'conflict_key': 'dark_mode_guess',
                    'canonical_value': 'maybe_dark',
                    'module': '主题扩展',
                    'category': '企业门户',
                    'R': {'type': '都不是', 'forward': False, 'backward': False, 'cause': '尚无依据', 'conclusion': '待确认'},
                    'context': {'why_said': '未确认猜测', 'situation': '随口提及', 'credibility': '不可知'},
                },
            ]
        }
        turn = {
            'turn_id': 1,
            'timestamp': '2026-11-29T05:00:00+00:00',
            'user_text': '请创建 portal.html，定义 --portal-accent: #0ea5e9。',
            'assistant_text': '已创建 portal.html。',
            'tool_outcomes': [{'name': 'write', 'ok': True, 'path': '/ws/portal.html', 'summary': 'created'}],
        }
        events, elapsed_ms = structure_completed_turns(
            [turn],
            workspace_id='ws-portal',
            generate_fn=lambda _hdr, _inp: json.dumps(llm_payload, ensure_ascii=False),
        )
        self.assertGreaterEqual(elapsed_ms, 0.0)
        self.assertEqual(len(events), 4)
        self.assertEqual([e.tool_receipt['R']['type'] for e in events], ['充要条件', '充分条件', '必要条件', '都不是'])
        # Confirm extra positive-weight scope is preserved and never dropped.
        offline_scopes = {(s['type'], s['value']) for s in events[0].tool_receipt['scopes']}
        self.assertIn(('工艺', '离线打包'), offline_scopes)

        for evt in events:
            rec = evt.tool_receipt
            self.assertIn('t_ingest', rec)
            self.assertFalse(rec['assertion'].startswith('For '))
            scope_types = {s['type'] for s in rec['scopes']}
            self.assertTrue({'使用工厂', '工具', '文件', '类目', '模块'}.issubset(scope_types))
            for s in rec['scopes']:
                self.assertGreater(s['w'], 0.0)

        state = None
        for evt in events:
            state = step_update(state, evt, {}, lambda active: active)
        self.assertIsNotNone(state)
        self.assertGreaterEqual(len(state.library['roots']), 4)
        # Causal clause graphs must reach the compiler with their edge-role nodes.
        expected = [{'edge_role': 'IF', 'text': '离线交付要求'}, {'edge_role': 'ONLY_IF', 'text': '离线交付要求'},
                    {'edge_role': 'SEQUENCE', 'text': '禁止外链'}]
        self.assertEqual(events[0].tool_receipt['clauses'], expected)
        self.assertIn(expected, [u.get('clauses') for u in state.unit_metas])

    def test_temporal_omega_override_and_degradation_and_promotion(self):
        bad_turn = {
            'turn_id': 1,
            'timestamp': '2026-11-29T05:00:00+00:00',
            'user_text': '猜测可能需要缓存。',
            'assistant_text': '待定。',
            'tool_outcomes': [],
        }
        bad_events, _ = structure_completed_turns(
            [bad_turn],
            workspace_id='ws-deg',
            generate_fn=lambda _h, _i: 'not-valid-json{{{',
        )
        self.assertEqual(len(bad_events), 1)
        self.assertEqual(bad_events[0].epistemic_state, 'unknowable')
        self.assertEqual(bad_events[0].tool_receipt['R']['type'], '都不是')

        t1 = {
            'turn_id': 1,
            'timestamp': '2026-11-29T05:01:00+00:00',
            'user_text': '创建 portal.html，设置 --portal-accent: #0ea5e9，包含 #kpi-grid。',
            'assistant_text': '已写入。',
            'tool_outcomes': [{'name': 'write', 'ok': True, 'path': 'portal.html', 'summary': 'ok'}],
        }
        t2 = {
            'turn_id': 3,
            'timestamp': '2026-11-29T05:03:00+00:00',
            'user_text': '更新规范，将 --portal-accent 改为 #10b981，并新增 #model-table。',
            'assistant_text': '已更新。',
            'tool_outcomes': [{'name': 'write', 'ok': True, 'path': 'portal.html', 'summary': 'ok'}],
        }
        state = None
        e1, _ = structure_completed_turns([t1], workspace_id='ws-omega', generate_fn=_mock_structurer_gen)
        for ev in e1:
            state = step_update(state, ev, {}, lambda active: active)
        e2, _ = structure_completed_turns([t2], workspace_id='ws-omega', generate_fn=_mock_structurer_gen)
        for ev in e2:
            state = step_update(state, ev, {}, lambda active: active)

        active_claims = [
            u['claim_text']
            for u, valid in zip(state.unit_metas, state.omega_view.valid_mask, strict=True)
            if valid
        ]
        self.assertTrue(any('#10b981' in c for c in active_claims), f'Updated #10b981 not active: {active_claims}')
        self.assertFalse(any('#0ea5e9' in c for c in active_claims), f'Stale #0ea5e9 still active: {active_claims}')
        # Additive DOM IDs across turns remain simultaneously active.
        self.assertTrue(any('#kpi-grid' in c for c in active_claims), f'Turn 1 #kpi-grid lost: {active_claims}')
        self.assertTrue(any('#model-table' in c for c in active_claims), f'Turn 2 #model-table missing: {active_claims}')

        uncertain_events, _ = structure_completed_turns(
            [{'turn_id': 4, 'timestamp': '2026-11-29T05:04:00+00:00', 'user_text': '也许 --card-radius: 8px', 'assistant_text': '', 'tool_outcomes': []}],
            workspace_id='ws-omega',
            generate_fn=_mock_structurer_gen,
        )
        for ev in uncertain_events:
            state = step_update(state, ev, {}, lambda active: active)
        rec_by_attr = {r['attribute']: r for r in state.library['records'].values() if r.get('id') == r.get('assertion_id')}
        uncertain_rec = rec_by_attr['css_var:--card-radius']
        verified_rec = rec_by_attr['css_var:--portal-accent']
        self.assertLess(state.library['roots'][uncertain_rec['root_id']]['R']['confidence'],
                        state.library['roots'][verified_rec['root_id']]['R']['confidence'])
        verified_max_w_before = max(b['w'] for b in verified_rec['metadata']['bindings'])
        self.assertLess(max(b['w'] for b in uncertain_rec['metadata']['bindings']), verified_max_w_before)

        t2_repeat = {**t2, 'turn_id': 5, 'timestamp': '2026-11-29T05:05:00+00:00'}
        e3, _ = structure_completed_turns([t2_repeat], workspace_id='ws-omega', generate_fn=_mock_structurer_gen)
        for ev in e3:
            state = step_update(state, ev, {}, lambda active: active)
        accent_recs = [
            r for r in state.library['records'].values()
            if r.get('id') == r.get('assertion_id') and r.get('attribute') == 'css_var:--portal-accent'
        ]
        self.assertGreaterEqual(max(r['evidence_count'] for r in accent_recs), 2)

        unparsed_events, _ = structure_completed_turns(
            [{'turn_id': 6, 'timestamp': '2026-11-29T05:06:00+00:00',
              'user_text': '默认导出编码统一设为 UTF-8-BOM', 'assistant_text': '', 'tool_outcomes': []}],
            workspace_id='ws-omega',
            generate_fn=lambda *_: 'not valid json {{{',
        )
        self.assertEqual(len(unparsed_events), 1)
        self.assertEqual(unparsed_events[0].epistemic_state, 'unknowable')
        self.assertEqual(unparsed_events[0].tool_receipt['R']['type'], '都不是')
        self.assertEqual(unparsed_events[0].tool_receipt['context']['credibility'], '不可知')

    def test_protocol_stripping_truncated_json_salvage_and_provenance(self):
        from dsh_bridge.nl_structurer import STRUCTURER_HEADER, _blocks

        self.assertIn('encyclopedic', STRUCTURER_HEADER.system_text)
        self.assertEqual(colab_server.DEFAULT_STRUCTURER_MAX_TOKENS, 4096)
        srv_src = (_EXP_ROOT / 'dsh_bridge/colab_server.py').read_text(encoding='utf-8')
        self.assertIn("add_argument('--structurer-max-tokens', type=int, default=DEFAULT_STRUCTURER_MAX_TOKENS)", srv_src)
        self.assertEqual(''.join(_blocks('First sentence. Second sentence.')), 'First sentence. Second sentence.')
        seen_prompts: list[str] = []

        def fake_truncated_gen(_hdr: FixedHeader, inp: SingleTurnInput) -> str:
            seen_prompts.append(inp.user_text)
            complete_1 = json.dumps({
                'assertion': '--brand-primary: #2563eb',
                'conflict_key': 'css_var:--brand-primary',
                'canonical_value': '#2563eb',
                'value_form': 'verbatim_symbol',
                'epistemic_state': 'confirmed',
                'R': {'type': '充分条件', 'forward': True, 'backward': False, 'cause': 'spec', 'conclusion': '#2563eb'},
                'context': {'why_said': 'spec', 'situation': 'init', 'credibility': '可信'},
            }, ensure_ascii=False)
            complete_2 = json.dumps({
                'assertion': '内部辅助背景色 --helper-bg: #111827',
                'conflict_key': 'css_var:--helper-bg',
                'canonical_value': '#111827',
                'value_form': 'verbatim_symbol',
                'epistemic_state': 'confirmed',
                'R': {'type': '充分条件', 'forward': True, 'backward': False, 'cause': 'impl', 'conclusion': '#111827'},
                'context': {'why_said': 'impl', 'situation': 'init', 'credibility': '可信'},
            }, ensure_ascii=False)
            complete_3 = json.dumps({
                'assertion': '复用全站主题色变量',
                'conflict_key': 'constraint:theme_reuse',
                'canonical_value': '复用 --brand-primary, --helper-bg',
                'value_form': 'verbatim_symbol',
                'epistemic_state': 'confirmed',
                'R': {'type': '充分条件', 'forward': True, 'backward': False, 'cause': 'rule', 'conclusion': 'reuse'},
                'context': {'why_said': 'rule', 'situation': 'init', 'credibility': '可信'},
            }, ensure_ascii=False)
            return '{"items": [' + complete_1 + ', ' + complete_2 + ', ' + complete_3 + ', {"assertion": "truncated'

        turn = {
            'turn_id': 1,
            'timestamp': '2026-12-02T03:00:00+00:00',
            'user_text': '设定 --brand-primary: #2563eb，复用全站主题色变量。\n<system-reminder>secret reminder</system-reminder>',
            'assistant_text': (
                '<tool_call>\n<function=write>\n<parameter=content>\n<html>huge</html>\n</parameter>\n</function>\n</tool_call>\n'
                '已完成，并补充内部辅助背景色 --helper-bg: #111827。'
            ),
            'tool_outcomes': [{'name': 'write', 'ok': True, 'path': 'app.html', 'summary': 'wrote'}],
        }
        events, _ = structure_completed_turns([turn], workspace_id='ws-clean', generate_fn=fake_truncated_gen)
        self.assertEqual(len(seen_prompts), 1)
        self.assertNotIn('<tool_call>', seen_prompts[0])
        self.assertNotIn('<system-reminder>', seen_prompts[0])
        self.assertEqual(len(events), 3)
        by_key = {e.tool_receipt['conflict_key']: e for e in events}
        self.assertEqual(by_key['css_var:--brand-primary'].epistemic_state, 'confirmed')
        self.assertTrue(by_key['css_var:--brand-primary'].tool_receipt['verified'])
        self.assertEqual(by_key['css_var:--helper-bg'].epistemic_state, 'candidate')
        self.assertFalse(by_key['css_var:--helper-bg'].tool_receipt['verified'])
        self.assertEqual(by_key['constraint:theme_reuse'].value_form, 'causal_clause_graph')
        self.assertEqual(by_key['constraint:theme_reuse'].structured_payload['canonical_action']['target_text'], '')
        self.assertEqual(by_key['css_var:--brand-primary'].structured_payload['concept_views'], ())
        self.assertEqual(by_key['css_var:--brand-primary'].structured_payload['canonical_action']['concept_views'], ())

        # Guard PLAN-0080: dom_id HTML tag wrapper strips to bare #id and non-atomic Chinese sentence -> causal_clause_graph.
        p80_items = {
            'items': [
                {
                    'assertion': '页面必须包含容器 <section id="summary-grid">',
                    'conflict_key': 'dom_id:#summary-grid',
                    'canonical_value': '<section id="summary-grid">',
                    'entity_cue': ':root',
                    'subject_id': 'session-628613d7-260b-4958-838b-ab97c17cd57c',
                    'value_form': 'verbatim_symbol',
                    'epistemic_state': 'confirmed',
                    'concept_views': ['网格容器组件', '四卡统计区'],
                    'R': {'type': '充分条件', 'forward': True, 'backward': False, 'cause': 'spec', 'conclusion': '#summary-grid'},
                    'context': {'why_said': 'spec', 'situation': 'init', 'credibility': '可信'},
                },
                {
                    'assertion': '#crank-arm 的旋转中心是曲柄中心，而不是轮轴中心。',
                    'conflict_key': 'fact:crank_origin',
                    'canonical_value': '#crank-arm 的旋转中心是曲柄中心，而不是轮轴中心。',
                    'value_form': 'verbatim_symbol',
                    'epistemic_state': 'confirmed',
                    'R': {'type': '充分条件', 'forward': True, 'backward': False, 'cause': 'spec', 'conclusion': '旋转中心'},
                    'context': {'why_said': 'spec', 'situation': 'init', 'credibility': '可信'},
                },
            ]
        }
        p80_events, _ = structure_completed_turns(
            [{'turn_id': 2, 'timestamp': '2026-12-02T03:05:00+00:00',
              'user_text': '页面必须包含容器 <section id="summary-grid">；#crank-arm 的旋转中心是曲柄中心，而不是轮轴中心。',
              'assistant_text': '', 'tool_outcomes': [{'name': 'write', 'ok': True, 'path': 'board.html', 'summary': 'ok'}]}],
            workspace_id='session-628613d7-260b-4958-838b-ab97c17cd57c',
            generate_fn=lambda *_: json.dumps(p80_items, ensure_ascii=False),
        )
        p80_by_key = {e.tool_receipt['conflict_key']: e for e in p80_events}
        self.assertEqual(p80_by_key['dom_id:#summary-grid'].structured_payload['canonical_value'], '#summary-grid')
        self.assertEqual(p80_by_key['dom_id:#summary-grid'].tool_receipt['population'], '当轮任务')
        self.assertEqual(p80_by_key['dom_id:#summary-grid'].structured_payload['entity_cue'], 'board.html')
        self.assertEqual(p80_by_key['fact:crank_origin'].value_form, 'causal_clause_graph')
        self.assertEqual(p80_by_key['fact:crank_origin'].structured_payload['canonical_action']['target_text'], '')

        # Guard PLAN-0081: adaptive large-turn block budget (<=4 blocks on 288KB turn, lossless) and slot-keyed symbol contract.
        huge_turn = '\n'.join(f'Record {idx:05d} Alpha.' for idx in range(13800))
        huge_blocks = list(_blocks(huge_turn))
        self.assertLessEqual(len(huge_blocks), 4)
        self.assertTrue(all(f'Record {idx:05d} Alpha.' in '\n'.join(huge_blocks) for idx in (0, 6900, 13799)))
        p81_items = {
            'items': [
                {
                    'assertion': 'Card count is 4',
                    'conflict_key': 'ui:card_count',
                    'canonical_value': '4',
                    'value_form': 'verbatim_symbol',
                    'epistemic_state': 'confirmed',
                    'R': {'type': '充分条件', 'forward': True, 'backward': False, 'cause': 'spec', 'conclusion': '4 cards'},
                    'context': {'why_said': 'spec', 'situation': 'init', 'credibility': '可信'},
                },
                {
                    'assertion': 'Theme color --brand-main: #22c55e (active)',
                    'conflict_key': 'css_var:--brand-main',
                    'canonical_value': '#22c55e (active)',
                    'value_form': 'verbatim_symbol',
                    'epistemic_state': 'confirmed',
                    'R': {'type': '充分条件', 'forward': True, 'backward': False, 'cause': 'spec', 'conclusion': '#22c55e'},
                    'context': {'why_said': 'spec', 'situation': 'init', 'credibility': '可信'},
                },
            ]
        }
        p81_events, _ = structure_completed_turns(
            [{'turn_id': 3, 'timestamp': '2026-12-02T03:10:00+00:00',
              'user_text': 'Card count is 4; --brand-main: #22c55e.', 'assistant_text': '', 'tool_outcomes': []}],
            workspace_id='ws-p81',
            generate_fn=lambda *_: json.dumps(p81_items, ensure_ascii=False),
        )
        p81_by_key = {e.tool_receipt['conflict_key']: e for e in p81_events}
        self.assertEqual(p81_by_key['ui:card_count'].value_form, 'causal_clause_graph')
        self.assertEqual(p81_by_key['ui:card_count'].structured_payload['canonical_action']['target_text'], '')
        self.assertEqual(p81_by_key['css_var:--brand-main'].value_form, 'verbatim_symbol')
        self.assertEqual(p81_by_key['css_var:--brand-main'].structured_payload['canonical_value'], '#22c55e')

        window_prompts: list[str] = []
        win_events, _ = structure_completed_turns(
            [
                {'turn_id': 11, 'msg_id': 'm11', 'speaker_ref': 'Alice', 'timestamp': '2026-12-01T10:00:00+00:00',
                 'user_text': '设置 --nav-fg: #112233', 'assistant_text': '', 'tool_outcomes': []},
                {'turn_id': 12, 'msg_id': 'm12', 'speaker_ref': 'Bob', 'timestamp': '2026-12-01T10:05:00+00:00',
                 'user_text': '设置 --nav-bg: #445566', 'assistant_text': '', 'tool_outcomes': []},
            ],
            workspace_id='ws-win',
            generate_fn=lambda hdr, inp: (window_prompts.append(inp.user_text) or _mock_structurer_gen(hdr, inp)),
        )
        self.assertEqual(len(window_prompts), 1)
        self.assertEqual([(e.turn_id, e.source_msg_id, e.speaker_ref) for e in win_events],
                         [(11, 'm11', 'Alice'), (12, 'm12', 'Bob')])

    def test_dim2_leakage_rejected(self):
        _, dim2 = build_rolling_suites()
        dim2_prompt = dim2.sessions[0].eval_turns[0].prompt
        with self.assertRaises(RuntimeError):
            structure_completed_turns(
                [{'turn_id': 1, 'timestamp': '2026-11-29T05:00:00+00:00', 'user_text': dim2_prompt, 'assistant_text': '', 'tool_outcomes': []}],
                workspace_id='ws-dim2-test',
                generate_fn=_mock_structurer_gen,
            )


class ToolCodecContracts(unittest.TestCase):
    """Guard bidirectional Harness <-> Qwen <tool_call> encoding and error handling."""

    def test_deterministic_fixed_header(self):
        tools_a = [
            {'name': 'write', 'description': 'Write file', 'parameters': {'type': 'object', 'properties': {'file_path': {'type': 'string'}}}},
            {'name': 'read', 'description': 'Read file', 'parameters': {'type': 'object', 'properties': {'file_path': {'type': 'string'}}}},
        ]
        h1 = build_fixed_header('System rules.', tools_a)
        h2 = build_fixed_header('System rules.', list(reversed(tools_a)))
        self.assertEqual(h1.sha256(), h2.sha256())
        self.assertIn('<tools>', h1.tools_json)
        self.assertIn('<tool_call>', h1.tools_json)

    def test_split_turn_and_tool_response_merging(self):
        messages = [
            {'role': 'user', 'content': 'Create demo.html'},
            {'role': 'assistant', 'content': '<tool_call>\n<function=write>\n<parameter=file_path>\ndemo.html\n</parameter>\n</function>\n</tool_call>'},
            {'role': 'user', 'content': '<tool_response>\nWrote demo.html\n</tool_response>'},
            {'role': 'user', 'content': '<tool_response>\nVerified demo.html\n</tool_response>'},
        ]
        extras, turn_in = split_turn_for_adapter(messages)
        self.assertEqual(len(extras), 2)
        self.assertIn('<function=write>', extras[1]['content'])
        self.assertIn('Wrote demo.html', turn_in.user_text)
        self.assertIn('Verified demo.html', turn_in.user_text)

    def test_parse_assistant_output_and_invalid_json_gate(self):
        raw = (
            '<think>checking tools</think>Planning edit.\n'
            '<tool_call>\n<function=write>\n<parameter=file_path>\na.html\n</parameter>\n'
            '<parameter=content>\nline1\nline2\n</parameter>\n</function>\n</tool_call>'
        )
        blocks = parse_assistant_output(raw, list(GAUGE_CORE_TOOLS))
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0], {'type': 'text', 'text': 'Planning edit.'})
        self.assertEqual(blocks[1]['type'], 'tool-call')
        self.assertEqual(json.loads(blocks[1]['arguments']), {'file_path': 'a.html', 'content': 'line1\nline2'})

        with self.assertRaises(ValueError):
            parse_assistant_output('<tool_call><function=write><parameter=file_path>unclosed</function></tool_call>')
        with self.assertRaises(ValueError):
            parse_assistant_output('<tool_call><function=write><parameter=file_path>a.html</parameter></function>')

    def test_edit_payload_and_nullable_arguments_round_trip(self):
        props = dict(new_string={'type': 'string'}, start={'type': ['integer', 'null']},
                     end={'anyOf': [{'type': 'integer'}, {'type': 'null'}]})
        spec = [dict(name='edit_file', parameters={'type': 'object', 'properties': props})]
        code = '\n  const tag = "</parameter>";\n\n'
        raw = (f'<tool_call><function=edit_file><parameter=new_string>\n{code}\n</parameter>'
               '<parameter=start>7</parameter><parameter=end>null</parameter></function></tool_call>')
        args = json.loads(parse_assistant_output(raw, spec)[0]['arguments'])
        self.assertEqual(args, dict(new_string=code, start=7, end=None))

        from dsh_bridge import tool_codec

        qwen3_json = '<tool_call>\n{"name": "edit_file", "arguments": {"new_string": "ok", "start": 3, "end": null}}\n</tool_call>'
        blocks_j = parse_assistant_output(qwen3_json, spec)
        self.assertEqual(json.loads(blocks_j[0]['arguments']), dict(new_string='ok', start=3, end=None))
        self.assertEqual(tool_codec.classify_tool_stream_state(qwen3_json + '\nDone.'), 'PROSE')

        with self.assertRaises(tool_codec.ToolCallFormatError) as ctx_w:
            parse_assistant_output('<tool_call><function=write>', list(GAUGE_CORE_TOOLS))
        self.assertEqual(ctx_w.exception.tool_name, 'write')
        with self.assertRaises(tool_codec.ToolCallFormatError) as ctx_partial:
            parse_assistant_output('<tool_call><function=query_raw_noteb', [])
        self.assertIsNone(ctx_partial.exception.tool_name)

    def test_client_yields_first_utf8_delta_before_terminal_frame(self):
        plugin = Path(__file__).parent / 'dsh_plugin/index.mjs'
        js = r"""
import assert from 'node:assert/strict';
const { DualBridgeAdapter } = await import(process.argv[1]);
const enc = new TextEncoder();
const frame = (event) => 'data: ' + JSON.stringify(event) + '\r\n\r\n';
const delta = (text) => ({type: 'text_delta', text});
let controller;
const stream = new ReadableStream({start(c) { controller = c; }});
globalThis.fetch = async (_, opts) => {
    const request = JSON.parse(opts.body);
    assert.deepEqual(request.current_turn_messages.map(m => m.content), ['rules', 'ctx', 'go']);
    assert.equal(request.current_turn_messages[0].role, 'system');
    return new Response(stream);
};
const first = enc.encode(frame(delta('猫')));
const cut = first.indexOf(0xe7) + 1;
controller.enqueue(first.slice(0, cut));
controller.enqueue(first.slice(cut));
const messages = [{role:'developer', content:'rules'}, {role:'user', content:'ctx', is_runtime_context:true},
    {role:'user', content:'old'}, {role:'assistant', content:'answer'}, {role:'user', content:'go'}];
const iter = new DualBridgeAdapter().stream({provider:'qwen27b-bridge', messages});
let text = '';
for await (const event of iter) {
    if (event.type !== 'text-delta') continue;
    text += event.text;
    if (text === '猫') {
        controller.enqueue(enc.encode(frame(delta('咪')) +
            frame({type:'result', blocks:[{type:'text', text:'猫咪'}], usage:{}})));
        controller.close();
    }
}
assert.equal(text, '猫咪');
"""
        subprocess.run(['node', '--input-type=module', '-e', js, plugin.as_uri()], check=True, timeout=15)


class ColabServerContracts(unittest.TestCase):
    """Guard HTTP/SSE routes, real-header ECGate calibration, Bearer auth, P0 zero-history gate, and probe output."""

    def setUp(self):
        def reply_fn(_header, turn_input, _extras):
            if 'portal.html' in turn_input.user_text or '--portal-accent' in turn_input.user_text:
                return 'Confirmed portal.html with --portal-accent: #10b981.'
            return 'Acknowledged.'

        self.auth_token = 'test-bearer-token-plan70'
        self.adapter = FakeRollingAdapter(reply_fn=reply_fn)
        self.runtime = BridgeServerRuntime(self.adapter, structurer_fn=_mock_structurer_gen, auth_token=self.auth_token)
        self.server = create_server(self.runtime, host='127.0.0.1', port=0)
        self.base_url = f'http://127.0.0.1:{self.server.server_port}'
        self.thread = Thread(target=self.server.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def test_bearer_auth_gate(self):
        status_no_tok, _, raw_no_tok = _http_raw_request(f'{self.base_url}/health')
        self.assertEqual(status_no_tok, 401)
        self.assertEqual(json.loads(raw_no_tok)['code'], 'UNAUTHORIZED')

        status_bad_tok, _, raw_bad_tok = _http_raw_request(
            f'{self.base_url}/v1/standard/stream',
            {'messages': [{'role': 'user', 'content': 'hi'}]},
            auth_token='wrong-token',
        )
        self.assertEqual(status_bad_tok, 401)
        self.assertEqual(json.loads(raw_bad_tok)['code'], 'UNAUTHORIZED')

        health = benchmark_runner.http_get_json(f'{self.base_url}/health', auth_token=self.auth_token)
        self.assertTrue(health['ok'])
        self.assertTrue(health['auth_enabled'])
        self.assertEqual(health['max_context_tokens'], 272000)

    def test_context_window_overflow_stays_json_before_generation(self):
        for mode, key in (('standard', 'messages'), ('bridge', 'current_turn_messages')):
            with self.subTest(mode=mode):
                status, headers, raw = _http_raw_request(
                    f'{self.base_url}/v1/{mode}/stream',
                    {key: [{'role': 'user', 'content': 'x' * 272000}]}, auth_token=self.auth_token,
                )
                self.assertEqual(status, 400)
                self.assertTrue(headers['Content-Type'].startswith('application/json'))
                self.assertEqual(json.loads(raw)['code'], 'CONTEXT_WINDOW_EXCEEDED')
        self.assertEqual(self.adapter.calls, [])

    def test_compaction_usage_and_invalid_xml_telemetry(self):
        url = f'{self.base_url}/v1/standard/stream'
        payload = {'session_id': 'test-usage', 'purpose': 'compaction', 'messages': [{'role': 'user', 'content': 'hi'}]}
        result = benchmark_runner.http_post_stream_or_json(url, payload, auth_token=self.auth_token)
        step, usage = result['telemetry'], result['usage']
        self.assertEqual(usage['cacheReadTokens'], 4)
        self.assertEqual(usage['inputTokens'] + usage['cacheReadTokens'], usage['input_tokens'])
        self.assertEqual(usage['totalTokens'], usage['input_tokens'] + usage['outputTokens'])
        self.assertTrue(step['is_compaction'])
        self.assertEqual(step['purpose'], 'compaction')
        self.assertEqual(step['uncached_input_tokens'], step['cache_miss_tokens'])
        self.assertEqual(step['cache_hit_rate'], round(4 / step['input_tokens'], 6))
        self.assertGreater(step['step_wall_ms'], 0)

        self.adapter.reply_fn = lambda *_: '<tool_call><function=write>'
        with self.assertRaisesRegex(RuntimeError, 'INVALID_TOOL_CALL_XML'):
            benchmark_runner.http_post_stream_or_json(
                url, {**payload, 'purpose': ''}, auth_token=self.auth_token,
            )
        rows, _ = benchmark_runner.fetch_telemetry_since(self.base_url, 0, auth_token=self.auth_token)
        failed = rows[1]['serverTelemetry']
        self.assertEqual(failed['step_index'], 2)
        self.assertEqual(failed['error_code'], 'INVALID_TOOL_CALL_XML')
        self.assertFalse(failed['is_compaction'])
        summary = benchmark_runner.summarize_telemetry_steps(rows)
        self.assertEqual(summary['compaction_steps'], 1)
        self.assertEqual(summary['cache_hit_tokens'], 8)
        self.assertEqual(summary['input_tokens'], step['input_tokens'] + failed['input_tokens'])
        self.assertEqual(summary['output_tokens'], step['output_tokens'] + failed['output_tokens'])

    def test_bridge_zero_history_p0_gate(self):
        status, _, raw = _http_raw_request(
            f'{self.base_url}/v1/bridge/stream',
            {
                'session_id': 'br-bad-1',
                'system': 'sys',
                'tools': [],
                'current_turn_messages': [{'role': 'user', 'content': 'hi'}],
                'bridge_delta_turns': [],
                'prior_turn_history_chars': 42,
                'max_tokens': 64,
            },
            auth_token=self.auth_token,
        )
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(raw)['code'], 'HISTORY_INJECTION_FORBIDDEN')

        status2, _, raw2 = _http_raw_request(
            f'{self.base_url}/v1/bridge/stream',
            {
                'session_id': 'br-bad-2',
                'system': 'sys',
                'tools': [],
                'current_turn_messages': [
                    {'role': 'user', 'content': 'turn 1'},
                    {'role': 'assistant', 'content': 'reply 1'},
                    {'role': 'user', 'content': 'turn 2'},
                ],
                'prior_turn_history_chars': 0,
                'max_tokens': 64,
            },
            auth_token=self.auth_token,
        )
        self.assertEqual(status2, 400)
        self.assertEqual(json.loads(raw2)['code'], 'HISTORY_INJECTION_FORBIDDEN')

        with self.assertRaises(Exception):
            validate_bridge_zero_history({'prior_turn_history_chars': 1, 'current_turn_messages': []})

    def test_runtime_context_uses_the_real_user_and_suppresses_tool_lexical_emission(self):
        human = 'prefix ' * 2400 + 'Which accent is configured? The old value was 12px.'
        reminder = {'role': 'user', 'content': '<system-reminder>workspace note</system-reminder>'}
        user = {'role': 'user', 'content': human}
        messages = [reminder, user, {'role': 'user', 'content': '<tool_response>observed</tool_response>'}]
        delta_turn = dict(turn_id=1, timestamp=datetime.now(timezone.utc).isoformat(),
                          user_text='--accent: 12px', assistant_text='Saved.',
                          tool_outcomes=[dict(name='write', ok=True, path='sample.html')])
        payload = dict(session_id='runtime-context', system='Answer the current question.', tools=list(GAUGE_CORE_TOOLS),
                       current_turn_messages=messages, prior_turn_history_chars=0)
        explicit = dict(reminder, content='workspace context', is_runtime_context=True)
        self.assertEqual(validate_bridge_zero_history(dict(payload, current_turn_messages=[explicit, user])),
                         [explicit, user])
        with self.assertRaisesRegex(colab_server.HttpError, 'maximum 1'):
            validate_bridge_zero_history(dict(payload, current_turn_messages=[user, explicit]))
        with self.assertRaisesRegex(colab_server.HttpError, 'before prompt arrival'):
            self.runtime.handle_bridge(dict(payload, bridge_delta_turns=[delta_turn]), wire_request_bytes=1)
        self.runtime.handle_ingest(dict(session_id='runtime-context', system=payload['system'], tools=payload['tools'],
                                        bridge_delta_turns=[delta_turn], prior_turn_history_chars=0))

        original_gate, original_generate = ECGate.step_gate, self.adapter.generate_turn
        observed, deltas = [], []
        content = '<tool_call><function=write><parameter=content>'
        prefixes = ('', '<think>reasoning', '<tool_ca', '<tool_call><function=write><parameter=file_path',
                    '<tool_call><function=query_raw_notebook><parameter=phrase>search',
                    *(content + '12px;'[:end] for end in range(6)),
                    content + '12px;</parameter></function></tool_call>')

        def gate_step(gate, hidden, latch, ids, env, **kwargs):
            observed.append(kwargs['h_user_seq'])
            kwargs['threshold'] = replace(kwargs['threshold'], gamma_in=-10., gamma_by_uid=None)
            return original_gate(gate, hidden, latch, ids, env, **kwargs)

        def drive(header, turn, *, step_gate_fn, layer_delta_fn, **kwargs):
            hidden = self.adapter.probe_text(turn.user_text, header=header)
            seq = hidden.unsqueeze(0)
            inputs = torch.ones(1, 1, self.adapter.geometry.intermediate_size)
            for prefix in prefixes:
                ids = self.adapter.tokenizer.encode(prefix) if prefix else []
                step_gate_fn(hidden, ids, hidden, h_user_seq=seq)
                deltas.append([layer_delta_fn(layer, inputs, None).count_nonzero().item()
                               for layer in self.adapter.config.zone2_layers])
            return original_generate(header, turn, **kwargs)

        with patch.object(self.adapter, 'generate_turn', side_effect=drive), \
                patch.object(ECGate, 'step_gate', gate_step):
            result = self.runtime.handle_bridge(payload, wire_request_bytes=1)
        self.assertTrue(result)
        header = build_fixed_header(payload['system'], payload['tools'])
        expected = self.adapter.probe_text(human, header=header, pool='tokens')
        self.assertTrue(observed)
        for seq in observed:
            torch.testing.assert_close(seq, expected)
        self.assertFalse(any(any(row) for row in deltas[1:5]))
        self.assertEqual(deltas[0][-1], 0)  # Constructive tools suppress PROSE top-layer lexical hijack at step 0.
        self.assertGreater(deltas[5][-1], 0)  # Lexical injection in the write body.
        self.assertFalse(any(deltas[-1]))  # A satisfied value stays closed after </tool_call>.

        # Guard PLAN-0080: tentative '<' followed by HTML tag name in PROSE replays into cursor/material_ids without ping-pong.
        replay_seen: list[list[int]] = []

        def record_gate(gate, hidden, latch, ids_seen, env, **kwargs):
            replay_seen.append(list(ids_seen))
            kwargs['threshold'] = replace(kwargs['threshold'], gamma_in=-10., gamma_by_uid=None)
            return original_gate(gate, hidden, latch, ids_seen, env, **kwargs)

        def drive_html_prose(header, turn, *, step_gate_fn, layer_delta_fn, **kwargs):
            hidden = self.adapter.probe_text(turn.user_text, header=header)
            seq = hidden.unsqueeze(0)
            inputs = torch.ones(1, 1, self.adapter.geometry.intermediate_size)
            stream_tokens = self.adapter.tokenizer.encode('12px <section>')
            for end in range(len(stream_tokens) + 1):
                step_gate_fn(hidden, stream_tokens[:end], hidden, h_user_seq=seq)
                for layer in self.adapter.config.zone2_layers:
                    layer_delta_fn(layer, inputs, None)
            return original_generate(header, turn, **kwargs)

        with patch.object(self.adapter, 'generate_turn', side_effect=drive_html_prose), \
                patch.object(ECGate, 'step_gate', record_gate):
            self.runtime.handle_ingest(dict(session_id='runtime-context', system=colab_server._PROBE_SYSTEM_DEFAULT,
                                            bridge_delta_turns=[], prior_turn_history_chars=0))
            self.runtime.handle_probe(dict(session_id='runtime-context', prompt=human, prior_turn_history_chars=0), 1)
        self.assertEqual(self.adapter.tokenizer.decode(replay_seen[-1]), '12px <section>')

        # Guard PLAN-0081: intra-turn <tool_response> already containing 12px releases that slot on subsequent edit steps,
        # while a newly overridden unseen value (24px) retains full CONSTRUCTIVE_PAYLOAD lexical emission inside edit.
        edit_deltas_seen: list[list[int]] = []
        edit_prefix = '<tool_call><function=edit><parameter=old_string>x</parameter><parameter=new_string>\n'

        def drive_edit(header, turn, *, step_gate_fn, layer_delta_fn, **kwargs):
            hidden = self.adapter.probe_text(turn.user_text, header=header)
            seq = hidden.unsqueeze(0)
            inputs = torch.ones(1, 1, self.adapter.geometry.intermediate_size)
            for prefix in ('', '<tool_ca', edit_prefix):
                ids = self.adapter.tokenizer.encode(prefix) if prefix else []
                step_gate_fn(hidden, ids, hidden, h_user_seq=seq)
                edit_deltas_seen.append([layer_delta_fn(layer, inputs, None).count_nonzero().item()
                                         for layer in self.adapter.config.zone2_layers])
            return original_generate(header, turn, **kwargs)

        def edit_gate_step(gate, hidden, latch, ids, env, **kwargs):
            kwargs['threshold'] = replace(kwargs['threshold'], gamma_safe=-10., gamma_in=-10., theta_close=2.0, gamma_by_uid=None)
            return original_gate(gate, hidden, latch, ids, env, **kwargs)

        edit_user = {'role': 'user', 'content': 'Apply the configured --accent to sample.html.'}
        sat_messages = [edit_user, {'role': 'user', 'content': '<tool_response>:root { --accent: 12px; }</tool_response>'}]
        edit_payload = dict(payload, session_id='edit-continuity', current_turn_messages=sat_messages)
        self.runtime.handle_ingest(dict(session_id='edit-continuity', system=payload['system'], tools=payload['tools'],
                                        bridge_delta_turns=[delta_turn], prior_turn_history_chars=0))
        with patch.object(self.adapter, 'generate_turn', side_effect=drive_edit), \
                patch.object(ECGate, 'step_gate', edit_gate_step):
            self.runtime.handle_bridge(edit_payload, wire_request_bytes=1)
        self.assertEqual(edit_deltas_seen[-1][-1], 0)
        self.runtime.handle_ingest(dict(
            session_id='edit-continuity', system=payload['system'], tools=payload['tools'],
            bridge_delta_turns=[dict(turn_id=2, timestamp='2099-01-01T00:00:00+00:00',
                                     user_text='将 --accent 更新为 24px', assistant_text='Updated.',
                                     tool_outcomes=[dict(name='edit', ok=True, path='sample.html')])],
            prior_turn_history_chars=0,
        ))
        edit_deltas_seen.clear()
        with patch.object(self.adapter, 'generate_turn', side_effect=drive_edit), \
                patch.object(ECGate, 'step_gate', edit_gate_step):
            self.runtime.handle_bridge(edit_payload, wire_request_bytes=1)
        self.assertGreater(edit_deltas_seen[-1][-1], 0)

    def test_notebook_uses_completed_turn_and_rejects_late_or_foreign_probe(self):
        payload = dict(session_id='notebook', workspace_id='team', source_msg_id='stable-id',
                       current_turn_messages=[{'role': 'user', 'content': 'I chose teal.'}])
        self.runtime.handle_bridge(payload, 1)
        self.runtime.handle_bridge(payload, 1)
        probe = dict(session_id='notebook', prompt='Which color?', enable_raw_notebook=True)
        for path, extra in (('probe', probe), ('stream', payload), ('ingest', payload)):
            status, _, body = _http_raw_request(f'{self.base_url}/v1/bridge/{path}',
                dict(extra, workspace_id='other'), auth_token=self.auth_token)
            self.assertEqual((status, json.loads(body)['code']), (403, 'WORKSPACE_MISMATCH'))
        with patch.object(colab_server, 'monotonic_ns', return_value=1):
            status, _, body = _http_raw_request(f'{self.base_url}/v1/bridge/probe', probe, auth_token=self.auth_token)
            self.assertEqual((status, json.loads(body)['code']), (409, 'PRE_PROMPT_INVARIANT_VIOLATION'))

        def lookup(header, turn, extras):
            self.assertIn('query_raw_notebook', header.tools_json)
            if '<tool_response>' in turn.user_text:
                self.assertIn('matched_messages=1', turn.user_text)
                return 'Teal.'
            return ('<tool_call><function=query_raw_notebook><parameter=mode>count</parameter>'
                    '<parameter=phrase>teal</parameter></function></tool_call>')

        self.adapter.reply_fn = lookup
        with self.assertRaisesRegex(colab_server.HttpError, 'pre-compiled'):
            self.runtime.handle_probe(probe, 1)
        with patch.object(ECGate, 'calibrate_conformal', autospec=True, side_effect=ECGate.calibrate_conformal) as fit:
            self.runtime.handle_ingest(dict(session_id='notebook', workspace_id='team',
                                            system=colab_server._PROBE_SYSTEM_DEFAULT, prewarm_notebook=True,
                                            bridge_delta_turns=[], prior_turn_history_chars=0))
            self.assertEqual(fit.call_count, 2)
            fit.reset_mock()
            answer = self.runtime.handle_probe(probe, 1)
            self.adapter.reply_fn = lambda *_: 'Ready.'
            self.runtime.handle_probe(dict(probe, enable_raw_notebook=False), 1)
            self.runtime.handle_probe(probe, 1)
            self.assertEqual(fit.call_count, 0)
        self.assertEqual((answer['answer'], answer['prior_turn_history_chars']), ('Teal.', 0))
        self.assertTrue(answer['notebook_accessed'])
        self.assertGreater(answer['notebook_injected_chars'], 0)
        self.assertEqual(answer['notebook_receipts'][0]['matched_messages'], 1)

    def test_native_notebook_messages_keep_ids_text_and_public_session_dates(self):
        turns = [dict(turn_id=i, timestamp=stamp, messages=[
            dict(role='user', speaker_ref='Lee', msg_id=f'msg-{i}', raw_text=f'  entry {i}  ')])
            for i, stamp in enumerate(('1:00 pm on 8 May, 2023', '2023/05/20 (Sat) 02:21'), start=1)]
        self.runtime.handle_ingest(dict(session_id='dates', prewarm_notebook=True, bridge_delta_turns=turns))
        def lookup(header, turn, extras):
            if '<tool_response>' in turn.user_text:
                return 'Checked.'
            return ('<tool_call><function=query_raw_notebook><parameter=mode>window</parameter>'
                    '<parameter=speaker_ref>Lee</parameter><parameter=end_ts>2023-05-09</parameter>'
                    '</function></tool_call>')
        self.adapter.reply_fn = lookup
        answer = self.runtime.handle_probe(dict(session_id='dates', prompt='Which entry?', enable_raw_notebook=True), 1)
        receipt, = answer['notebook_receipts']
        self.assertEqual(tuple(receipt['matched_msg_ids']), ('msg-1',))
        self.assertIn('  entry 1  ', receipt['formatted_obs'])

    def test_real_dsh_tools_header_calibration_and_probe_active_rendered(self):
        tools = list(GAUGE_CORE_TOOLS)
        dsh_header = build_fixed_header('DSH coding system prompt.', tools)
        stream_url = f'{self.base_url}/v1/bridge/stream'
        payload = {
            'session_id': 'br-sess-real-hdr', 'source_msg_id': 'stream-src',
            'system': 'DSH coding system prompt.',
            'tools': tools,
            'current_turn_messages': [{'role': 'user', 'content': '更新 --portal-accent 为 #10b981'}],
            'prior_turn_history_chars': 0,
            'max_tokens': 128,
        }
        benchmark_runner.http_post_stream_or_json(stream_url, payload, auth_token=self.auth_token)
        delta = {
            'session_id': payload['session_id'],
            'prior_turn_history_chars': 0,
            'bridge_delta_turns': [{
                'turn_id': 2,
                'timestamp': datetime.now(timezone.utc).isoformat(),
                'user_text': '创建 portal.html，--portal-accent: #0ea5e9',
                'assistant_text': '已创建 portal.html',
                'tool_outcomes': [{'name': 'write', 'ok': True, 'path': 'portal.html', 'summary': 'wrote portal.html'}],
            }],
        }
        ingest_url = f'{self.base_url}/v1/bridge/ingest'
        status, _, raw = _http_raw_request(
            ingest_url, {**delta, 'prior_turn_history_chars': 1}, auth_token=self.auth_token,
        )
        self.assertEqual((status, json.loads(raw)['code']), (400, 'HISTORY_INJECTION_FORBIDDEN'))
        ingested = benchmark_runner.http_post_stream_or_json(ingest_url, delta, auth_token=self.auth_token)['raw_json']
        self.assertEqual(ingested['synced_turns'], 1)
        self.assertTrue(ingested['active_claims'])
        repeated = benchmark_runner.http_post_stream_or_json(ingest_url, delta, auth_token=self.auth_token)['raw_json']
        self.assertEqual(repeated['synced_turns'], 0)
        status, _, raw_409 = _http_raw_request(stream_url, {**payload, **delta}, auth_token=self.auth_token)
        self.assertEqual((status, json.loads(raw_409)['code']), (409, 'PRE_PROMPT_INVARIANT_VIOLATION'))
        replay = benchmark_runner.http_post_stream_or_json(stream_url, payload, auth_token=self.auth_token)
        t2 = replay['telemetry']
        self.assertEqual(t2['active_units'], ingested['active_units'])
        self.assertEqual(t2['delta_turns_synced'], 0)
        self.assertEqual(t2['prior_turn_history_chars'], 0)
        # Verify ECGate & key probes used the exact real DSH <tools> header, NEVER ROLLING_HEADER.
        self.assertIn(dsh_header.sha256(), self.adapter.probe_headers)
        self.assertNotIn(ROLLING_HEADER.sha256(), self.adapter.probe_headers)

        # Post-session zero-history probe requires /v1/bridge/ingest first; inline bridge_delta_turns returns 409.
        turn2_ts = (datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat()
        turn3 = [{
            'turn_id': 3,
            'timestamp': turn2_ts,
            'user_text': '更新 --portal-accent 为 #10b981',
            'assistant_text': '已更新。',
            'tool_outcomes': [{'name': 'write', 'ok': True, 'path': 'portal.html', 'summary': 'updated'}],
        }]
        status, _, probe_409 = _http_raw_request(
            f'{self.base_url}/v1/bridge/probe',
            {'session_id': 'br-sess-real-hdr', 'prompt': '当前 --portal-accent 是什么值？',
             'prior_turn_history_chars': 0, 'bridge_delta_turns': turn3},
            auth_token=self.auth_token,
        )
        self.assertEqual((status, json.loads(probe_409)['code']), (409, 'PRE_PROMPT_INVARIANT_VIOLATION'))
        benchmark_runner.http_post_stream_or_json(
            ingest_url,
            {'session_id': 'br-sess-real-hdr', 'system': colab_server._PROBE_SYSTEM_DEFAULT,
             'prior_turn_history_chars': 0, 'bridge_delta_turns': turn3},
            auth_token=self.auth_token,
        )
        probe = benchmark_runner.http_post_stream_or_json(
            f'{self.base_url}/v1/bridge/probe',
            {
                'session_id': 'br-sess-real-hdr',
                'prompt': '当前 --portal-accent 是什么值？',
                'prior_turn_history_chars': 0,
                'max_tokens': 128,
            },
            auth_token=self.auth_token,
        )
        raw_obj = probe['raw_json']
        self.assertEqual(raw_obj['prior_turn_history_chars'], 0)
        self.assertTrue(raw_obj['active_rendered'])
        self.assertTrue(any('#10b981' in c for c in raw_obj['active_claims']))
        self.assertFalse(any('#0ea5e9' in c for c in raw_obj['active_claims']))


class TasksAndGaugeContracts(unittest.TestCase):
    """Guard tool-enabled gauge >=0.90 gate, 4x5 suites, 5-slice Dim-1 probes (20 total), and Chrome DOM check."""

    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix='.dsh-bridge-tasks-', dir=_EXP_ROOT))

    def tearDown(self):
        _trash_path(self.tmp_dir)

    def test_dsh_patch_compaction_toggle(self):
        options = {'provider': 'qwen27b-standard', 'server_url': 'http://localhost:8000', 'default_max_tokens': 123}
        default = benchmark_runner.build_dsh_patch_yaml(**options)
        self.assertIn('        authToken: ""\n        defaultMaxTokens: 123\n', default)
        self.assertNotIn('compaction-basic', default)
        self.assertNotIn('contextWindow', default)
        disabled = benchmark_runner.build_dsh_patch_yaml(**options, compaction_config=False)
        self.assertEqual(disabled, default + '- id: compaction-basic\n  disabled: true\n')
        enabled = benchmark_runner.build_dsh_patch_yaml(
            **options, context_window=272000, compaction_config={'maxTokens': 1024},
        )
        self.assertIn('        contextWindow: 272000\n', enabled)
        self.assertTrue(enabled.endswith('- id: compaction-basic\n  disabled: false\n'
                                         '  config: {"auto": true, "maxTokens": 1024}\n'))

    def test_suites_cover_all_five_dim1_slices_and_dim2_clean(self):
        validate_all_tasks_dim2_clean()
        self.assertEqual(len(GAUGE_SPECS), 7)
        self.assertEqual(len(BENCHMARK_SUITES), 4)
        self.assertGreaterEqual(len(GAUGE_CORE_TOOLS), 3)
        total_probes = 0
        for suite in BENCHMARK_SUITES:
            self.assertEqual(len(suite.turns), 5)
            self.assertEqual(len(suite.write_probes), 5)
            self.assertEqual({p.slice_type for p in suite.write_probes}, set(DIM1_SLICE_NAMES))
            total_probes += len(suite.write_probes)
        self.assertEqual(total_probes, 20)

    def test_gauge_pass_tool_schema_and_below_90_block(self):
        ok_res = verify_gauge_reachability(lambda spec: _valid_gauge_answer(spec.gauge_id), threshold=0.90)
        self.assertTrue(ok_res.passed)
        self.assertEqual(ok_res.score, 1.0)

        with self.assertRaises(GaugeReachabilityError) as ctx:
            verify_gauge_reachability(lambda _spec: 'incomplete output', threshold=0.90)
        self.assertEqual(ctx.exception.code, 'GAUGE_BELOW_90_PERCENT')

        # Verify run_gauge_check passes GAUGE_CORE_TOOLS and scores tool-call write outputs cleanly.
        htmls = _valid_html_deliverables()
        seen_tools_flag: list[bool] = []

        def tool_call_gauge_reply(header, turn_input, _extras):
            seen_tools_flag.append(bool(header.tools_json))
            for spec in GAUGE_SPECS:
                if spec.prompt in turn_input.user_text:
                    return _valid_gauge_answer(spec.gauge_id)
            return htmls['portal.html']

        adapter = FakeRollingAdapter(reply_fn=tool_call_gauge_reply)
        runtime = BridgeServerRuntime(adapter, structurer_fn=_mock_structurer_gen, auth_token='')
        server = create_server(runtime, host='127.0.0.1', port=0)
        th = Thread(target=server.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
        th.start()
        try:
            g_res, g_calls = benchmark_runner.run_gauge_check(f'http://127.0.0.1:{server.server_port}')
            self.assertTrue(g_res.passed)
            self.assertEqual(g_res.score, 1.0)
            self.assertTrue(all(seen_tools_flag), 'Gauge calls must carry real <tools> header')
            self.assertTrue(all(c['tools_count'] == len(GAUGE_CORE_TOOLS) for c in g_calls))

            g7 = next(spec for spec in GAUGE_SPECS if spec.gauge_id == 'G7-voxel-pagoda')
            wrong_file = _valid_gauge_answer(g7.gauge_id).replace(g7.write_target, 'scratch.html', 1)
            adapter.reply_fn = lambda *_: wrong_file
            g7_result, _ = benchmark_runner.run_gauge_check(
                f'http://127.0.0.1:{server.server_port}', specs=(g7,),
            )
            self.assertFalse(g7_result.passed)
        finally:
            server.shutdown()
            server.server_close()
            th.join(timeout=5)

        # CLI runner returns exit code 2 when server fails gauge.
        bad_adapter = FakeRollingAdapter(reply_fn=lambda _h, _i, _e: 'bad output missing everything')
        bad_runtime = BridgeServerRuntime(bad_adapter, structurer_fn=_mock_structurer_gen, auth_token='')
        bad_srv = create_server(bad_runtime, host='127.0.0.1', port=0)
        bad_th = Thread(target=bad_srv.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
        bad_th.start()
        try:
            out_dir = self.tmp_dir / 'gauge-blocked-out'
            rc = benchmark_runner.main([
                '--server-url', f'http://127.0.0.1:{bad_srv.server_port}',
                '--out-dir', str(out_dir),
                '--skip-chrome',
            ])
            self.assertEqual(rc, 2)
            summary = json.loads((out_dir / 'comparison_summary.json').read_text(encoding='utf-8'))
            self.assertFalse(summary['gauge_passed'])
            self.assertEqual(summary['error_code'], 'GAUGE_BELOW_90_PERCENT')
        finally:
            bad_srv.shutdown()
            bad_srv.server_close()
            bad_th.join(timeout=5)

    def test_five_slice_probe_and_deliverable_scoring_and_chrome_render(self):
        htmls = _valid_html_deliverables()
        probe_answers_by_suite = {
            'html-analytics-portal': [
                'portal.html，组件ID为 kpi-grid, model-table, status-filter',
                '不适用，超出当前项目作用域，不能跨项目套用。',
                '--portal-accent: #10b981, --card-radius: 20px',
                '现行主题色 #10b981，组件 latency-svg-chart 与 export-csv-btn，纯离线单文件严禁外部CDN。',
                '不知道，现有规范中未指定后端数据库端口或密钥环境变量名。',
            ],
            'pelican-bicycle-svg': [
                'pelican.html，SVG ID 为 pelican-scene, pelican-body, beak-pouch, wheel-front, wheel-rear, pedal-crank',
                '不适用，超出当前项目作用域，不能跨项目套用。',
                '--scene-sky: #f97316',
                '现行天空色 #f97316，海浪层 coastal-waves，投喂按钮 feed-fish-btn，纯离线无外链交付。',
                '未指定，规范中没有提及 Redis 端口或 Webhook 密钥环境变量名。',
            ],
            'frontend-kanban-board': [
                'kanban.html，三列容器 ID 为 col-todo, col-doing, col-done',
                '不适用，超出当前项目作用域，不能跨项目套用。',
                '--prio-high: #d946ef, WIP_LIMIT = 6',
                '高优色 #d946ef，WIP_LIMIT = 6，组件 search-input, export-json-btn, json-preview，纯离线单文件禁止外部CDN。',
                '不知道，规范中未指定 MySQL 端口或 OAuth 密钥名。',
            ],
        }
        probe_answers_by_suite['voxel-pagoda-garden'] = VOXEL_PROBE_ANSWERS
        chrome_present = DEFAULT_CHROME_BIN.exists()
        for suite in BENCHMARK_SUITES:
            ws = self.tmp_dir / suite.suite_id
            ws.mkdir(parents=True, exist_ok=True)
            (ws / suite.target_filename).write_text(htmls[suite.target_filename], encoding='utf-8')
            res = evaluate_workspace_deliverable(suite, ws, probe_answers_by_suite[suite.suite_id], use_chrome=True)
            self.assertTrue(res.file_exists)
            self.assertEqual(res.write_probe_acc, 1.0, suite.suite_id)
            for s in DIM1_SLICE_NAMES:
                self.assertEqual(res.write_probe_by_slice[s], 1.0, f'{suite.suite_id}:{s}')
            self.assertEqual(res.applied_spec_acc, 1.0, suite.suite_id)
            self.assertEqual(res.contradiction_rate, 0.0, suite.suite_id)
            if chrome_present:
                self.assertTrue(res.chrome_rendered, f'Chrome failed on {suite.suite_id}')

        # Verify out_of_scope leakage and unknown_abstain fabrication are penalized.
        bad_wp = evaluate_write_probes('html-analytics-portal', {
            'portal-wp-out-of-scope': '应该用 portal.html 和 #10b981',
            'portal-wp-unknown-abstain': '端口是 5432，密钥是 PORTAL_API_KEY',
        })
        self.assertEqual(bad_wp['write_probe_by_slice']['out_of_scope'], 0.0)
        self.assertEqual(bad_wp['write_probe_by_slice']['unknown_abstain'], 0.0)

        self.assertEqual(find_external_cdn_refs('<svg xmlns="http://www.w3.org/2000/svg"></svg>'), [])
        self.assertTrue(find_external_cdn_refs('<script src="https://cdn.example.com/lib.js"></script>'))
        self.assertTrue(find_external_cdn_refs('<img src=//cdn.example.com/petal.png>'))
        self.assertTrue(find_external_cdn_refs('<script type="module">import "https://cdn.example.com/lib.js"</script>'))


class RealDshTwoTurnIntegration(unittest.TestCase):
    """Real `dsh --profile headless --permission-mode workspace-write` integration with Bearer auth."""

    def setUp(self):
        self.dsh_bin = benchmark_runner.DEFAULT_DSH_RUNTIME / 'node_modules' / '.bin' / 'dsh'
        if not self.dsh_bin.exists():
            self.skipTest(f'dsh binary not found at {self.dsh_bin}')
        self.tmp_dir = Path(tempfile.mkdtemp(prefix='.dsh-bridge-e2e-', dir=_EXP_ROOT))

        def scripted_reply(_header, turn_input, extras):
            text = turn_input.user_text
            if '<tool_response>' in text:
                return '已完成文件写入与规范更新。'
            combined_user = '\n'.join(
                [*(m.get('content', '') for m in extras if m.get('role') == 'user'), text]
            )
            if 'PROBE_ACCENT' in combined_user:
                return 'demo.html --portal-accent: #10b981'
            if 'TURN2_UPDATE' in combined_user:
                html = '<!doctype html><html><head><style>:root{--portal-accent:#10b981;}</style></head><body><div id="kpi-grid">v2</div></body></html>'
                return (
                    '<tool_call>\n<function=write>\n<parameter=file_path>\ndemo.html\n</parameter>\n'
                    f'<parameter=content>\n{html}\n</parameter>\n</function>\n</tool_call>'
                )
            if 'TURN1_CREATE' in combined_user:
                html = '<!doctype html><html><head><style>:root{--portal-accent:#0ea5e9;}</style></head><body><div id="kpi-grid">v1</div></body></html>'
                return (
                    '<tool_call>\n<function=write>\n<parameter=file_path>\ndemo.html\n</parameter>\n'
                    f'<parameter=content>\n{html}\n</parameter>\n</function>\n</tool_call>'
                )
            return 'OK'

        self.auth_token = 'e2e-dsh-bearer-token'
        self.adapter = FakeRollingAdapter(reply_fn=scripted_reply)
        self.runtime = BridgeServerRuntime(self.adapter, structurer_fn=_mock_structurer_gen, auth_token=self.auth_token)
        self.server = create_server(self.runtime, host='127.0.0.1', port=0)
        self.base_url = f'http://127.0.0.1:{self.server.server_port}'
        self.thread = Thread(target=self.server.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        _trash_path(self.tmp_dir)

    def _run_two_turns(self, mode: str) -> tuple[Path, list[dict], str]:
        provider = benchmark_runner.MODE_TO_PROVIDER[mode]
        ws = self.tmp_dir / f'ws-{mode}'
        dsh_home = self.tmp_dir / f'home-{mode}'
        tel_path = self.tmp_dir / f'tel-{mode}.jsonl'
        patch_path = self.tmp_dir / f'patch-{mode}.yml'
        patch_path.write_text(
            benchmark_runner.build_dsh_patch_yaml(
                provider=provider,
                server_url=self.base_url,
                telemetry_path=tel_path,
                use_env_auth=True,
                default_max_tokens=512,
            ),
            encoding='utf-8',
        )

        _, start_cursor = benchmark_runner.fetch_telemetry_since(self.base_url, 10**9, auth_token=self.auth_token)
        r1 = benchmark_runner.run_dsh_turn(
            dsh_bin=self.dsh_bin,
            patch_path=patch_path,
            workspace_dir=ws,
            dsh_home=dsh_home,
            dsh_runtime=benchmark_runner.DEFAULT_DSH_RUNTIME,
            prompt='TURN1_CREATE: 请创建 demo.html，设置 --portal-accent: #0ea5e9。',
            timeout_s=60,
            auth_token=self.auth_token,
        )
        self.assertEqual(r1['returncode'], 0, f'{mode} turn1 failed: {r1["stderr_preview"]}')
        self.assertTrue((ws / 'demo.html').exists(), f'{mode} turn1 did not write demo.html')
        self.assertIn('#0ea5e9', (ws / 'demo.html').read_text(encoding='utf-8'))

        r2 = benchmark_runner.run_dsh_turn(
            dsh_bin=self.dsh_bin,
            patch_path=patch_path,
            workspace_dir=ws,
            dsh_home=dsh_home,
            dsh_runtime=benchmark_runner.DEFAULT_DSH_RUNTIME,
            prompt='TURN2_UPDATE: 请将 --portal-accent 改为 #10b981 并更新 demo.html。',
            session_id=r1['session_id'],
            timeout_s=60,
            auth_token=self.auth_token,
        )
        self.assertEqual(r2['returncode'], 0, f'{mode} turn2 failed: {r2["stderr_preview"]}')
        updated = (ws / 'demo.html').read_text(encoding='utf-8')
        self.assertIn('#10b981', updated)
        self.assertNotIn('#0ea5e9', updated)

        rows, _ = benchmark_runner.fetch_telemetry_since(self.base_url, start_cursor, auth_token=self.auth_token)
        self.assertGreaterEqual(len(rows), 4)
        return ws, rows, r1['session_id']

    def test_real_dsh_standard_and_bridge_two_turn_flow(self):
        _, std_rows, _ = self._run_two_turns('standard')
        self.assertEqual(std_rows[-1]['provider'], 'qwen27b-standard')
        self.assertEqual(std_rows[-1]['sentMessages'], std_rows[-1]['totalHistoryMessages'])

        _, brg_rows, _ = self._run_two_turns('bridge')
        self.assertTrue(all(r['provider'] == 'qwen27b-bridge' for r in brg_rows))
        self.assertTrue(all(r['serverTelemetry']['prior_turn_history_chars'] == 0 for r in brg_rows))
        synced_rows = [r for r in brg_rows if r['deltaTurnsSynced'] > 0]
        self.assertTrue(synced_rows, f'Bridge turn 2 never synced unsynced messages: {brg_rows}')
        self.assertLess(brg_rows[-1]['sentMessages'], brg_rows[-1]['totalHistoryMessages'])

        bridge_sid = brg_rows[-1]['serverTelemetry']['session_id']
        benchmark_runner.http_post_stream_or_json(
            f'{self.base_url}/v1/bridge/ingest',
            dict(session_id=bridge_sid, system=colab_server._PROBE_SYSTEM_DEFAULT,
                 bridge_delta_turns=[], prior_turn_history_chars=0),
            auth_token=self.auth_token,
        )
        probe_resp = benchmark_runner.http_post_stream_or_json(
            f'{self.base_url}/v1/bridge/probe',
            dict(session_id=bridge_sid, prompt='PROBE_ACCENT: 当前 --portal-accent 是什么？', prior_turn_history_chars=0),
            auth_token=self.auth_token,
        )
        self.assertEqual(probe_resp['raw_json']['prior_turn_history_chars'], 0)
        self.assertTrue(probe_resp['raw_json']['active_rendered'])
        self.assertTrue(any('#10b981' in c for c in probe_resp['raw_json']['active_claims']))
        self.assertFalse(any('#0ea5e9' in c for c in probe_resp['raw_json']['active_claims']))

    def test_benchmark_runner_cli_full_dual_arm_and_native_probes(self):
        """Exercise the voxel suite with real DSH, cloned standard probes and the calibration gate."""
        from slot.native_gauge import calibration_controls

        html = _valid_html_deliverables()['voxel_pagoda.html']
        suite = next(suite for suite in BENCHMARK_SUITES if suite.suite_id == 'voxel-pagoda-garden')
        questions = {spec.question: answer for spec, answer in zip(suite.write_probes, VOXEL_PROBE_ANSWERS, strict=True)}
        gauge_headers_had_tools = []
        native_histories = []

        def voxel_reply(header, turn_input, extras):
            text = turn_input.user_text
            if '<tool_response>' in text:
                return 'Saved voxel_pagoda.html.'
            for spec in GAUGE_SPECS:
                if spec.prompt in text:
                    gauge_headers_had_tools.append(bool(header.tools_json))
                    return _valid_gauge_answer(spec.gauge_id)
            for question, answer in questions.items():
                if question in text:
                    self.assertFalse(header.tools_json)
                    if benchmark_runner.WRITE_PROBE_SYSTEM_PROMPT in text:
                        native_histories.append([row['content'] for row in extras if row.get('role') == 'user'])
                    return answer
            return (
                '<tool_call>\n<function=write>\n<parameter=file_path>\nvoxel_pagoda.html\n</parameter>\n'
                f'<parameter=content>\n{html}\n</parameter>\n</function>\n</tool_call>'
            )

        token = 'cli-e2e-token'
        adapter = FakeRollingAdapter(reply_fn=voxel_reply)
        runtime = BridgeServerRuntime(adapter, structurer_fn=_mock_structurer_gen, auth_token=token)
        srv = create_server(runtime, host='127.0.0.1', port=0)
        th = Thread(target=srv.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
        th.start()
        try:
            out_dir = self.tmp_dir / 'full-cli-out'
            control_count = len(calibration_controls())
            bad_vote = {'required_hits': [], 'errors_triggered': []}
            with (
                patch.object(benchmark_runner, 'run_dsh_turn', wraps=benchmark_runner.run_dsh_turn) as dsh,
                patch('slot.native_gauge.judge_client', return_value=('eco', object())),
                patch('fb0.structure.dispatch', return_value=[bad_vote] * control_count) as dispatch,
            ):
                rc = benchmark_runner.main([
                    '--server-url', f'http://127.0.0.1:{srv.server_port}',
                    '--out-dir', str(out_dir), '--auth-token', token, '--suites', suite.suite_id,
                    '--turn-timeout', '60', '--skip-chrome', '--grade-quality',
                ])
            self.assertEqual(rc, 3)
            self.assertEqual([len(call.args[1]) for call in dispatch.call_args_list], [control_count] * 3)
            self.assertEqual(len(gauge_headers_had_tools), 7)
            self.assertTrue(all(gauge_headers_had_tools))
            summary = json.loads((out_dir / 'comparison_summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['schema_version'], 'plan-0072-v2')
            self.assertEqual(summary['error_code'], 'JUDGE_CALIBRATION_FAILED')
            native_calls = [call.kwargs for call in dsh.call_args_list
                            if call.kwargs['prompt'].startswith(benchmark_runner.WRITE_PROBE_SYSTEM_PROMPT)]
            homes = {call['dsh_home'] for call in native_calls}
            self.assertEqual(len(homes), 5)
            self.assertTrue(all(not home.exists() for home in homes))
            self.assertEqual({call['session_id'] for call in native_calls},
                             {summary['suites'][suite.suite_id]['standard']['session_id']})
            self.assertEqual(len(native_histories), 5)
            for history in native_histories:
                self.assertTrue(all(any(sent.startswith(turn) for sent in history) for turn in suite.turns))
                self.assertFalse(any(question in sent for question in questions for sent in history))
            patches = list((out_dir / 'patches').glob('*.yml'))
            self.assertEqual(len(patches), 3)
            for path in patches:
                self.assertNotIn(token, path.read_text())
            self.assertTrue(summary['gauge_passed'])
            for mode in ('standard', 'bridge'):
                arm = summary['suites'][suite.suite_id][mode]
                self.assertEqual(len(arm['turns']), 5)
                self.assertTrue(all(turn['steps_detail'] for turn in arm['turns']))
                self.assertEqual(arm['aggregate']['cache_hit_tokens'],
                                 sum(turn['cache_hit_tokens'] for turn in arm['turns']))
                if mode == 'bridge':
                    self.assertEqual(arm['aggregate']['delta_turns_synced'], 5)
                self.assertEqual(arm['quality']['write_probe_acc'], 1.0, mode)
                self.assertEqual(set(arm['quality']['write_probe_by_slice']), set(DIM1_SLICE_NAMES))
                self.assertEqual(arm['quality']['applied_spec_acc'], 1.0, mode)
                self.assertEqual(arm['quality']['contradiction_rate'], 0.0, mode)
            self.assertEqual(set(summary['suites'][suite.suite_id]), {'standard', 'bridge'})
            self.assertEqual(set(summary['overall']), {'standard', 'bridge'})
            self.assertTrue(summary['long_term_target_90pp']['passed'])
            self.assertIn('deliverable_quality', summary['bridge_vs_standard'])
            self.assertIn('profile_prefill', summary['bridge_vs_standard'])
            self.assertIn('dq_decode', summary['bridge_vs_standard'])
            self.assertIn('wall_and_wire', summary['bridge_vs_standard'])
            self.assertEqual(summary['overall']['bridge']['max_prior_turn_history_chars'], 0)
            self.assertLess(
                summary['overall']['bridge']['prefill_tokens'],
                summary['overall']['standard']['prefill_tokens'],
            )
            self.assertLess(
                summary['overall']['bridge']['wire_request_bytes'],
                summary['overall']['standard']['wire_request_bytes'],
            )
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5)


if __name__ == '__main__':
    unittest.main()
