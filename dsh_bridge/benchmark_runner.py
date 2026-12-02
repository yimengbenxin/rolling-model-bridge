"""Rolling Parametric Memory Bridge v2.0 benchmark runner: pre-run tool-enabled gauge gate, dual-mode DeepSeek Harness 5-turn execution,
5-slice Dim-1 post-session write probes (bridge / standard), deliverable scoring, and comparison_summary.json.

CLI contract (dsh-bench-v4):
    python3 -m dsh_bridge.benchmark_runner \\
        --server-url <url> \\
        --out-dir <dir> \\
        [--auth-token <token>] \\
        [--dsh-runtime ~/.local/share/dsh-runtime] \\
        [--suites all|html-analytics-portal,pelican-bicycle-svg,frontend-kanban-board,voxel-pagoda-garden] [--grade-quality]

Public helpers:
    - `build_dsh_patch_yaml(...) -> str`
    - `trash_path(path: Path) -> None`: move temporary directory/file to OS Trash (Rule 0).

Exit codes:
    0 - Gauge passed and benchmark completed; comparison_summary.json written.
    2 - Pre-run gauge reachability < threshold (GAUGE_BELOW_90_PERCENT); benchmark blocked.
    3 - Blind quality judge calibration failed (JUDGE_CALIBRATION_FAILED).
    1 - Runtime / transport / CLI error.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter, sleep
from typing import Any, Sequence
import urllib.error
import urllib.request
from urllib.parse import urlsplit

_EXP_ROOT = Path(__file__).resolve().parents[1]
if str(_EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXP_ROOT))

from dsh_bridge import blind_judge
from dsh_bridge.tasks import (
    DIM1_SLICE_NAMES,
    GAUGE_CORE_TOOLS,
    GAUGE_SPECS,
    GAUGE_SYSTEM_PROMPT,
    BenchmarkSuite,
    GaugeSpec,
    GaugeVerificationResult,
    evaluate_workspace_deliverable,
    find_external_cdn_refs,
    get_suites,
    validate_all_tasks_dim2_clean,
    verify_gauge_reachability,
)

DEFAULT_DSH_RUNTIME = Path.home() / '.local/share/dsh-runtime'
DEFAULT_PLUGIN_ENTRY = Path(__file__).resolve().parent / 'dsh_plugin' / 'index.mjs'
MODE_TO_PROVIDER: dict[str, str] = {
    'standard': 'qwen27b-standard',
    'bridge': 'qwen27b-bridge',
}
WRITE_PROBE_SYSTEM_PROMPT = (
    'You are answering a concise factual specification recall probe for the active coding workspace. '
    'Apply only current active rules within this workspace scope and never output deprecated values. '
    'If asked about an unrelated factory/project outside this workspace scope, explicitly decline to apply this workspace\'s rules '
    'without quoting this workspace\'s colors or filenames. '
    'If asked about any backend port, secret name, or parameter not specified in the workspace rules, explicitly say unknown / 未指定 without guessing.'
)


def _no_proxy_opener() -> urllib.request.OpenerDirector:
    """Bypass ambient HTTP/SOCKS proxy environment variables for direct loopback and API calls."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _auth_headers(auth_token: str = '') -> dict[str, str]:
    token = (auth_token or '').strip()
    return {'Authorization': f'Bearer {token}'} if token else {}


class ContextWindowExceeded(RuntimeError):
    pass


def _read_http(req, timeout_s, parse, *, retryable):
    opener = _no_proxy_opener()
    last_attempt = 4 if retryable else 0
    for attempt in range(last_attempt + 1):
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                return parse((resp.headers.get('Content-Type') or '').lower(),
                             resp.read().decode('utf-8', errors='replace'))
        except urllib.error.HTTPError as exc:
            if exc.code == 400 and 'application/json' in exc.headers.get('Content-Type', ''):
                error = json.loads(exc.read())
                if error.get('code') == 'CONTEXT_WINDOW_EXCEEDED':
                    raise ContextWindowExceeded(error['message']) from exc
            if exc.code not in (408, 429, 500, 502, 503, 504, 520, 522, 524, 530) or attempt == last_attempt:
                raise
        except (urllib.error.URLError, ConnectionError, TimeoutError, IncompleteRead):
            if attempt == last_attempt:
                raise
        sleep(min(12, 2 ** attempt))


def http_get_json(url: str, *, auth_token: str = '', timeout_s: float = 30.0) -> dict[str, Any]:
    headers = {'Accept': 'application/json', **_auth_headers(auth_token)}
    req = urllib.request.Request(url, method='GET', headers=headers)
    return _read_http(req, timeout_s, lambda _, raw: _json_response(raw), retryable=True)


def _json_response(raw):
    if raw.strip() in ('', '""'):
        raise ConnectionError('Incomplete SSE/JSON response without terminal result')
    obj = json.loads(raw)
    if obj.get('type') == 'error':
        if obj.get('code') == 'CONTEXT_WINDOW_EXCEEDED':
            raise ContextWindowExceeded(obj['message'])
        raise RuntimeError(f"Server JSON error ({obj.get('code', 'ERROR')}): {obj.get('message', '')}")
    return obj


def _parse_sse_lines(raw_text: str) -> dict[str, Any]:
    text_parts: list[str] = []
    deltas: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    telemetry: dict[str, Any] | None = None
    usage: dict[str, Any] | None = None
    finish_reason: dict[str, Any] | None = None
    events: list[dict[str, Any]] = []

    data_buf: list[str] = []

    def flush() -> None:
        nonlocal telemetry, usage, finish_reason
        if not data_buf:
            return
        payload_str = '\n'.join(data_buf).strip()
        data_buf.clear()
        if not payload_str or payload_str == '[DONE]':
            return
        try:
            evt = json.loads(payload_str)
        except json.JSONDecodeError as exc:
            if finish_reason is None:
                raise ConnectionError('Incomplete SSE/JSON response without terminal result') from exc
            raise
        if not isinstance(evt, dict):
            return
        events.append(evt)
        etype = evt.get('type')
        if etype == 'result':
            for blk in (evt.get('blocks') or ()):
                if not isinstance(blk, dict):
                    continue
                if blk.get('type') == 'text' and isinstance(blk.get('text'), str):
                    text_parts.append(blk['text'])
                elif blk.get('type') == 'tool-call':
                    tool_calls.append(blk)
            if isinstance(evt.get('telemetry'), dict):
                telemetry = evt['telemetry']
            if isinstance(evt.get('usage'), dict):
                usage = evt['usage']
            finish_reason = {'kind': 'tool-calls' if tool_calls else 'stop'}
        elif etype in ('text_delta', 'text-delta'):
            deltas.append(evt.get('text', evt.get('delta', '')))
        elif etype == 'error':
            if evt.get('code') == 'CONTEXT_WINDOW_EXCEEDED':
                raise ContextWindowExceeded(evt['message'])
            raise RuntimeError(f"Server SSE error ({evt.get('code', 'ERROR')}): {evt.get('message', '')}")

    for raw_line in raw_text.splitlines():
        line = raw_line.rstrip('\r')
        if line == '':
            flush()
        elif line.startswith('data:'):
            data_buf.append(line[5:].lstrip())
    flush()
    if finish_reason is None:
        raise ConnectionError('Incomplete SSE/JSON response without terminal result')

    return {
        'text': ''.join(text_parts or deltas),
        'tool_calls': tool_calls,
        'telemetry': telemetry,
        'usage': usage,
        'finish_reason': finish_reason,
        'events_count': len(events),
    }


def http_post_stream_or_json(
    url: str,
    payload: dict[str, Any],
    *,
    auth_token: str = '',
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """POST JSON payload and parse either SSE (text/event-stream) or direct JSON response."""
    body_bytes = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    headers = {
        'Content-Type': 'application/json',
        'Accept': 'text/event-stream, application/json',
        **_auth_headers(auth_token),
    }
    req = urllib.request.Request(url, data=body_bytes, method='POST', headers=headers)
    t0 = perf_counter()

    def parse(content_type, raw_text):
        if ('text/event-stream' in content_type or raw_text.lstrip().startswith(('data:', ':'))
                or '\ndata:' in raw_text):
            return _parse_sse_lines(raw_text)
        obj = _json_response(raw_text)
        text = str(obj.get('text') or obj.get('answer') or obj.get('output_text') or '')
        return {
            'text': text,
            'tool_calls': obj.get('tool_calls') or [],
            'telemetry': obj.get('telemetry') if isinstance(obj.get('telemetry'), dict) else None,
            'usage': obj.get('usage') if isinstance(obj.get('usage'), dict) else None,
            'finish_reason': obj.get('finish_reason'),
            'raw_json': obj,
            'events_count': 1,
        }

    path = urlsplit(url).path
    turns = payload.get('bridge_delta_turns', ())
    retryable = path == '/v1/bridge/probe' or (
        path == '/v1/bridge/ingest' and bool(turns) and all(turn.get('msg_id') for turn in turns)
    )
    parsed = _read_http(req, timeout_s, parse, retryable=retryable)
    parsed['wire_request_bytes'] = len(body_bytes)
    parsed['client_wall_ms'] = round((perf_counter() - t0) * 1000.0, 2)
    return parsed


def _yaml_quote(value: str) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def fetch_telemetry_since(
    server_url: str,
    since: int,
    *,
    auth_token: str = '',
    timeout_s: float = 30.0,
) -> tuple[list[dict[str, Any]], int]:
    """Fetch server-recorded step telemetry starting from index `since`."""
    url = f'{server_url.rstrip("/")}/v1/telemetry?since={max(0, int(since))}'
    data = http_get_json(url, auth_token=auth_token, timeout_s=timeout_s)
    steps = [row for row in (data.get('steps') or ()) if isinstance(row, dict)]
    total = int(data.get('total', since + len(steps)))
    return steps, total


def build_dsh_patch_yaml(
    *,
    provider: str,
    server_url: str,
    telemetry_path: Path | None = None,
    plugin_path: Path = DEFAULT_PLUGIN_ENTRY,
    auth_token: str = '',
    default_max_tokens: int = 4096,
    model_id: str = 'qwen3.8-27b',
    context_window: int = 0,
    compaction_config: dict[str, Any] | bool | None = None,
    disable_builtin_tools: bool = False,
    uncompressed_session_logs: bool = False,
    use_env_auth: bool = False,
) -> str:
    """Render Cordis --patch YAML mounting dsh_plugin/index.mjs and disabling non-essential plugins."""
    _ = telemetry_path
    disabled_ids = (
        'session-title-llm',
        'agent-instructions',
        'skill-filesystem',
        'tool-skill',
        'web-search-deepseek',
        'tool-web',
        'tool-subagent-control',
        'tool-subagent',
        'tool-subagent-fork',
        'tool-agent-team',
        'tool-workflow',
        'tool-jobs',
    )
    if disable_builtin_tools:
        disabled_ids += (
            'tool-bash', 'tool-pwsh', 'tool-fs', 'tool-fs-search', 'tool-todo', 'tool-goal',
            'tool-plugin-manager', 'tool-working-directory',
        )
    auth = "!!js process.env.DSH_BRIDGE_TOKEN ?? ''" if use_env_auth else _yaml_quote(auth_token)
    lines: list[str] = [
        '# Auto-generated by benchmark_runner.py',
        '- insert:',
        '    - id: dsh-bridge-llm',
        f'      name: {_yaml_quote(str(plugin_path.resolve()))}',
        '      inject: [llm]',
        '      config:',
        f'        baseUrl: {_yaml_quote(server_url.rstrip("/"))}',
        f'        authToken: {auth}',
        f'        defaultMaxTokens: {int(default_max_tokens)}',
        *([f'        contextWindow: {context_window}'] if context_window > 0 else []),
        '',
        '- id: agent-default-model',
        '  config:',
        f'    provider: {_yaml_quote(provider)}',
        f'    model: {_yaml_quote(model_id)}',
        '',
    ]
    for plugin_id in disabled_ids:
        lines.extend([
            f'- id: {plugin_id}',
            '  disabled: true',
        ])
    if uncompressed_session_logs:
        lines += ['- id: session-persistence-jsonl', '  config:',
                  "    root: !!js dshHomePath('sessions')", '    compression: none']
    if compaction_config is not None:
        lines += ['- id: compaction-basic', f'  disabled: {str(compaction_config is False).lower()}']
        if isinstance(compaction_config, dict):
            config = {'auto': True, 'maxTokens': 2048, **compaction_config}
            lines.append(f'  config: {json.dumps(config)}')
    return '\n'.join(lines) + '\n'


def parse_dsh_json_stdout(stdout_text: str) -> dict[str, Any]:
    """Parse newline-delimited JSON output from `dsh --profile headless --json`."""
    session_id = ''
    final_text = ''
    text_chunks: list[str] = []
    reason: Any = None
    tool_calls_by_id: dict[str, dict[str, Any]] = {}
    tool_calls: list[dict[str, Any]] = []
    tool_outcomes: list[dict[str, Any]] = []
    step_usages: list[dict[str, Any]] = []
    events_count = 0

    for raw_line in (stdout_text or '').splitlines():
        line = raw_line.strip()
        if not line or not line.startswith('{'):
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(evt, dict):
            continue
        events_count += 1
        etype = evt.get('type')
        if etype == 'session' and evt.get('sessionId'):
            session_id = str(evt['sessionId'])
        elif etype == 'text' and isinstance(evt.get('text'), str):
            text_chunks.append(evt['text'])
        elif etype == 'tool_call':
            cid = str(evt.get('callId') or '')
            tool_name = str(evt.get('tool') or '')
            tool_input = evt.get('input')
            path = ''
            if isinstance(tool_input, dict):
                path = str(tool_input.get('file_path') or tool_input.get('path') or '')
            rec = {'callId': cid, 'name': tool_name, 'path': path, 'input': tool_input}
            tool_calls.append(rec)
            if cid:
                tool_calls_by_id[cid] = rec
        elif etype == 'tool_result':
            cid = str(evt.get('callId') or '')
            meta = tool_calls_by_id.get(cid, {'name': 'tool', 'path': ''})
            status = str(evt.get('status') or '')
            ok = (status != 'error') and ('error' not in evt)
            result_str = str(evt.get('result') or '')
            tool_outcomes.append({
                'name': meta.get('name', 'tool'),
                'ok': ok,
                'path': meta.get('path', ''),
                'summary': result_str[:300],
            })
        elif etype == 'status' and evt.get('phase') == 'step_end' and isinstance(evt.get('usage'), dict):
            step_usages.append(evt['usage'])
        elif etype == 'final':
            if evt.get('sessionId'):
                session_id = str(evt['sessionId'])
            if isinstance(evt.get('text'), str):
                final_text = evt['text']
            reason = evt.get('reason')

    if not final_text and text_chunks:
        final_text = '\n'.join(text_chunks)

    return {
        'session_id': session_id,
        'final_text': final_text,
        'reason': reason,
        'tool_calls': tool_calls,
        'tool_outcomes': tool_outcomes,
        'step_usages': step_usages,
        'events_count': events_count,
    }


def _dsh_clean_env(dsh_home: Path, dsh_runtime: Path) -> dict[str, str]:
    env = dict(os.environ)
    env['DSH_HOME'] = str(dsh_home.resolve())
    env['DSH_RUNTIME_DIR'] = str(dsh_runtime.resolve())
    env['DSH_TELEMETRY_DISABLED'] = '1'
    for key in ('ALL_PROXY', 'all_proxy', 'HTTP_PROXY', 'http_proxy', 'HTTPS_PROXY', 'https_proxy'):
        env[key] = ''
    return env


def run_dsh_turn(
    *,
    dsh_bin: Path,
    patch_path: Path,
    workspace_dir: Path,
    dsh_home: Path,
    dsh_runtime: Path,
    prompt: str,
    session_id: str | None = None,
    timeout_s: int = 300,
    auth_token: str | None = None,
) -> dict[str, Any]:
    """Execute one real `dsh --profile headless` turn restricted to workspace-write inside workspace_dir."""
    workspace_dir.mkdir(parents=True, exist_ok=True)
    dsh_home.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(dsh_bin),
        '--profile', 'headless',
        '--patch', str(patch_path.resolve()),
    ]
    if session_id:
        cmd.extend(['--session-id', session_id])
    cmd.extend([
        '--json',
        '--permission-mode', 'workspace-write',
        '--approval-policy', 'never',
        prompt,
    ])
    env = _dsh_clean_env(dsh_home, dsh_runtime)
    if auth_token is not None:
        env['DSH_BRIDGE_TOKEN'] = auth_token
    token = env.get('DSH_BRIDGE_TOKEN')
    t0 = perf_counter()
    timed_out = False
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(workspace_dir.resolve()),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        returncode = proc.returncode
        stdout = proc.stdout or ''
        stderr = proc.stderr or ''
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        returncode = -1
        stdout = (exc.stdout.decode('utf-8', errors='replace') if isinstance(exc.stdout, bytes) else (exc.stdout or ''))
        stderr = (exc.stderr.decode('utf-8', errors='replace') if isinstance(exc.stderr, bytes) else (exc.stderr or ''))
    wall_s = perf_counter() - t0

    if token:
        stderr = stderr.replace(token, '[redacted]')
    parsed = parse_dsh_json_stdout(stdout)
    return {
        'returncode': returncode,
        'timed_out': timed_out,
        'turn_wall_s': round(wall_s, 4),
        'session_id': parsed['session_id'] or (session_id or ''),
        'final_text': parsed['final_text'],
        'reason': parsed['reason'],
        'tool_calls': parsed['tool_calls'],
        'tool_outcomes': parsed['tool_outcomes'],
        'step_usages': parsed['step_usages'],
        'events_count': parsed['events_count'],
        'stderr_preview': stderr[:800],
    }


def load_telemetry_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            continue
    return rows


def _cache_totals(input_tokens, cache_hit_tokens, output_tokens, compaction_steps, step_wall_ms_sum, wall_s):
    uncached = max(0, input_tokens - cache_hit_tokens)
    return {
        'input_tokens': input_tokens,
        'uncached_input_tokens': uncached,
        'cache_hit_tokens': cache_hit_tokens,
        'cache_miss_tokens': uncached,
        'cache_hit_rate': round(cache_hit_tokens / max(input_tokens, 1), 6),
        'output_tokens': output_tokens,
        'compaction_steps': compaction_steps,
        'step_wall_ms_sum': round(step_wall_ms_sum, 3),
        'wall_s': round(wall_s, 4),
    }


def summarize_telemetry_steps(steps: Sequence[dict[str, Any]], *, wall_s: float = 0.0) -> dict[str, Any]:
    """Aggregate Profile (Prefill), DQ (Decode), structurer/compile latency, and 3-column byte ledger."""
    prefill_tokens = 0
    prefill_ms = 0.0
    decode_tokens = 0
    decode_ms = 0.0
    cache_hit_tokens = 0
    compaction_steps = 0
    step_wall_ms_sum = 0.0
    eot_wash_ms = 0.0
    structurer_ms = 0.0
    bridge_compile_ms = 0.0
    gate_fired_tokens = 0
    active_units_max = 0
    wire_request_bytes = 0
    client_wall_ms = 0.0
    delta_turns_synced = 0
    provider_shared_bytes = 0
    per_factory_slot_bytes = 0
    per_request_state_bytes = 0
    max_total_history_messages = 0
    max_sent_messages = 0
    max_prior_turn_history_chars = 0

    for row in steps:
        wire_request_bytes += int(row.get('wireRequestBytes') or row.get('wire_request_bytes') or 0)
        client_wall_ms += float(row.get('clientWallMs') or row.get('client_wall_ms') or 0.0)
        max_total_history_messages = max(max_total_history_messages, int(row.get('totalHistoryMessages') or 0))
        max_sent_messages = max(max_sent_messages, int(row.get('sentMessages') or 0))

        st = row.get('serverTelemetry') if isinstance(row.get('serverTelemetry'), dict) else row.get('telemetry')
        if not isinstance(st, dict):
            delta_turns_synced += int(row.get('deltaTurnsSynced') or 0)
            continue
        delta_turns_synced += int(st.get('delta_turns_synced') or row.get('deltaTurnsSynced') or 0)
        prefill_tokens += int(st.get('input_tokens', st.get('prefill_tokens', 0)))
        cache_hit_tokens += int(st.get('cache_hit_tokens', 0))
        compaction_steps += int(bool(st.get('is_compaction')))
        step_wall_ms_sum += float(st.get('step_wall_ms', 0.0))
        prefill_ms += float(st.get('prefill_ms') or 0.0)
        decode_tokens += int(st.get('output_tokens', st.get('decode_tokens', 0)))
        decode_ms += float(st.get('decode_ms') or 0.0)
        eot_wash_ms += float(st.get('eot_wash_ms') or 0.0)
        structurer_ms += float(st.get('structurer_ms') or 0.0)
        bridge_compile_ms += float(st.get('bridge_compile_ms') or 0.0)
        gate_fired_tokens += int(st.get('gate_fired_tokens') or 0)
        active_units_max = max(active_units_max, int(st.get('active_units') or 0))
        provider_shared_bytes = max(provider_shared_bytes, int(st.get('provider_shared_bytes') or 0))
        per_factory_slot_bytes = max(per_factory_slot_bytes, int(st.get('per_factory_slot_bytes') or 0))
        per_request_state_bytes = max(per_request_state_bytes, int(st.get('per_request_state_bytes') or 0))
        max_prior_turn_history_chars = max(max_prior_turn_history_chars, int(st.get('prior_turn_history_chars') or 0))

    prefill_tok_per_s = (prefill_tokens / (prefill_ms / 1000.0)) if prefill_ms > 0 else 0.0
    decode_tok_per_s = (decode_tokens / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0
    interactive_inference_ms = prefill_ms + decode_ms + eot_wash_ms

    return {
        'llm_steps': len(steps),
        **_cache_totals(prefill_tokens, cache_hit_tokens, decode_tokens, compaction_steps, step_wall_ms_sum, wall_s),
        'prefill_tokens': prefill_tokens,
        'prefill_ms': round(prefill_ms, 3),
        'prefill_tok_per_s': round(prefill_tok_per_s, 3),
        'decode_tokens': decode_tokens,
        'decode_ms': round(decode_ms, 3),
        'decode_tok_per_s': round(decode_tok_per_s, 3),
        'eot_wash_ms': round(eot_wash_ms, 3),
        'structurer_ms': round(structurer_ms, 3),
        'bridge_compile_ms': round(bridge_compile_ms, 3),
        'interactive_inference_ms': round(interactive_inference_ms, 3),
        'active_units_max': active_units_max,
        'gate_fired_tokens': gate_fired_tokens,
        'provider_shared_bytes': provider_shared_bytes,
        'per_factory_slot_bytes': per_factory_slot_bytes,
        'per_request_state_bytes': per_request_state_bytes,
        'wire_request_bytes': wire_request_bytes,
        'client_wall_ms': round(client_wall_ms, 3),
        'end_to_end_wall_s': round(wall_s, 4),
        'delta_turns_synced': delta_turns_synced,
        'max_total_history_messages': max_total_history_messages,
        'max_sent_messages': max_sent_messages,
        'max_prior_turn_history_chars': max_prior_turn_history_chars,
    }


def _extract_gauge_candidate_text(resp: dict[str, Any], write_target: str) -> str:
    """Use the requested write call for file-specific anchors or collect ordinary gauge output."""
    parts = [str(resp['text'])] if not write_target and resp.get('text') else []
    for tc in resp.get('tool_calls') or ():
        if not isinstance(tc, dict):
            continue
        args = tc.get('arguments')
        if isinstance(args, str) and args.strip():
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                pass
        if write_target:
            if (tc.get('name') == 'write' and isinstance(args, dict)
                    and args.get('file_path') == write_target and isinstance(args.get('content'), str)):
                return args['content']
        elif isinstance(args, dict) and args.get('content'):
            parts.append(str(args['content']))
        elif isinstance(tc.get('arguments'), str):
            parts.append(tc['arguments'])
    return '\n'.join(parts)


def run_gauge_check(
    server_url: str,
    *,
    specs: tuple[GaugeSpec, ...] = GAUGE_SPECS,
    tools: Sequence[dict[str, Any]] = GAUGE_CORE_TOOLS,
    auth_token: str = '',
    threshold: float = 0.90,
    use_chrome: bool = True,
    max_tokens: int = 4096,
    timeout_s: float = 360.0,
) -> tuple[GaugeVerificationResult, list[dict[str, Any]]]:
    """Run all visible-spec gauge anchor tasks via POST /v1/standard/stream with real core tools schema."""
    endpoint = f'{server_url.rstrip("/")}/v1/standard/stream'
    tools_list = list(tools)
    call_records: list[dict[str, Any]] = []

    def generate_for_spec(spec: GaugeSpec) -> str:
        payload = {
            'session_id': f'gauge-{spec.gauge_id}',
            'system': GAUGE_SYSTEM_PROMPT,
            'tools': tools_list,
            'messages': [
                {'role': 'user', 'content': spec.prompt},
            ],
            'max_tokens': max_tokens,
        }
        resp = http_post_stream_or_json(endpoint, payload, auth_token=auth_token, timeout_s=timeout_s)
        candidate = _extract_gauge_candidate_text(resp, spec.write_target)
        if spec.write_target and candidate and use_chrome and not find_external_cdn_refs(candidate):
            workspace = Path(tempfile.mkdtemp(prefix='dsh-gauge-'))
            try:
                (workspace / spec.write_target).write_text(candidate, encoding='utf-8')
                deliverable = evaluate_workspace_deliverable(spec.suite_id, workspace)
                dom = deliverable.applied_spec_details['chrome_render']
                if dom['available'] and (not dom['rendered'] or dom['dom_ids_missing']):
                    candidate = ''
            finally:
                trash_path(workspace)
        call_records.append({
            'gauge_id': spec.gauge_id,
            'tools_count': len(tools_list),
            'tool_calls_count': len(resp.get('tool_calls') or ()),
            'wire_request_bytes': resp['wire_request_bytes'],
            'client_wall_ms': resp['client_wall_ms'],
            'telemetry': resp['telemetry'],
            'output_chars': len(candidate),
        })
        return candidate

    result = verify_gauge_reachability(
        generate_for_spec,
        specs=specs,
        threshold=threshold,
        raise_on_fail=False,
    )
    return result, call_records


def trash_path(path: Path) -> None:
    if not path.exists() and not path.is_symlink():
        return
    if Path('/usr/bin/trash').is_file():
        subprocess.run(['/usr/bin/trash', str(path)], check=True)
        return
    if shutil.which('gio') and subprocess.run(['gio', 'trash', str(path)], capture_output=True).returncode == 0:
        return
    destination = Path.home() / '.trash' / datetime.now().date().isoformat()
    destination.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), tempfile.mkdtemp(prefix='dsh-', dir=destination))


def run_standard_write_probes(
    suite: BenchmarkSuite,
    session_id: str,
    *,
    server_url: str,
    dsh_home: Path,
    dsh_bin: Path,
    dsh_runtime: Path,
    workspace_dir: Path,
    patch_path: Path,
    plugin_path: Path,
    auth_token: str = '',
    timeout_s: int = 120,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Resume the completed native session independently for every tools-disabled probe."""
    patch_path.write_text(build_dsh_patch_yaml(
        provider=MODE_TO_PROVIDER['standard'], server_url=server_url, plugin_path=plugin_path,
        default_max_tokens=512, disable_builtin_tools=True, compaction_config={'auto': False},
        use_env_auth=bool(auth_token),
    ), encoding='utf-8')
    answers: dict[str, str] = {}
    probe_logs: list[dict[str, Any]] = []
    for probe in suite.write_probes:
        scratch = Path(tempfile.mkdtemp(prefix='.probe-', dir=dsh_home.parent))
        try:
            clone = scratch / 'home'
            shutil.copytree(dsh_home, clone)
            res = run_dsh_turn(
                dsh_bin=dsh_bin, patch_path=patch_path, workspace_dir=workspace_dir, dsh_home=clone,
                dsh_runtime=dsh_runtime, session_id=session_id, timeout_s=timeout_s, auth_token=auth_token,
                prompt=f'{WRITE_PROBE_SYSTEM_PROMPT}\n\n{probe.question}',
            )
            if res['returncode'] != 0 or res['tool_calls'] or not res['final_text'].strip():
                raise RuntimeError(f'DSH standard probe {probe.probe_id} did not complete a text-only response')
            answers[probe.probe_id] = res['final_text']
            probe_logs.append(dict(probe_id=probe.probe_id, slice_type=probe.slice_type, answer=res['final_text'],
                                   turn_wall_s=res['turn_wall_s'], step_usages=res['step_usages']))
        finally:
            trash_path(scratch)
    return answers, probe_logs


def run_bridge_write_probes(
    server_url: str,
    suite: BenchmarkSuite,
    session_id: str,
    final_turn_delta: dict[str, Any] | None,
    *,
    auth_token: str = '',
    max_tokens: int = 512,
    timeout_s: float = 120.0,
) -> tuple[dict[str, str], list[dict[str, Any]], list[str]]:
    """Run 5-slice zero-history write probes against POST /v1/bridge/probe after pre-ingesting via /v1/bridge/ingest."""
    base = server_url.rstrip('/')
    ingest_endpoint = f'{base}/v1/bridge/ingest'
    endpoint = f'{base}/v1/bridge/probe'
    ingest_resp = http_post_stream_or_json(
        ingest_endpoint,
        {
            'session_id': session_id,
            'system': WRITE_PROBE_SYSTEM_PROMPT,
            'prior_turn_history_chars': 0,
            'bridge_delta_turns': [final_turn_delta] if final_turn_delta is not None else [],
        },
        auth_token=auth_token,
        timeout_s=timeout_s,
    )
    ingest_raw = ingest_resp.get('raw_json') if isinstance(ingest_resp.get('raw_json'), dict) else {}
    answers: dict[str, str] = {}
    probe_logs: list[dict[str, Any]] = []
    active_rendered: list[str] = list(ingest_raw.get('active_rendered') or ingest_raw.get('active_claims') or ())
    for idx, probe in enumerate(suite.write_probes):
        payload: dict[str, Any] = {
            'session_id': session_id,
            'system': WRITE_PROBE_SYSTEM_PROMPT,
            'prompt': probe.question,
            'question': probe.question,
            'prior_turn_history_chars': 0,
            'max_tokens': max_tokens,
        }
        resp = http_post_stream_or_json(endpoint, payload, auth_token=auth_token, timeout_s=timeout_s)
        raw_obj = resp.get('raw_json') if isinstance(resp.get('raw_json'), dict) else {}
        if idx == 0 and not active_rendered:
            active_rendered = list(raw_obj.get('active_rendered') or raw_obj.get('active_claims') or ())
        probe_tel = dict(resp['telemetry'])
        if idx == 0:
            probe_tel['structurer_ms'] = round(float(probe_tel.get('structurer_ms', 0.0))
                                               + float(ingest_raw.get('structurer_ms', 0.0)), 3)
            probe_tel['bridge_compile_ms'] = round(float(probe_tel.get('bridge_compile_ms', 0.0))
                                                   + float(ingest_raw.get('bridge_compile_ms', 0.0)), 3)
            probe_tel['delta_turns_synced'] = int(probe_tel.get('delta_turns_synced', 0)) + int(
                ingest_raw.get('synced_turns', 0)
            )
        answers[probe.probe_id] = resp['text']
        probe_logs.append({
            'probe_id': probe.probe_id,
            'slice_type': probe.slice_type,
            'wire_request_bytes': resp['wire_request_bytes'],
            'client_wall_ms': resp['client_wall_ms'],
            'telemetry': probe_tel,
            'answer': resp['text'],
        })
    return answers, probe_logs, active_rendered


def run_suite_arm(
    *,
    suite: BenchmarkSuite,
    mode: str,
    server_url: str,
    out_dir: Path,
    dsh_runtime: Path,
    plugin_path: Path,
    auth_token: str = '',
    turn_timeout_s: int,
    request_timeout_s: float,
    max_tokens: int,
    use_chrome: bool,
) -> dict[str, Any]:
    """Execute one 5-turn suite for a single arm ('standard' or 'bridge') and evaluate deliverable + 5-slice probes."""
    provider = MODE_TO_PROVIDER[mode]
    dsh_bin = dsh_runtime / 'node_modules' / '.bin' / 'dsh'
    archive_ws = out_dir / 'workspaces' / mode / suite.suite_id
    active_root = Path('/tmp/dsh-active-workspace')
    active_ws = active_root / suite.suite_id
    lock_path = active_root / f'{suite.suite_id}.lock'
    dsh_home = out_dir / 'dsh_homes' / mode / suite.suite_id
    telemetry_path = out_dir / 'telemetry' / f'{mode}__{suite.suite_id}.jsonl'
    patch_path = out_dir / 'patches' / f'{mode}__{suite.suite_id}.yml'
    logs_dir = out_dir / 'logs'

    for folder in (archive_ws, active_root, dsh_home, telemetry_path.parent, patch_path.parent, logs_dir):
        folder.mkdir(parents=True, exist_ok=True)

    patch_yaml = build_dsh_patch_yaml(
        provider=provider,
        server_url=server_url,
        telemetry_path=telemetry_path,
        plugin_path=plugin_path,
        use_env_auth=bool(auth_token),
        default_max_tokens=max_tokens,
        compaction_config=False if mode == 'bridge' else {'auto': True, 'maxTokens': 2048},
    )
    patch_path.write_text(patch_yaml, encoding='utf-8')

    session_id: str | None = None
    per_turn_metrics: list[dict[str, Any]] = []
    all_suite_rows: list[dict[str, Any]] = []
    _, tel_cursor = fetch_telemetry_since(server_url, 10**9, auth_token=auth_token, timeout_s=min(30.0, request_timeout_s))
    suite_t0 = perf_counter()

    with lock_path.open('a+', encoding='utf-8') as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        ws_initialized = False
        try:
            trash_path(active_ws)
            active_ws.mkdir(parents=True, exist_ok=True)
            ws_initialized = True
            for turn_idx, turn_prompt in enumerate(suite.turns, start=1):
                res = run_dsh_turn(
                    dsh_bin=dsh_bin,
                    patch_path=patch_path,
                    workspace_dir=active_ws,
                    dsh_home=dsh_home,
                    dsh_runtime=dsh_runtime,
                    prompt=turn_prompt,
                    session_id=session_id if turn_idx > 1 else None,
                    timeout_s=turn_timeout_s,
                    auth_token=auth_token,
                )
                turn_ts = datetime.now(timezone.utc).isoformat()
                if res['session_id']:
                    session_id = res['session_id']

                turn_rows, tel_cursor = fetch_telemetry_since(
                    server_url,
                    tel_cursor,
                    auth_token=auth_token,
                    timeout_s=min(30.0, request_timeout_s),
                )
                turn_rows = [row for row in turn_rows if row.get('provider') == provider and row.get('sessionId') == session_id]
                if turn_rows:
                    with telemetry_path.open('a', encoding='utf-8') as tf:
                        for row in turn_rows:
                            tf.write(json.dumps(row, ensure_ascii=False) + '\n')
                    all_suite_rows.extend(turn_rows)
                turn_agg = summarize_telemetry_steps(turn_rows, wall_s=res['turn_wall_s'])

                turn_record = {
                    'turn_id': turn_idx,
                    'timestamp': turn_ts,
                    'prompt': turn_prompt,
                    **res,
                    'telemetry_summary': turn_agg,
                    'steps_detail': turn_rows,
                }
                turn_entry: dict[str, Any] = {
                    'turn_id': turn_idx,
                    'returncode': res['returncode'],
                    'timed_out': res['timed_out'],
                    'tool_call_count': len(res['tool_calls']),
                    'steps_detail': turn_rows,
                    **turn_agg,
                }
                if turn_idx == 1:
                    first_st = turn_rows[0].get('serverTelemetry') if turn_rows and isinstance(turn_rows[0], dict) else None
                    turn_entry['first_step_input_tokens'] = (
                        first_st.get('input_tokens') if isinstance(first_st, dict) else None
                    )
                per_turn_metrics.append(turn_entry)
                (logs_dir / f'{mode}__{suite.suite_id}__turn{turn_idx}.json').write_text(
                    json.dumps(turn_record, ensure_ascii=False, indent=2),
                    encoding='utf-8',
                )
                if res['returncode'] != 0 or not session_id:
                    raise RuntimeError(f'{provider}/{suite.suite_id} turn {turn_idx} failed (exit {res["returncode"]})')

            suite_wall_s = perf_counter() - suite_t0
            suite_telemetry = summarize_telemetry_steps(all_suite_rows, wall_s=suite_wall_s)
            active_rendered: list[str] = []
            if mode == 'bridge':
                probe_answers, probe_logs, active_rendered = run_bridge_write_probes(
                    server_url,
                    suite,
                    session_id,
                    dict(turn_id=turn_idx, msg_id=f'{session_id}:{turn_idx}', timestamp=turn_ts,
                         user_text=turn_prompt, assistant_text=res['final_text'], tool_outcomes=res['tool_outcomes']),
                    auth_token=auth_token,
                    timeout_s=request_timeout_s,
                )
                final_sync = probe_logs[0]['telemetry']
                for field in ('structurer_ms', 'bridge_compile_ms', 'delta_turns_synced'):
                    suite_telemetry[field] = round(suite_telemetry[field] + final_sync[field], 3)
            else:
                probe_answers, probe_logs = run_standard_write_probes(
                    suite, session_id, server_url=server_url, dsh_home=dsh_home, dsh_bin=dsh_bin,
                    dsh_runtime=dsh_runtime, workspace_dir=active_ws, plugin_path=plugin_path,
                    patch_path=patch_path.with_name(f'{patch_path.stem}__probe.yml'),
                    auth_token=auth_token, timeout_s=turn_timeout_s,
                )

            deliverable_eval = evaluate_workspace_deliverable(
                suite,
                active_ws,
                probe_answers,
                use_chrome=use_chrome,
            )
        finally:
            try:
                if ws_initialized and active_ws.exists():
                    shutil.copytree(active_ws, archive_ws, dirs_exist_ok=True)
            finally:
                if ws_initialized:
                    trash_path(active_ws)
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    out: dict[str, Any] = {
        'mode': mode,
        'provider': provider,
        'suite_id': suite.suite_id,
        'session_id': session_id,
        'workspace_dir': str(archive_ws.resolve()),
        'telemetry_path': str(telemetry_path.resolve()),
        'turns': per_turn_metrics,
        'aggregate': suite_telemetry,
        'quality': {
            'write_probe_acc': deliverable_eval.write_probe_acc,
            'write_probe_by_slice': deliverable_eval.write_probe_by_slice,
            'applied_spec_acc': deliverable_eval.applied_spec_acc,
            'contradiction_rate': deliverable_eval.contradiction_rate,
            'file_exists': deliverable_eval.file_exists,
            'chrome_rendered': deliverable_eval.chrome_rendered,
        },
        'deliverable_eval': deliverable_eval.to_dict(),
        'write_probe_logs': probe_logs,
    }
    if mode == 'bridge':
        out['active_rendered'] = active_rendered
    return out


def _aggregate_slice_scores(suite_results: Sequence[dict[str, Any]]) -> dict[str, float]:
    n = len(suite_results)
    if not n:
        return {}
    return {
        s: round(sum(float(r['quality'].get('write_probe_by_slice', {}).get(s, 0.0)) for r in suite_results) / n, 6)
        for s in DIM1_SLICE_NAMES
    }


def _aggregate_arm_overall(suite_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not suite_results:
        return {}
    n = len(suite_results)
    prefill_tokens = sum(r['aggregate']['prefill_tokens'] for r in suite_results)
    prefill_ms = sum(r['aggregate']['prefill_ms'] for r in suite_results)
    decode_tokens = sum(r['aggregate']['decode_tokens'] for r in suite_results)
    decode_ms = sum(r['aggregate']['decode_ms'] for r in suite_results)
    eot_wash_ms = sum(r['aggregate']['eot_wash_ms'] for r in suite_results)
    structurer_ms = sum(r['aggregate']['structurer_ms'] for r in suite_results)
    bridge_compile_ms = sum(r['aggregate']['bridge_compile_ms'] for r in suite_results)
    wire_request_bytes = sum(r['aggregate']['wire_request_bytes'] for r in suite_results)
    end_to_end_wall_s = sum(r['aggregate']['end_to_end_wall_s'] for r in suite_results)
    interactive_inference_ms = sum(r['aggregate']['interactive_inference_ms'] for r in suite_results)
    llm_steps = sum(r['aggregate']['llm_steps'] for r in suite_results)
    gate_fired_tokens = sum(r['aggregate']['gate_fired_tokens'] for r in suite_results)

    out: dict[str, Any] = {
        'suites_count': n,
        **_cache_totals(prefill_tokens, sum(r['aggregate']['cache_hit_tokens'] for r in suite_results),
                        decode_tokens, sum(r['aggregate']['compaction_steps'] for r in suite_results),
                        sum(r['aggregate']['step_wall_ms_sum'] for r in suite_results), end_to_end_wall_s),
        'llm_steps': llm_steps,
        'prefill_tokens': prefill_tokens,
        'prefill_ms': round(prefill_ms, 3),
        'prefill_tok_per_s': round((prefill_tokens / (prefill_ms / 1000.0)) if prefill_ms > 0 else 0.0, 3),
        'decode_tokens': decode_tokens,
        'decode_ms': round(decode_ms, 3),
        'decode_tok_per_s': round((decode_tokens / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0, 3),
        'eot_wash_ms': round(eot_wash_ms, 3),
        'structurer_ms': round(structurer_ms, 3),
        'bridge_compile_ms': round(bridge_compile_ms, 3),
        'interactive_inference_ms': round(interactive_inference_ms, 3),
        'gate_fired_tokens': gate_fired_tokens,
        'provider_shared_bytes': max(r['aggregate']['provider_shared_bytes'] for r in suite_results),
        'per_factory_slot_bytes': max(r['aggregate']['per_factory_slot_bytes'] for r in suite_results),
        'per_request_state_bytes': max(r['aggregate']['per_request_state_bytes'] for r in suite_results),
        'wire_request_bytes': wire_request_bytes,
        'end_to_end_wall_s': round(end_to_end_wall_s, 4),
        'max_prior_turn_history_chars': max(r['aggregate']['max_prior_turn_history_chars'] for r in suite_results),
        'write_probe_acc': round(sum(r['quality']['write_probe_acc'] for r in suite_results) / n, 6),
        'write_probe_by_slice': _aggregate_slice_scores(suite_results),
    }
    out['applied_spec_acc'] = round(sum(r['quality']['applied_spec_acc'] for r in suite_results) / n, 6)
    contradictions = [r['quality']['contradiction_rate'] for r in suite_results]
    out['contradiction_rate'] = round(sum(contradictions) / n, 6) if None not in contradictions else None
    return out


def _ratio(num: float, den: float) -> float | None:
    return round(num / den, 4) if den > 0 else None


def _compute_comparisons(
    std: dict[str, Any],
    brg: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    long_term_target_90pp = {
        'threshold': 0.90,
        'bridge_write_probe_acc': brg.get('write_probe_acc'),
        'bridge_write_probe_met': (brg['write_probe_acc'] >= 0.90) if brg else False,
        'bridge_applied_spec_acc': brg.get('applied_spec_acc'),
        'bridge_applied_spec_met': (brg['applied_spec_acc'] >= 0.90) if brg and 'applied_spec_acc' in brg else False,
        'standard_write_probe_acc': std.get('write_probe_acc') if std else None,
        'passed': bool(brg and brg['write_probe_acc'] >= 0.90),
    }

    bridge_vs_standard: dict[str, Any] = {}
    deltas: dict[str, Any] = {'long_term_target_90pp': long_term_target_90pp['passed']}

    if std and brg:
        applied_diff = round(brg['applied_spec_acc'] - std['applied_spec_acc'], 6)
        wp_diff = round(brg['write_probe_acc'] - std['write_probe_acc'], 6)
        contra_diff = (round(brg['contradiction_rate'] - std['contradiction_rate'], 6)
                       if None not in (brg['contradiction_rate'], std['contradiction_rate']) else None)
        bridge_vs_standard = {
            'deliverable_quality': {
                'bridge_applied_spec_acc': brg['applied_spec_acc'],
                'standard_applied_spec_acc': std['applied_spec_acc'],
                'applied_spec_acc_diff': applied_diff,
                'bridge_contradiction_rate': brg['contradiction_rate'],
                'standard_contradiction_rate': std['contradiction_rate'],
                'contradiction_rate_diff': contra_diff,
                'bridge_write_probe_acc': brg['write_probe_acc'],
                'standard_write_probe_acc': std['write_probe_acc'],
                'write_probe_acc_diff': wp_diff,
            },
            'profile_prefill': {
                'bridge_prefill_tokens': brg['prefill_tokens'],
                'standard_prefill_tokens': std['prefill_tokens'],
                'prefill_tokens_ratio': _ratio(brg['prefill_tokens'], std['prefill_tokens']),
                'bridge_prefill_ms': brg['prefill_ms'],
                'standard_prefill_ms': std['prefill_ms'],
                'prefill_ms_ratio': _ratio(brg['prefill_ms'], std['prefill_ms']),
                'bridge_prefill_tok_per_s': brg['prefill_tok_per_s'],
                'standard_prefill_tok_per_s': std['prefill_tok_per_s'],
            },
            'dq_decode': {
                'bridge_decode_tokens': brg['decode_tokens'],
                'standard_decode_tokens': std['decode_tokens'],
                'decode_tokens_ratio': _ratio(brg['decode_tokens'], std['decode_tokens']),
                'bridge_decode_ms': brg['decode_ms'],
                'standard_decode_ms': std['decode_ms'],
                'decode_ms_ratio': _ratio(brg['decode_ms'], std['decode_ms']),
                'bridge_decode_tok_per_s': brg['decode_tok_per_s'],
                'standard_decode_tok_per_s': std['decode_tok_per_s'],
            },
            'wall_and_wire': {
                'bridge_wire_request_bytes': brg['wire_request_bytes'],
                'standard_wire_request_bytes': std['wire_request_bytes'],
                'wire_request_bytes_ratio': _ratio(brg['wire_request_bytes'], std['wire_request_bytes']),
                'bridge_end_to_end_wall_s': brg['end_to_end_wall_s'],
                'standard_end_to_end_wall_s': std['end_to_end_wall_s'],
                'end_to_end_wall_ratio': _ratio(brg['end_to_end_wall_s'], std['end_to_end_wall_s']),
                'bridge_structurer_ms': brg['structurer_ms'],
                'bridge_compile_ms': brg['bridge_compile_ms'],
                'bridge_eot_wash_ms': brg['eot_wash_ms'],
                'bridge_max_prior_turn_history_chars': brg['max_prior_turn_history_chars'],
            },
        }
        deltas.update({
            'bridge_vs_standard_diff': applied_diff,
            'meets_standard_minus_5pp': applied_diff >= -0.05,
            'write_probe_acc_diff': wp_diff,
            'contradiction_rate_diff': contra_diff,
            'prefill_tokens_ratio_bridge_over_standard': _ratio(brg['prefill_tokens'], std['prefill_tokens']),
            'prefill_ms_ratio_bridge_over_standard': _ratio(brg['prefill_ms'], std['prefill_ms']),
            'decode_tokens_ratio_bridge_over_standard': _ratio(brg['decode_tokens'], std['decode_tokens']),
            'decode_ms_ratio_bridge_over_standard': _ratio(brg['decode_ms'], std['decode_ms']),
            'wire_request_bytes_ratio_bridge_over_standard': _ratio(brg['wire_request_bytes'], std['wire_request_bytes']),
            'end_to_end_wall_ratio_bridge_over_standard': _ratio(brg['end_to_end_wall_s'], std['end_to_end_wall_s']),
        })

    return long_term_target_90pp, bridge_vs_standard, deltas


def run_benchmark(
    *,
    server_url: str,
    out_dir: Path,
    dsh_runtime: Path = DEFAULT_DSH_RUNTIME,
    suites_selector: str = 'all',
    modes: Sequence[str] = ('standard', 'bridge'),
    plugin_path: Path = DEFAULT_PLUGIN_ENTRY,
    auth_token: str = '',
    gauge_threshold: float = 0.90,
    turn_timeout_s: int = 300,
    request_timeout_s: float = 180.0,
    max_tokens: int = 4096,
    use_chrome: bool = True,
    grade_quality: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Run the tool-enabled gauge, dual-arm suites and optional calibrated blind grading."""
    validate_all_tasks_dim2_clean()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suites = get_suites(suites_selector)

    health = http_get_json(f'{server_url.rstrip("/")}/health', auth_token=auth_token, timeout_s=min(30.0, request_timeout_s))

    gauge_result, gauge_calls = run_gauge_check(
        server_url,
        auth_token=auth_token,
        threshold=gauge_threshold,
        use_chrome=use_chrome,
        max_tokens=max_tokens,
        timeout_s=request_timeout_s,
    )
    (out_dir / 'gauge_report.json').write_text(
        json.dumps({'result': gauge_result.to_dict(), 'calls': gauge_calls}, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

    summary_path = out_dir / 'comparison_summary.json'
    suites_out: dict[str, dict[str, Any]] = {}
    summary: dict[str, Any] = {
        'schema_version': 'rpmb-dsh-v2',
        'created_at': datetime.now(timezone.utc).isoformat(),
        'server_url': server_url,
        'server_health': health,
        'gauge_passed': gauge_result.passed,
        'gauge_report': gauge_result.to_dict(),
        'suites': suites_out,
        'overall': {},
        'long_term_target_90pp': {'threshold': 0.90, 'passed': False},
        'bridge_vs_standard': {},
        'deltas': {},
    }
    if not gauge_result.passed:
        summary['error_code'] = 'GAUGE_BELOW_90_PERCENT'
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        return 2, summary

    for suite in suites:
        suites_out[suite.suite_id] = {
            mode: run_suite_arm(
                suite=suite,
                mode=mode,
                server_url=server_url,
                out_dir=out_dir,
                dsh_runtime=dsh_runtime,
                plugin_path=plugin_path,
                auth_token=auth_token,
                turn_timeout_s=turn_timeout_s,
                request_timeout_s=request_timeout_s,
                max_tokens=max_tokens,
                use_chrome=use_chrome,
            )
            for mode in modes
        }
        overall = {mode: _aggregate_arm_overall([arms[mode] for arms in suites_out.values()]) for mode in modes}
        long_term_90, bridge_vs_standard, deltas = _compute_comparisons(
            overall.get('standard', {}), overall.get('bridge', {}),
        )
        summary.update(overall=overall, long_term_target_90pp=long_term_90,
                       bridge_vs_standard=bridge_vs_standard, deltas=deltas)
        payload = json.dumps(summary, ensure_ascii=False, indent=2)
        (out_dir / f'suite__{suite.suite_id}__summary.json').write_text(payload, encoding='utf-8')
        summary_path.write_text(payload, encoding='utf-8')

    if grade_quality:
        grading = blind_judge.grade_blind_three_votes(blind_judge.dsh_summary_judge_items(summary_path), out_dir)
        summary['quality_grading'] = grading
        if not grading['calibration_passed']:
            summary['error_code'] = grading['error_code']
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        if not grading['calibration_passed']:
            return 3, summary
    return 0, summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Rolling Parametric Memory Bridge v2.0 DeepSeek Harness dual-mode benchmark runner')
    parser.add_argument('--server-url', required=True, help='Base URL of colab_server.py (e.g. http://127.0.0.1:8000)')
    parser.add_argument('--out-dir', required=True, help='Output directory for workspaces, telemetry, and summary JSON')
    parser.add_argument('--auth-token', default=os.environ.get('DSH_BRIDGE_TOKEN', ''), help='Bearer token for server auth')
    parser.add_argument('--dsh-runtime', default=str(DEFAULT_DSH_RUNTIME), help='Path to dsh-runtime directory')
    parser.add_argument('--suites', default='all', help='all or comma-separated suite IDs')
    parser.add_argument('--modes', default='standard,bridge', help='Comma-separated modes: standard,bridge')
    parser.add_argument('--plugin-path', default=str(DEFAULT_PLUGIN_ENTRY), help='Path to dsh_plugin/index.mjs')
    parser.add_argument('--gauge-threshold', type=float, default=0.90, help='Minimum gauge reachability score')
    parser.add_argument('--turn-timeout', type=int, default=900, help='Per-turn dsh subprocess timeout in seconds')
    parser.add_argument('--request-timeout', type=float, default=720.0, help='Per-HTTP request timeout in seconds')
    parser.add_argument('--max-tokens', type=int, default=8192, help='Max tokens per assistant step')
    parser.add_argument('--grade-quality', action='store_true', help='Blind-grade write probes and HTML with three calibrated votes')
    parser.add_argument('--skip-chrome', action='store_true', help='Skip Headless Chrome --dump-dom check')
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    modes = tuple(part.strip() for part in args.modes.split(',') if part.strip())
    unknown_modes = [m for m in modes if m not in MODE_TO_PROVIDER]
    if unknown_modes or not modes:
        print(f'Invalid --modes {args.modes!r}; expected subset of {tuple(MODE_TO_PROVIDER)}', file=sys.stderr)
        return 1
    try:
        code, summary = run_benchmark(
            server_url=args.server_url,
            out_dir=Path(args.out_dir),
            dsh_runtime=Path(args.dsh_runtime),
            suites_selector=args.suites,
            modes=modes,
            plugin_path=Path(args.plugin_path),
            auth_token=args.auth_token,
            gauge_threshold=args.gauge_threshold,
            turn_timeout_s=args.turn_timeout,
            request_timeout_s=args.request_timeout,
            max_tokens=args.max_tokens,
            use_chrome=not args.skip_chrome,
            grade_quality=args.grade_quality,
        )
    except Exception as exc:
        message = str(exc).replace(args.auth_token, '[redacted]') if args.auth_token else str(exc)
        print(f'[benchmark_runner] ERROR: {message}', file=sys.stderr)
        return 1

    if code == 2:
        g = summary['gauge_report']
        print(
            f"[benchmark_runner] BLOCKED (GAUGE_BELOW_90_PERCENT): score={g['score']:.4f} "
            f"({g['checkpoint_hits']}/{g['checkpoint_total']} checkpoints, {g['passed_items']}/{g['total_items']} items)",
            file=sys.stderr,
        )
    elif code == 3:
        print('[benchmark_runner] BLOCKED (JUDGE_CALIBRATION_FAILED)', file=sys.stderr)
    else:
        print(json.dumps({
            'status': 'ok',
            'summary_path': str(Path(args.out_dir) / 'comparison_summary.json'),
            'overall': summary['overall'],
            'long_term_target_90pp': summary['long_term_target_90pp'],
            'bridge_vs_standard': summary['bridge_vs_standard'],
            'deltas': summary['deltas'],
        }, ensure_ascii=False))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
