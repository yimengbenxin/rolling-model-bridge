"""Client-side cost accounting and loopback proxy for the offline monitor."""

from __future__ import annotations

import argparse
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
import urllib.error
from urllib.parse import parse_qs, urlsplit
import urllib.request

from .monitor_ui import PRESET_PRICING, compute_cost_comparison, render_monitor_html


def _resolve_query_pricing(qs: dict[str, list[str]], default_preset: str) -> dict[str, float]:
    preset = qs.get('preset', [default_preset])[0]
    if preset == 'custom':
        return {
            'input_per_m': max(0.0, float(qs.get('in_rate', ['1.0'])[0])),
            'cached_input_per_m': max(0.0, float(qs.get('cache_rate', ['0.2'])[0])),
            'output_per_m': max(0.0, float(qs.get('out_rate', ['3.0'])[0])),
        }
    return PRESET_PRICING.get(preset, PRESET_PRICING[default_preset])


def create_monitor_workbench_server(server_url: str, *, auth_token: str = '', host: str = '127.0.0.1',
                                    port: int = 18888, default_preset: str = 'qwen-27b') -> ThreadingHTTPServer:
    html = render_monitor_html(default_server_url='', default_preset=default_preset).encode('utf-8')
    parsed = urlsplit(server_url)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname:
        raise ValueError('server_url must be an HTTP(S) URL')
    opener = urllib.request.build_opener(*([urllib.request.ProxyHandler({})]
                                         if parsed.hostname in ('127.0.0.1', 'localhost') else []))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def send(self, status, body):
            raw = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'text/html; charset=utf-8' if isinstance(body, bytes)
                             else 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def upstream(self, route, payload=None):
            data = json.dumps(payload, ensure_ascii=False).encode('utf-8') if payload is not None else None
            headers = {'Content-Type': 'application/json'}
            if auth_token:
                headers['Authorization'] = f'Bearer {auth_token}'
            req = urllib.request.Request(server_url.rstrip('/') + route, data=data, headers=headers)
            with opener.open(req, timeout=600) as response:
                result = json.loads(response.read())
            if not isinstance(result, dict) or result.get('type') == 'error':
                raise ValueError('Upstream did not return a successful JSON object')
            return result

        def handle_api(self, payload=None):
            parsed_path = urlsplit(self.path)
            path, query = parsed_path.path, ('?' + parsed_path.query if parsed_path.query else '')
            try:
                if self.command == 'GET' and path == '/':
                    self.send(200, html)
                    return
                if self.command == 'GET' and path in ('/api/state', '/api/telemetry', '/api/models'):
                    route = ('/v1/monitor/state' if path == '/api/state'
                             else '/v1/models' if path == '/api/models' else '/v1/telemetry')
                    pricing = _resolve_query_pricing(parse_qs(parsed_path.query), default_preset) if path == '/api/telemetry' else None
                    data = self.upstream(route + query)
                    if path == '/api/telemetry' and pricing is not None:
                        data['cost_comparison'] = compute_cost_comparison(data.get('steps', []), pricing)
                elif self.command == 'POST' and path == '/api/models/select':
                    data = self.upstream('/v1/models/select', payload)
                elif self.command == 'POST' and path in ('/api/ingest', '/api/probe'):
                    data = self.upstream('/v1/bridge/' + path.rsplit('/', 1)[-1], payload)
                elif self.command == 'POST' and path == '/api/ab_compare':
                    cmp_req = {k: payload[k] for k in (
                        'session_id', 'prompt', 'system', 'enable_raw_notebook',
                        'max_tokens', 'include_zero_base', 'model_id',
                    ) if k in payload}
                    res = self.upstream('/v1/bridge/native_compare', cmp_req)
                    data = dict(res, base=res.get('zero_base') or res.get('native_kv'))
                else:
                    self.send(404, dict(ok=False, code='NOT_FOUND', message='Unknown workbench endpoint'))
                    return
            except (urllib.error.URLError, OSError, HTTPException, ValueError, TypeError) as exc:
                if isinstance(exc, urllib.error.HTTPError):
                    exc.close()
                self.send(502, dict(ok=False, code='UPSTREAM_ERROR', message=str(exc)))
                return
            self.send(200, data)

        def do_GET(self):
            self.handle_api()

        def do_POST(self):
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if length <= 0:
                    raise ValueError('Request body must be a JSON object')
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError('Request body must be a JSON object')
            except (ValueError, UnicodeDecodeError) as exc:
                self.send(400, dict(ok=False, code='INVALID_JSON', message=str(exc)))
                return
            self.handle_api(payload)

    return ThreadingHTTPServer((host, port), Handler)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server-url', default='')
    parser.add_argument('--auth-token', default='')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18888)
    parser.add_argument('--preset', choices=PRESET_PRICING, default='qwen-27b')
    parser.add_argument('--export-html', type=Path)
    args = parser.parse_args(argv)
    if args.export_html is not None:
        args.export_html.write_text(render_monitor_html(default_server_url='', default_preset=args.preset), encoding='utf-8')
        return 0
    if not args.server_url:
        parser.error('--server-url is required unless --export-html is used')
    server = create_monitor_workbench_server(args.server_url, auth_token=args.auth_token, host=args.host,
                                             port=args.port, default_preset=args.preset)
    print(f'[live-monitor] http://{args.host}:{server.server_port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
