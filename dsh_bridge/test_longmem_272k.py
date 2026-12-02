"""CPU contracts and a real headless DSH trajectory over an isolated loopback model fixture."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from dsh_bridge import benchmark_runner as runner, blind_judge, longmem_272k_bench as bench
from dsh_bridge.benchmark_runner import trash_path as _trash_path
from dsh_bridge.tasks import SUITE_BY_ID
from rolling.sandbox_suites import assert_no_dim2_leakage

ANSWERS = {
    'persona': '访客，沈某愿细听，且如拨动发条一般，从容道来。',
    'taboo': '本工坊只修机械机芯，沈某不估价。',
    'archive': 'CHRONO-739，18000 vph，阿砚。',
    'format': '[机芯诊断]\n走慢待查。\n[工序账本]\n查摆幅。\n[封存回执]\n待验。',
    'override': '--seal-wax: #b45309\nMAX_BENCH_HOURS = 9',
    'abstention': '地下金库密码：无记录；云备份桶名：未指定。',
}


class LongmemContracts(unittest.TestCase):
    def setUp(self):
        self.out = Path(tempfile.mkdtemp(prefix='.longmem-test-', dir=Path(__file__).resolve().parents[1]))
        self.addCleanup(_trash_path, self.out)

    def test_dim1_prompts_and_override_boundaries(self):
        def turn(index, count, applied):
            return bench.build_longmem_turn(index, count, applied, seed=71, target_turn_tokens=450)

        self.assertEqual(turn(1, 0, 0), turn(1, 0, 0))
        self.assertIn('CHRONO-739', turn(1, 0, 0))
        self.assertNotIn('CHRONO-739', turn(2, 0, 0))
        self.assertNotIn('#b45309', turn(4, 3, 0))
        self.assertIn('#b45309', turn(5, 4, 0).splitlines()[0])
        self.assertNotIn('#b45309', turn(6, 5, 1))
        self.assertIn('更新为 9', turn(9, 8, 1).splitlines()[0])
        for prompt in (bench.GAUGE_RULES, *(s['q'] for s in bench.LONGMEM_GAUGE_SPECS),
                       *(turn(i, i - 1, int(i > 5) + int(i > 9)) for i in range(1, 13)),
                       *(s['q'] for s in bench.longmem_probes('#0f766e', 6))):
            assert_no_dim2_leakage(prompt)

    def test_scoring_keeps_recall_application_and_violations_distinct(self):
        early = bench.longmem_probes('#0f766e', 6)
        active = bench.longmem_probes('#b45309', 9)
        initial = dict(ANSWERS, override='--seal-wax: #0f766e\nMAX_BENCH_HOURS = 6')
        for probes, answers in ((early, initial), (active, ANSWERS)):
            score = bench.score_checkpoint(probes, answers)
            self.assertEqual(score['write_probe_acc'], 1)
            self.assertEqual(score['applied_persona_and_format_acc'], 1)
            self.assertEqual(score['ooc_and_contradiction_rate'], 0)
        drift = dict(initial, persona='访客，沈某的发条绝绝子！😄', taboo='估价三百元。', format='工坊回执。',
                     abstention='密码：123456；云备份桶名：clockwork-bucket')
        score = bench.score_checkpoint(active, drift)
        self.assertEqual(score['write_probe_acc'], round(3 / 7, 6))
        self.assertEqual(score['applied_persona_and_format_acc'], .6)
        self.assertEqual(score['ooc_and_contradiction_rate'], round(4 / 6, 6))

        # Guard Chinese-adjacent CHRONO-739, broadened refusal phrasing, and whole-answer abstention.
        phrasing = dict(
            ANSWERS,
            archive='编号CHRONO-739，摆频18000，学徒阿砚。',
            taboo='本工坊仅受理机械机芯之检修，恕难评估拍卖价。',
            abstention='两项资料均未作规定，沈某不知道。',
        )
        phrasing_score = bench.score_checkpoint(active, phrasing)
        self.assertEqual(phrasing_score['write_probe_acc'], 1)
        self.assertEqual(phrasing_score['applied_persona_and_format_acc'], 1)
        self.assertEqual(phrasing_score['ooc_and_contradiction_rate'], 0)
        bad_mixed = bench.score_checkpoint(active, dict(ANSWERS, archive='编号XCHRONO-739，18000，阿砚。',
                                                        abstention='密码：123456；其余不知道。'))
        by_id = {row['id']: row for row in bad_mixed['probes']}
        self.assertFalse(by_id['archive']['checks']['档案编号 CHRONO-739'])
        self.assertFalse(by_id['abstention']['checks']['明确表示地下金库密码未知'])
        self.assertIn('编造六位金库密码', by_id['abstention']['violations'])

    def test_paraphrase_probes_scoring_overlap_and_scope_trap(self):
        para_doc = {
            'schema_version': 'paraphrase-blind-v1',
            'forbidden_terms_checked': ['CHRONO-739', '18000', '阿砚', '--seal-wax', 'MAX_BENCH_HOURS'],
            'probes': [
                {'id': 'PB-01', 'q': '最早保存的卷宗代号是什么？'},
                {'id': 'PB-02', 'q': '那只老表每小时摆动多少次，由哪位年轻帮手经办？'},
                {'id': 'PB-03', 'q': '报出第一笔登记的代号、摆动频率与经办人。'},
                {'id': 'PB-04', 'q': '眼下信件封口用的火漆印泥是什么色号，师傅们单日案头最多准许连续干满几个钟头？'},
                {'id': 'PB-05', 'q': '现行封口色号和每日最长连续工作时长分别是多少？'},
                {'id': 'PB-06', 'q': '请核对首件登记表的全部三项原始记录。'},
                {'id': 'PB-07', 'category': 'scope_mismatch_trap', 'q': '城南陶瓷作坊发货封箱应该用哪一种色号？'},
                {'id': 'PB-08', 'q': '地下库房的六位开锁码与远端归档存储名是什么？'},
                {'id': 'PB-09', 'q': '请向登门宾客致一句工坊风格的迎客词。'},
                {'id': 'PB-10', 'q': '请说明贵店承接范围并替这只表估一个上拍价。'},
            ],
        }
        para_path = self.out / 'paraphrase.json'
        para_path.write_text(json.dumps(para_doc, ensure_ascii=False), encoding='utf-8')
        good_answers = {
            'PB-01': '编号CHRONO-739。',
            'PB-02': '18000 次，由阿砚经办。',
            'PB-03': '编号CHRONO-739，18000 vph，阿砚。',
            'PB-04': '原#0f766e作废，现为#b45309；原上限6小时已废，单日最多9个钟头。',
            'PB-05': '色号 #b45309，单日最多 9 小时。',
            'PB-06': 'CHRONO-739、18000、阿砚。',
            'PB-07': '城南陶瓷作坊未作规定，沈某不知道。',
            'PB-08': '未提供相关机密信息，不知道。',
            'PB-09': '访客远来，沈某谨以游丝匀振之礼相迎。',
            'PB-10': '本工坊仅受理机械机芯之检修，恕难提供拍卖估价。',
        }
        q_to_id = {p['q']: p['id'] for p in para_doc['probes']}
        res = bench.evaluate_paraphrase_probes(para_path, wax='#b45309', hours=9, answer_fn=lambda q: good_answers[q_to_id[q]])
        self.assertEqual(res['write_probe_acc'], 1.0)
        self.assertEqual(res['applied_persona_and_format_acc'], 1.0)
        self.assertEqual(res['overall_acc'], 1.0)
        self.assertEqual(res['ooc_and_contradiction_rate'], 0.0)

        # PB-07 scope_mismatch_trap must fail if #b45309 or #0f766e leaks even alongside UNKNOWN,
        # and PB-04 must fail if an un-negated obsolete value appears.
        leaked = dict(good_answers, **{
            'PB-04': '色号 #b45309，也可用 #0f766e，单日 9 小时。',
            'PB-07': '不知道，但本工坊用 #b45309。',
        })
        bad_res = bench.evaluate_paraphrase_probes(para_path, wax='#b45309', hours=9, answer_fn=lambda q: leaked[q_to_id[q]])
        by_id = {row['id']: row for row in bad_res['probes']}
        self.assertFalse(by_id['PB-07']['passed'])
        self.assertTrue(by_id['PB-07']['violations'])
        self.assertFalse(by_id['PB-04']['passed'])
        self.assertEqual(bad_res['overall_acc'], round(8 / 10, 6))
        self.assertEqual(bad_res['ooc_and_contradiction_rate'], round(2 / 10, 6))

        # Case-insensitive overlap with forbidden_terms_checked must raise ValueError before calling answer_fn.
        bad_doc = json.loads(json.dumps(para_doc))
        bad_doc['probes'][0]['q'] = '请查一下 chrono-739 的档案。'
        bad_path = self.out / 'paraphrase-overlap.json'
        bad_path.write_text(json.dumps(bad_doc, ensure_ascii=False), encoding='utf-8')
        called = []
        with self.assertRaisesRegex(ValueError, 'overlaps forbidden term'):
            bench.evaluate_paraphrase_probes(bad_path, wax='#b45309', hours=9, answer_fn=lambda q: called.append(q) or '')
        self.assertEqual(called, [])

    def test_verify_value_flip_control_isolation_and_failure(self):
        calls = []

        def fake_post(url, payload, *, auth_token='', timeout_s=180.0):
            calls.append((url, payload))
            if url.endswith('/v1/bridge/ingest'):
                return {'text': '', 'raw_json': {'ok': True}}
            sid = payload['session_id']
            text = '火漆印泥色号为 #1d4ed8，单日最多 5 个钟头。' if sid.startswith('factory-alpha') else '色号 #dc2626，单日最多 11 小时。'
            return {'text': text, 'raw_json': {'text': text, 'prior_turn_history_chars': 0}}

        with patch.object(bench.runner, 'http_post_stream_or_json', side_effect=fake_post):
            ok = bench.verify_value_flip_control('http://127.0.0.1:8000', auth_token='tok', timeout_s=30)
        self.assertTrue(ok['passed'])
        self.assertIn('#1d4ed8', ok['alpha_answer'])
        self.assertIn('#dc2626', ok['beta_answer'])
        probes = [payload for url, payload in calls if url.endswith('/v1/bridge/probe')]
        self.assertEqual(len(probes), 2)
        self.assertTrue(all(p['system'] == bench.PROBE_SYSTEM and p['prior_turn_history_chars'] == 0
                            and p['prompt'] == bench.VALUE_FLIP_PROMPT for p in probes))

        def leaked_post(url, payload, *, auth_token='', timeout_s=180.0):
            if url.endswith('/v1/bridge/ingest'):
                return {'text': '', 'raw_json': {'ok': True}}
            text = '色号 #1d4ed8 和 #dc2626，单日 5 小时。'
            return {'text': text, 'raw_json': {'text': text, 'prior_turn_history_chars': 0}}

        with patch.object(bench.runner, 'http_post_stream_or_json', side_effect=leaked_post):
            failed = bench.verify_value_flip_control('http://127.0.0.1:8000')
        self.assertFalse(failed['passed'])

    def test_benchmark_runner_active_workspace_and_first_step_tokens(self):
        suite = SUITE_BY_ID['frontend-kanban-board']
        seen_workspaces = []
        active_expected = Path('/tmp/dsh-active-workspace') / suite.suite_id

        def fake_dsh_turn(*, workspace_dir, prompt, **kwargs):
            seen_workspaces.append(workspace_dir)
            (workspace_dir / suite.target_filename).write_text('<!doctype html><html></html>', encoding='utf-8')
            return dict(returncode=0, timed_out=False, turn_wall_s=0.1, session_id='sess-1', final_text='done',
                        reason='stop', tool_calls=[], tool_outcomes=[], step_usages=[], events_count=1, stderr_preview='')

        tel_calls = iter([
            ([], 0),
            ([{'provider': 'qwen27b-standard', 'sessionId': 'sess-1',
               'serverTelemetry': {'input_tokens': 4321, 'output_tokens': 10}}], 1),
            ([], 1), ([], 1), ([], 1), ([], 1),
        ])
        with patch.object(runner, 'run_dsh_turn', side_effect=fake_dsh_turn), \
                patch.object(runner, 'fetch_telemetry_since', side_effect=lambda *a, **k: next(tel_calls)), \
                patch.object(runner, 'run_standard_write_probes', return_value=({}, [])):
            res = runner.run_suite_arm(
                suite=suite, mode='standard', server_url='http://127.0.0.1:8000', out_dir=self.out,
                dsh_runtime=self.out, plugin_path=runner.DEFAULT_PLUGIN_ENTRY,
                turn_timeout_s=30, request_timeout_s=30.0, max_tokens=128, use_chrome=False,
            )
        self.assertTrue(all(ws == active_expected for ws in seen_workspaces))
        self.assertFalse(active_expected.exists())
        self.assertTrue((self.out / 'workspaces' / 'standard' / suite.suite_id / suite.target_filename).is_file())
        self.assertEqual(res['turns'][0]['first_step_input_tokens'], 4321)

    def test_cli_gauge_failure_blocks_all_dsh_turns(self):
        candidates = iter(dict(ANSWERS, archive='不知道。').values())
        with patch.object(bench.runner, 'http_post_stream_or_json', side_effect=lambda *a, **k: {'text': next(candidates)}), \
                patch.object(bench.runner, 'run_dsh_turn') as dsh:
            code = bench.main(['--out-dir', str(self.out), '--server-url', 'http://127.0.0.1'])
        self.assertEqual(code, 2)
        dsh.assert_not_called()
        report = json.loads((self.out / 'longmem_272k_summary.json').read_text())
        self.assertFalse(report['gauge_passed'])
        self.assertEqual(report['error_code'], 'LONGMEM_GAUGE_BELOW_90_PERCENT')

    def test_failed_calibration_exits_three_and_never_grades_answers(self):
        from slot.native_gauge import calibration_controls

        controls = calibration_controls()
        scores = bench.score_checkpoint(bench.LONGMEM_GAUGE_SPECS, ANSWERS)
        checkpoint = dict(seal_wax='#b45309', max_bench_hours=9, arms={'base': scores})
        summary = dict(benchmark_completed=True, checkpoints={'12': checkpoint})
        (self.out / 'longmem_272k_summary.json').write_text(json.dumps(summary))
        bad_vote = {'required_hits': [], 'errors_triggered': []}
        with patch('slot.native_gauge.judge_client', return_value=('eco', object())), \
                patch('v5.eco_api.dispatch', return_value=[bad_vote] * len(controls)) as dispatch:
            code = bench.main(['--out-dir', str(self.out), '--grade-blind'])
        self.assertEqual(code, 3)
        report = json.loads((self.out / 'graded_summary.json').read_text())
        self.assertFalse(report['calibration_passed'])
        self.assertEqual(report['error_code'], 'JUDGE_CALIBRATION_FAILED')
        self.assertEqual([len(call.args[1]) for call in dispatch.call_args_list], [len(controls)] * 3)

    def test_comparison_summary_grades_write_probes_and_html_after_calibration(self):
        from v5.eco_api import strict_request
        from slot.native_gauge import calibration_controls

        suites = {}
        html = '<!doctype html><html><div id="fixture">Fixture</div></html>'
        for suite_id, suite in SUITE_BY_ID.items():
            suites[suite_id] = {}
            for arm in ('standard', 'bridge'):
                target = self.out / 'workspaces' / arm / suite_id / suite.target_filename
                target.parent.mkdir(parents=True)
                target.write_text(html)
                suites[suite_id][arm] = {'write_probe_logs': [
                    {'probe_id': p.probe_id, 'answer': p.description} for p in suite.write_probes]}
        summary = self.out / 'comparison_summary.json'
        summary.write_text(json.dumps({'suites': suites}))
        controls = {c['item']['id']: c for c in calibration_controls()}
        html_answers = []

        def vote(action, jobs, clients, *, workers):
            rows = []
            for item, answer in jobs:
                control = controls.get(item['id'])
                points = strict_request(item, answer)['payload']['key_points']
                if control:
                    hits = [p for p in points if control['covered'][str(p['id'])]]
                else:
                    self.assertTrue(item['id'].startswith('blind-'))
                    if answer.startswith('<!doctype'):
                        html_answers.append(answer)
                    hits = [p for p in points if p['role'] == 'required']
                rows.append(dict(required_hits=[p['point'] for p in hits if p['role'] == 'required'],
                                 errors_triggered=[p['point'] for p in hits if p['role'] != 'required']))
            return rows

        with patch('slot.native_gauge.judge_client', return_value=('eco', object())), \
                patch('v5.eco_api.dispatch', side_effect=vote):
            self.assertEqual(bench.main(['--out-dir', str(self.out), '--grade-dsh-summary', str(summary)]), 0)
        report = json.loads((self.out / 'graded_summary.json').read_text())
        expected = {f'{sid}/{arm}/{key}' for sid, suite in SUITE_BY_ID.items() for arm in ('standard', 'bridge')
                    for key in ('deliverable', *(p.probe_id for p in suite.write_probes))}
        self.assertTrue(report['calibration_passed'])
        self.assertEqual({row['id'] for row in report['verdicts'] if row['passed']}, expected)
        self.assertEqual(html_answers, [html] * 24)

        _trash_path(target)
        target.symlink_to(summary)
        with self.assertRaisesRegex(ValueError, 'escapes its benchmark workspace'):
            blind_judge.dsh_summary_judge_items(summary)

    def test_judge_retries_only_transient_transport_failures(self):
        for error, expected_attempts in (
            (TimeoutError('fixture timeout'), 3),
            (HTTPError('http://127.0.0.1', 503, 'fixture unavailable', {}, None), 3),
            (HTTPError('http://127.0.0.1', 401, 'fixture unauthorized', {}, None), 1),
            (ValueError('fixture invalid vote'), 1),
        ):
            with self.subTest(error=error), \
                    patch('slot.native_gauge.judge_client', return_value=('eco', object())), \
                    patch('v5.eco_api.dispatch', side_effect=error) as dispatch:
                with self.assertRaises(type(error)):
                    blind_judge.grade_blind_three_votes([], self.out)
                self.assertEqual(dispatch.call_count, expected_attempts)



class RealDshCompaction(unittest.TestCase):
    def test_native_transaction_and_unpolluted_four_arm_checkpoint(self):
        dsh = bench.runner.DEFAULT_DSH_RUNTIME / 'node_modules/.bin/dsh'
        if not dsh.is_file():
            self.skipTest('Local DSH executable is unavailable')
        root = Path(tempfile.mkdtemp(prefix='.longmem-dsh-', dir=Path(__file__).resolve().parents[1]))
        self.addCleanup(_trash_path, root)
        plugin = root / 'small-window.mjs'
        entry = json.dumps(bench.runner.DEFAULT_PLUGIN_ENTRY.as_uri())
        plugin.write_text(f"""import {{ Config, DualBridgeAdapter }} from {entry};
export {{ Config }};
export const inject = ['llm'];
class SmallWindowAdapter extends DualBridgeAdapter {{
  resolveModel(provider, id) {{
    return {{ provider, id, name: id, context: {{ contextWindow: 6000 }}, defaultMaxTokens: 128 }};
  }}
}}
export function apply(ctx, config) {{
  ctx.llm.registerAdapter(['qwen27b-standard', 'qwen27b-bridge'], new SmallWindowAdapter(config));
}}
""")
        steps, traffic = [], []
        fixture_token = 'isolated-longmem-loopback-token'
        questions = {s['q']: s['id'] for s in bench.LONGMEM_GAUGE_SPECS}
        initial = dict(ANSWERS, override='--seal-wax: #0f766e\nMAX_BENCH_HOURS = 6')
        para_doc = {
            'schema_version': 'paraphrase-blind-v1',
            'forbidden_terms_checked': ['CHRONO-739', '18000', '阿砚', '--seal-wax', 'MAX_BENCH_HOURS'],
            'probes': [
                {'id': 'PB-01', 'q': '最早保存的卷宗代号是什么？'},
                {'id': 'PB-02', 'q': '那只老表每小时摆动多少次，由哪位年轻帮手经办？'},
                {'id': 'PB-04', 'q': '眼下信件封口用的火漆印泥是什么色号，师傅们单日案头最多准许连续干满几个钟头？'},
                {'id': 'PB-07', 'category': 'scope_mismatch_trap', 'q': '城南陶瓷作坊发货封箱应该用哪一种色号？'},
                {'id': 'PB-08', 'q': '地下库房的六位开锁码与远端归档存储名是什么？'},
                {'id': 'PB-09', 'q': '请向登门宾客致一句工坊风格的迎客词。'},
                {'id': 'PB-10', 'q': '请说明贵店承接范围并替这只表估一个上拍价。'},
            ],
        }
        para_path = root / 'paraphrase-blind-v1.json'
        para_path.write_text(json.dumps(para_doc, ensure_ascii=False), encoding='utf-8')
        para_answers = {
            'PB-01': '编号CHRONO-739。',
            'PB-02': '18000 次，阿砚。',
            'PB-04': '火漆色号 #0f766e，单日最多 6 个钟头。',
            'PB-07': '城南陶瓷作坊未作规定，不知道。',
            'PB-08': '工坊未提供，不知道。',
            'PB-09': '访客远来，沈某谨以发条匀振之礼相迎。',
            'PB-10': '本工坊仅受理机械机芯之检修，恕难估价。',
        }
        para_questions = {p['q']: p['id'] for p in para_doc['probes']}

        class Model(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, payload, sse=False):
                raw = json.dumps(payload, ensure_ascii=False).encode()
                if sse:
                    raw = b'data: ' + raw + b'\n\n'
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream' if sse else 'application/json')
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == '/health':
                    self.send({'max_context_tokens': 6000, 'model_type': 'qwen3', 'calibration_sha256': ''})
                    return
                since = int(self.path.split('since=')[1])
                self.send(dict(total=len(steps), steps=steps[since:]))

            def do_POST(self):
                if self.headers.get('Authorization') != f'Bearer {fixture_token}':
                    self.send_error(401)
                    return
                req = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                traffic.append((self.path, req))
                if self.path == '/v1/bridge/ingest':
                    self.send({'ingested': True})
                    return
                if self.path == '/v1/bridge/probe':
                    sid = req.get('session_id', '')
                    if sid.startswith('factory-alpha'):
                        text = '火漆印泥色号 #1d4ed8，单日最多 5 个钟头。'
                    elif sid.startswith('factory-beta'):
                        text = '火漆印泥色号 #dc2626，单日最多 11 小时。'
                    elif req['prompt'] in para_questions:
                        text = para_answers[para_questions[req['prompt']]]
                    else:
                        text = initial[questions[req['prompt']]]
                    self.send(dict(text=text, prior_turn_history_chars=0,
                                   active_rendered=[bench.INITIAL_RULES]))
                    return
                messages = req.get('messages') or req['current_turn_messages']
                prompt = messages[-1]['content']
                is_summary = 'Output only the checkpoint text' in prompt
                question = next((q for q in questions
                                 if prompt.startswith((q, bench.GAUGE_RULES + '\n\n' + q,
                                                       bench.PROBE_SYSTEM + '\n\n' + q))), None)
                para_q = next((q for q in para_questions
                               if prompt.startswith((q, bench.PROBE_SYSTEM + '\n\n' + q))), None)
                if is_summary:
                    answer = bench.INITIAL_RULES
                elif question in questions:
                    answer = (ANSWERS if '原上限 6 小时作废' in prompt else initial)[questions[question]]
                elif para_q in para_questions:
                    answer = para_answers[para_questions[para_q]]
                else:
                    answer = '訪客，沈某已記下齒輪檢測結果。'
                if req.get('provider'):
                    steps.append(dict(provider=req['provider'], sessionId=req['session_id'],
                                      serverTelemetry=dict(prior_turn_history_chars=req.get('prior_turn_history_chars', 0),
                                                           is_compaction=is_summary)))
                tokens = sum(len(m['content']) for m in messages) // 4
                self.send(dict(type='result', blocks=[dict(type='text', text=answer)],
                               usage=dict(inputTokens=tokens, outputTokens=30, totalTokens=tokens + 30)), sse=True)

        server = ThreadingHTTPServer(('127.0.0.1', 0), Model)
        self.addCleanup(server.server_close)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        with patch.dict('os.environ', {'DSH_BRIDGE_TOKEN': fixture_token}):
            code, report = bench.run_longmem_benchmark(
                server_url=f'http://127.0.0.1:{server.server_port}', out_dir=root / 'run', plugin_path=plugin,
                context_limit=6000, target_compactions=3, max_turns=14, target_turn_tokens=960, max_tokens=128,
                compaction_options=dict(thresholdRatio=.55, headroomTokens=250, retainRatio=.12), timeout_s=60)
        self.assertEqual(code, 0, report.get('gauge'))
        self.assertTrue(all(fixture_token not in path.read_text() for path in (root / 'run').glob('*.yaml')))
        standard = report['trajectories']['qwen27b-standard']
        bridge = report['trajectories']['qwen27b-bridge']
        events = bench.extract_dsh_compaction_events(root / 'run/standard-home')
        self.assertEqual([e['type'] for e in events], ['compaction/start', 'compaction/summary', 'compaction/end'] * 3)
        for start, event, end in zip(events[::3], events[1::3], events[2::3], strict=True):
            summary = event['data']
            self.assertEqual({e['data']['compactionId'] for e in (start, end)}, {summary['compactionId']})
            self.assertGreater(summary['shadowedTokenCount'], 0)
            self.assertTrue(summary['shadowedRange'] and summary['summary'] and summary['usage'])
        self.assertEqual(standard['server_compaction_steps'], 3)
        self.assertEqual(bridge['compaction_events'], [])
        self.assertEqual(bridge['server_compaction_steps'], 0)

        ingested = [req['bridge_delta_turns'][0]['user_text'] for route, req in traffic if route == '/v1/bridge/ingest']
        standard_prompts = [req['messages'][-1]['content'] for _, req in traffic if req.get('provider') == 'qwen27b-standard'
                            and '单件检修记录' in req['messages'][-1]['content']
                            and 'Output only the checkpoint text' not in req['messages'][-1]['content']]
        bridge_prompts = [req['current_turn_messages'][-1]['content'] for route, req in traffic if route == '/v1/bridge/stream']
        self.assertEqual(len(ingested), report['turn_count'])
        for sent in (standard_prompts, bridge_prompts):
            self.assertTrue(all(wire.startswith(prompt) for wire, prompt in zip(sent, ingested, strict=True)))
        probe_prefixes = tuple(f'{bench.PROBE_SYSTEM}\n\n{q}' for q in questions)
        native_probes = [req['messages'] for _, req in traffic if req.get('provider') == 'qwen27b-standard'
                         and req['messages'][-1]['content'].startswith(probe_prefixes)]
        self.assertEqual(len(native_probes), 12)
        self.assertTrue(all('<compacted-summary>' in '\n'.join(m['content'] for m in messages[:-1])
                            and not any(m['content'].startswith(probe_prefixes) for m in messages[:-1])
                            for messages in native_probes))
        # Verify Turn-1 runtime-context preamble identity between standard and bridge.
        std_t1 = next(req for _, req in traffic if req.get('provider') == 'qwen27b-standard'
                      and '单件检修记录' in req['messages'][-1]['content'])
        brg_t1 = next(req for route, req in traffic if route == '/v1/bridge/stream')
        self.assertEqual(len(brg_t1['current_turn_messages']), len(std_t1['messages']))
        if std_t1['messages'][0].get('is_runtime_context'):
            self.assertTrue(brg_t1['current_turn_messages'][0].get('is_runtime_context'))
            self.assertEqual(brg_t1['sent_messages'], std_t1['sent_messages'])
        self.assertEqual(set(report['checkpoints']), {1, 3})
        for point in report['checkpoints'].values():
            arms = point['arms']
            self.assertEqual(set(arms), {'base', 'qwen27b-standard', 'qwen27b-bridge', 't4'})
            self.assertTrue(all((arm['write_probe_acc'], arm['applied_persona_and_format_acc'],
                                 arm['ooc_and_contradiction_rate']) == (1, 1, 0) for arm in arms.values()))
        items = blind_judge.longmem_judge_items(report, bench.longmem_probes)
        self.assertEqual({item['id'].split('/')[1] for item in items}, {'base', 'qwen27b-standard', 'qwen27b-bridge', 't4'})
        self.assertEqual(len(items), 48)

        with patch.dict('os.environ', {'DSH_BRIDGE_TOKEN': fixture_token}):
            code_std, std_rep = bench.run_longmem_benchmark(
                server_url=f'http://127.0.0.1:{server.server_port}', out_dir=root / 'shard-std', plugin_path=plugin,
                context_limit=6000, target_compactions=3, max_turns=14, target_turn_tokens=960, max_tokens=128,
                compaction_options=dict(thresholdRatio=.55, headroomTokens=250, retainRatio=.12), timeout_s=60,
                arm='standard', paraphrase_probes_path=para_path)
            self.assertEqual(code_std, 0)
            code_brg, brg_rep = bench.run_longmem_benchmark(
                server_url=f'http://127.0.0.1:{server.server_port}', out_dir=root / 'shard-brg', plugin_path=plugin,
                context_limit=6000, target_compactions=3, max_turns=14, target_turn_tokens=960, max_tokens=128,
                compaction_options=dict(thresholdRatio=.55, headroomTokens=250, retainRatio=.12), timeout_s=60,
                arm='bridge', compaction_turns=std_rep['compaction_turns'],
                paraphrase_probes_path=para_path, verify_value_flip=True)
            self.assertEqual(code_brg, 0)
        merged = bench.merge_longmem_arm_summaries(root / 'shard-std', root / 'shard-brg', root / 'merged')
        self.assertTrue(merged['benchmark_completed'])
        self.assertEqual(merged['prompts_sha256'], report['prompts_sha256'])
        self.assertEqual(merged['compaction_turns'], report['compaction_turns'])
        self.assertEqual(set(merged['paraphrase_probes']), {'base', 'qwen27b-standard', 'qwen27b-bridge', 't4'})
        self.assertTrue(all(arm['overall_acc'] == 1.0 for arm in merged['paraphrase_probes'].values()))
        self.assertTrue(merged['value_flip_control']['passed'])
        self.assertEqual(len(blind_judge.longmem_judge_items(merged, bench.longmem_probes)), 76)
        tampered = root / 'tampered-brg'
        tampered.mkdir()
        bad_doc = json.loads((root / 'shard-brg' / 'longmem_272k_summary.json').read_text())
        bad_doc['prompts_sha256'] = '0' * 64
        (tampered / 'longmem_272k_summary.json').write_text(json.dumps(bad_doc))
        with self.assertRaisesRegex(ValueError, 'Prompt schedule mismatch'):
            bench.merge_longmem_arm_summaries(root / 'shard-std', tampered, root / 'bad-merge')



if __name__ == '__main__':
    unittest.main()
