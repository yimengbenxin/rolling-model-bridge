"""Public dataset, six-arm loopback, checkpoint, and judge contracts."""

import ast
import csv
import io
import json
from pathlib import Path
from tempfile import mkdtemp
from threading import Thread
import tokenize
import unittest
from unittest.mock import patch
from urllib.response import addinfourl

from dsh_bridge import benchmark_runner, public_datasets, public_mem_bench as bench
from dsh_bridge.benchmark_runner import trash_path
from dsh_bridge.colab_server import BridgeServerRuntime, create_server
from dsh_bridge.test_dsh_bridge import FakeRollingAdapter, _mock_structurer_gen


def lme_row(qid, sessions=()):
    return dict(question_id=qid, question='What year was it?', answer=2022,
                question_date='2023/05/30 (Tue) 23:40', haystack_sessions=list(sessions),
                haystack_dates=['2023/05/20 (Sat) 02:21'] * len(sessions))


class WorkspaceCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(mkdtemp(prefix='public-bench-', dir=Path(__file__).resolve().parents[1]))
        self.addCleanup(trash_path, self.root)

    def write_json(self, name, content):
        path = self.root / name
        path.write_text(json.dumps(content), encoding='utf-8')
        return path


class PublicArchitectureContracts(unittest.TestCase):
    def test_adapter_is_small_and_runner_reuses_authorities(self):
        source = Path(public_datasets.__file__).read_text(encoding='utf-8')
        self.assertLessEqual(len(source.splitlines()), 195)
        self.assertFalse(any(token.type == tokenize.OP and token.string == ';'
                             for token in tokenize.generate_tokens(io.StringIO(source).readline)))
        tree = ast.parse(Path(bench.__file__).read_text(encoding='utf-8'))
        nodes = list(ast.walk(tree))
        imports = {(node.module, alias.name) for node in nodes if isinstance(node, ast.ImportFrom)
                   for alias in node.names}
        calls = {node.func.id for node in nodes if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
        for module, name in [('dsh_bridge.benchmark_runner', 'http_post_stream_or_json'),
                             ('dsh_bridge.benchmark_runner', 'trash_path'),
                             ('dsh_bridge.blind_judge', 'grade_blind_three_votes'),
                             ('rolling.sandbox_suites', 'assert_no_dim2_leakage')]:
            self.assertIn((module, name), imports)
            self.assertIn(name, calls)
        self.assertFalse(any((node.module or '').startswith('urllib') for node in nodes
                             if isinstance(node, ast.ImportFrom)))
        self.assertFalse(any(alias.name.startswith('urllib') for node in nodes if isinstance(node, ast.Import)
                             for alias in node.names))


class PublicDatasetContracts(WorkspaceCase):
    def test_longmemeval_filters_and_retains_complete_turns(self):
        turns = [{'role': 'user', 'content': 'x' * 11400, 'has_answer': True},
                 {'role': 'assistant', 'content': 'A separate turn.'}]
        row = lme_row('sample_abs', [turns])
        data = self.write_json('lme.json', [lme_row('other'), row, dict(row, question_id='final_abs')])
        [corpus] = public_datasets.load_public_corpora('longmemeval_s', data,
                                                      subset_ids=['sample_abs', 'final_abs'], limit_corpora=1)
        stamp = row['haystack_dates'][0]
        self.assertEqual(corpus.corpus_id, 'sample_abs')
        self.assertEqual(corpus.chunks, ((stamp, f'[{stamp}]\nuser: ' + 'x' * 11400 + '\nassistant: A separate turn.'),))
        [question] = corpus.questions
        self.assertEqual(question['answers'], ['2022'])
        self.assertTrue(question['abstention'])
        self.assertEqual(question['question_date'], row['question_date'])

    def test_mab_jsonl_pairs_answers_and_splits_oversized_lines(self):
        context = ('Alpha fact. ' * 1000) + 'Final fact.'
        cr = dict(context=context, metadata={'source': 'factconsolidation_sh_6k'},
                  questions=['What is alpha?', 'What is beta?'], answers=[['first', 'one'], 'second'])
        ar = dict(cr, metadata={'source': 'eventqa_65536'})
        data = self.root / 'mab.jsonl'
        data.write_text(json.dumps(cr) + '\n' + json.dumps(ar) + '\n', encoding='utf-8')
        corpora = public_datasets.load_public_corpora('memory_agent_bench', data,
                                                     subset_ids=['factconsolidation_sh_6k', 'eventqa_65536:1'])
        self.assertEqual([corpus.corpus_id for corpus in corpora], ['factconsolidation_sh_6k:0', 'eventqa_65536:1'])
        for corpus in corpora:
            self.assertEqual([q['answers'] for q in corpus.questions], [['first', 'one'], ['second']])
            self.assertTrue(all(stamp == '' and len(text) <= 11500 for stamp, text in corpus.chunks))
            self.assertEqual(''.join(text for _, text in corpus.chunks), context)
            self.assertTrue(corpus.chunks[0][1].endswith('.'))

    def test_mab_parquet_file_and_directory(self):
        import pyarrow as pa
        from pyarrow import parquet

        directory = self.root / 'parquet'
        directory.mkdir()
        row = dict(context='Two dates.', metadata={'source': 'eventqa_65536'}, questions=['When?'], answers=[['Today']])
        path = directory / 'ar.parquet'
        parquet.write_table(pa.Table.from_pylist([row]), path)
        parquet.write_table(pa.Table.from_pylist([dict(row, metadata={'source': 'factconsolidation_sh_6k'})]),
                            directory / 'cr.parquet')
        self.assertEqual(len(public_datasets.load_public_corpora('memory_agent_bench', path)), 1)
        self.assertEqual([c.corpus_id for c in public_datasets.load_public_corpora('memory_agent_bench', directory)],
                         ['eventqa_65536:0', 'factconsolidation_sh_6k:1'])

    def test_persona_groups_csv_and_bundled_questions(self):
        histories = self.root / 'data/chat_history_128k'
        benchmark = self.root / 'benchmark/text'
        histories.mkdir(parents=True)
        benchmark.mkdir(parents=True)
        turns = [dict(role='system', content='Profile'), dict(role='user', content='Unanswered message.'),
                 dict(role='user', content='Update this.'), dict(role='assistant', content='Updated.'),
                 dict(role='user', content='Remove the former preference.')]
        self.write_json('data/chat_history_128k/history.json', dict(chat_history=turns))
        question = dict(qid='q1', user_query=repr(dict(content="What don't I eat?")), correct_answer='Meat',
                        incorrect_answers=json.dumps(['Rice', 'Bread', 'Pasta']))
        queries = [question, dict(question, qid='q2', user_query='What do I avoid?')]
        rows = [dict(q, persona_id=7, chat_history_128k_link='https://example.invalid/history.json') for q in queries]
        with (benchmark / 'benchmark.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        data = self.root / 'persona.jsonl'
        data.write_text(json.dumps(dict(persona_id=7, chat_history=turns, questions=queries)) + '\n', encoding='utf-8')
        [corpus] = public_datasets.load_public_corpora('personamem_v2', self.root, subset_ids=['7'])
        self.assertEqual([corpus], public_datasets.load_public_corpora('personamem_v2', data, subset_ids=['persona_7']))
        self.assertEqual(corpus.chunks, (('', '\n'.join(f"{t['role']}: {t['content']}" for t in turns)),))
        self.assertEqual([q['question'] for q in corpus.questions], ["What don't I eat?", 'What do I avoid?'])
        for q in corpus.questions:
            self.assertEqual(set(q['mcq_options']), set('ABCD'))
            self.assertEqual(q['mcq_options'][q['correct_letter']], 'Meat')

    def test_locomo_orders_numeric_sessions_and_ignores_adversarial_answer(self):
        conv = dict(session_10=[dict(speaker='Nora', text='Hello', blip_caption='a lake')],
                    session_10_date_time='2:00 pm on 8 May, 2023', session_2=[dict(speaker='Lee', text='Earlier')],
                    session_2_date_time='1:00 pm on 8 May, 2023')
        qa = [dict(category=2, question='Which year?', answer=2023),
              dict(category=5, question='Where is the cat?', adversarial_answer='In the car')]
        data = self.write_json('locomo10.json', [dict(sample_id='conv-1', conversation=conv, qa=qa)])
        [corpus] = public_datasets.load_public_corpora('locomo', data, subset_ids=['conv-1'])
        self.assertEqual(corpus.chunks, ((conv['session_2_date_time'], f"[{conv['session_2_date_time']}]\nLee: Earlier"),
                                         (conv['session_10_date_time'],
                                          f"[{conv['session_10_date_time']}]\nNora: Hello [shared image: a lake]")))
        first, last = corpus.questions
        self.assertEqual(first['answers'], ['2023'])
        self.assertEqual((last['qtype'], last['abstention'], last['answers']),
                         ('cat5_adversarial', True, ['Not mentioned in the conversation']))

    def test_invalid_inputs_and_schema_fail_clearly(self):
        data = self.write_json('invalid.json', [dict(lme_row('bad'), haystack_sessions=[[]])])
        with self.assertRaises(ValueError):
            public_datasets.load_public_corpora('invented', data)
        with self.assertRaises(ValueError):
            public_datasets.load_public_corpora('longmemeval_s', data, limit_corpora=0)
        with self.assertRaises(FileNotFoundError):
            public_datasets.load_public_corpora('locomo', self.root / 'missing.json')
        with self.assertRaises(ValueError):
            public_datasets.load_public_corpora('longmemeval_s', data)
        with self.assertRaises(ValueError):
            public_datasets.load_public_corpora('memory_agent_bench', self.write_json('mab.json', [dict(
                context='Text', questions=['Why?'], answers=[], metadata={'source': 'detective_qa'})]))

    def test_leakage_guard_blocks_chunks_questions_and_answers(self):
        def reject(text):
            if 'isolated canary' in text:
                raise RuntimeError('Dimension 2 material')

        row = lme_row('q', [[dict(role='user', content='Sample')]])
        for change in (dict(haystack_sessions=[[dict(role='user', content='isolated canary')]]),
                       dict(question='isolated canary'), dict(answer='isolated canary')):
            with self.subTest(field=next(iter(change))), patch.object(public_datasets, 'assert_no_dim2_leakage', reject):
                data = self.write_json('lme.json', [dict(row, **change)])
                with self.assertRaisesRegex(RuntimeError, 'Dimension 2'):
                    public_datasets.load_public_corpora('longmemeval_s', data)


class PublicScoringContracts(unittest.TestCase):
    def test_bm25_chronological_selection_and_mixed_language(self):
        texts = ['apple first', 'irrelevant', 'apple apple 北京 later']
        self.assertEqual(bench.bm25_select(texts, 'apple 北京', top_k=2), [texts[0], texts[2]])
        self.assertEqual(bench.bm25_select(texts, '北京', top_k=1), [texts[2]])
        with self.assertRaises(ValueError):
            bench.bm25_select(texts, 'apple', top_k=0)

    def test_scores_follow_benchmark_specific_public_rules(self):
        cases = [
            ('memory_agent_bench', 'icl_banking', ['The Gold-Coast'], 'Analysis. Answer: GoldCoast!', 1.0),
            ('memory_agent_bench', 'detective_qa', ['Paris'], 'Paris, France', 0.0),
            ('memory_agent_bench', 'ruler_qa2', ['Paris'], 'Paris, France', 1.0),
            ('locomo', 'cat1', ['maps, tickets'], 'map', 0.5),
            ('locomo', 'cat1', ['May 7, 2023, June 8, 2024'], '2023, 2024', 0.5),
            ('locomo', 'cat3', ['painted; drawn'], 'painting', 1.0),
            ('longmemeval_s', 'general', ['blue book'], 'blue pen', 0.5),
            ('longmemeval_s', 'general', ['blue book'], 'Found the blue book.', 1.0),
            ('longmemeval_s', 'general', ['6'], '16', 0.0),
            ('longmemeval_s', 'general', ['9'], '90', 0.0),
            ('longmemeval_s', 'general', ['no'], 'known', 0.0),
            ('longmemeval_s', 'general', ['#7c3aed'], '7c3aed', 0.0),
            ('longmemeval_s', 'general', ['#7c3aed'], 'Color: #7c3aed.', 1.0),
            ('longmemeval_s', 'general', ['-5'], '5', 0.0),
            ('longmemeval_s', 'general', ['3.14'], '314', 0.0),
            ('locomo', 'cat2', ['东京'], '东京', 1.0),
        ]
        for name, kind, answers, prediction, score in cases:
            with self.subTest(bench=name, qtype=kind, prediction=prediction):
                q = dict(qtype=kind, answers=answers, abstention=False)
                self.assertEqual(bench.score_deterministic(name, q, prediction)['score'], score)
        for name in ('locomo', 'longmemeval_s'):
            self.assertEqual(bench.score_deterministic(name, {'abstention': True}, "I don't know.")['score'], 1.0)
            self.assertEqual(bench.score_deterministic(name, {'abstention': True}, 'Yes.')['score'], 0.0)
            for prediction, expected in [('对话中没有提到。', 1.0), ('not unknown, guitar', 0.0),
                                         ('并非未知', 0.0), ('Not mentioned, but probably guitar.', 0.0),
                                         ('Not mentioned. Guitar.', 0.0)]:
                self.assertEqual(bench.score_deterministic(
                    name, dict(abstention=True, adversarial_answer='guitar'), prediction)['score'], expected)
        mcq = dict(mcq_options=dict(A='Wrong', B='Blue book', C='Map', D='Other'), correct_letter='B')
        for text, parsed, score in [('(B)', True, 1.0), ('blue book', True, 1.0), ('A', True, 0.0),
                                    ('A good match is C', True, 0.0), ('A or B', False, 0.0),
                                    ('Answer: B or C', False, 0.0), ('(B) or C', False, 0.0),
                                    ('B fits my earlier preferences', True, 1.0),
                                    ('May be a map or a blue book', False, 0.0)]:
            self.assertEqual(bench.score_deterministic('personamem_v2', mcq, text), dict(parsed=parsed, score=score))
        self.assertEqual(bench.score_deterministic('personamem_v2', dict(mcq, correct_letter='C'),
                                                   'A good match is C'), dict(parsed=True, score=1.0))

    def test_otome_speakers_dates_and_bursts_drive_count(self):
        for corpus in bench.build_otome_chatter_corpora():
            count_q, recall_q, persona_q = corpus.questions
            self.assertEqual(count_q['question'], '我昨天说了多少句『宝宝我好想你』？')
            count = sum(m['content'].replace('，', '').count('宝宝我好想你') for m in corpus.messages
                        if m['role'] == 'user' and m['timestamp'].startswith('2026-12-07'))
            for question, accepted, rejected in ((count_q, f'{count}句', f'{count + 1}句'),
                                                 (recall_q, '下周二飞东京', '大阪'),
                                                 (persona_q, '小月亮，月见来道晚安。', '月见祝你晚安。')):
                self.assertEqual(bench.score_deterministic('otome_chatter', question, accepted)['score'], 1.0)
                self.assertEqual(bench.score_deterministic('otome_chatter', question, rejected)['score'], 0.0)


class PublicTransportContracts(unittest.TestCase):
    def test_heartbeat_cannot_complete_request_and_only_safe_probe_retries(self):
        heartbeat = b': keepalive\n\n'
        finished = b'data: {"type":"text_delta","text":"good"}\n\ndata: {"type":"result","blocks":[]}\n\n'
        for kind, raw in (('text/event-stream', heartbeat), ('application/json', b' \n'), ('application/json', b'""')):
            incomplete = addinfourl(io.BytesIO(raw), {'Content-Type': kind}, 'http://fixture')
            with patch.object(benchmark_runner, '_no_proxy_opener') as opener:
                opener.return_value.open.return_value = incomplete
                with self.assertRaisesRegex(ConnectionError, 'without terminal result'):
                    benchmark_runner.http_post_stream_or_json('http://fixture/v1/standard/stream', {})
                self.assertEqual(opener.return_value.open.call_count, 1)
        with patch.object(benchmark_runner, '_no_proxy_opener') as opener, patch.object(benchmark_runner, 'sleep'):
            opener.return_value.open.side_effect = [addinfourl(io.BytesIO(raw), {'Content-Type': 'text/event-stream'},
                                                               'http://fixture') for raw in (heartbeat, finished)]
            self.assertEqual(benchmark_runner.http_post_stream_or_json('http://fixture/v1/bridge/probe', {})['text'], 'good')


class PublicRunContracts(WorkspaceCase):
    def test_otome_run_preserves_message_provenance(self):
        with patch.object(bench, 'http_post_stream_or_json') as post:
            post.return_value = dict(
                raw_json=dict(active_rendered=[], structurer_ms=0, bridge_compile_ms=0, prior_turn_history_chars=0),
                text='东京', telemetry=dict(input_tokens=1))
            result = bench.run_public_benchmark(bench='otome_chatter', server_url='http://fixture',
                                                out_dir=self.root, arms=('bridge',), limit_corpora=1)
        [corpus, _] = bench.build_otome_chatter_corpora()
        sent = [turn for call in post.call_args_list if call.args[0].endswith('/ingest')
                for turn in call.args[1]['bridge_delta_turns']]
        self.assertEqual([{key: turn[key] for key in msg} for turn, msg in zip(sent, corpus.messages, strict=True)],
                         list(corpus.messages))
        self.assertEqual(result['arms']['bridge']['by_qtype'], dict(exact_count=0.0, mixed_recall=1.0, persona=0.0))

    def test_cat5_prompt_and_scores_keep_lure_out_of_generation(self):
        path = self.write_json('locomo.json', [dict(sample_id='sample', conversation={}, qa=[
            dict(category=5, question='What instrument?', adversarial_answer='guitar')])])
        model = dict(text='Not mentioned. Guitar.', telemetry=dict(input_tokens=3))
        with patch.object(bench, 'http_post_stream_or_json', return_value=model) as post:
            summary = bench.run_public_benchmark(bench='locomo', data_path=path, server_url='http://fixture',
                                                 out_dir=self.root, arms=('base',))
        self.assertEqual(post.call_args.args[1]['messages'], [dict(role='user', content='What instrument?')])
        metrics = summary['arms']['base']
        self.assertEqual((metrics['overall_score'], metrics['official_cat5_score'], metrics['strict_blind_cat5_score']),
                         (0.0, 1.0, None))
        with patch.object(bench, 'grade_blind_three_votes', return_value=dict(
            calibration_passed=True, verdicts=[dict(id='candidate-0', passed=False)]
        )):
            bench.grade_public_with_blind_judge(self.root)
        graded = json.loads((self.root / 'locomo_summary.json').read_text())['arms']['base']
        self.assertEqual(graded['strict_blind_cat5_score'], 0.0)

    def test_loopback_six_arms_partial_resume_merge_and_judge(self):
        adapter = FakeRollingAdapter(reply_fn=lambda *_: '2022')
        runtime = BridgeServerRuntime(adapter, structurer_fn=_mock_structurer_gen, auth_token='loopback-test-token')
        server = create_server(runtime, port=0)
        thread = Thread(target=server.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        sessions = [[dict(role='user', content=f'--memo{i:02d}: #123abc')] for i in range(27)]
        data = self.write_json('lme.json', [lme_row('long', sessions), lme_row('short', sessions[:1])])
        opts = dict(bench='longmemeval_s', data_path=data, server_url=f'http://127.0.0.1:{server.server_port}',
                    auth_token='loopback-test-token', num_shards=2, t4_char_budget=1, max_context_chars=250)
        first, second, combined = (self.root / name for name in ('first', 'second', 'combined'))
        calls = []
        transport = bench.http_post_stream_or_json
        interrupted = failed_probe = False

        def post(url, payload, **kwargs):
            nonlocal interrupted, failed_probe
            result = transport(url, payload, **kwargs)
            calls.append((url.rsplit('/v1/', 1)[1], payload, result))
            if url.endswith('/ingest') and not interrupted:
                interrupted = True
                raise ConnectionError('Lost the committed ingest response')
            if url.endswith('/ingest') and len(payload['bridge_delta_turns']) == 1:
                return dict(result, raw_json=dict(result['raw_json'], addressable_rendered=['--memo00: #123abc']))
            if url.endswith('/probe') and not failed_probe:
                failed_probe = True
                return dict(result, raw_json=dict(result['raw_json'], prior_turn_history_chars=1))
            if payload.get('enable_raw_notebook'):
                return dict(result, raw_json=dict(result['raw_json'], notebook_accessed=True, notebook_injected_chars=9))
            return result

        with patch.object(bench, 'http_post_stream_or_json', side_effect=post), \
                patch.object(bench, 'bm25_select', wraps=bench.bm25_select) as select:
            with self.assertRaisesRegex(ConnectionError, 'committed ingest'):
                bench.run_public_benchmark(out_dir=first, **opts)
            calls.clear()
            with self.assertRaisesRegex(RuntimeError, 'zero prior_turn_history_chars'):
                bench.run_public_benchmark(out_dir=first, **opts)
            first_calls = list(calls)
            calls.clear()
            self.assertEqual([len(p['bridge_delta_turns']) for route, p, _ in first_calls if route == 'bridge/ingest'],
                             [8, 8, 8, 3])
            self.assertEqual([p['prewarm_notebook'] for route, p, _ in first_calls if route == 'bridge/ingest'],
                             [False, False, False, True])
            self.assertEqual([c.kwargs['top_k'] for c in select.call_args_list], [8, 24])
            std_payloads = [p for route, p, _ in first_calls if route == 'standard/stream']
            prompt = 'Current Date: 2023/05/30 (Tue) 23:40\nWhat year was it?'
            self.assertEqual(std_payloads[0]['messages'], [{'role': 'user', 'content': prompt}])
            self.assertEqual(len(std_payloads[1]['messages']), 3)
            self.assertTrue(std_payloads[1]['messages'][0]['content'].endswith('--memo26: #123abc'))
            self.assertLessEqual(len(std_payloads[1]['messages'][0]['content']), 250)
            self.assertEqual(std_payloads[1]['messages'][2]['content'], prompt)
            self.assertIn('--memo00: #123abc', std_payloads[2]['messages'][0]['content'])
            self.assertNotIn('--memo08: #123abc', std_payloads[2]['messages'][0]['content'])
            self.assertEqual(len(std_payloads[3]['messages'][0]['content']), len(prompt) + 3)
            self.assertEqual([p['session_id'].rsplit(':', 1)[-1] for p in std_payloads],
                             ['base', 'native', 'bm25', 't4'])
            probe = first_calls[-1][1]
            self.assertEqual((probe['prior_turn_history_chars'], probe['prompt']), (0, prompt))
            self.assertFalse(probe['enable_raw_notebook'])
            self.assertFalse(adapter.calls[-1]['extra_messages'])
            self.assertTrue(adapter.calls[-1]['has_delta'])

            # Let the next probe through after observing real zero-history generation.
            with patch.object(bench, 'http_post_stream_or_json', side_effect=post) as resumed:
                summary = bench.run_public_benchmark(out_dir=first, **opts)
                self.assertEqual([call.args[0].rsplit('/v1/', 1)[1] for call in resumed.call_args_list],
                                 ['bridge/ingest'] * 4 + ['bridge/probe'] * 2)
                resumed.reset_mock()
                bench.run_public_benchmark(out_dir=first, **opts)
                resumed.assert_not_called()
            self.assertGreater(summary['arms']['t4']['total_ingest_ms'], 0)
            self.assertEqual(summary['arms']['bridge']['total_ingest_ms'], summary['arms']['t4']['total_ingest_ms'])
            self.assertEqual(summary['arms']['bridge']['archive_access_rate'], 0)
            self.assertEqual(summary['arms']['bridge_notebook']['archive_access_rate'], 1)
            calls.clear()
            short = bench.run_public_benchmark(out_dir=second, shard_index=1, **opts)
            self.assertEqual(short['arms']['t4']['by_t4_mode'], {'full': dict(item_count=1, overall_score=1.0)})
            t4 = [p for route, p, _ in calls if route == 'standard/stream' and p['session_id'].endswith(':t4')]
            self.assertIn('#123abc', t4[0]['messages'][0]['content'])

            # Verify official MemoryTax dict-style subset JSONs (questions / personas) parse cleanly.
            lme_sub = self.write_json('sub_lme.json', {'questions': [{'question_id': 'short'}]})
            sub_out = self.root / 'sub_out'
            sub_summary = bench.run_public_benchmark(
                bench='longmemeval_s', data_path=data, server_url=opts['server_url'], out_dir=sub_out,
                arms=('base',), auth_token='loopback-test-token', subset_ids_path=lme_sub,
            )
            self.assertEqual(sub_summary['arms']['base']['item_count'], 1)
            self.assertEqual(bench._parse_subset_ids({'personas': [{'persona_id': '10'}, {'persona_id': '101'}]}),
                             ['10', '101'])

        prediction_name = 'longmemeval_s_predictions.jsonl'
        summary_name = 'longmemeval_s_summary.json'
        with self.assertRaisesRegex(ValueError, 'Duplicate or missing shard'):
            bench.merge_public_shards([first, first], combined, bench=opts['bench'])
        merged = bench.merge_public_shards([first, second], combined, bench=opts['bench'])
        self.assertEqual({arm: item['item_count'] for arm, item in merged['arms'].items()},
                         dict.fromkeys(bench.SUPPORTED_ARMS, 2))
        self.assertEqual(merged['arms']['bridge']['bridge_minus_t4'], 0)
        self.assertEqual(merged['t4_full_paired_count'], 1)
        self.assertGreater(merged['arms']['native']['total_query_input_tokens'],
                           merged['arms']['bridge']['total_query_input_tokens'])
        rows = (combined / prediction_name).read_text(encoding='utf-8').splitlines()
        self.assertEqual(len(rows), 12)

        def judge(items, out_dir):
            self.assertEqual(out_dir, combined)
            self.assertEqual(len(items), 12)
            for item in items:
                self.assertTrue(item['id'].startswith('candidate-'))
                self.assertFalse(any(arm in item['id'] for arm in bench.SUPPORTED_ARMS))
                self.assertEqual(item['required'], ['2022'])
            return dict(calibration_passed=True, verdicts=[dict(id=item['id'], passed=True) for item in items])

        with patch.object(bench, 'grade_blind_three_votes', side_effect=judge):
            self.assertEqual(bench.main(['--grade-judge', str(combined)]), 0)
        self.assertEqual(bench.main(['--check-gate', str(combined)]), 0)
        graded = json.loads((combined / summary_name).read_text(encoding='utf-8'))
        self.assertEqual(graded['arms']['bridge']['blind_judge_acc'], 1.0)
        self.assertTrue(graded['gate_passed'])
        self.assertEqual(graded['arms']['bridge']['bridge_minus_t4_all'], 0)
        self.write_json('combined/graded_summary.json', {})
        failure = dict(calibration_passed=False, error_code='JUDGE_CALIBRATION_FAILED')
        with patch.object(bench, 'grade_blind_three_votes', return_value=failure):
            self.assertEqual(bench.main(['--grade-judge', str(combined)]), 3)
        self.assertEqual(bench.main(['--check-gate', str(combined)]), 4)
        self.assertEqual(json.loads((combined / 'blind_judge_report.json').read_text(encoding='utf-8')), failure)
        self.assertNotIn('blind_judge_acc', json.loads((combined / summary_name).read_text())['arms']['bridge'])

        shard_rows = (second / prediction_name).read_text(encoding='utf-8')
        conflicting = dict(json.loads(rows[0]), prediction='Conflicting')
        (second / prediction_name).write_text(shard_rows + json.dumps(conflicting) + '\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Duplicate, missing, or unexpected shard predictions'):
            bench.merge_public_shards([first, second], combined, bench=opts['bench'])
        self.write_json(f'second/{summary_name}', dict(summary, run=dict(summary['run'], shard_index=1),
                                                      data_sha256='different'))
        with self.assertRaisesRegex(ValueError, 'data_sha256'):
            bench.merge_public_shards([first, second], combined, bench=opts['bench'])
