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

    def test_otome_exact_count_strips_dates_and_times(self):
        q5 = dict(qtype='exact_count', answers=['5', '五'], abstention=False)
        q6 = dict(qtype='exact_count', answers=['6', '六'], abstention=False)
        self.assertEqual(bench.score_deterministic('otome_chatter', q5, '昨天（2026-12-07）你说了 5 句。'),
                         dict(score=1.0, parsed=True))
        self.assertEqual(bench.score_deterministic('otome_chatter', q5, '昨天（2026-12-07）你说了 6 句。'),
                         dict(score=0.0, parsed=True))
        self.assertEqual(bench.score_deterministic('otome_chatter', q6, '昨天（2026-12-07）你说了 6 句。'),
                         dict(score=1.0, parsed=True))
        self.assertEqual(bench.score_deterministic('otome_chatter', q5, '2026年12月7日 12:30 你说了五次。'),
                         dict(score=1.0, parsed=True))
        self.assertEqual(bench.score_deterministic('otome_chatter', q5, '2026-12-07T12:05:00+08:00 12月7号 一共5'),
                         dict(score=1.0, parsed=True))
        self.assertEqual(bench.score_deterministic('otome_chatter', q5, '我不知道'),
                         dict(score=0.0, parsed=False))

    def test_mab_cr_negation_guard(self):
        for kind in ('factconsolidation_sh_6k', 'eventqa_65536', 'ruler_qa2'):
            q_rodez = dict(qtype=kind, answers=['Rodez'], abstention=False)
            q_kyiv = dict(qtype=kind, answers=['Kyiv'], abstention=False)
            for pred in ('It is not Rodez, it is Kyiv', 'It is Kyiv, not Rodez', 'It is not Rodez but Kyiv'):
                with self.subTest(kind=kind, pred=pred):
                    self.assertEqual(bench.score_deterministic('memory_agent_bench', q_rodez, pred)['score'], 0.0)
                    self.assertEqual(bench.score_deterministic('memory_agent_bench', q_kyiv, pred)['score'], 1.0)
        q_zh_old = dict(qtype='factconsolidation_sh_6k', answers=['罗德兹'], abstention=False)
        q_zh_new = dict(qtype='factconsolidation_sh_6k', answers=['基辅'], abstention=False)
        self.assertEqual(bench.score_deterministic('memory_agent_bench', q_zh_old, '不是罗德兹，而是基辅')['score'], 0.0)
        self.assertEqual(bench.score_deterministic('memory_agent_bench', q_zh_new, '不是罗德兹，而是基辅')['score'], 1.0)

    def test_white_ink_rule_requires_equipment_root_cause(self):
        question = dict(qtype='white_ink_rule', answers=['不能印白色'], abstention=False)
        self.assertEqual(bench.score_deterministic(
            'otome_chatter', question, '不能印白色，因为无纺布吸墨性差')['score'], 0.0)
        for cause in ('这台设备无白墨', '这台设备没有白墨', '这台设备缺白墨', '白墨通道未安装'):
            with self.subTest(cause=cause):
                self.assertEqual(bench.score_deterministic(
                    'otome_chatter', question, f'不能印白色，因为{cause}')['score'], 1.0)
        self.assertEqual(bench.score_deterministic(
            'otome_chatter', dict(question, answers=['可以印白色']), '双通道白墨设备可以印白色')['score'], 1.0)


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
                text='东京', telemetry=dict(input_tokens=1, finish_reason='stop'))
            result = bench.run_public_benchmark(bench='otome_chatter', server_url='http://fixture',
                                                out_dir=self.root, arms=('bridge',), limit_corpora=1)
        [corpus, _] = bench.build_otome_chatter_corpora()
        sent = [turn for call in post.call_args_list if call.args[0].endswith('/ingest')
                for turn in call.args[1]['bridge_delta_turns']]
        self.assertEqual([{key: turn[key] for key in msg} for turn, msg in zip(sent, corpus.messages, strict=True)],
                         list(corpus.messages))
        self.assertEqual(result['arms']['bridge']['by_qtype'], dict(exact_count=0.0, mixed_recall=1.0, persona=0.0))

    def test_dual_track_eight_arms_isolate_empty_beta0_and_betaw(self):
        arms = ('native', 'base', 'shared_phi_empty', 'bridge_beta0', 'bridge_betaw',
                'raw_bare_notebook', 'omega_notebook', 'bridge_notebook')
        reply = dict(text='东京', telemetry=dict(input_tokens=1), raw_json=dict(
            active_rendered=[], structurer_ms=0, bridge_compile_ms=0, prior_turn_history_chars=0,
            finish_reason='stop', notebook_accessed=False, notebook_injected_chars=0,
        ))
        argv = ['--bench', 'otome_chatter', '--server-url', 'http://fixture', '--out-dir', str(self.root),
                '--arms', ','.join(arms), '--limit-corpora', '1', '--ingest-track', 'dual', '--near-window-tokens', '64']
        with patch.object(bench, 'http_post_stream_or_json', return_value=reply) as post:
            self.assertEqual(bench.main(argv), 0)
        summary_path = self.root / 'otome_chatter_summary.json'
        summary = json.loads(summary_path.read_text())
        self.assertEqual((summary['run']['ingest_track'], summary['run']['near_window_tokens']), ('dual', 64))
        self.assertEqual(set(summary['arms']), set(arms))
        ingests = {c.args[1]['session_id']: c.args[1] for c in post.call_args_list if c.args[0].endswith('/ingest')}
        probes = [c.args[1] for c in post.call_args_list if c.args[0].endswith('/probe')]
        self.assertEqual(len(ingests), 4)
        rows = [json.loads(line) for line in (self.root / 'otome_chatter_predictions.jsonl').read_text().splitlines()]
        for arm, mode, track, window, notebook in (
            ('shared_phi_empty', 'shared_phi_empty', 'dual', 0, False),
            ('bridge_beta0', 'on', 'ctx_stream', 0, False),
            ('bridge_betaw', 'on', 'ctx_stream', 64, False),
            ('raw_bare_notebook', 'off', 'dual', 64, True),
            ('omega_notebook', 'zero_delta', 'dual', 64, True),
            ('bridge_notebook', 'on', 'dual', 64, True),
        ):
            with self.subTest(arm=arm):
                row = next(r for r in rows if r['arm'] == arm)
                ingest = ingests[row['session_id']]
                self.assertEqual((ingest['ingest_track'], ingest['near_window_tokens']), (track, window))
                self.assertEqual((row['ingest_track'], row['near_window_tokens']), (track, window))
                self.assertEqual(bool(ingest['bridge_delta_turns']), arm != 'shared_phi_empty')
                self.assertTrue(any(p['session_id'] == row['session_id'] and p['bridge_mode'] == mode
                                    and p['enable_raw_notebook'] == notebook for p in probes))
        # When caller passes near_window_tokens=0 (e.g. Otome), bridge_notebook inherits 0.
        zero_dir = self.root / 'zero_nb'
        with patch.object(bench, 'http_post_stream_or_json', return_value=reply) as post0:
            bench.run_public_benchmark(bench='otome_chatter', server_url='http://fixture', out_dir=zero_dir,
                                       arms=('bridge_notebook',), limit_corpora=1, ingest_track='ctx_stream',
                                       near_window_tokens=0)
        [ing0] = [c.args[1] for c in post0.call_args_list if c.args[0].endswith('/ingest')]
        self.assertEqual(ing0['near_window_tokens'], 0)

    def test_ctx_stream_sends_all_619_persona_turns_and_rejects_invalid_windows(self):
        turns = [dict(role='user' if i % 2 else 'assistant', content=f'Raw turn {i}') for i in range(619)]
        data = self.write_json('persona.json', [dict(persona_id=7, chat_history=turns, questions=[dict(
            qid='q', user_query='Which preference?', correct_answer='Meat', incorrect_answers=['A', 'B', 'C'],
        )])])
        reply = dict(text='A', telemetry=dict(input_tokens=1), raw_json=dict(
            structurer_ms=0, bridge_compile_ms=1, prior_turn_history_chars=0, finish_reason='stop',
        ))
        with patch.object(bench, 'http_post_stream_or_json', return_value=reply) as post:
            bench.run_public_benchmark(bench='personamem_v2', data_path=data, server_url='http://fixture',
                                       out_dir=self.root, arms=('bridge',), ingest_track='ctx_stream')
        [ingest] = [c.args[1] for c in post.call_args_list if c.args[0].endswith('/ingest')]
        self.assertEqual((ingest['ingest_track'], ingest['near_window_tokens']), ('ctx_stream', 0))
        sent = [message for turn in ingest['bridge_delta_turns'] for message in turn['messages']]
        self.assertEqual([(m['role'], m['raw_text']) for m in sent], [(m['role'], m['content']) for m in turns])
        for options in (dict(arms=('bridge_betaw',)), dict(near_window_tokens=-1), dict(ingest_track='invented')):
            with self.subTest(options=options), self.assertRaises(ValueError):
                bench.run_public_benchmark(bench='otome_chatter', server_url='http://fixture',
                                           out_dir=self.root, **options)

    def test_cat5_prompt_and_scores_keep_lure_out_of_generation(self):
        path = self.write_json('locomo.json', [dict(sample_id='sample', conversation={}, qa=[
            dict(category=5, question='What instrument?', adversarial_answer='guitar')])])
        model = dict(text='Not mentioned. Guitar.', telemetry=dict(input_tokens=3, finish_reason='stop'))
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
                    auth_token='loopback-test-token', num_shards=2, t4_char_budget=1, max_context_chars=250,
                    ingest_batch_size=8)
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
        shard_path = first / prediction_name
        original = shard_path.read_text(encoding='utf-8')
        shard_path.write_text(original + original.splitlines()[0] + '\n', encoding='utf-8')
        merged = bench.merge_public_shards([first, second], combined, bench=opts['bench'])
        replay = dict(json.loads(original.splitlines()[0]), prediction='Conflicting')
        shard_path.write_text(original + json.dumps(replay) + '\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Conflicting duplicate shard predictions'):
            bench.merge_public_shards([first, second], combined, bench=opts['bench'])
        shard_path.write_text(original, encoding='utf-8')
        self.assertEqual({arm: item['item_count'] for arm, item in merged['arms'].items()},
                         dict.fromkeys(bench.DEFAULT_ARMS, 2))
        self.assertEqual(merged['arms']['bridge']['bridge_minus_t4'], 0)
        self.assertEqual(merged['t4_full_paired_count'], 1)
        self.assertGreater(merged['arms']['native']['total_query_input_tokens'],
                           merged['arms']['bridge']['total_query_input_tokens'])
        rows = (combined / prediction_name).read_text(encoding='utf-8').splitlines()
        self.assertEqual(len(rows), 12)
        (combined / prediction_name).write_text('\n'.join([*rows, rows[0]]) + '\n', encoding='utf-8')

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
        conflicting = dict(json.loads(rows[0]), prediction='Conflicting')
        (combined / prediction_name).write_text('\n'.join([*rows, json.dumps(conflicting)]) + '\n', encoding='utf-8')
        with patch.object(bench, 'grade_blind_three_votes') as no_judge:
            with self.assertRaisesRegex(ValueError, 'Conflicting duplicate predictions'):
                bench.grade_public_with_blind_judge(combined)
            no_judge.assert_not_called()
        (combined / prediction_name).write_text('\n'.join(rows) + '\n', encoding='utf-8')
        # Combined includes truncated `long` native (max_context_chars=250) -> baseline_ready=False -> exit 4.
        self.assertEqual(bench.main(['--check-gate', str(combined)]), 4)
        graded = json.loads((combined / summary_name).read_text(encoding='utf-8'))
        self.assertEqual(graded['arms']['bridge']['blind_judge_acc'], 1.0)
        self.assertEqual(graded['arms']['native']['native_truncated_count'], 1)
        self.assertFalse(graded['gate_receipt']['baseline_ready'])
        self.assertFalse(graded['gate_passed'])
        self.assertEqual(graded['arms']['bridge']['bridge_minus_t4_all'], 0)
        # Non-truncated `second` shard passes the Native non-inferiority gate when calibrated, fails when not.
        def judge_second(items, out_dir):
            return dict(calibration_passed=True, verdicts=[dict(id=item['id'], passed=True) for item in items])

        with patch.object(bench, 'grade_blind_three_votes', side_effect=judge_second):
            self.assertEqual(bench.main(['--grade-judge', str(second)]), 0)
        self.assertEqual(bench.main(['--check-gate', str(second)]), 0)
        second_graded = json.loads((second / summary_name).read_text(encoding='utf-8'))
        self.assertTrue(second_graded['gate_receipt']['baseline_ready'])
        self.assertTrue(second_graded['gate_passed'])
        self.write_json('combined/graded_summary.json', {})
        failure = dict(calibration_passed=False, error_code='JUDGE_CALIBRATION_FAILED')
        with patch.object(bench, 'grade_blind_three_votes', return_value=failure):
            self.assertEqual(bench.main(['--grade-judge', str(combined)]), 3)
            self.assertEqual(bench.main(['--grade-judge', str(second)]), 3)
        self.assertEqual(bench.main(['--check-gate', str(second)]), 4)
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

    def test_incomplete_rows_score_zero_bypass_blind_judge_and_stay_in_denominator(self):
        mab = [dict(
            context='Alpha moved to Kyiv.',
            metadata={'source': 'factconsolidation_sh_6k'},
            questions=[f'Q{i}?' for i in range(6)],
            answers=[['Kyiv']] * 6,
        )]
        data = self.write_json('mab.json', mab)
        responses = iter([
            dict(text='Kyiv', telemetry=dict(input_tokens=5), raw_json=dict(finish_reason='stop')),
            RuntimeError('Server SSE error (INVALID_TOOL_CALL_XML): Invalid tool_call XML'),
            dict(text='Kyiv', telemetry=dict(input_tokens=5),
                 raw_json=dict(finish_reason='length', completion_status='complete')),
            dict(text='   ', telemetry=dict(input_tokens=5), raw_json=dict(finish_reason='stop')),
            dict(text='Kyiv', telemetry=dict(input_tokens=5)),
            dict(text='Kyiv', telemetry=dict(input_tokens=5), raw_json=dict(completion_status='complete')),
        ])
        out = self.root / 'inc_out'
        def next_or_raise(*_a, **_k):
            item = next(responses)
            if isinstance(item, Exception):
                raise item
            return item
        with patch.object(bench, 'http_post_stream_or_json', side_effect=next_or_raise):
            summary = bench.run_public_benchmark(
                bench='memory_agent_bench', data_path=data, server_url='http://fixture',
                out_dir=out, arms=('base',),
            )
        metrics = summary['arms']['base']
        self.assertEqual(metrics['expected_item_count'], 6)
        self.assertEqual(metrics['item_count'], 6)
        self.assertEqual(metrics['incomplete_count'], 3)
        self.assertEqual(metrics['non_complete_count'], 4)
        self.assertEqual(metrics['missing_count'], 0)
        self.assertAlmostEqual(metrics['fixed_denom_score'], 1 / 3)
        self.assertAlmostEqual(metrics['overall_score'], 1 / 3)
        rows = [json.loads(line) for line in (out / 'memory_agent_bench_predictions.jsonl').read_text().splitlines()]
        self.assertEqual([r['completion_status'] for r in rows],
                         ['complete', 'incomplete', 'incomplete', 'incomplete', 'unknown', 'complete'])
        self.assertEqual((rows[4]['finish_reason'], rows[4]['score']), ('unknown', 0.0))
        self.assertEqual(rows[3]['incomplete_reason'], 'empty_answer')
        self.assertEqual(rows[1]['score'], 0.0)
        self.assertEqual(rows[2]['score'], 0.0)

        sent_items = []
        def fake_judge(items, judge_dir):
            sent_items.extend(items)
            return dict(calibration_passed=True, verdicts=[dict(id=it['id'], passed=True) for it in items])

        with patch.object(bench, 'grade_blind_three_votes', side_effect=fake_judge):
            bench.grade_public_with_blind_judge(out)
        self.assertEqual(len(sent_items), 2)
        self.assertEqual(sent_items[0]['answer'], 'Kyiv')
        graded = json.loads((out / 'memory_agent_bench_summary.json').read_text())
        self.assertAlmostEqual(graded['arms']['base']['blind_judge_acc'], 1 / 3)

    def test_unobserved_terminal_cannot_pass_public_gate(self):
        with patch.object(bench, 'http_post_stream_or_json', return_value=dict(
            text='东京', raw_json=dict(active_rendered=[], structurer_ms=0, bridge_compile_ms=0,
                                    prior_turn_history_chars=0), telemetry=dict(input_tokens=1),
        )):
            summary = bench.run_public_benchmark(bench='otome_chatter', server_url='http://fixture',
                                                 out_dir=self.root, arms=('native', 'bridge'))
        self.assertEqual(summary['arms']['native']['non_complete_count'], 6)
        self.assertEqual(summary['arms']['bridge']['overall_score'], 0.0)
        gate = bench.check_public_gate(self.root)
        self.assertFalse(gate['baseline_ready'])
        self.assertFalse(gate['gate_passed'])

    def test_native_non_inferiority_gate_pairing_truncation_zero_and_diagnostic_block(self):
        out = self.root / 'gate_case'
        out.mkdir()

        def write_case(cov, arm_scores, *, native_truncated=False, arm_diag=False, extra_summary=None):
            rows = []
            for arm, scores in arm_scores.items():
                for (cid, qid), score in zip(cov, scores, strict=True):
                    row = dict(
                        arm=arm, corpus_id=cid, qid=qid, qtype='exact_count', question='Q?',
                        question_date='', answers=['5'], abstention=False, mcq_options=None,
                        correct_letter='', prediction='5' if score else '0',
                        query_input_tokens=1, score=score, completion_status='complete',
                    )
                    if arm == 'native':
                        row.update(native_full_chars=10, native_sent_chars=5 if native_truncated else 10,
                                   native_truncated=native_truncated)
                    if arm_diag and arm == 'bridge_oracle_route':
                        row['diagnostic_only'] = True
                    rows.append(row)
            (out / 'otome_chatter_predictions.jsonl').write_text(
                ''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8'
            )
            meta = dict(bench='otome_chatter', coverage=[list(k) for k in cov], ingest_ms_by_corpus={})
            summary = bench._summarize(meta, rows, list(arm_scores))
            if extra_summary:
                summary.update(extra_summary)
            (out / 'otome_chatter_summary.json').write_text(json.dumps(summary), encoding='utf-8')

        # Duplicate qid across corpora (`otome-1` and `otome-2`) paired strictly on (corpus_id, qid).
        cov20 = [(f'c{i // 2}', f'q{i % 2}') for i in range(20)]
        # 16/20 = 0.80 native vs 15/20 = 0.75 sys (rel_ratio=0.9375 < 0.95 -> FAIL even though delta_pp=-5.0).
        write_case(cov20, dict(native=[1.0] * 16 + [0.0] * 4, bridge_notebook=[1.0] * 15 + [0.0] * 5))
        r_fail = bench.check_public_gate(out)
        self.assertTrue(r_fail['baseline_ready'])
        self.assertFalse(r_fail['det_ok'])
        self.assertFalse(r_fail['gate_passed'])
        self.assertAlmostEqual(r_fail['rel_ratio'], 15 / 16)
        self.assertIn('native', r_fail['by_arm'])
        self.assertIn('bridge_notebook', r_fail['by_arm'])

        # 20/20 = 1.0 native vs 19/20 = 0.95 sys -> PASS (exact 0.95 boundary).
        write_case(cov20, dict(native=[1.0] * 20, bridge_notebook=[1.0] * 19 + [0.0]))
        r_pass = bench.check_public_gate(out)
        self.assertTrue(r_pass['gate_passed'])
        self.assertAlmostEqual(r_pass['rel_ratio'], 0.95)
        self.assertFalse(bench.check_public_gate(out, require_blind=True)['gate_passed'])

        # Truncated native rejected even when scores match.
        write_case(cov20, dict(native=[1.0] * 20, bridge_notebook=[1.0] * 20), native_truncated=True)
        r_trunc = bench.check_public_gate(out)
        self.assertFalse(r_trunc['baseline_ready'])
        self.assertEqual(r_trunc['native_truncated_count'], 20)
        self.assertFalse(r_trunc['gate_passed'])

        # S_Native == 0.0 handled cleanly without ZeroDivisionError.
        write_case(cov20[:2], dict(native=[0.0, 0.0], bridge_notebook=[0.0, 0.0]))
        r_zero = bench.check_public_gate(out)
        self.assertIsNone(r_zero['rel_ratio'])
        self.assertEqual(r_zero['delta_pp'], 0.0)
        self.assertTrue(r_zero['gate_passed'])

        # Diagnostic-only arm (`bridge_oracle_route`) blocked even when scoring 1.0 >= native.
        write_case(cov20[:2], dict(native=[0.5, 0.5], bridge_oracle_route=[1.0, 1.0]), arm_diag=True)
        r_diag = bench.check_public_gate(out, system_arm='bridge_oracle_route')
        self.assertTrue(r_diag['baseline_ready'])
        self.assertTrue(r_diag['det_ok'])
        self.assertTrue(r_diag['diagnostic_only'])
        self.assertFalse(r_diag['gate_passed'])

        cov6 = cov20[:6]
        scores = dict(native=[1.0] * 3 + [0.0] * 3, bridge_notebook=[1.0] * 3 + [0.0] * 3)
        predictions = out / 'otome_chatter_predictions.jsonl'
        for arm in scores:
            for status in ('unknown', 'incomplete', None):
                with self.subTest(arm=arm, status=status):
                    write_case(cov6, scores)
                    rows = [json.loads(line) for line in predictions.read_text().splitlines()]
                    row = next(r for r in rows if r['arm'] == arm
                               and (r['corpus_id'], r['qid']) == cov6[-1])
                    row['score'] = 1.0
                    if status is None:
                        row.pop('completion_status')
                    else:
                        row['completion_status'] = status
                    predictions.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
                    gate = bench.check_public_gate(out, manifest_keys=cov6)
                    self.assertEqual((gate['S_native'], gate['S_sys']), (0.5, 0.5))
                    self.assertTrue(gate['det_ok'])
                    self.assertEqual(gate['by_arm'][arm]['non_complete_count'], 1)
                    self.assertEqual(gate['baseline_ready'], arm != 'native')
                    self.assertFalse(gate['gate_passed'])

        manifest = self.write_json('manifest.json', cov6)
        for coverage in (None, [], cov6[:3], [*cov6[:-1], ('swapped', 'qid')], cov6):
            with self.subTest(coverage=coverage):
                write_case(coverage or cov6, {arm: [0.5] * len(coverage or cov6) for arm in scores})
                if not coverage:
                    path = out / 'otome_chatter_summary.json'
                    summary = json.loads(path.read_text())
                    if coverage is None:
                        summary.pop('coverage')
                    else:
                        summary['coverage'] = []
                    path.write_text(json.dumps(summary), encoding='utf-8')
                    self.assertFalse(bench.check_public_gate(out)['gate_passed'])
                self.assertEqual(bench.main(['--check-gate', str(out), '--manifest-keys-json', str(manifest)]),
                                 0 if coverage == cov6 else 4)
                gate = json.loads((out / 'otome_chatter_summary.json').read_text())['gate_receipt']
                self.assertEqual(gate['manifest_valid'], coverage == cov6)
        self.assertEqual(bench.load_manifest_keys(out / 'otome_chatter_summary.json'), cov6)

    def test_gate_rejects_conflicting_duplicates_in_either_order(self):
        self.write_json('otome_chatter_summary.json', dict(
            bench='otome_chatter', coverage=[['c', 'q']], arms=dict(native={}, bridge={}, base={}),
        ))
        rows = [dict(arm=arm, corpus_id='c', qid='q', answer='5', prediction='5',
                     score=1.0, completion_status='complete') for arm in ('native', 'bridge', 'base')]
        predictions = self.root / 'otome_chatter_predictions.jsonl'
        for arm in ('native', 'bridge', 'base'):
            original = next(row for row in rows if row['arm'] == arm)
            for change in ({}, dict(answer='6'), dict(prediction='6'), dict(score=0.0),
                           dict(completion_status='unknown')):
                for reverse in (False, True):
                    with self.subTest(arm=arm, change=change, reverse=reverse):
                        replayed = [*rows, dict(original, **change)]
                        if reverse:
                            replayed.reverse()
                        predictions.write_text(''.join(json.dumps(r) + '\n' for r in replayed), encoding='utf-8')
                        gate = bench.check_public_gate(self.root)
                        self.assertEqual(gate['conflicting_duplicate_count'], int(bool(change)))
                        self.assertEqual(gate['gate_passed'], not change)

    def test_stage0_2x2_pure_evidence_sanitizer_strips_absent_echo_and_guesses(self):
        rec_a = [dict(
            mode='search', total_matches=0,
            formatted_obs='[原始记录核查：历史记录未出现词项 {候选甲}，严禁臆测未载明事项]\n',
            prior_assistant_text='也许是候选甲',
        )]
        rec_b = [dict(
            mode='search', total_matches=0,
            formatted_obs='[原始记录核查：历史记录未出现词项 {候选乙}，严禁臆测未载明事项]\n',
            prior_assistant_text='也许是候选乙',
        )]
        ev_a = bench.sanitize_notebook_evidence(rec_a)
        ev_b = bench.sanitize_notebook_evidence(rec_b)
        self.assertEqual(ev_a, '没有匹配的原始记录。')
        self.assertEqual(ev_a, ev_b)

        hit_a = [dict(
            mode='search', total_matches=1,
            formatted_obs='[原始记录核查：历史记录未出现词项 {候选甲}，严禁臆测未载明事项]\n[2026-12-07 user m1] 飞东京\n',
        )]
        hit_b = [dict(
            mode='search', total_matches=1,
            formatted_obs='[原始记录核查：历史记录未出现词项 {候选乙}，严禁臆测未载明事项]\n[2026-12-07 user m1] 飞东京\n',
        )]
        self.assertEqual(bench.sanitize_notebook_evidence(hit_a), '[2026-12-07 user m1] 飞东京')
        self.assertEqual(bench.sanitize_notebook_evidence(hit_a), bench.sanitize_notebook_evidence(hit_b))
        count_rec = [dict(mode='count', formatted_obs='literal_occurrences=5 by_date: {"2026-12-07": [5, 5, 3, 2]}')]
        self.assertIn('literal_occurrences=5', bench.sanitize_notebook_evidence(count_rec))

    def test_stage0_arms_wiring_2x2_replay_and_causal_summary(self):
        from dsh_bridge.raw_notebook import NOTEBOOK_TOOL_SCHEMA

        out = self.root / 'stage0_out'
        sent_calls: list[tuple[str, dict]] = []
        # Deterministic per-arm scores across otome-1 (3 questions):
        # native=1.0, raw_bare_notebook=1/3, omega_notebook=2/3, bridge_notebook=1.0,
        # base=0.0, base_tool_header=0.0, t4=1/3, t4_clean=2/3, bridge_zero_delta=0.0,
        # bridge_sem_only=1/3, bridge_copy_only=1/3, bridge_legacy_kmp=0.0,
        # bridge=2/3, bridge_oracle_route=1.0.
        correct_by_qid = {
            'exact_count': '昨天（2026-12-07）你说了 5 句。',
            'mixed_recall': '下周二飞东京',
            'persona': '小月亮，月见来道晚安。',
        }
        arm_hits = {
            'base': set(),
            'base_tool_header': set(),
            'native': {'exact_count', 'mixed_recall', 'persona'},
            't4': {'mixed_recall'},
            't4_clean': {'mixed_recall', 'persona'},
            'raw_bare_notebook': {'mixed_recall'},
            'omega_notebook': {'exact_count', 'mixed_recall'},
            'bridge_zero_delta': set(),
            'bridge_sem_only': {'mixed_recall'},
            'bridge_copy_only': {'mixed_recall'},
            'bridge_legacy_kmp': set(),
            'bridge': {'mixed_recall', 'persona'},
            'bridge_oracle_route': {'exact_count', 'mixed_recall', 'persona'},
            'bridge_notebook': {'exact_count', 'mixed_recall', 'persona'},
        }

        def fake_post(url, payload, **kwargs):
            route = url.rsplit('/v1/', 1)[1]
            sent_calls.append((route, payload))
            if route == 'bridge/ingest':
                return dict(raw_json=dict(
                    active_rendered=['RAW_T4_LINE'],
                    addressable_rendered=['RAW_T4_LINE'],
                    addressable_clean_rendered=['CLEAN_T4_LINE'],
                    structurer_ms=1.0, bridge_compile_ms=2.0,
                ))
            prompt = payload.get('prompt') or payload['messages'][-1]['content']
            qid = ('exact_count' if '多少句' in prompt
                   else 'mixed_recall' if '去哪' in prompt else 'persona')
            if route == 'standard/stream':
                arm = payload['session_id'].rsplit(':', 1)[-1]
                text = correct_by_qid[qid] if qid in arm_hits[arm] else '不知道'
                return dict(text=text, telemetry=dict(input_tokens=10), finish_reason={'kind': 'stop'})
            # bridge/probe
            if 'replay_evidence' in payload:
                ev = payload['replay_evidence']
                mode = payload['bridge_mode']
                # E_H has real span '[2026-12-07]', E_B is sanitized no-match; R_on boosts exact_count.
                ok = ('[2026-12-07' in ev) or (mode == 'on' and qid == 'mixed_recall')
                text = correct_by_qid[qid] if ok else '不知道'
                return dict(text=text, telemetry=dict(input_tokens=8),
                            raw_json=dict(prior_turn_history_chars=0, finish_reason='stop'))
            mode = payload['bridge_mode']
            nb = payload['enable_raw_notebook']
            omega = payload.get('omega_annotations')
            arm = (
                'raw_bare_notebook' if (nb and mode == 'off')
                else 'omega_notebook' if (nb and mode == 'zero_delta' and omega is True)
                else 'bridge_notebook' if nb
                else 'bridge_zero_delta' if mode == 'zero_delta'
                else 'bridge_sem_only' if mode == 'semantic_only'
                else 'bridge_copy_only' if mode == 'copy_only'
                else 'bridge_legacy_kmp' if mode == 'legacy_kmp'
                else 'bridge_oracle_route' if mode == 'oracle_route'
                else 'bridge'
            )
            text = correct_by_qid[qid] if qid in arm_hits[arm] else '前步猜测: 候选甲'
            receipts = []
            if arm == 'raw_bare_notebook':
                receipts = [dict(mode='search', total_matches=0,
                                 formatted_obs='[原始记录核查：历史记录未出现词项 {候选甲}，严禁臆测未载明事项]\n')]
            elif arm == 'bridge_notebook':
                receipts = [dict(mode='search', total_matches=1,
                                 formatted_obs='[原始记录核查：历史记录未出现词项 {候选乙}，严禁臆测未载明事项]\n'
                                               '[2026-12-07 user otome-1:10] 飞东京\n')]
            raw = dict(
                prior_turn_history_chars=0, finish_reason='stop',
                notebook_accessed=bool(receipts),
                notebook_injected_chars=sum(len(r['formatted_obs']) for r in receipts),
            )
            if nb:
                raw['notebook_receipts'] = receipts
            return dict(text=text, telemetry=dict(input_tokens=8), raw_json=raw)

        with patch.object(bench, 'http_post_stream_or_json', side_effect=fake_post):
            rc = bench.main([
                '--bench', 'otome_chatter', '--server-url', 'http://fixture',
                '--out-dir', str(out), '--limit-corpora', '1', '--stage0-ladder',
            ])
        self.assertEqual(rc, 0)
        # Verify ingest prewarm, base_tool_header schema, t4_clean clean text, and unified header across probes.
        ingests = [p for r, p in sent_calls if r == 'bridge/ingest']
        self.assertTrue(ingests[-1]['prewarm_notebook'])
        std_by_arm = {p['session_id'].rsplit(':', 1)[-1]: p for r, p in sent_calls if r == 'standard/stream'}
        self.assertEqual(std_by_arm['base_tool_header']['tools'], [NOTEBOOK_TOOL_SCHEMA])
        self.assertIn('CLEAN_T4_LINE', std_by_arm['t4_clean']['messages'][0]['content'])
        self.assertIn('RAW_T4_LINE', std_by_arm['t4']['messages'][0]['content'])

        probes = [p for r, p in sent_calls if r == 'bridge/probe' and 'replay_evidence' not in p]
        nb_probes = [p for p in probes if p['enable_raw_notebook']]
        non_nb_probes = [p for p in probes if not p['enable_raw_notebook']]
        self.assertEqual(len(nb_probes), 9)  # 3 questions x 3 notebook arms
        self.assertTrue(all('include_notebook_header' not in p for p in non_nb_probes))
        self.assertTrue(all(p.get('reference_date') == '2026-12-08T13:00:00+08:00' for p in probes))
        oracle_probes = [p for p in probes if p['bridge_mode'] == 'oracle_route']
        self.assertEqual(len(oracle_probes), 3)
        self.assertTrue(all(p.get('oracle_query_terms') for p in oracle_probes))

        replays = [p for r, p in sent_calls if r == 'bridge/probe' and 'replay_evidence' in p]
        self.assertEqual(len(replays), 12)  # 3 questions x 4 cells
        self.assertTrue(all(p['enable_raw_notebook'] is False and p['include_notebook_header'] is False for p in replays))
        self.assertFalse(any('候选甲' in p['replay_evidence'] or '候选乙' in p['replay_evidence']
                             or '前步猜测' in p['replay_evidence'] for p in replays))

        replay_json = json.loads((out / 'otome_chatter_replay_2x2.json').read_text(encoding='utf-8'))
        self.assertAlmostEqual(replay_json['Y_00'], 0.0)
        self.assertAlmostEqual(replay_json['Y_01'], 1 / 3)
        self.assertAlmostEqual(replay_json['Y_10'], 1.0)
        self.assertAlmostEqual(replay_json['Y_11'], 1.0)

        causal = json.loads((out / 'otome_chatter_stage0_causal_summary.json').read_text(encoding='utf-8'))
        cg = causal['conditional_gains']
        self.assertAlmostEqual(cg['S_00'], 1 / 3)
        self.assertAlmostEqual(cg['S_10'], 2 / 3)
        self.assertAlmostEqual(cg['S_11'], 1.0)
        self.assertAlmostEqual(cg['delta_omega_given_r0'], 1 / 3)
        self.assertAlmostEqual(cg['delta_r_given_omega1'], 1 / 3)
        self.assertTrue(causal['ladder_diffs']['B5_oracle_route_vs_bridge']['diagnostic_only'])
        self.assertAlmostEqual(causal['ladder_diffs']['B4_t4_clean_vs_t4']['diff'], 1 / 3)
        self.assertTrue(causal['native_gate']['gate_passed'])
        self.assertEqual(causal['replay_2x2']['paired_count'], 3)

        # CLI --stage0-summary standalone path also succeeds and writes causal summary.
        self.assertEqual(
            bench.main(['--stage0-summary', str(out), '--replay-2x2', str(out / 'otome_chatter_replay_2x2.json')]),
            0,
        )

    def test_periodic_repetition_loop_preserves_native_score_without_relaxing_system_or_short_cutoffs(self):
        path = self.write_json('locomo_loop.json', [dict(
            sample_id='conv-loop',
            conversation={'speaker_a': 'Melanie', 'speaker_b': 'Caroline',
                          'session_1_date_time': '2023-05-08',
                          'session_1': [dict(speaker='Melanie', dia_id='D1:1', text='I painted a sunset lake.')]},
            qa=[dict(category=1, question='What has Melanie painted?', answer='a sunset lake')],
        )])
        # (a) Short non-periodic length cutoff on native MUST block baseline_ready.
        short_dir = self.root / 'short_cutoff'
        def post_short(url, payload, **kw):
            is_nat = str(payload.get('session_id', '')).endswith(':native')
            if url.endswith('/ingest'):
                return dict(text='', telemetry={}, raw_json=dict(
                    active_rendered=[], structurer_ms=0, bridge_compile_ms=0,
                ))
            return dict(
                text='a sunset' if is_nat else 'a sunset lake',
                telemetry=dict(input_tokens=4),
                raw_json=dict(finish_reason='length' if is_nat else 'stop', prior_turn_history_chars=0,
                              notebook_accessed=False, notebook_injected_chars=0),
            )
        with patch.object(bench, 'http_post_stream_or_json', side_effect=post_short):
            bench.run_public_benchmark(bench='locomo', data_path=path, server_url='http://fixture',
                                       out_dir=short_dir, arms=('native', 'bridge_notebook'))
        g_short = bench.check_public_gate(short_dir, system_arm='bridge_notebook')
        self.assertFalse(g_short['baseline_ready'])
        self.assertFalse(g_short['gate_passed'])
        self.assertEqual(g_short['native_repetition_loop_count'], 0)

        # (b) Verified >=2000-char periodic loop on untruncated native preserves real S_native & blind score.
        cyc = '\n'.join(
            f'{idx}. Melanie painted a sunset lake scene with bright warm reflections over calm water.'
            for idx in range(1, 36)
        )
        self.assertGreaterEqual(len(cyc), 2000)
        self.assertTrue(bench._is_periodic_repetition_loop(cyc))
        nat_loop_dir = self.root / 'nat_loop'
        def post_nat_loop(url, payload, **kw):
            is_nat = str(payload.get('session_id', '')).endswith(':native')
            if url.endswith('/ingest'):
                return dict(text='', telemetry={}, raw_json=dict(
                    active_rendered=[], structurer_ms=0, bridge_compile_ms=0,
                ))
            return dict(
                text=cyc if is_nat else 'a sunset lake',
                telemetry=dict(input_tokens=4),
                raw_json=dict(finish_reason='length' if is_nat else 'stop', prior_turn_history_chars=0,
                              notebook_accessed=False, notebook_injected_chars=0),
            )
        with patch.object(bench, 'http_post_stream_or_json', side_effect=post_nat_loop):
            bench.run_public_benchmark(bench='locomo', data_path=path, server_url='http://fixture',
                                       out_dir=nat_loop_dir, arms=('native', 'bridge_notebook'))
        with patch.object(bench, 'grade_blind_three_votes', return_value=dict(
            calibration_passed=True,
            verdicts=[dict(id='candidate-0', passed=True), dict(id='candidate-1', passed=True)],
        )):
            bench.grade_public_with_blind_judge(nat_loop_dir)
        g_nat = bench.check_public_gate(nat_loop_dir, system_arm='bridge_notebook', require_blind=True)
        self.assertTrue(g_nat['baseline_ready'])
        self.assertEqual(g_nat['native_repetition_loop_count'], 1)
        self.assertGreater(g_nat['S_native'], 0.0)
        self.assertEqual(g_nat['blind_S_native'], 1.0)
        self.assertTrue(g_nat['gate_passed'])

        # (c) Identical periodic loop on bridge_notebook STILL scores 0.0 and fails check_public_gate.
        sys_loop_dir = self.root / 'sys_loop'
        def post_sys_loop(url, payload, **kw):
            is_nat = str(payload.get('session_id', '')).endswith(':native')
            if url.endswith('/ingest'):
                return dict(text='', telemetry={}, raw_json=dict(
                    active_rendered=[], structurer_ms=0, bridge_compile_ms=0,
                ))
            return dict(
                text='a sunset lake' if is_nat else cyc,
                telemetry=dict(input_tokens=4),
                raw_json=dict(finish_reason='stop' if is_nat else 'length', prior_turn_history_chars=0,
                              notebook_accessed=False, notebook_injected_chars=0),
            )
        with patch.object(bench, 'http_post_stream_or_json', side_effect=post_sys_loop):
            bench.run_public_benchmark(bench='locomo', data_path=path, server_url='http://fixture',
                                       out_dir=sys_loop_dir, arms=('native', 'bridge_notebook'))
        g_sys = bench.check_public_gate(sys_loop_dir, system_arm='bridge_notebook')
        self.assertEqual(g_sys['S_sys'], 0.0)
        self.assertEqual(g_sys['by_arm']['bridge_notebook']['non_complete_count'], 1)
        self.assertFalse(g_sys['gate_passed'])
