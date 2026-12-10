from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import unittest
from unittest.mock import Mock, patch

from dsh_bridge.raw_notebook import RawSessionNotebook, run_notebook_assisted_turn
from rolling import sandbox_suites


@dataclass
class ModelResult:
    text: str


class RawSessionNotebookContracts(unittest.TestCase):
    def setUp(self):
        self.book = RawSessionNotebook()

    def tearDown(self):
        self.book.close()

    def append(self, msg, turn, speaker, text, stamp='2026-11-29T08:00:00+08:00'):
        return self.book.append_turn('workspace-a', msg, turn, speaker, stamp, text)

    def test_cjk_search_and_four_distinct_count_metrics(self):
        self.append('m1', 1, 'user', '宝宝，我好想你！')
        self.append('m2', 2, 'user', '宝宝我好想你！宝宝我好想你！宝宝我好想你！')
        self.append('m3', 3, 'user', '宝宝我好想你！')
        self.book.append_turn('workspace-b', 'cjk', 1, 'user', '2026-11-29T08:00:00+08:00', '今天宝宝我好想你')
        found = self.book.query('workspace-b', 'search', phrase='今天宝宝我好想你')
        self.assertEqual(found.matched_msg_ids, ('cjk',))
        exact = self.book.query('workspace-a', 'search', phrase='宝宝我好想你')
        self.assertEqual(exact.total_matches, 3)
        counted = self.book.query('workspace-a', 'count', phrase='宝宝我好想你')
        self.assertEqual((counted.literal_occurrences, counted.normalized_utterances,
                          counted.matched_messages, counted.whole_message_matches), (4, 5, 3, 0))
        self.assertIn('by_date:', counted.formatted_obs)

    def test_count_receipt_binds_requested_unit_rule_scope_and_watermark(self):
        self.append('u1', 1, 'Lee', 'ping pong ping pong!ping, pong.')
        self.append('a1', 1, 'assistant', 'ping pong')
        self.append('later', 2, 'Lee', 'ping pong')
        scope = dict(phrase='ping pong', speaker_ref='Lee', start_ts='2026-11-29', end_ts='2026-11-29',
                     before_turn_id=3, watermark=1)
        for rule, unit, expected in [('literal', 'literal', 2), ('literal', 'utterances', 1),
                                     ('normalized', 'literal', 3), ('normalized', 'utterances', 2),
                                     ('literal', 'messages', 1), ('normalized', 'whole_messages', 0)]:
            with self.subTest(rule=rule, unit=unit):
                receipt = self.book.query('workspace-a', 'count', **scope, count_unit=unit, match_rule=rule)
                self.assertEqual(receipt.selected_count, expected)
                self.assertEqual(receipt.query_binding, dict(phrase_span='ping pong', speaker='Lee',
                    time_window=['2026-11-29', '2026-11-29'], match_rule=rule, count_unit=unit,
                    watermark=1, coverage_status='complete'))
                self.assertIn(f'exact_count={expected} count_unit={unit} match_rule={rule}', receipt.formatted_obs)
                self.assertIn('speaker=Lee window=', receipt.formatted_obs)
                self.assertIn('coverage=complete watermark=1', receipt.formatted_obs)
        default = self.book.query('workspace-a', 'count', phrase='ping pong', speaker_ref='', before_turn_id=2)
        self.assertEqual(default.selected_count, 2)
        self.assertEqual(default.query_binding['watermark'], 2)
        self.assertEqual(default.query_binding['speaker'], 'ALL')
        for kwargs in (dict(count_unit='tokens'), dict(match_rule='fuzzy')):
            with self.assertRaises(ValueError): self.book.query('workspace-a', 'count', **kwargs)

    def test_echo_exclusion_before_turn_and_local_yesterday(self):
        self.append('u1', 1, 'user', '今天开会', '2026-11-30T08:00:00+08:00')
        self.append('a1', 1, 'assistant', '今天开会', '2026-11-30T08:00:01+08:00')
        self.append('u2', 2, 'user', '今天开会 昨天的记录', '2026-11-29T08:30:00Z')
        self.append('u3', 3, 'user', '今天的记录', '2026-11-29T16:00:00Z')
        excluded = self.book.query('workspace-a', 'count', phrase='今天开会', speaker_ref='user', before_turn_id=2)
        self.assertEqual(excluded.matched_messages, 1)
        yesterday = self.book.query('workspace-a', 'window', start_ts='昨天', reference_date='2026-11-30')
        self.assertEqual(yesterday.matched_msg_ids, ('u2',))
        self.append('may3', 4, 'user', '五月三日记录', '2026-05-03T14:30:00+08:00')
        self.append('may4', 5, 'user', '五月四日记录', '2026-05-04T00:00:00+08:00')
        self.assertEqual(self.book.query('workspace-a', 'window', start_ts='2026/5/3', end_ts='2026/5/3').matched_msg_ids, ('may3',))
        self.assertEqual(self.book.query('workspace-a', 'window', start_ts='2026/5/3', end_ts='2026-05-03T14:00:00+08:00').matched_msg_ids, ())

    def test_closure_edge_marks_superseded_message(self):
        self.append('old', 1, 'user', '旧规则')
        receipt = self.book.query('workspace-a', 'search', phrase='旧规则', closure_edges=({'turn_id': 1},))
        self.assertIn('[历史旧记录：该项后续已被更新或撤回，不可作为现行规定]', receipt.formatted_obs)

    def test_missing_terms_and_cjk_query_header(self):
        self.append('m1', 1, 'user', '颜色是蓝色。')
        receipt = self.book.query('workspace-a', 'search', phrase='LoCoMo Cat-5 未记录温度')
        self.assertIn('[原始记录核查：历史记录未出现词项', receipt.formatted_obs)
        self.assertIn('LoCoMo', receipt.formatted_obs)
        self.assertIn('LoCoMo', receipt.absent_terms)
        quiet = self.book.query('workspace-a', 'search', phrase='LoCoMo Cat-5 未记录温度', echo_absent_terms=False)
        self.assertEqual(quiet.absent_terms, '')

    def test_structured_assertions_and_dim2_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Structured assertions forbidden'):
            self.append('bad', 1, 'user', {'conflict_key': 'x'})
        with self.assertRaisesRegex(ValueError, 'Structured assertions forbidden'):
            self.append('bad-json', 1, 'user', json.dumps({'R': {}}))
        marker = 'synthetic dimension two marker'
        digest = sha256(marker.encode()).hexdigest()
        with patch.dict(sandbox_suites._DIM2_DIGESTS, {len(marker): {digest}}):
            with self.assertRaisesRegex(RuntimeError, 'Dimension 2'):
                self.append('dim2', 1, 'user', marker)

    def test_append_idempotence_and_transaction_rollback(self):
        self.assertTrue(self.append('same', 1, 'user', 'first'))
        self.assertFalse(self.append('same', 2, 'user', 'replacement'))
        with self.assertRaises(RuntimeError):
            with self.book.transaction():
                self.append('rollback', 2, 'user', 'temporary')
                raise RuntimeError('abort')
        receipt = self.book.query('workspace-a', 'search', phrase='temporary')
        self.assertEqual(receipt.total_matches, 0)

    def test_long_message_pages_continue_by_offset(self):
        text = 'start ' + ('原文片段' * 1500) + ' finish'
        self.append('long', 1, 'user', text)
        first = self.book.query('workspace-a', 'search', phrase='start')
        second = self.book.query('workspace-a', 'search', phrase='start', cursor=first.next_cursor)
        self.assertTrue(first.has_more)
        self.assertLessEqual(first.injected_chars, 4100)
        self.assertIn('[notebook_meta coverage=partial ', first.formatted_obs)
        self.assertIn('next_cursor=', first.formatted_obs)
        body_lines = [ln for ln in second.formatted_obs.splitlines() if not ln.startswith('[notebook_meta ')]
        self.assertTrue(body_lines and body_lines[-1].rstrip().endswith('finish'))
        self.assertIn('[notebook_meta coverage=complete total_matches=1 has_more=False next_cursor=null]',
                      second.formatted_obs)
        self.assertEqual(first.total_matches, second.total_matches)

    def test_later_record_is_deferred_whole_when_page_has_no_room(self):
        self.append('first', 1, 'user', 'needle first')
        self.append('second', 2, 'user', 'x' * 5000 + ' needle ' + 'y' * 5000)
        scope = dict(phrase='needle', order='earliest',
                     closure_edges=[dict(source_msg_id='second', slot=f'revoked-{i}') for i in range(400)])
        first = self.book.query('workspace-a', 'search', **scope)
        self.assertEqual(first.matched_msg_ids, ('first',))
        self.assertEqual(json.loads(first.next_cursor), ['second', 0])
        page = self.book.query('workspace-a', 'search', cursor=first.next_cursor, **scope)
        self.assertEqual(page.matched_msg_ids, ('second',))
        self.assertTrue(page.has_more)
        self.assertGreater(json.loads(page.next_cursor)[1], 5000)
        self.assertIn('needle', page.formatted_obs)

    def test_assisted_loop_binds_scope_and_passes_constructive_calls(self):
        self.append('m1', 1, 'user', '原始记录')
        responses = [ModelResult('<tool_call>query_raw_notebook</tool_call>'), ModelResult('答复')]
        seen = []
        def run(history):
            seen.append(history[:])
            return responses.pop(0)
        def parse(result):
            if result.text == '答复':
                return [{'type': 'text', 'text': result.text}]
            return [{'type': 'tool-call', 'name': 'query_raw_notebook',
                     'arguments': json.dumps({'mode': 'search', 'phrase': '原始记录'})}]
        result, receipts = run_notebook_assisted_turn(self.book, workspace_id='workspace-a',
            before_turn_id=2, closure_edges=(), run_step_fn=run, parse_output_fn=parse)
        self.assertEqual(result.text, '答复')
        self.assertEqual(len(receipts), 1)
        self.assertIn('原始记录', seen[1][-1]['content'])

        constructive = ModelResult('write/edit payload')
        result, receipts = run_notebook_assisted_turn(self.book, workspace_id='workspace-a',
            before_turn_id=2, closure_edges=(), run_step_fn=lambda _: constructive,
            parse_output_fn=lambda _: [{'type': 'tool-call', 'name': 'write', 'arguments': '{}'}])
        self.assertIs(result, constructive)
        self.assertEqual(receipts, [])

    def test_malformed_model_tool_args_and_hop_cap_recover_cleanly(self):
        self.append('m1', 1, 'user', '记录A')
        steps = [
            ModelResult('bad-args'),
            ModelResult('good-args'),
            ModelResult('over-cap'),
            ModelResult('最终回答'),
        ]
        histories = []
        def run(history):
            histories.append(list(history))
            return steps.pop(0)
        def parse(res):
            if res.text == 'bad-args':
                return [{'type': 'tool-call', 'name': 'query_raw_notebook', 'arguments': '{"query":"记录A"}'}]
            if res.text == 'good-args':
                return [{'type': 'tool-call', 'name': 'query_raw_notebook', 'arguments': '{"mode":"search","phrase":"记录A"}'}]
            if res.text == 'over-cap':
                return [{'type': 'tool-call', 'name': 'query_raw_notebook', 'arguments': '{"mode":"search","phrase":"记录A"}'}]
            return [{'type': 'text', 'text': res.text}]
        result, receipts = run_notebook_assisted_turn(
            self.book, workspace_id='workspace-a', before_turn_id=2,
            closure_edges=(), run_step_fn=run, parse_output_fn=parse, max_hops=2,
        )
        self.assertEqual(result.text, '最终回答')
        self.assertEqual(len(receipts), 1)
        self.assertIn('查询参数无效', histories[1][-1]['content'])
        self.assertIn('已达单轮上限', histories[3][-1]['content'])

    def test_qwen3_json_tool_call_and_truncated_notebook_xml_recovery(self):
        from dsh_bridge.raw_notebook import NOTEBOOK_TOOL_SCHEMA
        from dsh_bridge.tool_codec import parse_assistant_output

        self.append('m1', 1, 'user', 'Caroline moved from Sweden in 2019.')
        json_steps = [
            ModelResult('<tool_call>\n{"name": "query_raw_notebook", "arguments": {"mode": "search", "phrase": "Caroline"}}\n</tool_call>'),
            ModelResult('Sweden.'),
        ]
        result, receipts = run_notebook_assisted_turn(
            self.book, workspace_id='workspace-a', before_turn_id=2, closure_edges=(),
            run_step_fn=lambda _: json_steps.pop(0),
            parse_output_fn=lambda r: parse_assistant_output(r.text, [NOTEBOOK_TOOL_SCHEMA]),
        )
        self.assertEqual(result.text, 'Sweden.')
        self.assertEqual(len(receipts), 1)
        self.assertIn('Sweden', receipts[0].formatted_obs)

        trunc_steps = [
            ModelResult('<tool_call>\n<function=query_raw_noteb'),
            ModelResult('2019.'),
        ]
        seen_hist = []
        result2, receipts2 = run_notebook_assisted_turn(
            self.book, workspace_id='workspace-a', before_turn_id=2, closure_edges=(),
            run_step_fn=lambda h: (seen_hist.append(list(h)), trunc_steps.pop(0))[1],
            parse_output_fn=lambda r: parse_assistant_output(r.text, [NOTEBOOK_TOOL_SCHEMA]),
        )
        self.assertEqual(result2.text, '2019.')
        self.assertEqual(receipts2, [])
        self.assertIn('查询格式无效', seen_hist[1][-1]['content'])

        for raw in ('<tool_call><function=write>',
                    '<tool_call>{"name":"write","arguments":{"content":}}</tool_call>',
                    r'<tool_call>{"name":"write","arguments":{"content":"\q"}}</tool_call>'):
            bad_write = ModelResult(raw)
            run = Mock(return_value=bad_write)
            result3, receipts3 = run_notebook_assisted_turn(
                self.book, workspace_id='workspace-a', before_turn_id=2, closure_edges=(),
                run_step_fn=run,
                parse_output_fn=lambda r: parse_assistant_output(r.text, [NOTEBOOK_TOOL_SCHEMA]),
            )
            self.assertIs(result3, bad_write)
            self.assertEqual(receipts3, [])
            self.assertEqual(run.call_count, 1)

        from pathlib import Path
        nb_src = (Path(__file__).parent / 'raw_notebook.py').read_text(encoding='utf-8')
        self.assertNotIn('<function=', nb_src)
        self.assertNotIn('<think>', nb_src)

    def test_multi_hop_centered_slice_speaker_date_today_atom_closure_and_echo_toggle(self):
        self.append('u1', 1, 'user', '宝宝我好想你！宝宝我好想你！', '2026-12-07T09:00:00+08:00')
        self.append('a1', 1, 'assistant', '宝宝我好想你', '2026-12-07T09:01:00+08:00')
        self.append('u2', 2, 'user', '今天的计划是去东京', '2026-12-08T10:00:00+08:00')
        long_chunk = ('filler text ' * 680) + 'TARGET_NEEDLE_8K' + (' trailing pad' * 260)
        self.append('long8k', 3, 'user', long_chunk, '2026-12-08T11:00:00+08:00')

        today = self.book.query('workspace-a', 'window', start_ts='今天', reference_date='2026-12-08T13:00:00+08:00')
        self.assertEqual(today.matched_msg_ids, ('u2',))
        self.assertEqual(json.loads(today.next_cursor), ['long8k', 0])
        lme_ref = self.book.query('workspace-a', 'window', start_ts='yesterday', reference_date='2026/12/08 (Tue) 13:00')
        self.assertEqual(lme_ref.matched_msg_ids, ('u1', 'a1'))
        counted = self.book.query('workspace-a', 'count', phrase='宝宝我好想你', start_ts='yesterday',
                                  reference_date='2026-12-08T13:00:00+08:00')
        self.assertEqual(counted.by_speaker_date, {
            'user': {'2026-12-07': [2, 2, 1, 0]},
            'assistant': {'2026-12-07': [1, 1, 1, 1]},
        })
        self.assertIn('by_speaker_date:', counted.formatted_obs)

        centered = self.book.query('workspace-a', 'search', phrase='TARGET_NEEDLE_8K')
        self.assertIn('TARGET_NEEDLE_8K', centered.formatted_obs)
        self.assertIn('[slice_offset=', centered.formatted_obs)
        self.assertIn('[notebook_meta coverage=', centered.formatted_obs)
        self.assertLessEqual(centered.injected_chars, 4100)

        quiet = self.book.query('workspace-a', 'search', phrase='NONEXISTENT_XYZ 东京', echo_absent_terms=False)
        self.assertNotIn('未出现词项', quiet.formatted_obs)
        norm_q = self.book.query('workspace-a', 'search', phrase='NONEXISTENT_XYZ 东京', match_rule='normalized')
        self.assertIn('NONEXISTENT_XYZ', norm_q.formatted_obs)
        noisy = self.book.query('workspace-a', 'search', phrase='NONEXISTENT_XYZ 东京', echo_absent_terms=True)
        self.assertIn('NONEXISTENT_XYZ', noisy.formatted_obs)

        self.book.append_turn('workspace-a', 'm-may8', 4, 'Caroline', '7:55 am on 8 May, 2023',
                              'We went camping by the mountain lake.')
        self.book.append_turn('workspace-a', 'm-img', 4, 'Caroline', '7:55 am on 8 May, 2023',
                              'four clay dinosaurs on a table', source_kind='image_caption')
        self.book.append_turn('workspace-a', 'm-pet-q', 5, 'Melanie', '8:00 am on 9 May, 2023',
                              'Do you have any pets at home?')
        self.book.append_turn('workspace-a', 'm-pet-a', 6, 'Caroline', '8:01 am on 9 May, 2023',
                              'Yup, I do — Oscar, my guinea pig.')
        may_hit = self.book.query('workspace-a', 'search', phrase='Caroline camped', match_rule='normalized')
        self.assertIn('m-may8', may_hit.matched_msg_ids)
        self.assertNotIn('未出现词项', may_hit.formatted_obs)
        self.assertIn('2023-05-08T07:55:00+08:00', may_hit.formatted_obs)
        self.assertNotIn('2023-05-07', may_hit.formatted_obs)
        pet_hit = self.book.query('workspace-a', 'search', phrase='pets at home', match_rule='normalized')
        self.assertIn('Oscar, my guinea pig', pet_hit.formatted_obs)
        self.assertEqual(pet_hit.total_matches, 1)
        img_hit = self.book.query('workspace-a', 'search', phrase='Caroline dinosaurs', match_rule='normalized')
        self.assertIn('[shared image: four clay dinosaurs on a table]', img_hit.formatted_obs)

        edges = ({'source_msg_id': 'u2', 'slot': 'plan:city', 'atom_id': 'atom-1'},)
        annotated = self.book.query('workspace-a', 'window', start_ts='today',
                                    reference_date='2026-12-08', closure_edges=edges)
        self.assertIn('[版本状态：本条记录中关联项 plan:city 后续已被更新或撤回]', annotated.formatted_obs)
        self.assertNotIn('[历史旧记录：', annotated.formatted_obs)

        # >2 hops (default max_hops=6) and host reference_date forwarding.
        hop_calls = [
            ModelResult('call-1'), ModelResult('call-2'), ModelResult('call-3'),
            ModelResult('call-4'), ModelResult('done'),
        ]
        def parse_hops(res):
            if res.text == 'done':
                return [{'type': 'text', 'text': 'done'}]
            return [{'type': 'tool-call', 'name': 'query_raw_notebook',
                     'arguments': json.dumps({'mode': 'count', 'phrase': '宝宝我好想你', 'start_ts': '昨天'})}]
        final_res, hop_receipts = run_notebook_assisted_turn(
            self.book, workspace_id='workspace-a', before_turn_id=10, closure_edges=(),
            run_step_fn=lambda _: hop_calls.pop(0), parse_output_fn=parse_hops,
            reference_date='2026-12-08T13:00:00+08:00',
        )
        self.assertEqual(final_res.text, 'done')
        self.assertEqual(len(hop_receipts), 4)
        self.assertEqual(hop_receipts[0].by_speaker_date['user']['2026-12-07'], [2, 2, 1, 0])

        # Normalized absent-term check flags absent proper entities (Dr. Johnson / Peter) without false-flagging lowercase synonyms.
        syn_hit = self.book.query('workspace-a', 'search', phrase='Caroline camped current speech', match_rule='normalized')
        self.assertNotIn('未出现词项', syn_hit.formatted_obs)
        prop_miss = self.book.query('workspace-a', 'search', phrase='Caroline camped Peter', match_rule='normalized')
        self.assertIn('Peter', prop_miss.formatted_obs)
        self.assertIn('[原始记录核查：历史记录未出现词项', prop_miss.formatted_obs)
        self.assertIn('] Caroline: We went camping by the mountain lake.', may_hit.formatted_obs)
        from pathlib import Path
        self.assertLessEqual(len((Path(__file__).parent / 'raw_notebook.py').read_text(encoding='utf-8').splitlines()), 200)

    def test_english_month_fts_lookup_and_readable_date_label(self):
        self.book.append_turn('workspace-a', 'm-may1', 1, 'Caroline', '2022-05-01T13:00:00+08:00',
                              'We hiked up the ridge trail.')
        for phrase in ('1 May, 2022', 'May'):
            with self.subTest(phrase=phrase):
                hit = self.book.query('workspace-a', 'search', phrase=phrase, match_rule='normalized')
                self.assertIn('m-may1', hit.matched_msg_ids)
                self.assertNotIn('未出现词项', hit.formatted_obs)
                self.assertIn('(Sun, 01 May 2022)', hit.formatted_obs)
                self.assertIn('2022-05-01T13:00:00+08:00', hit.formatted_obs)
        miss = self.book.query('workspace-a', 'search', phrase='November', match_rule='normalized')
        self.assertIn('未出现词项', miss.formatted_obs)
        self.assertIn('November', miss.formatted_obs)

    def test_receipt_sufficient_contract_and_live_receipts_out(self):
        self.append('m1', 1, 'user', 'alpha token 6101', '2026-12-07T09:00:00+08:00')
        self.append('long', 5, 'user', 'paged ' + ('原文片段' * 1500) + ' tail', '2026-12-07T10:00:00+08:00')
        # count: complete receipt is always sufficient (even when count is 0)
        self.assertTrue(self.book.query('workspace-a', 'count', phrase='alpha').sufficient)
        zero_cnt = self.book.query('workspace-a', 'count', phrase='absent_phrase')
        self.assertEqual(zero_cnt.selected_count, 0)
        self.assertTrue(zero_cnt.sufficient)
        self.assertEqual(zero_cnt.absent_terms, '')
        # search: 0-hit -> False; complete hit -> True; partial paginated -> False until final page -> True
        self.assertFalse(self.book.query('workspace-a', 'search', phrase='absent_phrase').sufficient)
        self.assertTrue(self.book.query('workspace-a', 'search', phrase='alpha').sufficient)
        page1 = self.book.query('workspace-a', 'search', phrase='paged')
        self.assertTrue(page1.has_more)
        self.assertFalse(page1.sufficient)
        page2 = self.book.query('workspace-a', 'search', phrase='paged', cursor=page1.next_cursor)
        self.assertFalse(page2.has_more)
        self.assertTrue(page2.sufficient)
        # window: empty window -> False; non-empty complete window -> True
        self.assertFalse(self.book.query('workspace-a', 'window', start_ts='2025-01-01', end_ts='2025-01-02').sufficient)
        self.assertTrue(self.book.query('workspace-a', 'window', start_ts='2026-12-07', end_ts='2026-12-07', before_turn_id=2).sufficient)
        # run_notebook_assisted_turn populates receipts_out BEFORE Hop-2 run_step_fn runs
        live_receipts, seen_sufficient = [], []
        replies = [ModelResult('call'), ModelResult('final')]
        def _step(_history):
            seen_sufficient.append(any(r.sufficient for r in live_receipts))
            return replies.pop(0)
        def _parse(res):
            if res.text == 'call':
                return [{'type': 'tool-call', 'name': 'query_raw_notebook',
                         'arguments': json.dumps({'mode': 'search', 'phrase': 'alpha'})}]
            return [{'type': 'text', 'text': res.text}]
        final_res, returned = run_notebook_assisted_turn(
            self.book, workspace_id='workspace-a', before_turn_id=2, closure_edges=(),
            run_step_fn=_step, parse_output_fn=_parse, receipts_out=live_receipts,
        )
        self.assertEqual(final_res.text, 'final')
        self.assertIs(returned, live_receipts)
        self.assertEqual(seen_sufficient, [False, True])


if __name__ == '__main__':
    unittest.main()
