from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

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

    def test_echo_exclusion_before_turn_and_local_yesterday(self):
        self.append('u1', 1, 'user', '今天开会', '2026-11-30T08:00:00+08:00')
        self.append('a1', 1, 'assistant', '今天开会', '2026-11-30T08:00:01+08:00')
        self.append('u2', 2, 'user', '今天开会 昨天的记录', '2026-11-29T08:30:00Z')
        self.append('u3', 3, 'user', '今天的记录', '2026-11-29T16:00:00Z')
        excluded = self.book.query('workspace-a', 'count', phrase='今天开会', speaker_ref='user', before_turn_id=2)
        self.assertEqual(excluded.matched_messages, 1)
        yesterday = self.book.query('workspace-a', 'window', start_ts='昨天', reference_date='2026-11-30')
        self.assertEqual(yesterday.matched_msg_ids, ('u2',))

    def test_closure_edge_marks_superseded_message(self):
        self.append('old', 1, 'user', '旧规则')
        receipt = self.book.query('workspace-a', 'search', phrase='旧规则', closure_edges=({'turn_id': 1},))
        self.assertIn('[历史旧记录：该项后续已被更新或撤回，不可作为现行规定]', receipt.formatted_obs)

    def test_missing_terms_and_cjk_query_header(self):
        self.append('m1', 1, 'user', '颜色是蓝色。')
        receipt = self.book.query('workspace-a', 'search', phrase='LoCoMo Cat-5 未记录温度')
        self.assertIn('[原始记录核查：历史记录未出现词项', receipt.formatted_obs)
        self.assertIn('LoCoMo', receipt.formatted_obs)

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
        self.assertTrue(second.formatted_obs.rstrip().endswith('finish'))
        self.assertEqual(first.total_matches, second.total_matches)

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

        bad_write = ModelResult('<tool_call><function=write>')
        result3, receipts3 = run_notebook_assisted_turn(
            self.book, workspace_id='workspace-a', before_turn_id=2, closure_edges=(),
            run_step_fn=lambda _: bad_write,
            parse_output_fn=lambda r: parse_assistant_output(r.text, [NOTEBOOK_TOOL_SCHEMA]),
        )
        self.assertIs(result3, bad_write)
        self.assertEqual(receipts3, [])

        from pathlib import Path
        nb_src = (Path(__file__).parent / 'raw_notebook.py').read_text(encoding='utf-8')
        self.assertNotIn('<function=', nb_src)
        self.assertNotIn('<think>', nb_src)


if __name__ == '__main__':
    unittest.main()
