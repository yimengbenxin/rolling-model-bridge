"""Calibrate three blind judges and grade anonymous benchmark answers."""

import json
from pathlib import Path
import random
import tempfile
from typing import Callable
import urllib.error

from dsh_bridge.tasks import SUITE_BY_ID


def grade_blind_three_votes(items: list[dict], out_dir: Path) -> dict:
    """Grade anonymous {id, q, required, alternatives, errors, answer} rows after calibration."""
    from v5.eco_api import grade_strict, strict_request
    from dsh_bridge.benchmark_runner import trash_path
    from v5.eco_api import dispatch
    from slot.native_gauge import calibration_controls, judge_client, strict_majority

    controls = calibration_controls()
    queue = random.Random(59).sample(items, len(items))
    control_jobs = [(c['item'], c['answer']) for c in controls]
    probe_jobs = [(dict(row, id=f'blind-{index:04d}'), row['answer']) for index, row in enumerate(queue)]
    out_dir.mkdir(parents=True, exist_ok=True)
    votes_dir = Path(tempfile.mkdtemp(prefix='blind-votes-', dir=out_dir))
    def judge(jobs, clients):
        points = [strict_request(*job)['payload']['key_points'] for job in jobs]
        ballots = []
        for backend, client in clients:
            for attempt in range(3):
                try:
                    scores = dispatch(grade_strict, jobs, {backend: client}, workers={backend: 8})
                    break
                except (TimeoutError, ConnectionError, OSError, urllib.error.URLError) as exc:
                    if (attempt == 2 or isinstance(exc, urllib.error.HTTPError)
                            and exc.code not in (429, 500, 502, 503, 504)):
                        raise
            ballots.append([
                {str(p['id']): p['point'] in score['required_hits' if p['role'] == 'required' else 'errors_triggered']
                 for p in row} for row, score in zip(points, scores, strict=True)
            ])
        return [strict_majority(row, list(votes)) for row, votes in zip(points, zip(*ballots, strict=True), strict=True)]

    try:
        clients = [judge_client(votes_dir / str(vote), 'flash') for vote in range(1, 4)]
        calibration = [dict(id=c['id'], matched=vote['passed'] == c['passed'] and vote['covered'] == c['covered'])
                       for c, vote in zip(controls, judge(control_jobs, clients), strict=True)]
        result = dict(judge='deepseek-v4.1-flash', votes=3, calibration=calibration,
                      calibration_passed=all(c['matched'] for c in calibration))
        if result['calibration_passed']:
            result['verdicts'] = [dict(id=row['id'], **verdict)
                                  for row, verdict in zip(queue, judge(probe_jobs, clients), strict=True)]
        else:
            result['error_code'] = 'JUDGE_CALIBRATION_FAILED'
    finally:
        trash_path(votes_dir)
    (out_dir / 'graded_summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n',
                                                 encoding='utf-8')
    return result


def longmem_judge_items(report: dict, probes_fn: Callable) -> list[dict]:
    if not report.get('benchmark_completed'):
        raise ValueError('Complete the long-memory benchmark before grading')
    items = []
    for count, point in report['checkpoints'].items():
        specs = {spec['id']: spec for spec in probes_fn(point['seal_wax'], point['max_bench_hours'])}
        for source, arms in (('canonical', point['arms']), ('paraphrase', point.get('paraphrase_probes', {}))):
            for arm, scores in arms.items():
                rows = {row['id']: row for row in scores['probes']}
                if len(rows) != len(scores['probes']) or (source == 'canonical' and rows.keys() != specs.keys()):
                    raise ValueError(f'Missing, duplicate, or unknown probe IDs for {count}/{arm}/{source}')
                for probe_id, row in rows.items():
                    spec = specs[probe_id] if source == 'canonical' else row.get('spec')
                    if spec is None:
                        raise ValueError(f'Missing grading spec for paraphrase probe {probe_id}')
                    prefix = f'{count}/{arm}' if source == 'canonical' else f'{count}/{arm}/paraphrase'
                    items.append(dict(id=f'{prefix}/{probe_id}', q=spec['q'], answer=row['answer'],
                                      required=[label for label, _ in spec['required']],
                                      alternatives=[[] for _ in spec['required']],
                                      errors=[label for label, _ in spec['errors']]))
    return items


def dsh_summary_judge_items(path: Path) -> list[dict]:
    suites = json.loads(path.read_text(encoding='utf-8'))['suites']
    items = []
    for suite_id, arms in suites.items():
        suite = SUITE_BY_ID.get(suite_id)
        if suite is None:
            raise ValueError(f'Unknown benchmark suite {suite_id!r}')
        for arm in ('standard', 'bridge'):
            if arm not in arms:
                continue
            answers = {row['probe_id']: row['answer'] for row in arms[arm]['write_probe_logs']}
            for probe in suite.write_probes:
                required = [label for label, _ in probe.expected_patterns]
                evidence = '\n'.join(f'{label} = {pattern}'
                                     for label, pattern in (*probe.expected_patterns, *probe.forbidden_patterns))
                items.append(dict(id=f'{suite_id}/{arm}/{probe.probe_id}', q=probe.question,
                                  answer=answers[probe.probe_id], required=required,
                                  alternatives=[[] for _ in required],
                                  errors=[label for label, _ in probe.forbidden_patterns], grading_evidence=evidence))
            filename = suite.deliverable.target_filename
            workspace = path.parent.resolve() / 'workspaces' / arm / suite_id
            target = (workspace / filename).resolve()
            if not target.is_relative_to(workspace):
                raise ValueError('Deliverable path escapes its benchmark workspace')
            answer = target.read_text(encoding='utf-8', errors='replace') if target.is_file() else ''
            required = [*(f'Include a DOM element with id {dom_id}' for dom_id in suite.deliverable.required_ids),
                        *(label for label, _ in suite.deliverable.required_patterns)]
            errors = [label for label, _ in suite.deliverable.forbidden_old_values]
            if suite.deliverable.forbid_external_cdn:
                errors.append('Uses an external CDN or a runtime network dependency')
            evidence = '\n'.join(f'{label} = {pattern}' for label, pattern in
                                 (*suite.deliverable.required_patterns, *suite.deliverable.forbidden_old_values))
            items.append(dict(id=f'{suite_id}/{arm}/deliverable', q=f'Produce {filename} for {suite.title}.',
                              answer=answer, required=required, alternatives=[[] for _ in required],
                              errors=errors, grading_evidence=evidence))
    if not items:
        raise ValueError('Comparison summary contains no completed suites')
    return items
