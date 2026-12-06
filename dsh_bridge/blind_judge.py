"""Calibrate three blind judges and grade anonymous Knowledge-Base benchmark answers."""

from __future__ import annotations

from datetime import date
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter
import urllib.error


def trash_path(path: Path | str) -> None:
    """Move a temporary file or directory to OS Trash instead of unlinking directly."""
    p = Path(path)
    if not p.exists() and not p.is_symlink():
        return
    if sys.platform == 'darwin' and Path('/usr/bin/trash').exists():
        subprocess.run(['/usr/bin/trash', str(p)], check=True)
    elif gio := shutil.which('gio'):
        subprocess.run([gio, 'trash', str(p)], check=True)
    else:
        dst = Path.home() / '.trash' / date.today().isoformat()
        dst.mkdir(parents=True, exist_ok=True)
        target = dst / p.name
        if target.exists():
            target = dst / f'{p.name}-{os.getpid()}-{int(perf_counter() * 1e6)}'
        shutil.move(str(p), str(target))


def grade_blind_three_votes(items: list[dict], out_dir: Path) -> dict:
    """Grade anonymous {id, q, required, alternatives, errors, answer} rows after calibration."""
    from v5.eco_api import dispatch, grade_strict, strict_request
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
