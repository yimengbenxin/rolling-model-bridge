"""Standalone downloader for pinned MemoryAgentBench Conflict-Resolution Knowledge-Base corpora."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
from typing import Sequence

MAB_REPO = 'ai-hyz/MemoryAgentBench'
MAB_REV = '7ea066982b140a19337e17e60d45d4076e60d45d'[:40]
MAB_REV = '7ea066982b140a19337e17e60d45d4076e042faf'
MAB_SPLITS: dict[str, tuple[str, str, str | None]] = {
    'mab_cr': ('data/Conflict_Resolution-00000-of-00001.parquet', 'mab_cr.jsonl', None),
}

DEFAULT_OUT_DIR = Path('/content/pubdata')
ALL_TARGETS = ('mab_cr',)
ALIASES = {'all': ALL_TARGETS, 'mab': ALL_TARGETS, 'memory_agent_bench': ALL_TARGETS}


def parquet_to_jsonl(parquet_path: Path, dst_jsonl: Path, *, source_prefix: str | None = None) -> int:
    import pyarrow.parquet as pq
    rows = pq.read_table(parquet_path).to_pylist()
    if source_prefix is not None:
        rows = [r for r in rows if str((r.get('metadata') or {}).get('source') or '').startswith(source_prefix)]
    if not rows:
        raise RuntimeError(f'Zero rows matched source_prefix={source_prefix!r} in {parquet_path}')
    dst_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_jsonl.with_suffix('.jsonl.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    os.replace(tmp, dst_jsonl)
    return len(rows)


def fetch_mab_split(out_dir: Path, target_name: str) -> Path:
    from huggingface_hub import hf_hub_download
    parquet_rel, jsonl_name, source_prefix = MAB_SPLITS[target_name]
    sentinel = out_dir / f'.fetch_complete_{target_name}_{MAB_REV[:12]}'
    dst_jsonl = out_dir / jsonl_name
    if not (sentinel.is_file() and dst_jsonl.is_file()):
        pq_path = Path(hf_hub_download(MAB_REPO, parquet_rel, repo_type='dataset', revision=MAB_REV, local_dir=str(out_dir / '_mab_parquet')))
        n_rows = parquet_to_jsonl(pq_path, dst_jsonl, source_prefix=source_prefix)
        sentinel.write_text(f'{MAB_REV} rows={n_rows}\n', encoding='utf-8')
    print(f'[fetch_pub] {target_name} ready -> {dst_jsonl}', flush=True)
    return dst_jsonl


def resolve_targets(raw: Sequence[str]) -> list[str]:
    ordered = [name for item in (raw or ('all',)) for name in ALIASES.get(item, (item,))]
    bad = [name for name in ordered if name not in ALL_TARGETS]
    if bad:
        raise ValueError(f'Unknown target(s) {bad!r}; expected subset of {(*ALL_TARGETS, *ALIASES)}')
    return list(dict.fromkeys(ordered))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Fetch pinned MemoryAgentBench Conflict-Resolution KB into /content/pubdata.')
    ap.add_argument('targets', nargs='*', default=['mab_cr'], help='all, mab, memory_agent_bench, mab_cr')
    ap.add_argument('--out-dir', type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)
    if importlib.util.find_spec('hf_transfer') is not None:
        os.environ.setdefault('HF_HUB_ENABLE_HF_TRANSFER', '1')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for target in resolve_targets(args.targets):
        fetch_mab_split(args.out_dir, target)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
