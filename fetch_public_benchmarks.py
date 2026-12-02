"""Standalone Colab VM downloader for pinned public memory benchmarks (Rolling Parametric Memory Bridge v2.0)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
from typing import Sequence

LONGMEMEVAL_REPO = 'xiaowu0162/longmemeval-cleaned'
LONGMEMEVAL_REV = '98d7416c24c778c2fee6e6f3006e7a073259d48f'
LONGMEMEVAL_FILE = 'longmemeval_s_cleaned.json'

MAB_REPO = 'ai-hyz/MemoryAgentBench'
MAB_REV = '7ea066982b140a19337e17e60d45d4076e042faf'
MAB_SPLITS: dict[str, tuple[str, str, str | None]] = {
    'mab_cr': ('data/Conflict_Resolution-00000-of-00001.parquet', 'mab_cr.jsonl', None),
    'mab_ar_lme': ('data/Accurate_Retrieval-00000-of-00001.parquet', 'mab_ar_lme.jsonl', 'longmemeval_s'),
}

PERSONA_REPO = 'bowen-upenn/PersonaMem-v2'
PERSONA_REV = 'ed956dea41521fc4499acbc63f966e0fd3c053ba'
PERSONA_CSV = 'benchmark/text/benchmark.csv'

DEFAULT_OUT_DIR = Path('/content/pubdata')
DEFAULT_PERSONA_SUBSET = Path(__file__).resolve().parent / 'pubbench_assets' / 'subset_persona_mem_v2_128k_40.json'
ALL_TARGETS = ('longmemeval_s', 'mab_cr', 'mab_ar_lme', 'personamem_v2')
ALIASES = {'all': ALL_TARGETS, 'mab': ('mab_cr', 'mab_ar_lme'), 'memory_agent_bench': ('mab_cr', 'mab_ar_lme')}


def load_persona_links(subset_path: Path) -> list[str]:
    if not subset_path.is_file():
        raise FileNotFoundError(f'Missing PersonaMem-v2 subset file: {subset_path}')
    raw = json.loads(subset_path.read_text(encoding='utf-8'))
    personas = raw.get('personas') if isinstance(raw, dict) else None
    if not isinstance(personas, list) or not personas:
        raise ValueError(f'Invalid PersonaMem-v2 subset JSON: {subset_path}')
    links: list[str] = []
    for item in personas:
        rel = str(item.get('chat_history_128k_link', '')).strip() if isinstance(item, dict) else ''
        if not rel or rel.startswith('/') or '..' in Path(rel).parts:
            raise ValueError(f'Invalid chat_history_128k_link in {subset_path}: {rel!r}')
        links.append(rel)
    return list(dict.fromkeys(links))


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


def fetch_longmemeval(out_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download
    sentinel = out_dir / f'.fetch_complete_lme_{LONGMEMEVAL_REV[:12]}'
    target = out_dir / LONGMEMEVAL_FILE
    if not (sentinel.is_file() and target.is_file()):
        hf_hub_download(LONGMEMEVAL_REPO, LONGMEMEVAL_FILE, repo_type='dataset', revision=LONGMEMEVAL_REV, local_dir=str(out_dir))
        if not target.is_file():
            raise RuntimeError(f'Expected downloaded file missing: {target}')
        sentinel.write_text(f'{LONGMEMEVAL_REV}\n', encoding='utf-8')
    print(f'[fetch_pub] longmemeval_s ready -> {target}', flush=True)
    return target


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


def fetch_personamem_v2(out_dir: Path, subset_path: Path) -> Path:
    from huggingface_hub import snapshot_download
    expected = [PERSONA_CSV, *load_persona_links(subset_path)]
    pm_dir = out_dir / 'personamem_v2'
    sentinel = pm_dir / f'.fetch_complete_{PERSONA_REV[:12]}'
    if not (sentinel.is_file() and all((pm_dir / rel).is_file() for rel in expected)):
        snapshot_download(PERSONA_REPO, repo_type='dataset', revision=PERSONA_REV, local_dir=str(pm_dir), allow_patterns=expected)
        missing = [rel for rel in expected if not (pm_dir / rel).is_file()]
        if missing:
            raise RuntimeError(f'Missing {len(missing)} PersonaMem-v2 files after download: {missing[:3]}')
        sentinel.write_text(f'{PERSONA_REV} files={len(expected)}\n', encoding='utf-8')
    print(f'[fetch_pub] personamem_v2 ready ({len(expected)} files) -> {pm_dir}', flush=True)
    return pm_dir


def resolve_targets(raw: Sequence[str]) -> list[str]:
    ordered = [name for item in (raw or ('all',)) for name in ALIASES.get(item, (item,))]
    bad = [name for name in ordered if name not in ALL_TARGETS]
    if bad:
        raise ValueError(f'Unknown target(s) {bad!r}; expected subset of {(*ALL_TARGETS, *ALIASES)}')
    return list(dict.fromkeys(ordered))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Fetch pinned public memory benchmarks into /content/pubdata.')
    ap.add_argument('targets', nargs='*', default=['all'], help='all, longmemeval_s, mab, mab_cr, mab_ar_lme, personamem_v2')
    ap.add_argument('--out-dir', type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument('--persona-subset', type=Path, default=DEFAULT_PERSONA_SUBSET)
    args = ap.parse_args(argv)
    if importlib.util.find_spec('hf_transfer') is not None:
        os.environ.setdefault('HF_HUB_ENABLE_HF_TRANSFER', '1')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for target in resolve_targets(args.targets):
        if target == 'longmemeval_s':
            fetch_longmemeval(args.out_dir)
        elif target in MAB_SPLITS:
            fetch_mab_split(args.out_dir, target)
        else:
            fetch_personamem_v2(args.out_dir, args.persona_subset)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
