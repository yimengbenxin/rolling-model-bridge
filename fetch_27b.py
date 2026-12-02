"""Rolling Parametric Memory Bridge v2.0：按固定修订下载官方 Qwen/Qwen3.8-27B（及可选 BAAI/bge-m3）至 /content/models 并写完成哨兵。"""
import os
from pathlib import Path
import sys
from huggingface_hub import snapshot_download

os.environ.setdefault('HF_HUB_ENABLE_HF_TRANSFER', '1')
M = Path('/content/models')
mode = sys.argv[1] if len(sys.argv) > 1 else 'qwen_only'

qwen_dir = M / 'Qwen3.8-27B'
if not (qwen_dir / '.fetch_complete_37561816e66b').is_file():
    snapshot_download('Qwen/Qwen3.8-27B', revision='37561816e66b5b9153b1b64c10968c18c1e6f4a0', local_dir=str(qwen_dir))
    (qwen_dir / '.fetch_complete_37561816e66b').write_text('37561816e66b5b9153b1b64c10968c18c1e6f4a0\n', encoding='utf-8')

if mode == 'qwen_bge':
    bge_dir = M / 'bge-m3'
    if not (bge_dir / '.fetch_complete_5617a9f61b02').is_file():
        snapshot_download(
            'BAAI/bge-m3',
            revision='5617a9f61b028005a4858fdac845db406aefb181',
            local_dir=str(bge_dir),
            allow_patterns=[
                '*.json', 'pytorch_model.bin', 'sentencepiece.bpe.model',
                'colbert_linear.pt', 'sparse_linear.pt', 'tokenizer*',
            ],
        )
        (bge_dir / '.fetch_complete_5617a9f61b02').write_text('5617a9f61b028005a4858fdac845db406aefb181\n', encoding='utf-8')
print('[fetch_27b] fetched', mode, flush=True)
