#!/bin/bash
# Rolling Parametric Memory Bridge v2.0 Colab 96GB G4 环境准备（全预编译二进制轮子 + 官方 Node 24.22.3 与 @deepseek-ai/dsh@0.2.2-rc.5 本机回环运行时）
set -euo pipefail
PY=/content/qwen27b/bin/python
NODE_DIR=/content/node24
DSH_DIR=/content/dsh-runtime
NODE_VER="v24.22.3"
NODE_SHA256="4f2b175a6d53a5c617a80dba2676238a0688cef28c6da4eba35c7d844e66fcfb"
NODE_URL="https://nodejs.org/dist/${NODE_VER}/node-${NODE_VER}-linux-x64.tar.xz"

mkdir -p /content/.trash
archive_path() {
  local target="$1"
  if [ -e "$target" ] || [ -L "$target" ]; then
    mv "$target" "/content/.trash/$(basename "$target").$(date +%s).$$"
  fi
}

if [ ! -x "$PY" ] || ! "$PY" -c "import torch, transformers, sentencepiece; assert tuple(map(int, transformers.__version__.split('.')[:2])) >= (5, 22)" >/dev/null 2>&1; then
  pip -q install uv
  archive_path /content/qwen27b
  uv venv -q -p 3.11 /content/qwen27b
  uv pip install --python "$PY" -q --only-binary :all: torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python "$PY" -q --only-binary :all: \
    transformers==5.22.2 accelerate safetensors tokenizers huggingface_hub hf_transfer sentencepiece pyyaml einops
fi
"$PY" -c "import torch, transformers; print('[setup_27b] py ready', torch.__version__, transformers.__version__)"

if [ ! -x "$NODE_DIR/bin/node" ]; then
  archive_path /content/node24.tar.xz
  archive_path "$NODE_DIR"
  curl -fsSL --max-time 120 "$NODE_URL" -o /content/node24.tar.xz
  echo "${NODE_SHA256}  /content/node24.tar.xz" | sha256sum -c -
  mkdir -p "$NODE_DIR"
  tar -xJf /content/node24.tar.xz -C "$NODE_DIR" --strip-components=1
  archive_path /content/node24.tar.xz
fi
export PATH="$NODE_DIR/bin:$PATH"

if [ ! -x "$DSH_DIR/node_modules/.bin/dsh" ]; then
  archive_path "$DSH_DIR"
  mkdir -p "$DSH_DIR"
  cat > "$DSH_DIR/package.json" <<'PKG'
{"name":"dsh-local-runtime","private":true,"type":"module","dependencies":{"@deepseek-ai/dsh":"0.2.2-rc.5"}}
PKG
  npm install --prefix "$DSH_DIR" --no-audit --no-fund --loglevel=error
fi
echo "[setup_27b] node=$(node -v) dsh=$("$DSH_DIR/node_modules/.bin/dsh" --version)"
