#!/bin/bash
# Single runtime environment authority (colab-setup-env-v2):
# Inputs: PY (default /content/qwen27b/bin/python), SETUP_NEED_NODE (0|1, default 1), SETUP_INSTALL_FLA (0|1, default 1)
# Outputs: Python 3.11 venv with torch==2.8.0+cu128, transformers==5.22.2, pyarrow, einops; optional fla==0.5.1; optional Node 24.22.3 + dsh@0.2.2-rc.5
set -euo pipefail

PY="${PY:-/content/qwen27b/bin/python}"
VENV_DIR="$(dirname "$(dirname "$PY")")"
SETUP_NEED_NODE="${SETUP_NEED_NODE:-1}"
SETUP_INSTALL_FLA="${SETUP_INSTALL_FLA:-1}"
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

command -v uv >/dev/null 2>&1 || pip -q install uv
if [ ! -x "$PY" ] || ! "$PY" -c "import torch, transformers, sentencepiece, pyarrow, einops; assert tuple(map(int, transformers.__version__.split('.')[:2])) >= (5, 22)" >/dev/null 2>&1; then
  archive_path "$VENV_DIR"
  uv venv -q -p 3.11 "$VENV_DIR"
  uv pip install --python "$PY" -q --only-binary :all: torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python "$PY" -q --only-binary :all: \
    transformers==5.22.2 accelerate safetensors tokenizers huggingface_hub hf_transfer sentencepiece pyyaml einops pyarrow
fi
"$PY" -c "import torch, transformers, pyarrow; print('[setup_27b] py ready', torch.__version__, transformers.__version__, pyarrow.__version__)"

if [ "$SETUP_INSTALL_FLA" = "1" ]; then
  if ! "$PY" -c "import fla, fla.ops.gated_delta_rule; assert fla.__version__ == '0.5.1'" >/dev/null 2>&1; then
    uv pip install --python "$PY" -q --no-deps flash-linear-attention==0.5.1 fla-core==0.5.1
  fi
  "$PY" -c "import fla, fla.ops.gated_delta_rule; print('[setup_27b] fla=' + str(fla.__version__))"
fi

if [ "$SETUP_NEED_NODE" = "1" ]; then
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
  NODE_ACTUAL="$(node -v)"
  DSH_ACTUAL="$("$DSH_DIR/node_modules/.bin/dsh" --version)"
  [ "$NODE_ACTUAL" = "$NODE_VER" ] || { echo "[setup_27b] unexpected node=${NODE_ACTUAL}" >&2; exit 1; }
  echo "[setup_27b] node=${NODE_ACTUAL} dsh=${DSH_ACTUAL}"
fi
