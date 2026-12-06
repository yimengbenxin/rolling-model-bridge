# Rolling Parametric Memory Bridge (Model Bridge) / 滚动参数记忆桥（模型桥）

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24688731.svg)](https://doi.org/10.5281/zenodo.24688731)
[![Version DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24871789.svg)](https://doi.org/10.5281/zenodo.24871789)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)

**Title / 论文与项目名称:** *Rolling Parametric Memory Bridge (Model Bridge): Non-Commutative Conformal Weight Modulation for Million-Token Enterprise Structured Knowledge Bases on Frozen Backbones* / 《滚动参数记忆桥（模型桥）：面向百万词元企业结构化断言知识库的非交换保形门控与零重训权重调制》（Version 2.1 · Enterprise Knowledge-Base Edition）  
**Author / 作者:** Yichun Wen (文乙纯, Independent Researcher)  
**Contact / 学术联系邮箱:** [a386662619@gmail.com](mailto:a386662619@gmail.com)  
**Preprint Concept DOI (Always Resolves to Latest):** [https://doi.org/10.5281/zenodo.24688731](https://doi.org/10.5281/zenodo.24688731)  
**Version 2.1 DOI (Enterprise Knowledge-Base Edition):** [https://doi.org/10.5281/zenodo.24871789](https://doi.org/10.5281/zenodo.24871789)  
**Repository:** `https://github.com/yimengbenxin/rolling-model-bridge`

---

## Why "Model Bridge"? / 为什么叫「模型桥（模型桥）」？

- **中文命名本源：** 「**模型桥（Model Bridge）**」是架设在**人类自然语言**与**模型参数权重**之间的一座桥梁。在传统上下文窗口与检索增强范式中，人类总结的企业制度与业务经验只能作为临时文本词元停留在提示词窗口里，无法直接改变冻结底座的权重计算；而通过「模型桥」这一独立外挂于完全冻结底座之上的参数化知识器官，各**使用企业**无需任何梯度训练，即可在业务提问到达之前，将自然语言及其背后的因果根因分析、显隐作用域权重与双时态规范修订链闭式编译写入低秩前向调制空间——底座权重一字不改，在线规范提示词占用恒为 `0`。
- **Origin of the Name (English):** **Model Bridge** is a structural bridge erected directly between **human natural language** and the **parametric weight space** of a large language model. Rather than leaving institutional manuals as transient prompt-window tokens or mutating shared weights via per-tenant gradient fine-tuning, Model Bridge mounts onto an unmodified **Model Provider** frozen backbone so each **Deploying Enterprise** compiles causal organizational assertions closed-form into reversible low-rank forward weight modulations prior to any user query (`0` online rulebook context tokens).

---

## Scope of This Repository (Pure Enterprise Structured Knowledge-Base Edition)

This repository contains **exclusively the Enterprise Structured-Assertion Knowledge Base modules** of Rolling Parametric Memory Bridge (Version 2.1). Streaming replacement of open-ended conversational chitchat history and verbatim dialogue log archival are decoupled into a separate research track and are intentionally excluded from this release.

### Core Architectural Highlights

1. **Zero-Retraining Frozen Backbones & Megabyte-Scale Enterprise Payloads:** A centralized **Model Provider** runs a one-time ~52-second synthetic bilingual calibration to produce one read-only shared orthogonal basis (`62.31 MB` / `59.42 MiB` on `Qwen3-4B-Instruct-2507`; `196.49 MB` / `187.39 MiB` on the 64-layer 3:1 hybrid Gated-DeltaNet/GQA `Qwen3.8-27B`), while each **Deploying Enterprise** compiles active rules closed-form in milliseconds into `311–550 B/rule` value payloads (`10.5–63.5 MB` including pre-warmed gate keys for `3,000–10,000` rules / `1M` equivalent source tokens).
2. **Two-Stage Causal Conditionality & Canonically Cycle-Checked Bitemporal DAG ($\Omega$):** Prior to user queries ($t_{\text{publish}}(S) < t_{\text{arr}}(x_q)$, enforced via `HTTP 409`), candidate norms undergo Stage-1 root-cause conditionality logging (`iff`, `sufficient`, `necessary`, `contextual`) and Stage-2 explicit/implicit positive scope weighting, retaining unparsed or low-evidence blocks as low-weight `unknowable` candidates and resolving revisions via $\Omega$ with $O(|V_\kappa|+|E_\kappa|)$ key-local revocation.
3. **Register-Orthogonalized Multi-Scale Gate & Per-Slot Radial Reference Floors ($\gamma_u$):** Strips cross-lingual register shift via translation-difference projector $P_\perp$ followed by contrastive entry $W_{\text{in}}$, pairing multi-scale user windows with workspace-conditioned per-slot reference floors that guarantee **exact $\Delta\gamma_u = 0.0$ threshold invariance** (`0/500` false triggers on a 500-slot background probe).
4. **Non-Commutative Causal Edge-Role Subspaces & Boundary-Verified KMP Cursor:** Partitions an unembedding eigenband into four pairwise-orthogonal subspaces $\{Q_e\}_{e \in \{\text{IF},\text{ONLY\_IF},\text{PROHIBIT},\text{SEQUENCE}\}}$ with radially clipped coefficients and a boundary-verified Knuth-Morris-Pratt (KMP) subword cursor.
5. **Verified Empirical Results & Transparent Capability Boundaries:**
   - **Stage-1 Pretrained-Hypernetwork Milestones (`Qwen3-4B` Static Dual-Domain Norm Libraries):** Locked Config $\alpha$ reaches **93.4%** (`71/76`, Domain A dual-enterprise concurrency, exceeding `84.2%` Raw Document Context) and locked Config $\beta_1$ reaches **97.4%** (`74/76`, held-out Domain B concurrency, `0.0` cross-zone logit deviation at $B=3$), while transparently reporting `67.2%–68.8%` and `73.4%` on fine-grained 64-query single-enterprise sets.
   - **Stage-2 Closed-Form Shared-Basis 112-Query Normative Suites (`96` Scored Queries + `16` Benign Checks):** Achieves **100.0%** (`16/16`) unknown-parameter abstention across all suites, **79.2% lenient / 77.1% strict** on `Qwen3-4B` Dev (exceeding `72.9%` Structured Context and `76.0%` Rule Replay), **68.8% lenient / 67.7% strict** on unseen 4-industry blind transfer, and `62.5% / 60.4%` (Dev) and `67.7% / 58.3%` (Blind) on `Qwen3.8-27B` (`6.3–8.3` pp lenient and `7.3–16.7` pp strict below Structured Context, while same-gate selected-text diagnostics reach **93.8% / 76.0%** lenient) at **22.5×–23.4×** Dev prompt-token compression and **21.8 ms (`4B`) / 106.0 ms (`27B`)** mean TTFT.
   - **Public `MemoryAgentBench` (`Conflict Resolution`):** Under calibrated 3-vote blind judging, `Qwen3.8-27B` (`SH/MH 6k` subset, `n=200`) Pure Model Bridge scores **13.5% (`27/200`) vs. 11.0% (`22/200`)** same-ledger Distilled Context at **184× / 774×** fewer query tokens (`Qwen3-4B` `SH/MH 6k+32k`, `n=400`: `9.2%` vs. `10.5%` at **615× / 1,298×** compression), while transparently documenting deterministic substring scores and upstream chunkwise entity-canonicalization gaps relative to raw `Native Context` (`17.8% / 19.0%`).

---

## Repository Layout

```text
rolling-model-bridge/
├── rolling/                     # Core Enterprise Knowledge-Base Model Bridge engine
│   ├── provider_calibrator.py   # Model Provider synthetic basis & P_perp / W_in calibration
│   ├── state_engine.py          # Two-stage causal-epistemic ledger & bitemporal DAG (Omega)
│   ├── ec_gate.py               # Multi-scale window matching & per-slot radial reference gate
│   ├── value_routes.py          # Orthogonal causal role subspaces Q_e & KMP subword cursor
│   ├── base_adapter.py          # Forward weight modulation & hybrid header snapshot reuse
│   ├── session_runner.py        # Deterministic greedy inference runner
│   ├── sandbox_suites.py        # Multi-industry 112-item enterprise normative suites
│   ├── agent_arena.py           # Multi-arm normative evaluation & blind-grading harness
│   └── test_rolling.py          # 65 self-contained CPU unit & contract tests
├── dsh_bridge/                  # Pre-prompt HTTP gateway & MemoryAgentBench-CR harness
│   ├── colab_server.py          # Pre-prompt HTTP 409 monotonic gateway (/v1/bridge/ingest & /probe)
│   ├── nl_structurer.py         # Two-stage root-cause & weighted-scope LLM structurer
│   ├── public_datasets.py       # Loader for MemoryAgentBench (Conflict Resolution)
│   ├── public_mem_bench.py      # 5-arm MemoryAgentBench-CR evaluation & gate verifier
│   ├── blind_judge.py           # Calibrated 3-vote identity-blind LLM judge
│   ├── tool_codec.py            # Structured tool-frame non-interference state parser
│   └── test_kb_bridge.py        # Self-contained HTTP 409 & MAB-CR contract tests
├── slot/                        # Bitemporal assertion graph, slot compiler & gauge utilities
├── v5/eco_api.py                # Standard env-var OpenAI-compatible judge API client
├── pubbench_assets/             # Pinned subset manifest for MemoryAgentBench-CR
├── fetch_public_benchmarks.py   # Fetcher for pinned HuggingFace MemoryAgentBench-CR dataset
└── entry_colab_pubbench.sh      # End-to-end 5-arm MemoryAgentBench-CR evaluation launcher
```

---

## Quick Start & Self-Contained Verification

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Self-Contained CPU Unit & Contract Tests (68 Tests)

```bash
PYTHONPATH=. python3 -m unittest rolling.test_rolling dsh_bridge.test_kb_bridge
```

### 3. Model Provider Calibration & Enterprise Knowledge-Base Evaluation (GPU)

```bash
# 1) One-time synthetic Model Provider calibration (~52s on single GPU)
PYTHONPATH=. python3 -m rolling.provider_calibrator \
  --model-dir /path/to/Qwen3-4B-Instruct-2507 \
  --out-dir ./ckpt/provider_cal_4b_v10

# 2) Run 5-arm MemoryAgentBench (Conflict Resolution) evaluation
PUB_MODEL=4b bash entry_colab_pubbench.sh
```

---

## 中文架构概览

**滚动参数记忆桥（模型桥，Version 2.1 企业结构化知识库正式版）** 直接挂载于完全冻结的 `Qwen3-4B-Instruct-2507` 与 64 层 3:1 混合架构 `Qwen3.8-27B` 之上。中心化的**模型提供商**仅用约 52 秒离线合成标定一套只读共享正交基底（`62.31 MB` / `196.49 MB`），各**使用企业**无需任何反向传播训练，即可在提问前（`HTTP 409` 单调时钟守护）经两阶段因果认识论解析与双时态冲突有向无环图（$\Omega$）将企业制度规范毫秒级闭式编译为 `311–550 B/条` 的参数载荷（`1M` 词元等效规范库仅占 `10.5–63.5 MB`），在线企业规范提示词占用恒为 `0`。本仓库仅包含企业结构化断言知识库模块；快速运行全部 68 项本地 CPU 契约单测命令如下：

```bash
PYTHONPATH=. python3 -m unittest rolling.test_rolling dsh_bridge.test_kb_bridge
```

---

## Citation / 引用格式

```bibtex
@misc{wen2026rpmb_kb_v21,
  title        = {Rolling Parametric Memory Bridge (Model Bridge): Non-Commutative Conformal Weight Modulation for Million-Token Enterprise Structured Knowledge Bases on Frozen Backbones},
  author       = {Wen, Yichun},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {Version 2.1},
  doi          = {10.5281/zenodo.24871789},
  url          = {https://doi.org/10.5281/zenodo.24871789},
  note         = {Enterprise Knowledge-Base Edition; All-Versions Concept DOI: 10.5281/zenodo.24688731}
}
```
