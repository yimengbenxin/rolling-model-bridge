# Rolling Parametric Memory Bridge (Model Bridge) / 滚动参数记忆桥（模型桥）

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24688731.svg)](https://doi.org/10.5281/zenodo.24688731)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)

**Title / 论文与项目名称:** *Rolling Parametric Memory Bridge (Model Bridge)* / 《滚动参数记忆桥（模型桥）》（Version 2.0）  
**Author / 作者:** Yichun Wen (文乙纯, Independent Researcher, First Author)  
**Contact / 学术联系邮箱:** [a386662619@gmail.com](mailto:a386662619@gmail.com)  
**Preprint Concept DOI (All Versions):** [https://doi.org/10.5281/zenodo.24688731](https://doi.org/10.5281/zenodo.24688731)  
**Version 2.0 DOI:** [https://doi.org/10.5281/zenodo.24813922](https://doi.org/10.5281/zenodo.24813922)  
**Version 1.0 DOI:** [https://doi.org/10.5281/zenodo.24688732](https://doi.org/10.5281/zenodo.24688732)  
**Repository:** `https://github.com/yimengbenxin/rolling-model-bridge`

---

## Why "Model Bridge"? / 为什么叫「模型桥（Model Bridge）」？

- **中文命名本源：** 「**模型桥（Model Bridge）**」是架设在**人的自然语言**与**模型参数权重**之间的一座桥梁。以前，人的自然语言只能停留在临时上下文窗口里，没有办法直接改变模型本身的权重；而通过「桥」这一独立挂载于完全冻结底座之上的参数记忆结构，系统第一次能够把人的语言、行为习惯以及语言背后的领域经验，直接结构化并写入到「桥」的大脑（参数空间）里面去——底座权重一字不改，而整条前向链路的激活与有效权重在用户输入任何提示词之前就已经完成了持久改变。
- **Origin of the Name (English):** **Model Bridge** is a literal bridge constructed between **human natural language** and **model parameter weights**. Previously, natural language utterances were confined to ephemeral context tokens and could not directly alter a model's weights without expensive gradient retraining or destructive in-place editing. Through the **Bridge**—an independent parametric memory substrate mounted onto a 100% frozen backbone—human language and the operational experience behind it are directly compiled and written into the parametric brain of the Bridge itself, reshaping forward-pass effective weights prior to any user prompt while leaving base weights untouched.

---

## English Overview

**Rolling Parametric Memory Bridge (Model Bridge, RPMB v2.0)** is a training-free forward weight modulation architecture that attaches directly to completely frozen off-the-shelf language model backbones (`Qwen3-4B-Instruct-2507` and the 64-layer 3:1 hybrid Gated-DeltaNet / full-attention `Qwen3.8-27B`) with zero gradient training at deploying organizations.

### Key Architectural Highlights (Version 2.0)

1. **Zero-Retraining Frozen Backbones & Sub-Kilobyte Tenant Payloads:** A centralized **Model Provider** calibrates one read-only shared orthogonal basis (~52 seconds on synthetic prompts, 62.31–196.49 MB in mixed-precision GPU serving), while each **Deploying Organization** compiles structured operational assertions closed-form in milliseconds into 311–550 B value coefficients (~0.93–5.50 MB for a 1M-token / 3,000–10,000-rule rulebook) with zero online prompt tokens and $O(|G_\kappa|)$ per-rule revocation.
2. **Two-Stage Causal Conditionality & Qualitative Epistemic Ledger ($\Omega$):** Between completed dialogue turns—strictly prior to the next user prompt ($t_{\text{publish}} < t_{\text{prompt}}$, enforced via `HTTP 409`)—Model Bridge parses root-cause conditionality (`iff`, `sufficient`, `necessary`, `contextual`), decomposes explicit/implicit scope weights, retains unparsed or low-evidence observations as low-weight `unknowable` candidates without human review, and resolves revisions via a bitemporal UTC monotonic DAG ($\Omega$).
3. **Cross-Lingual Register De-Anisotropization & Per-Slot $\chi$-Radial Conformal Gating ($\gamma_u$):** Neutralizes global script/register shift via translation-difference projection $U_{\text{aniso}}$ and replaces global union envelopes with workspace-conditioned per-slot $\chi$-radial split-conformal thresholds, guaranteeing **exact $\Delta\gamma_u \equiv 0.0$ invariance** when 500 phatic chatter slots are added.
4. **Non-Commutative Causal Edge-Role Subspaces & Syntactic-Boundary KMP Cursor:** Partitions the final-layer centered unembedding eigenspectrum into pairwise-orthogonal subspaces $\{Q_e\}_{e \in \{\text{IF},\text{ONLY\_IF},\text{PROHIBIT},\text{SEQUENCE}\}}$ paired with a natural-boundary Knuth-Morris-Pratt (KMP) subword cursor at the final `down_proj` pre-RMSNorm interface.
5. **Dual-Tier Parametric + Autonomous Lossless Raw Session Notebook:** Complements the zero-context parametric bridge with an optional, quota-free SQLite FTS5 + UTC window `COUNT(*)` raw session notebook invoked autonomously only when exact verbatim quotes or frequency counts are requested.
6. **Empirical Scale & Explicit Honest Boundaries:** Across four 5-turn HTML suites in `DeepSeek Harness × Qwen3.8-27B`, Model Bridge cuts cumulative input tokens by **27.1%** (up to **63.8%**); on `272k × 12` compaction stress testing, it eliminates all **12** lossy summary compactions (**-59.4%** input tokens from `6,058.7k` to `2,457.2k`, **1.96×** faster online interactive inference from `5,850.4s` to `2,981.0s`, and net end-to-end wall-clock reduction from `6,801.9s` to `6,751.5s`); and on `MemoryAgentBench` (`Conflict Resolution`), Pure Model Bridge surpasses the `Distilled Context Oracle` on `Qwen3.8-27B` (**13.5%** vs. **11.0%** at **640×–774×** fewer query tokens). Below the analytical billing parity point ($T^*_{\text{reuse}} = 7$ parity, net savings for $T \ge 8$), native GPU prefix caching remains faster end-to-end on zero-pause 5-turn suites (1.80×–2.79×), and raw episodic retrieval remains preferable for casual open-domain chitchat (`LoCoMo`, `PersonaMem-v2`).

### Repository Layout

```text
rolling-model-bridge/
├── rolling/                     # Core Model Bridge (RPMB v2.0) engine
│   ├── provider_calibrator.py   # Offline synthetic basis & U_aniso / W_in calibration
│   ├── state_engine.py          # Two-stage causal parser & bitemporal DAG (Omega)
│   ├── ec_gate.py               # Window GLRT & per-slot chi-radial conformal gate
│   ├── value_routes.py          # Non-commutative Q_e subspaces & KMP cursor
│   ├── base_adapter.py          # Forward weight modulation hooks for frozen Qwen3 / Qwen3.8
│   ├── session_runner.py        # Prefix-cache-safe turn runner
│   ├── sandbox_suites.py        # Multi-industry 112-turn agent evaluation suites
│   ├── agent_arena.py           # 10-arm RollingArena runner & blind-grading pipeline
│   └── test_rolling.py          # Unit & contract test suite for rolling/
├── dsh_bridge/                  # Production DeepSeek Harness & community benchmark integration
│   ├── colab_server.py          # Dual-mode SSE server (/v1/standard/stream & /v1/bridge/stream)
│   ├── nl_structurer.py         # Asynchronous between-turn causal structurer
│   ├── raw_notebook.py          # Autonomous SQLite FTS5 + UTC window lossless notebook
│   ├── benchmark_runner.py      # 4x5-turn HTML engineering benchmark runner
│   ├── longmem_272k_bench.py    # 272k x 12 compaction & same-prompt value-flip benchmark
│   ├── public_mem_bench.py      # 6-arm runner for LoCoMo, MAB, PersonaMem-v2 & Otome
│   ├── public_datasets.py       # Loaders for pinned community memory benchmarks
│   ├── blind_judge.py           # Calibrated 3-vote anonymous LLM judge
│   ├── dsh_plugin/index.mjs     # Official DeepSeek Harness dual-provider adapter plugin
│   └── test_*.py                # Unit & contract tests for dsh_bridge/
├── slot/                        # Shared bitemporal ledger, unit compilation & gauge utilities
├── v5/eco_api.py                # Standard env-var OpenAI-compatible judge API client
├── pubbench_assets/             # Public subset ID manifests for community benchmarks
├── entry_colab_pubbench.sh      # Unified 6-arm community benchmark runner script
├── entry_dsh_27b_suites.sh      # DeepSeek Harness x Qwen3.8-27B 4-suite runner script
└── entry_dsh_27b_longmem.sh     # DeepSeek Harness x Qwen3.8-27B 272k x 12 runner script
```

### Quick Start & Verification

#### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional environment variables for 3-vote blind LLM grading (`v5/eco_api.py`):

```bash
export RPMB_JUDGE_API_KEY="your-api-key"
export RPMB_JUDGE_BASE_URL="https://api.openai.com/v1"   # or any OpenAI-compatible endpoint
export RPMB_JUDGE_MODEL="deepseek-chat"
```

#### 2. Run Self-Contained Unit & Contract Tests (CPU)

```bash
PYTHONPATH=. python3 -m unittest \
  rolling.test_rolling \
  dsh_bridge.test_raw_notebook \
  dsh_bridge.test_longmem_272k
```

#### 3. Provider Calibration & Multi-Turn Benchmarks (GPU)

```bash
# 1) One-time synthetic provider calibration (~52s on single GPU)
PYTHONPATH=. python3 -m rolling.provider_calibrator \
  --model-dir /path/to/Qwen3-4B-Instruct-2507 \
  --out-dir ./ckpt/provider_cal_4b_v10

# 2) Run 6-arm community memory benchmarks (LoCoMo / MAB / PersonaMem-v2)
PUB_MODEL=4b PUB_BENCH=memory_agent_bench bash entry_colab_pubbench.sh

# 3) Run DeepSeek Harness x Qwen3.8-27B 4x5-turn HTML suites & 272k x 12 stress test
bash entry_dsh_27b_suites.sh
bash entry_dsh_27b_longmem.sh
```

> **Note on LoCoMo Dataset File:** When running `PUB_BENCH=locomo`, download `locomo10.json` from the official [`snap-research/locomo`](https://github.com/snap-research/locomo) repository into `pubbench_assets/locomo10.json` (or pass `PUB_DATA_PATH=/path/to/locomo10.json`). All other public benchmarks are fetched automatically at pinned HuggingFace revisions via `fetch_public_benchmarks.py`.

---

## 中文架构说明

**滚动参数记忆桥（模型桥 / Rolling Parametric Memory Bridge, Model Bridge, RPMB v2.0）** 直接挂载于完全冻结的现货大语言模型底座（`Qwen3-4B-Instruct-2507` 与 64 层 3:1 混合线性循环/全注意力架构 `Qwen3.8-27B`）之上。中心化的**模型提供商**仅需约 52 秒离线合成标定一套只读共享正交基底（GPU 混合精度常驻体积 `62.31–196.49 MB`），各**使用工厂**无需任何梯度反向传播训练，即可在毫秒级将自然语言规范与长程交互经验闭式编译为亚千字节（`311–550 B/条`）的参数调制系数写入「桥」的参数空间，在线推理提示词占用为 **0**，并支持单条规范确定性撤销与覆盖。

### 核心能力概览

- **两阶段根因分析与定性认识论账本（$\Omega$）：** 在已完成轮次之间、严格于下一轮用户提问到达前（$t_{\text{publish}} < t_{\text{prompt}}$，网关对题后未编译增量硬性返回 `HTTP 409`）自动执行两阶段解析：第一阶段判定充要、充分、必要与背景根因条件并留痕；第二阶段拆解显式与隐式全作用域权重，将证据不足的观察作为 `unknowable` 低权候选保留（零人工审核、零静默丢弃），由双时态有向无环图 $\Omega$ 消解新旧冲突。
- **跨语种去各向异性与单槽 $\chi$ 径向分裂保形门控（$\gamma_u$）：** 通过翻译差分投影 $U_{\text{aniso}}$ 消除中英文语体偏移，并以工作区条件单槽 $\chi$ 径向保形阈值取代全局极值包络，从数学与实测上严格保证扩充 500 条日常寒暄槽位时核心规范阈值偏移恒等于 **$0.0$**。
- **非交换因果边角色子空间与自然词边界 KMP 游标：** 将末层居中反嵌入特征谱交错划分为两两正交的四类角色子空间 $\{Q_e\}$，配合末层 `down_proj` 自然边界 KMP 子词游标消除多槽混合时的参数串味。
- **双层无损协同（参数记忆桥 + 按需自主 SQLite FTS5 原始会话笔记本）：** 常态规范与语体人设走零上下文参数桥；遇到逐字原话核查或任意 UTC 时间窗精确频次统计时，由模型按需自主调用无配额限制的本地 SQLite FTS5 原始会话笔记本。
- **快速自检命令：**
  ```bash
  PYTHONPATH=. python3 -m unittest rolling.test_rolling dsh_bridge.test_raw_notebook dsh_bridge.test_longmem_272k
  ```

---

## Citation / 引用格式

If you find **Rolling Parametric Memory Bridge (Model Bridge)** useful in your research, please cite our preprint:

```bibtex
@misc{wen2026rpmb_v2,
  title        = {Rolling Parametric Memory Bridge (Model Bridge, Version 2.0): Non-Commutative Conformal Theory, Dual-Tier Lossless Synergy, and Community Benchmark Evaluation on Frozen Backbones},
  author       = {Wen, Yichun},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24688731},
  url          = {https://doi.org/10.5281/zenodo.24688731},
  note         = {Version 2.0 DOI: 10.5281/zenodo.24813922; All-Versions Concept DOI: 10.5281/zenodo.24688731; Version 1.0 DOI: 10.5281/zenodo.24688732}
}
```
