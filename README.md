# Rolling Parametric Memory Bridge (Model Bridge) / 滚动参数记忆桥（模型桥）

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24688731.svg)](https://doi.org/10.5281/zenodo.24688731)
[![Version DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24957439.svg)](https://doi.org/10.5281/zenodo.24957439)
[Current repository license: Apache-2.0-NoClaude-NOTICE (revision 2.0)](./LICENSE) · [Attribution / NOTICE](./NOTICE)

The repository's current custom license applies to project-controlled material only. The published preprint, versioned DOI, and third-party benchmarks keep their existing terms.

**Title / 论文与项目名称:** *Rolling Parametric Memory Bridge (Model Bridge): A Unified Dual-Module Zero-Retraining Parametric Architecture for Enterprise Structured Knowledge Bases and Long-Horizon Conversational Context Streams* / 《滚动参数记忆桥（模型桥）：面向企业结构化断言知识库与长程会话上下文流的双模块零重训参数化架构》（Version 3.0 · Unified Dual-Module Edition）  
**Author / 作者:** Yichun Wen (文乙纯, Independent Researcher)  
**Contact / 学术联系邮箱:** [a386662619@gmail.com](mailto:a386662619@gmail.com)  
**Preprint Concept DOI (Always Resolves to Latest):** [https://doi.org/10.5281/zenodo.24688731](https://doi.org/10.5281/zenodo.24688731)  
**Version 3.0 DOI (Unified Dual-Module Edition):** [https://doi.org/10.5281/zenodo.24957439](https://doi.org/10.5281/zenodo.24957439)  
**Repository:** `https://github.com/yimengbenxin/rolling-model-bridge`

---

## Four Infrastructure & Commercial Value Pillars / 四大基础设施与商业价值

1. **`1,083×–4,329×` GPU VRAM Residency Density:** Compresses `1M`-token ($2^{20}$) enterprise rulebooks from `64.07–256.00 GiB` KV caches (`0` static residency on a single 96 GB GPU alongside `51.6 GiB` `27B` weights) into **`10.5–63.5 MB`** (Module I) and streaming session states into **active GPU slot tensors scaling linearly with mounted slot tokens** (`1.1–6.4 MB` compressed; `6.10 MiB` [`6,396,160 B`] compressed / `13.28 MiB` [`13,925,888 B`] unpacked FP32 slot tensor footprint on the 6-slot `353`-token probe, or `~20–26 MiB` unpacked for 6 full `160`-token `27B` pointer slots; `15–96 MB` pure `int8` factored banks at macro-chunk granularity or `~614 MiB` at fine `160`-token chunks; host CPU RAM pointer pools + `0 B` VRAM SQLite, Module II), raising single-96GB-GPU tenancy to **`500+` shared-header enterprise rulebooks** and host-RAM-backed concurrent active agent working sets.
2. **$O(T^2) \to O(T)$ Prefill Compute & Billing Reduction (`-27.1%` to `-98.2%`):** Achieves `184×–1,298×` (Module I) and `69×–615×` (Module II long-context suites; `10.9×` on short-horizon `Otome`) query token compression, `-27.1%` cumulative input tokens (`1,367,341` vs. `1,876,306`, up to `-63.8%` per suite) across four 5-turn `DeepSeek-Harness × Qwen3.8-27B` HTML suites, and `0` vs. `12` lossy compactions (`-59.4%` tokens: `2,457,201` vs. `6,058,671`; `-49.0%` interactive GPU time [`5,850.4s -> 2,981.0s`], `-0.74%` total end-to-end wall-clock) on `272k × 12`, reaching sustained breakeven at turn $T^*=4$ (`-79.9%` at $T=100$ under default $w_0=0, \rho_{\text{ing}}=0.20, \eta_{\text{hit}}=0.10$; net savings from $T \ge 2$ reaching `-83.2%` at $T=100$ when $\rho_{\text{ing}}=0$) to power a high-margin **"Compile-Once, Zero-KV Parametric Cache Hit"** API tier.
3. **Eliminating Historical KV Memory-Bandwidth Traffic During Autoregressive Decoding:** Eliminates `16.67–64.07 GiB/token` (`Qwen3.8-27B` 16L GQA) to `66.41–256.00 GiB/token` (64L GQA) historical KV off-chip GPU memory reads on every decoded token (which otherwise throttle `1M` single-stream Roofline speed by `2.24×–6.0×` and multi-tenant batch-$16$ throughput by `>20×` across `1.60–3.35 TB/s` GDDR7/HBM3 memory bandwidth) and bounds per-token bridge parameter reads independently of total archived session history once bounded active slots/pointer lengths are selected after routing, delivering **`106.0 ms`** Module I short-prompt `Qwen3.8-27B` TTFT (`113.3 ms` mean / `74.2 ms` median on Module II `bridge-probe`) and **`18.0 tok/s`** historical-KV-free PyTorch Eager decode speed under bounded mounted-slot load (`13.28 MiB` unpacked FP32 active GPU slot tensors on the 6-slot `353`-token probe).
4. **Zero-Gradient $O(|V_\kappa|+|E_\kappa^{\text{dir}}|)$ Intra-Key Direct-Edge Revocation, `100.0%` Single- & Multi-Slot Zero-KV Recall, & Scaling to Ultra-Large `MoE`:** On the 6-world `84`-item bilingual synthetic twin `dev` suite (`36` venue-conditioned numeric/year detail items, `6` 3-slot compound proper-noun triplet enumerations, `6` general-knowledge preservation items, `36` negative abstentions), demonstrates **`100.0%` (`36/36`)** single-slot recall on `Qwen3-4B` under oracle slot-mounted write testing (`+36.1 pp` over official `Doc-to-LoRA` `23/36 = 63.9%` under normalized value-containment), **`100.0%` (`16/16`)** counterfactual flips and **`93.8%` (`15/16`)** free-generation exact match on `Qwen3.8-27B` (`0.0%` cross-entity bleed across 40 swaps), deterministic parity across `5/5` (`4/4` external) `Qwen3-4B` benchmark evaluations (`1,417` pinned queries: 4 external public slices [`1,411`] + constructed `Otome` [`6`]; 3 outperforming, 2 tying Native Context) and one-sided 95% Native sample-score retention ($\ge 0.95\,S_{\text{Native}}$ and $\ge S_{\text{Native}} - 5\text{ pp}$) on the primary hybrid blind/deterministic column across **`4/5` evaluations (`660` queries, `3/4` external [`654`]; `MemoryAgentBench-CR` includes `3/400` [`0.75%`] max-token truncations scored as `0.0`, with `3/5` [`260`] on the zero-truncation subset)** + `27B` `Otome` (`2.0×`) & `PersonaMem-v2` (`1.4×`), and closes the multi-slot zero-KV compound proper-noun enumeration loop on a 4-arm controlled ablation: while static 3-slot summation collapses unseen bilingual compound proper-noun enumeration (`0/6` across naive `sum`, unit-norm-equalized `uass`, and coherence-gated `uass_coh`; `0/6` preservation under naive `sum`), our **bounded Tikhonov diagonal inverse-RMS filter + salience-gated ($\ge 0.50$) lexical rank purification** united with the **joint combination of an upper-half (`layers 18–35`) LoRA-gauge-invariant 3-state per-token cross-slot competition & commitment-suppression controller (`DemuxSlotController`, `240–320 B` slot-automaton state `+ 10 KiB` cached last-token direction per request) and a single provider-shared `3,940,352`-parameter (`15.03 MiB` FP32 / `7.52 MiB` BF16) rank-16 mid-upper adapter (`ProviderBaseCoAdapter`, `layers 18–30`, zero enterprise runtime retraining)** lifts zero-KV 3-slot unseen compound proper-noun enumeration (`split="dev"`, $n=6$ triplets) from `0/6` across the three un-adapted static arms to **`100.0%` (`6/6`)** while sustaining **`97.2%` (`35/36`: `+36.1 pp` over same-run official `Doc-to-LoRA` complete value-containment `22/36 = 61.1%`, `+30.6 pp` over same-run raw value-containment `24/36`, `+33.3 pp` over standard-run `23/36 = 63.9%`, and `35/36` vs. `14/36 = 38.9%` bare exact)** single-slot detail recall and `5/6` bare exact / `6/6` value-containment general-knowledge preservation, establishing an algorithmic foundation for temporal + spatial micro-expert demultiplexing in `600B+ / multi-T` sparse `MoE` architectures.

---

## Unified Dual-Module Architecture / 双模块统一架构概览

**Model Bridge** is a deployment-time forward weight modulation organ mounted onto 100% unmodified off-the-shelf frozen backbones (`Qwen3-4B-Instruct-2507` and the 64-layer 3:1 hybrid Gated-DeltaNet/GQA `Qwen3.8-27B`). Over a shared canonically cycle-checked bitemporal conflict DAG ($\Omega$) and monotonic pre-prompt gateway (`HTTP 409` enforcing $t_{\text{publish}} < t_{\text{arr}}$), Version 3.0 unifies both core modules together with a modified `DeepSeek-Harness` agent plugin and a 100% offline real-time Parametric Attribution Monitor:

1. **Module I (`KB_OMEGA` — Persistent Enterprise Structured-Assertion Knowledge Bases):**
   - One-time ~52-second **Model Provider** synthetic bilingual calibration (`62.31 MB` on `4B`; `196.49 MB` on `27B`); zero **Deploying Enterprise** gradient steps.
   - Two-stage causal root-cause conditionality (`iff`, `sufficient`, `necessary`, `contextual`) + positive explicit/implicit scope weights + epistemic bitemporal DAG $\Omega$ with $O(|V_\kappa|+|E_\kappa^{\text{dir}}|)$ intra-key direct-edge DAG subprocess specification (without transitive-closure materialization; full session replay in the Python reference engine).
   - Pairwise-orthogonal causal edge-role subspaces $Q_e$ + boundary-verified KMP subword cursor (`311–550 B/rule` value payload; `10.5–63.5 MB` per `1M`-token-equivalent rulebook) + per-slot radial reference floors $\gamma_u$ ($\Delta\gamma_u = 0.000000$ across $+500$ background slots under a fixed frozen provider calibration snapshot).
2. **Module II (`CTX_STREAM + RawSessionNotebook` — Long-Horizon Conversational Context Streams & Lossless Verification):**
   - Provider-trained single-forward `HyperBridgeNet` (`Qwen3-4B` & `Qwen3.8-27B`) compiling completed dialogue chunks into Thin-QR spectrally capped ($\sigma_{\max} \le \gamma$ on factored cores; `1.05 s_max` relative merge cap on `4B` `D2L`) symmetric `int8` low-rank operators, optionally paired with two-stage `KB_OMEGA` atomic micro-slots via `DualTrackBankView` dual-granularity demultiplexing (`ingest_track='dual'`).
   - $\Omega$-aware multi-head `Sparsemax` + pairwise `1.5-Entmax` temporal override router paired with a clean-header 5-class endogenous action pointer (`DIRECT / COUNT / SEARCH / WINDOW / CLARIFY`) invoking a zero-VRAM SQLite FTS5 `RawSessionNotebook` (`0 B` GPU VRAM) on demand.
3. **Endogenous Parametric Observability & Real-Time Offline Workbench (`monitor_ui.py` + `live_monitor.py`):**
   - **Input Parametric Activation Mass:** Router Activation Confidence ($1 - P'_0 = \sum_i m_i$), Slot Wake Ratio ($|A_{\text{act}}| / N_{\text{slots}}$), and Equivalent History Token Takeover.
   - **Zero-Decode-Slowdown Module-Specific Parallel Teacher-Forcing Counterfactual Output Attribution:** Cacheless teacher-forced attribution upon completion (1 slot-OFF forward call reusing recorded streaming ON `step_bridge_stats` in Module I; 2 sequential slot-OFF then slot-ON calls when Module II mounts hypernetwork slots, each parallel across all $L_y$ output positions; joint bridge + `base_coadapt` OFF/ON intervention on `4B`) emitting `Bridge Flip %`, `Content Flip %`, cumulative positive log-probability gain (`Parametric Shift Bits`), 3-tier per-token highlighting (`Flip / Boost / Base`), stage latency profile, GPU VRAM telemetry, and $O(T)$ vs. $O(T^2)$ cumulative billing comparison.

---

## Repository Layout

```text
rolling-model-bridge/
├── rolling/                     # Core Dual-Module Model Bridge Engine
│   ├── provider_calibrator.py   # Module I: Model Provider synthetic basis & P_perp / W_in calibration
│   ├── ec_gate.py               # Module I: Multi-scale window gate & per-slot radial floors gamma_u
│   ├── value_routes.py          # Module I: Orthogonal causal role subspaces Q_e & KMP cursor
│   ├── hyper_bridge.py          # Module II: HyperBridgeNet, Thin-QR spectral cap & Sparsemax/Entmax router
│   ├── hyper_train.py           # Module II: Provider HyperBridgeNet SVD-dictionary distillation trainer
│   ├── context_stream.py        # Module II: Incremental chunking & micro-window pool
│   ├── state_engine.py          # Shared bitemporal conflict DAG (Omega) & epistemic ledger
│   ├── base_adapter.py          # Frozen backbone forward modulation & hybrid header snapshot reuse
│   ├── session_runner.py        # Deterministic inference runner
│   ├── sandbox_suites.py        # Multi-industry 112-item enterprise normative suites
│   ├── agent_arena.py           # Multi-arm normative evaluation harness
│   └── test_rolling.py          # Self-contained CPU unit & algebraic contract tests
├── dsh_bridge/                  # Agent Gateway, Lossless SQLite Notebook & Offline Live Monitor
│   ├── colab_server.py          # HTTP 409 monotonic gateway, dual-track router & paired parallel token attribution
│   ├── dsh_plugin/index.mjs     # Modified DeepSeek-Harness rolling bridge lifecycle plugin
│   ├── monitor_ui.py            # 100% offline single-file HTML/SVG Live Attribution Monitor renderer
│   ├── live_monitor.py          # Local loopback monitor workbench & 1-click A/B pure-base comparator
│   ├── raw_notebook.py          # Zero-VRAM SQLite FTS5 lossless archive & unit-exact temporal count engine
│   ├── nl_structurer.py         # Two-stage root-cause & weighted-scope parser
│   ├── benchmark_runner.py      # End-to-end multi-turn DeepSeek-Harness engineering runner
│   ├── tasks.py                 # 5-turn single-file HTML/SVG/3D engineering benchmark specs
│   ├── longmem_272k_bench.py    # 272k x 12 compaction stress & value-flip control benchmark
│   ├── public_datasets.py       # Loaders for Otome, LongMemEval-s, LoCoMo, MAB-CR & PersonaMem-v2
│   ├── public_mem_bench.py      # Multi-arm public conversational memory benchmark & parity gate
│   ├── blind_judge.py           # Golden-anchor-calibrated 3-vote identity-blind LLM judge
│   └── test_*.py                # Self-contained CPU contract test suites (200+ unit tests across 5 modules)
├── slot/                        # Bitemporal assertion graph, DemuxSlotController & D2L co-adaptation
│   ├── data.py                  # Bitemporal TopologicalSorter conflict ledger & scope parser
│   ├── units.py                 # Upper-half 3-state DemuxSlotController & Gram-orthogonal slot combiners
│   ├── d2l_run.py               # Tikhonov inv-RMS filter, ProviderBaseCoAdapter & D2L compiler
│   ├── d2l_bridge.py            # Stage-1 D2L evaluation harness
│   ├── d2l_train.py             # Procedural bilingual world curriculum & salience-gated rank trainer
│   └── native_gauge.py          # Blind judge calibration anchors & strict majority ballot aggregation
├── scripts/                     # End-to-end 4B & 27B HyperBridgeNet training and canary scripts
│   ├── train_d2l_head_fidelity.py
│   ├── run_stage1_4b_canary.py
│   └── run_stage2_27b_hypernet_eval.py
├── v5/eco_api.py                # Standard env-var OpenAI-compatible judge API client
└── pubbench_assets/             # Pinned benchmark subset manifests
```

---

## Quick Start & Self-Contained Verification

```bash
# 1) Run all 200+ self-contained CPU unit tests + 9 HyperBridgeNet trainer self-tests
PYTHONPATH=. python3 -m unittest rolling.test_rolling dsh_bridge.test_raw_notebook \
  dsh_bridge.test_public_mem_bench dsh_bridge.test_longmem_272k dsh_bridge.test_dsh_bridge
PYTHONPATH=. python3 -m rolling.hyper_train --mode self-test

# 2) Launch the 100% offline Live Parametric Hit-Rate & Token Attribution Monitor
PYTHONPATH=. python3 -m dsh_bridge.live_monitor --server-url http://127.0.0.1:18080 --port 18888
```

---

## Citation / 引用格式

```bibtex
@misc{wen2026rpmb_v3,
  title        = {Rolling Parametric Memory Bridge (Model Bridge): A Unified Dual-Module Zero-Retraining Parametric Architecture for Enterprise Structured Knowledge Bases and Long-Horizon Conversational Context Streams},
  author       = {Wen, Yichun},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {Version 3.0},
  doi          = {10.5281/zenodo.24957439},
  url          = {https://doi.org/10.5281/zenodo.24957439},
  note         = {Unified Dual-Module Edition; All-Versions Concept DOI: 10.5281/zenodo.24688731}
}
```
