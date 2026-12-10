"""Pure stateless offline HTML/CSS/SVG/JS view & cost model for the Model Bridge Live Monitor.

Contract:
- Zero network/server imports, zero external URLs/CDNs/fonts/scripts (100% offline single-file HTML).
- Single authority for `PRESET_PRICING`, `compute_cost_comparison`, and `render_monitor_html`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from typing import Any

PRESET_PRICING: dict[str, dict[str, float]] = {
    'qwen-27b': {'input_per_m': 0.80, 'cached_input_per_m': 0.16, 'output_per_m': 2.40},
    'qwen-4b': {'input_per_m': 0.15, 'cached_input_per_m': 0.03, 'output_per_m': 0.45},
    'deepseek-v3': {'input_per_m': 0.27, 'cached_input_per_m': 0.07, 'output_per_m': 1.10},
    'custom': {'input_per_m': 1.00, 'cached_input_per_m': 0.20, 'output_per_m': 3.00},
}


def compute_cost_comparison(steps: Sequence[Mapping[str, Any]], pricing: Mapping[str, float]) -> dict[str, Any]:
    """Single authoritative $O(T)$ Bridge vs $O(T^2)$ Native cumulative cost calculation."""
    if not isinstance(steps, Sequence) or isinstance(steps, (str, bytes)):
        raise TypeError('steps must be a sequence of telemetry mappings')
    for key in ('input_per_m', 'cached_input_per_m', 'output_per_m'):
        value = pricing.get(key) if isinstance(pricing, Mapping) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f'{key} must be a finite nonnegative number')
    bridge = native = 0.0
    total_in = total_eq = total_out = running_hist_tokens = 0
    curve = []
    for index, row in enumerate(steps, 1):
        t = row.get('serverTelemetry', row)
        in_tok, hit_tok, out_tok = (int(t.get(k, 0)) for k in ('input_tokens', 'cache_hit_tokens', 'output_tokens'))
        eq_tok = int((t.get('bridge_inspector') or {}).get('equivalent_bridge_tokens', int(t.get('active_units', 0)) * 96))
        bridge += (max(0, in_tok - hit_tok) * pricing['input_per_m'] + hit_tok * pricing['cached_input_per_m']
                   + out_tok * pricing['output_per_m']) / 1_000_000.0
        native_in_tok = in_tok if t.get('mode') == 'standard' else in_tok + max(eq_tok, running_hist_tokens)
        native += (native_in_tok * pricing['input_per_m'] + out_tok * pricing['output_per_m']) / 1_000_000.0
        running_hist_tokens += in_tok + out_tok
        total_in, total_eq, total_out = total_in + in_tok, total_eq + eq_tok, total_out + out_tok
        curve.append(dict(step=index, bridge_cum_usd=bridge, native_cum_usd=native, mode=t.get('mode', '')))
    return dict(step_count=len(steps), actual_bridge_usd=bridge, counterfactual_native_usd=native,
                saved_usd=native - bridge, saved_ratio=(native - bridge) / native if native else 0.0,
                total_input_tokens=total_in, total_equivalent_bridge_tokens=total_eq,
                total_output_tokens=total_out, curve=curve)


def render_monitor_html(
    default_server_url: str = '',
    default_preset: str = 'qwen-27b',
    initial_snapshot: Mapping[str, Any] | None = None,
) -> str:
    """Render a 100% offline single-file HTML dashboard for Model Bridge telemetry & attribution."""
    if not isinstance(default_server_url, str) or not isinstance(default_preset, str):
        raise TypeError('default_server_url and default_preset must be strings')
    if default_preset not in PRESET_PRICING:
        raise ValueError(f'Unknown default_preset: {default_preset!r}')
    if initial_snapshot is not None and not isinstance(initial_snapshot, Mapping):
        raise TypeError('initial_snapshot must be a mapping or None')
    snap_payload = None
    if initial_snapshot is not None:
        snap_payload = dict(initial_snapshot)
        if 'cost_comparison' not in snap_payload:
            steps = (snap_payload.get('telemetry') or {}).get('steps', ())
            snap_payload['cost_comparison'] = compute_cost_comparison(steps, PRESET_PRICING[default_preset])
    boot_cfg = json.dumps(
        {
            'defaultServerUrl': default_server_url,
            'defaultPreset': default_preset,
            'presets': PRESET_PRICING,
            'initialSnapshot': snap_payload,
        },
        ensure_ascii=False,
    ).replace('<', '\\u003c')
    return _HTML_TEMPLATE.replace('__MONITOR_BOOT_JSON__', boot_cfg)


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>模型桥 · 实时参数命中率与全链路透视监视器 (Offline Live Monitor)</title>
<style>
:root {
  --bg-page: #0b1120;
  --bg-panel: #111827;
  --bg-card: #172033;
  --bg-input: #0f172a;
  --fg-main: #f1f5f9;
  --fg-muted: #94a3b8;
  --border-subtle: #26334d;
  --accent-teal: #14b8a6;
  --accent-cyan: #0284c7;
  --accent-gold: #eab308;
  --accent-green: #22c55e;
  --accent-amber: #ea580c;
  --accent-rose: #e11d48;
  --accent-violet: #7c3aed;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 16px 20px 36px;
  background: var(--bg-page);
  color: var(--fg-main);
  font-family: -apple-system, BlinkMacSystemFont, "PingFang TC", "PingFang SC", "Microsoft YaHei", sans-serif;
  font-size: 13px;
  line-height: 1.5;
}
h1, h2, h3 { margin: 0; font-weight: 650; }
.topbar {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
  justify-content: space-between;
  padding: 12px 16px;
  background: var(--bg-panel);
  border: 1px solid var(--border-subtle);
  border-radius: 10px;
  margin-bottom: 14px;
}
.topbar-title { display: flex; flex-direction: column; gap: 2px; }
.topbar-title h1 { font-size: 16px; letter-spacing: 0.2px; }
.topbar-sub { color: var(--fg-muted); font-size: 12px; }
.controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
input, select, textarea, button {
  background: var(--bg-input);
  color: var(--fg-main);
  border: 1px solid var(--border-subtle);
  border-radius: 6px;
  padding: 6px 9px;
  font-size: 12px;
  font-family: inherit;
}
textarea { width: 100%; min-height: 68px; resize: vertical; }
button {
  cursor: pointer;
  background: #1e293b;
  font-weight: 600;
  transition: background 0.15s;
}
button:hover { background: #334155; }
button.primary { background: var(--accent-cyan); border-color: var(--accent-cyan); color: #fff; }
button.primary:hover { background: #0369a1; }
button.gold { background: #854d0e; border-color: var(--accent-gold); color: #fef9c3; }
.badge {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  background: #1e293b;
  border: 1px solid var(--border-subtle);
}
.badge.ok { color: #86efac; border-color: #166534; background: #052e16; }
.badge.warn { color: #fde047; border-color: #854d0e; background: #422006; }
.grid-4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 14px; }
.grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin-bottom: 14px; }
.grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-bottom: 14px; }
@media (max-width: 1180px) {
  .grid-4, .grid-3, .grid-2 { grid-template-columns: 1fr; }
}
.panel {
  background: var(--bg-panel);
  border: 1px solid var(--border-subtle);
  border-radius: 10px;
  padding: 13px 15px;
}
.panel-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 10px;
  border-bottom: 1px solid var(--border-subtle);
  padding-bottom: 7px;
}
.panel-head h2 { font-size: 14px; color: #e2e8f0; }
.kpi-card {
  background: var(--bg-card);
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
  padding: 10px 12px;
}
.kpi-label { color: var(--fg-muted); font-size: 11px; }
.kpi-val { font-size: 21px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
.kpi-sub { color: var(--fg-muted); font-size: 11px; margin-top: 3px; }
.bar-track {
  width: 100%;
  height: 8px;
  background: #0f172a;
  border-radius: 99px;
  overflow: hidden;
  margin-top: 6px;
}
.bar-fill { height: 100%; background: var(--accent-teal); transition: width 0.25s; }
.token-stream {
  background: var(--bg-input);
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
  padding: 12px;
  min-height: 92px;
  max-height: 270px;
  overflow-y: auto;
  white-space: pre-wrap;
  word-break: break-word;
  line-height: 1.75;
  font-size: 13px;
}
.tok {
  display: inline;
  padding: 1px 2px;
  border-radius: 3px;
  cursor: pointer;
}
.tok-flip {
  background: rgba(234, 179, 8, 0.28);
  border-bottom: 2px solid #eab308;
  color: #fef08a;
  font-weight: 650;
}
.tok-boost {
  background: rgba(34, 197, 94, 0.20);
  border-bottom: 1px solid #22c55e;
  color: #bbf7d0;
}
.tok-base { color: #cbd5e1; }
.legend { display: flex; gap: 12px; flex-wrap: wrap; font-size: 11px; color: var(--fg-muted); }
.legend span { display: inline-flex; align-items: center; gap: 5px; }
.dot { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
table { width: 100%; border-collapse: collapse; font-size: 12px; }
th, td {
  text-align: left;
  padding: 6px 8px;
  border-bottom: 1px solid var(--border-subtle);
  font-variant-numeric: tabular-nums;
}
th { color: var(--fg-muted); font-weight: 600; font-size: 11px; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }
.ab-box {
  background: var(--bg-input);
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
  padding: 10px;
  min-height: 76px;
  white-space: pre-wrap;
}
.svg-wrap { width: 100%; overflow-x: auto; }
</style>
</head>
<body>

<div class="topbar">
  <div class="topbar-title">
    <h1>滚动参数记忆桥（模型桥）· 全透视实时监视器</h1>
    <div class="topbar-sub">输入侧参数命中率 · 输出侧逐 Token 反事实帮助度 · 超网络与 Ω 前向秩序 · 速度/Profile/缓存/显存/$O(T)$ 成本</div>
  </div>
  <div class="controls">
    <span id="conn-badge" class="badge warn">待连接</span>
    <label>后端/代理
      <input id="server-url" type="text" style="width:205px" placeholder="留空默认同源">
    </label>
    <label>Token
      <input id="auth-token" type="password" style="width:115px" placeholder="Bearer 可选">
    </label>
    <label>模型底座
      <select id="model-select" style="min-width:155px">
        <option value="">自动同步当前底座…</option>
      </select>
    </label>
    <label>会话
      <select id="session-select" style="min-width:140px">
        <option value="">全部会话（自动追踪最新）</option>
      </select>
    </label>
    <label>计费档
      <select id="pricing-preset">
        <option value="qwen-27b">Qwen3.8-27B</option>
        <option value="qwen-4b">Qwen3-4B</option>
        <option value="deepseek-v3">DeepSeek-V3</option>
        <option value="custom">自定义单价</option>
      </select>
    </label>
    <button id="refresh-btn">立即刷新</button>
    <button id="auto-btn" class="primary">自动轮询: 开</button>
    <button id="export-btn" class="gold">导出离线战报 HTML</button>
  </div>
</div>

<!-- Row 1: Input-side Parametric Hit Rate -->
<div class="panel" style="margin-bottom:14px">
  <div class="panel-head">
    <h2>一、输入侧 · 参数命中率（Parametric Hit Rate — 当前 Prompt 唤醒了多少模型桥参数）</h2>
    <div id="step-meta" class="mono" style="font-size:11px;color:var(--fg-muted)">暂无步级记录</div>
  </div>
  <div class="grid-4" style="margin-bottom:10px">
    <div class="kpi-card">
      <div class="kpi-label">参数激活置信度 (1 − P'₀ = Σ mᵢ)</div>
      <div id="kpi-hit-conf" class="kpi-val" style="color:var(--accent-teal)">0.0%</div>
      <div class="bar-track"><div id="bar-hit-conf" class="bar-fill" style="width:0%"></div></div>
      <div id="kpi-null-mass" class="kpi-sub">空槽抑制率 P'₀: 100.0%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">参数槽唤醒挂载比 (K_active / N_total)</div>
      <div id="kpi-slot-ratio" class="kpi-val">0 / 0</div>
      <div class="bar-track"><div id="bar-slot-ratio" class="bar-fill" style="width:0%;background:var(--accent-cyan)"></div></div>
      <div id="kpi-track-mix" class="kpi-sub">CTX_STREAM: 0 · KB_OMEGA: 0</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">等效历史上下文接管率 T_bridge / (T_bridge + T_in)</div>
      <div id="kpi-takeover" class="kpi-val" style="color:var(--accent-green)">0.0%</div>
      <div class="bar-track"><div id="bar-takeover" class="bar-fill" style="width:0%;background:var(--accent-green)"></div></div>
      <div id="kpi-equiv-toks" class="kpi-sub">桥等效接管: 0 tok · 实发输入: 0 tok</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">多头 Sparsemax 路由预算 &amp; 词法门权重</div>
      <div id="kpi-route-ms" class="kpi-val">0.0 ms</div>
      <div id="kpi-head-weights" class="kpi-sub mono">heads: -</div>
      <div id="kpi-lex-weight" class="kpi-sub mono">lex_w: -</div>
    </div>
  </div>
  <div>
    <div style="font-size:12px;font-weight:600;margin-bottom:6px;color:#cbd5e1">当前步唤醒挂载至 GPU 的 Top 参数槽明细（按后验混合权重 mᵢ 排序）</div>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr>
            <th>槽位 ID</th><th>轨道</th><th>时序 seq</th><th>后验权重 mᵢ</th>
            <th>存活率 keepᵢ</th><th>稠密分 / 词法分</th><th>作用域×置信度</th><th>条件类型</th><th>私有字节</th><th>参数化摘要</th>
          </tr>
        </thead>
        <tbody id="active-slots-tbody">
          <tr><td colspan="10" style="color:var(--fg-muted)">等待首次带桥推理请求…</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</div>

<!-- Row 2: Output-side Token Attribution -->
<div class="panel" style="margin-bottom:14px">
  <div class="panel-head">
    <h2>二、输出侧 · 参数输出帮助度（1-Pass 并行 Teacher-Forcing 反事实归因 — 模型桥对输出 Token 有多少真实帮助）</h2>
    <div class="legend">
      <span><i class="dot" style="background:#eab308"></i>决定性翻转词 (Flip: 无桥底座选错，靠桥推上第一)</span>
      <span><i class="dot" style="background:#22c55e"></i>显著提振词 (Boost: ΔP ≥ +10% 或 Δbits ≥ +0.35)</span>
      <span><i class="dot" style="background:#64748b"></i>底座常规语法词 (Base)</span>
    </div>
  </div>
  <div class="grid-4" style="margin-bottom:10px">
    <div class="kpi-card">
      <div class="kpi-label">关键 Token 决定性翻转率 (Bridge Flip %)</div>
      <div id="kpi-flip-rate" class="kpi-val" style="color:var(--accent-gold)">0.0%</div>
      <div id="kpi-flip-count" class="kpi-sub">翻转词数: 0 / 0 tokens</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">实质内容词翻转占比 (Content Flip %)</div>
      <div id="kpi-content-flip" class="kpi-val" style="color:#fde047">0.0%</div>
      <div class="kpi-sub">剔除标点空白后的核心业务词翻转率</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">整句桥注入总信息增益 (Bridge Help Bits)</div>
      <div id="kpi-help-bits" class="kpi-val" style="color:var(--accent-green)">0.00 bits</div>
      <div class="kpi-sub">Σ max(0, log₂ P_bridge(yₜ) − log₂ P_base(yₜ))</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">句末单次并行反事实归因耗时</div>
      <div id="kpi-attr-ms" class="kpi-val">0.0 ms</div>
      <div class="kpi-sub">流式 Decode 期间零减速，句末 1 次无缓存前向</div>
    </div>
  </div>
  <div id="token-stream" class="token-stream">尚无归因输出（请在下方测试台勾选「开启逐 Token 反事实归因」发送提问，或由挂载 --enable-live-attribution 的服务端自动推送）。</div>
  <div id="token-detail-bar" class="mono" style="margin-top:7px;font-size:11px;color:var(--fg-muted)">悬停或点击上方任意染色词元，可查看精确 P_bridge(yₜ) vs P_base(yₜ) 与比特增益。</div>
</div>

<!-- Row 3: Hypernetwork & Omega Forward Order -->
<div class="grid-2">
  <div class="panel">
    <div class="panel-head">
      <h2>三、超网络编译与 Zone-II 逐层低秩增益热力图</h2>
      <span id="hyper-geom-badge" class="mono" style="font-size:11px;color:var(--fg-muted)">geometry: -</span>
    </div>
    <div class="grid-3" style="margin-bottom:10px">
      <div class="kpi-card">
        <div class="kpi-label">算子谱范数安全钳位比 (max σ / γ)</div>
        <div id="kpi-sigma-cap" class="kpi-val">0.00</div>
        <div id="kpi-compile-ms" class="kpi-sub">最近编译耗时: 0.0 ms</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">模型提供商共享基底 vs 使用企业私有槽账本</div>
        <div id="kpi-slot-kb" class="kpi-val">0.0 KB</div>
        <div id="kpi-shared-mb" class="kpi-sub">模型提供商共享: 0.0 MB</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">内生首跳动作指针头 (5 分类概率)</div>
        <div id="kpi-top-action" class="kpi-val" style="color:var(--accent-violet)">DIRECT</div>
        <div id="kpi-action-dist" class="kpi-sub mono">D:1.00 S:0.00 C:0.00</div>
      </div>
    </div>
    <div style="font-size:11px;color:var(--fg-muted);margin-bottom:5px">Zone-II 挂钩层 `down_proj` 低秩增益强度分布（悬停看层号与均值增益）</div>
    <div id="layer-heatmap" class="svg-wrap"></div>
  </div>

  <div class="panel">
    <div class="panel-head">
      <h2>四、双时态 Ω 秩序向前时间轴（冲突覆盖与存活状态）</h2>
      <span id="omega-wm" class="mono" style="font-size:11px;color:var(--fg-muted)">watermark_seq: -1</span>
    </div>
    <div id="omega-timeline" style="max-height:225px;overflow-y:auto">
      <table>
        <thead>
          <tr><th>seq</th><th>槽位 / 主体键</th><th>轨道</th><th>状态</th><th>证据/原因摘要</th></tr>
        </thead>
        <tbody id="omega-tbody">
          <tr><td colspan="5" style="color:var(--fg-muted)">暂无会话槽位状态</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</div>

<!-- Row 4: Decoder Speed, Profile, Cache, VRAM & Cost -->
<div class="grid-2">
  <div class="panel">
    <div class="panel-head">
      <h2>五、Decoder 速度 · 阶段耗时 Profile · 缓存命中率 · 显存监控</h2>
      <span id="vram-badge" class="badge">VRAM: 0.00 / 0.00 GiB</span>
    </div>
    <div class="grid-4" style="margin-bottom:10px">
      <div class="kpi-card">
        <div class="kpi-label">Decoder 生成速度</div>
        <div id="kpi-decode-tps" class="kpi-val" style="color:var(--accent-teal)">0.0 tok/s</div>
        <div id="kpi-decode-toks" class="kpi-sub">本步输出: 0 tok (0 ms)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Prefill 首字延迟 TTFT</div>
        <div id="kpi-ttft" class="kpi-val">0.0 ms</div>
        <div id="kpi-prefill-tps" class="kpi-sub">Prefill 吞吐: 0 tok/s</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">KV 前缀缓存命中率</div>
        <div id="kpi-kv-hit" class="kpi-val" style="color:var(--accent-green)">0.0%</div>
        <div id="kpi-kv-toks" class="kpi-sub">命中 0 / 输入 0 tok</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">GPU 实时显存 (Alloc / Peak)</div>
        <div id="kpi-vram" class="kpi-val">0.0 GiB</div>
        <div id="kpi-vram-sub" class="kpi-sub">Reserved: 0.0 GiB · CPU Cache: 0</div>
      </div>
    </div>
    <div style="font-size:11px;color:var(--fg-muted);margin-bottom:4px">当前步全阶段毫秒级 Profile 拆解（Prefill / Decode / Route / Attribution / Structurer / Compile）</div>
    <div id="profile-bars" class="svg-wrap"></div>
  </div>

  <div class="panel">
    <div class="panel-head">
      <h2>六、长程累计成本估算：模型桥 $O(T)$ vs 原生全量上下文 $O(T^2)$</h2>
      <span id="cost-save-badge" class="badge ok">累计节省: 0.0% ($0.0000)</span>
    </div>
    <div id="custom-price-row" style="display:none;gap:8px;margin-bottom:8px;flex-wrap:wrap">
      <label>未缓存输入 $/1M <input id="price-in" type="number" step="0.01" value="0.80" style="width:70px"></label>
      <label>缓存命中 $/1M <input id="price-cache" type="number" step="0.01" value="0.16" style="width:70px"></label>
      <label>输出 $/1M <input id="price-out" type="number" step="0.01" value="2.40" style="width:70px"></label>
    </div>
    <div class="grid-3" style="margin-bottom:8px">
      <div class="kpi-card">
        <div class="kpi-label">模型桥实际累计开销 $O(T)$</div>
        <div id="kpi-cost-bridge" class="kpi-val" style="color:var(--accent-teal)">$0.0000</div>
        <div id="kpi-steps-count" class="kpi-sub">累计步数: 0</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">原生全量上下文同任务开销 $O(T^2)$</div>
        <div id="kpi-cost-native" class="kpi-val" style="color:var(--accent-amber)">$0.0000</div>
        <div class="kpi-sub">含历史轮次随步累加词元</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">净省比例与等效免重算词元</div>
        <div id="kpi-cost-saved" class="kpi-val" style="color:var(--accent-green)">0.0%</div>
        <div id="kpi-saved-toks" class="kpi-sub">累计免重算历史: 0 tok</div>
      </div>
    </div>
    <div id="cost-svg-wrap" class="svg-wrap"></div>
  </div>
</div>

<!-- Row 5: Interactive Random Long-Horizon Test & 1-Click Rolling Bridge vs Native Full KV Cache Sandbox -->
<div class="panel">
  <div class="panel-head">
    <h2>七、交互式长程滚动上下文实测台 &amp; 一键同历史「滚动参数桥 vs 原生全量 KV Cache vs 零历史纯底座」三向对照</h2>
    <span class="mono" style="font-size:11px;color:var(--fg-muted)">顶部下拉框切换 27B / 4B 时自动加载对应模块与权重，并自动将已沉入历史无损重编译至新底座</span>
  </div>
  <div class="grid-2" style="margin-bottom:10px">
    <div>
      <div style="display:flex;gap:8px;align-items:center;margin-bottom:6px;flex-wrap:wrap">
        <strong>步骤 A · 沉入多轮历史对话 / 企业规范断言（Ingest 进桥）</strong>
        <label>会话 ID <input id="test-sid" type="text" value="live-random-test" style="width:135px"></label>
        <label>轨道
          <select id="test-track">
            <option value="dual">dual (双模块同时生效)</option>
            <option value="ctx_stream">ctx_stream (会话上下文流)</option>
            <option value="kb_omega">kb_omega (两阶段结构化断言)</option>
          </select>
        </label>
        <label>微滑窗 tok <input id="test-near" type="number" value="0" style="width:62px"></label>
      </div>
      <textarea id="ingest-text" placeholder="每行代表一轮历史对话或使用企业专属规范（支持『user: ... || assistant: ...』格式，或直接写多行规则/对话）。点击下方按钮即刻编译进模型桥权重空间！"></textarea>
      <div style="margin-top:6px;display:flex;gap:8px;align-items:center">
        <button id="btn-ingest" class="primary">编译沉入模型桥 (/bridge/ingest)</button>
        <span id="ingest-status" class="mono" style="font-size:11px;color:var(--fg-muted)"></span>
      </div>
    </div>
    <div>
      <div style="display:flex;gap:8px;align-items:center;margin-bottom:6px;flex-wrap:wrap">
        <strong>步骤 B · 同历史三向实测（滚动参数桥 vs 原生全量 KV Cache vs 零历史纯底座）</strong>
        <label><input id="chk-notebook" type="checkbox" checked> 允许按需查原始笔记本</label>
        <label><input id="chk-attr" type="checkbox" checked> 开启逐 Token 反事实归因</label>
      </div>
      <textarea id="probe-prompt" placeholder="输入任意测试问题（检验滚动参数记忆桥在零历史输入下对比原生全量 KV Cache 的回答质量、TTFT、显存与吐字速度差异）…"></textarea>
      <div style="margin-top:6px;display:flex;gap:8px;align-items:center;flex-wrap:wrap">
        <button id="btn-probe" class="primary">仅跑滚动参数桥并透视归因</button>
        <button id="btn-ab" class="gold">一键三向对照（滚动参数桥 vs 原生全量 KV Cache vs 零历史底座）</button>
        <span id="probe-status" class="mono" style="font-size:11px;color:var(--fg-muted)"></span>
      </div>
    </div>
  </div>
  <div id="ab-panel" class="grid-3" style="display:none;margin-bottom:0">
    <div>
      <div style="font-size:12px;font-weight:600;color:#86efac;margin-bottom:4px">① 滚动参数记忆桥 (Bridge ON · O(1) 零历史输入)</div>
      <div id="ab-bridge-meta" class="mono" style="font-size:11px;color:var(--fg-muted);margin-bottom:4px"></div>
      <div id="ab-bridge-ans" class="ab-box"></div>
    </div>
    <div>
      <div style="font-size:12px;font-weight:600;color:#38bdf8;margin-bottom:4px">② 原生全量 KV Cache (Native Full KV · O(T) 历史全文)</div>
      <div id="ab-native-meta" class="mono" style="font-size:11px;color:var(--fg-muted);margin-bottom:4px"></div>
      <div id="ab-native-ans" class="ab-box"></div>
    </div>
    <div>
      <div style="font-size:12px;font-weight:600;color:#fca5a5;margin-bottom:4px">③ 无桥零历史纯底座对照 (Bridge OFF · 0 历史控制组)</div>
      <div id="ab-base-meta" class="mono" style="font-size:11px;color:var(--fg-muted);margin-bottom:4px"></div>
      <div id="ab-base-ans" class="ab-box"></div>
    </div>
  </div>
</div>

<script>
const BOOT = __MONITOR_BOOT_JSON__;
const INIT_SNAP = BOOT.initialSnapshot || (typeof window !== 'undefined' && window.__MB_EXPORTED_SNAPSHOT__) || null;
const STATE = {
  autoPoll: !INIT_SNAP,
  steps: (INIT_SNAP && INIT_SNAP.telemetry && Array.isArray(INIT_SNAP.telemetry.steps)) ? INIT_SNAP.telemetry.steps.slice() : [],
  allOfflineSteps: (INIT_SNAP && INIT_SNAP.telemetry && Array.isArray(INIT_SNAP.telemetry.steps)) ? INIT_SNAP.telemetry.steps.slice() : [],
  since: 0,
  lastMonitorState: (INIT_SNAP && INIT_SNAP.state) || null,
  costComparison: (INIT_SNAP && INIT_SNAP.cost_comparison) || null,
  turnSeq: 1,
};

const $ = id => document.getElementById(id);
$('server-url').value = BOOT.defaultServerUrl || '';
$('pricing-preset').value = BOOT.defaultPreset || 'qwen-27b';

function currentPricing() {
  const p = $('pricing-preset').value;
  if (p === 'custom') {
    return {
      input_per_m: Math.max(0, parseFloat($('price-in').value || '0') || 0),
      cached_input_per_m: Math.max(0, parseFloat($('price-cache').value || '0') || 0),
      output_per_m: Math.max(0, parseFloat($('price-out').value || '0') || 0),
    };
  }
  return (BOOT.presets && BOOT.presets[p]) || {input_per_m: 0.80, cached_input_per_m: 0.16, output_per_m: 2.40};
}

function computeCostComparisonJS(steps, pricing) {
  let bridge = 0, native = 0, totalIn = 0, totalEq = 0, totalOut = 0, runningHist = 0;
  const curve = [];
  (steps || []).forEach((row, idx) => {
    const t = row.serverTelemetry || row || {};
    const inTok = Number(t.input_tokens || 0), hitTok = Number(t.cache_hit_tokens || 0), outTok = Number(t.output_tokens || 0);
    const insp = t.bridge_inspector || {};
    const eqTok = Number(insp.equivalent_bridge_tokens !== undefined ? insp.equivalent_bridge_tokens : Number(t.active_units || 0) * 96);
    bridge += (Math.max(0, inTok - hitTok) * pricing.input_per_m + hitTok * pricing.cached_input_per_m + outTok * pricing.output_per_m) / 1000000.0;
    const nativeIn = t.mode === 'standard' ? inTok : (inTok + Math.max(eqTok, runningHist));
    native += (nativeIn * pricing.input_per_m + outTok * pricing.output_per_m) / 1000000.0;
    runningHist += inTok + outTok;
    totalIn += inTok; totalEq += eqTok; totalOut += outTok;
    curve.push({step: idx + 1, bridge_cum_usd: bridge, native_cum_usd: native, mode: t.mode || ''});
  });
  return {
    step_count: (steps || []).length, actual_bridge_usd: bridge, counterfactual_native_usd: native,
    saved_usd: native - bridge, saved_ratio: native > 0 ? (native - bridge) / native : 0.0,
    total_input_tokens: totalIn, total_equivalent_bridge_tokens: totalEq, total_output_tokens: totalOut, curve,
  };
}

function isPureOfflineMode() {
  if (baseUrl()) return false;
  if (!INIT_SNAP) return false;
  const proto = (typeof window !== 'undefined' && window.location) ? window.location.protocol : 'file:';
  return proto === 'file:' || proto === 'blob:' || proto === 'data:';
}

function refreshOfflineLocalView() {
  const sid = $('session-select').value;
  const src = STATE.steps.length ? STATE.steps : STATE.allOfflineSteps;
  const filtered = sid ? src.filter(s => s.sessionId === sid) : src;
  STATE.costComparison = computeCostComparisonJS(filtered, currentPricing());
  if (filtered.length) renderLatestStep();
  else renderCostPanel();
  if (isPureOfflineMode()) {
    $('conn-badge').className = 'badge ok';
    $('conn-badge').textContent = `离线战报已刷新 · 当前显示 ${filtered.length} 步`;
  }
}

function pricingQuerySuffix() {
  const p = $('pricing-preset').value;
  if (p === 'custom') {
    const i = Math.max(0, parseFloat($('price-in').value || '0'));
    const c = Math.max(0, parseFloat($('price-cache').value || '0'));
    const o = Math.max(0, parseFloat($('price-out').value || '0'));
    return `&preset=custom&in_rate=${i}&cache_rate=${c}&out_rate=${o}`;
  }
  return `&preset=${encodeURIComponent(p)}`;
}

$('pricing-preset').addEventListener('change', () => {
  $('custom-price-row').style.display = $('pricing-preset').value === 'custom' ? 'flex' : 'none';
  refreshOfflineLocalView();
  if (!isPureOfflineMode()) pollOnce();
});
['price-in', 'price-cache', 'price-out'].forEach(id => $(id).addEventListener('change', () => {
  refreshOfflineLocalView();
  if (!isPureOfflineMode()) pollOnce();
}));

function apiHeaders() {
  const h = {'Content-Type': 'application/json'};
  const tok = $('auth-token').value.trim();
  if (tok) h['Authorization'] = 'Bearer ' + tok;
  return h;
}

function baseUrl() {
  return $('server-url').value.trim().replace(/\/+$/, '');
}

function resolvePath(directPath, proxyPath) {
  const b = baseUrl();
  if (b) return b + directPath;
  if (STATE.directSameOrigin || (typeof window !== 'undefined' && window.location && window.location.pathname === '/monitor')) {
    return directPath;
  }
  return proxyPath;
}

async function apiGet(directPath, proxyPath) {
  const r = await fetch(resolvePath(directPath, proxyPath), {headers: apiHeaders()});
  if (!r.ok) throw new Error('HTTP ' + r.status);
  return await r.json();
}

async function apiPost(directPath, proxyPath, body) {
  const opts = {method: 'POST', headers: apiHeaders(), body: JSON.stringify(body)};
  let target = resolvePath(directPath, proxyPath);
  let r = await fetch(target, opts);
  if (r.status === 404 && !baseUrl() && target !== directPath) {
    STATE.directSameOrigin = true;
    r = await fetch(directPath, opts);
  }
  const data = await r.json();
  if (!r.ok || data.ok === false || data.type === 'error') {
    throw new Error(data.message || data.code || ('HTTP ' + r.status));
  }
  return data;
}

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function renderLayerHeatmap(slotsDetail, hookCount) {
  const wrap = $('layer-heatmap');
  let gains = [];
  if (slotsDetail && slotsDetail.length && Array.isArray(slotsDetail[0].layer_gains_mean)) {
    gains = slotsDetail[0].layer_gains_mean;
  } else {
    const n = hookCount || 32;
    gains = Array.from({length: n}, () => 0);
  }
  const n = Math.max(1, gains.length);
  const maxG = Math.max(0.01, ...gains.map(x => Math.abs(Number(x || 0))));
  const w = 520, h = 58, cellW = w / n;
  const rects = gains.map((g, i) => {
    const ratio = Math.min(1, Math.abs(Number(g || 0)) / maxG);
    const r = Math.round(15 + ratio * 5);
    const gr = Math.round(45 + ratio * 155);
    const bl = Math.round(75 + ratio * 95);
    return `<rect x="${(i * cellW).toFixed(1)}" y="6" width="${Math.max(2, cellW - 2).toFixed(1)}" height="32" rx="2" fill="rgb(${r},${gr},${bl})"><title>Hook pos #${i}: |g|=${Number(g||0).toFixed(4)}</title></rect>`;
  }).join('');
  wrap.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="58">${rects}<text x="2" y="52" fill="#94a3b8" font-size="10">Zone-II 首挂钩层</text><text x="${w - 92}" y="52" fill="#94a3b8" font-size="10">末挂钩层 (${n} 层)</text></svg>`;
}

function renderProfileBars(t) {
  const stages = [
    ['Prefill', Number(t.prefill_ms || 0), '#0284c7'],
    ['Decode', Number(t.decode_ms || 0), '#14b8a6'],
    ['Route', Number((t.bridge_inspector || {}).route_ms || 0), '#7c3aed'],
    ['Attr', Number((t.token_attribution || {}).attr_ms || 0), '#eab308'],
    ['Structurer', Number(t.structurer_ms || 0), '#ea580c'],
    ['Compile', Number(t.bridge_compile_ms || 0), '#22c55e'],
  ];
  const total = Math.max(1e-3, stages.reduce((a, b) => a + b[1], 0));
  const w = 520;
  let x = 0;
  const segs = stages.map(([name, ms, col]) => {
    const sw = (ms / total) * w;
    const el = `<rect x="${x.toFixed(1)}" y="4" width="${Math.max(0, sw).toFixed(1)}" height="22" fill="${col}"><title>${name}: ${ms.toFixed(2)} ms</title></rect>`;
    x += sw;
    return el;
  }).join('');
  const labels = stages.map(([name, ms, col], idx) =>
    `<text x="${idx * 86 + 2}" y="44" fill="${col}" font-size="10">${name} ${ms.toFixed(1)}ms</text>`
  ).join('');
  $('profile-bars').innerHTML = `<svg viewBox="0 0 ${w} 52" width="100%" height="52">${segs}${labels}</svg>`;
}

function renderCostPanel() {
  const c = STATE.costComparison || {
    step_count: 0, actual_bridge_usd: 0, counterfactual_native_usd: 0,
    saved_usd: 0, saved_ratio: 0, total_equivalent_bridge_tokens: 0, curve: [],
  };
  $('kpi-cost-bridge').textContent = '$' + Number(c.actual_bridge_usd || 0).toFixed(4);
  $('kpi-cost-native').textContent = '$' + Number(c.counterfactual_native_usd || 0).toFixed(4);
  $('kpi-cost-saved').textContent = (Number(c.saved_ratio || 0) * 100).toFixed(1) + '%';
  $('kpi-steps-count').textContent = '累计步数: ' + Number(c.step_count || 0);
  $('kpi-saved-toks').textContent = '桥等效接管累计: ' + Number(c.total_equivalent_bridge_tokens || 0) + ' tok';
  $('cost-save-badge').textContent = `累计节省: ${(Number(c.saved_ratio || 0) * 100).toFixed(1)}% ($${Number(c.saved_usd || 0).toFixed(4)})`;

  const w = 520, h = 115, pad = 24;
  if (!c.curve.length) {
    $('cost-svg-wrap').innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="115"><text x="16" y="60" fill="#64748b" font-size="12">等待步级流量绘制 O(T) vs O(T²) 成本曲线…</text></svg>`;
    return;
  }
  const maxY = Math.max(1e-6, ...c.curve.map(p => Math.max(p.bridge_cum_usd, p.native_cum_usd)));
  const xAt = i => c.curve.length === 1 ? w / 2 : pad + (i / (c.curve.length - 1)) * (w - pad * 2);
  const yAt = v => h - pad - (v / maxY) * (h - pad * 2);
  const ptsNat = c.curve.map((p, i) => `${xAt(i).toFixed(1)},${yAt(p.native_cum_usd).toFixed(1)}`).join(' ');
  const ptsBrg = c.curve.map((p, i) => `${xAt(i).toFixed(1)},${yAt(p.bridge_cum_usd).toFixed(1)}`).join(' ');
  $('cost-svg-wrap').innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="115">
    <line x1="${pad}" y1="${h-pad}" x2="${w-pad}" y2="${h-pad}" stroke="#334155"/>
    <polyline fill="none" stroke="#ea580c" stroke-width="2.2" stroke-dasharray="4,3" points="${ptsNat}"/>
    <polyline fill="none" stroke="#14b8a6" stroke-width="2.6" points="${ptsBrg}"/>
    <text x="${pad}" y="14" fill="#ea580c" font-size="10">-- 原生全量 O(T²)</text>
    <text x="${pad + 115}" y="14" fill="#14b8a6" font-size="10">── 模型桥 O(T)</text>
  </svg>`;
}

function renderLatestStep() {
  const sid = $('session-select').value;
  const filtered = sid ? STATE.steps.filter(s => s.sessionId === sid) : STATE.steps;
  if (!filtered.length) return;
  const last = filtered[filtered.length - 1];
  const t = last.serverTelemetry || {};
  const insp = t.bridge_inspector || {};
  const attr = t.token_attribution || null;
  $('step-meta').textContent = `Step #${t.step_index || filtered.length} · session=${last.sessionId} · mode=${t.mode}`;

  const hitConf = Number(insp.hit_confidence ?? t.bridge_hit_confidence ?? 0);
  $('kpi-hit-conf').textContent = (hitConf * 100).toFixed(1) + '%';
  $('bar-hit-conf').style.width = Math.min(100, hitConf * 100).toFixed(1) + '%';
  $('kpi-null-mass').textContent = `空槽抑制率 P'₀: ${((1 - hitConf) * 100).toFixed(1)}%`;

  const actCnt = Number(insp.active_slot_count ?? (t.selected_slot_ids || []).length ?? 0);
  const totCnt = Number(insp.total_slot_count ?? t.active_units ?? 0);
  $('kpi-slot-ratio').textContent = `${actCnt} / ${totCnt}`;
  $('bar-slot-ratio').style.width = (totCnt > 0 ? Math.min(100, (actCnt / totCnt) * 100) : 0).toFixed(1) + '%';
  $('kpi-track-mix').textContent = `CTX_STREAM: ${insp.ctx_slot_count ?? 0} · KB_OMEGA: ${insp.kb_slot_count ?? 0}`;

  const takeRate = Number(insp.parametric_takeover_rate ?? 0);
  $('kpi-takeover').textContent = (takeRate * 100).toFixed(1) + '%';
  $('bar-takeover').style.width = Math.min(100, takeRate * 100).toFixed(1) + '%';
  $('kpi-equiv-toks').textContent = `桥等效接管: ${insp.equivalent_bridge_tokens ?? 0} tok · 实发输入: ${t.input_tokens ?? 0} tok`;

  $('kpi-route-ms').textContent = Number(insp.route_ms || 0).toFixed(2) + ' ms';
  $('kpi-head-weights').textContent = 'heads: ' + (Array.isArray(insp.head_weights) ? insp.head_weights.map(x => Number(x).toFixed(2)).join('/') : '-');
  $('kpi-lex-weight').textContent = 'lex_w: ' + (insp.lex_weight !== undefined ? Number(insp.lex_weight).toFixed(3) : '-');

  const details = insp.selected_slots_detail || [];
  if (details.length) {
    $('active-slots-tbody').innerHTML = details.map(s => `<tr>
      <td class="mono">${esc(s.slot_id)}</td>
      <td>${esc(s.track)}</td>
      <td>${esc(s.seq_order)}</td>
      <td style="color:#5eead4;font-weight:600">${Number(s.mixture_weight || 0).toFixed(3)}</td>
      <td>${Number(s.keep_prob ?? 1).toFixed(2)}</td>
      <td class="mono">${Number(s.dense_score || 0).toFixed(2)} / ${Number(s.lex_norm || 0).toFixed(2)}</td>
      <td>${Number((s.scope_weight || 1) * (s.confidence || 1)).toFixed(2)}</td>
      <td>${esc(s.condition_type || '-')}</td>
      <td>${esc(s.private_bytes || 0)} B</td>
      <td>${esc((s.claim_preview || '').slice(0, 88))}</td>
    </tr>`).join('');
  } else {
    $('active-slots-tbody').innerHTML = `<tr><td colspan="10" style="color:var(--fg-muted)">本步未挂载参数槽（NULL 空读或纯标准模式）</td></tr>`;
  }

  if (attr && Array.isArray(attr.tokens)) {
    $('kpi-flip-rate').textContent = (Number(attr.bridge_flip_rate || 0) * 100).toFixed(1) + '%';
    $('kpi-flip-count').textContent = `翻转词数: ${attr.bridge_flip_count || 0} / ${attr.output_token_count || attr.tokens.length} tokens`;
    $('kpi-content-flip').textContent = (Number(attr.content_flip_rate || 0) * 100).toFixed(1) + '%';
    $('kpi-help-bits').textContent = Number(attr.bridge_help_bits || 0).toFixed(2) + ' bits';
    $('kpi-attr-ms').textContent = Number(attr.attr_ms || 0).toFixed(1) + ' ms';
    const box = $('token-stream');
    box.innerHTML = '';
    attr.tokens.forEach((tk, idx) => {
      const sp = document.createElement('span');
      const tier = tk.tier || 'base';
      sp.className = 'tok tok-' + tier;
      sp.textContent = tk.text;
      const info = `#${idx + 1} "${tk.text}" | tier=${tier} | P_bridge=${(Number(tk.p_bridge)*100).toFixed(1)}% vs P_base=${(Number(tk.p_base)*100).toFixed(1)}% | Δbits=${Number(tk.delta_bits)>=0?'+':''}${Number(tk.delta_bits).toFixed(3)}`;
      sp.title = info;
      sp.addEventListener('mouseenter', () => { $('token-detail-bar').textContent = info; });
      sp.addEventListener('click', () => { $('token-detail-bar').textContent = info; });
      box.appendChild(sp);
    });
  }

  const maxCap = details.length ? Math.max(...details.map(s => Number(s.sigma_over_gamma || 0))) : 0;
  $('kpi-sigma-cap').textContent = maxCap.toFixed(3);
  $('kpi-compile-ms').textContent = `最近编译耗时: ${Number(t.bridge_compile_ms || 0).toFixed(1)} ms`;
  $('kpi-slot-kb').textContent = (Number(t.per_factory_slot_bytes || 0) / 1024).toFixed(1) + ' KB';
  $('kpi-shared-mb').textContent = `模型提供商共享: ${(Number(t.provider_shared_bytes || 0) / 1048576).toFixed(1)} MB`;

  const aprobs = insp.action_probs || {};
  const entries = Object.entries(aprobs);
  if (entries.length) {
    entries.sort((a, b) => b[1] - a[1]);
    $('kpi-top-action').textContent = entries[0][0];
    $('kpi-action-dist').textContent = entries.slice(0, 3).map(([k, v]) => `${k[0]}:${Number(v).toFixed(2)}`).join(' ');
  }

  renderLayerHeatmap(details, 32);
  $('kpi-decode-tps').textContent = Number(t.decode_tok_per_s || 0).toFixed(1) + ' tok/s';
  $('kpi-decode-toks').textContent = `本步输出: ${t.output_tokens || 0} tok (${Number(t.decode_ms || 0).toFixed(0)} ms)`;
  $('kpi-ttft').textContent = Number(t.prefill_ms || 0).toFixed(1) + ' ms';
  $('kpi-prefill-tps').textContent = `Prefill 吞吐: ${Number(t.prefill_tok_per_s || 0)} tok/s`;
  $('kpi-kv-hit').textContent = (Number(t.cache_hit_rate || 0) * 100).toFixed(1) + '%';
  $('kpi-kv-toks').textContent = `命中 ${t.cache_hit_tokens || 0} / 输入 ${t.input_tokens || 0} tok`;
  renderProfileBars(t);
  renderCostPanel();
}

function renderStateSnapshot(st) {
  if (!st) return;
  STATE.lastMonitorState = st;
  const h = st.server_health || {};
  const activeMid = st.active_model_id || h.active_model_id || h.model_type || 'qwen';
  $('conn-badge').className = 'badge ok';
  $('conn-badge').textContent = `在线 · ${activeMid}`;
  $('hyper-geom-badge').textContent = 'geometry: ' + String(h.hyper_geometry_sha256 || 'D-route').slice(0, 12);
  const models = st.models || h.models || [];
  if (Array.isArray(models) && models.length) {
    const msel = $('model-select');
    const sig = JSON.stringify([activeMid, models.map(m => [m.model_id, m.label, !!m.loaded, !!m.available])]);
    if (msel.dataset.sig !== sig) {
      msel.dataset.sig = sig;
      msel.innerHTML = models.map(m => {
        const tag = m.loaded ? ' [当前已加载]' : (m.available ? ' [可切换]' : ' [权重未就绪]');
        return `<option value="${esc(m.model_id)}" ${m.available ? '' : 'disabled'}>${esc(m.label || m.model_id)}${tag}</option>`;
      }).join('');
      msel.value = activeMid;
    } else if (document.activeElement !== msel) {
      msel.value = activeMid;
    }
  }

  const v = st.gpu_vram || {};
  const alloc = Number(v.allocated_gib || 0), peak = Number(v.max_allocated_gib || 0), tot = Number(v.total_gib || 0);
  $('vram-badge').textContent = `VRAM: ${alloc.toFixed(2)} / ${tot.toFixed(1)} GiB`;
  $('kpi-vram').textContent = `${alloc.toFixed(2)} / ${peak.toFixed(2)} GiB`;
  $('kpi-vram-sub').textContent = `Reserved: ${Number(v.reserved_gib || 0).toFixed(2)} GiB · CPU Cache: ${st.cpu_cache_entries ?? 0}`;

  const sel = $('session-select');
  const prev = sel.value;
  const ids = st.active_session_ids || [];
  sel.innerHTML = '<option value="">全部会话（自动追踪最新）</option>' +
    ids.map(id => `<option value="${esc(id)}">${esc(id)}</option>`).join('');
  if (ids.includes(prev)) sel.value = prev;

  const ss = st.session_summary;
  if (ss) {
    $('omega-wm').textContent = `session=${ss.session_id} · watermark_seq=${ss.omega_watermark_seq}`;
    const rows = ss.slots_inspector || [];
    $('omega-tbody').innerHTML = rows.length ? rows.map(r => `<tr>
      <td class="mono">${esc(r.seq_order)}</td>
      <td class="mono">${esc(r.slot_id)}</td>
      <td>${esc(r.track)}</td>
      <td style="color:${r.valid ? '#86efac' : '#f87171'}">${r.valid ? 'ACTIVE 生效' : 'SUPERSEDED 旧值退位'}</td>
      <td>${esc((r.claim_preview || '').slice(0, 72))}</td>
    </tr>`).join('') : `<tr><td colspan="5" style="color:var(--fg-muted)">该会话暂无槽位</td></tr>`;
  }
}

async function pollOnce() {
  if (isPureOfflineMode()) {
    refreshOfflineLocalView();
    return;
  }
  try {
    const sid = $('session-select').value;
    const qs = sid ? `?session_id=${encodeURIComponent(sid)}` : '';
    let st;
    try {
      st = await apiGet('/v1/monitor/state' + qs, '/api/state' + qs);
    } catch {
      STATE.directSameOrigin = true;
      st = await apiGet('/v1/monitor/state' + qs, '/v1/monitor/state' + qs);
    }
    renderStateSnapshot(st);
    let tel;
    const tqs = `?since=0` + (sid ? `&session_id=${encodeURIComponent(sid)}` : '') + pricingQuerySuffix();
    try {
      tel = await apiGet('/v1/telemetry' + tqs, '/api/telemetry' + tqs);
    } catch {
      tel = await apiGet('/api/telemetry' + tqs, '/v1/telemetry' + tqs);
    }
    if (tel && tel.cost_comparison) {
      STATE.costComparison = tel.cost_comparison;
    }
    if (tel && Array.isArray(tel.steps)) {
      STATE.steps = tel.steps.slice();
      STATE.since = Number(tel.total || STATE.steps.length);
      if (STATE.steps.length) renderLatestStep();
      else renderCostPanel();
    } else {
      renderCostPanel();
    }
  } catch (err) {
    if (STATE.allOfflineSteps.length) {
      STATE.steps = STATE.allOfflineSteps.slice();
      refreshOfflineLocalView();
    } else {
      $('conn-badge').className = 'badge warn';
      $('conn-badge').textContent = '未连接: ' + err.message;
    }
  }
}

$('refresh-btn').addEventListener('click', pollOnce);
$('session-select').addEventListener('change', () => {
  if (isPureOfflineMode() || STATE.allOfflineSteps.length) {
    if (STATE.allOfflineSteps.length) STATE.steps = STATE.allOfflineSteps.slice();
    refreshOfflineLocalView();
    if (!isPureOfflineMode()) pollOnce();
  } else {
    STATE.since = 0;
    STATE.steps = [];
    pollOnce();
  }
});
$('model-select').addEventListener('change', async () => {
  const mid = $('model-select').value;
  if (!mid) return;
  $('conn-badge').className = 'badge warn';
  $('conn-badge').textContent = `正在切换加载 ${mid} 权重与桥模块…`;
  try {
    const sw = await apiPost('/v1/models/select', '/api/models/select', {model_id: mid});
    const matched = (sw.models || []).find(m => m.model_id === sw.active_model_id);
    if (matched && matched.pricing_preset && PRESET_PRICING_KEYS.includes(matched.pricing_preset)) {
      $('pricing-preset').value = matched.pricing_preset;
    }
    await pollOnce();
  } catch (e) {
    $('conn-badge').className = 'badge warn';
    $('conn-badge').textContent = '切模失败: ' + e.message;
  }
});
const PRESET_PRICING_KEYS = Object.keys(BOOT.presets || {});
$('auto-btn').addEventListener('click', () => {
  STATE.autoPoll = !STATE.autoPoll;
  $('auto-btn').textContent = '自动轮询: ' + (STATE.autoPoll ? '开' : '关');
});

$('export-btn').addEventListener('click', () => {
  const wasPolling = STATE.autoPoll;
  STATE.autoPoll = false;
  $('auto-btn').textContent = '自动轮询: 关';
  let tag = document.getElementById('mb-exported-snapshot');
  if (!tag) {
    tag = document.createElement('script');
    tag.id = 'mb-exported-snapshot';
    document.head.appendChild(tag);
  }
  const payload = JSON.stringify({
    state: STATE.lastMonitorState || null,
    telemetry: {steps: STATE.steps, total: STATE.steps.length},
    cost_comparison: STATE.costComparison || null,
  }).replace(/<\//g, '<\\/');
  tag.textContent = `window.__MB_EXPORTED_SNAPSHOT__ = ${payload};`;
  const snap = '<!doctype html>\n' + document.documentElement.outerHTML;
  STATE.autoPoll = wasPolling;
  $('auto-btn').textContent = '自动轮询: ' + (STATE.autoPoll ? '开' : '关');
  const blob = new Blob([snap], {type: 'text/html;charset=utf-8'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `model-bridge-live-monitor-${new Date().toISOString().slice(0,19).replace(/[:T]/g,'-')}.html`;
  a.click();
});

$('btn-ingest').addEventListener('click', async () => {
  const raw = $('ingest-text').value.trim();
  if (!raw) return;
  const sid = $('test-sid').value.trim() || 'live-random-test';
  const lines = raw.split(/\n+/).map(s => s.trim()).filter(Boolean);
  const turns = lines.map(line => {
    const tid = STATE.turnSeq++;
    const parts = line.split('||');
    const u = parts[0].replace(/^user:\s*/i, '').trim();
    const a = (parts[1] || 'Recorded.').replace(/^assistant:\s*/i, '').trim();
    return {turn_id: tid, msg_id: `${sid}:${tid}`, timestamp: new Date().toISOString(),
            user_text: u, assistant_text: a, tool_outcomes: []};
  });
  $('ingest-status').textContent = '正在编译入桥…';
  try {
    const body = {session_id: sid, workspace_id: sid, ingest_track: $('test-track').value,
                  near_window_tokens: Math.max(0, parseInt($('test-near').value || '0', 10)),
                  prewarm_notebook: true, prior_turn_history_chars: 0, bridge_delta_turns: turns};
    const res = await apiPost('/v1/bridge/ingest', '/api/ingest', body);
    $('ingest-status').textContent = `成功沉入 ${res.synced_turns} 轮 · 活跃槽=${res.active_units} · 编译=${Number(res.bridge_compile_ms||0).toFixed(1)}ms`;
    await pollOnce();
  } catch (e) {
    $('ingest-status').textContent = '失败: ' + e.message;
  }
});

function fmtArmMeta(arm) {
  if (!arm || !arm.telemetry) return '';
  const t = arm.telemetry;
  const peak = t.vram && t.vram.peak_gib !== undefined ? ` · PeakVRAM=${Number(t.vram.peak_gib).toFixed(2)}GiB` : '';
  return `in=${t.input_tokens ?? 0} tok · TTFT=${Number(t.prefill_ms || 0).toFixed(1)}ms · Decode=${Number(t.decode_tok_per_s || 0).toFixed(1)} tok/s${peak}`;
}

$('btn-probe').addEventListener('click', async () => {
  const prompt = $('probe-prompt').value.trim();
  if (!prompt) return;
  const sid = $('test-sid').value.trim() || 'live-random-test';
  $('probe-status').textContent = '正在模型桥推理与反事实归因…';
  try {
    const body = {session_id: sid, prompt, prior_turn_history_chars: 0, max_tokens: 256,
                  enable_raw_notebook: $('chk-notebook').checked,
                  include_attribution: $('chk-attr').checked, bridge_mode: 'on'};
    const res = await apiPost('/v1/bridge/probe', '/api/probe', body);
    $('ab-panel').style.display = 'grid';
    $('ab-bridge-meta').textContent = fmtArmMeta(res);
    $('ab-bridge-ans').textContent = res.answer || res.text || '';
    $('ab-native-meta').textContent = '';
    $('ab-native-ans').textContent = '（点击金色按钮可同历史运行原生全量 KV Cache 与零历史底座三向对照）';
    $('ab-base-meta').textContent = '';
    $('ab-base-ans').textContent = '（点击金色按钮可运行零历史底座控制组）';
    $('probe-status').textContent = `完成 · TTFT=${Number((res.telemetry||{}).prefill_ms||0).toFixed(1)}ms · Decode=${Number((res.telemetry||{}).decode_tok_per_s||0).toFixed(1)} tok/s`;
    await pollOnce();
  } catch (e) {
    $('probe-status').textContent = '失败: ' + e.message;
  }
});

$('btn-ab').addEventListener('click', async () => {
  const prompt = $('probe-prompt').value.trim();
  if (!prompt) return;
  const sid = $('test-sid').value.trim() || 'live-random-test';
  $('probe-status').textContent = '正在执行同历史「滚动参数桥 vs 原生全量 KV Cache vs 零历史纯底座」三向对照…';
  try {
    const ab = await apiPost('/v1/bridge/native_compare', '/api/ab_compare', {
      session_id: sid, prompt, enable_raw_notebook: $('chk-notebook').checked,
      include_zero_base: true, max_tokens: 256, prior_turn_history_chars: 0,
    });
    const nat = ab.native_kv || {};
    const zbase = ab.zero_base || ab.base || {};
    $('ab-panel').style.display = 'grid';
    $('ab-bridge-meta').textContent = fmtArmMeta(ab.bridge);
    $('ab-bridge-ans').textContent = (ab.bridge && (ab.bridge.answer || ab.bridge.text)) || '';
    $('ab-native-meta').textContent = fmtArmMeta(nat);
    $('ab-native-ans').textContent = nat.answer || nat.text || '';
    $('ab-base-meta').textContent = fmtArmMeta(zbase);
    $('ab-base-ans').textContent = zbase.answer || zbase.text || '';
    const bIn = ab.bridge?.telemetry?.input_tokens ?? 0;
    const nIn = nat?.telemetry?.input_tokens ?? 0;
    $('probe-status').textContent = `三向对照完成 (${ab.model_id || ''}) · 输入词元: 桥 ${bIn} vs 原生KV ${nIn} tok · Flip=${((ab.bridge?.telemetry?.token_attribution?.bridge_flip_rate||0)*100).toFixed(1)}%`;
    await pollOnce();
  } catch (e) {
    $('probe-status').textContent = '失败: ' + e.message;
  }
});

renderLayerHeatmap([], 32);
const initSnap = BOOT.initialSnapshot || window.__MB_EXPORTED_SNAPSHOT__ || null;
if (initSnap) {
  STATE.autoPoll = false;
  $('auto-btn').textContent = '自动轮询: 关';
  const snap = initSnap;
  STATE.costComparison = snap.cost_comparison || null;
  if (snap.telemetry && Array.isArray(snap.telemetry.steps)) {
    STATE.steps = snap.telemetry.steps.slice();
    STATE.since = Number(snap.telemetry.total || STATE.steps.length);
  }
  renderStateSnapshot(snap.state || null);
  renderLatestStep();
  renderCostPanel();
} else {
  renderCostPanel();
  pollOnce();
}
setInterval(() => { if (STATE.autoPoll) pollOnce(); }, 1800);
</script>
</body>
</html>
"""
