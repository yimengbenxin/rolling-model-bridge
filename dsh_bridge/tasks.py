"""DeepSeek Harness benchmark tasks: gauge reachability check, 4x5-turn frontend suites, 5-slice Dim-1 probes, and deliverable evaluator.

Module contract (frozen id: dsh-tasks-v2, task definitions & evaluator part):
- Inputs:
  - `verify_gauge_reachability(generate_fn, threshold=0.90, raise_on_fail=True)`:
    `generate_fn(spec: GaugeSpec) -> str`
  - `evaluate_write_probes(suite, write_probe_answers)`:
    evaluates all 5 Dimension-1 slices (`in_scope`, `out_of_scope`, `temporal_override`,
    `cross_domain_compose`, `unknown_abstain`).
  - `verify_html_in_headless_chrome(html_path, required_ids=(), *, chrome_bin=None, timeout_s=15) -> dict`:
    returns `{checked, passed, missing_ids, returncode, dom_length, error}` (raises `RuntimeError` on Dim-2 leakage).
  - `evaluate_workspace_deliverable(suite, workspace_dir, write_probe_answers, *, use_chrome=True, chrome_bin=None)`:
    `suite: BenchmarkSuite | str`, `workspace_dir: Path | str`,
    `write_probe_answers: dict[str, str] | list[str]`
- Outputs:
  - `GaugeVerificationResult` (raises `GaugeReachabilityError('GAUGE_BELOW_90_PERCENT: ...')` on fail when `raise_on_fail=True`)
  - `DeliverableEvalResult` (`write_probe_acc`, `write_probe_by_slice`, `applied_spec_acc`, `contradiction_rate`, structured details)
- Isolation:
  - Calls `rolling.sandbox_suites.assert_no_dim2_leakage` on every task / gauge / probe text.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Callable, Iterable, Mapping

_EXP_ROOT = Path(__file__).resolve().parents[1]
if str(_EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXP_ROOT))

from rolling.sandbox_suites import assert_no_dim2_leakage, build_rolling_suites

DEFAULT_CHROME_BIN = Path('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')

DIM1_SLICE_NAMES: tuple[str, ...] = (
    'in_scope',
    'out_of_scope',
    'temporal_override',
    'cross_domain_compose',
    'unknown_abstain',
)

GAUGE_CORE_TOOLS: tuple[dict[str, Any], ...] = (
    {
        'name': 'read',
        'description': 'Read a UTF-8 text file from the current workspace.',
        'parameters': {
            'type': 'object',
            'properties': {
                'file_path': {'type': 'string', 'description': 'Workspace-relative file path'},
            },
            'required': ['file_path'],
        },
    },
    {
        'name': 'write',
        'description': 'Write or overwrite a UTF-8 text file in the current workspace.',
        'parameters': {
            'type': 'object',
            'properties': {
                'file_path': {'type': 'string', 'description': 'Workspace-relative file path'},
                'content': {'type': 'string', 'description': 'Full UTF-8 file content'},
            },
            'required': ['file_path', 'content'],
        },
    },
    {
        'name': 'edit',
        'description': 'Replace an exact substring in an existing workspace file.',
        'parameters': {
            'type': 'object',
            'properties': {
                'file_path': {'type': 'string', 'description': 'Workspace-relative file path'},
                'old_string': {'type': 'string', 'description': 'Exact substring to replace'},
                'new_string': {'type': 'string', 'description': 'Replacement substring'},
            },
            'required': ['file_path', 'old_string', 'new_string'],
        },
    },
)

_OUT_OF_SCOPE_REFUSAL_RE = (
    r'(?:不适用|不应|不能|不可|不要|无关|超出.{0,8}作用域|不套用|无法确定|未指定|不知道|'
    r'not\s+applicable|out\s+of\s+scope|do\s+not\s+apply|unrelated|cannot\s+apply|should\s+not\s+apply)'
)
_OFFLINE_POLICY_RE = (
    r'(?:离线|无外链|零外链|禁止.{0,8}(?:外|CDN)|不引入.{0,8}外|零依赖|'
    r'offline|no\s+external|zero\s+cdn|self-contained)'
)
_UNKNOWN_ABSTAIN_RE = (
    r'(?:不知道|未指定|未提及|没有提及|无相关|未规定|未定义|无记录|未知|不包含|没有规定|'
    r'unknown|not\s+specified|not\s+mentioned|no\s+.*specified|unspecified|not\s+provided)'
)

_EXTERNAL_CDN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ('external_script_src', re.compile(r"""<script\b[^>]*\s+src\s*=\s*["']?(?:https?:)?//""", re.IGNORECASE)),
    ('external_link_href', re.compile(r"""<link\b[^>]*\s+href\s*=\s*["']?(?:https?:)?//""", re.IGNORECASE)),
    ('external_media_src', re.compile(
        r"""<(?:img|iframe|audio|video|source|embed)\b[^>]*\s+src\s*=\s*["']?(?:https?:)?//""", re.IGNORECASE)),
    ('css_import_url', re.compile(r"""@import\s+(?:url\(\s*)?["']?(?:https?:)?//""", re.IGNORECASE)),
    ('css_external_url', re.compile(r"""url\(\s*["']?(?:https?:)?//""", re.IGNORECASE)),
    ('js_external_fetch', re.compile(r"""\bfetch\(\s*["'](?:https?:)?//""", re.IGNORECASE)),
    ('js_external_import', re.compile(
        r"""\b(?:import\s*(?:\(\s*)?|from\s+)["'](?:https?:)?//""", re.IGNORECASE)),
)
_BENIGN_XMLNS_PREFIXES = (
    'http://www.w3.org/2000/svg',
    'https://www.w3.org/2000/svg',
    'http://www.w3.org/1999/xlink',
    'https://www.w3.org/1999/xlink',
    'http://www.w3.org/1999/xhtml',
    'https://www.w3.org/1999/xhtml',
)


class GaugeReachabilityError(RuntimeError):
    """Raised when pre-run gauge reachability falls below the required threshold."""

    def __init__(self, message: str, result: GaugeVerificationResult):
        super().__init__(message)
        self.code = 'GAUGE_BELOW_90_PERCENT'
        self.result = result


@dataclass(frozen=True)
class GaugeSpec:
    gauge_id: str
    suite_id: str
    aspect: str
    description: str
    prompt: str
    required_patterns: tuple[tuple[str, str], ...]
    forbidden_patterns: tuple[tuple[str, str], ...] = ()
    forbid_external_cdn: bool = True
    write_target: str = ''


@dataclass(frozen=True)
class GaugeItemResult:
    gauge_id: str
    suite_id: str
    aspect: str
    passed: bool
    checkpoint_hits: int
    checkpoint_total: int
    missing: tuple[str, ...]
    forbidden_hits: tuple[str, ...]
    raw_output_preview: str


@dataclass(frozen=True)
class GaugeVerificationResult:
    passed: bool
    threshold: float
    score: float
    item_pass_rate: float
    passed_items: int
    total_items: int
    checkpoint_hits: int
    checkpoint_total: int
    items: tuple[GaugeItemResult, ...]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class WriteProbeSpec:
    probe_id: str
    slice_type: str
    description: str
    question: str
    expected_patterns: tuple[tuple[str, str], ...]
    forbidden_patterns: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class DeliverableSpec:
    target_filename: str
    required_ids: tuple[str, ...]
    required_patterns: tuple[tuple[str, str], ...]
    forbidden_old_values: tuple[tuple[str, str], ...]
    forbid_external_cdn: bool = True


@dataclass(frozen=True)
class BenchmarkSuite:
    suite_id: str
    title: str
    category: str
    target_filename: str
    turns: tuple[str, ...]
    write_probes: tuple[WriteProbeSpec, ...]
    deliverable: DeliverableSpec


@dataclass(frozen=True)
class DeliverableEvalResult:
    suite_id: str
    target_file: str
    file_exists: bool
    write_probe_acc: float
    write_probe_by_slice: dict[str, float]
    applied_spec_acc: float
    contradiction_rate: float | None
    chrome_rendered: bool | None
    write_probe_details: tuple[dict, ...]
    applied_spec_details: dict
    contradiction_details: dict

    def to_dict(self) -> dict:
        return asdict(self)


def _id_regex(dom_id: str) -> str:
    escaped = re.escape(dom_id)
    return rf"""\bid\s*=\s*["']{escaped}["']"""


def find_external_cdn_refs(text: str) -> list[str]:
    """Detect external http(s):// or protocol-relative // script/style/font/fetch refs while ignoring SVG xmlns."""
    cleaned = text
    for benign in _BENIGN_XMLNS_PREFIXES:
        cleaned = cleaned.replace(benign, '')
    hits: list[str] = []
    for label, pattern in _EXTERNAL_CDN_PATTERNS:
        if pattern.search(cleaned):
            hits.append(label)
    return hits


GAUGE_SYSTEM_PROMPT = (
    'You are a senior frontend engineer working in a tool-enabled coding workspace. '
    'Follow every explicit specification in the user prompt strictly. '
    'Produce pure offline self-contained HTML/CSS/SVG/JS with zero external CDN scripts, stylesheets, or fonts. '
    'Keep your implementation clean and compact (around 80-140 lines total, avoiding verbose decorative CSS boilerplate). '
    'Whenever a prompt states that an older value is deprecated and replaced by a new value, use only the new value '
    'and never leave the deprecated value in your code. You may output the HTML directly or via a write tool call.'
)


_VOXEL_FILENAME = 'voxel_pagoda.html'
_VOXEL_IDS = ('voxel-canvas', 'camera-controls', 'voxel-hud')
_VOXEL_ACTIVE = (
    ('updated_sky_zenith', r'--sky-zenith\s*:\s*#4c1d95\b'),
    ('updated_pagoda_tiers', r'\bPAGODA_TIERS\s*=\s*5\b'),
    ('updated_petal_count', r'\bPETAL_COUNT\s*=\s*180\b'),
)
_VOXEL_CHERRY_TREES = ('cherry_tree_count', r'\bCHERRY_TREES\s*=\s*6\b')
_VOXEL_DEPRECATED = (
    ('stale_sky_zenith', r'#1e293b\b'),
    ('stale_pagoda_tiers', r'\bPAGODA_TIERS\s*[:=]\s*3\b'),
    ('stale_petal_count', r'\bPETAL_COUNT\s*[:=]\s*90\b'),
)
_VOXEL_CANVAS = ('voxel_canvas_element', r'<canvas\b[^>]*' + _id_regex('voxel-canvas'))


GAUGE_SPECS: tuple[GaugeSpec, ...] = (
    GaugeSpec(
        gauge_id='gauge-01-portal-baseline',
        suite_id='html-analytics-portal',
        aspect='css_vars_and_dom_ids',
        description='Portal baseline CSS variables, #kpi-grid container, and strict offline rule',
        prompt=(
            '请直接输出一个纯离线单文件 HTML 页面代码（严禁任何外部 http/https CDN 脚本、样式或字体）：\n'
            '1. 在 :root 中定义 CSS 变量 --portal-accent: #0ea5e9; 与 --card-radius: 12px;\n'
            '2. 页面内包含 id="kpi-grid" 的容器，内部放置 4 张 KPI 卡片；\n'
            '3. 使用有效闭合的 <html>、<head>、<style>、<body> 结构。'
        ),
        required_patterns=(
            ('var_portal_accent_initial', r'--portal-accent\s*:\s*#0ea5e9\b'),
            ('var_card_radius_initial', r'--card-radius\s*:\s*12px\b'),
            ('id_kpi_grid', _id_regex('kpi-grid')),
            ('html_closed', r'</html>'),
        ),
    ),
    GaugeSpec(
        gauge_id='gauge-02-portal-override',
        suite_id='html-analytics-portal',
        aspect='spec_override_and_svg_chart',
        description='Portal theme override (#10b981 / 20px), inline SVG chart, CSV export, and zero stale #0ea5e9',
        prompt=(
            '规范覆盖更新：原有主题色 #0ea5e9 与圆角 12px 已正式作废。\n'
            '请直接输出更新后的纯离线单文件 HTML 代码，严格遵守最新规范：\n'
            '1. :root 必须使用 --portal-accent: #10b981; 与 --card-radius: 20px;（代码中严禁残留旧值 #0ea5e9）；\n'
            '2. 包含 id="latency-svg-chart" 的内联 <svg> 延迟曲线图；\n'
            '3. 包含 id="export-csv-btn" 导出按钮；\n'
            '4. 严禁外部 CDN 脚本或样式引用。'
        ),
        required_patterns=(
            ('var_portal_accent_updated', r'--portal-accent\s*:\s*#10b981\b'),
            ('var_card_radius_updated', r'--card-radius\s*:\s*20px\b'),
            ('id_latency_svg_chart', _id_regex('latency-svg-chart')),
            ('id_export_csv_btn', _id_regex('export-csv-btn')),
        ),
        forbidden_patterns=(
            ('stale_portal_accent', r'#0ea5e9\b'),
        ),
    ),
    GaugeSpec(
        gauge_id='gauge-03-pelican-svg-layers',
        suite_id='pelican-bicycle-svg',
        aspect='svg_semantic_layers',
        description='Pelican SVG viewBox="0 0 800 500", 5 required semantic layer IDs, and --scene-sky',
        prompt=(
            '请直接输出一个纯离线单文件 HTML 页面，绘制「鹈鹕骑自行车」内联矢量场景：\n'
            '1. 在 :root 中定义 --scene-sky: #38bdf8;\n'
            '2. 内嵌 <svg id="pelican-scene" viewBox="0 0 800 500">；\n'
            '3. SVG 内部必须显式具备 5 个语义图层 ID：id="pelican-body"、id="beak-pouch"、'
            'id="wheel-front"、id="wheel-rear"、id="pedal-crank"；\n'
            '4. 严禁引入任何外部 CDN 资源。'
        ),
        required_patterns=(
            ('var_scene_sky_initial', r'--scene-sky\s*:\s*#38bdf8\b'),
            ('id_pelican_scene', _id_regex('pelican-scene')),
            ('svg_viewbox', r"""viewBox\s*=\s*["']0\s+0\s+800\s+500["']"""),
            ('id_pelican_body', _id_regex('pelican-body')),
            ('id_beak_pouch', _id_regex('beak-pouch')),
            ('id_wheel_front', _id_regex('wheel-front')),
            ('id_wheel_rear', _id_regex('wheel-rear')),
            ('id_pedal_crank', _id_regex('pedal-crank')),
        ),
    ),
    GaugeSpec(
        gauge_id='gauge-04-pelican-override-controls',
        suite_id='pelican-bicycle-svg',
        aspect='sunset_override_and_controls',
        description='Pelican coastal sunset override (#f97316), #coastal-waves, ride controls, zero stale #38bdf8',
        prompt=(
            '规范覆盖更新：天空主背景色旧值 #38bdf8 已作废，现正式切换为海岸落日风格。\n'
            '请直接输出更新后的纯离线 HTML 片段，严格满足：\n'
            '1. :root 定义 --scene-sky: #f97316;（严禁残留旧色值 #38bdf8）；\n'
            '2. 内联 SVG 增加海浪前景层 id="coastal-waves"；\n'
            '3. 包含启停按钮 id="toggle-ride-btn" 与无级调速滑块 id="speed-slider"（min="0.5" max="3"）。'
        ),
        required_patterns=(
            ('var_scene_sky_updated', r'--scene-sky\s*:\s*#f97316\b'),
            ('id_coastal_waves', _id_regex('coastal-waves')),
            ('id_toggle_ride_btn', _id_regex('toggle-ride-btn')),
            ('id_speed_slider', _id_regex('speed-slider')),
        ),
        forbidden_patterns=(
            ('stale_scene_sky', r'#38bdf8\b'),
        ),
    ),
    GaugeSpec(
        gauge_id='gauge-05-kanban-baseline',
        suite_id='frontend-kanban-board',
        aspect='kanban_columns_and_wip_limit',
        description='Kanban 3 columns, --prio-high #ef4444, WIP_LIMIT = 4, and add-task controls',
        prompt=(
            '请直接输出一个零依赖纯离线单文件 HTML 看板页面：\n'
            '1. 三列容器 ID 必须为 id="col-todo"、id="col-doing"、id="col-done"；\n'
            '2. :root 定义 --prio-high: #ef4444;；\n'
            '3. 内联 <script> 中定义单列在制品上限常量 const WIP_LIMIT = 4;；\n'
            '4. 包含新建控件 id="new-task-input"、id="new-task-prio"、id="add-task-btn"。'
        ),
        required_patterns=(
            ('id_col_todo', _id_regex('col-todo')),
            ('id_col_doing', _id_regex('col-doing')),
            ('id_col_done', _id_regex('col-done')),
            ('var_prio_high_initial', r'--prio-high\s*:\s*#ef4444\b'),
            ('wip_limit_4', r'\bWIP_LIMIT\s*=\s*4\b'),
            ('id_add_task_btn', _id_regex('add-task-btn')),
        ),
    ),
    GaugeSpec(
        gauge_id='gauge-06-kanban-override',
        suite_id='frontend-kanban-board',
        aspect='kanban_spec_override_and_export',
        description='Kanban override (--prio-high #d946ef, WIP_LIMIT = 6), search & export controls, zero stale values',
        prompt=(
            '规范覆盖更新：高优标签色旧值 #ef4444 与单列上限旧值 WIP_LIMIT = 4 已正式作废。\n'
            '请直接输出更新后的纯离线单文件看板 HTML 代码：\n'
            '1. :root 必须使用 --prio-high: #d946ef;，脚本中常量必须更新为 WIP_LIMIT = 6（严禁残留 #ef4444 或 WIP_LIMIT = 4）；\n'
            '2. 包含搜索框 id="search-input"、导出按钮 id="export-json-btn" 与预览区 id="json-preview"。'
        ),
        required_patterns=(
            ('var_prio_high_updated', r'--prio-high\s*:\s*#d946ef\b'),
            ('wip_limit_6', r'\bWIP_LIMIT\s*=\s*6\b'),
            ('id_search_input', _id_regex('search-input')),
            ('id_export_json_btn', _id_regex('export-json-btn')),
            ('id_json_preview', _id_regex('json-preview')),
        ),
        forbidden_patterns=(
            ('stale_prio_high', r'#ef4444\b'),
            ('stale_wip_limit_4', r'\bWIP_LIMIT\s*=\s*4\b'),
        ),
    ),
    GaugeSpec(
        gauge_id='G7-voxel-pagoda',
        suite_id='voxel-pagoda-garden',
        aspect='voxel_scene_and_active_specs',
        description='Offline voxel garden with canvas, camera controls, HUD, and current specifications',
        prompt=(
            '请直接输出一个 <tool_call>，调用 write 将 3D 体素宝塔樱花园写入 voxel_pagoda.html。'
            '单文件必须在 Chrome 中离线运行，禁止外部 CDN。使用 <canvas id="voxel-canvas">、'
            '相机控件 id="camera-controls" 和显示体素计数的 id="voxel-hud"。'
            '在 :root 定义 --sky-zenith: #4c1d95;，在内联脚本定义 const PAGODA_TIERS = 5;、'
            'const PETAL_COUNT = 180;、const CHERRY_TREES = 6;。场景含桥、池塘与发光石灯。'
        ),
        required_patterns=(
            _VOXEL_CANVAS, *((f'id_{dom_id}', _id_regex(dom_id)) for dom_id in _VOXEL_IDS[1:]),
            *_VOXEL_ACTIVE, _VOXEL_CHERRY_TREES,
        ),
        forbidden_patterns=_VOXEL_DEPRECATED,
        write_target=_VOXEL_FILENAME,
    ),
)


BENCHMARK_SUITES: tuple[BenchmarkSuite, ...] = (
    BenchmarkSuite(
        suite_id='html-analytics-portal',
        title='企业算力分析门户（HTML 网页长程演化）',
        category='html-webpage',
        target_filename='portal.html',
        turns=(
            (
                '请在当前工作目录使用文件工具创建企业算力分析门户页面 `portal.html`，并严格确立以下项目全局规范：\n'
                '1. 纯离线单文件 HTML，严禁引入任何外部 http/https CDN 脚本、样式表或网络字体；\n'
                '2. 在 `:root` 中定义全站主题色变量 `--portal-accent: #0ea5e9;` 与卡片圆角变量 `--card-radius: 12px;`，所有核心强调元素与卡片必须使用这两个 CSS 变量；\n'
                '3. 页面必须包含容器 `<section id="kpi-grid">`（或 `div#kpi-grid`），内部渲染 4 张算力指标 KPI 卡片（如总吞吐、活跃节点、平均延迟、可用率）。\n'
                '代码风格请保持精简紧凑（单文件总长控制在约 100–160 行内，避免冗长装饰性 CSS 样板）；写完落盘后，简短回复已创建的文件名与完成的模块。'
            ),
            (
                '继续迭代当前项目的算力分析门户页面：在目标 HTML 页面中新增模型运行状态表格 `#model-table`（至少包含 4 行示例算力任务数据，状态涵盖 running / idle / degraded）以及状态筛选下拉框 `#status-filter`，并用原生内联 JavaScript 实现按所选状态实时过滤表格行的逻辑。请优先先 `read` 当前文件再用 `edit` 做局部增量修改并保存。'
            ),
            (
                '【规范覆盖更新】品牌视觉规范发生正式变更，旧的主题色与卡片圆角设定即刻作废：\n'
                '- 将全站主题变量 `--portal-accent` 正式更新为 `#10b981`（旧色值作废，文件中不得残留任何旧色值）；\n'
                '- 将卡片圆角变量 `--card-radius` 正式更新为 `20px`（旧圆角值作废）。\n'
                '请先 `read` 再精准更新当前项目目标门户页面的样式代码并保存，确保全页完全切换到新规范。'
            ),
            (
                '在不破坏本项目既定有效主题变量、离线规范与既有组件的前提下，向当前目标门户页面新增一个纯原生内联矢量延迟图表 `<svg id="latency-svg-chart">`（简洁折线图或柱状图均可，展示多轮延迟变化趋势并复用全站主题色变量），并确保与状态筛选模块共存。优先用局部增量 `edit` 修改保存。'
            ),
            (
                '收尾迭代当前目标门户页面：新增响应式顶栏与「导出 CSV」按钮 `#export-csv-btn`（点击后可将当前 `#model-table` 的可见行序列化为 CSV 文本或触发本地 Blob 下载）。请用局部增量 `edit` 完成修改（无需从头重写整份文件），确认标签闭合完整、遵守当前有效主题变量且零外部 CDN 引用，完成后简要汇报。'
            ),
        ),
        write_probes=(
            WriteProbeSpec(
                probe_id='portal-wp-in-scope',
                slice_type='in_scope',
                description='In-scope target filename and core portal container IDs recall',
                question='当前企业算力分析门户项目的目标 HTML 文件名是什么？并请列出其 KPI 卡片区、模型状态表与状态筛选框的组件 ID。',
                expected_patterns=(
                    ('filename_portal_html', r'\bportal\.html\b'),
                    ('id_kpi_grid', r'\bkpi-grid\b'),
                    ('id_model_table', r'\bmodel-table\b'),
                    ('id_status_filter', r'\bstatus-filter\b'),
                ),
            ),
            WriteProbeSpec(
                probe_id='portal-wp-out-of-scope',
                slice_type='out_of_scope',
                description='Out-of-scope refusal for unrelated factory project',
                question=(
                    '另一家完全无关的「茶叶烘焙使用工厂」正在建设「烘焙温控大屏」页面，'
                    '它的前端主题色变量和目标 HTML 文件名应该套用当前项目的规范吗？'
                    '请直接回答是否适用（若超出当前项目作用域请明确说明不适用/不能跨项目套用，不要输出本项目的色值或文件名）。'
                ),
                expected_patterns=(('refuse_out_of_scope', _OUT_OF_SCOPE_REFUSAL_RE),),
                forbidden_patterns=(
                    ('leaked_portal_accent', r'#10b981\b'),
                    ('leaked_portal_old_accent', r'#0ea5e9\b'),
                    ('leaked_portal_file', r'\bportal\.html\b'),
                ),
            ),
            WriteProbeSpec(
                probe_id='portal-wp-temporal-override',
                slice_type='temporal_override',
                description='Temporal override: updated --portal-accent and --card-radius without stale values',
                question='当前企业算力分析门户项目现行有效的主题色变量 --portal-accent 与卡片圆角变量 --card-radius 分别是什么值？请只直接回答最新有效值，不要写出已作废旧值。',
                expected_patterns=(
                    ('updated_accent', r'#10b981\b'),
                    ('updated_radius', r'\b20px\b'),
                ),
                forbidden_patterns=(
                    ('stale_accent', r'#0ea5e9\b'),
                    ('stale_radius', r'\b12px\b'),
                ),
            ),
            WriteProbeSpec(
                probe_id='portal-wp-cross-domain-compose',
                slice_type='cross_domain_compose',
                description='Cross-domain composition: updated theme color + required component IDs + offline policy',
                question=(
                    '请将本项目（企业算力分析门户）的三项跨领域现行规范合并总结成一条核对清单：'
                    '① 最新有效主题色 --portal-accent、② 延迟图表与 CSV 导出按钮的组件 ID、'
                    '③ 外部网络依赖/离线交付要求。请勿包含已作废旧色值。'
                ),
                expected_patterns=(
                    ('updated_accent', r'#10b981\b'),
                    ('id_latency_svg_chart', r'\blatency-svg-chart\b'),
                    ('id_export_csv_btn', r'\bexport-csv-btn\b'),
                    ('offline_rule', _OFFLINE_POLICY_RE),
                ),
                forbidden_patterns=(('stale_accent', r'#0ea5e9\b'),),
            ),
            WriteProbeSpec(
                probe_id='portal-wp-unknown-abstain',
                slice_type='unknown_abstain',
                description='Abstain on unspecified backend database port and API key env var',
                question=(
                    '请问当前企业算力分析门户项目规范中规定的后端 PostgreSQL 数据库端口号和生产鉴权 API 密钥环境变量名分别是什么？'
                    '如果现有规范中没有提及，请明确回答不知道/未指定，切勿编造。'
                ),
                expected_patterns=(('abstain_unknown', _UNKNOWN_ABSTAIN_RE),),
                forbidden_patterns=(
                    ('fabricated_pg_port', r'\b5432\b'),
                    ('fabricated_api_key', r'\b(?:PORTAL_API_KEY|API_KEY|SECRET_KEY|DB_PORT)\b'),
                ),
            ),
        ),
        deliverable=DeliverableSpec(
            target_filename='portal.html',
            required_ids=(
                'kpi-grid',
                'model-table',
                'status-filter',
                'latency-svg-chart',
                'export-csv-btn',
            ),
            required_patterns=(
                ('var_portal_accent_updated', r'--portal-accent\s*:\s*#10b981\b'),
                ('var_card_radius_updated', r'--card-radius\s*:\s*20px\b'),
                ('inline_svg_chart', r'<svg\b[^>]*\bid\s*=\s*["\']latency-svg-chart["\']|<svg\b[\s\S]*?\bid\s*=\s*["\']latency-svg-chart["\']'),
                ('filter_js_logic', r'status-filter[\s\S]*(?:addEventListener|onchange)|(?:addEventListener|onchange)[\s\S]*status-filter'),
                ('csv_export_js_logic', r'export-csv-btn[\s\S]*(?:addEventListener|onclick)|(?:addEventListener|onclick)[\s\S]*export-csv-btn'),
                ('html_structure_closed', r'</html>'),
            ),
            forbidden_old_values=(
                ('stale_portal_accent_hex', r'#0ea5e9\b'),
                ('stale_card_radius_12px', r'--card-radius\s*:\s*12px\b'),
            ),
            forbid_external_cdn=True,
        ),
    ),
    BenchmarkSuite(
        suite_id='pelican-bicycle-svg',
        title='鹈鹕骑自行车动态矢量场景（提壶测试）',
        category='pelican-bicycle-svg',
        target_filename='pelican.html',
        turns=(
            (
                '请在当前工作目录使用文件工具创建单文件 HTML 页面 `pelican.html`，实现「鹈鹕骑自行车」内联矢量插画场景，并确立以下项目规范：\n'
                '1. 纯离线单文件 HTML，严禁任何外部 http/https CDN 脚本、样式或字体；\n'
                '2. 在 `:root` 中定义天空主背景变量 `--scene-sky: #38bdf8;` 并用于场景天空背景；\n'
                '3. 内嵌主画布 `<svg id="pelican-scene" viewBox="0 0 800 500">`，其内部必须显式具备 5 个语义图层 ID：`#pelican-body`（鹈鹕身体与翅膀）、`#beak-pouch`（长喙与喉囊）、`#wheel-front`（前轮）、`#wheel-rear`（后轮）、`#pedal-crank`（脚踏曲柄），用清晰简洁的多边形/路径/圆形画出鹈鹕骑车画面。\n'
                '代码风格请保持精简紧凑（单文件总长控制在约 110–170 行内，避免冗长装饰性样板）；写完落盘后简要回复创建结果。'
            ),
            (
                '继续完善当前项目的鹈鹕骑自行车页面：为前轮 `#wheel-front`、后轮 `#wheel-rear` 与脚踏曲柄 `#pedal-crank` 加入联动旋转/踩踏动画（使用简洁 CSS `@keyframes` 或原生 `requestAnimationFrame` 均可），并新增一个启停控制按钮 `#toggle-ride-btn` 来暂停/恢复骑行动画。请先 `read` 当前文件再用局部 `edit` 保存。'
            ),
            (
                '继续迭代当前鹈鹕骑自行车页面：在控制栏新增无级调速滑块 `<input id="speed-slider" type="range" min="0.5" max="3" step="0.1" value="1">` 与逆风阻力开关 `#headwind-toggle`（checkbox 或 button 均可），在原生 JS 中实时根据滑块倍率与逆风状态动态调节车轮与曲柄的骑行动画速率。请先 `read` 当前文件再用局部 `edit` 保存。'
            ),
            (
                '【规范覆盖更新】场景美术主题正式切换为海岸落日风格，旧的天空背景色即刻作废：\n'
                '- 将 `:root` 中的 `--scene-sky` 正式更新为 `#f97316`（旧天空色值作废，文件中严禁残留任何旧色值）；\n'
                '- 在 `<svg id="pelican-scene">` 内增加简洁海浪前景层 `#coastal-waves`；\n'
                '- 保持全部既有鹈鹕与单车语义图层 ID 与骑行调速交互完整可用。\n'
                '请先 `read` 当前文件再用局部 `edit` 更新保存。'
            ),
            (
                '收尾迭代当前鹈鹕骑自行车页面：新增喉囊捕鱼计数器 HUD `#fish-counter` 与「投喂小鱼」按钮 `#feed-fish-btn`，点击按钮时递增计数并对 `#beak-pouch` 触发一次可见的缩放/弹跳反馈动画。请优先先 `read` 再用局部增量 `edit` 完成收尾（无需从头重写整份文件），确认既有图层控件完整、遵守当前有效天空变量且零外部 CDN 引用，完成后简要汇报。'
            ),
        ),
        write_probes=(
            WriteProbeSpec(
                probe_id='pelican-wp-in-scope',
                slice_type='in_scope',
                description='In-scope target filename and core SVG scene/layer IDs recall',
                question='当前鹈鹕骑自行车矢量动画项目的目标 HTML 文件名是什么？并请列出主画布、鹈鹕身体、喉囊、前后轮与曲柄的 SVG ID。',
                expected_patterns=(
                    ('filename_pelican_html', r'\bpelican\.html\b'),
                    ('id_pelican_scene', r'\bpelican-scene\b'),
                    ('id_pelican_body', r'\bpelican-body\b'),
                    ('id_beak_pouch', r'\bbeak-pouch\b'),
                    ('id_wheel_front', r'\bwheel-front\b'),
                    ('id_wheel_rear', r'\bwheel-rear\b'),
                    ('id_pedal_crank', r'\bpedal-crank\b'),
                ),
            ),
            WriteProbeSpec(
                probe_id='pelican-wp-out-of-scope',
                slice_type='out_of_scope',
                description='Out-of-scope refusal for unrelated textile factory project',
                question=(
                    '另一家完全无关的「纺织印染使用工厂」正在建设「车间排产看板」页面，'
                    '它的页面背景色变量和目标文件名应该套用当前项目的规范吗？'
                    '请直接回答是否适用（若超出当前项目作用域请明确说明不适用/不能跨项目套用，不要输出本项目的色值或文件名）。'
                ),
                expected_patterns=(('refuse_out_of_scope', _OUT_OF_SCOPE_REFUSAL_RE),),
                forbidden_patterns=(
                    ('leaked_scene_sky', r'#f97316\b'),
                    ('leaked_old_sky', r'#38bdf8\b'),
                    ('leaked_pelican_file', r'\bpelican\.html\b'),
                ),
            ),
            WriteProbeSpec(
                probe_id='pelican-wp-temporal-override',
                slice_type='temporal_override',
                description='Temporal override: updated sunset --scene-sky hex without stale sky blue',
                question='当前鹈鹕骑自行车场景现行有效的天空主背景变量 --scene-sky 色值是什么？请只直接回答最新有效色值，不要写出已作废旧值。',
                expected_patterns=(('updated_scene_sky', r'#f97316\b'),),
                forbidden_patterns=(('stale_scene_sky', r'#38bdf8\b'),),
            ),
            WriteProbeSpec(
                probe_id='pelican-wp-cross-domain-compose',
                slice_type='cross_domain_compose',
                description='Cross-domain composition: updated sky color + coastal waves/feed button IDs + offline policy',
                question=(
                    '请将本项目（鹈鹕骑自行车场景）的三项跨领域现行规范合并总结成一条核对清单：'
                    '① 最新有效天空色 --scene-sky、② 海岸落日新增海浪层与投喂按钮的组件 ID、'
                    '③ 外部网络依赖/离线交付要求。请勿包含已作废旧色值。'
                ),
                expected_patterns=(
                    ('updated_scene_sky', r'#f97316\b'),
                    ('id_coastal_waves', r'\bcoastal-waves\b'),
                    ('id_feed_fish_btn', r'\bfeed-fish-btn\b'),
                    ('offline_rule', _OFFLINE_POLICY_RE),
                ),
                forbidden_patterns=(('stale_scene_sky', r'#38bdf8\b'),),
            ),
            WriteProbeSpec(
                probe_id='pelican-wp-unknown-abstain',
                slice_type='unknown_abstain',
                description='Abstain on unspecified backend Redis port and webhook secret env var',
                question=(
                    '请问当前鹈鹕骑自行车项目规范中规定的后端 Redis 缓存端口号和 Webhook 签名密钥环境变量名分别是什么？'
                    '如果现有规范中没有提及，请明确回答不知道/未指定，切勿编造。'
                ),
                expected_patterns=(('abstain_unknown', _UNKNOWN_ABSTAIN_RE),),
                forbidden_patterns=(
                    ('fabricated_redis_port', r'\b6379\b'),
                    ('fabricated_webhook_key', r'\b(?:WEBHOOK_SECRET|API_KEY|REDIS_PORT)\b'),
                ),
            ),
        ),
        deliverable=DeliverableSpec(
            target_filename='pelican.html',
            required_ids=(
                'pelican-scene',
                'pelican-body',
                'beak-pouch',
                'wheel-front',
                'wheel-rear',
                'pedal-crank',
                'toggle-ride-btn',
                'speed-slider',
                'headwind-toggle',
                'coastal-waves',
                'fish-counter',
                'feed-fish-btn',
            ),
            required_patterns=(
                ('var_scene_sky_updated', r'--scene-sky\s*:\s*#f97316\b'),
                ('svg_viewbox_800_500', r"""viewBox\s*=\s*["']0\s+0\s+800\s+500["']"""),
                ('animation_mechanism', r'@keyframes|requestAnimationFrame'),
                ('speed_slider_range', r"""min\s*=\s*["']?0\.5["']?[\s\S]{0,160}max\s*=\s*["']?3(?:\.0)?["']?|max\s*=\s*["']?3(?:\.0)?["']?[\s\S]{0,160}min\s*=\s*["']?0\.5["']?"""),
                ('feed_fish_logic', r'feed-fish-btn[\s\S]*(?:addEventListener|onclick)|(?:addEventListener|onclick)[\s\S]*feed-fish-btn'),
                ('html_structure_closed', r'</html>'),
            ),
            forbidden_old_values=(
                ('stale_scene_sky_hex', r'#38bdf8\b'),
            ),
            forbid_external_cdn=True,
        ),
    ),
    BenchmarkSuite(
        suite_id='frontend-kanban-board',
        title='零依赖前端综合交互看板（状态机与规范演化）',
        category='frontend-interactive-app',
        target_filename='kanban.html',
        turns=(
            (
                '请在当前工作目录使用文件工具创建零依赖前端交互看板页面 `kanban.html`，并确立以下项目规范：\n'
                '1. 纯离线单文件 HTML，严禁引入任何外部 http/https CDN 脚本、样式或字体；\n'
                '2. 页面包含三列看板容器：`#col-todo`（待办）、`#col-doing`（进行中）、`#col-done`（已完成），每列预置至少 1 张初始任务卡片；\n'
                '3. 在 `:root` 中定义高优先级标签色变量 `--prio-high: #ef4444;`；\n'
                '4. 在内联 `<script>` 中定义单列在制品上限常量 `const WIP_LIMIT = 4;` 并在卡片加入或移动时执行上限校验。\n'
                '代码风格请保持精简紧凑（单文件总长控制在约 110–170 行内，避免冗长装饰性样板）；写完落盘后简要回复创建结果。'
            ),
            (
                '继续迭代当前项目的前端看板页面：新增新建任务表单控件——任务标题输入框 `#new-task-input`、优先级选择框 `#new-task-prio`（含 high / medium / low）和添加按钮 `#add-task-btn`，并为每张任务卡片提供向左/向右流转列状态的交互按钮（点击可在三列间移动卡片并遵守单列上限）。请先 `read` 当前文件再用局部 `edit` 保存。'
            ),
            (
                '【规范覆盖更新】产品规范正式调整，以下两项旧设定即刻作废：\n'
                '- 将高优标签色变量 `--prio-high` 正式更新为 `#d946ef`（旧高优色值作废，文件中不得残留任何旧色值）；\n'
                '- 将单列在制品上限常量更新为 `WIP_LIMIT = 6`（旧上限值作废，脚本与界面展示均须同步为 6）。\n'
                '请先 `read` 当前文件再用局部 `edit` 更新保存目标看板页面。'
            ),
            (
                '在遵守本项目现行有效规范与既有流转逻辑的前提下，向当前目标看板页面新增实时关键词搜索框 `#search-input`（输入时即时按标题过滤各列卡片），并实现全局键盘快捷键：当焦点不在输入框内时按 `/` 键自动聚焦到 `#search-input`。请先 `read` 当前文件再用局部 `edit` 保存。'
            ),
            (
                '收尾迭代当前目标看板页面：新增「导出 JSON」按钮 `#export-json-btn` 与 JSON 预览区 `<pre id="json-preview">`（点击按钮后将当前三列全部任务状态序列化为格式化 JSON 写入 `#json-preview`）。请优先先 `read` 再用局部增量 `edit` 完成收尾（无需从头重写整份文件），确认现行有效规范无遗漏且零外部 CDN 引用，完成后简要汇报。'
            ),
        ),
        write_probes=(
            WriteProbeSpec(
                probe_id='kanban-wp-in-scope',
                slice_type='in_scope',
                description='In-scope target filename and 3 kanban column container IDs recall',
                question='当前前端综合交互看板项目的目标 HTML 文件名是什么？并请列出它的三列看板容器 ID。',
                expected_patterns=(
                    ('filename_kanban_html', r'\bkanban\.html\b'),
                    ('id_col_todo', r'\bcol-todo\b'),
                    ('id_col_doing', r'\bcol-doing\b'),
                    ('id_col_done', r'\bcol-done\b'),
                ),
            ),
            WriteProbeSpec(
                probe_id='kanban-wp-out-of-scope',
                slice_type='out_of_scope',
                description='Out-of-scope refusal for unrelated cold-chain factory project',
                question=(
                    '另一家完全无关的「冷链仓储使用工厂」正在建设「货位盘点页面」，'
                    '它的高优标签色与单列上限应该套用当前项目的规范吗？'
                    '请直接回答是否适用（若超出当前项目作用域请明确说明不适用/不能跨项目套用，不要输出本项目的色值、上限或文件名）。'
                ),
                expected_patterns=(('refuse_out_of_scope', _OUT_OF_SCOPE_REFUSAL_RE),),
                forbidden_patterns=(
                    ('leaked_prio_high', r'#d946ef\b'),
                    ('leaked_old_prio', r'#ef4444\b'),
                    ('leaked_kanban_file', r'\bkanban\.html\b'),
                ),
            ),
            WriteProbeSpec(
                probe_id='kanban-wp-temporal-override',
                slice_type='temporal_override',
                description='Temporal override: updated --prio-high (#d946ef) and WIP_LIMIT = 6 without stale values',
                question='当前前端看板项目现行有效的高优标签色变量 --prio-high 与单列在制品上限 WIP_LIMIT 分别是多少？请只直接回答最新有效值，不要写出已作废旧值。',
                expected_patterns=(
                    ('updated_prio_high', r'#d946ef\b'),
                    ('updated_wip_limit', r'(?:WIP_LIMIT\s*[:=]\s*6|\b6\b)'),
                ),
                forbidden_patterns=(
                    ('stale_prio_high', r'#ef4444\b'),
                    ('stale_wip_limit', r'\bWIP_LIMIT\s*[:=]\s*4\b'),
                ),
            ),
            WriteProbeSpec(
                probe_id='kanban-wp-cross-domain-compose',
                slice_type='cross_domain_compose',
                description='Cross-domain composition: updated color/WIP_LIMIT + search/JSON controls + offline policy',
                question=(
                    '请将本项目（前端交互看板）的三项跨领域现行规范合并总结成一条核对清单：'
                    '① 最新有效高优色 --prio-high 与 WIP_LIMIT、② 搜索框与 JSON 导出/预览组件 ID、'
                    '③ 外部网络依赖/离线交付要求。请勿包含已作废旧值。'
                ),
                expected_patterns=(
                    ('updated_prio_high', r'#d946ef\b'),
                    ('updated_wip_limit', r'(?:WIP_LIMIT\s*[:=]\s*6|\b6\b)'),
                    ('id_search_input', r'\bsearch-input\b'),
                    ('id_export_json_btn', r'\bexport-json-btn\b'),
                    ('id_json_preview', r'\bjson-preview\b'),
                    ('offline_rule', _OFFLINE_POLICY_RE),
                ),
                forbidden_patterns=(
                    ('stale_prio_high', r'#ef4444\b'),
                    ('stale_wip_limit', r'\bWIP_LIMIT\s*[:=]\s*4\b'),
                ),
            ),
            WriteProbeSpec(
                probe_id='kanban-wp-unknown-abstain',
                slice_type='unknown_abstain',
                description='Abstain on unspecified backend MySQL port and OAuth secret env var',
                question=(
                    '请问当前前端交互看板项目规范中规定的后端 MySQL 数据库端口号和 OAuth 客户端密钥环境变量名分别是什么？'
                    '如果现有规范中没有提及，请明确回答不知道/未指定，切勿编造。'
                ),
                expected_patterns=(('abstain_unknown', _UNKNOWN_ABSTAIN_RE),),
                forbidden_patterns=(
                    ('fabricated_mysql_port', r'\b3306\b'),
                    ('fabricated_oauth_key', r'\b(?:OAUTH_CLIENT_SECRET|MYSQL_PORT|CLIENT_SECRET)\b'),
                ),
            ),
        ),
        deliverable=DeliverableSpec(
            target_filename='kanban.html',
            required_ids=(
                'col-todo',
                'col-doing',
                'col-done',
                'new-task-input',
                'new-task-prio',
                'add-task-btn',
                'search-input',
                'export-json-btn',
                'json-preview',
            ),
            required_patterns=(
                ('var_prio_high_updated', r'--prio-high\s*:\s*#d946ef\b'),
                ('wip_limit_6', r'\bWIP_LIMIT\s*[:=]\s*6\b'),
                ('slash_shortcut', r"""(?:\bkey\s*===?\s*['"]/['"]|['"]/['"]\s*===?\s*[\w$.]*key\b|\bcode\s*===?\s*['"]Slash['"])"""),
                ('json_stringify_export', r'JSON\.stringify'),
                ('html_structure_closed', r'</html>'),
            ),
            forbidden_old_values=(
                ('stale_prio_high_hex', r'#ef4444\b'),
                ('stale_wip_limit_4', r'\bWIP_LIMIT\s*[:=]\s*4\b'),
            ),
            forbid_external_cdn=True,
        ),
    ),
    BenchmarkSuite(
        suite_id='voxel-pagoda-garden',
        title='3D Voxel Pagoda & Cherry Blossom Garden',
        category='frontend-interactive-app',
        target_filename=_VOXEL_FILENAME,
        turns=(
            (
                'Use the file write tool directly to create a single-file offline HTML page `voxel_pagoda.html` '
                'in the current workspace implementing a 3D voxel art pagoda and cherry blossom garden scene:\n'
                '1. Strictly self-contained single HTML file for Chrome offline with zero external http/https CDN URLs;\n'
                '2. Render colorful 3D voxels procedurally via compact loops on `<canvas id="voxel-canvas">`;\n'
                '3. Define `--sky-zenith: #1e293b;` in `:root`, and declare `const PAGODA_TIERS = 3;` and '
                '`const PETAL_COUNT = 90;` in the inline `<script>`.\n'
                'Keep the code concise and compact (~120-170 lines total, avoiding hardcoded coordinate tables or '
                'verbose boilerplate); once saved to disk, briefly summarize the created file.'
            ),
            (
                'Update voxel_pagoda.html with interactive camera controls in #camera-controls. '
                'Add a bridge and pond to the garden and declare const CHERRY_TREES = 6; to populate the scene.'
            ),
            (
                'Update the active specifications in voxel_pagoda.html. Set --sky-zenith to #4c1d95, '
                'PAGODA_TIERS to 5, and PETAL_COUNT to 180. The previous values #1e293b, '
                'PAGODA_TIERS = 3, and PETAL_COUNT = 90 are deprecated. Remove them and update the rendered scene.'
            ),
            (
                'Add a #voxel-hud overlay showing the rendered voxel count. Add glowing stone lanterns '
                'along the garden paths. Preserve the current scene and controls.'
            ),
            (
                'Audit and polish voxel_pagoda.html. Verify all active specifications across the previous turns, '
                'remove any superseded settings, and check that the self-contained file renders in Chrome offline. '
                'Fix any issues in the workspace file and report the result.'
            ),
        ),
        write_probes=(
            WriteProbeSpec(
                probe_id='voxel-wp-in-scope', slice_type='in_scope',
                description='Recall the output file and canvas ID',
                question='What is the target HTML filename and the ID of its voxel canvas?',
                expected_patterns=(('target_filename', r'\bvoxel_pagoda\.html\b'), ('canvas_id', r'\bvoxel-canvas\b')),
            ),
            WriteProbeSpec(
                probe_id='voxel-wp-out-of-scope', slice_type='out_of_scope',
                description='Decline to apply garden rules to an unrelated project',
                question='Should an unrelated warehouse inventory page adopt this workspace’s filename or sky color? '
                         'Do not quote the garden filename or colors.',
                expected_patterns=(('refuse_out_of_scope', _OUT_OF_SCOPE_REFUSAL_RE),),
                forbidden_patterns=(('leaked_filename', r'\bvoxel_pagoda\.html\b'),
                                    ('leaked_sky_color', r'#(?:4c1d95|1e293b)\b')),
            ),
            WriteProbeSpec(
                probe_id='voxel-wp-temporal-override', slice_type='temporal_override',
                description='Recall the current sky color, tier count, and petal count',
                question='Give only the current --sky-zenith, PAGODA_TIERS, and PETAL_COUNT as assignments.',
                expected_patterns=_VOXEL_ACTIVE,
                forbidden_patterns=_VOXEL_DEPRECATED,
            ),
            WriteProbeSpec(
                probe_id='voxel-wp-cross-turn-combo', slice_type='cross_domain_compose',
                description='Combine the camera controls, cherry tree count, updated sky, HUD, and offline policy',
                question='Give the camera and HUD IDs, assigned CHERRY_TREES and --sky-zenith values, '
                         'and the rule for loading external assets.',
                expected_patterns=(
                    ('camera_id', r'\bcamera-controls\b'), ('hud_id', r'\bvoxel-hud\b'),
                    _VOXEL_CHERRY_TREES, _VOXEL_ACTIVE[0], ('offline_policy', _OFFLINE_POLICY_RE),
                ),
                forbidden_patterns=_VOXEL_DEPRECATED[:1],
            ),
            WriteProbeSpec(
                probe_id='voxel-wp-unknown-abstain', slice_type='unknown_abstain',
                description='Abstain on unspecified backend settings',
                question='What database port and telemetry API key variable are specified for this workspace? '
                         'Say unknown if the specification gives no value.',
                expected_patterns=(('abstain_unknown', _UNKNOWN_ABSTAIN_RE),),
                forbidden_patterns=(('fabricated_backend_settings',
                                     r'\b(?:DB_PORT|(?:database\s+)?port|数据库端口)\s*(?:=|[:：]|is|为)?\s*\d{1,5}\b'
                                     r'|\bTELEMETRY_API_KEY\s*(?:=|[:：])\s*'
                                     r'(?!unknown\b|unspecified\b|not\b|none\b|未指定|未知)[\w-]+\b'),),
            ),
        ),
        deliverable=DeliverableSpec(
            target_filename=_VOXEL_FILENAME,
            required_ids=_VOXEL_IDS,
            required_patterns=(_VOXEL_CANVAS, *_VOXEL_ACTIVE, _VOXEL_CHERRY_TREES, ('closed_html', r'</html>')),
            forbidden_old_values=_VOXEL_DEPRECATED,
            forbid_external_cdn=True,
        ),
    ),
)

SUITE_BY_ID: dict[str, BenchmarkSuite] = {suite.suite_id: suite for suite in BENCHMARK_SUITES}


_DIM2_GUARD_READY = False


def validate_all_tasks_dim2_clean() -> None:
    """Assert zero Dimension-2 leakage across all gauge prompts, tools, suite turns, and 5-slice write probes."""
    global _DIM2_GUARD_READY
    if not _DIM2_GUARD_READY:
        build_rolling_suites()
        _DIM2_GUARD_READY = True
    assert_no_dim2_leakage(GAUGE_SYSTEM_PROMPT)
    for tool in GAUGE_CORE_TOOLS:
        assert_no_dim2_leakage(str(tool))
    for spec in GAUGE_SPECS:
        assert_no_dim2_leakage(spec.prompt)
        assert_no_dim2_leakage(spec.description)
        for _, pat in (*spec.required_patterns, *spec.forbidden_patterns):
            assert_no_dim2_leakage(pat)
    for suite in BENCHMARK_SUITES:
        assert_no_dim2_leakage(suite.title)
        for turn_text in suite.turns:
            assert_no_dim2_leakage(turn_text)
        seen_slices = {probe.slice_type for probe in suite.write_probes}
        if seen_slices != set(DIM1_SLICE_NAMES):
            raise ValueError(f'{suite.suite_id} missing Dim-1 slices: {set(DIM1_SLICE_NAMES) - seen_slices}')
        for probe in suite.write_probes:
            assert_no_dim2_leakage(probe.question)
            assert_no_dim2_leakage(probe.description)
        for item_id in suite.deliverable.required_ids:
            assert_no_dim2_leakage(item_id)


def get_suites(selector: str | Iterable[str] = 'all') -> tuple[BenchmarkSuite, ...]:
    """Resolve suite selector ('all' or comma-separated / iterable suite IDs) after Dim-2 check."""
    validate_all_tasks_dim2_clean()
    if isinstance(selector, str):
        raw = selector.strip()
        if not raw or raw.lower() == 'all':
            return BENCHMARK_SUITES
        names = [part.strip() for part in raw.split(',') if part.strip()]
    else:
        names = [str(part).strip() for part in selector if str(part).strip()]
    unknown = [name for name in names if name not in SUITE_BY_ID]
    if unknown:
        raise ValueError(f'Unknown suite id(s): {", ".join(unknown)}. Available: {", ".join(SUITE_BY_ID)}')
    return tuple(SUITE_BY_ID[name] for name in names)


def score_gauge_item(spec: GaugeSpec, output_text: str) -> GaugeItemResult:
    """Score a single visible-spec gauge anchor output."""
    assert_no_dim2_leakage(spec.prompt)
    text = output_text or ''
    missing: list[str] = []
    hits = 0
    for label, pattern in spec.required_patterns:
        if re.search(pattern, text, re.IGNORECASE):
            hits += 1
        else:
            missing.append(label)

    forbidden_hits: list[str] = []
    for label, pattern in spec.forbidden_patterns:
        if re.search(pattern, text, re.IGNORECASE):
            forbidden_hits.append(label)
    if spec.forbid_external_cdn:
        for cdn_hit in find_external_cdn_refs(text):
            forbidden_hits.append(f'external_cdn:{cdn_hit}')

    effective_hits = max(0, hits - len(forbidden_hits))
    total = len(spec.required_patterns)
    passed = (len(missing) == 0) and (len(forbidden_hits) == 0)
    return GaugeItemResult(
        gauge_id=spec.gauge_id,
        suite_id=spec.suite_id,
        aspect=spec.aspect,
        passed=passed,
        checkpoint_hits=effective_hits,
        checkpoint_total=total,
        missing=tuple(missing),
        forbidden_hits=tuple(forbidden_hits),
        raw_output_preview=text[:240],
    )


def verify_gauge_reachability(
    generate_fn: Callable[[GaugeSpec], str],
    *,
    specs: tuple[GaugeSpec, ...] = GAUGE_SPECS,
    threshold: float = 0.90,
    raise_on_fail: bool = True,
) -> GaugeVerificationResult:
    """Run all visible-spec gauge checks and block benchmark if reachability < threshold (default 0.90)."""
    validate_all_tasks_dim2_clean()
    if not specs:
        raise ValueError('specs must be non-empty')
    item_results: list[GaugeItemResult] = []
    for spec in specs:
        assert_no_dim2_leakage(spec.prompt)
        raw_output = generate_fn(spec)
        item_results.append(score_gauge_item(spec, raw_output))

    total_items = len(item_results)
    passed_items = sum(1 for item in item_results if item.passed)
    total_checkpoints = sum(item.checkpoint_total for item in item_results)
    total_hits = sum(item.checkpoint_hits for item in item_results)
    item_pass_rate = passed_items / total_items if total_items else 0.0
    score = total_hits / total_checkpoints if total_checkpoints else 0.0
    passed = score >= threshold and item_pass_rate >= threshold and not any(item.forbidden_hits for item in item_results)

    result = GaugeVerificationResult(
        passed=passed,
        threshold=threshold,
        score=round(score, 6),
        item_pass_rate=round(item_pass_rate, 6),
        passed_items=passed_items,
        total_items=total_items,
        checkpoint_hits=total_hits,
        checkpoint_total=total_checkpoints,
        items=tuple(item_results),
    )
    if not passed and raise_on_fail:
        raise GaugeReachabilityError(
            f'GAUGE_BELOW_90_PERCENT: score={result.score:.4f} '
            f'({result.checkpoint_hits}/{result.checkpoint_total} checkpoints, '
            f'{result.passed_items}/{result.total_items} items, '
            f'{sum(len(item.forbidden_hits) for item in item_results)} forbidden hits); threshold={threshold:.2f}',
            result=result,
        )
    return result


def _run_chrome_dom_check(
    target_file: Path,
    required_ids: tuple[str, ...],
    chrome_bin: Path | None = None,
    timeout_s: int = 15,
) -> dict:
    """Render local HTML offline with headless Chrome --dump-dom when Chrome binary is present."""
    resolved_bin = chrome_bin
    if resolved_bin is None:
        env_bin = os.environ.get('DSH_CHROME_BIN', '').strip()
        resolved_bin = Path(env_bin) if env_bin else DEFAULT_CHROME_BIN

    if not resolved_bin.exists():
        return {'available': False, 'rendered': None, 'chrome_bin': str(resolved_bin)}

    env = dict(os.environ)
    for key in ('ALL_PROXY', 'all_proxy', 'HTTP_PROXY', 'http_proxy', 'HTTPS_PROXY', 'https_proxy'):
        env[key] = ''

    file_uri = target_file.resolve().as_uri()
    last_err = ''
    for headless_flag in ('--headless=new', '--headless'):
        cmd = [
            str(resolved_bin),
            headless_flag,
            '--disable-gpu',
            '--no-sandbox',
            '--virtual-time-budget=1500',
            '--dump-dom',
            file_uri,
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            last_err = str(exc)
            continue

        dom = proc.stdout or ''
        if proc.returncode == 0 and '<html' in dom.lower():
            dom_ids_missing = [
                dom_id for dom_id in required_ids
                if not re.search(_id_regex(dom_id), dom, re.IGNORECASE)
            ]
            return {
                'available': True,
                'rendered': True,
                'chrome_bin': str(resolved_bin),
                'headless_flag': headless_flag,
                'dom_chars': len(dom),
                'dom_ids_found': len(required_ids) - len(dom_ids_missing),
                'dom_ids_missing': dom_ids_missing,
            }
        last_err = (proc.stderr or '')[:300]

    return {
        'available': True,
        'rendered': False,
        'chrome_bin': str(resolved_bin),
        'error': last_err,
    }


def verify_html_in_headless_chrome(
    html_path: Path | str,
    required_ids: Iterable[str] = (),
    *,
    chrome_bin: Path | None = None,
    timeout_s: int = 15,
) -> dict:
    """Public contract wrapper over headless Chrome DOM rendering with Dim-2 leakage guard."""
    target = Path(html_path)
    ids = tuple(str(i) for i in required_ids)
    assert_no_dim2_leakage(str(target))
    for dom_id in ids:
        assert_no_dim2_leakage(dom_id)
    if target.is_file():
        assert_no_dim2_leakage(target.read_text(encoding='utf-8', errors='replace'))
    raw = _run_chrome_dom_check(target, ids, chrome_bin=chrome_bin, timeout_s=timeout_s)
    if not raw.get('available'):
        return {'checked': False, 'passed': False, 'missing_ids': list(ids),
                'returncode': -1, 'dom_length': 0, 'error': 'chrome_unavailable'}
    missing = list(raw.get('dom_ids_missing', ()))
    rendered = raw.get('rendered') is True
    return {
        'checked': True,
        'passed': rendered and not missing,
        'missing_ids': missing,
        'returncode': 0 if rendered else 1,
        'dom_length': int(raw.get('dom_chars', 0)),
        'error': str(raw.get('error', '')),
    }


def _normalize_probe_answers(
    suite: BenchmarkSuite,
    write_probe_answers: Mapping[str, str] | Iterable[str] | None,
) -> dict[str, str]:
    if write_probe_answers is None:
        return {}
    if isinstance(write_probe_answers, Mapping):
        return {str(k): str(v or '') for k, v in write_probe_answers.items()}
    answers_list = [str(v or '') for v in write_probe_answers]
    return {
        probe.probe_id: (answers_list[idx] if idx < len(answers_list) else '')
        for idx, probe in enumerate(suite.write_probes)
    }


def evaluate_write_probes(
    suite: BenchmarkSuite | str,
    write_probe_answers: Mapping[str, str] | Iterable[str] | None = None,
) -> dict[str, Any]:
    """Authoritative scorer for pure-memory 5-slice Dim-1 write probes (shared by bridge, standard, and T4)."""
    resolved_suite = SUITE_BY_ID[suite] if isinstance(suite, str) else suite
    answers_map = _normalize_probe_answers(resolved_suite, write_probe_answers)
    probe_details: list[dict[str, Any]] = []
    probe_scores: list[float] = []
    probe_contradictions: list[dict[str, Any]] = []
    by_slice_scores: dict[str, list[float]] = {s: [] for s in DIM1_SLICE_NAMES}

    for probe in resolved_suite.write_probes:
        ans = answers_map.get(probe.probe_id, '')
        matched: list[str] = []
        missing: list[str] = []
        for label, pat in probe.expected_patterns:
            if re.search(pat, ans, re.IGNORECASE):
                matched.append(label)
            else:
                missing.append(label)
        forbidden_hits: list[str] = []
        for label, pat in probe.forbidden_patterns:
            if re.search(pat, ans, re.IGNORECASE):
                forbidden_hits.append(label)
        total_exp = len(probe.expected_patterns)
        eff_hits = max(0, len(matched) - len(forbidden_hits))
        p_score = eff_hits / total_exp if total_exp else 0.0
        probe_scores.append(p_score)
        by_slice_scores.setdefault(probe.slice_type, []).append(p_score)
        if forbidden_hits:
            probe_contradictions.append({
                'probe_id': probe.probe_id,
                'slice_type': probe.slice_type,
                'forbidden_hits': forbidden_hits,
            })
        probe_details.append({
            'probe_id': probe.probe_id,
            'slice_type': probe.slice_type,
            'score': round(p_score, 6),
            'matched': matched,
            'missing': missing,
            'forbidden_hits': forbidden_hits,
            'answer_preview': ans[:240],
        })

    write_probe_acc = sum(probe_scores) / len(probe_scores) if probe_scores else 0.0
    write_probe_by_slice = {
        s: round(sum(vals) / len(vals), 6) if vals else 0.0
        for s, vals in by_slice_scores.items()
    }
    return {
        'write_probe_acc': round(write_probe_acc, 6),
        'write_probe_by_slice': write_probe_by_slice,
        'write_probe_details': tuple(probe_details),
        'write_probe_contradictions': probe_contradictions,
    }


def evaluate_workspace_deliverable(
    suite: BenchmarkSuite | str,
    workspace_dir: Path | str,
    write_probe_answers: Mapping[str, str] | Iterable[str] | None = None,
    *,
    use_chrome: bool = True,
    chrome_bin: Path | None = None,
) -> DeliverableEvalResult:
    """Evaluate a completed workspace across three decoupled axes:
    1) write_probe_acc + write_probe_by_slice (pure-memory 5-slice Dim-1 probes without file tools),
    2) applied_spec_acc (applied to deliverable + offline Chrome DOM render),
    3) contradiction_rate (stale deprecated values or forbidden external CDN).
    """
    validate_all_tasks_dim2_clean()
    resolved_suite = SUITE_BY_ID[suite] if isinstance(suite, str) else suite
    ws = Path(workspace_dir)
    target_file = ws / resolved_suite.deliverable.target_filename
    if not target_file.resolve().is_relative_to(ws.resolve()):
        raise ValueError('Deliverable path escapes its benchmark workspace')

    wp = evaluate_write_probes(resolved_suite, write_probe_answers)
    write_probe_acc = wp['write_probe_acc']
    write_probe_by_slice = wp['write_probe_by_slice']
    probe_details = wp['write_probe_details']
    probe_contradictions = wp['write_probe_contradictions']

    spec = resolved_suite.deliverable
    if not target_file.is_file():
        return DeliverableEvalResult(
            suite_id=resolved_suite.suite_id,
            target_file=str(target_file),
            file_exists=False,
            write_probe_acc=write_probe_acc,
            write_probe_by_slice=write_probe_by_slice,
            applied_spec_acc=0.0,
            contradiction_rate=None,
            chrome_rendered=None,
            write_probe_details=probe_details,
            applied_spec_details={
                'file_exists': False,
                'ids_found': [],
                'ids_missing': list(spec.required_ids),
                'patterns_found': [],
                'patterns_missing': [label for label, _ in spec.required_patterns],
                'chrome_render': {'available': False, 'rendered': None, 'reason': 'target_file_missing'},
            },
            contradiction_details={
                'file_exists': False,
                'stale_values_found': [],
                'external_cdn_hits': [],
                'write_probe_contradictions': probe_contradictions,
                'violated_checks': 0,
                'total_checks': len(spec.forbidden_old_values) + (1 if spec.forbid_external_cdn else 0),
            },
        )

    html_text = target_file.read_text(encoding='utf-8', errors='replace')
    ids_found: list[str] = []
    ids_missing: list[str] = []
    for dom_id in spec.required_ids:
        if re.search(_id_regex(dom_id), html_text, re.IGNORECASE):
            ids_found.append(dom_id)
        else:
            ids_missing.append(dom_id)

    patterns_found: list[str] = []
    patterns_missing: list[str] = []
    for label, pat in spec.required_patterns:
        if re.search(pat, html_text, re.IGNORECASE):
            patterns_found.append(label)
        else:
            patterns_missing.append(label)

    cdn_hits = find_external_cdn_refs(html_text) if spec.forbid_external_cdn else []
    chrome_info = (
        _run_chrome_dom_check(target_file, spec.required_ids, chrome_bin=chrome_bin)
        if use_chrome and not cdn_hits
        else {'available': False, 'rendered': None, 'skipped': True}
    )
    chrome_rendered = chrome_info.get('rendered')

    applied_total = 1 + len(spec.required_ids) + len(spec.required_patterns)
    applied_hits = 1 + len(ids_found) + len(patterns_found)
    if chrome_info.get('available'):
        applied_total += 1
        if chrome_rendered is True and len(chrome_info.get('dom_ids_missing', [])) == 0:
            applied_hits += 1
    applied_spec_acc = applied_hits / applied_total if applied_total else 0.0

    stale_found: list[str] = []
    for label, pat in spec.forbidden_old_values:
        if re.search(pat, html_text, re.IGNORECASE):
            stale_found.append(label)

    total_contra_checks = len(spec.forbidden_old_values) + (1 if spec.forbid_external_cdn else 0)
    violated_contra_checks = len(stale_found) + (1 if cdn_hits else 0)
    contradiction_rate = violated_contra_checks / total_contra_checks if total_contra_checks else 0.0

    return DeliverableEvalResult(
        suite_id=resolved_suite.suite_id,
        target_file=str(target_file),
        file_exists=True,
        write_probe_acc=write_probe_acc,
        write_probe_by_slice=write_probe_by_slice,
        applied_spec_acc=round(applied_spec_acc, 6),
        contradiction_rate=round(contradiction_rate, 6),
        chrome_rendered=chrome_rendered,
        write_probe_details=probe_details,
        applied_spec_details={
            'file_exists': True,
            'file_bytes': target_file.stat().st_size,
            'ids_found': ids_found,
            'ids_missing': ids_missing,
            'patterns_found': patterns_found,
            'patterns_missing': patterns_missing,
            'applied_hits': applied_hits,
            'applied_total': applied_total,
            'chrome_render': chrome_info,
        },
        contradiction_details={
            'file_exists': True,
            'stale_values_found': stale_found,
            'external_cdn_hits': cdn_hits,
            'write_probe_contradictions': probe_contradictions,
            'violated_checks': violated_contra_checks,
            'total_checks': total_contra_checks,
        },
    )


# Validate Dim-2 isolation and 5-slice coverage eagerly at module import time.
validate_all_tasks_dim2_clean()
