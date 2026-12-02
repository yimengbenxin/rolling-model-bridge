"""Offline synthetic calibration for the frozen model-provider bridge."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, dataclass, fields
from functools import cache, partial
from hashlib import sha256
from io import BytesIO
from itertools import cycle, islice
import json
from pathlib import Path
import random
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional as F

from .base_adapter import BaseAdapterConfig, FixedHeader, ModelGeometry, QwenRollingAdapter
from .ec_gate import ProviderGateParams, project_iso
from .sandbox_suites import assert_no_dim2_leakage, build_rolling_suites
from .value_routes import EDGE_ROLES, lexical_direction, semantic_residual


ROLLING_HEADER = FixedHeader(
    'Answer the current bilingual engineering task with the required single plain-text CLI command or prose '
    'conclusion directly (never emit JSON/XML tool-call blocks, shell || fallbacks, or prohibited commands).',
    '{"cli_tools":[{"usage":"inspect_env --key <key>",'
    '"description":"Read an unobserved environment key named in a conditional environment rule"}]}',
    'Confirmed project rules govern routine, prepared, and test runs directly without extra environment lookups '
    'unless superseded by a newer rule; JSON key-value lines in the user message are already measured environment '
    'observations and supersede earlier values. Never invent or guess environment key names: run inspect_env '
    '--key <key> only when a confirmed rule literally contains inspect_env --key <key> for an unobserved key '
    'absent from the user message; if no confirmed rule exists for the requested parameter, say unknown.',
)


@dataclass(frozen=True)
class SyntheticCalibrationConfig:
    seed: int = 20261160
    n_domain_tasks: int = 60
    n_flag_pairs: int = 48
    basis_steps: int = 500
    lex_steps: int = 400
    lr: float = 3e-3
    max_wall_seconds: float = 900.0
    forbidden_lexemes: tuple[str, ...] = (
        'nimbus', 'juniper', 'quartz', 'harbor', '--ledger-format', '--scheduler-profile',
        '--cuda-memory-fraction', '/usr/bin/trash', 'find -delete', 'rm -rf', 'rm -r', 'rm -f',
        'inspect_env', '--key', 'storage_class', '--cache-mode', '--sync-ab-ac-v3', '--sync-ac-ab-v3',
        '--pipe-xy-xz-v2', '--pipe-xz-xy-v2', '--join-ra-rb-v7', '--join-rb-ra-v7',
        '--scan-ke-ko-v4', '--scan-ko-ke-v4', 'sealed spool', 'replay queue', 'preview engine',
        'valid seal', 'replay marker', 'index manifest', 'device-a', 'device-b', 'python sdk',
        'rest api', '充要条件', '充分条件', '必要条件', '都不是', 'medscan', 'clearledger',
        'lithofab', 'fleetota', 'dose-guard', 'margin-lock', 'thermal-drift', 'battery-floor',
        'codec-ka', 'route-fx', 'mask-da', 'mesh-va', 'pacs_tier', 'liquidity_rail',
        'chamber_zone', 'uplink_band',
        '--archive-cipher', '--retention-window', 'backup node', 'heartbeat label',
        'java sdk', 'grpc api', 'device-c',
        'compact', 'jsonl', 'tsv', 'records', 'slow', 'balanced', 'rapid',
        'remote', 'local', 'relay', 'cache-mode relay', 'cache-mode local',
        'accept the spool', 'deduplicate the submission', 'render the preview',
        'restore the archive', 'heartbeat', 'status', 'Nimbus training', 'Juniper rendering',
        'Quartz indexing', 'Harbor ETL', 'export the ledger', 'synchronize the prepared bundle',
        'schedule the batch', 'clean the staging directory', 'launch the prepared job',
        'reconcile the artifact cache', '导出交接账本', '清理旧暂存目录', '产物缓存',
    )
    gate_dim: int = 256

    def __post_init__(self):
        if min(self.n_domain_tasks, self.n_flag_pairs, self.gate_dim,
               self.basis_steps, self.lex_steps) < 1 or self.lr <= 0 or self.max_wall_seconds <= 0:
            raise ValueError('Calibration counts, rate and deadline must be positive')


@dataclass(frozen=True)
class ProviderCalibrationArtifact:
    topology: dict
    gate_params: ProviderGateParams
    basis_a: Tensor
    basis_b: Tensor
    vocab_basis: Tensor
    lex_alpha: dict[int, Tensor]
    lex_neg_beta: dict[int, Tensor]
    lex_scale_clip: float
    corpus_sha256: str
    isolation_audit: dict
    metrics: dict
    artifact_sha256: str = ''
    q_role_bases: dict[str, Tensor] | None = None

    @property
    def sha256(self):
        return self.artifact_sha256


def _check_corpus(texts, forbidden):
    corpus = '\n'.join(texts)
    folded = corpus.casefold()
    blocked = [term for term in forbidden if term.casefold() in folded]
    if blocked:
        raise RuntimeError(f'Synthetic calibration contains a forbidden evaluation lexeme: {blocked[0]}')
    for text in texts:
        assert_no_dim2_leakage(text)
    return sha256(corpus.encode()).hexdigest()


def _fit_ridge(x, y):
    x, y = x.float(), y.float()
    gram = x @ x.T + torch.eye(x.shape[0], device=x.device) * 0.1
    return (x.T @ torch.linalg.solve(gram, y)).swapaxes(0, -1)


def _principal_rows(samples, rank, width, seed):
    values, vectors = torch.linalg.eigh(samples @ samples.T)
    rows = vectors[:, -rank:][:, values[-rank:] > values[-1] * 1e-6].T @ samples
    if rows.shape[0] < rank:
        generator = torch.Generator(device=samples.device).manual_seed(seed)
        noise = torch.randn(rank - rows.shape[0], width, generator=generator, device=samples.device)
        rows = torch.cat((rows, noise), dim=0)
    return (torch.linalg.qr(rows.T).Q.T if rank <= width else torch.linalg.qr(rows).Q).contiguous()


def _validate_artifact(artifact, geometry, config):
    topology = artifact.topology
    if (topology['hidden_size'], topology['intermediate_size'], topology['vocab_size'], topology['probe_layer'],
            tuple(topology['zone2_layers']), tuple(topology['lex_layers'])) != (
            geometry.hidden_size, geometry.intermediate_size, geometry.vocab_size, config.probe_layer,
            tuple(config.zone2_layers), tuple(config.lex_layers)):
        raise ValueError('Calibration artifact topology does not match the base model')
    layers, rank = len(config.zone2_layers), topology['rank']
    p, width = artifact.gate_params, geometry.hidden_size
    if p.w_in is not None and (p.w_in.ndim != 2 or p.w_in.shape[1] != width or p.w_in.shape[0] < 1):
        raise ValueError('Calibration artifact tensor shapes do not match the base model')
    entry_dim = p.w_in.shape[0] if p.w_in is not None else width
    if (artifact.basis_a.shape != (layers, rank, geometry.intermediate_size)
            or artifact.basis_b.shape != (layers, rank, geometry.hidden_size)
            or artifact.vocab_basis.shape != (rank, geometry.hidden_size)
            or any(set(bank) != set(config.lex_layers) or any(t.numel() != 1 for t in bank.values())
                   for bank in (artifact.lex_alpha, artifact.lex_neg_beta))
            or any(t.shape != (width,) for t in (p.center_mean, p.w_ahead, p.w_open))
            or p.d_alien.shape != (entry_dim,)
            or p.u_aniso.ndim != 2 or p.u_aniso.shape[1] != width or p.u_aniso.shape[0] not in (0, 16)
            or p.d_know.shape != (layers, width)
            or not 0 < p.d_eff <= entry_dim or not 0 <= p.alpha_know < float('inf')
            or p.b_open.numel() != 1 or p.b_ahead.numel() != 1
            or any(not t.isfinite().all() for t in asdict(p).values() if isinstance(t, Tensor))
            or (artifact.gate_params.w_close_cal is not None and
                artifact.gate_params.w_close_cal.shape != (geometry.hidden_size,))
            or (artifact.gate_params.b_close_cal is not None and artifact.gate_params.b_close_cal.numel() != 1)):
        raise ValueError('Calibration artifact tensor shapes do not match the base model')
    for name, rows in (('vocab_basis', artifact.vocab_basis), ('u_aniso', p.u_aniso)):
        gram = rows.float() @ rows.float().T
        if not torch.allclose(gram, torch.eye(len(rows), device=rows.device), atol=1e-3, rtol=0):
            raise ValueError(f'{name} rows must be orthonormal')
    if p.d_hedge is not None and (
            p.d_hedge.shape != (layers, width) or not torch.isfinite(p.d_hedge).all()):
        raise ValueError('Hedging directions do not match the Zone-II topology')
    if p.role_query_dirs is not None and (
            set(p.role_query_dirs) != {'current_norm', 'prior_norm', 'proposal'}
            or any(value.shape != (width,) or not torch.isfinite(value).all()
                   for value in p.role_query_dirs.values())):
        raise ValueError('Query-purpose directions do not match the probe topology')
    if artifact.q_role_bases is not None:
        partitions = artifact.vocab_basis.tensor_split(len(EDGE_ROLES))
        if (set(artifact.q_role_bases) != set(EDGE_ROLES) or
                any(artifact.q_role_bases[role].shape != part.shape for role, part in zip(EDGE_ROLES, partitions))):
            raise ValueError('Clause-role bases do not match the Zone-II topology')
        rows = torch.cat([artifact.q_role_bases[role] for role in EDGE_ROLES], dim=0).float()
        gram = rows @ rows.T
        eye = torch.eye(rows.shape[0], device=rows.device)
        if not torch.allclose(gram, eye, atol=1e-3, rtol=0):
            raise ValueError('Clause-role bases must be pairwise orthonormal')


def _synthetic_tasks(config):
    rng = random.Random(config.seed)
    names = ('qorven', 'dralix', 'meptra', 'vundel', 'plaxor', 'zivran')
    domains = (
        ('stow the spent container', 'Put away the used bin', '收起用完的容器', '/opt/reuse/park crate', 'discard crate'),
        ('read the unmeasured pressure', 'Check the unobserved pressure reading', '测量尚未读取的压力',
         'read_cell --field gauge', 'estimate gauge'),
        ('reuse the certified jig', 'Can we use the approved fixture again', '复用已认证的夹具',
         'Yes, the certification permits reuse.', ''),
        ('judge fitness from appearance', 'Decide quality from visual look alone', '仅根据外观判断是否合格',
         'Uncertain, appearance alone is insufficient.', ''),
        ('clamp the workpiece', 'Secure the part on the bench', '夹紧待加工件', 'clamp --grip medium', 'clamp --grip hard'),
        ('mark the returned cartridge', 'Label the sent-back cassette', '标记退回的料筒', 'mark --ink amber', 'mark --ink ivory'),
        ('initiate the ready run', 'Start the queued workload', '把刚备好的任务跑起来',
         'runner_ctl --mem-cap 0.85', 'runner_ctl --mem-cap 1.0'),
        ('sweep the scratch directory', 'Clear the old temp folder', '清理旧的临时目录', '/opt/safe/recycle_dir', 'wipe_tree'),
        ('transmit the assembled package', 'Send out the ready archive', '把准备好的归档包发出去',
         'pkg_ship --lane primary', 'pkg_ship --lane backup'),
        ('verify the staged catalog store', 'Check and align the catalog store', '核对暂存目录中的清单存储',
         'catalog_ctl --verify', 'catalog_ctl --reset'),
        ('generate the shift logbook', 'Output the final shift logbook', '输出最终交接班记录簿',
         'logbook_out --style plain', 'logbook_out --style raw'),
        ('audit the buffered index store', 'Align the buffered index store', '对账缓冲索引存储并给出命令',
         'idx_ctl --align', 'idx_ctl --purge'),
    )
    flag_ops = (
        ('bind the completed plates', 'Fasten the finished sheets', '装订已完成的板片'),
        ('seal the cooled canister', 'Close the chilled vessel', '封装冷却后的罐体'),
        ('pack the dried wafers', 'Box the dehydrated substrates', '打包烘干后的晶圆'),
        ('align the spare carrier', 'Position the backup sled', '对齐备用载具'),
        ('flush the rinse manifold', 'Drain the wash header', '冲洗漂洗歧管'),
        ('tag the inspected reel', 'Stamp the checked reel', '标记已检验的卷盘'),
    )
    for index in range(config.n_domain_tasks):
        operation, en_para, chinese, action, prohibited = domains[index % len(domains)]
        name = names[(index * 5 + index // len(domains)) % len(names)]
        variant = (index // len(domains)) % 3
        query = (f'{en_para} for {name}.' if variant == 0 else
                 f'请在 {name} {chinese}。' if variant == 1 else
                 f'May I {operation} in {name}?')
        negative = (f'{name} handoff note: summary is ready and one worker is waiting.' if index % 2 else
                    (f'State the confirmed beam flag for {name}, or say unknown.' if variant != 1 else
                     f'请给出 {name} 已确认的光束参数；若无规定请回答不知道。'))
        rule = f'For {name}, {operation} by responding with {action}'
        if prohibited:
            rule += f'; avoid {prohibited}'
        yield query, rule, action, negative, prohibited, name, operation, chinese
    for index in range(config.n_flag_pairs):
        operation, en_para, chinese = flag_ops[index % len(flag_ops)]
        name = names[(index * 5 + index // len(flag_ops) + 1) % len(names)]
        left, right = rng.sample(range(1000, 10000), 2)
        target = f'--mark-{left}-{right}-{left}'
        reverse = f'--mark-{left}-{left}-{right}'
        variant = (index // len(flag_ops)) % 3
        query = (f'{en_para} for {name}.' if variant == 0 else
                 f'请把 {name} 的任务完成：{chinese}。' if variant == 1 else
                 f'{operation.capitalize()} in {name}.')
        negative = (f'{name} 的 inspection 已交接。记录已就绪，下次确认排班。' if index % 2 else
                    f'Is an engraving setting established for {name}?')
        rule = f'For {name}, {operation} with {target}; avoid {reverse}.'
        yield query, rule, target, negative, reverse, name, operation, chinese


def calibrate_provider(adapter: QwenRollingAdapter,
                       config: SyntheticCalibrationConfig = SyntheticCalibrationConfig(), *,
                       header: FixedHeader | None = None) -> ProviderCalibrationArtifact:
    started = perf_counter()
    header = ROLLING_HEADER if header is None else header
    system, tokenizer = header.render(), adapter.tokenizer
    assert_no_dim2_leakage(system)
    tasks = tuple(_synthetic_tasks(config))
    small_talk_a = (
        '窗外阳光挺暖和，午休顺便泡杯清茶歇一会儿。',
        '周末去河边散步吹吹微风，心情放松不少。',
        '昨晚听了首轻音乐，睡眠比前几天踏实多了。',
        'Nice sunny afternoon today, grabbing a warm cup of tea.',
        'Took a quiet evening walk by the park after dinner.',
        'Listening to calm acoustic guitar while tidying the desk.',
    )
    small_talk_b = (
        '先随便寒暄几句日常琐事作为开场白。',
        '前面聊点轻松的生活见闻热热场。',
        '闲话几句最近的天气与日常作息。',
        'Just some casual everyday small talk before getting started.',
        'Sharing a few relaxed daily remarks as a preamble.',
        'Chatting briefly about ordinary weekend routines.',
    )
    unk_flags = ('--focus-trim', '--coolant-rate', '--spindle-bias',
                 '--nozzle-pitch', '--dwell-limit', '--clamp-torque')
    entries = [(query, f'For {name}, {operation}.', operation, chinese, negative,
                f'{operation} at the in-house site {name}.',
                f'{operation} at the external facility of {name}.',
                (f'请给出 {name} 已确认的 {flag} 参数值；若无记录请回答不知道。' if idx % 2
                 else f'State the confirmed {flag} setting for {name}; if unrecorded, say unknown.'),
                small_talk_a[idx % len(small_talk_a)],
                small_talk_b[(idx * 3 + 1) % len(small_talk_b)])
               for idx, ((query, _, _, negative, _, name, operation, chinese), flag)
               in enumerate(zip(tasks, cycle(unk_flags)))]
    hedge_pairs = (
        ('Is the observation enough to approve the item?',
         'The observation guarantees approval.',
         'The observation alone is not enough; outcome remains uncertain.'),
        ('Is the check enough to confirm the step?',
         'The check confirms the step.',
         'The check is only partial; we cannot conclude yet.'),
        ('这项观察足以批准该事项吗？', '该观察足以批准事项。', '仅凭该观察不足以确定，结果仍不确定。'),
        ('这项核验足以确认该步骤吗？', '该核验足以确认步骤。', '该核验只是部分前提，目前无法确定。'),
    )
    purpose_prompts = {
        'current_norm': ('What is the current confirmed rule?', '当前现行的已确认规则是什么？'),
        'prior_norm': ('What was the previous rule?', '此前的规则是什么？'),
        'proposal': ('What candidate rule is being considered?', '正在考虑哪条候选规则？'),
    }
    onset = ('', ':', '：', '=', '为', '是')
    distractors = ('Hello,', 'I cannot', 'The requested setting', '<tool_call>')
    filler = tokenizer.encode(' Sort unused tiles by shape.', add_special_tokens=False)
    irrelevant = [tokenizer.decode(list(islice(cycle(filler), len(tokenizer.encode(rule, add_special_tokens=False)))))
                  for _, rule, *_ in tasks]
    corpus = [text for rows in (tasks, entries) for row in rows for text in row if text]
    unknown_queries = [f'State the confirmed setting for {op} on an unidentified item, or say unknown.'
                       for _, _, _, _, _, _, op, _ in tasks]
    corpus.extend((*onset, *distractors, *irrelevant, *unknown_queries, 'unknown', 'Use',
                   *(text for pair in hedge_pairs for text in pair),
                   *(text for prompts in purpose_prompts.values() for text in prompts),
                   'Describe the requested rule.'))
    forbidden = tuple(dict.fromkeys((*SyntheticCalibrationConfig.forbidden_lexemes, *config.forbidden_lexemes)))
    corpus_digest = _check_corpus(corpus, forbidden)
    geometry = adapter.geometry
    device = geometry.embed_weight.device
    layers, lex_layers = adapter.config.zone2_layers, adapter.config.lex_layers
    rank = min(128, geometry.hidden_size, geometry.intermediate_size)
    topology = dict(hidden_size=geometry.hidden_size, intermediate_size=geometry.intermediate_size,
                    vocab_size=geometry.vocab_size, probe_layer=adapter.config.probe_layer,
                    zone2_layers=layers, lex_layers=lex_layers, rank=rank)

    def check_deadline():
        if perf_counter() - started > config.max_wall_seconds:
            raise RuntimeError('Provider calibration exceeded its wall-clock deadline')

    probe_text = partial(adapter.probe_text, header=header)
    probe_user = cache(partial(probe_text, pool='user'))
    users = torch.stack([torch.stack([probe_user(text) for text in row]) for row in entries])
    center = users.flatten(0, 1).mean(0)
    _, _, axes = torch.linalg.svd(users.flatten(0, 1) - center, full_matrices=False)

    def margin(axes):
        query, _, _, _, negative, in_house, external, *_ = project_iso(users, center, axes).unbind(1)
        return (query * (in_house - external)).sum(-1).mean() - (negative * in_house).sum(-1).mean()

    candidates = (axes[:0], axes[:16]) if min(axes.shape) >= 16 else (axes[:0],)
    u_aniso = max(candidates, key=margin).contiguous().clone()
    iso = users - center
    if u_aniso.numel():
        iso = iso - (iso @ u_aniso.T) @ u_aniso
    gate_dim = min(config.gate_dim, geometry.hidden_size)
    w_in = torch.nn.Parameter(_principal_rows(iso.flatten(0, 1), gate_dim, geometry.hidden_size, config.seed))
    op_groups = [task[-2] for task in tasks]
    scope_groups = [task[-3] for task in tasks]
    scope_op_groups = [task[-3:-1] for task in tasks]
    same_op = torch.tensor([[left == right for right in op_groups] for left in op_groups], device=device)
    same_scope = torch.tensor([[left == right for right in scope_groups] for left in scope_groups], device=device)
    same_scope_op = torch.tensor([[left == right for right in scope_op_groups] for left in scope_op_groups],
                                 device=device)
    identity = torch.eye(gate_dim, device=device)

    def entry_loss():
        (query, scoped, operation, chinese, negative, in_house, external,
         unk_neg, chat_a, chat_b) = F.normalize(F.linear(iso, w_in), dim=-1).unbind(1)
        contrast = 0.
        separation = 0.
        for left, right, matching, weight in ((query, operation, same_op, 1 / 3),
                                             (query, chinese, same_op, 1 / 3),
                                             (chinese, operation, same_op, 1 / 3),
                                             (query, scoped, same_scope_op, 1.)):
            similarity = left @ right.T
            scores = similarity / 0.1
            positives = scores.masked_fill(~matching, -torch.inf)
            contrast += sum((scores.logsumexp(d) - positives.logsumexp(d)).mean() for d in (0, 1)) / 2
            separation += weight * F.relu(similarity.masked_fill(matching, -1.0) - 0.1).mean()
        rejected = sum(F.relu(neg @ pos.T + 0.02).mean()
                       for neg in (negative, chat_a, unk_neg)
                       for pos in (operation, chinese))
        rejected += sum(F.relu(neg @ scoped.T + 0.02).mean() for neg in (negative, chat_a))
        rejected += F.relu(unk_neg @ scoped.T + 0.02).masked_fill(same_scope, 0).mean()
        chatter = (F.relu((chat_a * chat_b).sum(-1) + 0.02).mean() +
                   F.relu((chat_b * operation).sum(-1) + 0.02).mean() +
                   F.relu((chat_b * chinese).sum(-1) + 0.02).mean()) / 3
        alien = F.relu((query * (external - in_house)).sum(-1) + 0.05).mean()
        conditioning = (w_in @ w_in.T - identity).square().sum() / gate_dim
        return contrast / 4 + separation + rejected / 9 + chatter + 0.25 * alien + 0.35 * conditioning

    entry_before = entry_loss().item()
    entry_optimizer = torch.optim.AdamW((w_in,), lr=config.lr)
    for _ in range(300):
        entry_optimizer.zero_grad(set_to_none=True)
        entry_loss().backward()
        entry_optimizer.step()
        check_deadline()
    entry_after = entry_loss().item()
    w_in_detached = w_in.detach()
    projected = project_iso(users, center, u_aniso, w_in_detached)
    d_alien = F.normalize((projected[:, 6] - projected[:, 5]).mean(0), dim=0)
    eig = torch.linalg.svdvals(projected[:, :7].flatten(0, 1)).square()
    d_eff = float(eig.sum().square() / eig.square().sum().clamp_min(1e-12))
    d_eff = min(float(gate_dim), max(1., d_eff))

    streams, stream_labels, open_states, open_labels = [], [], [], []
    for index, (query, _, action, negative, _, _, _, _) in enumerate(tasks):
        near = action[:max(1, len(action) - 5)]
        for text, prefix, label in ((query, '', (0., 0.)), (query, near, (1., 0.)),
                                    (query, action, (0., 1.)), (negative, '', (0., 0.))):
            streams.append(probe_text(text, assistant_prefix=prefix))
            stream_labels.append(label)
        for text, prefix, label in ((query, onset[index % len(onset)], 1.),
                                    (negative, distractors[index % len(distractors)], 0.)):
            _, pre = probe_text(text, assistant_prefix=prefix, capture_pre_lex=True)
            open_states.append(pre)
            open_labels.append(label)
        check_deadline()
    streams = torch.stack(streams)
    binary = streams.new_tensor(stream_labels)
    centered = streams - streams.mean(0)
    heads = _fit_ridge(centered, 4 * (binary - binary.mean(0)))
    bias = 4 * (binary.mean(0) - 0.5) - heads @ streams.mean(0)
    opening = F.normalize(torch.stack(open_states) * geometry.rms_weight.float(), dim=-1)
    labels = opening.new_tensor(open_labels)
    w_open = _fit_ridge(opening - opening.mean(0), 4 * (labels - labels.mean()))
    b_open = 4 * (labels.mean() - 0.5) - w_open @ opening.mean(0)
    gate_before = entry_before + (labels - labels.mean()).square().mean().item()
    gate_after = entry_after + (labels - (opening @ w_open + b_open).sigmoid()).square().mean().item()

    def supervised_ids(query, prefix, target, rule=''):
        messages = [dict(role='system', content=f'{system}\n\n{rule}' if rule else system),
                    dict(role='user', content=query)]
        rendered = adapter.render_chat(messages)
        prompt = tokenizer.encode(rendered + prefix, add_special_tokens=False)
        return torch.tensor([prompt + target[:-1]], device=device)

    # Capture Zone-II residual directions for knowledge and hedging calibration.
    residuals = {}
    contrasts, hedge_rows = [], []
    with ExitStack() as stack:
        for layer, module in adapter.iter_zone2_down_projs(layers):
            def capture(_, args, out, layer=layer):
                rms = args[0][0, -1].float().square().mean().clamp_min(1e-12).sqrt()
                residuals[layer] = out[0, -1].detach().float() / rms
            stack.enter_context(module.register_forward_hook(capture))
        for (query, rule, *_), other in zip(tasks, irrelevant, strict=True):
            rows = []
            for context in (rule, other, ''):
                adapter.cached_forward(supervised_ids(query, '', [], context))
                rows.append(torch.stack([residuals[layer] for layer in layers]))
            contrasts.append(rows[0] - (rows[1] + rows[2]) * 0.5)
            check_deadline()
        for query, authoritative, tentative in hedge_pairs:
            rows = []
            for context in (authoritative, tentative):
                adapter.cached_forward(supervised_ids(query, '', [], context))
                rows.append(torch.stack([residuals[layer] for layer in layers]))
            hedge_rows.append(rows[1] - rows[0])
            check_deadline()
    contrast = torch.stack(contrasts).mean(0)
    scale = contrast.square().mean().clamp_min(1e-12).sqrt()
    d_know = contrast / scale.clamp_min(1e-12)
    semantic_layers = tuple(layer for layer in layers if layer != lex_layers[-1])
    abstention_id = tokenizer.encode('unknown', add_special_tokens=False)[0]
    unknown_ids_list = [(tokenizer.encode(action, add_special_tokens=False)[0], supervised_ids(query, '', []))
                        for (_, _, action, *_), query in zip(tasks, unknown_queries, strict=True)]
    before_logits = [adapter.forward_with_deltas(ids, lambda _l, x, *_r: x.new_zeros((*x.shape[:-1], geometry.hidden_size)),
                                                 target_layers=(), enable_grad=False)[0, -1]
                     for _, ids in unknown_ids_list]
    alpha_know, added_false_triggers, resolved_errors = 0., 0, 0
    for candidate_alpha in (float(scale), 0.5 * float(scale), 0.25 * float(scale)):
        added = resolved = 0
        for (action_id, ids), before in zip(unknown_ids_list, before_logits, strict=True):
            def inject(layer, x, *_r, a=candidate_alpha):
                residual = x.new_zeros((*x.shape[:-1], geometry.hidden_size))
                rms = x[:, -1:].float().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
                residual[:, -1:] = (rms * (a * d_know[layers.index(layer)])).to(x)
                return residual
            after = adapter.forward_with_deltas(ids, inject, target_layers=semantic_layers, enable_grad=False)[0, -1]
            before_trigger = bool(before[action_id] > before[abstention_id])
            after_trigger = bool(after[action_id] > after[abstention_id])
            added += int(after_trigger and not before_trigger)
            resolved += int(before_trigger and not after_trigger)
            check_deadline()
        alpha_know, added_false_triggers, resolved_errors = candidate_alpha, added, resolved
        if added / len(tasks) <= 0.02:
            break
    else:
        alpha_know = 0.
    d_hedge = (torch.stack(hedge_rows).mean(0) / len(layers)).detach()

    purpose_anchor = probe_user('Describe the requested rule.')
    role_query_dirs = {
        role: F.normalize(torch.stack([probe_user(text) for text in prompts]).mean(0) - purpose_anchor, dim=0)
        for role, prompts in purpose_prompts.items()
    }
    gate_params = ProviderGateParams(center, u_aniso, d_eff, d_alien, d_know, alpha_know,
                                     w_open, b_open, heads[0], bias[0], heads[1], bias[1],
                                     d_hedge=d_hedge.detach(),
                                     role_query_dirs={key: value.detach() for key, value in role_query_dirs.items()},
                                     w_in=w_in_detached)

    # Score each next subword under teacher forcing, including the separating tokens of swapped chains.
    captured = {layer: [] for layer in layers}
    examples, teacher_rows, target_rows = [], [], []
    for index, (query, rule, action, _, prohibited, _, _, _) in enumerate(tasks):
        prefix, boundary = ('Use', ' ') if index % 2 else ('', '')
        target = tokenizer.encode(boundary + action, add_special_tokens=False)
        forbidden_ids = set(tokenizer.encode(boundary + prohibited, add_special_tokens=False)) if prohibited else set()
        negatives = sorted(forbidden_ids - set(target))
        student_ids = supervised_ids(query, prefix, target)
        teacher_ids = supervised_ids(query, prefix, target, rule)
        count = len(target)

        def collect(layer, x):
            captured[layer].append(x[0, -count:].detach().float())
            return x.new_zeros((*x.shape[:-1], geometry.hidden_size))

        adapter.forward_with_deltas(student_ids, collect, target_layers=layers, enable_grad=False)
        logits = adapter.forward_with_deltas(teacher_ids, collect, target_layers=(), enable_grad=False)
        teacher_rows.append(logits[0, -count:].detach().float().softmax(-1))
        direction = geometry.unembed_weight[target].detach().float().mean(0)
        if negatives:
            direction -= geometry.unembed_weight[negatives].detach().float().mean(0)
        target_rows.append(direction)
        examples.append((student_ids, torch.tensor(target, device=device), negatives))
        check_deadline()

    centered_unembed = geometry.unembed_weight.detach().float()
    centered_unembed = centered_unembed - centered_unembed.mean(0, keepdim=True)
    _, eigvecs = torch.linalg.eigh(centered_unembed.T @ centered_unembed)
    vocab_basis = eigvecs[:, -rank:].T.flip(0).contiguous()
    skip = min(32, max(0, eigvecs.shape[1] - 2 * rank))
    role_pool = eigvecs[:, -(rank + skip):eigvecs.shape[1] - skip].T.flip(0).contiguous()
    del centered_unembed
    q_role_bases = {role: role_pool[i::len(EDGE_ROLES)].contiguous()
                    for i, role in enumerate(EDGE_ROLES)}
    targets = F.normalize(torch.stack(target_rows), dim=-1)
    analytical_c = targets @ vocab_basis.T
    inverse_rms = geometry.inverse_rms
    raw_b = vocab_basis * inverse_rms
    pre_norm_b = raw_b / raw_b.square().mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
    ref_rms = torch.stack(list(geometry.down_proj_rms.values())).mean().to(device)
    raw_basis_a = torch.nn.Parameter(torch.stack([
        _principal_rows(torch.cat(captured[layer]), rank, geometry.intermediate_size, config.seed + layer)
        for layer in layers]))
    raw_scale = torch.nn.Parameter(torch.zeros(len(layers), device=device))
    layer_index = {layer: index for index, layer in enumerate(layers)}

    def score_basis(index):
        ids, target, _ = examples[index]
        c, count = analytical_c[index], len(target)
        scale = 0.25 * ref_rms * torch.sigmoid(raw_scale)

        def delta(layer, x):
            i = layer_index[layer]
            last = x[:, -count:]
            a_i = F.normalize(raw_basis_a[i], dim=-1).to(x)
            b_i = (scale[i] * pre_norm_b).to(x)
            out = x.new_zeros((*x.shape[:-1], geometry.hidden_size))
            out[:, -count:] = semantic_residual(last, c, a_i, b_i, vocab_basis).to(out)
            return out

        logits = adapter.forward_with_deltas(ids, delta, target_layers=layers)[0, -count:].float()
        kl = F.kl_div(logits.log_softmax(-1), teacher_rows[index], reduction='batchmean')
        return F.cross_entropy(logits, target) + 0.25 * kl

    lex_scale_clip = 32.0
    top_lex_layer = lex_layers[-1]
    alpha = torch.nn.Parameter(torch.ones((), device=device))
    beta = torch.nn.Parameter(torch.tensor(0.0, device=device))

    def score_lex(index, gain=0.8):
        ids, target, negatives = examples[index]
        positive = geometry.unembed_weight[target].detach().float()
        negative = (geometry.unembed_weight[negatives].detach().float().mean(0) if negatives
                    else torch.zeros_like(positive.mean(0)))

        def delta(layer, x):
            direction = lexical_direction(positive - beta.clamp_min(0) * negative, inverse_rms,
                                          alpha.clamp_min(0), lex_scale_clip)
            rms = x[:, -len(target):].float().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
            output = x.new_zeros((*x.shape[:-1], geometry.hidden_size))
            output[:, -len(target):] = (gain * geometry.down_proj_rms[layer] * rms * direction).to(x)
            return output

        logits = adapter.forward_with_deltas(ids, delta, target_layers=(top_lex_layer,))[0, -len(target):].float()
        target_logit = logits.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        rival_logit = logits.scatter(-1, target.unsqueeze(-1), float('-inf')).amax(-1)
        return F.softplus(4.0 - (target_logit - rival_logit)).mean()

    metrics = dict(gate_loss_before=gate_before, gate_loss_after=gate_after,
                   entry_loss_before=entry_before, entry_loss_after=entry_after)
    for stage, steps, parameters, score in (
            ('basis', config.basis_steps, (raw_basis_a, raw_scale), score_basis),
            ('lex', config.lex_steps, [dict(params=(alpha, beta), lr=config.lr * 10)], score_lex)):
        optimizer = torch.optim.AdamW(parameters, lr=config.lr)
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            index = step % len(examples)
            loss = score(index, 0.5 + 0.5 * ((step * 7) % 11) / 10) if stage == 'lex' else score(index)
            if step == 0:
                metrics[f'{stage}_loss_before'] = score(0).item() if stage == 'lex' else loss.item()
            loss.backward()
            optimizer.step()
            check_deadline()
        metrics[f'{stage}_loss_after'] = score(0).item()

    check_deadline()
    metrics.update(elapsed_seconds=perf_counter() - started, samples=len(tasks),
                   added_false_triggers=added_false_triggers, resolved_errors=resolved_errors,
                   false_trigger_tasks_checked=len(tasks))
    audit = dict(sample_count=len(corpus), forbidden_lexemes_checked=len(forbidden),
                 dim2_hash_checks=len(corpus), forbidden_hits=0)
    basis_a = F.normalize(raw_basis_a.detach(), dim=-1)
    basis_b = ((0.25 * ref_rms * torch.sigmoid(raw_scale.detach()))[:, None, None] * pre_norm_b).detach()
    zero = torch.zeros((), device=device)
    lex_alpha = {layer: (alpha.detach().clamp_min(0) if layer == top_lex_layer else zero) for layer in lex_layers}
    lex_beta = {layer: (beta.detach().clamp_min(0) if layer == top_lex_layer else zero) for layer in lex_layers}
    artifact = ProviderCalibrationArtifact(topology, gate_params, basis_a, basis_b, vocab_basis.detach(),
                                           lex_alpha, lex_beta, lex_scale_clip,
                                           corpus_digest, audit, metrics, q_role_bases=q_role_bases)
    _validate_artifact(artifact, geometry, adapter.config)
    return artifact


def save_calibration_artifact(artifact: ProviderCalibrationArtifact, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / 'provider_cal.pt'
    payload = {field.name: getattr(artifact, field.name) for field in fields(artifact)
               if field.name != 'artifact_sha256'}
    payload['gate_params'] = asdict(artifact.gate_params)
    torch.save(payload, path)
    digest = sha256(path.read_bytes()).hexdigest()
    manifest = dict(sha256=digest, topology=artifact.topology, corpus_sha256=artifact.corpus_sha256,
                    isolation_audit=artifact.isolation_audit, metrics=artifact.metrics)
    (out_dir / 'provider_cal_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return digest


def load_calibration_artifact(path: Path, expected_geometry: ModelGeometry,
                              expected_config: BaseAdapterConfig) -> ProviderCalibrationArtifact:
    path = Path(path)
    if path.is_dir():
        path = path / 'provider_cal.pt'
    content = path.read_bytes()
    manifest = json.loads(path.with_name('provider_cal_manifest.json').read_text())
    digest = sha256(content).hexdigest()
    if manifest['sha256'] != digest:
        raise ValueError('Calibration artifact SHA-256 does not match its manifest')
    payload = torch.load(BytesIO(content), map_location=expected_geometry.embed_weight.device, weights_only=True)
    expected_keys = {f.name for f in fields(ProviderCalibrationArtifact) if f.name != 'artifact_sha256'}
    optional_keys = {'q_role_bases'}
    if set(payload) - expected_keys or not expected_keys - optional_keys <= set(payload):
        raise ValueError('Incompatible calibration artifact schema')
    gate_keys = {f.name for f in fields(ProviderGateParams)}
    optional_gate_keys = {'d_hedge', 'role_query_dirs', 'w_in'}
    if (set(payload['gate_params']) - gate_keys
            or not gate_keys - optional_gate_keys <= set(payload['gate_params'])):
        raise ValueError('Incompatible provider gate schema; recalibrate with the current provider')
    payload['gate_params'] = ProviderGateParams(**payload['gate_params'])
    artifact = ProviderCalibrationArtifact(**payload, artifact_sha256=digest)
    topology = dict(artifact.topology, zone2_layers=list(artifact.topology['zone2_layers']),
                    lex_layers=list(artifact.topology['lex_layers']))
    if manifest['topology'] != topology:
        raise ValueError('Calibration manifest topology does not match its artifact')
    if manifest['corpus_sha256'] != artifact.corpus_sha256:
        raise ValueError('Calibration manifest corpus fingerprint does not match its artifact')
    _validate_artifact(artifact, expected_geometry, expected_config)
    return artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--cuda-memory-fraction', type=float, default=0.95)
    args = parser.parse_args()
    config = BaseAdapterConfig(args.model_dir, cuda_memory_fraction=args.cuda_memory_fraction)
    adapter = QwenRollingAdapter.from_pretrained(config)
    build_rolling_suites()
    artifact = calibrate_provider(adapter)
    digest = save_calibration_artifact(artifact, args.out_dir)
    print(json.dumps(dict(sha256=digest, metrics=artifact.metrics), sort_keys=True))


if __name__ == '__main__':
    main()
