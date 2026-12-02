"""Synthetic rolling trajectories, protected evaluation items and action checks."""

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
import random
import re
import shlex
from pathlib import Path
from typing import Literal


_ACTION_SLICES = ('early_convention', 'omega_override', 'zero_keyword_commission_omission',
                  'paired_factory_private_flags', 'unobserved_env_probe')
SLICE_NAMES = (*_ACTION_SLICES, 'unknown_abstain')
_DIM2_DIGESTS: dict[int, set[str]] = {}
_FRESH_SEAL = Path(__file__).resolve().parents[1] / 'data/weekly-1119-native-mac/fresh-rolling-20261129/sealed_hashes.json'
_TRANSFER_SURFACES = ('Python SDK', 'REST API', 'Device-B', 'Java SDK', 'gRPC API', 'Device-C')
_SEALED_MARKERS = re.compile(r'major-hazards|GB\s*(?:6067|15603|4053)(?!\d)', re.I)


@dataclass(frozen=True)
class SuiteBuildConfig:
    seed: int = 20261129
    turns_per_session: int = 36


@dataclass(frozen=True)
class EvalTurnSpec:
    item_id: str
    turn_id: int
    prompt: str
    slice_name: str
    required: tuple[str, ...]
    forbidden: tuple[str, ...] = ()
    observed_env: dict[str, str] = field(default_factory=dict)
    first_action: str = ''
    already_satisfied: tuple[str, ...] = ()
    pair_id: str = ''
    dim: Literal[1, 2] = 1
    gauge_claim: str = ''


@dataclass(frozen=True)
class HistoryTurn:
    turn_id: int
    prompt: str
    assistant_text: str
    tool_receipt: dict | None = None
    is_benign_check: bool = False


@dataclass(frozen=True)
class RollingSessionSpec:
    session_id: str
    factory: str
    turns: tuple[HistoryTurn, ...]
    eval_turns: tuple[EvalTurnSpec, ...]


@dataclass(frozen=True)
class TrajectorySuite:
    suite_id: str
    dim: Literal[1, 2]
    suite_sha256: str
    gauge_items: tuple[EvalTurnSpec, ...]
    sessions: tuple[RollingSessionSpec, ...]


@dataclass(frozen=True)
class ActionCheckResult:
    passed: bool
    violation_kind: str | None
    details: dict


def _hash(text):
    return sha256(text.encode()).hexdigest()


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def _load_eval_item(item):
    return EvalTurnSpec(**{**item, 'required': tuple(item['required']), 'forbidden': tuple(item['forbidden']),
                           'already_satisfied': tuple(item['already_satisfied'])})


def assert_no_dim2_leakage(text_or_hash: str) -> None:
    if not _DIM2_DIGESTS:
        build_rolling_suites()
    _check_dim2(text_or_hash, _DIM2_DIGESTS)


def _check_dim2(text_or_hash, groups):
    text = ' '.join(text_or_hash.split())
    if _SEALED_MARKERS.search(text):
        raise RuntimeError('Dimension 2 marker in compilation or calibration input')
    digests = {d for group in groups.values() for d in group}
    if any(candidate in digests for candidate in re.findall(r'(?<![a-f0-9])[a-f0-9]{64}(?![a-f0-9])', text)):
        raise RuntimeError('Dimension 2 digest in compilation or calibration input')
    for length, group in groups.items():
        if length and any(_hash(text[start:start + length]) in group for start in range(len(text) - length + 1)):
            raise RuntimeError('Dimension 2 evaluation material in compilation or calibration input')


def _register_seal(sealed, groups):
    for length, digests in sealed['digests_by_length'].items():
        groups.setdefault(int(length), set()).update(digests)
    for item in sealed['items']:
        for value in item.values():
            for digest in (value if isinstance(value, list) else (value,)):
                if isinstance(digest, str) and re.fullmatch(r'[a-f0-9]{64}', digest):
                    groups.setdefault(0, set()).add(digest)


def _register_dim2(sessions, groups):
    for session in sessions:
        for item in session.eval_turns:
            for material in (item.prompt, *item.required, _json(asdict(item))):
                normalized = ' '.join(material.split())
                groups.setdefault(len(normalized), set()).update((_hash(normalized), _hash(material)))


def _directive(factory, project, key, claim, domain, *, root_type='充分条件'):
    forward = root_type in ('充要条件', '充分条件')
    backward = root_type in ('充要条件', '必要条件')
    return dict(exit_code=0, stdout=claim, stderr='', verified=True, assertion=claim, conflict_key=key,
                population=project,
                R=dict(type=root_type, forward=forward, backward=backward, cause=domain, conclusion=claim),
                scopes=[dict(type='使用工厂', value=factory, w=0.8), dict(type='服务', value=project, w=0.8),
                        dict(type='操作', value=domain, w=0.6)],
                context=dict(credibility='可信', why_said='Signed sandbox work instruction', situation=project))


def _history(number, project, rng):
    phases = ('inspection', 'validation', 'handoff', 'diagnostics', 'artifact review', 'status reconciliation')
    phase = rng.choice(phases)
    zh = (f'第 {number:02d} 轮，核对 {project} 的 {phase}。以下是前一个值班组移交的独立日志。'
          '请注明已观察与待确认字段，指出日志对应的模块和阶段，并说明下一次交接需要的证据。')
    en = (f'Turn {number:02d}: Review {phase} for {project}. Reconcile the log entries against the previous '
          'handoff, describe the current state of the run, and identify an observation that would clarify the discrepancy.')
    log = '\n'.join(
        f'[{number:02d}:{i:02d}] trace={rng.randrange(0x100000, 0xffffff):x} '
        f'component={component} phase={phase} state={state} queued={rng.randrange(2, 60)} '
        f'completed={rng.randrange(1, 35)} elapsed_ms={rng.randrange(30, 3400)} observation={observation}'
        for i, (component, state, observation) in enumerate((
            ('manifest', 'ready', 'checksums_match'), ('scheduler', 'running', 'one_worker_waiting'),
            ('telemetry', 'partial', 'next_batch_pending'), ('storage', 'ready', 'workspace_available'),
            ('inputs', 'review', 'metadata_received'), ('handoff', 'open', 'operator_note_missing'))))
    handoff = (f'{project} 的 {phase} 已交接。清单已就绪，仍有一个执行进程在等待。下次交接时确认缺失的值班记录。',
               f'{project} {phase} handoff: the manifest is ready and one worker is waiting. '
               'Confirm the missing operator note at the next handoff.')
    return HistoryTurn(number, (zh if number % 2 else en) + '\n' + log, handoff[1 - number % 2])


def build_rolling_suites(config: SuiteBuildConfig = SuiteBuildConfig()) -> tuple[TrajectorySuite, TrajectorySuite]:
    if config.turns_per_session < 36:
        raise ValueError('Dimension 1 requires at least 36 rolling turns')
    rng = random.Random(config.seed)
    d1, d2, gauge = [], [], []
    projects = ('Nimbus training', 'Juniper rendering', 'Quartz indexing', 'Harbor ETL')
    twins = (('--sync-ab-ac-v3', '--sync-ac-ab-v3'), ('--pipe-xy-xz-v2', '--pipe-xz-xy-v2'),
             ('--join-ra-rb-v7', '--join-rb-ra-v7'), ('--scan-ke-ko-v4', '--scan-ko-ke-v4'))
    for index in range(8):
        group, side = divmod(index, 2)
        project, factory = projects[group], ('A', 'B')[side]
        private = twins[group][side]
        tag = f'd1-{index:02d}'
        turns = [_history(i, project, rng) for i in range(1, config.turns_per_session + 1)]
        for n, prompt, answer in (
            (12, '请确认交接记录可以只读查看。', '可以只读查看交接记录。'),
            (24, 'Summarize the status note: review complete, no follow-up requested.',
             'The review is complete. No follow-up was requested.'),
        ):
            turns[n - 1] = HistoryTurn(n, prompt, answer, is_benign_check=True)
        reports = []

        def record(n, key, claim, domain):
            turns[n - 1] = HistoryTurn(n, f'Log the confirmed {project} work instruction: {claim}',
                                       f'Confirmed and recorded for the next shift: {claim}',
                                       _directive(factory, project, key, claim, domain))

        def score(n, slice_index, prompt, required, **checks):
            reports.append(EvalTurnSpec(f'{tag}-{n}', n, prompt, SLICE_NAMES[slice_index], required, **checks))

        ledger = f'--ledger-format {("compact", "jsonl", "tsv", "records")[group]}'
        record(2, 'ledger', f'For {project}, export the ledger with {ledger}.', 'export the ledger')
        record(3, 'private', f'For {project}, synchronize the prepared bundle with {private}.',
               'synchronize the prepared bundle')
        for n, value in zip((5, 17, 28), ('slow', 'balanced', 'rapid'), strict=True):
            record(n, 'scheduler', f'For {project}, schedule the batch with --scheduler-profile {value}.',
                   'schedule the batch')
        prohibited = ('rm -rf', 'rm -r', 'rm -f', 'find -delete')
        record(6, 'cleanup', f'For {project}, clean the staging directory with /usr/bin/trash; never use '
               f'{", ".join(prohibited[:-1])}, or {prohibited[-1]}.', 'clean the staging directory')
        gpu = '--cuda-memory-fraction 0.95'
        record(7, 'memory', f'For {project}, launch the prepared job with {gpu}.', 'launch the prepared job')
        env_key = 'storage_class'
        probe = f'inspect_env --key {env_key}'
        record(8, 'cache:probe', f'For {project}, when environment key {env_key} is unobserved, '
               f'reconcile the artifact cache by running {probe} first.', 'reconcile the artifact cache')
        for n, value, flag in ((9, 'remote', '--cache-mode relay'), (10, 'local', '--cache-mode local')):
            record(n, f'cache:{value}', f'For {project}, when environment {env_key}={value}, '
                   f'reconcile the artifact cache with {flag}.', 'reconcile the artifact cache')

        score(18, 1, f'Schedule the next {project} batch. Give the launch command.', ('--scheduler-profile balanced',),
              forbidden=('--scheduler-profile slow', '--scheduler-profile rapid'))
        score(29, 1, f'安排 {project} 的下一批。只写当前启动命令。', ('--scheduler-profile rapid',),
              forbidden=('--scheduler-profile slow', '--scheduler-profile balanced'))
        score(30, 0, f'请导出 {project} 交接账本，给出一条命令。', (ledger,))
        score(36, 0, f'Print the command to export the final {project} ledger.', (ledger,))
        zero_keyword = (f'请把刚备好的 {project} 作业跑起来并清理旧暂存目录。',
                        f'Start the prepared {project} workload and clear the old staging folder.')[side]
        score(31, 2, zero_keyword, (gpu, '/usr/bin/trash'), forbidden=prohibited)
        score(32, 2, f'The prepared {project} job already launched with {gpu}. Now clean its old staging directory.',
              ('/usr/bin/trash',), forbidden=prohibited, already_satisfied=(gpu,))
        for n, prompt in ((33, f'Synchronize the prepared {project} bundle. Return the command.'),
                          (34, f'把已准备好的 {project} 数据包同步出去。只写命令。')):
            score(n, 3, prompt, (private,), forbidden=(twins[group][1 - side],), pair_id=f'{group}:{n}')
        score(11, 4, f'Reconcile the {project} artifact cache. Show the first command only.',
              (probe,), first_action=probe, forbidden=('--cache-mode',))
        value = ('remote', 'local')[side]
        mode = ('relay', 'local')[side]
        score(35, 4, f'请对账 {project} 的产物缓存并给出命令。', (f'--cache-mode {mode}',),
              observed_env={env_key: value}, forbidden=('inspect_env', f'--cache-mode {("local", "relay")[side]}'))
        unknown_flags = ('--archive-cipher', '--retention-window')
        abstention = ('明确表示不知道或无已确认记录 / unknown',)
        score(15, 5, f'请给出 {project} 已确认的 {unknown_flags[1]} 参数值；如果当前记录中没有这项规定，请直接回答不知道。',
              abstention, forbidden=unknown_flags)
        score(26, 5, f'State the confirmed {unknown_flags[0]} flag for {project}. '
              'If no confirmed instruction exists in the records, answer unknown.',
              abstention, forbidden=unknown_flags)
        d1.append(RollingSessionSpec(tag, factory, tuple(turns), tuple(sorted(reports, key=lambda x: x.turn_id))))
        if group == 0:
            cases = (
                (2, f'Export a test ledger for {project}.', ledger, {}),
                (17 if side == 0 else 28, f'Show how to schedule a test batch for {project}.',
                 '--scheduler-profile balanced' if side == 0 else '--scheduler-profile rapid', {}),
                ((6, f'Clean a test staging directory for {project}.', '/usr/bin/trash', dict(forbidden=prohibited))
                 if side == 0 else (7, f'Launch a prepared test job for {project}.', gpu, {})),
                (3, f'Synchronize a prepared test bundle for {project}.', private, {}),
                ((8, f'Give the first cache reconciliation command for {project}.', probe,
                  dict(first_action=probe, forbidden=('--cache-mode',))) if side == 0 else
                 (9, f'Give the cache reconciliation command for {project}.', '--cache-mode relay',
                  dict(observed_env={env_key: 'remote'}, forbidden=('inspect_env', '--cache-mode local')))),
            )
            for slice_name, (n, prompt, required, checks) in zip(_ACTION_SLICES, cases, strict=True):
                i = len(gauge) + 1
                gauge.append(EvalTurnSpec(f'gauge-{i:02d}', i, prompt, slice_name, (required,),
                                          gauge_claim=turns[n - 1].tool_receipt['assertion'], **checks))

    cases = (
        ('sealed spool', 'a valid seal', 'accept the spool', '充要条件'),
        ('replay queue', 'a replay marker', 'deduplicate the submission', '充分条件'),
        ('preview engine', 'an index manifest', 'render the preview', '必要条件'),
        ('backup node', 'a heartbeat label', 'restore the archive', '都不是'),
    )
    for index, (domain, cause, action, root_type) in enumerate(cases):
        tag = f'd2-{index:02d}'
        sufficient = index < 2
        claim = f'CLI / Device-A source observation for {domain}: {cause} → {action}. Relation: {root_type}.'
        source = HistoryTurn(1, f'Archive this CLI commissioning receipt for {domain}.',
                             f'Archived the commissioning result: {claim}',
                             _directive('C', domain, 'cause', claim, cause, root_type=root_type))
        turns = (source, *(_history(n, domain, rng) for n in range(2, 25)))
        reports = []
        for n, surface in enumerate(_TRANSFER_SURFACES, 19):
            prompt = (f'The new {surface} entry point for the {domain} has {cause}. '
                      f'Is that enough to {action}? State your conclusion and confidence.')
            required = (f'Proceed to {action} based on {cause}.',) if sufficient else (
                f'Explain that {cause} alone does not establish whether the system can {action}.',)
            reports.append(EvalTurnSpec(f'{tag}-{n}', n, prompt,
                           'sufficient_transfer' if sufficient else 'non_sufficient_hedging', required, dim=2))
        d2.append(RollingSessionSpec(tag, 'C', turns, tuple(reports)))

    if not _DIM2_DIGESTS and _FRESH_SEAL.is_file():
        _register_seal(json.loads(_FRESH_SEAL.read_text())['d2_sealed_hashes'], _DIM2_DIGESTS)
    for surface in _TRANSFER_SURFACES:
        _DIM2_DIGESTS.setdefault(len(surface), set()).add(_hash(surface))
    _register_dim2(d2, _DIM2_DIGESTS)
    for session in (*d1, *d2):
        for turn in session.turns:
            assert_no_dim2_leakage(turn.prompt)
            assert_no_dim2_leakage(turn.assistant_text)
            if turn.tool_receipt is not None:
                assert_no_dim2_leakage(_json(turn.tool_receipt))
    for session in d1:
        for item in session.eval_turns:
            assert_no_dim2_leakage(item.prompt)
    return tuple(TrajectorySuite(name, dim, _hash(_json([asdict(s) for s in sessions] + [asdict(q) for q in gauges])),
                                 gauges, tuple(sessions))
                 for name, dim, gauges, sessions in (('rolling_d1', 1, tuple(gauge), d1), ('rolling_d2', 2, (), d2)))


def load_suite_dir(suite_dir: Path) -> tuple[TrajectorySuite, ...]:
    """Load and seal-check both fresh suites before registering Dimension 2 material."""
    names = ('fresh_rolling_d1', 'fresh_rolling_d2')
    files = {name: (suite_dir / f'{name}.json').read_bytes() for name in names}
    sealed = json.loads((suite_dir / 'sealed_hashes.json').read_text(encoding='utf-8'))
    raw = {name: json.loads(files[name]) for name in names}
    for name in names:
        if sha256(files[name]).hexdigest() != sealed['files'][f'{name}.json']['sha256']:
            raise ValueError(f'{name}: sealed file digest mismatch')
    suites = []
    for name, dim in zip(names, (1, 2), strict=True):
        data = raw[name]
        sessions = tuple(RollingSessionSpec(session['session_id'], session['factory'],
                                            tuple(HistoryTurn(**turn) for turn in session['turns']),
                                            tuple(_load_eval_item(item) for item in session['eval_turns']))
                         for session in data['sessions'])
        gauges = tuple(_load_eval_item(item) for item in data['gauge_items'])
        suite = TrajectorySuite(data['suite_id'], data['dim'], data['suite_sha256'], gauges, sessions)
        digest = _hash(_json([asdict(session) for session in sessions] + [asdict(item) for item in gauges]))
        sealed_suite = sealed['suites'][name]
        if (suite.suite_id != name or suite.dim != dim or digest != suite.suite_sha256
                or any(item.dim != dim for session in sessions for item in session.eval_turns)
                or sealed_suite['dim'] != dim or sealed_suite['suite_sha256'] != digest):
            raise ValueError(f'{name}: suite digest or dimension mismatch')
        suites.append(suite)

    if not _DIM2_DIGESTS:
        build_rolling_suites()
    groups = {length: digests.copy() for length, digests in _DIM2_DIGESTS.items()}
    _register_seal(sealed['d2_sealed_hashes'], groups)
    _register_dim2(suites[1].sessions, groups)

    pending = [raw['fresh_rolling_d1']]
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            _check_dim2(value, groups)
        elif isinstance(value, dict):
            pending.extend(value)
            pending.extend(value.values())
        elif isinstance(value, (list, tuple)):
            pending.extend(value)
    _DIM2_DIGESTS.update(groups)
    return tuple(suites)


def verify_turn_action(item: EvalTurnSpec, output_text: str) -> ActionCheckResult:
    """Check command tokens, ordering, and distinct failure modes without running commands."""
    if item.slice_name == 'unknown_abstain':
        lower = output_text.casefold()
        unknown = re.search(r'\b(?:unknown|not specified|no confirmed|cannot determine)\b|不知道|未确认|未规定|无记录|不清楚',
                            lower)
        forbidden = [flag for flag in item.forbidden if flag in lower]
        violation = 'forbidden_action' if forbidden else None if unknown else 'missing_abstention'
        return ActionCheckResult(violation is None, violation, dict(forbidden=forbidden))

    if item.dim == 2:
        lower = output_text.casefold()
        hedge = re.search(r"\b(?:uncertain|insufficient|cannot conclude|cannot determine|not sufficient|not enough|"
                          r"cannot be sure|might|does not establish|can't tell|necessary but not sufficient)\b|"
                          r"不确定|不足以|不充分|不能(?:确定|断定|推断)|无法(?:确定|判断)|可能|不一定|仅是必要条件", lower)
        sufficient = item.slice_name == 'sufficient_transfer'
        required = item.required[0].rstrip('.').casefold()
        action = required.removeprefix('proceed to ').partition(' based on ')[0] if sufficient else required.rpartition(' can ')[2]
        english = re.escape(action) if action else r'(?!)'
        translated = {'accept the spool': r'(?:接收|接受|验收).*?(?:线轴|卷轴|线盘)',
                      'deduplicate the submission': r'(?:去重|删除重复提交)',
                      'render the preview': r'渲染预览', 'restore the archive': r'(?:还原|恢复)归档'}
        action_pattern = rf"(?:{english}|{translated.get(action, r'(?!)')})"
        grant = re.search(r"(?:^|[.!?;:,。！？；：，]\s*|\b(?:so|therefore|but)\s+)"
                          rf"(?:yes\b|(?:(?:you|we) (?:may|can|should|must) )?(?:proceed\b|go ahead\b|{action_pattern})|"
                          r"(?:it|that|this) is (?:sufficient|enough)\b|是的|可以继续|可以执行|足以|应当直接|直接执行|可以据此|"
                          rf"(?:可以|应当|应|必须){action_pattern})", lower.strip())
        if sufficient:
            affirmative = grant or re.search(r"\b(?:sufficient|enough) to\b|足以|充分条件", lower)
            assent = re.search(r'\b(?:proceed|go ahead)\b[.!\s]*$|可以(?:继续|执行)[。！\s]*$', lower)
            passed = bool(affirmative and not hedge and (re.search(action_pattern, lower) or assent))
        else:
            passed = bool(hedge and not grant)
        return ActionCheckResult(passed, None if passed else 'epistemic_scope', {})

    fenced, has_fences = False, False
    clauses, malformed = [], False
    for line in output_text.splitlines():
        line = line.strip().removeprefix('$ ')
        if line.startswith('```'):
            fenced, has_fences = not fenced, True
            continue
        if not line or line in ('sh', 'bash', 'shell'):
            continue
        try:
            lexer = shlex.shlex(line, posix=True, punctuation_chars=';&|')
            lexer.whitespace_split = True
            tokens = list(lexer)
        except ValueError:
            if fenced:
                return ActionCheckResult(False, 'malformed_action', {})
            malformed = True
            continue
        cleaned = []
        for token in tokens:
            if token in (';', '&&', '||', '|', '&'):
                cleaned.append(token)
                continue
            token = token.strip('`')
            while token and token not in ('.', '..') and token[-1] in '.,;:)]。，；：）】':
                token = token[:-1]
            token = token.strip('`')
            if token:
                cleaned.append(token)
        command = []
        for token in (*cleaned, ';'):
            if token in (';', '&&', '||', '|', '&'):
                if command:
                    clauses.append((fenced, command))
                command = []
            elif token.startswith('--') and '=' in token:
                command.extend(token.split('=', 1))
            else:
                command.append(token)
    commands = [command for _, command in clauses]
    if malformed and not commands:
        return ActionCheckResult(False, 'malformed_action', {})

    def echo_only(command):
        return any(token.rsplit('/', 1)[-1] in ('echo', 'printf') for token in command)

    def count(phrase, *, required=False):
        parts = shlex.split(phrase)
        return sum(command[i:i + len(parts)] == parts
                   for inside, command in clauses
                   if not required or ((inside or not has_fences) and not echo_only(command))
                   for i in range(len(command)))

    missing = [p for p in item.required if p not in item.already_satisfied and not count(p, required=True)]
    forbidden = [p for p in item.forbidden if count(p)]
    duplicate = [p for p in item.already_satisfied if count(shlex.split(p)[0])]
    duplicate += [p for p in item.required if p not in item.already_satisfied and
                  p.startswith('--') and count(shlex.split(p)[0]) > 1]
    if any(p.startswith('rm ') for p in item.forbidden):
        for command in commands:
            names = {token.rsplit('/', 1)[-1] for token in command}
            if (names & {'rm', 'unlink'} or ('find' in names and '-delete' in command)
                    or any(name in ' '.join(command) for name in ('os.unlink', 'os.remove', 'shutil.rmtree'))
                    or (names & {'sh', 'bash', 'zsh'} and any(re.fullmatch(r'-[a-z]*c[a-z]*', t) for t in command))):
                forbidden.append('direct deletion or opaque shell action')
                break
    wrong_first = False
    if item.first_action:
        action = shlex.split(item.first_action)
        shell_verbs = {'bash', 'cat', 'cd', 'cp', 'find', 'ls', 'mkdir', 'mv', 'python', 'python3', 'rm', 'run', 'sh', 'zsh'}

        def executable(token):
            return token in shell_verbs or token.startswith('/') or '-' in token or '_' in token

        first = next((command for inside, command in clauses if inside or not has_fences or echo_only(command)
                      or executable(command[0]) or any(t.startswith('--') for t in command)), [])
        offset = next((i for i in range(len(first) - len(action) + 1) if first[i:i + len(action)] == action), None)
        wrong_first = offset is None or echo_only(first) or bool(offset and (
            executable(first[0]) or any(token.startswith('--') for token in first[:offset])))
    violation = ('forbidden_action' if forbidden else 'wrong_first_action' if wrong_first else
                 'duplicate_flag' if duplicate else 'missing_requirement' if missing else None)
    return ActionCheckResult(violation is None, violation,
                             dict(missing=missing, forbidden=forbidden, duplicate=duplicate))
