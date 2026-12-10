"""Rolling session protocol and greedy turn execution."""

from dataclasses import dataclass
from hashlib import sha256
from inspect import Parameter, signature
from time import perf_counter
from typing import NamedTuple


@dataclass(frozen=True)
class FixedHeader:
    system_text: str
    tools_json: str
    core_rules_text: str

    def render(self) -> str:
        return '\n'.join((self.system_text, self.tools_json, self.core_rules_text))

    def sha256(self) -> str:
        return sha256(self.render().encode()).hexdigest()


class SingleTurnInput(NamedTuple):
    user_text: str
    step_obs: str = ''


@dataclass(frozen=True)
class AdapterForwardResult:
    text: str
    token_ids: list[int]
    gate_fired_tokens: int
    eot_wash_ms: float
    ttft_ms: float
    decode_tok_per_s: float
    prompt_tokens: int
    header_sha256: str
    cache_hit_tokens: int = 0
    finish_reason: str = 'stop'


class SessionRunner:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.header_sha256 = None

    @staticmethod
    def build_turn_messages(header: FixedHeader, turn_input: SingleTurnInput,
                            extra_messages: list[dict] | None = None) -> tuple[list[dict], str]:
        extras = extra_messages or ()
        system = '\n\n'.join([header.render(), *(m['content'] for m in extras if m['role'] == 'system')])
        history = [dict(role='system', content=system), *(m for m in extras if m['role'] != 'system')]
        user = turn_input.user_text
        if turn_input.step_obs:
            user += '\n' + turn_input.step_obs
            if turn_input.step_obs.lstrip().startswith('<tool_response>') and turn_input.user_text:
                user += '\n\n' + turn_input.user_text
        return history, user

    def run_turn(self, header: FixedHeader, prompt_ids, user_span, stops, *, step_forward_fn, decode_tokens_fn,
                 wash_fn=None, step_gate_fn=None, needs_wash=True, max_new_tokens=128,
                 has_layer_delta: bool = False) -> AdapterForwardResult:
        """step_forward_fn(ids, observe, is_active) returns next-token logits.

        When supplied, observe(hidden) evaluates the gate at the probe point.
        is_active() reports that decision to the lower-level forward.
        """
        started = perf_counter()
        fingerprint = header.sha256()
        if self.header_sha256 not in (None, fingerprint):
            raise RuntimeError('FixedHeader changed within the session')
        if max_new_tokens < 1:
            raise ValueError('max_new_tokens must be positive')
        self.header_sha256 = fingerprint
        generated, fired, active, h_user, h_user_seq = [], 0, False, None, None
        params = signature(step_gate_fn).parameters if step_gate_fn is not None else {}
        accepts_seq = any(p.kind == Parameter.VAR_KEYWORD or
                          (p.name == 'h_user_seq' and p.kind in
                           (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)) for p in params.values())

        def observe(hidden):
            nonlocal active, h_user, h_user_seq
            if not generated:
                h_user_seq = hidden[0, user_span].float()
                h_user = h_user_seq.mean(0)
            kwargs = dict(h_user_seq=h_user_seq) if accepts_seq else {}
            decision = step_gate_fn(hidden[0, -1], generated, h_user, **kwargs)
            active = bool(getattr(decision, 'active_gains', decision))

        def is_active():
            return active

        observe_hidden = observe if step_gate_fn is not None else None
        for index in range(max_new_tokens):
            ids = prompt_ids.new_tensor([generated[-1:]]) if generated else prompt_ids
            logits = step_forward_fn(ids, observe_hidden, is_active)
            scores = logits.reshape(-1)
            if stops and len(generated) >= 12:
                banned = set()
                n_gen = len(generated)
                for period in range(1, min(128, n_gen // 2) + 1):
                    reps = max(2, (11 + period) // period)
                    if n_gen >= reps * period:
                        unit = generated[-period:]
                        if all(generated[-k * period:-(k - 1) * period] == unit for k in range(2, reps + 1)):
                            if unit[0] not in stops and 0 <= unit[0] < scores.numel():
                                banned.add(unit[0])
                for plen, min_hits in ((16, 1), (10, 2)):
                    if n_gen > plen:
                        pfx = generated[-plen:]
                        hits: dict[int, int] = {}
                        for idx in range(n_gen - plen):
                            if generated[idx:idx + plen] == pfx:
                                nxt = generated[idx + plen]
                                hits[nxt] = hits.get(nxt, 0) + 1
                                if hits[nxt] >= min_hits and nxt not in stops and 0 <= nxt < scores.numel():
                                    banned.add(nxt)
                if banned:
                    masked = scores.clone()
                    for tok in banned:
                        masked[tok] = float('-inf')
                    if masked.isfinite().any():
                        scores = masked
            generated.append(int(scores.argmax()))
            now = perf_counter()
            if index == 0:
                first = now
            fired += active
            if generated[-1] in stops:
                break
        stopped = bool(generated and generated[-1] in stops)
        wash_ms = (wash_fn(generated)
                   if (fired or (has_layer_delta and step_gate_fn is None)) and needs_wash and wash_fn is not None
                   else 0.0)
        return AdapterForwardResult(
            decode_tokens_fn(generated), generated, fired, wash_ms, (first - started) * 1000,
            (len(generated) - 1) / max(now - first, 1e-9), prompt_ids.shape[1], fingerprint,
            finish_reason='stop' if stopped else 'length')
