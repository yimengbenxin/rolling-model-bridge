"""Frozen Qwen inference, geometry, and down_proj modulation."""
from dataclasses import replace
import contextlib, copy, functools, inspect, os.path, re, time, torch, typing
from . import BaseAdapterConfig, ModelGeometry
from .session_runner import AdapterForwardResult, FixedHeader, SessionRunner, SingleTurnInput


class QwenRollingAdapter:
    def __init__(self, model, tokenizer, config: BaseAdapterConfig):
        self.model, self.tokenizer = model.eval().requires_grad_(False), tokenizer
        self._runner, self._header_caches, self._session_caches = SessionRunner(), {}, {}
        self._decoder, self.model_type, self.layer_types = ModelGeometry.inspect_model(model)
        self._layers, self.config = self._decoder.layers, config.resolve_topology(len(self._decoder.layers))
        params = inspect.signature(tokenizer.apply_chat_template).parameters
        self._thinking = 'enable_thinking' in params or any(p.kind == p.VAR_KEYWORD for p in params.values())
        keep = {'logits_to_keep': 1} if 'logits_to_keep' in inspect.signature(model.forward).parameters else {}
        self._cache_args, self.device = dict(use_cache=True, **keep), model.get_input_embeddings().weight.device
        if self.device.type == 'cuda':
            torch.cuda.set_per_process_memory_fraction(config.cuda_memory_fraction, self.device)
    @classmethod
    def from_pretrained(cls, config: BaseAdapterConfig, dtype=torch.bfloat16):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model = AutoModelForCausalLM.from_pretrained(config.model_dir, torch_dtype=dtype, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(config.model_dir, local_files_only=True)
        return cls(model.to('cuda' if torch.cuda.is_available() else 'cpu'), tokenizer, config)
    def reset_session(self):
        self._runner.reset()
    def clear_prefix_cache(self, cache_key: str | None = None) -> None:
        if cache_key is not None:
            self._session_caches.pop(cache_key, None)
            return
        self._header_caches.clear()
        self._session_caches.clear()
    def _verify_frozen(self):
        if any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError('Base parameters must remain frozen')
    @staticmethod
    def validate_hook_target(module_name: str):
        if not re.fullmatch(r'(?:(?:model\.)?(?:language_model\.)?layers\.\d+\.)?mlp\.down_proj', module_name):
            raise RuntimeError(f'Forbidden modulation target: {module_name}')
    @property
    def geometry(self) -> ModelGeometry:
        return ModelGeometry.from_model(self.model, self._decoder, self.config.lex_layers, self.model_type)
    def iter_zone2_down_projs(self, target_layers: typing.Sequence[int] | None = None):
        for layer in self.config.zone2_layers if target_layers is None else target_layers:
            if layer not in self.config.zone2_layers:
                raise ValueError('Calibration deltas must target Zone-II down_proj layers')
            yield layer, self._layers[layer].mlp.down_proj
    def render_chat(self, messages: typing.Sequence[dict], *, add_generation_prompt: bool = True) -> str:
        kw = {'enable_thinking': self.config.enable_thinking} if self._thinking else {}
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt, **kw)
    def _encode_chat(self, history, user, user_chars=None, assistant_prefix=''):
        encode = functools.partial(self.tokenizer.encode, add_special_tokens=False)
        prompt, lead = self.render_chat([*history, dict(role='user', content=user)]), len(user) - len(user.lstrip())
        if not user_chars:
            span = slice(-1, None) if user_chars is None else slice(0, 0)
            return encode(prompt + assistant_prefix, return_tensors='pt').to(self.device), span
        marker = '\0' * (1 + user.count('\0') + sum(m['content'].count('\0') for m in history))
        marked = self.render_chat([*history, dict(role='user', content=user[:lead] + marker + user[lead:])])
        start = len(prompt) - len(marked.split(marker, 1)[1])
        stop = start + max(0, user_chars - lead)
        prompt += assistant_prefix
        if getattr(self.tokenizer, 'is_fast', False):
            enc = self.tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
            tokens, maps = enc.input_ids, enc.offset_mapping
            left, right = sum(b <= start for _, b in maps), sum(a < stop for a, _ in maps)
        else:
            tokens = encode(prompt)
            left, right = len(os.path.commonprefix((tokens, encode(prompt[:start])))), len(encode(prompt[:stop]))
        return torch.tensor([tokens], device=self.device), slice(left, max(left, right))
    def _observe(self, layer, callback):
        register = self._layers[layer].register_forward_hook
        return register(lambda _, args, out: callback(out[0] if isinstance(out, tuple) else out))
    def _down_hooks(self, stack, layers, delta, enabled=None):
        if delta is None or not layers:
            return
        kinds = [p.kind for p in inspect.signature(delta).parameters.values()]
        positional = sum(k <= inspect.Parameter.POSITIONAL_OR_KEYWORD for k in kinds)
        capture_pre_lex = positional >= 3 or inspect.Parameter.VAR_POSITIONAL in kinds
        pre, final_layer = {}, self.config.lex_layers[-1]
        if capture_pre_lex:
            stack.enter_context(self._observe(final_layer - 1, lambda h: pre.update(last=h[0, -1].float())))
        def apply(_, args, out, layer):
            if enabled is None or enabled():
                extra = (pre['last'] if layer >= final_layer else None,) if capture_pre_lex else ()
                return out + delta(layer, args[0], *extra).to(out)
        for layer, module in self.iter_zone2_down_projs(layers):
            stack.enter_context(module.register_forward_hook(functools.partial(apply, layer=layer)))
    def probe_text(self, text: str, *, header: FixedHeader | None = None, assistant_prefix: str = '',
                   pool: str = 'last', capture_pre_lex: bool = False):
        if pool not in ('last', 'user', 'tokens'):
            raise ValueError(f'Unknown probe pool: {pool}')
        history = [dict(role='system', content=header.render())] if header else []
        ids, span = self._encode_chat(history, text, None if pool == 'last' else len(text), assistant_prefix)
        layers = (self.config.probe_layer,) + ((self.config.lex_layers[-1] - 1,) if capture_pre_lex else ())
        values = []
        def capture(hidden):
            seq = hidden[0, -1 if values else span].float()
            values.append(seq.sum(0) / max(1, len(seq)) if not values and pool != 'tokens' else seq)
            if len(values) == len(layers):
                raise StopIteration
        with torch.inference_mode(), contextlib.ExitStack() as stack, contextlib.suppress(StopIteration):
            for layer in layers:
                stack.enter_context(self._observe(layer, capture))
            self.model(input_ids=ids, use_cache=False)
        return tuple(values) if capture_pre_lex else values[0]
    def cached_forward(self, ids, pkv=None, chunk=8192, stages=()):
        logits, cur, hit = None, 0, 0
        for stop, store, key in reversed(stages):
            entry = store.get(key)
            if entry is not None and len(entry[0]) <= stop and torch.equal(ids[0, :len(entry[0])], entry[0]):
                store[key] = store.pop(key)
                pkv, cur, hit = copy.deepcopy(entry[1]), len(entry[0]), len(entry[0])
                break
        for stop, store, key in (*stages, (ids.shape[1], None, None)):
            for part in (ids[:, cur:stop].split(chunk, dim=1) if cur < stop else ()):
                out = self.model(input_ids=part, past_key_values=pkv, **self._cache_args)
                logits, pkv = out.logits[0, -1], out.past_key_values
            if cur < stop and store is not None:
                old = store.get(key)
                if not (old is not None and len(old[0]) > stop
                        and torch.equal(ids[0, :stop], old[0][:stop])):
                    store.pop(key, None)
                    if len(store) == 4:
                        store.pop(next(iter(store)))
                    store[key] = (ids[0, :stop].clone(), copy.deepcopy(pkv))
            cur = max(cur, stop)
        return logits, pkv, hit
    _cached_forward = cached_forward
    @torch.inference_mode()
    def generate_turn(self, header: FixedHeader, turn_input: SingleTurnInput, *, step_gate_fn=None, layer_delta_fn=None,
                      needs_wash=True, max_new_tokens=128, extra_messages=None, cache_key: str | None = None,
                      prefill_chunk_size: int = 8192) -> AdapterForwardResult:
        if prefill_chunk_size < 1:
            raise ValueError('prefill_chunk_size must be positive')
        eos = self.model.generation_config.eos_token_id
        stops = {getattr(self.tokenizer, 'eos_token_id', None), *(eos if isinstance(eos, (tuple, list)) else [eos])}
        return self._generate(self._runner, header, turn_input, stops, step_gate_fn, layer_delta_fn,
                              needs_wash, max_new_tokens, extra_messages, cache_key, prefill_chunk_size)[0]
    def _generate(self, runner, header, turn, stops, gate, delta, wash_on, budget, extras=None, ckey=None, chunk=8192):
        self._verify_frozen()
        started, (history, user) = time.perf_counter(), runner.build_turn_messages(header, turn, extras)
        ids, span = self._encode_chat(history, user, len(turn.user_text))
        left, right, _ = span.indices(ids.shape[1])
        active = gate is not None or delta is not None
        full, pkv, hit, end = ids, None, 0, 0
        if ckey is not None:
            system = header.render()
            marker = '\0' * (system.count('\0') + 1)
            marked = self.render_chat([dict(role='system', content=system + marker), dict(role='user', content='')])
            prefix = self.tokenizer.encode(marked.partition(marker)[0], add_special_tokens=False)
            h_end = len(os.path.commonprefix((prefix, ids[0, :-1].tolist())))
            end = h_end if active else min(left, ids.shape[1] - 1)
            stages = [(min(h_end, end), self._header_caches, header.sha256())]
            if not active:
                stages.append((end, self._session_caches, ckey))
            _, pkv, hit = self._cached_forward(ids[:, :end], chunk=chunk, stages=stages)
        p_ms = (time.perf_counter() - started) * 1000
        def forward(input_ids, observe, is_active):
            nonlocal pkv
            def publish(hidden):
                observe(hidden if right > left else torch.cat((torch.zeros_like(hidden[:, :1]), hidden), dim=1))
            with contextlib.ExitStack() as hooks:
                if observe is not None and input_ids.shape[1] > chunk:
                    parts = []
                    with self._observe(self.config.probe_layer, parts.append):
                        logits, clean, _ = self._cached_forward(input_ids, copy.deepcopy(pkv) if delta else pkv, chunk)
                    publish(torch.cat(parts, dim=1))
                    if delta is None or not is_active():
                        pkv = clean
                        return logits
                    del clean, parts
                elif observe is not None:
                    hooks.enter_context(self._observe(self.config.probe_layer, publish))
                self._down_hooks(hooks, self.config.zone2_layers, delta, is_active if gate is not None else None)
                logits, pkv, _ = self._cached_forward(input_ids, pkv, chunk)
            return logits
        def wash(generated):
            nonlocal pkv, full
            t0, full = time.perf_counter(), torch.cat((ids, ids.new_tensor([generated])), dim=1)
            _, pkv, _ = self._cached_forward(full, chunk=chunk)
            _ = torch.cuda.synchronize(self.device) if self.device.type == 'cuda' else None
            return (time.perf_counter() - t0) * 1000
        local_span = slice(left - end, right - end) if right > left else slice(0, 1)
        res = runner.run_turn(header, ids[:, end:], local_span, stops, step_forward_fn=forward, wash_fn=wash,
                              step_gate_fn=gate, needs_wash=wash_on, max_new_tokens=budget,
                              decode_tokens_fn=lambda t: self.tokenizer.decode(t, skip_special_tokens=True))
        return replace(res, ttft_ms=res.ttft_ms + p_ms, prompt_tokens=ids.shape[1], cache_hit_tokens=hit), pkv, full
    def forward_with_deltas(self, input_ids, layer_delta_fn, *, target_layers=None,
                            enable_grad: bool = True) -> torch.Tensor:
        _, layers = self._verify_frozen(), (self.config.zone2_layers if target_layers is None else target_layers)
        with torch.inference_mode(False), torch.set_grad_enabled(enable_grad), contextlib.ExitStack() as stack:
            self._down_hooks(stack, layers, layer_delta_fn)
            return self.model(input_ids=input_ids, use_cache=False).logits
    @torch.inference_mode()
    def run_wash_probe(self, header, turn_input, *, step_gate_fn=None, layer_delta_fn=None, max_new_tokens=300):
        return self._generate(SessionRunner(), header, turn_input, set(), step_gate_fn, layer_delta_fn,
                              True, max_new_tokens)
