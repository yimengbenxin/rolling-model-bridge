"""Frozen Qwen inference, geometry, and down_proj modulation."""
import contextlib, copy, dataclasses as dc, functools, inspect, os.path, re, time, torch, typing
from . import BaseAdapterConfig, ModelGeometry
from .session_runner import FixedHeader, SessionRunner, SingleTurnInput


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
        _ = (self._session_caches.pop(cache_key, None) if cache_key is not None
             else (self._header_caches.clear(), self._session_caches.clear()))
    def _verify_frozen(self):
        if any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError('Base parameters must remain frozen')
    def _stops(self):
        e = self.model.generation_config.eos_token_id
        return {getattr(self.tokenizer, 'eos_token_id', None), *(e if isinstance(e, (tuple, list)) else [e])} - {None}
    @staticmethod
    def validate_hook_target(module_name: str):
        if not re.fullmatch(r'(?:(?:model\.)?(?:language_model\.)?layers\.\d+\.)?mlp\.down_proj', module_name):
            raise RuntimeError(f'Forbidden modulation target: {module_name}')
    @property
    def geometry(self) -> ModelGeometry:
        return ModelGeometry.from_model(self.model, self._decoder, self.config.lex_layers, self.model_type)
    def iter_zone2_down_projs(self, target_layers: typing.Sequence[int] | None = None, *, allow_all: bool = False):
        for layer in self.config.zone2_layers if target_layers is None else target_layers:
            if (not allow_all and layer not in self.config.zone2_layers) or not 0 <= layer < len(self._layers):
                raise ValueError('Calibration deltas must target Zone-II down_proj layers')
            yield layer, self._layers[layer].mlp.down_proj
    def render_chat(self, messages: typing.Sequence[dict], *, add_generation_prompt: bool = True) -> str:
        kw = ({'enable_thinking': self.config.enable_thinking} if self._thinking else {}) | {'tokenize': False}
        return self.tokenizer.apply_chat_template(messages, add_generation_prompt=add_generation_prompt, **kw)
    def _encode_chat(self, history, user, user_chars=None, assistant_prefix=''):
        encode = functools.partial(self.tokenizer.encode, add_special_tokens=False)
        prompt, lead = self.render_chat([*history, {'role': 'user', 'content': user}]), len(user) - len(user.lstrip())
        if not user_chars:
            span = slice(-1, None) if user_chars is None else slice(0, 0)
            return encode(prompt + assistant_prefix, return_tensors='pt').to(self.device), span
        marker = '\0' * (1 + user.count('\0') + sum(m['content'].count('\0') for m in history))
        marked = self.render_chat([*history, {'role': 'user', 'content': user[:lead] + marker + user[lead:]}])
        start = len(prompt) - len(marked.split(marker, 1)[1])
        stop, prompt = start + max(0, user_chars - lead), prompt + assistant_prefix
        if getattr(self.tokenizer, 'is_fast', False):
            enc = self.tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
            left, right = sum(b <= start for _, b in enc.offset_mapping), sum(a < stop for a, _ in enc.offset_mapping)
            return torch.tensor([enc.input_ids], device=self.device), slice(left, max(left, right))
        tokens = encode(prompt)
        left, right = len(os.path.commonprefix((tokens, encode(prompt[:start])))), len(encode(prompt[:stop]))
        return torch.tensor([tokens], device=self.device), slice(left, max(left, right))
    def _observe(self, layer, cb):
        return self._layers[layer].register_forward_hook(lambda _, __, o: cb(o[0] if isinstance(o, tuple) else o))
    def _down_hooks(self, stack, layers, delta, enabled=None, resp_start=None):
        if delta is None or (layers is not None and not layers):
            return
        _ = hasattr(delta, 'bind_forward') and delta.bind_forward(stack, enabled, resp_start=resp_start)
        pre, end_l, ks = {}, self.config.lex_layers[-1], [p.kind for p in inspect.signature(delta).parameters.values()]
        cap = sum(k <= 1 for k in ks) >= 3 or inspect.Parameter.VAR_POSITIONAL in ks
        _ = cap and stack.enter_context(self._observe(end_l - 1, lambda h: pre.update(last=h[0, -1].float())))
        def apply(_, args, out, layer):
            if enabled is None or enabled():
                extra = (pre['last'] if layer >= end_l else None,) if cap else ()
                return out + delta(layer, args[0], *extra).to(out)
        _ = [stack.enter_context(m.register_forward_hook(functools.partial(apply, layer=l)))
             for l, m in self.iter_zone2_down_projs(layers, allow_all=True)]
    def probe_text(self, text: str, *, header=None, assistant_prefix='', pool='last', capture_pre_lex=False):
        if pool not in ('last', 'user', 'tokens'):
            raise ValueError(f'Unknown probe pool: {pool}')
        ids, span = self._encode_chat([{'role': 'system', 'content': header.render()}] if header else [],
                                      text, None if pool == 'last' else len(text), assistant_prefix)
        layers, values = (self.config.probe_layer,) + ((self.config.lex_layers[-1] - 1,) if capture_pre_lex else ()), []
        def capture(hidden):
            seq = hidden[0, -1 if values else span].float()
            values.append(seq.sum(0) / max(1, len(seq)) if not values and pool != 'tokens' else seq)
            if len(values) == len(layers):
                raise StopIteration
        with torch.inference_mode(), contextlib.ExitStack() as s, contextlib.suppress(StopIteration):
            _ = [s.enter_context(self._observe(l, capture)) for l in layers], self.model(input_ids=ids, use_cache=False)
        return tuple(values) if capture_pre_lex else values[0]
    def _cp(self, x, dev):
        r, d = functools.partial(self._cp, dev=dev), getattr(x, '__dict__', None)
        return (x.to(dev, copy=True) if isinstance(x, torch.Tensor) else torch.device(dev)
                if isinstance(x, torch.device) else {k: r(v) for k, v in x.items()} if isinstance(x, dict)
                else type(x)(map(r, x)) if isinstance(x, (tuple, list)) else copy.deepcopy(x) if not isinstance(d, dict)
                else next((vars(y).update({k: r(v) for k, v in d.items()}) or y for y in (copy.copy(x),))))
    def cached_forward(self, ids, pkv=None, chunk=8192, stages=(), delta=None):
        logits, cur, hit, sw = None, 0, 0, getattr(delta, 'set_prefill_window', None)
        for stop, store, key in reversed(stages):
            e = store.get(key)
            if e is not None and len(e[0]) <= stop and torch.equal(ids[0, :len(e[0])], e[0]):
                store[key], pkv, cur, hit = store.pop(key), self._cp(e[1], self.device), len(e[0]), len(e[0])
                break
        with contextlib.ExitStack() as es:
            _ = sw is not None and es.callback(sw, True)
            for s_i, (stop, store, key) in enumerate((*stages, (ids.shape[1], None, None))):
                parts = ids[:, cur:stop].split(chunk, dim=1) if cur < stop else ()
                for idx, part in enumerate(parts):
                    _ = sw is not None and sw(s_i == len(stages) and idx == len(parts) - 1)
                    out = self.model(input_ids=part, past_key_values=pkv, **self._cache_args)
                    logits, pkv = out.logits[0, -1], out.past_key_values
                if cur < stop and store is not None:
                    old = store.get(key)
                    if not (old is not None and len(old[0]) > stop and torch.equal(ids[0, :stop], old[0][:stop])):
                        _ = store.pop(key, None), (store.pop(next(iter(store))) if len(store) == 4 else None)
                        store[key] = (ids[0, :stop].clone(), self._cp(pkv, 'cpu'))
                cur = max(cur, stop)
        return logits, pkv, hit
    @torch.inference_mode()
    def generate_turn(self, header, turn_input, *, step_gate_fn=None, layer_delta_fn=None, needs_wash=True,
            max_new_tokens=128, extra_messages=None, cache_key=None, prefill_chunk_size=8192, hook_layers=None):
        if prefill_chunk_size < 1:
            raise ValueError('prefill_chunk_size must be positive')
        return self._generate(self._runner, header, turn_input, self._stops(), step_gate_fn, layer_delta_fn,
            needs_wash, max_new_tokens, extra_messages, cache_key, prefill_chunk_size, hook_layers)[0]
    @torch.inference_mode()
    def generate_batch(self, header: FixedHeader, turn_inputs, *, max_new_tokens: int = 128, batch_size: int = 16):
        if max_new_tokens < 1 or batch_size < 1:
            raise ValueError('max_new_tokens and batch_size must be positive')
        _, stops, pad = self._verify_frozen(), self._stops(), getattr(self.tokenizer, 'pad_token_id', None)
        pad, out, tok = (getattr(self.tokenizer, 'eos_token_id', None) or 0) if pad is None else pad, [], self.tokenizer
        for s in range(0, len(turn_inputs), batch_size):
            seqs = [tok.encode(self.render_chat([*h, {'role': 'user', 'content': u}]), add_special_tokens=False)
                    for t in turn_inputs[s:s + batch_size] for h, u in (SessionRunner.build_turn_messages(header, t),)]
            w = max(map(len, seqs))
            ids = torch.tensor([[pad] * (w - len(x)) + x for x in seqs], device=self.device)
            msk = torch.tensor([[0] * (w - len(x)) + [1] * len(x) for x in seqs], device=self.device)
            gen = self.model.generate(input_ids=ids, attention_mask=msk, max_new_tokens=max_new_tokens,
                                      do_sample=False, use_cache=True, pad_token_id=pad)[:, w:].tolist()
            out += [self.tokenizer.decode(r[:next((i for i, t in enumerate(r) if t in stops), len(r))],
                                          skip_special_tokens=True) for r in gen]
        return out
    def _generate(self, runner, hdr, turn, stops, gate, delta, wash_on, budget, ext=None, ck=None, ch=8192, hl=None):
        _, t0, (history, user) = self._verify_frozen(), time.perf_counter(), runner.build_turn_messages(hdr, turn, ext)
        ids, span = self._encode_chat(history, user, len(turn.user_text))
        (l, r, _), active, full, pkv, hit, end = span.indices(ids.shape[1]), bool(gate or delta), ids, None, 0, 0
        if ck is not None and not (delta and (bool(hl) or not gate)):
            m = '\0' * (hdr.render().count('\0') + 1)
            marked = self.render_chat([dict(role='system', content=hdr.render() + m), dict(role='user', content='')])
            h_end = len(os.path.commonprefix((self.tokenizer.encode(marked.partition(m)[0], add_special_tokens=False),
                                              ids[0, :-1].tolist())))
            end = h_end if active else min(l, ids.shape[1] - 1)
            h_stage = (min(h_end, end), self._header_caches, hdr.sha256())
            _, pkv, hit = self.cached_forward(ids[:, :end], chunk=ch,
                                              stages=[h_stage, *((end, self._session_caches, ck),) * (not active)])
        p_ms = (time.perf_counter() - t0) * 1000
        def forward(inp, observe, is_active):
            nonlocal pkv
            publish = lambda h: observe(h if r > l else torch.cat((torch.zeros_like(h[:, :1]), h), dim=1))
            with contextlib.ExitStack() as hooks:
                if observe is not None and inp.shape[1] > ch:
                    parts = []
                    with self._observe(self.config.probe_layer, parts.append):
                        logits, clean, _ = self.cached_forward(inp, self._cp(pkv, self.device) if delta else pkv, ch)
                    publish(torch.cat(parts, dim=1))
                    if delta is None or not is_active():
                        pkv = clean
                        return logits
                    del clean, parts
                elif observe is not None:
                    hooks.enter_context(self._observe(self.config.probe_layer, publish))
                self._down_hooks(hooks, hl, delta, is_active if gate else None)
                logits, pkv, _ = self.cached_forward(inp, pkv, ch, delta=delta)
            return logits
        def wash(generated):
            nonlocal pkv, full
            t0, full = time.perf_counter(), torch.cat((ids, ids.new_tensor([generated])), dim=1)
            _, pkv, _ = self.cached_forward(full, chunk=ch)
            _ = torch.cuda.synchronize(self.device) if self.device.type == 'cuda' else None
            return (time.perf_counter() - t0) * 1000
        res = runner.run_turn(hdr, ids[:, end:], slice(l - end, r - end) if r > l else slice(0, 1), stops, wash_fn=wash,
            step_forward_fn=forward, needs_wash=wash_on, max_new_tokens=budget, has_layer_delta=delta is not None,
            step_gate_fn=gate, decode_tokens_fn=lambda t: self.tokenizer.decode(t, skip_special_tokens=True))
        return dc.replace(res, ttft_ms=res.ttft_ms + p_ms, prompt_tokens=ids.shape[1], cache_hit_tokens=hit), pkv, full
    def forward_with_deltas(self, input_ids, layer_delta_fn, *, target_layers=None,
                            enable_grad: bool = True, resp_start: int | None = None):
        with torch.inference_mode(False), torch.set_grad_enabled(enable_grad), contextlib.ExitStack() as stack:
            _ = self._verify_frozen(), self._down_hooks(stack, target_layers, layer_delta_fn, resp_start=resp_start)
            return self.model(input_ids=input_ids, use_cache=False).logits
    @torch.inference_mode()
    def run_wash_probe(self, header, turn_input, *, step_gate_fn=None, layer_delta_fn=None, max_new_tokens=300):
        return self._generate(SessionRunner(), header, turn_input, set(), step_gate_fn, layer_delta_fn, True,
                              max_new_tokens)
