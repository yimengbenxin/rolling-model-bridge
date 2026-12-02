"""Local BAAI/bge-m3 encoder for the dual-view slot protocol."""

from pathlib import Path
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F

from slot.units import (
    BGE_ANCHOR_TEXTS, NEURAL_WEIGHTS, _delimit_zh_ordinals, _extract_root_predicate,
    _is_non_punct_piece, _is_numeral_piece, _neural_view, _strip_subject_from_claim,
)

BGE_MODEL_NAME = 'BAAI/bge-m3'
NeuralSlotPack = NamedTuple('NeuralSlotPack', [('dense_full', torch.Tensor), ('tok_full', torch.Tensor), ('mask_full', torch.Tensor), ('sp_idx_full', torch.Tensor), ('sp_val_full', torch.Tensor), ('tok_focal', torch.Tensor), ('mask_focal', torch.Tensor), ('sp_idx_focal', torch.Tensor), ('sp_val_focal', torch.Tensor), ('anc_mu', torch.Tensor)])
QuerySlotPack = NamedTuple('QuerySlotPack', [('dense', torch.Tensor), ('tok', torch.Tensor), ('mask', torch.Tensor), ('sp_idx', torch.Tensor), ('sp_val', torch.Tensor), ('salience', torch.Tensor), ('lang_zh_ratio', float)])


def _ngrams(ids, vals, scale_bg, scale_tg):
    bg_i = (1_000_000 + ids[:-1] * 300_000 + ids[1:]) if ids.numel() >= 2 else ids[:0]
    bg_w = scale_bg * (vals[:-1] * vals[1:]).clamp_min(0).sqrt() if ids.numel() >= 2 else vals[:0]
    tg_i = (100_000_000_000 + (ids[:-2] * 300_000 + ids[1:-1]) * 300_000 + ids[2:]) if ids.numel() >= 3 else ids[:0]
    tg_w = scale_tg * (vals[:-2] * vals[1:-1] * vals[2:]).clamp_min(0).pow(1.0 / 3.0) if ids.numel() >= 3 else vals[:0]
    return bg_i, bg_w, tg_i, tg_w


def load_bge_encoder(model_name=BGE_MODEL_NAME, *, local_files_only=False):
    from transformers import AutoModel, AutoTokenizer
    return (AutoModel.from_pretrained(model_name, local_files_only=local_files_only).eval(),
            AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only))


class BgeSlotBackend:
    def __init__(self, model_dir, device='cpu', max_tokens=96, anchor_texts=BGE_ANCHOR_TEXTS, *, encoder_fn=None):
        self.backend_dir = str(model_dir) if model_dir else ''
        self.device = torch.device(device)
        self.max_tokens = int(max_tokens)
        self.anchor_texts = tuple(anchor_texts)
        if self.max_tokens < 1 or len(self.anchor_texts) < 2 or len(self.anchor_texts) % 2:
            raise ValueError('需要正数 max_tokens 和等量中英文锚点')
        self._encode = encoder_fn if encoder_fn is not None else self._forward
        self._anchors = self._anchor_queries = None
        if encoder_fn is None:
            directory = Path(self.backend_dir)
            files = ('config.json', 'colbert_linear.pt', 'sparse_linear.pt')
            missing = [name for name in files if not (directory / name).is_file()]
            if missing:
                raise ValueError(f'BGE 目录 {directory} 缺少 {missing}')
            self.model, self.tokenizer = load_bge_encoder(str(directory.resolve()), local_files_only=True)
            self.model.to(self.device)
            dim = self.model.config.hidden_size
            self.colbert, self.sparse = nn.Linear(dim, dim, device=self.device), nn.Linear(dim, 1, device=self.device)
            for layer, name in zip((self.colbert, self.sparse), files[1:], strict=True):
                layer.load_state_dict(torch.load(directory / name, map_location='cpu', weights_only=True))

    def _forward(self, texts):
        enc = self.tokenizer([_delimit_zh_ordinals(t) for t in texts], padding=True,
                             truncation=True, max_length=512, return_tensors='pt')
        ids, attention = (enc[k].to(self.device) for k in ('input_ids', 'attention_mask'))
        h = self.model(input_ids=ids, attention_mask=attention).last_hidden_state.float()
        dense = F.normalize(h[:, 0], dim=-1, eps=1e-6)
        col = F.normalize(self.colbert(h[:, 1:]), dim=-1, eps=1e-6)
        lex = F.relu(self.sparse(h)).squeeze(-1)[:, 1:]
        ids, mask = ids[:, 1:], attention[:, 1:].bool()
        for name in ('cls_token_id', 'eos_token_id', 'pad_token_id', 'unk_token_id'):
            tid = getattr(self.tokenizer, name)
            if tid is not None:
                mask &= ids != tid
        return dense, col, mask, ids, lex

    def _views(self, texts, *, query=False):
        batches = [self._encode(texts[i:i + 32]) for i in range(0, len(texts), 32)]
        dense, rows = torch.cat([b[0] for b in batches]), []
        for _, toks, masks, token_ids, lex in batches:
            for tok, mask, ids, val in zip(toks, masks, token_ids, lex, strict=True):
                m_pos = mask.nonzero().flatten()
                positions = m_pos
                if positions.numel() > self.max_tokens:
                    hk = min(32, self.max_tokens // 2)
                    tail = positions[hk:]
                    positions = torch.cat((positions[:hk], tail[val[tail].argsort(descending=True, stable=True)[:self.max_tokens - hk]])).sort().values
                a_ids, a_vals = ids[m_pos].long(), val[m_pos]
                bg_a, bw_a, tg_a, tw_a = _ngrams(a_ids, a_vals, 0.85, 1.10)
                unique, inverse = torch.cat((a_ids, bg_a, tg_a)).unique(sorted=True, return_inverse=True)
                sparse = val.new_zeros(unique.shape).scatter_reduce_(0, inverse, torch.cat((a_vals, bw_a, tw_a)), reduce='amax')
                k_ids, k_vals = ids[positions].long(), val[positions]
                k_len = k_ids.numel()
                if query and k_len:
                    hits = k_ids[:, None] == unique
                    uni_w = ((hits & (hits.long().cumsum(dim=0) == 1)) * sparse).sum(dim=-1)
                    bg_i, bg_w, tg_i, tg_w = _ngrams(k_ids, k_vals, 0.65, 0.90)
                    p1_i, p1_w = k_ids.new_full((1,), -1), val.new_zeros(1)
                    ql_i, ql_w = (torch.cat((p1_i, bg_i)), torch.cat((p1_w, bg_w))) if k_len >= 2 else (p1_i.expand(k_len), p1_w.expand(k_len))
                    qr_i, qr_w = (torch.cat((bg_i, p1_i)), torch.cat((bg_w, p1_w))) if k_len >= 2 else (p1_i.expand(k_len), p1_w.expand(k_len))
                    qt_i, qt_w = (torch.cat((p1_i, tg_i, p1_i)), torch.cat((p1_w, tg_w, p1_w))) if k_len >= 3 else (p1_i.expand(k_len), p1_w.expand(k_len))
                    nmark = torch.tensor([-2 if (hasattr(self, 'tokenizer') and _is_numeral_piece(self.tokenizer.decode([int(t)]))) else -1 for t in k_ids.tolist()], dtype=torch.long, device=k_ids.device)
                    placed = torch.cat((k_ids, ql_i, qr_i, qt_i, nmark))
                    rest = ~((placed[:, None] == unique) & (placed[:, None] >= 0)).any(dim=0)
                    unique, sparse = torch.cat((placed, unique[rest])), torch.cat((uni_w, ql_w, qr_w, qt_w, val.new_zeros(k_len), sparse[rest]))
                if not unique.numel() and not query:
                    unique, sparse = ids.new_full((1,), -1), val.new_zeros(1)
                rows.append((tok[positions], unique, sparse, val[positions]))
        tok, idx, vals, lex = (nn.utils.rnn.pad_sequence(items, batch_first=True, padding_value=pad)
                               for items, pad in zip(zip(*rows, strict=True), (0, -1, 0, 0), strict=True))
        if not tok.shape[1] and not query:
            tok = tok.new_zeros((len(rows), 1, tok.shape[-1]))
        mask = torch.arange(tok.shape[1], device=tok.device) < torch.tensor([r[0].shape[0] for r in rows], device=tok.device)[:, None]
        return dense, tok, mask, idx, vals, lex

    def _query_pack(self, row, text):
        dense, tok, mask, ids, vals, lex = row
        if not mask.any():
            raise ValueError('问题文本分词为空')
        zh = sum('\u4e00' <= c <= '\u9fff' for c in text) / max(1, len(text))
        a_tok, a_mask = self._anchors[1:3]
        section = slice(len(self.anchor_texts) // 2) if zh > 0 else slice(len(self.anchor_texts) // 2, None)
        floor = (tok @ a_tok[section].transpose(1, 2)).masked_fill(~a_mask[section, None, :], -1.0).amax(dim=-1).quantile(0.75, dim=0)
        content = mask.clone()
        if hasattr(self, 'tokenizer'):
            content &= torch.tensor([bool(m) and _is_non_punct_piece(self.tokenizer.decode([int(t)]))
                                     for m, t in zip(mask.tolist(), ids[:len(tok)].tolist(), strict=True)], device=mask.device)
        p = (lex * (1 - floor).clamp(0, 1).square()).masked_fill(~content, 0)
        p = p.masked_fill(p < 0.15 / int(mask.sum()), 0)
        p = p if p.any() else mask.float()
        return QuerySlotPack(dense, tok, mask, ids, vals, p / p.sum(), zh)

    @torch.no_grad()
    def encode_units(self, base_model, tokenizer, unit_metas):
        if not unit_metas:
            raise ValueError('unit_metas 不能为空')
        full, focal, u_zh = [], [], []
        for u in unit_metas:
            pop, prov = (str(u.get(k) or '').strip() for k in ('population', 'context_provenance'))
            attr, claim, root = str(u['conflict_key'][1] or ''), u['claim_text'], _extract_root_predicate(u)
            sc = '；'.join([v for k, _ in sorted(u['scopes'].items(), key=lambda kv: -kv[1])
                            if (v := k.split(':', 1)[-1].strip()) and not v.startswith('未限定') and v.lower() not in ('unspecified', 'none')
                            and v not in claim and v not in prov and v not in pop][:6])
            ft = ' | '.join(filter(None, (claim, prov if prov not in claim else '', pop if pop not in claim else '', sc, root if root not in claim else '', attr if attr not in claim and attr not in root else '')))
            ca, cc, cr = (_strip_subject_from_claim(x, pop, prov) for x in (attr, claim, root))
            full.append(ft)
            focal.append(' | '.join(filter(None, (ca if ca not in cc else '', cc, cr if cr not in cc else ''))) or cc or claim)
            u_zh.append(any('\u4e00' <= ch <= '\u9fff' for ch in claim))
        dense, tok, mask, idx, vals, _ = self._views(full)
        _, ftok, fmask, fidx, fvals, _ = self._views(focal)
        if self._anchors is None:
            self._anchors = self._views(self.anchor_texts, query=True)
        if self._anchor_queries is None:
            qs = [self._query_pack(row, text) for row, text in zip(zip(*self._anchors, strict=True), self.anchor_texts, strict=True)]
            self._anchor_queries = QuerySlotPack(*(torch.stack(items) for items in zip(*(q[:-1] for q in qs))), 0.)
        aq, (wd, ws, wm), half = self._anchor_queries, NEURAL_WEIGHTS, len(self.anchor_texts) // 2
        means = []
        for uz, d, t, m, si, sv in zip(u_zh, dense, tok, mask, idx, vals, strict=True):
            mu_pair = []
            for slc, qz in ((slice(half), True), (slice(half, None), False)):
                sq = QuerySlotPack(*(x[slc] for x in aq[:-1]), 0.)
                sp, cov = _neural_view(sq, t, m, si, sv, False, uz == qz)
                mu_pair.append((wd * (sq.dense @ d) + ws * sp + wm * (sq.salience * cov).sum(-1)).mean())
            means.append(torch.stack(mu_pair))
        return NeuralSlotPack(dense, tok, mask, idx, vals, ftok, fmask, fidx, fvals, torch.stack(means))

    @torch.no_grad()
    def encode_query(self, base_model, tokenizer, question_text):
        if not isinstance(question_text, str):
            if tokenizer is None:
                raise ValueError('神经路由需要 tokenizer 解码查询')
            question_text = tokenizer.decode(question_text, skip_special_tokens=True)
        if self._anchors is None:
            self._anchors = self._views(self.anchor_texts, query=True)
        return self._query_pack(tuple(t[0] for t in self._views([question_text], query=True)), question_text)
