"""PyTorch model: a BERT-style encoder with block attention and four typed heads."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d: int, heads: int, ff: int, eps: float):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.ln1 = nn.LayerNorm(d, eps=eps)
        self.fc = nn.Linear(d, ff)
        self.fc2 = nn.Linear(ff, d)
        self.ln2 = nn.LayerNorm(d, eps=eps)

    def forward(self, x, mask):  # mask: [B, 1, T, T] additive
        B, T, d = x.shape
        h = self.heads
        q = self.q(x).view(B, T, h, d // h).transpose(1, 2)
        k = self.k(x).view(B, T, h, d // h).transpose(1, 2)
        v = self.v(x).view(B, T, h, d // h).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).reshape(B, T, d)
        x = self.ln1(self.o(y) + x)
        return self.ln2(self.fc2(F.gelu(self.fc(x))) + x)


class Decider(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        d, dh = cfg["d"], cfg["dh_head"]
        self.word = nn.Embedding(cfg["vocab"], d)
        self.posemb = nn.Embedding(cfg["max_pos"], d)
        self.type0 = nn.Parameter(torch.zeros(d))
        self.eln = nn.LayerNorm(d, eps=cfg["ln_eps"])
        self.blocks = nn.ModuleList(Block(d, cfg["heads"], cfg["ff"], cfg["ln_eps"]) for _ in range(cfg["layers"]))
        # heads
        self.hnorm = nn.LayerNorm(d)
        self.noul = nn.Linear(d, 1)
        self.A = nn.ModuleList(nn.Linear(d, dh, bias=False) for _ in range(2))  # 0 choice, 1 score
        self.O = nn.ModuleList(nn.Linear(d, dh, bias=False) for _ in range(2))
        self.scale = nn.Parameter(torch.full((2,), math.log(4.0)))
        self.snull = nn.Linear(d, 1)
        self.sq, self.sk = nn.Linear(d, dh, bias=False), nn.Linear(d, dh, bias=False)
        self.eq, self.es, self.ek = (nn.Linear(d, dh, bias=False) for _ in range(3))

    # ---------------------------------------------------------------- encoder
    @staticmethod
    def build_mask(blk: torch.Tensor) -> torch.Tensor:
        """blk: [B, T] block ids, -1 for padding. Returns additive mask [B, 1, T, T]."""
        valid = blk >= 0
        same = blk[:, :, None] == blk[:, None, :]
        state = (blk == 0)[:, None, :]
        allowed = (same | state) & valid[:, None, :]
        allowed = allowed | torch.eye(blk.shape[1], dtype=torch.bool, device=blk.device)[None]
        m = torch.zeros(allowed.shape, dtype=torch.float32, device=blk.device)
        m.masked_fill_(~allowed, float("-inf"))
        return m[:, None]

    def hidden(self, ids, pos, blk):
        x = self.word(ids) + self.posemb(pos) + self.type0
        x = self.eln(x)
        mask = self.build_mask(blk).to(x.dtype)
        for b in self.blocks:
            x = b(x, mask)
        return self.hnorm(x)

    # ---------------------------------------------------------------- heads
    def head_noul(self, h_ans):  # [N, d] -> [N]
        return self.noul(h_ans).squeeze(-1)

    def head_options(self, sel: int, h_ans, h_opt):  # [d], [K, d] -> [K]
        qa = self.A[sel](h_ans)
        ov = self.O[sel](h_opt)
        return self.scale[sel].exp() * (ov @ qa) / math.sqrt(qa.shape[-1])

    def head_span_start(self, h_ans, h_state):  # [d], [S, d] -> [1 + S] (null first)
        dh = self.sq.out_features
        s = (self.sk(h_state) @ self.sq(h_ans)) / math.sqrt(dh)
        return torch.cat([self.snull(h_ans), s])

    def head_span_end(self, h_ans, h_state, start: int, span_max: int):  # -> [S] (masked outside window)
        dh = self.sq.out_features
        qe = self.eq(h_ans) + self.es(h_state[start])
        e = (self.ek(h_state) @ qe) / math.sqrt(dh)
        S = h_state.shape[0]
        idx = torch.arange(S, device=e.device)
        ok = (idx >= start) & (idx < start + span_max)
        return e.masked_fill(~ok, -1e4)


def from_bert(sd: dict, keep_ids: list[int], n_special: int, layers: int | None = None, ff: int | None = None,
              dh_head: int = 128) -> Decider:
    """Build a Decider from a HF BERT state dict, keeping only `keep_ids` rows of the vocab.

    New special tokens are initialised from the mean embedding plus small noise.
    `ff` < original prunes feed-forward units by weight magnitude.
    """
    W = sd["embeddings.word_embeddings.weight"]
    d = W.shape[1]
    L0 = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("encoder.layer."))
    L = layers or L0
    ff0 = sd["encoder.layer.0.intermediate.dense.weight"].shape[0]
    ff = ff or ff0
    heads = max(1, d // 32)
    cfg = {"arch": "bert", "d": d, "layers": L, "heads": heads, "ff": ff, "dh_head": dh_head,
           "vocab": len(keep_ids) + n_special, "max_pos": sd["embeddings.position_embeddings.weight"].shape[0],
           "ln_eps": 1e-12}
    m = Decider(cfg)
    with torch.no_grad():
        emb = W[keep_ids]
        mu, sdv = emb.mean(0), emb.std(0)
        m.word.weight.copy_(torch.cat([emb, mu + 0.02 * sdv * torch.randn(n_special, d)]))
        m.posemb.weight.copy_(sd["embeddings.position_embeddings.weight"])
        m.type0.copy_(sd["embeddings.token_type_embeddings.weight"][0])
        m.eln.weight.copy_(sd["embeddings.LayerNorm.weight"]); m.eln.bias.copy_(sd["embeddings.LayerNorm.bias"])
        # spread kept layers evenly if dropping layers
        src = [round(i * (L0 - 1) / max(1, L - 1)) for i in range(L)] if L < L0 else list(range(L))
        for i, j in enumerate(src):
            p, b = f"encoder.layer.{j}.", m.blocks[i]
            for a, n in (("q", "attention.self.query"), ("k", "attention.self.key"), ("v", "attention.self.value"),
                         ("o", "attention.output.dense")):
                getattr(b, a).weight.copy_(sd[p + n + ".weight"]); getattr(b, a).bias.copy_(sd[p + n + ".bias"])
            b.ln1.weight.copy_(sd[p + "attention.output.LayerNorm.weight"]); b.ln1.bias.copy_(sd[p + "attention.output.LayerNorm.bias"])
            b.ln2.weight.copy_(sd[p + "output.LayerNorm.weight"]); b.ln2.bias.copy_(sd[p + "output.LayerNorm.bias"])
            W1, b1 = sd[p + "intermediate.dense.weight"], sd[p + "intermediate.dense.bias"]
            W2, b2 = sd[p + "output.dense.weight"], sd[p + "output.dense.bias"]
            if ff < ff0:
                imp = W1.norm(dim=1) * W2.norm(dim=0)
                keep = imp.topk(ff).indices.sort().values
                W1, b1, W2 = W1[keep], b1[keep], W2[:, keep]
            b.fc.weight.copy_(W1); b.fc.bias.copy_(b1); b.fc2.weight.copy_(W2); b.fc2.bias.copy_(b2)
    return m
