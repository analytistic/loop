"""LoopCTR with depth-specific Q, K and V experts only for global-to-global edges."""
from copy import deepcopy

import torch
from torch import nn
import torch.nn.functional as F

from src.models.loopctr import _RouterBalance


class PrivateQKV(nn.Module):
    """Clone the native projections without consuming random numbers."""

    def __init__(self, attn):
        super().__init__()
        self.w_q = deepcopy(attn.w_q)
        self.w_k = deepcopy(attn.w_k)
        for name in ('v_expert_w1', 'v_expert_b1', 'v_expert_w2', 'v_expert_b2'):
            setattr(self, name, nn.Parameter(getattr(attn, name).detach().clone()))


def attention(a, private, x, pad, ng, balance):
    b, length, d = x.shape
    n = length - ng
    s, u = x[:, :n], x[:, n:]

    # One decision per token, shared between V and O as in upstream LoopCTR.
    router = a.router(x)
    vals, idx = router.topk(a.top_k, dim=-1)
    weights = vals.softmax(-1)
    if balance is not None:
        balance.add(a.router, router, idx, pad)

    def heads(z):
        return z.reshape(b, -1, a.n_heads, a.d_head).transpose(1, 2)

    def value(m, sl):
        return a._apply_moe(x[:, sl], idx[:, sl], weights[:, sl],
                            m.v_expert_w1, m.v_expert_b1, m.v_expert_w2, m.v_expert_b2)

    # Receivers [S,U] use tied projections to read S. Only U can read U.
    from_s = heads(a.w_q(x)) @ heads(a.w_k(s)).transpose(-2, -1)
    from_u = heads(private.w_q(u)) @ heads(private.w_k(u)).transpose(-2, -1)
    from_u = F.pad(from_u, (0, 0, n, 0), value=-torch.inf)
    scores = torch.cat((from_s, from_u), dim=-1) * a.scale
    scores = scores.masked_fill(pad[:, None, None, :], -torch.inf)
    probs = a.attn_dropout(scores.softmax(-1).nan_to_num(0.0))
    v = torch.cat((value(a, slice(None, n)), value(private, slice(n, None))), dim=1)
    out = (probs @ heads(v)).transpose(1, 2).reshape(b, length, d)
    return a._apply_moe(out, idx, weights, a.o_expert_w1, a.o_expert_b1,
                        a.o_expert_w2, a.o_expert_b2)


class UULoop(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.loop_count = base.loop_count
        self.uu = nn.ModuleList(PrivateQKV(base.loop_block.attn) for _ in range(self.loop_count))

    @property
    def embedding(self):
        # Used by Trainer._build_param_groups for embedding weight decay.
        return self.base.embedding

    def _step(self, h, pad, ng, private, balance):
        block = self.base.loop_block
        x, res, post = block.hc_attn.width_connection(h)
        z = attention(block.attn, private, x, pad, ng, balance)
        h = block.hc_attn.depth_connection(block.dropout(z), res, post)
        x, res, post = block.hc_ffn.width_connection(h)
        z = block.ffn_moe(x, padding_mask=pad, balance=balance)
        return block.hc_ffn.depth_connection(block.dropout(z), res, post)

    def _run(self, batch, all_exits, balance_mode):
        base = self.base
        balance = _RouterBalance(balance_mode) if self.training and balance_mode else None
        glob, seq, masks = self.embedding(batch)
        ng = glob.size(1)

        def expand(t):
            return t.unsqueeze(-2).expand(-1, -1, base.n_streams, -1).clone()

        parts = [base.entry_block(expand(s), key_padding_mask=~m, balance=balance)
                 for s, m in zip(seq, masks, strict=True)]
        parts.append(base.entry_block(expand(glob), balance=balance))
        h = torch.cat(parts, dim=1)
        mask = torch.cat([*masks, glob.new_ones(glob.shape[:2], dtype=torch.bool)], dim=1)
        pad = ~mask
        outputs = []
        for depth in range(self.loop_count + 1):
            if depth:
                h = self._step(h, pad, ng, self.uu[depth - 1], balance)
            if all_exits or depth == self.loop_count:
                outputs.append(base._exit_and_predict(h, mask, pad, ng, balance=balance))
        if balance is not None:
            return outputs, balance.total(self)
        return outputs if all_exits else outputs[-1]

    def forward(self, batch, *, balance_mode=None):
        return self._run(batch, self.training, balance_mode)

    @torch.no_grad()
    def predict_all_loops(self, batch):
        return self._run(batch, True, None)
