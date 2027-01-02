"""Matched controls for the U→U attention experiment. Letters run from source to receiver."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from loop_ttt.uu_loop import UULoop


def read_history(a, private, x, pad, ng, balance, *, split_both):
    """U reads S with private QKV. Its U keys use either private or shared QKV."""
    b, length, d = x.shape
    n = length - ng
    s, u = x[:, :n], x[:, n:]
    router = a.router(x)
    vals, idx = router.topk(a.top_k, dim=-1)
    weights = vals.softmax(-1)
    if balance is not None:
        balance.add(a.router, router, idx, pad)

    def heads(z):
        return z.reshape(b, -1, a.n_heads, a.d_head).transpose(1, 2)

    def value(m, sl):
        return heads(a._apply_moe(x[:, sl], idx[:, sl], weights[:, sl],
                                  m.v_expert_w1, m.v_expert_b1, m.v_expert_w2, m.v_expert_b2))

    uu = private if split_both else a
    ss = heads(a.w_q(s)) @ heads(a.w_k(s)).transpose(-2, -1)
    q = heads(private.w_q(u))
    su = q @ heads(private.w_k(s)).transpose(-2, -1)
    qu = q if split_both else heads(a.w_q(u))
    uu_scores = qu @ heads(uu.w_k(u)).transpose(-2, -1)
    scores = torch.cat((F.pad(ss, (0, ng), value=-torch.inf),
                        torch.cat((su, uu_scores), dim=-1)), dim=-2)
    scores = (scores*a.scale).masked_fill(pad[:, None, None, :], -torch.inf)
    p = a.attn_dropout(scores.softmax(-1).nan_to_num(0.0))
    vs = value(a, slice(None, n))
    vu = torch.cat((value(private, slice(None, n)), value(uu, slice(n, None))), dim=-2)
    out = torch.cat((p[:, :, :n, :n] @ vs, p[:, :, n:] @ vu), dim=-2)
    out = out.transpose(1, 2).reshape(b, length, d)
    return a._apply_moe(out, idx, weights, a.o_expert_w1, a.o_expert_b1,
                        a.o_expert_w2, a.o_expert_b2)


class PrivateRead(UULoop):
    def __init__(self, base, *, split_both):
        super().__init__(base)
        self.split_both = split_both

    def _step(self, h, pad, ng, private, balance):
        block = self.base.loop_block
        x, res, post = block.hc_attn.width_connection(h)
        z = read_history(block.attn, private, x, pad, ng, balance, split_both=self.split_both)
        h = block.hc_attn.depth_connection(block.dropout(z), res, post)
        x, res, post = block.hc_ffn.width_connection(h)
        z = block.ffn_moe(x, padding_mask=pad, balance=balance)
        return block.hc_ffn.depth_connection(block.dropout(z), res, post)


class _Receivers:
    """Keep one auxiliary observation per output token, even when history is read twice."""
    def __init__(self):
        self.calls = []

    def add(self, router, logits, indices, padding_mask):
        self.calls.append((router, logits, indices))

    def merge(self, balance, pad, ng):
        # Shared attention/FFN on S, then private attention/FFN on [S,U].
        if len(self.calls) != 4:
            raise RuntimeError('Unexpected number of middle block router calls')
        for (key, ls, ids), (_, lu, idu) in zip(self.calls[:2], self.calls[2:], strict=True):
            balance.add(key, torch.cat((ls, lu[:, -ng:]), 1),
                        torch.cat((ids, idu[:, -ng:]), 1), pad)


class DualBlock(UULoop):
    """S uses a tied whole block, U takes a private whole-block output at each depth."""
    def __init__(self, base):
        nn.Module.__init__(self)
        self.base = base
        self.loop_count = base.loop_count
        self.uu = nn.ModuleList(deepcopy(base.loop_block) for _ in range(self.loop_count))

    def _step(self, h, pad, ng, private, balance):
        collect = _Receivers() if balance is not None else None
        # Both calls read the same state. The private S output is discarded and cannot
        # feed the next block. No candidate information is written to the S state.
        s = self.base.loop_block(h[:, :-ng], key_padding_mask=pad[:, :-ng], balance=collect)
        structure = pad.new_zeros((h.size(1), h.size(1)))
        structure[:-ng, -ng:] = True
        u = private(h, key_padding_mask=pad, attn_mask=structure, balance=collect)[:, -ng:]
        if balance is not None:
            collect.merge(balance, pad, ng)
        return torch.cat((s, u), 1)
