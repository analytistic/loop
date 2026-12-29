"""Train and serve the same Amazon LoopCTR path at fixed (sequence, global) depths."""
from dataclasses import dataclass

import torch

import train_amazon as native  # sets up the upstream LoopCTR package path
from src.models.loopctr import _RouterBalance


def _kv(att, x, pad, balance):
    scores = att.router(x)
    top, index = scores.topk(att.top_k, dim=-1)
    if balance is not None:
        balance.add(att.router, scores, index, pad)
    weights = top.softmax(-1)
    v = att._apply_moe(x, index, weights, att.v_expert_w1, att.v_expert_b1,
                       att.v_expert_w2, att.v_expert_b2)
    return att.w_k(x), v, index, weights


def _global_tail(block, h, g, pad, steps, balance):
    """Only G is active. Compute H's K/V once, retaining its entire gradient graph."""
    att = block.attn
    n = g.size(1)
    hx = block.hc_attn.width_connection(h)[0]
    kh, vh, _, _ = _kv(att, hx, pad[:, :-n], balance)

    def heads(x):
        return x.reshape(x.size(0), x.size(1), att.n_heads, att.d_head).transpose(1, 2)

    for _ in range(steps):
        x, residual, post = block.hc_attn.width_connection(g)
        k, v, index, weights = _kv(att, x, pad[:, -n:], balance)
        scores = (heads(att.w_q(x)) @ heads(torch.cat((kh, k), 1)).transpose(-2, -1)) * att.scale
        p = scores.masked_fill(pad[:, None, None, :], -torch.inf).softmax(-1)
        out = (att.attn_dropout(p) @ heads(torch.cat((vh, v), 1))).transpose(1, 2).reshape_as(x)
        out = att._apply_moe(out, index, weights, att.o_expert_w1, att.o_expert_b1,
                             att.o_expert_w2, att.o_expert_b2)
        g = block.hc_attn.depth_connection(block.dropout(out), residual, post)
        x, residual, post = block.hc_ffn.width_connection(g)
        out = block.ffn_moe(x, padding_mask=pad[:, -n:], balance=balance)
        g = block.hc_ffn.depth_connection(block.dropout(out), residual, post)
    return g


@dataclass(frozen=True)
class Path:
    sequence: int
    global_depth: int

    def __post_init__(self):
        if not (1 <= self.sequence <= 3 and 1 <= self.global_depth <= 3):
            raise ValueError('Expected depths in 1..3')

    def forward(self, model, batch, balance_mode=None):
        """Compatible with native.update's forward callback, with exactly one exit."""
        if balance_mode not in (None, 'masked'):
            raise ValueError('Use corrected masked MoE balancing')
        if model.loop_count != max(self.sequence, self.global_depth):
            raise ValueError('Model and path disagree about the unroll length')
        balance = _RouterBalance('masked') if model.training and balance_mode else None
        glob, seq, masks = model.embedding(batch)
        n = glob.size(1)

        def expand(x):
            return x.unsqueeze(-2).expand(-1, -1, model.n_streams, -1).clone()

        parts = [model.entry_block(expand(x), key_padding_mask=~valid, balance=balance)
                 for x, valid in zip(seq, masks, strict=True)]
        parts.append(model.entry_block(expand(glob), balance=balance))
        state = torch.cat(parts, 1)
        mask = torch.cat([*masks, glob.new_ones(glob.shape[:2], dtype=torch.bool)], 1)
        pad = ~mask
        structural = mask.new_zeros((mask.size(1), mask.size(1)))
        structural[:-n, -n:] = True
        block = model.loop_block
        for _ in range(min(self.sequence, self.global_depth)):
            state = block(state, key_padding_mask=pad, attn_mask=structural, balance=balance)
        if self.sequence != self.global_depth:
            h, g = state[:, :-n], state[:, -n:]
            if self.sequence > self.global_depth:
                for _ in range(self.sequence - self.global_depth):
                    h = block(h, key_padding_mask=pad[:, :-n], balance=balance)
            else:
                g = _global_tail(block, h, g, pad, self.global_depth - self.sequence, balance)
            state = torch.cat((h, g), 1)
        z = model._exit_and_predict(state, mask, pad, n, balance=balance)
        return ([z], balance.total(model)) if balance is not None else z
