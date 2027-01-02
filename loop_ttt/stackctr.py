"""Local StackCTR control for Amazon. Use the upstream blocks and readout unchanged."""
import torch
from torch import nn

from amazon_mps import DatasetFeatureConfig, VOCAB
from src.models.loopctr import LoopCTR, LoopTransformerBlock, _RouterBalance


class StackCTR(LoopCTR):
    """One Entry, three independently parameterized blocks and one shared Exit."""

    def __init__(self, cfg, fc=None):
        m = cfg.model
        if m.loop_count != 3 or m.moe_balance_mode not in ('masked', 'paper'):
            raise ValueError('StackCTR requires L=3 and a known router loss')
        if fc is None:
            fc = DatasetFeatureConfig.from_dataset('amazon', VOCAB)
        shared_args = dict(n_heads=m.n_heads, d_ff=m.d_ff, d_attn=m.d_attn,
                           num_experts=m.num_experts, top_k=m.top_k,
                           n_streams=m.n_streams, dropout=m.dropout)
        # Preserve the initial embeddings, Entry, first block, Exit and MLP of LoopCTR.
        super().__init__(fc, embed_dim=m.embed_dim, loop_count=3, **shared_args,
                         long_seq_threshold=m.long_seq_threshold,
                         qformer_num_queries=m.qformer_num_queries,
                         qformer_n_heads=m.qformer_n_heads,
                         qformer_num_layers=m.qformer_num_layers,
                         head_hidden_dims=m.head_hidden_dims)
        self.blocks = nn.ModuleList([self.loop_block])
        del self.loop_block
        for _ in range(2):
            block = LoopTransformerBlock(d_model=m.embed_dim, **shared_args)
            block.apply(self._init_weights)
            self.blocks.append(block)

    def _run(self, batch, *, all_exits, balance_mode):
        if balance_mode not in (None, 'masked', 'paper'):
            raise ValueError('Unknown StackCTR balance mode')
        if not 0 <= self.loop_count <= len(self.blocks):
            raise ValueError('Requested depth outside the stack')
        balancing = self.training and balance_mode is not None
        outer = _RouterBalance(balance_mode) if balancing else None
        # The original objective uses one collector over the whole model.
        # Each independent router contributes its last call, including padding.
        inner = outer if balance_mode == 'paper' else (
            _RouterBalance(balance_mode) if balancing else None)
        glob, seq, masks = self.embedding(batch)
        ng = glob.size(1)

        def expand(x):
            return x.unsqueeze(-2).expand(-1, -1, self.n_streams, -1).clone()

        parts = [self.entry_block(expand(x), key_padding_mask=~valid, balance=outer)
                 for x, valid in zip(seq, masks, strict=True)]
        parts.append(self.entry_block(expand(glob), balance=outer))
        h = torch.cat(parts, dim=1)
        mask = torch.cat([*masks, glob.new_ones(glob.shape[:2], dtype=torch.bool)], dim=1)
        pad = ~mask
        attn = mask.new_zeros((h.size(1), h.size(1)))
        attn[:-ng, -ng:] = True
        logits = []
        if all_exits:
            logits.append(self._exit_and_predict(h, mask, pad, ng, balance=outer))
        for i in range(self.loop_count):
            h = self.blocks[i](h, key_padding_mask=pad, attn_mask=attn, balance=inner)
            if all_exits:
                logits.append(self._exit_and_predict(h, mask, pad, ng, balance=outer))
        if not all_exits:
            return self._exit_and_predict(h, mask, pad, ng)
        if balancing:
            if balance_mode == 'paper':
                return logits, outer.total(self)
            # Masked LoopCTR normalizes each router over all its calls. Valid token
            # counts match across the three layers, so average their contributions.
            return logits, outer.total(self) + inner.total(self) / max(1, self.loop_count)
        return logits

    def forward(self, batch, *, balance_mode=None):
        return self._run(batch, all_exits=self.training, balance_mode=balance_mode)

    @torch.no_grad()
    def predict_all_loops(self, batch):
        return self._run(batch, all_exits=True, balance_mode=None)
