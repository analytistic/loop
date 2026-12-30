"""Read-only history control for the official L2R3 SASRec router.

The state at the exit boundary is frozen by depth. It stays differentiable as
context for later positions. This dense implementation is for accuracy ablations.
"""
from contextlib import contextmanager
from types import MethodType

import torch


def visible_history(self, hidden_states, active_mask, padding_mask_4d):
    b, length = hidden_states.shape[:2]
    mask = self._make_causal_mask(b, length, hidden_states.device, padding_mask_4d)
    h = hidden_states
    for layer in self.recursive_layers:
        updated, _ = layer(h, mask, kv_cache=None)
        # Reset after EACH layer. Otherwise an exited key in layer two would
        # contain an extra update from layer one.
        h = torch.where(active_mask.unsqueeze(-1), updated, h)
    return h


def install_memory(model):
    wrapper = model.looprec_wrapper
    wrapper._run_active_tokens_block = MethodType(visible_history, wrapper)


@contextmanager
def override(obj, name, value):
    was_local = name in vars(obj)
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        if was_local:
            setattr(obj, name, old)
        else:
            delattr(obj, name)


@torch.no_grad()
def paired_logits(model, batch):
    """Same model, exit decisions AND readout weights. Only change visibility."""
    assert not model.training
    w = model.looprec_wrapper
    router = w.router
    trace = []
    original = router.compute_exit_logits

    def capture(h, layer_idx, active_mask):
        y = original(h, layer_idx=layer_idx, active_mask=active_mask)
        trace.append((active_mask, y))
        return y

    used = []
    def replay(h, layer_idx, active_mask):
        mask, y = trace[layer_idx]
        assert torch.equal(mask, active_mask)
        used.append(layer_idx)
        return y

    with override(router, 'compute_exit_logits', capture):
        base = model(batch, stage='infer')
    with override(router, 'compute_exit_logits', replay), override(
        w, '_run_active_tokens_block', MethodType(visible_history, w)
    ):
        alt = model(batch, stage='infer')
    a, b = base['looprec_output'], alt['looprec_output']
    assert used == list(range(len(trace)))
    assert torch.equal(a.routing_indices, b.routing_indices)
    # At least one earlier position has exited before the final query.
    depths = a.routing_indices + 1
    exposed = ((depths[:, :-1] < depths[:, -1:]) & a.valid_mask[:, :-1]).any(1)
    return base['prediction'], alt['prediction'], exposed, depths[:, -1], a.depth_counts


@torch.no_grad()
def single_pass_logits(model, batch):
    """Evaluate one recursion with the learned first gate or with unit weight."""
    assert not model.training
    w = model.looprec_wrapper
    apply_exit = w._apply_exit_output

    def gated_exit(final_h, processed_h, weights, h_input, exiting):
        logits = w.router.compute_exit_logits(processed_h, layer_idx=0, active_mask=exiting)
        prob = torch.softmax(logits / w.router_temp, -1)[..., 0]
        apply_exit(final_h, processed_h, prob, h_input, exiting)

    # Upstream's R=1 path uses x + h1. Change only the multiplier of h1
    # for the gated version, including positions that would have continued.
    with override(w, 'num_recursion', 1):
        unit = model(batch, stage='infer')['prediction']
        with override(w, '_apply_exit_output', gated_exit):
            gated = model(batch, stage='infer')['prediction']
    return gated, unit
