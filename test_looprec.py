"""CPU tests for the extra two arms. No dataset needed."""
from types import SimpleNamespace

import torch

from looprec_mps import build, config, ITEM_ID, ITEM_SEQ, ITEM_SEQ_LEN
from looprec_memory import paired_logits, override, single_pass_logits

torch.set_num_threads(2)


def model(arm):
    cfg, cls = config(arm, 1024, 42, 'cpu')
    return build(arm, SimpleNamespace(n_items=131,n_users=12), cfg, cls)


def toy():
    seq = torch.tensor([[130,130,3,1,7,5], [4,2,3,1,7,5], [130,130,130,130,130,9]])
    return {ITEM_SEQ: seq, ITEM_ID: torch.tensor([1,2,3]), ITEM_SEQ_LEN: (seq!=130).sum(1)}


def test_shared():
    m = model('fixed')
    assert m.trm_encoder.layer[0] is m.trm_encoder.layer[4]
    assert len(list(m.parameters())) == len(list(model('sasrec').parameters()))
    m.loss(m(toy())).backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_control():
    a, b = model('adaptive').eval(), model('memory').eval()
    b.load_state_dict(a.state_dict(), strict=True)
    for name, p in a.named_parameters():
        assert torch.equal(p, dict(b.named_parameters())[name])
    mask = toy()[ITEM_SEQ].eq(130)
    pad = mask[:,None,None,:]
    states = torch.randn(3,6,256,requires_grad=True)
    def update(m, active):
        return m.looprec_wrapper._run_active_tokens_block(states,active,pad)
    active = ~mask
    ref, kept = update(a, active), update(b, active)
    torch.testing.assert_close(ref[active],kept[active],atol=1e-5,rtol=1e-5)
    active[:,3]=False
    kept=update(b,active)
    assert torch.equal(kept[~active],states[~active])
    d=torch.autograd.grad(kept[0,4,0],states)[0]
    assert d[0,3].abs().max()>0
    assert d[0,:2].abs().max()==0 and d[0,5].abs().max()==0
    g=torch.autograd.grad(update(a,active)[0,4,0],states)[0]
    assert g[0,3].abs().max()==0


def force(h, layer_idx, active_mask):
    x = torch.ones(h.shape[:2],device=h.device)
    x[:,3]=-1.
    return torch.stack((torch.zeros_like(x),x),-1)


def test_frozen_route_and_learning():
    m=model('adaptive').eval()
    with override(m.looprec_wrapper.router,'compute_exit_logits',force):
        normal, visible, exposed, depth, counts=paired_logits(m,toy())
        assert int(counts.sum()) == int(toy()[ITEM_SEQ_LEN].sum())
        assert exposed.tolist()==[True,True,False]
        assert depth.tolist()==[3,3,3]
        assert (normal[0]-visible[0]).abs().max()>1e-6
        torch.testing.assert_close(normal[2],visible[2],atol=1e-5,rtol=1e-5)
    other=model('memory').train()
    out=other(toy())
    other.loss(out).backward()
    assert not out['looprec_output'].in_warmup
    assert any(p.grad is not None and p.grad.abs().max()>0 for p in other.looprec_wrapper.router.parameters())
    assert all(torch.isfinite(p.grad).all() for p in other.parameters() if p.grad is not None)


def test_single_pass_preserves_first_gate():
    m = model('adaptive').eval()
    w = m.looprec_wrapper
    def exit_all(h, layer_idx, active_mask):
        assert layer_idx == 0
        return torch.zeros((*h.shape[:2], 2), device=h.device)

    with override(w.router, 'compute_exit_logits', exit_all):
        base = m(toy(), stage='infer')
        assert base['looprec_output'].routing_indices.max() == 0
        gated, unit = single_pass_logits(m, toy())
        torch.testing.assert_close(base['prediction'], gated)
        assert (unit - gated).abs().max() > 1e-5
    assert w.num_recursion == 3
    with override(w.router, 'compute_exit_logits', force):
        assert m(toy(), stage='infer')['looprec_output'].routing_indices.max() == 2


def test_checkpoint_after_warmup(tmp_path):
    import numpy as np
    from train_looprec import optimizer_state, load_progress
    optimizer = torch.optim.Adam([torch.nn.Parameter(torch.ones(1))])
    optimizer.param_groups[0]['lr'] = np.float64(0.00093)
    path = tmp_path / 'last.pt'
    torch.save(optimizer.state_dict(), path)
    assert load_progress(path)['param_groups'][0]['lr'] == 0.00093
    torch.save(optimizer_state(optimizer), path)
    state = torch.load(path, map_location='cpu', weights_only=True)
    assert type(state['param_groups'][0]['lr']) is float
    assert state['param_groups'][0]['lr'] == 0.00093
