"""Check tied-limit equivalence and the location of each private attention edge."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from loop_ttt import ctr18 as study
from loop_ttt import ctr18_parallel as pool
from loop_ttt.ctr18_report import measures, paired, PAIRS
from loop_ttt.role_metrics import Panel
from loop_ttt import test_stackctr
from loop_ttt.interaction_variants import read_history
from loop_ttt.uu_loop import attention

torch.set_num_threads(2)


def step(model, batch):
    model.train()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()
    z, aux = model(batch, balance_mode='masked')
    loss = torch.stack([F.binary_cross_entropy_with_logits(v, batch['labels']) for v in z]).mean()
    (loss + .01*aux).backward()
    return [v.detach() for v in z], aux.detach()


class CTR18Test(TestCase):
    def test_settings(self):
        self.assertEqual(len(study.ARMS)*len(study.SEEDS), 18)
        self.assertEqual(len(set(PAIRS)), 12)
        for arm in study.ARMS:
            _, r = study.settings(arm, 42, False, 2608764)
            self.assertEqual(r['validation_rows'], 0)
            self.assertEqual(r['task_weights'], [.25]*4)
            self.assertEqual(r['steps_per_epoch'], 1274)
            self.assertEqual(r['config']['model']['moe_balance_mode'], 'masked')
        with self.assertRaises(ValueError):
            study.settings('uu_multi', 42, False, 2539380)

    def test_tied_limit_and_depth(self):
        batch = test_stackctr.StackTest.batch()
        with patch.object(study.c.tr, 'DEVICE', 'cpu'):
            cfg, _ = study.settings('loop_multi', 42, True, 43)
            ref = study.build(cfg, 'loop_multi')
            z0, aux0 = step(ref, batch)
            for arm in study.ARMS:
                if arm in study.CONTROLS:
                    continue
                with self.subTest(arm=arm):
                    model = study.build(cfg, arm)
                    self.assertEqual(sum(p.numel() for p in model.parameters()), study.COUNTS[arm])
                    z, aux = step(model, batch)
                    torch.testing.assert_close(z, z0, atol=2e-6, rtol=1e-5)
                    torch.testing.assert_close(aux, aux0, atol=2e-6, rtol=1e-5)
                    prefix = 'loop_block.' if arm=='dual_multi' else 'loop_block.attn.'
                    for name, p in ref.named_parameters():
                        g = model.base.get_parameter(name).grad
                        if name.startswith(prefix):
                            key = name[len(prefix):]
                            private = [dict(layer.named_parameters()).get(key) for layer in model.uu]
                            if private[0] is not None:
                                self.assertEqual(len({w.data_ptr() for w in private}), 3)
                                self.assertTrue(all(w.grad is not None for w in private))
                                g = g + sum(w.grad for w in private)
                        torch.testing.assert_close(g, p.grad, rtol=1e-4, atol=3e-6, msg=name)
                    model.eval()
                    with torch.no_grad():
                        previous = torch.stack(model.predict_all_loops(batch))
                        for depth, layer in enumerate(model.uu, 1):
                            attn = layer.attn if arm == 'dual_multi' else layer
                            attn.v_expert_b2.add_(.1)
                            current = torch.stack(model.predict_all_loops(batch))
                            torch.testing.assert_close(current[:depth], previous[:depth])
                            self.assertGreater(float((current[depth]-previous[depth]).abs().max()), 1e-7)
                            previous = current
                        torch.testing.assert_close(current[-1], model(batch))

    @torch.no_grad()
    def test_edge_locations(self):
        # Slow independent reference. Explicitly form each receiver-source pair.
        with patch.object(study.c.tr, 'DEVICE', 'cpu'):
            cfg, _ = study.settings('uu_multi', 42, True, 43)
            model = study.build(cfg, 'uu_multi').eval()
        a, m = model.base.loop_block.attn, model.uu[0]
        for p in m.parameters():
            p.add_(torch.randn_like(p)*.05)
        x = torch.randn(2, 7, 64)
        pad = torch.zeros(2, 7, dtype=torch.bool)
        pad[1, 1:4] = True
        vals, idx = a.router(x).topk(a.top_k, dim=-1)
        weights = vals.softmax(-1)

        def heads(z):
            return z.reshape(2, -1, a.n_heads, a.d_head).transpose(1,2)

        s,u = slice(None,4), slice(4,None)
        for arm, su, uu in [('uu',a,m), ('su',m,a), ('read',m,m)]:
            outputs = []
            for dst, edges in [(s, [(s,a)]), (u, [(s,su), (u,uu)])]:
                keys, values, masks = [], [], []
                for src, v in edges:
                    keys.append(heads(v.w_q(x[:,dst])) @ heads(v.w_k(x[:,src])).transpose(-1,-2))
                    values.append(heads(a._apply_moe(x[:,src], idx[:,src], weights[:,src],
                        v.v_expert_w1, v.v_expert_b1, v.v_expert_w2, v.v_expert_b2)))
                    masks.append(pad[:,src])
                scores = torch.cat(keys,-1)*a.scale
                p = scores.masked_fill(torch.cat(masks,-1)[:,None,None,:], -torch.inf).softmax(-1)
                outputs.append(p @ torch.cat(values,2))
            raw = torch.cat(outputs,2).transpose(1,2).reshape_as(x)
            expected = a._apply_moe(raw, idx, weights, a.o_expert_w1, a.o_expert_b1,
                                    a.o_expert_w2, a.o_expert_b2)
            got = (attention(a,m,x,pad,3,None) if arm=='uu' else
                   read_history(a,m,x,pad,3,None,split_both=arm=='read'))
            torch.testing.assert_close(got,expected,rtol=1e-5,atol=1e-6)

    def test_pairing(self):
        panel = Panel(np.array([1,0,0,1]), np.array([5,5,7,7]))
        z = np.repeat([[1.],[0.],[1.],[3.]], 4, 1)
        a = measures(panel, z)['exit3']
        b = measures(panel,-z)['exit3']
        self.assertAlmostEqual(a[0]['pair'], np.logaddexp(0.,[-1.,-2.]).mean())
        self.assertAlmostEqual(paired(a,b)['pair'], -1.5)
        self.assertEqual(paired(a,b)['gauc'], 1.)

    def test_visible_devices_and_scheduler(self):
        devices = pool.slots(8, 8, '7,5,3,1,6,4,2,0')
        self.assertEqual(devices, list('75316420'))
        self.assertEqual(pool.slots(2, 2, 'GPU-first,GPU-second'), ['GPU-first','GPU-second'])
        self.assertEqual(pool.slots(8, 3, None), ['0','1','2'])
        for n, mask in [(1,None), (8,'0,0,2,3,4,5,6,7'), (8,'0')]:
            with self.assertRaises(ValueError):
                pool.slots(n, 8, mask)
        calls = []
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            queue = pool.schedule(root, study.SEEDS)
            self.assertEqual(len(set(queue)), 18)
            self.assertEqual(queue[:3], [(seed, 'uu_multi') for seed in study.SEEDS])
            def fake_launch(root, args, task, device, lock):
                calls.append((task, device))
                out = root/f'seed{task[0]}'/task[1]/'result.json'
                study.c.dump(out, dict(reused=False,epochs=[{},dict(scores=dict(exit3={}))]))
                return SimpleNamespace(returncode=0, poll=lambda: 0)
            with patch.object(pool, 'launch', fake_launch), patch.object(pool, 'report',
                    return_value=dict(remaining=[],metrics=144)), patch('builtins.print'):
                pool.run(root, SimpleNamespace(mode='run'), study.SEEDS, None, devices)
            self.assertEqual([task for task,gpu in calls],queue)
            self.assertEqual([gpu for task,gpu in calls],devices*2+devices[:2])
            self.assertEqual(pool.schedule(root, study.SEEDS), [])
            with study.c.exclusive(root), self.assertRaises(SystemExit):
                pool.run(root, SimpleNamespace(mode='run'), study.SEEDS, None, devices)
