"""Numerical tests with the pinned CPU blocks. No download or GPU allocation needed."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn

import train_amazon as tr
from loop_ttt import ctr12
from loop_ttt.ctr12_eval import STOPS, COLUMNS, variants, comparisons
from loop_ttt import test_stackctr

torch.set_num_threads(2)


class CTR12Test(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(len(ctr12.ARMS)*len(ctr12.SEEDS), 12)
        for arm in ctr12.ARMS:
            for seed in ctr12.SEEDS:
                cfg, record = ctr12.signature(arm, seed, False, 2608764)
                self.assertEqual(record['steps_per_epoch'], 1274)
                self.assertEqual(record['validation_rows'], 0)
                self.assertEqual(record['config']['seed'], seed)
                self.assertEqual(record['config']['training']['epochs'], 2)
                self.assertEqual(record['config']['training']['test_batch_size'], 256)
                self.assertEqual(cfg.model.moe_balance_mode, 'masked')
                self.assertEqual(record['task_weights'], [0,0,0,1] if arm.endswith('last') else [.25]*4)
        with self.assertRaises(ValueError):
            ctr12.signature('loop_multi', 42, False, 2539380)

    def test_supervision_and_accumulation(self):
        # Three rows in two microbatches, a different parameter per logit and a separate aux.
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.p = nn.Parameter(torch.zeros(5))

            def forward(self, batch, balance_mode):
                assert balance_mode == 'masked'
                return [v.expand(len(batch['labels'])) for v in self.p[:4]], self.p[-1]

        class Data:
            lengths = np.array([2,1,3])
            def batch(self, idx, device):
                return {'labels': torch.tensor([0.,1.,0.])[idx]}

        cfg, _ = ctr12.signature('loop_last', 42, False, 2608764)
        for final in (True, False):
            model = Toy()
            opt = torch.optim.SGD(model.parameters(),lr=1.)
            with patch.object(tr, 'MICRO', 2):
                tr.update(model, opt, Data(), np.arange(3), cfg, final_only=final)
            task = [0.,0.,0.,1./6.] if final else [1./24.]*4
            torch.testing.assert_close(model.p.grad, torch.tensor(task+[0.01]))

    @torch.inference_mode()
    def test_stops_against_full_forward(self):
        # Independently execute a complete model forward with updates masked after d.
        batch = test_stackctr.StackTest.batch()
        del batch['labels']
        for arm in ('loop_multi', 'stack_multi'):
            cfg, _ = ctr12.signature(arm, 42, True, 43)
            with patch.object(tr, 'DEVICE', 'cpu'):
                model = ctr12.make_model(cfg, arm).eval()
            outputs = variants(model, batch)
            self.assertEqual(tuple(outputs), COLUMNS)
            for d, expected in enumerate(model.predict_all_loops(batch)):
                torch.testing.assert_close(outputs[f'exit{d}'], expected)
            modules = list(model.blocks) if hasattr(model, 'blocks') else [model.loop_block]
            for key in STOPS:
                role, stop = key.split('@')
                position = {'user': -3, 'item': -2, 'category': -1, 'sequence': slice(None, -3)}[role]
                calls = []
                def keep(module, args, output):
                    calls.append(1)
                    if len(calls) > int(stop):
                        changed = output.clone()
                        changed[:, position] = args[0][:, position]
                        return changed
                hooks = [block.register_forward_hook(keep) for block in modules]
                try:
                    expected = model(batch)
                finally:
                    for hook in hooks:
                        hook.remove()
                self.assertEqual(len(calls), 3)
                torch.testing.assert_close(outputs[key], expected, rtol=1e-5, atol=1e-6)

    def test_contrast_sign_and_pairing(self):
        arms = {}
        for arm, offset, gain in zip(ctr12.ARMS, [8,5,1,2], [7,2,3,1], strict=True):
            arms[arm] = {}
            for k in COLUMNS:
                v = offset+(gain if k in STOPS else 0)
                arms[arm][k] = ({'auc':v},{'auc':np.array([-v,v])})
        pairs = {(t,c):(x,y) for t,c,x,y in comparisons(arms)}
        self.assertEqual(len(pairs), 60)
        x,y = pairs['user@1','interaction']
        self.assertEqual(x[0]['auc']-y[0]['auc'], (7-2)-(3-1))
        np.testing.assert_array_equal(x[1]['auc']-y[1]['auc'],[-3,3])
        x,y = pairs['exit3','interaction']
        self.assertEqual(x[0]['auc']-y[0]['auc'], (8-5)-(1-2))


if __name__ == '__main__':
    unittest.main()
