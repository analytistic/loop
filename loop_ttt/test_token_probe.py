"""Independent dense replay, whole-group checks and panel aggregation tests."""
import unittest

import numpy as np
import torch

from amazon_mps import DatasetFeatureConfig, VOCAB, amazon_config, build_model
from loop_ttt.token_depth import Path
from loop_ttt.token_probe import exposures, intervene, paired_rows
from loop_ttt.token_probe_stats import analyze, cases, measure, remove_user_and_position, report


class ProbeTests(unittest.TestCase):
    def test_all_slots_match_slow_replay(self):
        torch.manual_seed(120)
        cfg = amazon_config()
        model = build_model('loopctr', DatasetFeatureConfig.from_dataset('amazon', VOCAB),
                            cfg.model).double().eval()
        data = dict(sparse=torch.tensor([[1,3,1],[1,4,2],[2,5,3],[2,6,4]]),
                    user_ids=torch.tensor([1,1,2,2]),
                    seq_values_0=torch.arange(1,17).reshape(2,2,4).repeat_interleave(2,0),
                    seq_lengths_0=torch.full((4,2),4,dtype=torch.long))
        with torch.inference_mode():
            for depth in (2,3):
                model.loop_count = depth
                full, grid = intervene(model,data,137)
                torch.testing.assert_close(full,model(data),rtol=0,atol=0)
                self.assertEqual(grid.shape,(4,11,depth-1))
                for d in range(1,depth):
                    for col in range(11):
                        slot = [col] if col<9 else (list(range(6)) if col==9 else [6,7,8])
                        calls = []
                        def restore(module, args, out):
                            calls.append(1)
                            if len(calls)>d:
                                out = out.clone()
                                out[:,slot] = args[0][:,slot]
                            return out
                        hook = model.loop_block.register_forward_hook(restore)
                        try:
                            expected = model(data)
                        finally:
                            hook.remove()
                        torch.testing.assert_close(grid[:,col,d-1],expected,rtol=1e-10,atol=1e-10)
        # End-to-end comparison to the sparse trained execution paths.
        with torch.inference_mode():
            for d in (1,2):
                for index, path in [(-2,Path(d,3)),(-1,Path(3,d))]:
                    torch.testing.assert_close(grid[:,index,d-1],path.forward(model,data),
                                               rtol=1e-10,atol=1e-10)

    def test_fit_counts_and_unsorted_pairs(self):
        class Data:
            x = np.array([[2,4,1,0,2],[1,1,2,1,1],[1,3,1,0,1],[2,2,1,1,2]])
            h = np.repeat(np.array([[1,2],[2,0],[2,0],[1,2]])[:,None,:],2,axis=1)
            lengths = x[:,4]
        freq = exposures(Data,np.array([1,2]),5)
        np.testing.assert_array_equal(freq,[[0,0,2,0,0],[0,1,0,0,0],[0,0,0,1,0]])
        pairs = paired_rows(Data)
        np.testing.assert_array_equal(pairs,[[1,2],[3,0]])
        ref = np.array([[2.,1.],[0.,1.]])
        base = np.array([0,8,17])
        # Only change the first user's global Item slot.
        z = np.repeat(ref,np.diff(base),axis=0)[:,None,:]
        z[4,0]=[0.,1.]
        out = analyze(Data,pairs,base,ref,z,freq)
        t = out['transitions']['1->2']
        self.assertEqual(t['roles']['Item']['gain']['gauc'],0.5)
        self.assertEqual(t['roles']['Category']['gain']['gauc'],0.)
        self.assertEqual(t['history']['flips'],0)
        self.assertIn('22_e2',report(dict(seed=42,users=2,checkpoints={'22_e2':out})))

    def test_controls_and_ties(self):
        uid = np.repeat(np.arange(3),[2,2,3])
        pos = np.array([0,1,0,1,0,1,2])
        lengths = np.array([2,2,3])
        v = remove_user_and_position(np.arange(7.)**2,uid,pos,lengths)
        np.testing.assert_allclose(v,[1.,-1.,-1.,1.,0.,0.,0.],atol=1e-10)
        a=np.array([[1.,0.],[0.,0.],[1.,2.]])
        b=np.array([[0.,1.],[1.,0.],[1.,2.]])
        self.assertEqual(cases([a,b]),{'20':1,'12':1,'00':1})
        self.assertAlmostEqual(measure(a,b)['pair_gain'],1/6)


if __name__=='__main__':
    unittest.main()
