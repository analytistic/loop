"""Fast CPU checks for probe design and matched user-level analysis. No dataset required."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from readout_probe import (extract, fast_auc, heads, model_for, peers, placements)
from readout_controls import blocks

class TinyBatch:
    """Right padding and unequal history lengths exercise the real embedding mask."""
    def __init__(self):
        self.lengths=np.array([1,4,2,5,2,3,11,7,2])
    def batch(self,ids,device):
        lengths=torch.tensor(self.lengths[ids],device=device)
        tokens=torch.arange(int(lengths.max()),device=device)
        values=(tokens[None,:]+1)*(tokens[None,:]<lengths[:,None])
        sparse=torch.tensor(np.column_stack([ids+1,ids+11,ids+22]),device=device)
        return dict(sparse=sparse,user_ids=sparse[:,0],seq_values_0=torch.stack([values,values],1),
                    seq_lengths_0=lengths[:,None].repeat(1,2),labels=torch.zeros(len(ids),device=device))

class ProbeTests(unittest.TestCase):
    def test_placements_across_shuffled_users(self):
        # Paired AUC influence values average to twice AUC. Handles ties.
        u=np.array([4,5,6,4,6,5])
        y=np.array([1,0,1,0,0,1])
        ix=np.flatnonzero(y)
        other=peers({'users':u})[ix]
        for values in [[0,0,1,0,1,1],[1,1,1,1,1,1],[4,2,3,0,1,7]]:
            z=np.array(values)
            self.assertAlmostEqual(placements(z,ix,other).mean()/2,fast_auc(y,z))
    def test_same_initialization_and_readout(self):
        torch.set_num_threads(2)
        data=TinyBatch()
        ids=np.arange(len(data.lengths))
        initial=[]
        for L in [0,3]:
            model=model_for(42,L,'cpu')
            a=extract(model,data,ids,'cpu',5,True)
            initial.append(a)
            self.assertEqual(model.loop_count,L)
            e,b=blocks(model,data,ids,'cpu',5)
            self.assertEqual(b.shape,(len(ids),L+1,257))
            np.testing.assert_allclose(a,np.column_stack([b[:,0,0],e,b[:,0,1:]]),atol=1e-6)
            x=heads(a)
            self.assertEqual(x['last64'].shape[1],64)
            self.assertEqual(x['all449'].shape[1],449)
            np.testing.assert_array_equal(x['all448'],np.column_stack([x['entry256'],x['exit192']]))
        np.testing.assert_array_equal(initial[0],initial[1])
    def test_dispatch(self):
        import readout_grid as grid
        with patch('torch.cuda.device_count',return_value=2),patch.dict('os.environ',CUDA_VISIBLE_DEVICES='4,7'):
            for mode,number in [('first',2),('all',8)]:
                done=set()
                def mark(s,L,g,smoke):
                    self.assertIn(g,['4','7'])
                    self.assertFalse(smoke)
                    self.assertNotIn((s,L),done)
                    done.add((s,L))
                with patch.object(grid,'job',side_effect=mark), patch.object(grid,'summarize',return_value=done):
                    grid.main(mode)
                self.assertEqual(len(done),number)
                self.assertIn((42,0),done)
                self.assertIn((42,3),done)

if __name__=='__main__':unittest.main()
