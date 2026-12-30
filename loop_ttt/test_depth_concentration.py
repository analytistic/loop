import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from loop_ttt.depth_concentration import analyze, describe, from_shards, info, votes


class DepthTests(unittest.TestCase):
    def test_ties_and_labels(self):
        z = np.array([[[1.,3.,2.],[1.,3.,2.]],[[0.,0.,0.],[0.,0.,0.]]])
        r = describe(z)
        np.testing.assert_allclose(r['positive'],[1/6,2/3,1/6])
        np.testing.assert_allclose(r['negative'],[2/3,1/6,1/6])
        np.testing.assert_allclose(r['bce_oracle_share'],r['label_swap_expectation'])
        self.assertEqual(r['pairs_no_change'],1.)
        self.assertEqual(r['auc'],[.5]*3)
        self.assertEqual(r['gap_sensitivity']['0.001']['coverage'],.5)
        self.assertAlmostEqual(info([[1.,0.,0.],[0.,0.,1.]])['mi_bits'],1.)
        self.assertEqual(info([[1.,0.,0.],[1.,0.,0.]])['mi_bits'],0.)
        permuted = z.copy()
        permuted[1,1,2] = -3.
        expected=(votes(permuted).mean((0,1))+votes(-permuted).mean((0,1)))/2
        np.testing.assert_allclose(describe(permuted)['label_swap_expectation'],expected)

    def test_shards(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            rows=np.arange(6).reshape(3,2)
            meta=dict(depth=3,split='test',users=3,rows_sha256=hashlib.sha256(rows.tobytes()).hexdigest())
            (p/'identity.json').write_text(json.dumps(meta))
            for i,width in enumerate((8,10,12)):
                arr=np.empty((1,2,width,2))
                for j in range(width):
                    arr[:,:,j,:]=[width-j,2*(width-j)]
                np.savez(p/f'part_{i:06d}.npz',rows=rows[i:i+1],full=np.array([[1.,-1.]]),stopped=arr)
            z,meta=from_shards(p)
            np.testing.assert_array_equal(z[1,0,:,0],[5,4,3,2])
            np.testing.assert_array_equal(z[0,1,:,1],[10,8,6,4])
            self.assertEqual(analyze(z,meta)['roles']['User']['auc'][2],1.)
            (p/'part_000000.npz').unlink()
            with self.assertRaises(ValueError):
                from_shards(p)
