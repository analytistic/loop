"""Small CPU tests which require no downloaded data. Run as python -m unittest loop_ttt.test_study."""
import unittest
import numpy as np
from loop_ttt.stop import rollout
from loop_ttt.mixture import adapt_weights
from loop_ttt.inner import fit_fast
from pair_ceiling import validate_counts

class StudyTests(unittest.TestCase):
    def test_exit_prefix_only(self):
        rng=np.random.default_rng(91)
        z=rng.normal(size=(4096,4))
        pred=rng.normal(size=(len(z),3))
        ref=rng.normal(size=len(z))
        d=rollout(z,ref,pred,'sign',.55)
        self.assertEqual(set(d),set(range(4)))
        for t in range(3):
            v=z.copy()
            v[d<=t,t+1:]=np.nan
            np.testing.assert_equal(d,rollout(v,ref,pred,'sign',.55))

    def test_em_steps(self):
        rng=np.random.default_rng(172)
        ratio=np.exp(rng.normal(size=(80,9,5)))
        valid=rng.random((80,9))>.35
        prior=np.array([.2,.15,.2,.2,.25])
        out=adapt_weights(ratio,valid,prior)
        altered=ratio.copy()
        altered[~valid]=1000.
        masked=adapt_weights(altered,valid,prior)
        for k,(weight,_,objective) in out.items():
            np.testing.assert_allclose(weight.sum(1),1.)
            np.testing.assert_allclose(weight,masked[k][0])
            self.assertTrue((objective>=out[0][2]-1.e-7).all())
        resp=ratio*prior[None,None,:]
        update=(prior+(valid[:,:,None]*resp/resp.sum(-1,keepdims=True)).sum(1))/(1+valid.sum(1,keepdims=True))
        np.testing.assert_allclose(update,out[1][0])

    def test_dual_matches_primal(self):
        rng=np.random.default_rng(513)
        keys=rng.normal(size=(32,5,12))
        prior=rng.random((32,5))
        prior/=prior.sum(1,keepdims=True)
        gram=keys@keys.transpose(0,2,1)
        out=fit_fast(gram,prior,(1,4,16))
        state=np.zeros((32,12))
        step=1/(prior*np.sum(keys**2,axis=2)).sum(1)
        mass=np.zeros(len(prior))
        for j in range(1,17):
            lhs=np.maximum(1-np.einsum('bhd,bd->bh',keys,state),0)
            stepmass=step[:,None]*prior*lhs
            state+=np.einsum('bhd,bh->bd',keys,stepmass)
            mass+=stepmass.sum(1)
            if j in out:
                np.testing.assert_allclose(state/mass[:,None],np.einsum('bi,bij->bj',out[j][0],keys),atol=1.e-10)

    def test_rank_counts_and_ties(self):
        validate_counts()

if __name__=='__main__': unittest.main()
