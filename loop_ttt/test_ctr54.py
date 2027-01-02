"""Dataset protocols, unbalanced user metrics and model equivalence on all schemas."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from scipy.special import expit

from loop_ttt import ctr54, ctr_extra as extra, ctr18 as study
from loop_ttt.ctr18_report import ARMS, PAIRS, measures
from loop_ttt.test_role_study import fixture
from amazon_mps import CTRCollator, CTRDataset
from src.utils.metrics import compute_auc, compute_gauc


class Study54(unittest.TestCase):
    def test_grid(self):
        jobs = ctr54.tasks(study.SEEDS)
        self.assertEqual(len(jobs),54)
        self.assertEqual(set(jobs),{(d,s,a) for d in ctr54.DATASETS for s in study.SEEDS for a in ARMS})
        self.assertEqual(4*len(study.SEEDS)*sum(ctr54.EPOCHS.values())*len(PAIRS),576)
        for name in extra.NAMES:
            fc, _ = fixture(name)
            cfg,r = extra.settings(name,42,'uu_multi',False,fc)
            self.assertEqual(r['validation_rows'],0)
            self.assertEqual(r['train_rows'], extra.KEYS[name]['train']['rows'])
            self.assertEqual(r['source_test_rows'], extra.KEYS[name]['test']['rows'])
            self.assertEqual(r['steps_per_epoch'],10708 if name=='taobaoads' else 5338)
            self.assertEqual(cfg.training.epochs,1)
            self.assertEqual(cfg.model.d_attn,64 if name=='taobaoads' else 256)
            self.assertEqual(cfg.model.moe_balance_coeff,.01 if name=='taobaoads' else 0.)
            self.assertEqual(cfg.training.weight_decay,0. if name=='taobaoads' else .0005)

    def test_many_clicks(self):
        users = np.array([1,2,1,3,3,4,2,5,6,6,6,6,6])
        y = np.array([0,1,0,1,0,1,0,0,1,0,0,1,0],np.uint8)
        z = np.array([1,2,3,1,1,1,5,2,6,7,1,4,5],np.float32)
        panel = extra.MultiPanel(y, users)
        v, infl = measures(panel,np.repeat(z[:,None],4,1))['exit1']
        self.assertAlmostEqual(v['auc'],compute_auc(y,expit(z)))
        self.assertAlmostEqual(v['gauc'],compute_gauc(y,expit(z),users))
        losses = []
        for user in np.unique(users):
            p = z[(users==user)&(y==1)].astype(float)
            n = z[(users==user)&(y==0)].astype(float)
            if len(p)*len(n):
                losses += [np.logaddexp(0.,n[:,None]-p).mean()]*(len(n)+len(p))
        self.assertAlmostEqual(v['pair'],np.mean(losses))
        for val in infl.values():
            self.assertAlmostEqual(val.sum(),0.)

    @torch.no_grad()
    def test_tied_multigroup(self):
        torch.set_num_threads(2)
        with patch.object(study.c.tr, 'DEVICE', 'cpu'):
            for name in extra.NAMES:
                fc, rows = fixture(name)
                data = CTRDataset(rows,fc)
                batch = CTRCollator(fc)([data[i] for i in range(len(rows))])
                del batch['labels']
                cfg,_ = extra.settings(name,42,'uu_multi',True,fc)
                ref = study.build(cfg,'loop_multi',fc).eval().predict_all_loops(batch)
                for arm in ARMS:
                    model = study.build(cfg,arm,fc).eval()
                    out = model.predict_all_loops(batch)
                    torch.testing.assert_close(out[-1],model(batch))
                    if arm != 'stack_multi':
                        torch.testing.assert_close(out,ref,rtol=1e-4,atol=3e-6)

    def test_one_epoch_and_tail(self):
        from contextlib import redirect_stdout
        import io
        from pathlib import Path
        import pickle
        from tempfile import TemporaryDirectory
        from loop_ttt.role_data import Split, pack
        torch.set_num_threads(2)
        for name in extra.NAMES:
            with TemporaryDirectory() as tmp, patch.object(study.c.tr,'DEVICE','cpu'), redirect_stdout(io.StringIO()):
                root = Path(tmp)
                fc, rows = fixture(name)
                path = root/'input.pkl'
                path.write_bytes(pickle.dumps(rows))
                pack(root,path,len(rows),fc)
                data = Split(root,fc)
                for arm in ('uu_multi','dual_multi','stack_multi'):
                    cfg, r = extra.settings(name,42,arm,False,fc)
                    cfg.training.batch_size = 4
                    r.update(train_rows=len(rows), steps_per_epoch=2)
                    net = study.build(cfg, arm, fc)
                    folder = root/arm
                    folder.mkdir()
                    study.c.train(folder,net,data,cfg,r)
                    history = study.c.read(folder/'history.json')
                    self.assertEqual([row['updates'] for row in history],[2])
                    self.assertEqual(study.c.load(folder/'epoch1.pt')['epoch'],1)
                    self.assertFalse((folder/'epoch2.pt').exists())
                    if name == 'kuaivideo':
                        self.assertEqual(history[0]['weighted_moe'],0)
