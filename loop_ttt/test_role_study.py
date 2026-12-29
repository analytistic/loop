"""Numerical checks independent of GPU availability and external data."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import pickle
import tempfile
import unittest
import unittest.mock

import numpy as np
import torch
from scipy.special import expit

import train_amazon as tr
from amazon_mps import CTRCollator,CTRDataset,DatasetFeatureConfig
from loop_ttt.role_data import configuration,pack,Split,feature_names
from loop_ttt.role_metrics import Panel,contrast
from loop_ttt.role_train import job
from loop_ttt.token_depth_utils import load
from loop_ttt.role_paths import StopUser,variants,geometry,sample_pairs
from loop_ttt.token_depth import Path as Schedule
from src.utils.metrics import compute_auc,compute_gauc


def fixture(name):
    if name=='amazon':
        vocab = dict(user_count=9,item_count=13,cate_count=9)
    elif name=='taobaoads':
        static = ['userid','age','adgroup_id','price','cate_id','campaign_id','brand','customer_id']
        seq = ['btag_his','cate_his','brand_his']
        vocab = dict(non_seq_cols=static,dense_cols=['price'],seq_cols=seq,max_seq_len=50)
        vocab.update({k+'_count':16 for k in static+seq})
    else:
        vocab = dict(user_count=9,item_count=13,item_emb_matrix=np.zeros((13,64),np.float32))
    fc = DatasetFeatureConfig.from_dataset(name,vocab)
    rows = []
    for i in range(6):
        row = {feat.input_field or feat.name:i+1 for feat in fc.sparse_features}
        row[fc.user_id_field] = i//2+1
        row.update(label=i%2,price=0.125+i)
        for feat in fc.seq_features:
            key = feat.input_field or feat.name
            row[key] = [] if i>=4 or key=='neg_items' else [1,3,2][:1+i//2]
        rows.append(row)
    return fc,rows


class TestRoles(unittest.TestCase):
    def test_metrics_unbalanced_and_ties(self):
        users = np.array([1,2,1,3,3,4,2,5,6,6,6])
        y = np.array([0,1,0,1,0,1,0,0,1,0,0],np.uint8)
        z = np.array([1,2,3,1,1,1,5,2,6,7,1],np.float32)
        panel = Panel(y,users)
        self.assertEqual(panel.info['gauc_users'],3)
        self.assertEqual(panel.info['gauc_rows'],7)
        score,infl = panel.compute(z)
        self.assertAlmostEqual(score['auc'],compute_auc(y,expit(z)))
        self.assertAlmostEqual(score['gauc'],compute_gauc(y,expit(z),users))
        for x in infl.values():
            self.assertAlmostEqual(x.sum(),0)
        for v in contrast((score,infl),(score,infl)).values():
            self.assertEqual(v['ci95_user'],[0,0])

    def test_inputs_scores_and_gradients(self):
        for name in ['amazon','taobaoads','kuaivideo']:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                fc,rows = fixture(name)
                source = Path(tmp)/'data'
                with source.open('wb') as f:
                    pickle.dump(rows[:2],f)
                    pickle.dump(rows[2:],f)
                pack(Path(tmp),source,len(rows),fc)
                data = Split(Path(tmp),fc)
                b = data.batch(np.arange(len(rows)),'cpu')
                reference = CTRDataset(rows,fc)
                official = CTRCollator(fc)([reference[j] for j in range(len(rows))])
                torch.testing.assert_close(b,official)
                del b['labels']
                cfg = configuration(name,42,3)
                cfg.model.dropout = 0.
                model = tr.build_model('loopctr',fc,cfg.model).eval()
                num = len(feature_names(fc))
                result = variants(model,b,'33',fc)
                self.assertEqual(len(result),1+2*(num+2))
                torch.testing.assert_close(result['native'],model(b))
                for k in (1,2):
                    torch.testing.assert_close(result[f'user@{k}'],StopUser(3,num,k).forward(model,b))
                    torch.testing.assert_close(result[f'global@{k}'],Schedule(3,k).forward(model,b))
                    torch.testing.assert_close(result[f'sequence@{k}'],Schedule(k,3).forward(model,b))
                def restore(module,args,out):
                    # Only replace the User ID if the loop is beyond the first pass.
                    calls.append(True)
                    if len(calls)>1:
                        new = out.clone()
                        new[:,-num] = args[0][:,-num]
                        return new
                calls = []
                h = model.loop_block.register_forward_hook(restore)
                try:
                    target = model(b)
                finally:
                    h.remove()
                params = list(model.parameters())
                ref = torch.autograd.grad(target.sum(),params_with_grad(params),allow_unused=True)
                model.train()
                (z,),balance = StopUser(3,num).forward(model,b,'masked')
                torch.testing.assert_close(z,target)
                actual = torch.autograd.grad(z.sum(),params_with_grad(params),allow_unused=True,retain_graph=True)
                for g1,g2 in zip(ref,actual,strict=True):
                    torch.testing.assert_close(g1,g2)
                (z.sum()+cfg.model.moe_balance_coeff*balance).backward()
                self.assertTrue(all(p.grad is None or p.grad.isfinite().all() for p in params))
                model.eval()
                pairs = sample_pairs(data,fc)
                scores = {k:x.numpy() for k,x in result.items()}
                with unittest.mock.patch.object(tr,'DEVICE','cpu'):
                    measured = geometry(model,data,fc,pairs,scores)
                self.assertEqual(measured['same_history']['all']['n'],3)
                self.assertEqual(len(measured['same_history']['all']['mean_cosine_distance']),4)


    def test_interrupted_training(self):
        # Two tiny epochs. Simulate a crash just after the first optimizer checkpoint.
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), unittest.mock.patch.object(tr,'DEVICE','cpu'):
            root = Path(tmp)
            fc,rows = fixture('amazon')
            source = root/'records'
            with source.open('wb') as f:
                pickle.dump(rows,f)
            pack(root,source,len(rows),fc)
            data = Split(root,fc)
            ids = np.arange(len(rows))
            inputs = (fc,data,data,ids[:4],ids[4:],{})
            def run(folder):
                base = root/folder
                base.mkdir(exist_ok=True)
                job(base,'amazon',73,'U3',inputs,ids,sample_pairs(data,fc),False,4,False)
                return load(base/'U3'/'epoch2.pt')['model']
            expected = run('continuous')
            save = tr.save_atomic
            def crash(state,dest):
                save(state,dest)
                if dest.name=='latest.pt':
                    raise InterruptedError()
            with unittest.mock.patch.object(tr,'save_atomic',crash):
                with self.assertRaises(InterruptedError):
                    run('resume')
            actual = run('resume')
            torch.testing.assert_close(actual,expected,atol=0,rtol=0)


def params_with_grad(params):
    return [p for p in params if p.requires_grad]


if __name__=='__main__':
    unittest.main()
