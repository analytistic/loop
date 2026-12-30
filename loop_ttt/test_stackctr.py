"""Independent blocks, tied-weight equivalence and masked router scaling."""
import unittest

import torch
import torch.nn.functional as F

from amazon_mps import DatasetFeatureConfig, VOCAB, amazon_config, build_model
from loop_ttt.stackctr import StackCTR


class StackTest(unittest.TestCase):
    @staticmethod
    def batch():
        return dict(sparse=torch.arange(1, 13).reshape(4, 3),
                    labels=torch.tensor([1.,0.,0.,1.]),
                    user_ids=torch.arange(1,5),
                    seq_values_0=torch.tensor([[[1,0,0],[2,0,0]], [[5,7,9],[4,1,2]],
                                               [[3,1,0],[6,8,0]], [[3,8,0],[1,7,0]]]),
                    seq_lengths_0=torch.tensor([[1,1],[3,3],[2,2],[2,2]]))

    def test_independent_blocks_and_depth(self):
        torch.manual_seed(42)
        stack = StackCTR(amazon_config())
        self.assertEqual(len(stack.blocks), 3)
        self.assertFalse(hasattr(stack,'loop_block'))
        for values in zip(*(b.parameters() for b in stack.blocks),strict=True):
            self.assertEqual(len({v.data_ptr() for v in values}),3)
        for i in range(3):
            for j in range(i):
                self.assertTrue(any(not torch.equal(u,v) for u,v in zip(
                    stack.blocks[i].parameters(),stack.blocks[j].parameters(),strict=True)))
        stack.eval()
        x = self.batch()
        z = stack.predict_all_loops(x)
        self.assertEqual(len(z),4)
        for i in range(4):
            stack.loop_count=i
            torch.testing.assert_close(stack(x),z[i],rtol=0,atol=0)

    def test_retied_forward_and_gradient(self):
        cfg=amazon_config()
        torch.manual_seed(42)
        ref=build_model('loopctr',DatasetFeatureConfig.from_dataset('amazon',VOCAB),cfg.model)
        torch.manual_seed(42)
        stack=StackCTR(cfg)
        for part in ('embedding','entry_block','exit_block','output_layer'):
            torch.testing.assert_close(getattr(ref,part).state_dict(),getattr(stack,part).state_dict(),
                                       rtol=0,atol=0)
        torch.testing.assert_close(ref.loop_block.state_dict(),stack.blocks[0].state_dict(),rtol=0,atol=0)
        for block in stack.blocks[1:]:
            block.load_state_dict(ref.loop_block.state_dict())
        x=self.batch()
        def train_forward(m):
            torch.manual_seed(138)
            z,aux=m.train()(x,balance_mode='masked')
            loss=torch.stack([F.binary_cross_entropy_with_logits(v,x['labels']) for v in z]).mean()
            (loss+cfg.model.moe_balance_coeff*aux).backward()
            return z,aux
        left,la=train_forward(ref)
        right,ra=train_forward(stack)
        torch.testing.assert_close(left,right,rtol=0,atol=0)
        torch.testing.assert_close(la,ra,rtol=1e-6,atol=1e-6)
        for name,p in ref.loop_block.named_parameters():
            parts=[dict(b.named_parameters())[name] for b in stack.blocks]
            if p.grad is None:
                self.assertTrue(all(v.grad is None for v in parts))
            else:
                torch.testing.assert_close(p.grad, sum(v.grad for v in parts),rtol=1e-4,atol=1e-6)
        for part in ('entry_block','exit_block','output_layer'):
            for u,v in zip(getattr(ref,part).parameters(),getattr(stack,part).parameters(),strict=True):
                torch.testing.assert_close(u.grad,v.grad,rtol=1e-4,atol=1e-6)
        torch.testing.assert_close(ref.eval().predict_all_loops(x),stack.eval().predict_all_loops(x),
                                   rtol=0,atol=0)


if __name__=='__main__':
    unittest.main()
