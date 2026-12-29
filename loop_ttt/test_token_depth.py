"""Dense masked reference against the actual sparse path, including backpropagation."""
import unittest

import torch
from amazon_mps import amazon_config, build_model, VOCAB, DatasetFeatureConfig
from loop_ttt.token_depth import Path


class Paths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        cfg = amazon_config()
        cfg.model.dropout = 0.
        cls.model = build_model('loopctr', DatasetFeatureConfig.from_dataset('amazon', VOCAB),
                                cfg.model).double()
        cls.batch = dict(sparse=torch.arange(1, 13).reshape(4, 3),
                         seq_values_0=torch.arange(1, 33).reshape(4, 2, 4),
                         seq_lengths_0=torch.tensor([[4, 4], [2, 2], [1, 1], [3, 3]]),
                         user_ids=torch.arange(1, 5))
        for i, length in enumerate((4, 2, 1, 3)):
            cls.batch['seq_values_0'][i, :, length:] = 0

    def reference(self, s, g):
        # A dense native block with a post-hook keeping the inactive state unchanged.
        step = 0
        def retain(module, args, output):
            nonlocal step
            step += 1
            return torch.cat(((output if step <= s else args[0])[:, :-3],
                              (output if step <= g else args[0])[:, -3:]), 1)
        hook = self.model.loop_block.register_forward_hook(retain)
        try:
            return self.model(self.batch)
        finally:
            hook.remove()

    def test_grid(self):
        m = self.model
        # Gradients including both Entry and Exit are checked without allocating
        # full embedding-table gradients for every comparison.
        params = [p for key, p in m.named_parameters() if not key.startswith('embedding.')]
        for s in (1, 2, 3):
            for g in (1, 2, 3):
                with self.subTest(s=s, g=g):
                    m.loop_count = max(s, g)
                    m.eval()
                    ref = self.reference(s, g)
                    actual = Path(s, g).forward(m, self.batch)
                    torch.testing.assert_close(actual, ref, atol=1e-10, rtol=1e-10)
                    if s == g:
                        torch.testing.assert_close(actual, m(self.batch), atol=0, rtol=0)
                    grad = lambda z: torch.autograd.grad(z.sum(), params, allow_unused=True)
                    for a, b in zip(grad(actual), grad(ref), strict=True):
                        torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-9)
                    m.train()
                    calls = []
                    hook = m.exit_block.register_forward_hook(lambda *args: calls.append(1))
                    try:
                        (z,), aux = Path(s, g).forward(m, self.batch, 'masked')
                    finally:
                        hook.remove()
                    self.assertEqual(calls, [1])
                    torch.testing.assert_close(z, ref, atol=1e-10, rtol=1e-10)
                    self.assertTrue(aux.isfinite() and aux.requires_grad)
                    self.assertTrue(all(v is None or v.isfinite().all() for v in grad(z + .01 * aux)))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            Path(0, 3)
        with self.assertRaises(ValueError):
            Path(3, 4)


if __name__ == '__main__':
    unittest.main()
