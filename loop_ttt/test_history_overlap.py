"""CPU checks for the history attention measurement, without training or data downloads."""
from contextlib import ExitStack
import unittest
from unittest.mock import patch

import torch

from loop_ttt import history_overlap as h
from loop_ttt.test_role_study import fixture
from amazon_mps import CTRCollator, CTRDataset


class TestHistoryOverlap(unittest.TestCase):
    def test_tied_and_padded(self):
        raw = torch.tensor([[[[2., 2., 1., 6.]], [[1., 2., 2., 7.]], [[2., 1., 1., 9.]]]])
        valid = torch.tensor([[True, True, True, False]])
        scores, count = h.compare(raw, valid)
        self.assertEqual(count.item(), 3)
        torch.testing.assert_close(scores[0, 0, :4], torch.tensor([1/3, 1/2, 0., 5/12]))
        self.assertAlmostEqual(scores[0, 0, 4].item(), .2)
        one, _ = h.compare(raw, torch.tensor([[True, False, False, False]]))
        self.assertEqual(one[0, 0, 3].item(), 1.)

    @torch.inference_mode()
    def test_forward_unchanged(self):
        torch.set_num_threads(2)
        with patch.object(h.c.tr, 'DEVICE', 'cpu'):
            for name in h.DATASETS:
                fc, rows = fixture(name)
                if name == 'kuaivideo':
                    rows[0]['neg_items'] = [2, 4]
                data = CTRDataset(rows, fc)
                batch = CTRCollator(fc)([data[i] for i in range(len(rows))])
                del batch['labels']
                cfg = h.role_data.configuration(name, 42, 3)
                for arm in h.ctr18.CONTROLS:
                    model = h.ctr18.build(cfg, arm, fc).eval()
                    normal = model(batch)
                    tap = h.History(model)
                    with ExitStack() as ctx:
                        tap.watch(ctx)
                        z, scores, lengths = tap.run(batch)
                    torch.testing.assert_close(z, normal, rtol=0, atol=0)
                    self.assertEqual(lengths.tolist(), [3 if name == 'kuaivideo' else 1, 1, 2, 2, 0, 0])
                    self.assertEqual(scores.size(1), len(h.role_data.feature_names(fc)))
                    self.assertTrue(scores.isfinite().all())
                    self.assertEqual(scores[1, :, 3].min().item(), 1.)
                    self.assertTrue((scores[4:] == 0).all())


if __name__ == '__main__':
    unittest.main()
