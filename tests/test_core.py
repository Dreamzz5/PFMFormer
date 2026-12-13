"""CPU checks on artificial data. No datasets or checkpoints required."""

import unittest

import numpy as np
import torch

from evaluation.score import metrics
from models.client import PeriodPFM as Client
from models.network import PeriodPFM, aligned
from models.pfmformer import PFMFormer
from models.trento import PeriodPFM as Trento
from training.federated_utils import fedavg


class CoreTests(unittest.TestCase):
    def test_shapes(self):
        torch.set_num_threads(1)
        torch.manual_seed(2026)
        for cls, c in [(PeriodPFM, 2), (PeriodPFM, 3), (Trento, 3), (Client, 1)]:
            with self.subTest(model=cls, channels=c):
                n = 6
                net = cls(torch.ones(n, c), -torch.ones(c), "shift")
                timeline = torch.rand(1100, n, c)
                lag, valid = aligned(timeline, torch.tensor([12, 1050]))
                self.assertFalse(valid[0].any())
                self.assertTrue(valid[1].all())
                x = torch.rand(2, 12, n, c + 2)
                y = net(
                    x,
                    lag,
                    valid,
                    torch.rand(2, n, 12, c),
                    torch.ones(2, n, c, dtype=torch.bool),
                )
                self.assertEqual(y.shape, (2, 12, n, c))
                self.assertTrue(torch.isfinite(y).all())
                y.mean().backward()

    def test_causal_retrieval(self):
        bank = PFMFormer(
            num_nodes=2,
            memory_capacity=2,
            top_k=1,
            causal_memory=True,
            track_memory_time=True,
        )
        bank.memory_size.fill_(2)
        bank.memory_end.copy_(torch.tensor([12, 22]))
        bank.memory_values[0].fill_(1)
        bank.memory_values[1].fill_(2)
        h = torch.arange(12, dtype=torch.float32).repeat(3, 1)
        bank.memory_keys[1] = torch.nn.functional.normalize(h[0] - h.mean(), dim=0)
        y = bank.retrieve(h, torch.tensor([11, 12, 22]))
        self.assertEqual(bank.last_retrieval_available.tolist(), [False, True, True])
        self.assertEqual(bank.retrieval_audit["violations"], 0)
        self.assertTrue(torch.isfinite(y).all())
        self.assertGreater(y[2, 0], y[1, 0])

    def test_scoring_and_aggregation(self):
        self.assertEqual(
            metrics(np.array([0.0, 1.0, 3.0]), np.array([100.0, 2.0, 2.0])),
            (2, 1.0, 1.0, 0.0),
        )
        self.assertEqual(
            fedavg([{"x": torch.tensor(1.0)}, {"x": torch.tensor(5.0)}], [3, 1])[
                "x"
            ].item(),
            2.0,
        )


if __name__ == "__main__":
    unittest.main()
