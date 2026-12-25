import unittest

import numpy as np
import torch
from torch import nn

from forte.objective import RoutedDistillation
from forte.readout import BoostReadout, choose_alpha, fuse


class Components(unittest.TestCase):
    def test_missing_and_ema(self):
        heads = nn.ModuleDict({"a": nn.Linear(3, 3), "b": nn.Linear(3, 3)})
        obj = RoutedDistillation(heads, momentum=.9, tau=.1, gamma=0., cmax=10.)
        h = torch.eye(3, requires_grad=True)
        teachers = {"a": h.detach(), "b": torch.full_like(h, float("nan"))}
        mask = torch.tensor([[1, 0], [1, 0], [0, 0]], dtype=torch.bool)
        loss, route = obj(h, h.square().sum(1), teachers, mask, strength=1.)
        loss.backward()
        self.assertTrue(torch.isfinite(h.grad).all())
        self.assertEqual(obj.updates.tolist(), [1, 0])
        self.assertEqual(route["null_weight"][-1].item(), 1.)
        obj.eval()
        obj(h, h.square().sum(1), teachers, mask, strength=1.)
        self.assertEqual(obj.updates.tolist(), [1, 0])

    def test_fusion(self):
        x = np.arange(12).reshape(6, 2)
        labels = np.array([[0], [1], [1], [0], [1], [0]])
        model = BoostReadout(trees=3, jobs=1).fit_structure(x, labels)
        sv = model.structure_predictions(x[:4])
        st = model.structure_predictions(x[4:])
        v = np.array([[.1], [.5], [.8], [.2]])
        t = np.array([[.1], [.9]])
        alpha, _ = choose_alpha(v, sv, labels[:4])
        mask = np.array([False, True])
        scores = fuse(t, v, st, sv, alpha, mask)
        self.assertEqual(scores[0, 0], 0.)
        np.testing.assert_array_equal(scores[1:], fuse(t[1:], v, st[:, 1:], sv, alpha))
