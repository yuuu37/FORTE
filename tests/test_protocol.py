import unittest

import numpy as np
import torch
from torch import nn

from forte.metrics import macro_auc
from forte.objective import RoutedDistillation
from forte.split import scaffold_split_train_val_test
from forte.training import supervised_losses, train_epoch


class ProtocolTests(unittest.TestCase):
    def test_scaffold(self):
        smiles = ["c1ccccc1", "Cc1ccccc1", "C1CCCCC1", "C1CCC1", "C1CC1"]
        parts = scaffold_split_train_val_test(np.arange(5), smiles)
        self.assertEqual(sorted(np.concatenate(parts)), list(range(5)))
        self.assertTrue(any(0 in p and 1 in p for p in parts))

    def test_auc(self):
        self.assertEqual(macro_auc([[0, 1], [1, 1], [-1, 1]],
                                   [[.1, .2], [.8, .4], [.9, .1]]), 1.)
        with self.assertRaises(ValueError):
            macro_auc([[1], [-1]], [[.5], [.6]])

    def test_epoch(self):
        labels = torch.tensor([[0, -1], [1, 0], [-1, -1]])
        losses = supervised_losses(torch.zeros(3, 2), labels)
        torch.testing.assert_close(losses, torch.tensor([.6931472, .6931472, 0.]))
        encoder, head = nn.Linear(3, 4), nn.Linear(4, 2)
        obj = RoutedDistillation(nn.ModuleDict({"a": nn.Linear(4, 3)}),
                                 tau=.2, gamma=0., momentum=.9, cmax=5.)
        opt = torch.optim.SGD(nn.ModuleList([encoder, head, obj]).parameters(), lr=.1)
        batch = (torch.eye(3), labels, {"a": torch.eye(3)}, torch.ones(3, 1, dtype=torch.bool))
        before = head.bias.detach().clone()
        loss = train_epoch(encoder, head, obj, [batch, batch], opt, strength=.1)
        self.assertTrue(np.isfinite(loss))
        self.assertFalse(torch.equal(before, head.bias))
        self.assertEqual(obj.updates.item(), 2)
