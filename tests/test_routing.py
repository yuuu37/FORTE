import unittest
import torch
from forte.routing import paper_route


class RoutingTests(unittest.TestCase):
    def route(self, g, u, mask):
        return paper_route(g, u, mask, torch.ones(3), cmax=10., eps_c=1e-8,
                           eps_omega=1e-8, tau=.1, gamma=0.)

    def test_local_alignment_and_missing_teacher(self):
        g = torch.tensor([[1., 0.]])
        u = torch.tensor([[[1., 1.], [-1., 0.], [2., 0.]]], requires_grad=True)
        out = self.route(g, u, torch.tensor([[True, True, False]]))
        self.assertFalse(out['loss_weights'].requires_grad)
        self.assertEqual(out['active_mask'].tolist(), [[True, False, False]])
        self.assertTrue(out['loss_weights'][0, 0] > 0)
        self.assertEqual(out['loss_weights'][0, 1:].tolist(), [0., 0.])
        a = (out['loss_weights'].unsqueeze(-1) * u).sum(1)
        torch.testing.assert_close((a*g).sum(1), out['paper_r'].square()*g.square().sum(1))

    def test_abstention(self):
        g = torch.tensor([[0., 0.], [1., 1.], [2., 2.]])
        u = torch.ones(3, 3, 2)
        u[1] *= -1
        mask = torch.ones(3, 3, dtype=torch.bool)
        mask[2] = False
        out = self.route(g, u, mask)
        torch.testing.assert_close(out['null_weight'], torch.ones(3))
        torch.testing.assert_close(out['loss_weights'], torch.zeros(3, 3))
