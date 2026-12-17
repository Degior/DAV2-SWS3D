"""Run from metric_depth with python -m unittest discover -s tests."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import train
from collect_height_stats import height_edge_masks
from depth_anything_v2.dpt import (
    CNNHeightRefinement, DepthAnythingV2, DepthAnythingV2CNNRefinement, checkpoint_height_activation,
    height_model_class,
)
from util.inference import predict_height_tiled


class SmallEncoder(nn.Module):
    """Keep the real DPT and CNN, use an inexpensive patch projection in CPU tests."""
    embed_dim = 16

    def __init__(self, **kwargs):
        super().__init__()
        self.patch = nn.Conv2d(3, self.embed_dim, 14, stride=14)

    def get_intermediate_layers(self, x, indices, return_class_token):
        tokens = self.patch(x).flatten(2).transpose(1, 2)
        return [(tokens, tokens.mean(1)) for _ in indices]


class RefinementTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        encoder = patch('depth_anything_v2.dpt.DINOv2', SmallEncoder)
        encoder.start()
        self.addCleanup(encoder.stop)
        self.kwargs = dict(encoder='vitb', features=16, out_channels=[8, 8, 16, 16],
                           height_activation='softplus', max_depth=250)
        self.base = DepthAnythingV2(**self.kwargs)
        self.model = DepthAnythingV2CNNRefinement(**self.kwargs)
        self.cnn = self.model.depth_head.cnn_refinement
        self.args = SimpleNamespace(lr=5e-7, cnn_lr=1e-4, dataset='us3d', mag_scale=False,
                                    freeze_backbone=False)

    def test_baseline_transfer_and_pre_softplus_residual(self):
        checkpoint = {'model': {'module.' + k: v for k, v in self.base.state_dict().items()}}
        train.load_model_weights(self.model, checkpoint, initialize=True)
        image = torch.randn(2, 3, 70, 98)
        with torch.no_grad():
            baseline = self.base(image)
            self.assertTrue(torch.equal(self.model(image), baseline))
            self.cnn.output.bias.fill_(-0.7)
            expected = F.softplus(torch.log(torch.expm1(baseline)) - 0.7)
            torch.testing.assert_close(self.model(image), expected)
        with self.assertRaises(RuntimeError):
            train.load_model_weights(self.model, checkpoint)
        del checkpoint['model']['module.depth_head.scratch.output_conv1.weight']
        with self.assertRaises(RuntimeError):
            train.load_model_weights(self.model, checkpoint, initialize=True)

    def test_518_multiscale_shapes(self):
        sizes = []
        cnn = CNNHeightRefinement(64)
        for layer in (cnn.rgb_full, cnn.rgb_half, cnn.rgb_quarter):
            layer.register_forward_hook(lambda m, x, y: sizes.append(tuple(y.shape[1:])))
        with torch.no_grad():
            out = cnn(torch.randn(1, 3, 518, 518), torch.randn(1, 64, 296, 296))
        self.assertEqual(sizes, [(16, 518, 518), (32, 259, 259), (64, 130, 130)])
        self.assertEqual(tuple(out.shape), (1, 1, 518, 518))
        self.assertFalse(out.any())

    def test_optimizer_gradients_and_round_trip(self):
        optimizer = train.build_optimizer(self.model, self.args)
        rates = {g['name']: g['lr'] for g in optimizer.param_groups}
        self.assertEqual(set(rates), {'backbone', 'depth_head', 'cnn_refinement'})
        for group, expected in zip(('backbone', 'depth_head', 'cnn_refinement'), (5e-7, 5e-6, 1e-4)):
            self.assertAlmostEqual(rates[group], expected, places=12)
        params = [id(p) for g in optimizer.param_groups for p in g['params']]
        self.assertEqual(len(params), len(set(params)))
        self.assertEqual(set(params), {id(p) for p in self.model.parameters()})
        image = torch.randn(1, 3, 56, 70)
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            self.model(image).mean().backward()
            optimizer.step()
        for layer in (self.cnn.rgb_full, self.cnn.rgb_half, self.cnn.rgb_quarter,
                      self.cnn.fuse_quarter, self.cnn.fuse_half, self.cnn.fuse_full):
            self.assertGreater(layer[0].weight.grad.abs().sum().item(), 0)
        state = self.model.state_dict()
        self.assertEqual(checkpoint_height_activation(state), 'softplus')
        self.assertEqual(checkpoint_height_activation(self.base.state_dict()), 'sigmoid')
        self.assertIs(height_model_class(self.base.state_dict()), DepthAnythingV2)
        self.assertIs(height_model_class(state), DepthAnythingV2CNNRefinement)
        restored = height_model_class(state)(**self.kwargs)
        train.load_model_weights(restored, {'model': state})
        optimizer2 = train.build_optimizer(restored, self.args)
        optimizer2.load_state_dict(optimizer.state_dict())
        self.assertEqual(optimizer2.state[restored.depth_head.cnn_refinement.output.weight]['step'], 2)
        expected = predict_height_tiled(self.model.eval(), image, 42, 14, 2)
        actual = predict_height_tiled(restored.eval(), image, 42, 14, 2)
        torch.testing.assert_close(actual, expected)
        del state['depth_head.cnn_refinement.output.weight']
        with self.assertRaises(RuntimeError):
            train.load_model_weights(restored, state, initialize=True)

    def test_control_and_cnn_leave_same_data_rng(self):
        torch.manual_seed(9)
        DepthAnythingV2(**self.kwargs)
        expected = torch.rand(5)
        torch.manual_seed(9)
        DepthAnythingV2CNNRefinement(**self.kwargs)
        self.assertTrue(torch.equal(torch.rand(5), expected))

    def test_distance_groups_preserve_invalid_pixels_and_exact_cutoffs(self):
        target = torch.zeros(3, 26)
        target[:, 13:] = 3
        valid = torch.ones_like(target, dtype=torch.bool)
        masks = height_edge_masks(target, valid, 3)
        self.assertEqual([int(mask[0].sum()) for mask in masks.values()], [6, 6, 10, 4])
        self.assertTrue(torch.equal(sum(masks.values()), valid.int()))
        valid[:, 12] = False
        self.assertTrue(torch.equal(height_edge_masks(target, valid, 3)['>10'], valid))


if __name__ == '__main__':
    unittest.main()
