import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

import train
from depth_anything_v2.dpt import (
    DepthAnythingV2, DepthAnythingV2CNNFusion, checkpoint_height_activation, height_model_class,
)
from util.inference import predict_height_tiled


class SmallEncoder(nn.Module):
    embed_dim = 16

    def __init__(self, **kwargs):
        super().__init__()
        self.patch = nn.Conv2d(3, 16, 14, stride=14)

    def get_intermediate_layers(self, x, indices, return_class_token):
        tokens = self.patch(x).flatten(2).transpose(1, 2)
        return [(tokens, tokens.mean(1)) for _ in indices]


class FusionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        encoder = patch('depth_anything_v2.dpt.DINOv2', SmallEncoder)
        encoder.start()
        self.addCleanup(encoder.stop)
        self.kwargs = dict(encoder='vitb', features=16, out_channels=[8, 8, 16, 16],
                           height_activation='softplus', max_depth=250)
        self.base = DepthAnythingV2(**self.kwargs)
        self.model = DepthAnythingV2CNNFusion(**self.kwargs)
        self.args = SimpleNamespace(lr=5e-7, cnn_lr=1e-4, cnn_backbone_lr=1e-5,
                                    dataset='us3d', mag_scale=False, freeze_backbone=False)

    def test_exact_initial_transfer_and_strict_loading(self):
        state = self.base.state_dict()
        train.load_model_weights(self.model, {'model': state}, initialize=True)
        image = torch.randn(1, 3, 70, 98)
        with torch.no_grad():
            self.assertTrue(torch.equal(self.base(image), self.model(image)))
        self.assertIs(height_model_class(self.model.state_dict()), DepthAnythingV2CNNFusion)
        self.assertEqual(checkpoint_height_activation(self.model.state_dict()), 'softplus')
        del state['depth_head.scratch.output_conv1.weight']
        with self.assertRaises(RuntimeError):
            train.load_model_weights(self.model, state, initialize=True)
        with self.assertRaises(RuntimeError):
            train.load_model_weights(self.base, self.model.state_dict())

    def test_real_edgenext_pyramid_at_training_size(self):
        cnn = self.model.depth_head.cnn_fusion
        with torch.no_grad():
            pyramid = cnn(torch.randn(1, 3, 518, 518))
        self.assertEqual(cnn.channels, (48, 96, 160, 304))
        self.assertEqual([x.shape[-2:] for x in pyramid], [(129, 129), (64, 64), (32, 32), (16, 16)])
        self.assertTrue(all(not x.any() for x in pyramid))

    def test_all_cnn_parameters_get_gradients_and_optimizer_round_trip(self):
        optimizer = train.build_optimizer(self.model, self.args)
        groups = {g['name']: g for g in optimizer.param_groups}
        self.assertEqual(set(groups), {'backbone', 'depth_head', 'cnn_backbone', 'cnn_fusion'})
        self.assertEqual(groups['cnn_backbone']['lr'], 1e-5)
        self.assertEqual(groups['cnn_fusion']['lr'], 1e-4)
        params = [id(p) for g in optimizer.param_groups for p in g['params']]
        self.assertEqual(len(params), len(set(params)))
        self.assertEqual(set(params), {id(p) for p in self.model.parameters()})
        image = torch.randn(2, 3, 70, 98)
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            (self.model(image) - 3).square().mean().backward()
            optimizer.step()
        cnn = self.model.depth_head.cnn_fusion
        self.assertFalse([name for name, p in cnn.named_parameters() if p.grad is None])
        self.assertGreater(cnn.encoder.stem[0].weight.grad.abs().sum().item(), 0)
        for projection in cnn.projections:
            self.assertGreater(projection[0].weight.grad.abs().sum().item(), 0)
        restored = height_model_class(self.model.state_dict())(**self.kwargs)
        train.load_model_weights(restored, {'model': self.model.state_dict()})
        optimizer2 = train.build_optimizer(restored, self.args)
        optimizer2.load_state_dict(optimizer.state_dict())
        self.assertEqual(optimizer2.state[restored.depth_head.cnn_fusion.projections[0][-1].weight]['step'], 2)
        with torch.no_grad():
            expected = predict_height_tiled(self.model.eval(), image[:1], 56, 14, 2)
            actual = predict_height_tiled(restored.eval(), image[:1], 56, 14, 2)
        torch.testing.assert_close(actual, expected)

    def test_local_classifier_weights_are_loaded_strictly(self):
        import timm
        cnn = self.model.depth_head.cnn_fusion
        classifier = timm.create_model(cnn.model_name, pretrained=False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.pth'
            torch.save(classifier.state_dict(), path)
            digest = cnn.load_pretrained(path)
            self.assertEqual(len(digest), 64)
            self.assertTrue(torch.equal(cnn.encoder.stem[0].weight, classifier.stem[0].weight))
            state = classifier.state_dict()
            del state['stem.0.weight']
            torch.save(state, path)
            with self.assertRaises(RuntimeError):
                cnn.load_pretrained(path)

    def test_added_branch_preserves_control_data_rng(self):
        torch.manual_seed(9)
        DepthAnythingV2(**self.kwargs)
        expected = torch.rand(5)
        torch.manual_seed(9)
        DepthAnythingV2CNNFusion(**self.kwargs)
        self.assertTrue(torch.equal(expected, torch.rand(5)))

    def test_resume_infers_architecture_and_does_not_need_external_weights(self):
        class BeforeCUDA(Exception):
            pass

        checkpoint = {
            'model': self.model.state_dict(),
            'optimizer': train.build_optimizer(self.model, self.args).state_dict(),
            'epoch': 0,
            'args': {'encoder': 'vitb', 'height_activation': 'softplus', 'cnn_fusion': True,
                     'cnn_lr': 1e-4, 'cnn_backbone_lr': 1e-5, 'max_depth': 250.,
                     'height_loss': 'berhu', 'cnn_pretrained': '/no/longer/present.pth'},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'resume.pth'
            torch.save(checkpoint, path)
            args = train.parser.parse_args(['--resume', str(path), '--save-path', directory])
            with patch.object(train.parser, 'parse_args', return_value=args), \
                    patch.object(train, 'setup_distributed', side_effect=BeforeCUDA):
                with self.assertRaises(BeforeCUDA):
                    train.main()
            self.assertTrue(args.cnn_fusion)
            self.assertFalse(args.cnn_refinement)
            self.assertEqual(args.encoder, 'vitb')
            self.assertEqual(args.cnn_backbone_lr, 1e-5)
            self.assertEqual(args.cnn_lr, 1e-4)
            self.assertIsNone(args.cnn_pretrained)

    def test_initial_training_requires_pretrained_weights(self):
        from contextlib import redirect_stderr
        from io import StringIO

        for extra, message in [([], 'requires --cnn-pretrained'),
                               (['--cnn-backbone-lr', '0'], 'must be finite and positive'),
                               (['--cnn-refinement'], 'mutually exclusive')]:
            args = train.parser.parse_args(['--cnn-fusion', '--save-path', 'unused'] + extra)
            errors = StringIO()
            with patch.object(train.parser, 'parse_args', return_value=args), redirect_stderr(errors):
                with self.assertRaises(SystemExit) as error:
                    train.main()
            self.assertEqual(error.exception.code, 2)
            self.assertIn(message, errors.getvalue())


if __name__ == '__main__':
    unittest.main()
