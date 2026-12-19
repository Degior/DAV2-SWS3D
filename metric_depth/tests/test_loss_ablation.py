import hashlib
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import loss_ablation
import train


class AblationTests(unittest.TestCase):
    def test_commands_change_only_the_loss_and_output(self):
        weight = 3.43970695381027
        manifest = {'arms': {arm: loss_ablation.arm_parameters(arm, weight) for arm in loss_ablation.ARMS}}
        parsed = {}
        for arm in loss_ablation.ARMS:
            command = loss_ablation.training_command('fixture', arm, manifest)
            self.assertIn('--nproc_per_node=8', command)
            args = train.parser.parse_args(command[command.index('train.py') + 1:])
            parsed[arm] = vars(args)
        self.assertEqual(parsed['control']['agl_weight'], weight)
        self.assertEqual(parsed['a']['agl_weight'], 2 * weight)
        self.assertIsNone(parsed['b']['agl_city_stats'])
        self.assertIsNone(parsed['b']['agl_weight'])
        self.assertEqual(parsed['b']['rmse_weight'], 1)
        self.assertEqual(parsed['c']['agl_weight'], weight)
        self.assertEqual(parsed['c']['rmse_weight'], 1)
        changed = {'height_loss', 'agl_weight', 'rmse_weight', 'agl_city_stats', 'agl_focal',
                   'agl_height_weights', 'save_path'}
        baseline = {k: v for k, v in parsed['control'].items() if k not in changed}
        for arm in loss_ablation.ARMS:
            self.assertEqual({k: v for k, v in parsed[arm].items() if k not in changed}, baseline)
            self.assertEqual(parsed[arm]['train_steps'], 8000)
            self.assertEqual(parsed[arm]['init_from'], parsed['control']['init_from'])
            self.assertIsNone(parsed[arm]['resume'])

    def test_preparation_fixes_model_weights_and_omits_optimizer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            training = root / 'train.txt'
            validation = root / 'val.txt'
            training.write_text(''.join(f'ARG_train_{i}_RGB.tif height_{i}.tif\n' for i in range(5331)))
            val_ids = [f'ARG_val_{i}_RGB' for i in range(592)]
            validation.write_text(''.join(f'{name}.tif height.tif\n' for name in val_ids))
            stats = {'train_split_sha256': loss_ablation.sha256(training), 'max_depth_m': 250.,
                     'cities': {'ARG': {'mean_m': 3., 'variance_m2': 25.}}}
            state = {'depth_head.cnn_fusion.fixture': torch.tensor([1.])}
            checkpoint = {'model': state, 'optimizer': {'fixture': True}, 'epoch': 495, 'best_rmse': 2.01,
                          'args': {'encoder': 'vitb', 'height_activation': 'softplus', 'height_loss': 'l1-agl',
                                   'max_depth': 250., 'agl_city_stats': stats, 'agl_weight': 3.43970695381027}}
            source = root / 'best.pth'
            torch.save(checkpoint, source)
            batch = root / 'batch'
            digest = hashlib.sha256('\n'.join(sorted(val_ids)).encode()).hexdigest()
            with patch.object(loss_ablation, 'TRAIN', str(training)), \
                    patch.object(loss_ablation, 'VAL', str(validation)), \
                    patch.object(loss_ablation, 'VAL_IDS_SHA256', digest), redirect_stdout(StringIO()):
                loss_ablation.prepare(source, batch)
                with self.assertRaises(ValueError):
                    loss_ablation.prepare(source, batch)
                manifest = json.loads((batch / 'manifest.json').read_text())
                training.write_text(training.read_text() + '# changed\n')
                with self.assertRaisesRegex(ValueError, 'split files changed'):
                    loss_ablation.run(batch, 'control')
            snapshot = torch.load(batch / 'source.pth', weights_only=True)
            self.assertNotIn('optimizer', snapshot)
            self.assertEqual(snapshot['epoch'], 495)
            self.assertEqual(manifest['source_epoch'], 496)
            self.assertEqual(set(manifest['arms']), set(loss_ablation.ARMS))
            checkpoint['model']['depth_head.cnn_fusion.fixture'].fill_(99)
            torch.save(checkpoint, source)
            self.assertEqual(torch.load(batch / 'source.pth', weights_only=True)['model']['depth_head.cnn_fusion.fixture'].item(), 1)


if __name__ == '__main__':
    unittest.main()
