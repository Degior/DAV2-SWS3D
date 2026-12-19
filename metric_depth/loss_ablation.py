import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import torch

from dataset.us3d import read_us3d_split
from depth_anything_v2.dpt import DepthAnythingV2CNNFusion, height_model_class
from prepare_agl_city_stats import validate_agl_city_stats
from run import extract_model_state


ARMS = ('control', 'a', 'b', 'c')
STEPS = 8000
TRAIN = 'dataset/splits/us3d/train_fold5.txt'
VAL = 'dataset/splits/us3d/val_fold5.txt'
VAL_IDS_SHA256 = '20978fe05388ae23afd99f96a85958dc6a1e4cc1124276df26ed132f89fa5fc5'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def arm_parameters(arm, base_agl_weight):
    if arm not in ARMS or not math.isfinite(base_agl_weight) or base_agl_weight <= 0:
        raise ValueError('Expected a known arm and a finite positive baseline AGL weight')
    return {
        'control': {'height_loss': 'l1-agl', 'agl_weight': base_agl_weight},
        'a': {'height_loss': 'l1-agl', 'agl_weight': 2 * base_agl_weight},
        'b': {'height_loss': 'l1-rmse', 'rmse_weight': 1.0},
        'c': {'height_loss': 'l1-agl-rmse', 'agl_weight': base_agl_weight, 'rmse_weight': 1.0},
    }[arm]


def prepare(source, batch):
    batch = Path(batch).resolve()
    batch.mkdir(parents=True, exist_ok=True)
    if (batch / 'source.pth').exists() or (batch / 'manifest.json').exists():
        raise ValueError('Use a new batch directory to preserve the original source snapshot')
    print(f'Reading source checkpoint: {source}', flush=True)
    checkpoint = torch.load(source, map_location='cpu', weights_only=True)
    args = checkpoint['args']
    state = extract_model_state(checkpoint)
    if (height_model_class(state) is not DepthAnythingV2CNNFusion or args.get('encoder') != 'vitb'
            or args.get('height_activation') != 'softplus' or args.get('height_loss') != 'l1-agl'
            or args.get('max_depth') != 250.):
        raise ValueError('Expected the current Base EdgeNeXt-fusion L1 + AGL checkpoint')
    if args.get('agl_focal', False) or tuple(args.get('agl_height_weights') or (1., 1., 1.)) != (1., 1., 1.):
        raise ValueError('This ablation requires the standard non-focal AGL baseline')
    stats = args['agl_city_stats']
    validate_agl_city_stats(stats, TRAIN, 250.)
    train_ids = [Path(row[0]).stem for row in read_us3d_split(TRAIN)]
    val_ids = sorted(Path(row[0]).stem for row in read_us3d_split(VAL))
    digest = hashlib.sha256('\n'.join(val_ids).encode()).hexdigest()
    if (len(train_ids) != 5331 or len(set(train_ids)) != 5331 or len(val_ids) != 592
            or set(train_ids).intersection(val_ids) or digest != VAL_IDS_SHA256):
        raise ValueError('Expected the 5331/592 GeoPose fold 5 split')
    weight = float(args['agl_weight'])
    configs = {arm: arm_parameters(arm, weight) for arm in ARMS}
    snapshot = {'model': state, 'args': args, 'epoch': checkpoint['epoch'],
                'best_rmse': checkpoint.get('best_rmse')}
    print('Saving a fixed model-only snapshot; all arms start with fresh AdamW.', flush=True)
    torch.save(snapshot, batch / 'source.pth.tmp')
    os.replace(batch / 'source.pth.tmp', batch / 'source.pth')
    (batch / 'cities.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    manifest = {
        'source_original': str(Path(source).resolve()),
        'source_epoch': int(checkpoint['epoch']) + 1,
        'source_steps': checkpoint.get('experiment_steps'),
        'source_best_rmse': checkpoint.get('best_rmse'),
        'train_sha256': sha256(TRAIN), 'val_sha256': sha256(VAL),
        'steps_per_arm': STEPS, 'optimizer': 'fresh AdamW', 'arms': configs,
        'selection': 'Compare latest at equal updates; best is reported separately',
    }
    (batch / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(manifest, indent=2), flush=True)


def training_command(batch, arm, manifest):
    batch = Path(batch).resolve()
    config = manifest['arms'][arm]
    out = batch / arm
    command = [
        sys.executable, '-u', '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', '--nproc_per_node=8',
        'train.py', '--dataset', 'us3d', '--encoder', 'vitb', '--cnn-fusion',
        '--train-split', TRAIN, '--val-split', VAL,
        '--init-from', str(batch / 'source.pth'), '--save-path', str(out),
        '--epochs', '97', '--train-steps', str(STEPS), '--bs', '8', '--micro-batch-size', '8',
        '--lr', '5e-7', '--lr-scheduler', 'constant', '--cnn-backbone-lr', '1e-5', '--cnn-lr', '1e-4',
        '--height-activation', 'softplus', '--height-loss', config['height_loss'],
        '--attention-backend', 'sdpa', '--sampling-mode', 'native', '--img-size', '518',
        '--val-img-size', '518', '--val-tile-overlap', '126', '--val-tile-batch-size', '4',
        '--height-crop-prob', '0.6', '--height-crop-mid-first-prob', '0.5', '--hflip-prob', '0.5',
        '--no-rotate90', '--photometric-prob', '0', '--zero-height-after-epochs', '0',
        '--max-depth', '250', '--num-workers', '2', '--seed', '42',
    ]
    if 'agl_weight' in config:
        command += ['--agl-city-stats', str(batch / 'cities.json'), '--agl-weight', str(config['agl_weight']),
                    '--no-agl-focal', '--agl-height-weights', '1', '1', '1']
    if 'rmse_weight' in config:
        command += ['--rmse-weight', str(config['rmse_weight'])]
    return command


def run(batch, arm):
    batch = Path(batch).resolve()
    manifest = json.loads((batch / 'manifest.json').read_text(encoding='utf-8'))
    if sha256(TRAIN) != manifest['train_sha256'] or sha256(VAL) != manifest['val_sha256']:
        raise ValueError('The split files changed after preparing the ablation')
    out = batch / arm
    out.mkdir()
    command = training_command(batch, arm, manifest)
    record = {**manifest, 'arm': arm, 'configuration': manifest['arms'][arm], 'command': command}
    (out / 'experiment.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps(record, indent=2), flush=True)
    subprocess.run(command, check=True)
    checkpoint = torch.load(out / 'latest.pth', map_location='cpu', weights_only=True)
    if checkpoint.get('experiment_steps') != STEPS:
        raise RuntimeError('The arm did not finish its 8000-update budget')
    print(f'Completed {arm}: {out / "latest.pth"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Prepare and run the four crop-RMSE loss ablations')
    sub = parser.add_subparsers(dest='operation', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--source', required=True)
    prep.add_argument('--batch', required=True)
    execute = sub.add_parser('run')
    execute.add_argument('--batch', required=True)
    execute.add_argument('--arm', choices=ARMS, required=True)
    args = parser.parse_args()
    if args.operation == 'prepare':
        prepare(args.source, args.batch)
    else:
        run(args.batch, args.arm)


if __name__ == '__main__':
    main()
