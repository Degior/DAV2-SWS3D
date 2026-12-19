import argparse
import gc
import json
import logging
import math
import os
import pprint
import random
import tempfile
from contextlib import nullcontext
from pathlib import Path
from statistics import harmonic_mean

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import ConcatDataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from dataset.us3d import US3D
from dataset.us3d_with_heads import US3DWH
from depth_anything_v2.dpt import (
    DepthAnythingV2, DepthAnythingV2CNNFusion, DepthAnythingV2CNNRefinement,
    DepthAnythingV2MagScale, DepthAnythingV2withHeads,
    checkpoint_height_activation, height_model_class,
)
from depth_anything_v2.dinov2_layers.attention import set_attention_backend
from prepare_agl_city_stats import us3d_city, validate_agl_city_stats
from util.dist_helper import setup_distributed
from util.loss import (
    BerHuLoss, HeightLoss, L1AGLLoss, L1AGLMagScaleLoss, L1AGLCropRMSELoss, L1CropRMSELoss, L1MSELoss,
)
from util.inference import predict_height_tiled
from util.metric import METRIC_NAMES, eval_depth
from util.utils import depth_to_colormap, init_log


parser = argparse.ArgumentParser(description='Depth Anything V2 for above-ground height estimation')
parser.add_argument('--encoder', choices=['vits', 'vitb', 'vitl', 'vitg'],
                    help='Defaults to the checkpoint encoder for initialization/resume, otherwise vitl')
parser.add_argument('--attention-backend', choices=['manual', 'sdpa'],
                    help='Fresh training defaults to the original attention; resume inherits the saved backend')
parser.add_argument('--dataset', default='us3d',
                    choices=['us3d', 'us3dwh', 'gamus', 'us3d-gamus', 'ussocom', 'geonrw'])
parser.add_argument('--gamus-root', help='GAMUS directory containing images/train and heights/train')
parser.add_argument('--ussocom-root', help='USSOCOM training Inputs directory or its parent')
parser.add_argument('--geonrw-root', help='Extracted GeoNRW directory containing city directories')
parser.add_argument('--geonrw-dgm-root', help='Directory with terrain tiles matching the GeoNRW training images')
parser.add_argument('--train-split', default='dataset/splits/us3d/train.txt')
parser.add_argument('--val-split', default='dataset/splits/us3d/val.txt')
parser.add_argument('--freeze-backbone', action='store_true')
parser.add_argument('--img-size', default=518, type=int)
parser.add_argument('--sampling-mode', choices=['resize', 'native'],
                    help='Fresh US3D training uses native crops; resume inherits the checkpoint mode')
parser.add_argument('--height-crop-prob', type=float,
                    help='Probability of targeting objects from 5 m in a native US3D training crop; defaults to 0')
parser.add_argument('--height-crop-mid-first-prob', type=float,
                    help='Probability of trying 5-20 m first on a targeted crop; defaults to 0.5')
parser.add_argument('--val-img-size', type=int,
                    help='Validation input/tile size; defaults to --img-size, resume inherits the saved value')
parser.add_argument('--val-tile-batch-size', type=int,
                    help='Tiles per validation forward pass; defaults to the microbatch size, resume inherits it')
parser.add_argument('--val-tile-overlap', type=int,
                    help='Native validation tile overlap (default: 126; resume inherits the saved value)')
parser.add_argument('--min-depth', default=0.1, type=float,
                    help='Minimum training target height before zero-height inclusion; validation includes zero heights')
parser.add_argument('--zero-height-after-epochs', type=int,
                    help='Include zero heights after N completed epochs (default: 15; resume uses checkpoint setting)')
parser.add_argument('--max-depth', default=250.0, type=float)
parser.add_argument('--height-activation', choices=['sigmoid', 'softplus'],
                    help='Fresh training defaults to sigmoid; resume uses the checkpoint activation')
parser.add_argument('--epochs', default=40, type=int)
parser.add_argument('--train-steps', type=int,
                    help='Total updates in a step-budgeted experiment; resume restores the experiment counter')
parser.add_argument('--reset-best', action='store_true', help='Track best validation RMSE within this run')
parser.add_argument('--bs', default=2, type=int)
parser.add_argument('--micro-batch-size', type=int,
                    help='Images per forward pass; --bs remains the effective per-GPU optimizer batch')
parser.add_argument('--height-loss', choices=['berhu', 'l1-mse', 'l1-agl', 'l1-rmse', 'l1-agl-rmse'],
                    help='US3D height loss; fresh/legacy runs use berhu, resume inherits the saved loss')
parser.add_argument('--rmse-weight', type=float,
                    help='Mean per-valid-crop RMSE weight for l1-rmse/l1-agl-rmse (default: 1)')
parser.add_argument('--mse-weight', type=float,
                    help='Squared-error coefficient for l1-mse (default: 0.05; resume inherits it)')
parser.add_argument('--agl-city-stats',
                    help='Training-city statistics JSON from prepare_agl_city_stats.py; resume inherits the data')
parser.add_argument('--agl-weight', type=float,
                    help='City-normalized AGL coefficient; defaults to 0.1 times the harmonic mean of city variances')
parser.add_argument('--agl-focal', action=argparse.BooleanOptionalAction,
                    help='Use focal squared errors in AGL; resume inherits the saved setting')
parser.add_argument('--agl-height-weights', nargs=3, type=float, metavar=('LOW', 'MID', 'HIGH'),
                    help='AGL numerator weights for GT <5, 5-20 and >=20 m, normalized per city; default: 1 1 1')
parser.add_argument('--mag-scale', action=argparse.BooleanOptionalAction,
                    help='Train MAG and scale with native US3D crops and l1-agl; resume inherits the setting')
parser.add_argument('--cnn-refinement', action=argparse.BooleanOptionalAction,
                    help='Refine height logits with a multiscale RGB CNN; resume inherits the architecture')
parser.add_argument('--cnn-fusion', action=argparse.BooleanOptionalAction,
                    help='Fuse a pretrained EdgeNeXt-S pyramid into the monocular DPT decoder')
parser.add_argument('--cnn-pretrained', help='Local EdgeNeXt-S USI weights for initial CNN fusion training')
parser.add_argument('--cnn-backbone-lr', type=float,
                    help='Pretrained EdgeNeXt LR (default: 1e-5; resume restores the optimizer state)')
parser.add_argument('--cnn-lr', type=float,
                    help='New CNN refinement/fusion layer LR (default: 1e-4; resume restores the optimizer state)')
parser.add_argument('--num-workers', default=4, type=int)
parser.add_argument('--lr', default=5e-6, type=float)
parser.add_argument('--lr-scheduler', default='constant', choices=['constant', 'poly'])
parser.add_argument('--hflip-prob', default=0.5, type=float)
parser.add_argument('--rotate90', action=argparse.BooleanOptionalAction,
                    help='Random right-angle rotations of native training crops; resume inherits the setting')
parser.add_argument('--photometric-prob', type=float,
                    help='Brightness/contrast augmentation probability before RGB normalization; default: 0')
parser.add_argument('--angle-unit', default='radians', choices=['radians', 'degrees'])
parser.add_argument('--lambda-scale', default=0.05, type=float)
parser.add_argument('--lambda-angle', default=0.05, type=float)
parser.add_argument('--pretrained-from', type=str)
parser.add_argument('--init-from', help='Initialize the full model from a checkpoint without resuming training')
parser.add_argument('--resume', type=str)
parser.add_argument('--resume-lr', type=float,
                    help='Override the backbone learning rate on resume while preserving optimizer state')
parser.add_argument('--resume-decoder-lr', type=float,
                    help='Set the target DPT decoder LR on resume with a constant backbone LR')
parser.add_argument('--decoder-lr-ramp-steps', type=int,
                    help='Linearly ramp from the saved DPT decoder LR over this many optimizer updates')
parser.add_argument('--save-path', type=str, required=True)
parser.add_argument('--seed', default=42, type=int)
parser.add_argument('--local-rank', default=0, type=int)
parser.add_argument('--port', default=None, type=int)


MODEL_CONFIGS = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]},
}

AGL_HEIGHT_LOSSES = {'l1-agl', 'l1-agl-rmse'}
CROP_RMSE_HEIGHT_LOSSES = {'l1-rmse', 'l1-agl-rmse'}
ACCUMULATING_HEIGHT_LOSSES = {'l1-mse'} | AGL_HEIGHT_LOSSES | CROP_RMSE_HEIGHT_LOSSES


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def freeze_structurally_unused_parameters(model):
    # DINO's mask token is only used for masked pretraining. DPT refinenet4 is
    # called without a skip tensor, so its first residual unit is also unused.
    model.pretrained.mask_token.requires_grad_(False)
    for param in model.depth_head.scratch.refinenet4.resConfUnit1.parameters():
        param.requires_grad = False


def extract_model_state(checkpoint):
    state = checkpoint.get('model', checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if not isinstance(state, dict):
        raise ValueError('Checkpoint does not contain a model state dict')
    state = {
        key.removeprefix('module.'): value
        for key, value in state.items()
        if torch.is_tensor(value)
    }
    if not state:
        raise ValueError('Checkpoint model state dict is empty')
    return state


def load_pretrained_backbone(model, path, logger):
    checkpoint = torch.load(path, map_location='cpu')
    state = extract_model_state(checkpoint)
    backbone_state = {key: value for key, value in state.items() if key.startswith('pretrained.')}
    if not backbone_state:
        raise ValueError(f'No pretrained.* weights found in {path}')
    incompatible = model.load_state_dict(backbone_state, strict=False)
    logger.info(
        'Loaded %d backbone tensors from %s (%d missing, %d unexpected)',
        len(backbone_state), path, len(incompatible.missing_keys), len(incompatible.unexpected_keys)
    )


def load_model_weights(model, checkpoint, *, initialize=False):
    state = extract_model_state(checkpoint)
    if (initialize and isinstance(model, (DepthAnythingV2CNNRefinement, DepthAnythingV2CNNFusion))
            and height_model_class(state) is DepthAnythingV2):
        state.update({key: value for key, value in model.state_dict().items()
                      if key.startswith(('depth_head.cnn_refinement.', 'depth_head.cnn_fusion.'))})
    model.load_state_dict(state, strict=True)


def build_optimizer(model, args):
    groups = []
    if not args.freeze_backbone:
        groups.append({
            'params': list(model.pretrained.parameters()),
            'lr': args.lr,
            'name': 'backbone',
        })
    groups.append({
        'params': [param for name, param in model.depth_head.named_parameters()
                   if not name.startswith(('cnn_refinement.', 'cnn_fusion.'))],
        'lr': args.lr * 10.0,
        'name': 'depth_head',
    })
    if model.depth_head.cnn_refinement is not None:
        groups.append({'params': list(model.depth_head.cnn_refinement.parameters()),
                       'lr': args.cnn_lr, 'name': 'cnn_refinement'})
    if model.depth_head.cnn_fusion is not None:
        cnn = model.depth_head.cnn_fusion
        groups.append({'params': list(cnn.encoder.parameters()),
                       'lr': args.cnn_backbone_lr, 'name': 'cnn_backbone'})
        groups.append({'params': list(cnn.projections.parameters()),
                       'lr': args.cnn_lr, 'name': 'cnn_fusion'})
    if args.dataset == 'us3dwh' or args.mag_scale:
        params = list(model.scale_head.parameters())
        if args.dataset == 'us3dwh':
            params.extend(model.angle_head.parameters())
        groups.append({'params': params, 'lr': args.lr * 10.0, 'name': 'aux_heads'})

    optimizer = AdamW(groups, betas=(0.9, 0.999), weight_decay=0.01)
    optimized = {id(param) for group in optimizer.param_groups for param in group['params']}
    missing = [name for name, param in model.named_parameters() if param.requires_grad and id(param) not in optimized]
    if missing:
        raise RuntimeError(f'Trainable parameters missing from optimizer: {missing[:10]}')
    return optimizer


def reduce_metric_dict(metric_sums, metric_counts):
    for name in metric_sums:
        dist.all_reduce(metric_sums[name])
        dist.all_reduce(metric_counts[name])
    return {
        name: (metric_sums[name] / metric_counts[name]).item()
        for name in metric_sums
        if metric_counts[name].item() > 0
    }


def save_checkpoint(checkpoint, destination):
    destination = Path(destination)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.tmp', delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(checkpoint, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def ramp_learning_rate(start, target, ramp_steps, completed_steps):
    if ramp_steps <= 1 or completed_steps >= ramp_steps - 1:
        return target
    return start + (target - start) * completed_steps / (ramp_steps - 1)


def validate_epoch(model, valloader, args, device, writer, epoch):
    model.eval()
    metric_names = list(METRIC_NAMES)
    if args.dataset == 'us3dwh':
        metric_names += ['scale_log_mae', 'angle_mae_deg']
    if args.mag_scale:
        metric_names += ['mag_rmse_px', 'scale_mae_px_per_m']
    metric_sums = {name: torch.zeros((), device=device) for name in metric_names}
    metric_counts = {name: torch.zeros((), device=device) for name in metric_names}

    for i, sample in enumerate(valloader):
        img = sample['image'].to(device, non_blocking=True).float()
        depth = sample['depth'].to(device, non_blocking=True)[0]
        valid_mask = sample['valid_mask'].to(device, non_blocking=True)[0]
        with torch.no_grad():
            if args.sampling_mode == 'native':
                tiled = predict_height_tiled(
                    model.module, img, args.val_img_size, args.val_tile_overlap,
                    batch_size=args.val_tile_batch_size, return_mag_scale=args.mag_scale,
                )
                pred = (tiled['depth'] if args.mag_scale else tiled)[0]
            else:
                outputs = model(img)
                pred = outputs['depth'] if args.dataset == 'us3dwh' else outputs
                pred = F.interpolate(
                    pred[:, None], depth.shape[-2:], mode='bilinear', align_corners=True
                )[0, 0]

        eval_mask = (
            valid_mask.bool() & torch.isfinite(depth) & torch.isfinite(pred)
            & (depth >= 0.0) & (depth <= args.max_depth)
        )
        current = eval_depth(pred[eval_mask], depth[eval_mask])
        for name, value in current.items():
            metric_sums[name] += value
            metric_counts[name] += 1

        if args.mag_scale:
            scale_gt = sample['scale'].to(device)[0]
            metric_sums['scale_mae_px_per_m'] += (tiled['scale'] - scale_gt).abs()
            metric_counts['scale_mae_px_per_m'] += 1
            if eval_mask.any():
                mag_error = tiled['mag'][0][eval_mask] - depth[eval_mask] * scale_gt
                metric_sums['mag_rmse_px'] += mag_error.square().mean().sqrt()
                metric_counts['mag_rmse_px'] += 1

        if args.dataset == 'us3dwh':
            scale_gt = sample['scale'].to(device)
            angle_gt = sample['angle'].to(device)
            metric_sums['scale_log_mae'] += torch.abs(
                outputs['scale'] - torch.log(scale_gt.clamp_min(1e-6))
            ).mean()
            metric_counts['scale_log_mae'] += 1
            angle_diff = torch.atan2(
                torch.sin(outputs['angle'] - angle_gt),
                torch.cos(outputs['angle'] - angle_gt),
            ).abs()
            metric_sums['angle_mae_deg'] += torch.rad2deg(angle_diff).mean()
            metric_counts['angle_mae_deg'] += 1

        if writer is not None and i == 0:
            image_vis = img[0].detach().cpu()
            mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
            std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
            image_vis = (image_vis * std + mean).clamp(0, 1)
            writer.add_image('val/image', image_vis, epoch)
            writer.add_image('val/pred_height_color', depth_to_colormap(pred.detach().cpu()), epoch)
            writer.add_image('val/gt_height_color', depth_to_colormap(depth.detach().cpu()), epoch)

    return reduce_metric_dict(metric_sums, metric_counts)


def main():
    args = parser.parse_args()
    if sum(bool(path) for path in (args.pretrained_from, args.init_from, args.resume)) > 1:
        parser.error('--pretrained-from, --init-from and --resume are mutually exclusive')
    use_validation = args.dataset in {'us3d', 'us3dwh', 'us3d-gamus'}
    uses_gamus = args.dataset in {'gamus', 'us3d-gamus'}
    if args.resume_lr is not None:
        if not args.resume or not math.isfinite(args.resume_lr) or args.resume_lr <= 0:
            parser.error('--resume-lr requires --resume and a finite positive learning rate')
        args.lr = args.resume_lr
    if not 0.0 <= args.hflip_prob <= 1.0:
        parser.error('--hflip-prob must be between 0 and 1')
    if args.min_depth < 0 or args.max_depth <= args.min_depth:
        parser.error('Expected 0 <= min-depth < max-depth')

    resume_checkpoint = torch.load(args.resume, map_location='cpu') if args.resume else None
    saved_args = resume_checkpoint.get('args', {}) if resume_checkpoint is not None else {}
    saved_cnn = (resume_checkpoint is not None
                 and height_model_class(extract_model_state(resume_checkpoint)) is DepthAnythingV2CNNRefinement)
    saved_fusion = (resume_checkpoint is not None
                    and height_model_class(extract_model_state(resume_checkpoint)) is DepthAnythingV2CNNFusion)
    if args.cnn_fusion is None:
        args.cnn_fusion = saved_fusion
    elif resume_checkpoint is not None and args.cnn_fusion != saved_fusion:
        parser.error('--cnn-fusion must match the resumed checkpoint architecture')
    if args.cnn_refinement is None:
        args.cnn_refinement = saved_cnn
    elif resume_checkpoint is not None and args.cnn_refinement != saved_cnn:
        parser.error('--cnn-refinement must match the resumed checkpoint architecture')
    if args.cnn_refinement and args.cnn_fusion:
        parser.error('--cnn-refinement and --cnn-fusion are mutually exclusive')
    if args.cnn_lr is not None and not (args.cnn_refinement or args.cnn_fusion):
        parser.error('--cnn-lr requires --cnn-refinement or --cnn-fusion')
    if saved_cnn or saved_fusion:
        if 'optimizer' not in resume_checkpoint:
            parser.error('CNN resume requires a checkpoint with an optimizer state')
        saved_cnn_lr = saved_args.get('cnn_lr', 1e-4)
        if args.cnn_lr is not None and args.cnn_lr != saved_cnn_lr:
            parser.error('--cnn-lr must match the resumed checkpoint')
        args.cnn_lr = saved_cnn_lr
    elif (args.cnn_refinement or args.cnn_fusion) and args.cnn_lr is None:
        args.cnn_lr = 1e-4
    if (args.cnn_refinement or args.cnn_fusion) and (not math.isfinite(args.cnn_lr) or args.cnn_lr <= 0):
        parser.error('--cnn-lr must be finite and positive')
    if args.cnn_backbone_lr is not None and not args.cnn_fusion:
        parser.error('--cnn-backbone-lr requires --cnn-fusion')
    if args.cnn_fusion:
        saved_cnn_backbone_lr = saved_args.get('cnn_backbone_lr', 1e-5)
        if saved_fusion and args.cnn_backbone_lr is not None and args.cnn_backbone_lr != saved_cnn_backbone_lr:
            parser.error('--cnn-backbone-lr must match the resumed checkpoint')
        if args.cnn_backbone_lr is None:
            args.cnn_backbone_lr = saved_cnn_backbone_lr
        if not math.isfinite(args.cnn_backbone_lr) or args.cnn_backbone_lr <= 0:
            parser.error('--cnn-backbone-lr must be finite and positive')
    if args.cnn_pretrained and (not args.cnn_fusion or args.resume):
        parser.error('--cnn-pretrained requires initial --cnn-fusion training, without --resume')
    args.cnn_pretrained_sha256 = saved_args.get('cnn_pretrained_sha256')
    for key in ('ussocom_root', 'geonrw_root', 'geonrw_dgm_root'):
        setattr(args, key, getattr(args, key) or saved_args.get(key))
    uses_geotiffs = bool(args.ussocom_root or args.geonrw_root)
    if resume_checkpoint is not None and (
            uses_gamus or uses_geotiffs or saved_args.get('dataset') in {'gamus', 'us3d-gamus'}):
        if (args.dataset != saved_args.get('dataset')
                or bool(args.ussocom_root) != bool(saved_args.get('ussocom_root'))
                or bool(args.geonrw_root) != bool(saved_args.get('geonrw_root'))):
            parser.error('--resume must use the same training datasets; use --init-from to transfer weights')
    if uses_gamus:
        args.gamus_root = args.gamus_root or saved_args.get('gamus_root')
        if not args.gamus_root:
            parser.error('--dataset gamus or us3d-gamus requires --gamus-root')
    elif args.gamus_root:
        parser.error('--gamus-root requires --dataset gamus or us3d-gamus')
    if args.dataset == 'ussocom' and not args.ussocom_root:
        parser.error('--dataset ussocom requires --ussocom-root')
    if args.dataset == 'geonrw' or args.geonrw_root or args.geonrw_dgm_root:
        if not args.geonrw_root or not args.geonrw_dgm_root:
            parser.error('GeoNRW requires both --geonrw-root and --geonrw-dgm-root')
    if args.dataset == 'us3dwh' and uses_geotiffs:
        parser.error('USSOCOM and GeoNRW provide height targets only and cannot be used with us3dwh')
    if not use_validation and args.reset_best:
        parser.error('--reset-best requires validation')
    if args.train_steps is None:
        args.train_steps = saved_args.get('train_steps')
    experiment_steps = int(resume_checkpoint.get('experiment_steps', 0)) if resume_checkpoint else 0
    if args.train_steps is not None and args.train_steps <= experiment_steps:
        parser.error('--train-steps must exceed the saved experiment step counter')
    if args.resume_decoder_lr is None:
        args.resume_decoder_lr = saved_args.get('resume_decoder_lr')
    if args.decoder_lr_ramp_steps is None:
        args.decoder_lr_ramp_steps = saved_args.get('decoder_lr_ramp_steps') or 0
    if args.decoder_lr_ramp_steps < 0 or (args.decoder_lr_ramp_steps and args.resume_decoder_lr is None):
        parser.error('--decoder-lr-ramp-steps must be nonnegative and requires --resume-decoder-lr')
    if args.resume_decoder_lr is not None:
        if not math.isfinite(args.resume_decoder_lr) or args.resume_decoder_lr <= 0:
            parser.error('--resume-decoder-lr must be finite and positive')
        if resume_checkpoint is None or 'optimizer' not in resume_checkpoint:
            parser.error('--resume-decoder-lr requires a checkpoint with an optimizer state')
        if args.lr_scheduler != 'constant' or args.train_steps is None:
            parser.error('--resume-decoder-lr requires --lr-scheduler constant and --train-steps')
    args.height_loss = args.height_loss or saved_args.get('height_loss', 'berhu')
    if args.height_loss in CROP_RMSE_HEIGHT_LOSSES:
        if args.rmse_weight is None:
            args.rmse_weight = saved_args.get('rmse_weight')
        if args.rmse_weight is None:
            args.rmse_weight = 1.0
        if not math.isfinite(args.rmse_weight) or args.rmse_weight < 0:
            parser.error('--rmse-weight must be finite and nonnegative')
    elif args.rmse_weight is not None:
        parser.error('--rmse-weight requires --height-loss l1-rmse or l1-agl-rmse')
    saved_mag_scale = saved_args.get('mag_scale', False)
    if args.mag_scale is None:
        args.mag_scale = saved_mag_scale
    elif resume_checkpoint is not None and args.mag_scale != saved_mag_scale:
        parser.error('--mag-scale must match the resumed checkpoint architecture')
    if args.mag_scale and (args.dataset != 'us3d' or args.height_loss != 'l1-agl'):
        parser.error('--mag-scale requires --dataset us3d --height-loss l1-agl')
    if (args.cnn_refinement or args.cnn_fusion) and (args.mag_scale or args.dataset == 'us3dwh'):
        parser.error('CNN refinement/fusion requires a height-only model')
    if args.mse_weight is None:
        args.mse_weight = saved_args.get('mse_weight', 0.05)
    if args.micro_batch_size is None:
        args.micro_batch_size = saved_args.get('micro_batch_size', args.bs)
    if not math.isfinite(args.mse_weight) or args.mse_weight < 0:
        parser.error('--mse-weight must be finite and nonnegative')
    if args.bs < 1 or args.micro_batch_size < 1 or args.bs % args.micro_batch_size:
        parser.error('--bs must be positive and divisible by --micro-batch-size')
    if (args.dataset != 'us3d' or uses_geotiffs) and args.height_loss != 'berhu':
        parser.error('Non-BerHu height losses require training on US3D only')
    if args.micro_batch_size != args.bs and args.height_loss not in ACCUMULATING_HEIGHT_LOSSES:
        parser.error('Gradient accumulation requires an L1-based height loss')
    if args.height_loss in AGL_HEIGHT_LOSSES:
        try:
            if args.agl_city_stats is not None:
                city_stats = json.loads(Path(args.agl_city_stats).read_text(encoding='utf-8'))
            else:
                city_stats = saved_args.get('agl_city_stats')
            validate_agl_city_stats(city_stats, args.train_split, args.max_depth, with_mag=args.mag_scale)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        args.agl_city_stats = city_stats
        if args.agl_weight is None:
            args.agl_weight = saved_args.get('agl_weight')
        if args.agl_weight is None:
            args.agl_weight = 0.1 * harmonic_mean(
                stats['variance_m2'] for stats in city_stats['cities'].values()
            )
        if not math.isfinite(args.agl_weight) or args.agl_weight < 0:
            parser.error('--agl-weight must be finite and nonnegative')
        if args.agl_focal is None:
            args.agl_focal = saved_args.get('agl_focal', False)
        if args.agl_height_weights is None:
            args.agl_height_weights = saved_args.get('agl_height_weights') or (1.0, 1.0, 1.0)
        args.agl_height_weights = tuple(args.agl_height_weights)
        if any(not math.isfinite(w) or w <= 0 for w in args.agl_height_weights):
            parser.error('--agl-height-weights must be finite and positive')
    elif (args.agl_city_stats is not None or args.agl_weight is not None
          or args.agl_focal or args.agl_height_weights is not None):
        parser.error('AGL parameters require --height-loss l1-agl or l1-agl-rmse')
    args.attention_backend = args.attention_backend or saved_args.get('attention_backend', 'manual')
    if args.sampling_mode is None:
        args.sampling_mode = saved_args.get(
            'sampling_mode', 'resize' if resume_checkpoint is not None or args.dataset == 'us3dwh' else 'native'
        )
    if args.mag_scale and args.sampling_mode != 'native':
        parser.error('--mag-scale requires --sampling-mode native to preserve VFLOW pixel units')
    if args.rotate90 is None:
        args.rotate90 = saved_args.get('rotate90', False)
    if args.photometric_prob is None:
        args.photometric_prob = saved_args.get('photometric_prob', 0.0)
    if not 0 <= args.photometric_prob <= 1:
        parser.error('--photometric-prob must be between 0 and 1')
    if (args.rotate90 or args.photometric_prob) and args.sampling_mode != 'native':
        parser.error('Native augmentations require --sampling-mode native')
    if args.height_crop_prob is None:
        args.height_crop_prob = saved_args.get('height_crop_prob', 0.0)
    if args.height_crop_mid_first_prob is None:
        args.height_crop_mid_first_prob = saved_args.get('height_crop_mid_first_prob', 0.5)
    if not 0.0 <= args.height_crop_prob <= 1.0:
        parser.error('--height-crop-prob must be between 0 and 1')
    if not 0.0 <= args.height_crop_mid_first_prob <= 1.0:
        parser.error('--height-crop-mid-first-prob must be between 0 and 1')
    if args.height_crop_prob and args.sampling_mode != 'native':
        parser.error('--height-crop-prob requires --sampling-mode native')
    if (uses_gamus or uses_geotiffs) and args.sampling_mode != 'native':
        parser.error('GAMUS, USSOCOM and GeoNRW require --sampling-mode native')
    if args.sampling_mode == 'native':
        if args.dataset == 'us3dwh':
            parser.error('--dataset us3dwh requires --sampling-mode resize')
        if args.img_size < 14 or args.img_size % 14:
            parser.error('--img-size must be a positive multiple of 14 for native crops')
    if use_validation:
        if args.val_img_size is None:
            args.val_img_size = saved_args.get('val_img_size', args.img_size)
        if args.val_tile_batch_size is None:
            args.val_tile_batch_size = saved_args.get('val_tile_batch_size', args.micro_batch_size)
        if args.val_img_size < 1:
            parser.error('--val-img-size must be positive')
        if args.val_tile_batch_size < 1:
            parser.error('--val-tile-batch-size must be positive')
        if args.val_tile_overlap is None:
            args.val_tile_overlap = saved_args.get('val_tile_overlap', 126)
        validation_inference = {'sampling_mode': args.sampling_mode, 'img_size': args.val_img_size}
        if args.sampling_mode == 'native':
            if args.val_img_size < 14 or args.val_img_size % 14:
                parser.error('--val-img-size must be a positive multiple of 14 for native tiles')
            if not 0 <= args.val_tile_overlap < args.val_img_size:
                parser.error('--val-tile-overlap must be between 0 and --val-img-size - 1')
            validation_inference['overlap'] = args.val_tile_overlap
    init_checkpoint = torch.load(args.init_from, map_location='cpu') if args.init_from else None
    weight_checkpoint = resume_checkpoint if resume_checkpoint is not None else init_checkpoint
    if weight_checkpoint is not None:
        saved_activation = checkpoint_height_activation(weight_checkpoint)
        if args.height_activation is not None and args.height_activation != saved_activation:
            parser.error('--height-activation must match the checkpoint')
        checkpoint_args = weight_checkpoint.get('args', {})
        saved_encoder = checkpoint_args.get('encoder')
        if args.encoder and saved_encoder and args.encoder != saved_encoder:
            parser.error('--encoder must match the checkpoint')
        args.encoder = args.encoder or saved_encoder
        if 'max_depth' in checkpoint_args and args.max_depth != checkpoint_args['max_depth']:
            parser.error('--max-depth must match the checkpoint')
        args.height_activation = saved_activation
    else:
        args.height_activation = args.height_activation or (
            'softplus' if args.cnn_refinement or args.cnn_fusion else 'sigmoid')
    args.encoder = args.encoder or 'vitl'
    if (args.cnn_refinement or args.cnn_fusion) and args.height_activation != 'softplus':
        parser.error('CNN refinement/fusion requires Softplus height activation')
    full_fusion_weights = (weight_checkpoint is not None
                           and height_model_class(extract_model_state(weight_checkpoint)) is DepthAnythingV2CNNFusion)
    if args.cnn_fusion and not full_fusion_weights and not args.cnn_pretrained:
        parser.error('Initial --cnn-fusion training requires --cnn-pretrained with local EdgeNeXt-S weights')
    if full_fusion_weights and args.cnn_pretrained:
        parser.error('A full CNN fusion checkpoint already contains EdgeNeXt weights; omit --cnn-pretrained')
    if args.zero_height_after_epochs is None:
        args.zero_height_after_epochs = saved_args.get('zero_height_after_epochs', 15 if use_validation else 0)
    if args.zero_height_after_epochs < 0:
        parser.error('--zero-height-after-epochs must be nonnegative')

    logger = init_log('global', logging.INFO)
    logger.propagate = False
    rank, world_size = setup_distributed(port=args.port)
    local_rank = int(os.environ['LOCAL_RANK'])
    device = torch.device('cuda', local_rank)

    seed_everything(args.seed + rank)
    cudnn.enabled = True
    cudnn.benchmark = True
    if rank == 0:
        os.makedirs(args.save_path, exist_ok=True)
    dist.barrier(device_ids=[local_rank])

    writer = SummaryWriter(args.save_path) if rank == 0 else None
    if rank == 0:
        logger.info('%s\n', pprint.pformat({**vars(args), 'ngpus': world_size}))

    size = (args.img_size, args.img_size)
    crop_kwargs = {
        'height_crop_prob': args.height_crop_prob, 'max_depth': args.max_depth,
        'height_crop_mid_first_prob': args.height_crop_mid_first_prob,
    }
    aug_kwargs = {'rotate90': args.rotate90, 'photometric_prob': args.photometric_prob}
    trainsets = {}
    if use_validation:
        if args.dataset == 'us3dwh':
            dataset_class = US3DWH
            dataset_kwargs = {'angle_unit': args.angle_unit}
            train_kwargs = dataset_kwargs
            if args.hflip_prob > 0 and rank == 0:
                logger.warning('Horizontal flip is disabled for us3dwh until the angle convention is specified.')
        else:
            dataset_class = US3D
            dataset_kwargs = {'sampling_mode': args.sampling_mode, 'with_scale': args.mag_scale}
            train_kwargs = dict(dataset_kwargs, **crop_kwargs, **aug_kwargs)
        trainsets['US3D'] = dataset_class(args.train_split, 'train', size=size, **train_kwargs)
        val_size = (args.val_img_size, args.val_img_size)
        valset = dataset_class(args.val_split, 'val', size=val_size, **dataset_kwargs)
    if uses_gamus:
        from dataset.gamus import GAMUS

        trainsets['GAMUS'] = GAMUS(args.gamus_root, size, **crop_kwargs, **aug_kwargs)
    if uses_geotiffs:
        from dataset.surface_height import GeoNRW, USSOCOM

        if args.ussocom_root:
            trainsets['USSOCOM'] = USSOCOM(args.ussocom_root, size, **crop_kwargs, **aug_kwargs)
        if args.geonrw_root:
            trainsets['GeoNRW'] = GeoNRW(args.geonrw_root, args.geonrw_dgm_root, size, **crop_kwargs, **aug_kwargs)
    trainset = ConcatDataset(list(trainsets.values())) if len(trainsets) > 1 else next(iter(trainsets.values()))
    trainsampler = torch.utils.data.distributed.DistributedSampler(
        trainset, num_replicas=world_size, rank=rank, shuffle=True
    )
    trainloader = DataLoader(
        trainset, batch_size=args.bs, pin_memory=True, num_workers=args.num_workers,
        drop_last=True, sampler=trainsampler, persistent_workers=args.num_workers > 0,
    )
    if use_validation:
        valsampler = torch.utils.data.distributed.DistributedSampler(
            valset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False
        )
        valloader = DataLoader(
            valset, batch_size=1, pin_memory=True, num_workers=args.num_workers,
            drop_last=False, sampler=valsampler, persistent_workers=args.num_workers > 0,
            prefetch_factor=1 if args.num_workers > 0 else None,
        )
    start_batch = int(resume_checkpoint.get('next_batch', 0)) if resume_checkpoint else 0
    if not 0 <= start_batch < len(trainloader):
        parser.error('Invalid saved batch position or an empty training loader')
    if start_batch and (saved_args.get('bs') != args.bs
                        or resume_checkpoint.get('world_size') != world_size
                        or resume_checkpoint.get('train_loader_batches') != len(trainloader)):
        parser.error('Resuming a partial epoch requires the same batch size, GPU count and loader length')

    model_class = DepthAnythingV2
    if args.mag_scale:
        model_class = DepthAnythingV2MagScale
    elif args.dataset == 'us3dwh':
        model_class = DepthAnythingV2withHeads
    elif args.cnn_refinement:
        model_class = DepthAnythingV2CNNRefinement
    elif args.cnn_fusion:
        model_class = DepthAnythingV2CNNFusion
    model = model_class(**{**MODEL_CONFIGS[args.encoder], 'max_depth': args.max_depth,
                           'height_activation': args.height_activation})
    set_attention_backend(model, args.attention_backend)

    if args.pretrained_from:
        load_pretrained_backbone(model, args.pretrained_from, logger)
    elif weight_checkpoint is not None:
        load_model_weights(model, weight_checkpoint, initialize=bool(args.init_from))
        if rank == 0:
            logger.info('Loaded model from %s', args.resume or args.init_from)
    if args.cnn_pretrained:
        args.cnn_pretrained_sha256 = model.depth_head.cnn_fusion.load_pretrained(args.cnn_pretrained)
        if rank == 0:
            logger.info('Loaded pretrained EdgeNeXt-S from %s (SHA256 %s)',
                        args.cnn_pretrained, args.cnn_pretrained_sha256)
    del init_checkpoint, weight_checkpoint

    freeze_structurally_unused_parameters(model)
    if args.freeze_backbone:
        for param in model.pretrained.parameters():
            param.requires_grad = False

    model.to(device)
    optimizer = build_optimizer(model, args)
    model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[local_rank], output_device=local_rank,
        broadcast_buffers=False, find_unused_parameters=False,
    )

    if args.dataset == 'us3dwh':
        criterion = HeightLoss(
            lambda_scale=args.lambda_scale,
            lambda_angle=args.lambda_angle,
        ).to(device)
    elif args.height_loss == 'l1-mse':
        criterion = L1MSELoss(mse_weight=args.mse_weight).to(device)
    elif args.height_loss == 'l1-rmse':
        criterion = L1CropRMSELoss(rmse_weight=args.rmse_weight).to(device)
    elif args.height_loss in AGL_HEIGHT_LOSSES:
        cities = args.agl_city_stats['cities']
        city_indices = {city: i for i, city in enumerate(sorted(cities))}
        loss_kwargs = {
            'city_means': [cities[city]['mean_m'] for city in city_indices],
            'agl_weight': args.agl_weight,
            'focal': args.agl_focal,
            'height_weights': args.agl_height_weights,
        }
        if args.mag_scale:
            criterion = L1AGLMagScaleLoss(
                **loss_kwargs, mag_city_means=[cities[city]['mag_mean_px'] for city in city_indices],
            ).to(device)
        elif args.height_loss == 'l1-agl-rmse':
            criterion = L1AGLCropRMSELoss(**loss_kwargs, rmse_weight=args.rmse_weight).to(device)
        else:
            criterion = L1AGLLoss(**loss_kwargs).to(device)
    else:
        criterion = BerHuLoss().to(device)

    decoder_group = None
    start_epoch = 0
    best_rmse = math.inf
    if resume_checkpoint is not None:
        if 'optimizer' in resume_checkpoint:
            configured_lrs = [group['lr'] for group in optimizer.param_groups]
            optimizer.load_state_dict(resume_checkpoint['optimizer'])
            if args.resume_lr is not None:
                for group, lr in zip(optimizer.param_groups, configured_lrs):
                    if not group.get('name', '').startswith('cnn_'):
                        group['lr'] = lr
            if args.resume_decoder_lr is not None:
                decoder_group = next(group for group in optimizer.param_groups if group['name'] == 'depth_head')
                same_ramp = (args.resume_decoder_lr == saved_args.get('resume_decoder_lr')
                             and args.decoder_lr_ramp_steps == saved_args.get('decoder_lr_ramp_steps'))
                if same_ramp:
                    args.decoder_lr_start = saved_args['decoder_lr_start']
                    args.decoder_lr_start_step = saved_args['decoder_lr_start_step']
                else:
                    args.decoder_lr_start = decoder_group['lr']
                    args.decoder_lr_start_step = experiment_steps
                decoder_group['lr'] = ramp_learning_rate(
                    args.decoder_lr_start, args.resume_decoder_lr, args.decoder_lr_ramp_steps,
                    experiment_steps - args.decoder_lr_start_step,
                )
        start_epoch = int(resume_checkpoint.get('epoch', -1)) + 1
    if resume_checkpoint is not None and use_validation:
        saved_validation_min_depth = resume_checkpoint.get(
            'validation_min_depth', saved_args.get('min_depth', 'legacy')
        )
        saved_validation_inference = resume_checkpoint.get('validation_inference', {
            'sampling_mode': saved_args.get('sampling_mode', 'resize'),
            'img_size': saved_args.get('img_size', 518),
        })
        agl_config_changed = args.height_loss in AGL_HEIGHT_LOSSES and (
            saved_args.get('height_loss') != args.height_loss
            or saved_args.get('agl_weight') != args.agl_weight
            or saved_args.get('agl_focal', False) != args.agl_focal
            or tuple(saved_args.get('agl_height_weights') or (1.0, 1.0, 1.0)) != args.agl_height_weights
            or saved_args.get('agl_city_stats') != args.agl_city_stats
        )
        rmse_config_changed = (
            args.height_loss in CROP_RMSE_HEIGHT_LOSSES or saved_args.get('height_loss') in CROP_RMSE_HEIGHT_LOSSES
        ) and (args.height_loss != saved_args.get('height_loss')
               or args.rmse_weight != saved_args.get('rmse_weight'))
        if agl_config_changed or rmse_config_changed:
            if rank == 0:
                logger.info('Tracking best RMSE from the first epoch with this loss configuration')
        elif saved_validation_inference != validation_inference:
            if rank == 0:
                logger.info('Resetting best RMSE because validation inference changed: %s -> %s',
                            saved_validation_inference, validation_inference)
        elif saved_validation_min_depth in (None, 0.0):
            best_rmse = float(resume_checkpoint.get('best_rmse', math.inf))
        elif rank == 0:
            logger.info('Resetting best RMSE for validation including zero-height targets')

    available_steps = (args.epochs - start_epoch) * len(trainloader) - start_batch
    if args.train_steps is not None and available_steps < args.train_steps - experiment_steps:
        parser.error('--epochs does not allow enough updates for --train-steps')
    if args.reset_best:
        best_rmse = math.inf
        if rank == 0:
            logger.info('Tracking best RMSE within this run')
    del resume_checkpoint, saved_args
    gc.collect()

    if rank == 0:
        logger.info('Attention backend: %s', args.attention_backend)
        if uses_gamus or uses_geotiffs:
            logger.info('Training sources: %s; validation: %s',
                        ' + '.join(f'{name} ({len(dataset)} tiles)' for name, dataset in trainsets.items()),
                        'US3D only' if use_validation else 'disabled')
        if not use_validation:
            logger.info('Training: native %dx%d random crops', args.img_size, args.img_size)
        elif args.sampling_mode == 'native':
            logger.info('Training: native %dx%d random crops; validation: native %dx%d tiles with %d px overlap',
                        args.img_size, args.img_size, args.val_img_size, args.val_img_size, args.val_tile_overlap)
            logger.info('Validation tile batch size: %d', args.val_tile_batch_size)
            if args.height_crop_prob:
                logger.info('Height-targeted crop attempts: %.0f%%; 5-20 m first: %.0f%% of targeted attempts; '
                            'fallback uses the same image',
                            100 * args.height_crop_prob, 100 * args.height_crop_mid_first_prob)
        else:
            logger.info('Whole-image resizing: training input size %d; validation input size %d',
                        args.img_size, args.val_img_size)
        logger.info('Global batch size: %d (%d per GPU x %d GPUs)',
                    args.bs * world_size, args.bs, world_size)
        logger.info('Microbatch size: %d per GPU; %d microbatches per optimizer step',
                    args.micro_batch_size, args.bs // args.micro_batch_size)
        logger.info('Optimizer learning rates: %s',
                    {group['name']: group['lr'] for group in optimizer.param_groups})
        if decoder_group is not None:
            logger.info('Decoder LR ramp: %.3e to %.3e over %d optimizer updates',
                        args.decoder_lr_start, args.resume_decoder_lr, args.decoder_lr_ramp_steps)
        logger.info('Native augmentations: rotate90=%s, photometric probability=%.3f',
                    args.rotate90, args.photometric_prob)
        if args.train_steps is not None:
            logger.info('Experiment optimizer steps: %d / %d', experiment_steps, args.train_steps)
        if args.dataset == 'us3d' and args.height_loss == 'l1-mse':
            logger.info('Height loss: mean(abs(error) + %.6g * error^2), normalized over global valid pixels',
                        args.mse_weight)
        elif args.height_loss in AGL_HEIGHT_LOSSES:
            agl_numerator = 'city focal SSE' if args.agl_focal else 'city SSE'
            logger.info('Height loss: global L1 + %.6g * mean(%s / city target SSE)', args.agl_weight, agl_numerator)
            logger.info('AGL GT-height weights: %s; normalized to mean 1 per global-batch city',
                        args.agl_height_weights)
            if args.agl_focal:
                logger.info('AGL focal squared error: error^2 * tanh(0.1 * abs(error))')
            if args.mag_scale:
                logger.info('Auxiliary loss: mean(city MAG SSE / city target MAG SSE) + %.6g * scale MSE',
                            criterion.scale_weight)
        elif args.height_loss == 'l1-rmse':
            logger.info('Height loss: global valid-pixel L1 + %.6g * global mean per-valid-crop RMSE',
                        args.rmse_weight)
        elif args.dataset != 'us3dwh':
            logger.info('BerHu uses a shared global threshold and valid-pixel mean across GPUs.')
        if args.height_loss == 'l1-agl-rmse':
            logger.info('Additional loss: %.6g * global mean per-valid-crop RMSE', args.rmse_weight)

    total_iters = args.epochs * len(trainloader)

    def update_learning_rate(cur_iter):
        if args.lr_scheduler == 'constant':
            return
        factor = (1 - cur_iter / max(total_iters, 1)) ** 0.9
        lr = args.lr * factor
        for group in optimizer.param_groups:
            if group['name'] == 'cnn_backbone':
                group['lr'] = args.cnn_backbone_lr * factor
            elif group['name'] in ('cnn_refinement', 'cnn_fusion'):
                group['lr'] = args.cnn_lr * factor
            else:
                group['lr'] = lr if group['name'] == 'backbone' else lr * 10.0

    crop_bands = ('uniform', '5-20m', '20m+', 'fallback')
    for epoch in range(start_epoch, args.epochs):
        trainsampler.set_epoch(epoch)
        model.train()
        epoch_loss = 0.0
        epoch_batches = 0
        crop_counts = torch.zeros(len(crop_bands), dtype=torch.long) if args.height_crop_prob else None
        train_min_depth = 0.0 if epoch >= args.zero_height_after_epochs else args.min_depth
        if rank == 0:
            logger.info('Epoch %d: training min-depth %.3f m%s', epoch + 1, train_min_depth,
                        '; validation min-depth 0.000 m' if use_validation else '')
            writer.add_scalar('train/min_depth', train_min_depth, epoch * len(trainloader))

        for i, sample in enumerate(trainloader):
            if i < start_batch:
                continue
            if crop_counts is not None:
                crop_counts += torch.bincount(sample['height_crop_band'], minlength=len(crop_bands))
            optimizer.zero_grad(set_to_none=True)
            img = sample['image'].to(device, non_blocking=True)
            depth = sample['depth'].to(device, non_blocking=True)
            valid_mask = sample['valid_mask'].to(device, non_blocking=True)

            if args.dataset != 'us3dwh' and random.random() < args.hflip_prob:
                img = img.flip(-1)
                depth = depth.flip(-1)
                valid_mask = valid_mask.flip(-1)

            train_mask = (
                valid_mask.bool() & torch.isfinite(depth)
                & (depth >= train_min_depth) & (depth <= args.max_depth)
            )

            loss_parts = None
            if args.height_loss in ACCUMULATING_HEIGHT_LOSSES:
                if args.height_loss in AGL_HEIGHT_LOSSES:
                    batch_cities = torch.tensor(
                        [city_indices[us3d_city(path)] for path in sample['image_path']], device=device
                    )
                    aux_targets = ()
                    if args.mag_scale:
                        scale = sample['scale'].to(device, non_blocking=True)
                        mag = depth * scale[:, None, None]
                        aux_targets = (mag, scale)
                    normalizers = criterion.batch_normalizers(depth, train_mask, batch_cities, *aux_targets)
                elif args.height_loss == 'l1-rmse':
                    normalizers = criterion.batch_normalizers(depth, train_mask)
                else:
                    global_valid_count = train_mask.sum()
                    if world_size > 1:
                        dist.all_reduce(global_valid_count, op=dist.ReduceOp.SUM)
                loss = img.new_zeros(())
                for start in range(0, img.shape[0], args.micro_batch_size):
                    end = start + args.micro_batch_size
                    micro = slice(start, end)
                    context = model.no_sync() if world_size > 1 and end < img.shape[0] else nullcontext()
                    with context:
                        outputs = model(img[micro])
                        if args.height_loss in AGL_HEIGHT_LOSSES:
                            micro_loss = criterion(
                                outputs, depth[micro], train_mask[micro], batch_cities[micro], normalizers,
                                *(target[micro] for target in aux_targets),
                            )
                        elif args.height_loss == 'l1-rmse':
                            micro_loss = criterion(outputs, depth[micro], train_mask[micro], normalizers)
                        else:
                            micro_loss = criterion(outputs, depth[micro], train_mask[micro], global_valid_count)
                        if not torch.isfinite(micro_loss):
                            raise FloatingPointError(f'Non-finite loss at epoch {epoch}, iteration {i}')
                        micro_loss.backward()
                    loss += micro_loss.detach()
            else:
                outputs = model(img)
                if args.dataset == 'us3dwh':
                    targets = {
                        'depth': depth,
                        'scale': sample['scale'].to(device, non_blocking=True),
                        'angle': sample['angle'].to(device, non_blocking=True),
                    }
                    loss, loss_parts = criterion(outputs, targets, train_mask, return_components=True)
                else:
                    loss = criterion(outputs, depth, train_mask)

                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Non-finite loss at epoch {epoch}, iteration {i}')
                loss.backward()
            if decoder_group is not None:
                decoder_group['lr'] = ramp_learning_rate(
                    args.decoder_lr_start, args.resume_decoder_lr, args.decoder_lr_ramp_steps,
                    experiment_steps - args.decoder_lr_start_step,
                )
            optimizer.step()
            epoch_loss += loss.item()
            epoch_batches += 1
            experiment_steps += 1

            iters = epoch * len(trainloader) + i
            update_learning_rate(iters)
            if writer is not None:
                writer.add_scalar('train/loss', loss.item(), iters)
                if decoder_group is not None:
                    writer.add_scalar('train/decoder_lr', decoder_group['lr'], iters)
                writer.add_scalar('train/valid_fraction', train_mask.float().mean().item(), iters)
                if loss_parts is not None:
                    for name, value in loss_parts.items():
                        writer.add_scalar(f'train/loss_{name}', value.item(), iters)
            if rank == 0 and i % 100 == 0:
                logger.info(
                    'Epoch %d/%d, iter %d/%d, LR %.3e, loss %.4f, valid %.1f%%',
                    epoch + 1, args.epochs, i, len(trainloader),
                    optimizer.param_groups[0]['lr'], loss.item(), 100 * train_mask.float().mean().item()
                )
            if rank == 0 and decoder_group is not None:
                ramp_step = experiment_steps - args.decoder_lr_start_step
                if ramp_step in (1, args.decoder_lr_ramp_steps):
                    logger.info('Experiment step %d: decoder LR %.6e', experiment_steps, decoder_group['lr'])
            if args.train_steps is not None and experiment_steps >= args.train_steps:
                break

        next_batch = i + 1 if i + 1 < len(trainloader) else 0
        start_batch = 0

        if crop_counts is not None:
            crop_counts = crop_counts.to(device)
            dist.all_reduce(crop_counts, op=dist.ReduceOp.SUM)
            if rank == 0:
                counts = crop_counts.tolist()
                total = max(sum(counts), 1)
                summary = ', '.join(f'{band}={count / total:.1%} ({count})'
                                    for band, count in zip(crop_bands, counts))
                logger.info('Height crop choices epoch %d: %s', epoch + 1, summary)

        averages = validate_epoch(model, valloader, args, device, writer, epoch) if use_validation else {}
        if rank == 0:
            if use_validation:
                logger.info('Validation epoch %d: %s', epoch + 1, pprint.pformat(averages))
            logger.info('Mean training loss: %.5f', epoch_loss / max(epoch_batches, 1))
            if args.train_steps is not None:
                logger.info('Experiment optimizer steps: %d / %d; next batch in current epoch: %d',
                            experiment_steps, args.train_steps, next_batch)
            for name, value in averages.items():
                writer.add_scalar(f'eval/{name}', value, epoch)

            checkpoint = {
                'model': model.module.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch if next_batch == 0 else epoch - 1,
                'args': vars(args),
            }
            if use_validation:
                checkpoint.update(best_rmse=min(best_rmse, averages.get('rmse', math.inf)),
                                  validation_min_depth=None, validation_inference=validation_inference)
            if args.train_steps is not None:
                checkpoint.update(experiment_steps=experiment_steps, next_batch=next_batch,
                                  world_size=world_size, train_loader_batches=len(trainloader))
                if use_validation:
                    checkpoint['validation_epoch'] = epoch + 1
            save_checkpoint(checkpoint, os.path.join(args.save_path, 'latest.pth'))
            if use_validation and averages.get('rmse', math.inf) < best_rmse:
                best_rmse = averages['rmse']
                checkpoint['best_rmse'] = best_rmse
                save_checkpoint(checkpoint, os.path.join(args.save_path, 'best.pth'))
                logger.info('New best RMSE: %.4f', best_rmse)

        if use_validation:
            best_tensor = torch.tensor(best_rmse, device=device)
            dist.broadcast(best_tensor, src=0)
            best_rmse = best_tensor.item()
        if args.train_steps is not None and experiment_steps >= args.train_steps:
            break

    if writer is not None:
        writer.close()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
