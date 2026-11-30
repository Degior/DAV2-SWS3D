import argparse
import glob
import os

import cv2
import matplotlib
import numpy as np
import torch

from depth_anything_v2.dpt import checkpoint_height_activation, height_model_class
from depth_anything_v2.backbone import MODEL_CONFIGS, default_image_size, set_model_attention_backend, valid_native_size
from util.inference import predict_height_tiled, tile_starts


IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}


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


def collect_images(path):
    if os.path.isfile(path):
        if path.lower().endswith('.txt'):
            with open(path, 'r') as file:
                return [line.strip() for line in file if line.strip()]
        return [path]
    return sorted(
        filename
        for filename in glob.glob(os.path.join(path, '**', '*'), recursive=True)
        if os.path.isfile(filename) and os.path.splitext(filename)[1].lower() in IMAGE_EXTENSIONS
    )


def colorize_height(height, min_height, max_height, cmap, grayscale):
    normalized = np.clip((height - min_height) / max(max_height - min_height, 1e-8), 0.0, 1.0)
    normalized = np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0)
    image = np.round(normalized * 255).astype(np.uint8)
    if grayscale:
        return np.repeat(image[..., None], 3, axis=-1)
    return (cmap(image)[:, :, :3] * 255)[:, :, ::-1].astype(np.uint8)


def infer_image_tiled(model, raw_image, tile_size=None, overlap=126):
    """Predict at source resolution and blend overlapping square tiles."""
    encoder = getattr(model, 'encoder', None)
    if tile_size is None:
        tile_size = default_image_size(encoder)
    if not valid_native_size(tile_size, encoder):
        raise ValueError('tile_size must match the encoder patch size')
    if not 0 <= overlap < tile_size:
        raise ValueError('overlap must be between 0 and tile_size - 1')

    height, width = raw_image.shape[:2]
    ys = tile_starts(height, tile_size, tile_size - overlap)
    xs = tile_starts(width, tile_size, tile_size - overlap)
    print(f'Tiled inference: {len(ys)} x {len(xs)} = {len(ys) * len(xs)} tiles')
    image = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB) / 255.0
    image = (image - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32))
    image = image.unsqueeze(0).to(next(model.parameters()).device)
    return predict_height_tiled(model, image, tile_size, overlap)[0].cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description='Depth Anything V2 US3D height estimation')
    parser.add_argument('--img-path', required=True)
    parser.add_argument('--input-size', type=int,
                        help='Tile size in pixels; defaults to checkpoint val_img_size / img_size, then the encoder size')
    parser.add_argument('--tile-overlap', type=int, default=126,
                        help='overlap between adjacent tiles in pixels')
    parser.add_argument('--resize-whole-image', action='store_true',
                        help='use the previous whole-image resizing method')
    parser.add_argument('--outdir', default='./vis_height')
    parser.add_argument('--encoder', choices=list(MODEL_CONFIGS), help='Defaults to the checkpoint encoder, or vitl')
    parser.add_argument('--attention-backend', choices=['manual', 'sdpa'],
                        help='Defaults to the checkpoint backend, or original attention for legacy weights')
    parser.add_argument('--load-from', required=True)
    parser.add_argument('--max-depth', type=float, help='Defaults to the checkpoint value, or 250 for bare weights')
    parser.add_argument('--height-activation', choices=['sigmoid', 'softplus'],
                        help='For bare weights; otherwise inferred from checkpoint args')
    parser.add_argument('--vis-min', type=float, default=0.0)
    parser.add_argument('--vis-max', type=float)
    parser.add_argument('--save-numpy', action='store_true', help='save raw height predictions in meters')
    parser.add_argument('--pred-only', action='store_true')
    parser.add_argument('--grayscale', action='store_true')
    args = parser.parse_args()
    device = torch.device(
        'cuda' if torch.cuda.is_available()
        else 'mps' if torch.backends.mps.is_available()
        else 'cpu'
    )
    checkpoint = torch.load(args.load_from, map_location='cpu')
    saved_args = checkpoint.get('args', {}) if isinstance(checkpoint, dict) else {}
    saved_encoder = saved_args.get('encoder')
    if saved_encoder is not None and args.encoder not in (None, saved_encoder):
        parser.error('--encoder must match the checkpoint')
    args.encoder = args.encoder or saved_encoder or 'vitl'
    if args.input_size is None:
        args.input_size = (
            saved_args.get('val_img_size') or saved_args.get('img_size') or default_image_size(args.encoder)
        )
    if not args.resize_whole_image:
        if not valid_native_size(args.input_size, args.encoder):
            parser.error('--input-size must match the encoder patch size for tiled inference')
        if not 0 <= args.tile_overlap < args.input_size:
            parser.error('--tile-overlap must be between 0 and --input-size - 1')
    saved_activation = checkpoint_height_activation(checkpoint)
    if saved_args and args.height_activation is not None and args.height_activation != saved_activation:
        parser.error('--height-activation must match checkpoint args')
    if 'max_depth' in saved_args and args.max_depth is not None and args.max_depth != saved_args['max_depth']:
        parser.error('--max-depth must match checkpoint args; use --vis-max to change visualization')
    args.height_activation = args.height_activation or saved_activation
    if args.max_depth is None:
        args.max_depth = saved_args.get('max_depth', 250.0)
    state = extract_model_state(checkpoint)
    model_class = height_model_class(state)
    model = model_class(**{**MODEL_CONFIGS[args.encoder], 'max_depth': args.max_depth,
                           'height_activation': args.height_activation})
    set_model_attention_backend(model, args.attention_backend or saved_args.get('attention_backend'))
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()

    filenames = collect_images(args.img_path)
    if not filenames:
        raise FileNotFoundError(f'No supported images found at {args.img_path}')
    os.makedirs(args.outdir, exist_ok=True)
    cmap = matplotlib.colormaps.get_cmap('Spectral')
    vis_max = args.max_depth if args.vis_max is None else args.vis_max

    for index, filename in enumerate(filenames, start=1):
        print(f'Progress {index}/{len(filenames)}: {filename}')
        raw_image = cv2.imread(filename, cv2.IMREAD_COLOR)
        if raw_image is None:
            print(f'Skipping unreadable image: {filename}')
            continue

        if args.resize_whole_image:
            height = model.infer_image(raw_image, args.input_size)
        else:
            height = infer_image_tiled(model, raw_image, args.input_size, args.tile_overlap)
        stem = os.path.splitext(os.path.basename(filename))[0]
        if args.save_numpy:
            np.save(os.path.join(args.outdir, f'{stem}_height_meter.npy'), height)

        visualization = colorize_height(height, args.vis_min, vis_max, cmap, args.grayscale)
        output_path = os.path.join(args.outdir, f'{stem}.png')
        if args.pred_only:
            cv2.imwrite(output_path, visualization)
        else:
            split_region = np.full((raw_image.shape[0], 50, 3), 255, dtype=np.uint8)
            cv2.imwrite(output_path, cv2.hconcat([raw_image, split_region, visualization]))


if __name__ == '__main__':
    main()
