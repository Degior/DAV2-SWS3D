from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import Compose

from dataset.transform import NativeAugment, NativeCrop, NormalizeImage, PrepareForNet


class GAMUS(Dataset):
    """Aligned RGB and LiDAR height pairs from the GAMUS training split."""

    def __init__(self, root, size, height_crop_prob=0.0, max_depth=250.0,
                 height_crop_mid_first_prob=0.5, rotate90=False, photometric_prob=0.0):
        root = Path(root)
        images_dir = root / 'images' / 'train'
        heights_dir = root / 'heights' / 'train'
        if not images_dir.is_dir() or not heights_dir.is_dir():
            raise FileNotFoundError(f'GAMUS needs images/train and heights/train under {root}')
        images = {}
        for path in images_dir.glob('*.h5'):
            if not path.is_file() or not path.stem.endswith(('_RGB', '_IMG')):
                continue
            name = path.stem[:-4]
            if name in images:
                raise ValueError(f'Multiple GAMUS RGB files for tile {name} in {images_dir}')
            images[name] = path
        heights = {path.stem[:-4]: path for path in heights_dir.glob('*_AGL.h5') if path.is_file()}
        if not images and not heights:
            raise ValueError(f'No GAMUS training pairs found in {root}')
        missing_heights = images.keys() - heights.keys()
        missing_images = heights.keys() - images.keys()
        if missing_heights or missing_images:
            raise ValueError(
                f'Incomplete GAMUS train split in {root}: '
                f'{len(missing_heights)} missing AGL files {sorted(missing_heights)[:3]}, '
                f'{len(missing_images)} missing RGB files {sorted(missing_images)[:3]}'
            )
        self.pairs = [(images[name], heights[name]) for name in sorted(images)]
        self.transform = Compose([
            NativeCrop(size, height_crop_prob, max_depth, height_crop_mid_first_prob),
            NativeAugment(rotate90, photometric_prob),
            NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            PrepareForNet(),
        ])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, height_path = self.pairs[index]
        # Open within each worker rather than sharing HDF5 handles across workers.
        with h5py.File(image_path, 'r') as file:
            image = file['image'][()]
        with h5py.File(height_path, 'r') as file:
            height = file['image'][()].astype(np.float32, copy=False)

        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError(f'Expected H×W×3 uint8 GAMUS RGB in {image_path}; got {image.shape} {image.dtype}')
        if height.shape != image.shape[:2]:
            raise ValueError(
                f'GAMUS AGL must be single-channel and aligned to the RGB grid: '
                f'{height_path} {height.shape}, {image_path} {image.shape}'
            )

        # The release stores heights in meters; -5 marks NoData in some tiles.
        height[(height < 0) | ~np.isfinite(height)] = np.nan
        sample = self.transform({'image': image.astype(np.float32) / 255.0, 'depth': height})
        sample['image'] = torch.from_numpy(sample['image'])
        sample['depth'] = torch.from_numpy(sample['depth'])
        sample['valid_mask'] = torch.isfinite(sample['depth'])
        sample['image_path'] = str(image_path)
        return sample
