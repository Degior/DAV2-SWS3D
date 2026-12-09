import re
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset
from torchvision.transforms import Compose

from dataset.transform import NativeAugment, NativeCrop, NormalizeImage, PrepareForNet


USSOCOM_TRAIN = '01-Provisional_Train'
GEONRW_TEST_CITIES = {'duesseldorf', 'herne', 'neuss'}
DGM_TILE = re.compile(r'(?:dgm1_32_(\d+_\d+)_1_nw(?:_\d{4})?|(\d+_\d+)_dgm)\.tif', re.I)


def geonrw_training_images(root):
    return sorted(path for path in Path(root).glob('*/*_rgb.jp2')
                  if path.is_file() and path.parent.name.lower() not in GEONRW_TEST_CITIES)


def dgm_tile_id(filename):
    match = DGM_TILE.fullmatch(filename)
    return (match[1] or match[2]) if match else None


def horizontal_crs(crs):
    # GeoNRW DEM uses the compound ETRS89 / UTM 32N + DHHN92 CRS.
    # Older PDAL GeoTIFFs expose its name as a LOCAL_CS without an EPSG identifier.
    if crs is not None and (crs.to_epsg() == 5555 or
                            crs.to_wkt().startswith('LOCAL_CS["ETRS89 / UTM zone 32N + DHHN92 height",')):
        return rasterio.crs.CRS.from_epsg(25832)
    return crs


def read_elevation(raster, reference):
    if (raster.count != 1 or raster.shape != reference.shape or raster.crs is None
            or (raster.crs != reference.crs and horizontal_crs(raster.crs) != horizontal_crs(reference.crs))
            or not raster.transform.almost_equals(reference.transform, precision=1e-6)):
        raise ValueError(f'Expected a single-band elevation raster on the RGB grid: '
                         f'{raster.name} and {reference.name}')
    return raster.read(1, masked=True, out_dtype='float32').filled(np.nan)


class SurfaceHeightDataset(Dataset):
    def __init__(self, triplets, size, height_crop_prob=0.0, max_depth=250.0,
                 height_crop_mid_first_prob=0.5, rotate90=False, photometric_prob=0.0,
                 mask_rgb_nodata=False):
        self.triplets = triplets
        self.mask_rgb_nodata = mask_rgb_nodata
        self.transform = Compose([
            NativeCrop(size, height_crop_prob, max_depth, height_crop_mid_first_prob),
            NativeAugment(rotate90, photometric_prob),
            NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            PrepareForNet(),
        ])

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, index):
        rgb_path, surface_path, terrain_path = self.triplets[index]
        with rasterio.open(rgb_path) as rgb, rasterio.open(surface_path) as surface, \
                rasterio.open(terrain_path) as terrain:
            if rgb.count < 3 or rgb.dtypes[:3] != ('uint8',) * 3 or rgb.crs is None:
                raise ValueError(f'Expected a georeferenced 8-bit RGB image: {rgb_path}')
            # GeoNRW stores a fourth VNIR band. Read only the visible bands.
            image = rgb.read((1, 2, 3)).transpose(1, 2, 0)
            height = read_elevation(surface, rgb) - read_elevation(terrain, rgb)
            if self.mask_rgb_nodata:
                height[rgb.dataset_mask() == 0] = np.nan

        # Small negative residuals are ground level. Larger ones indicate bad labels.
        height[(height < -0.5) | ~np.isfinite(height)] = np.nan
        np.maximum(height, 0, out=height)
        sample = self.transform({'image': image.astype(np.float32) / 255.0, 'depth': height})
        sample['image'] = torch.from_numpy(sample['image'])
        sample['depth'] = torch.from_numpy(sample['depth'])
        sample['valid_mask'] = torch.isfinite(sample['depth'])
        sample['image_path'] = str(rgb_path)
        return sample


class USSOCOM(SurfaceHeightDataset):
    def __init__(self, root, size, **kwargs):
        root = Path(root)
        image_dir = next((path for path in (root / USSOCOM_TRAIN / 'Inputs', root / 'Inputs', root)
                          if path.is_dir()), root)
        if image_dir.name == 'Inputs' and image_dir.parent.name.startswith(('02-', '03-', '04-')):
            raise ValueError(f'Pass the USSOCOM training split, not {image_dir.parent}')
        images = sorted(path for path in image_dir.glob('*_RGB.tif') if path.is_file())
        if not images:
            raise FileNotFoundError(f'No USSOCOM training RGB tiles found in {image_dir}')
        triplets = []
        for rgb in images:
            tile = rgb.stem.removesuffix('_RGB')
            dsm, dtm = (image_dir / f'{tile}_{kind}.tif' for kind in ('DSM', 'DTM'))
            if not dsm.is_file() or not dtm.is_file():
                raise FileNotFoundError(f'USSOCOM needs both DSM and DTM for {rgb}')
            triplets.append((rgb, dsm, dtm))
        super().__init__(triplets, size, mask_rgb_nodata=True, **kwargs)


class GeoNRW(SurfaceHeightDataset):
    def __init__(self, root, dgm_root, size, **kwargs):
        images = geonrw_training_images(root)
        if not images:
            raise FileNotFoundError(f'No GeoNRW training RGB tiles found under {root}/<city>/')
        terrain_tiles = {}
        for path in Path(dgm_root).rglob('*.tif'):
            tile = dgm_tile_id(path.name)
            if tile is None or not path.is_file():
                continue
            if tile in terrain_tiles:
                raise ValueError(f'Multiple DGM1 files for {tile}: {terrain_tiles[tile]} and {path}')
            terrain_tiles[tile] = path

        triplets = []
        missing = set()
        for rgb in images:
            tile = rgb.stem.removesuffix('_rgb')
            dem = rgb.with_name(f'{tile}_dem.tif')
            if not dem.is_file():
                raise FileNotFoundError(f'Missing GeoNRW surface raster: {dem}')
            if tile not in terrain_tiles:
                missing.add(tile)
            else:
                triplets.append((rgb, dem, terrain_tiles[tile]))
        if missing:
            raise FileNotFoundError(f'Missing {len(missing)} GeoNRW DGM1 tiles under {dgm_root}, '
                                    f'including {", ".join(sorted(missing)[:5])}. '
                                    'Run metric_depth/download_geonrw_dgm.py first.')
        super().__init__(triplets, size, **kwargs)
