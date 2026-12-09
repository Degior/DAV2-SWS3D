# Depth Anything V2 for Metric Depth Estimation

![teaser](./assets/compare_zoedepth.png)

We here provide a simple codebase to fine-tune our Depth Anything V2 pre-trained encoder for metric depth estimation. Built on our powerful encoder, we use a simple DPT head to regress the depth. We fine-tune our pre-trained encoder on synthetic Hypersim / Virtual KITTI datasets for indoor / outdoor metric depth estimation, respectively.


# Pre-trained Models

We provide **six metric depth models** of three scales for indoor and outdoor scenes, respectively.

| Base Model | Params | Indoor (Hypersim) | Outdoor (Virtual KITTI 2) |
|:-|-:|:-:|:-:|
| Depth-Anything-V2-Small | 24.8M | [Download](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small/resolve/main/depth_anything_v2_metric_hypersim_vits.pth?download=true) | [Download](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Small/resolve/main/depth_anything_v2_metric_vkitti_vits.pth?download=true) |
| Depth-Anything-V2-Base | 97.5M | [Download](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Base/resolve/main/depth_anything_v2_metric_hypersim_vitb.pth?download=true) | [Download](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Base/resolve/main/depth_anything_v2_metric_vkitti_vitb.pth?download=true) |
| Depth-Anything-V2-Large | 335.3M | [Download](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Large/resolve/main/depth_anything_v2_metric_hypersim_vitl.pth?download=true) | [Download](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Large/resolve/main/depth_anything_v2_metric_vkitti_vitl.pth?download=true) |

*We recommend to first try our larger models (if computational cost is affordable) and the indoor version.*

## Usage

### Prepraration

```bash
git clone https://github.com/DepthAnything/Depth-Anything-V2
cd Depth-Anything-V2/metric_depth
pip install -r requirements.txt
```

Download the checkpoints listed [here](#pre-trained-models) and put them under the `checkpoints` directory.

### Use our models
```python
import cv2
import torch

from depth_anything_v2.dpt import DepthAnythingV2

model_configs = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}
}

encoder = 'vitl' # or 'vits', 'vitb'
dataset = 'hypersim' # 'hypersim' for indoor model, 'vkitti' for outdoor model
max_depth = 20 # 20 for indoor model, 80 for outdoor model

model = DepthAnythingV2(**{**model_configs[encoder], 'max_depth': max_depth})
model.load_state_dict(torch.load(f'checkpoints/depth_anything_v2_metric_{dataset}_{encoder}.pth', map_location='cpu'))
model.eval()

raw_img = cv2.imread('your/image/path')
depth = model.infer_image(raw_img) # HxW depth map in meters in numpy
```

### Running script on images

Here, we take the `vitl` encoder as an example. You can also use `vitb` or `vits` encoders.

```bash
# indoor scenes
python run.py \
  --encoder vitl \
  --load-from checkpoints/depth_anything_v2_metric_hypersim_vitl.pth \
  --max-depth 20 \
  --img-path <path> --outdir <outdir> [--input-size <size>] [--save-numpy]

# outdoor scenes
python run.py \
  --encoder vitl \
  --load-from checkpoints/depth_anything_v2_metric_vkitti_vitl.pth \
  --max-depth 80 \
  --img-path <path> --outdir <outdir> [--input-size <size>] [--save-numpy]
```

### Project 2D images to point clouds:

```bash
python depth_to_pointcloud.py \
  --encoder vitl \
  --load-from checkpoints/depth_anything_v2_metric_hypersim_vitl.pth \
  --max-depth 20 \
  --img-path <path> --outdir <outdir>
```

### Reproduce training

Please first prepare the [Hypersim](https://github.com/apple/ml-hypersim) and [Virtual KITTI 2](https://europe.naverlabs.com/research/computer-vision/proxy-virtual-worlds-vkitti-2/) datasets. Then:

```bash
bash dist_train.sh
```


### Train on GAMUS

From the repository root, download the paired training RGB and height files with
`curl` via the download script. Completed files of the expected size are skipped
on subsequent runs.

```bash
python metric_depth/download_gamus.py /path/to/GAMUS
```

Train the RGB-to-height model with BerHu on native crops. GAMUS heights are read
in meters. Negative and non-finite heights are masked, and zero heights are valid
from the first epoch by default.

```bash
python -m pip install h5py
torchrun --standalone --nproc-per-node=1 metric_depth/train.py \
  --dataset gamus --gamus-root /path/to/GAMUS \
  --encoder vitl --height-loss berhu --bs 2 --epochs 20 \
  --init-from /path/to/us3d/best.pth --save-path exp/gamus_berhu
```

`--init-from` loads the model weights, including the height head, and starts a
new optimizer. Use `--pretrained-from` instead when starting with encoder weights.
GAMUS runs save `latest.pth` without validation. To resume, keep `--dataset gamus`
and use `--resume exp/gamus_berhu/latest.pth` in place of `--init-from`.

### Train on USSOCOM and GeoNRW

From the repository root, install `rasterio`. The GDAL build used by Rasterio
must include its `JP2OpenJPEG` driver to read GeoNRW orthophotos.

```bash
python -m pip install rasterio

USSOCOM_ROOT=/path/to/USSOCOM
aws s3 sync --no-sign-request \
  s3://spacenet-dataset/Hosted-Datasets/Urban_3D_Challenge/01-Provisional_Train/Inputs/ \
  "$USSOCOM_ROOT/Inputs/"

GEONRW_ROOT=/path/to/GeoNRW
GEONRW_DGM_ROOT=/path/to/DGM1
mkdir -p "$GEONRW_ROOT"
wget -c https://huggingface.co/datasets/torchgeo/geonrw/resolve/main/nrw_dataset.tar.gz
tar -xzf nrw_dataset.tar.gz -C "$GEONRW_ROOT"
python metric_depth/download_geonrw_dgm.py "$GEONRW_ROOT" "$GEONRW_DGM_ROOT"
```

USSOCOM uses aligned `*_RGB.tif`, `*_DSM.tif` and `*_DTM.tif` files.
The same loader accepts a subset of complete triplets, for example only Tampa
(`TAM_*`) when keeping Jacksonville separate from GeoPose validation.
GeoNRW uses `<city>/*_rgb.jp2` and matching `*_dem.tif` files. Its published test
cities (Düsseldorf, Herne and Neuss) are excluded. The DGM1 downloader fetches
terrain tiles only for the local training tiles. It skips files that match the
catalog size.

Both loaders subtract terrain from the surface in meters on the original RGB
grid. They mask NoData and heights below −0.5 m and set small negative residuals
to zero. GeoNRW uses the three visible bands. The catalog DGM1 is current and
uses DHHN2016. GeoNRW uses older DHHN92 surface elevations. The loader matches
the horizontal grid and subtracts the stored heights directly, so differences
between survey dates and vertical datums can remain. For terrain adjusted to
match the source survey, supply aligned single-band GeoTIFFs named
`<tile>_dgm.tif` under `--geonrw-dgm-root`.

```bash
# Both sources, with native crops and BerHu, without validation
torchrun --standalone --nproc-per-node=1 metric_depth/train.py \
  --dataset ussocom --ussocom-root "$USSOCOM_ROOT" \
  --geonrw-root "$GEONRW_ROOT" --geonrw-dgm-root "$GEONRW_DGM_ROOT" \
  --height-loss berhu --init-from /path/to/checkpoint.pth \
  --save-path exp/ussocom_geonrw
```

Use only `--dataset ussocom --ussocom-root …` or
`--dataset geonrw --geonrw-root … --geonrw-dgm-root …` to train on one of them.
Add either source's root flags to `--dataset us3d`, `gamus`, or `us3d-gamus`
to include it in a joint run. Mixed training samples tiles in proportion to
each source's tile count. Runs with US3D keep the existing US3D validation.
Runs without US3D save `latest.pth` without validation. Use
`--init-from` to switch an existing checkpoint to a new mix of training datasets.

## Citation

If you find this project useful, please consider citing:

```bibtex
@article{depth_anything_v2,
  title={Depth Anything V2},
  author={Yang, Lihe and Kang, Bingyi and Huang, Zilong and Zhao, Zhen and Xu, Xiaogang and Feng, Jiashi and Zhao, Hengshuang},
  journal={arXiv:2406.09414},
  year={2024}
}

@inproceedings{depth_anything_v1,
  title={Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data}, 
  author={Yang, Lihe and Kang, Bingyi and Huang, Zilong and Xu, Xiaogang and Feng, Jiashi and Zhao, Hengshuang},
  booktitle={CVPR},
  year={2024}
}
```
