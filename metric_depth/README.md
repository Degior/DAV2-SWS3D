# Depth Anything V2 for Metric Depth Estimation

## Loss ablation: mean per-crop RMSE

Run `bash run_crop_rmse_ablation.sh` from `metric_depth` to submit control,
A, B and C as four sequential Slurm jobs with `afterok` dependencies. Each job
uses 8 A100s, 48 CPUs, global batch 64 and 8,000 updates with a fresh AdamW.
The source is the current best Base EdgeNeXt-fusion checkpoint at
`exp/cnn_fusion_fusion_21217948/best.pth`. Override `LOSS_ABLATION_SOURCE`
or `LOSS_ABLATION_PYTHON` if needed. No new CNN weights need downloading.

The launcher creates one fixed, model-only source snapshot and records the
fold 5 split hashes in `exp/crop_rmse_ablation_<timestamp>_<pid>/manifest.json`.
Every arm initializes the full model from that snapshot. Source weights and
the original experiment are preserved. Each arm writes `experiment.json`,
`latest.pth` and `best.pth` to its own subdirectory; logs go to `logs/`.

| Arm | Objective |
|---|---|
| control | L1 + lambda * AGL |
| a | L1 + 2 * lambda * AGL |
| b | L1 + mean per-crop RMSE |
| c | L1 + lambda * AGL + mean per-crop RMSE |

`lambda` is read from the source checkpoint (currently 3.43970695381027).
The RMSE coefficient is 1. DINO/DPT/EdgeNeXt/projection learning rates remain
5e-7 / 5e-6 / 1e-5 / 1e-4. Crop size, sampling, augmentation and validation are
identical across arms. Compare `latest.pth` at equal updates, with the frozen
source as a baseline; best checkpoints are reported separately.

CLI loss names are `l1-rmse` and `l1-agl-rmse`, with `--rmse-weight` defaulting
to 1 for these modes. L1 retains global valid-pixel normalization. RMSE is
computed separately per crop using only valid pixels, then averaged over
nonempty crops across all GPUs. It is not the square root of the pooled MSE.
Batch normalizers are shared across microbatches. Empty crops contribute zero;
perfect crops have zero loss and finite zero gradients. Resume restores the
loss type and coefficient. MAG/scale and auxiliary datasets are excluded.

This changes the training surrogate, not validation. Mean crop RMSE is not
identical to mean full-image RMSE, especially with height-targeted sampling.
The full-image fold 5 protocol remains unchanged.

## Monocular DPT feature fusion

`--cnn-fusion` adds an EdgeNeXt-S USI feature pyramid to the four DPT decoder
inputs before the coarse-to-fine fusion blocks. It consumes one RGB image and
predicts AGL in metres. The new projections start at zero, preserving a plain
Softplus model's initial predictions. The existing encoder and DPT remain
trainable. This is a monocular adaptation of hybrid feature extraction, with
no stereo pair, disparity volume, or recurrent refinement.

Install `timm==1.0.22` in the CUDA environment. Obtain `edgenext_small_usi.pth`
from the [official EdgeNeXt v1.1 release](https://github.com/mmaaz60/EdgeNeXt/releases/download/v1.1/edgenext_small_usi.pth)
and put it in `../checkpoints/`. The verified SHA256 is
`fdff32c37820b81f73b881f32994ae2bffca391dd15c31c33893ae6b1e8534d6`.
Only initial training loads this local file; model construction never downloads
weights. Resume and inference restore the CNN from the full model checkpoint.

From `metric_depth`, use `bash run_cnn_fusion.sh fusion` for the candidate alone,
or `bash run_cnn_fusion.sh both` for control followed by fusion with an
`afterok` dependency. The two arms use the same Base-1488 weights and fresh
optimizers, 8 A100s, global batch 64, native 518, L1 + AGL and 8,000 updates.
Each job requests 48 CPUs, 80 GB RAM and a 20-hour limit. Logs go to `logs/` and
outputs to `exp/cnn_fusion_<arm>_<job_id>/`. Set `FUSION_PYTHON`, `FUSION_BASE`
or `FUSION_WEIGHTS` to override the paths. The CNN is initialized from ImageNet
weights and remains trainable: backbone LR 1e-5, new projection LR 1e-4. DINO
and DPT LRs remain 5e-7 and 5e-6. Compare `latest.pth` at equal step counts.

For a manual initial command, combine `--init-from <plain-base-checkpoint>`
with `--cnn-fusion --cnn-pretrained <edgenext-file>`. To resume, use
`--resume <fusion-run>/latest.pth` with the same experiment settings and omit
`--cnn-pretrained`; the architecture and CNN learning rates are inherited.
For statistics, use `collect_height_stats.py --edge-jump 3` as for the earlier
refinement model. All model weights are embedded in the resulting checkpoint.

## US3D fold 5 CNN refinement

From `metric_depth`, submit the two independent Slurm jobs with

```bash
bash run_cnn_refinement.sh control
bash run_cnn_refinement.sh cnn
```

Each job requests eight A100s and runs 8,000 updates with global batch 64.
Both start with the full Base-1488 weights and a fresh AdamW optimizer. They
use native 518 crops, L1 + AGL, zero heights from the start, seed 42, backbone
LR 5e-7 and DPT LR 5e-6. The launcher checks the split and extracts the
training-city statistics from the source checkpoint. Set `CNN_PYTHON` to
override `../depth/bin/python` or `CNN_BASE` to relocate the checkpoint.
Logs go to `logs/` and each run writes `exp/refine_<arm>_<job_id>/`.

The candidate adds `--cnn-refinement --cnn-lr 1e-4`. Its normalized RGB path
uses 16, 32 and 64 channels at full, half and quarter resolution. A projection
of the DPT features joins the quarter-resolution path. Two upsampling stages
fuse the RGB skips. The last convolution starts at zero and predicts a scalar
correction before Softplus. A standard Softplus checkpoint can initialize
this model with `--init-from`. To continue an interrupted run, replace
`--init-from` with `--resume <run>/latest.pth` in the same training command,
keeping the batch, steps and dataset settings. Resume restores the architecture
and optimizer. The CNN is optional and incompatible with auxiliary heads.

Compare `latest.pth` at 8,000 steps for both arms. Report `best.pth` separately.
Run the following inside a GPU allocation for each completed run, with
`RUN` set to its output directory.

```bash
../depth/bin/python -u collect_height_stats.py --checkpoint "$RUN/latest.pth" \
  --val-split dataset/splits/us3d/val_fold5.txt --edge-jump 3 --no-figures \
  --output "$RUN/stats_latest"
```

Check `summary.json` for `complete_split`, 592 validation images and the model
class. Compare `height_groups.all_valid.mean_per_image` and `edge_groups`.
The four distance bands use both endpoints of horizontal or vertical GT jumps
of at least 3 m. Distances are in pixels. The squared-error shares pool pixels.
Run CPU tests with `python -m unittest discover -s tests -p test_cnn_refinement.py`.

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
