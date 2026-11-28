# DINOv3 на Slurm

Ветка `dinov3-ddp-berhu` добавляет DINOv3 в обучение и инференс US3D. Slurm-скрипт по умолчанию обучает DPT и ViT-L/16 SAT-493M с BerHu. Из RGB и AGL вырезаются кропы 528×528 в исходном разрешении. Валидация использует тайлы того же размера с перекрытием 126 px. Размер 528 соответствует сетке 33×33 патча ViT/16, поэтому такой кроп поступает в энкодер без дополнения. Продолжение обучения по умолчанию наследует сохранённые размеры, включая 518 у старых чекпоинтов.

## Код и веса

Откройте ветку в существующем клоне на login-узле.

```bash
cd /misc/home6/s0032/DAV2-SWS3D
git fetch origin
git switch dinov3-ddp-berhu
git pull --ff-only origin dinov3-ddp-berhu
```

Клонируйте код Meta в каталог, доступный вычислительным узлам. Используйте Python 3.10+ и CUDA-сборку PyTorch 2.7.1+ с совместимым torchvision.

```bash
git clone https://github.com/facebookresearch/dinov3.git "$HOME/dinov3-meta"
export DINOV3_REPO="$HOME/dinov3-meta"

# Укажите Python из CUDA-окружения кластера.
export PYTHON_BIN=/absolute/path/to/depth/bin/python
"$PYTHON_BIN" -m pip install -r metric_depth/requirements.txt
PYTHONPATH="$DINOV3_REPO${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" -c \
    'import torch; from dinov3.hub.backbones import dinov3_vitl16, Weights; print(torch.__version__, torch.version.cuda)'
git -C "$DINOV3_REPO" rev-parse HEAD
```

В [списке моделей Meta](https://github.com/facebookresearch/dinov3#pretrained-models) запросите **ViT-L/16 SAT-493M**. Скачайте `dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth` по полученной ссылке на диск, доступный вычислительным узлам.

| `ENCODER` | Официальные веса |
| --- | --- |
| `dinov3-vitl16-sat493m` | ViT-L/16 SAT-493M |
| `dinov3-vitl16` | ViT-L/16 LVD-1689M |
| `dinov3-vitb16` | ViT-B/16 LVD-1689M |
| `dinov3-vits16` | ViT-S/16 LVD-1689M |

При первом обучении энкодер загружается из весов Meta, а DPT инициализируется заново. Для продолжения обучения и инференса нужен полный checkpoint этой модели.

## Обучение US3D

Запускайте из корня репозитория. По умолчанию скрипт берёт `train_fold5.txt` и `val_fold5.txt` из `metric_depth/dataset/splits/us3d`. Для других путей задайте `TRAIN_SPLIT` и `VAL_SPLIT`. Первые два поля строки сплита содержат пути к RGB TIFF и AGL TIFF.

```bash
export WEIGHTS="$HOME/checkpoints/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"
test -s "$WEIGHTS"
```

Для проверки сделайте два шага обучения и валидацию на четырёх сценах. Скрипт запросит одну A100 в секции `hiperf`.

```bash
smoke_dir=$(mktemp -d "$PWD/metric_depth/dinov3_smoke_XXXXXX")
awk 'NF && $1 !~ /^#/ { print; if (++n == 4) exit }' \
    "${VAL_SPLIT:-metric_depth/dataset/splits/us3d/val_fold5.txt}" > "$smoke_dir/val.txt"
RUN_DIR="$smoke_dir" VAL_SPLIT="$smoke_dir/val.txt" BATCH_SIZE=1 NUM_WORKERS=2 \
    sbatch --gres=gpu:a100:1 --cpus-per-task=4 --mem=24G --time=00:30:00 \
    metric_depth/train_dinov3.sbatch --pretrained-from "$WEIGHTS" --train-steps 2
```

Полное обучение запрашивает четыре A100 и 48 CPU на одном узле. По умолчанию используются `BATCH_SIZE=2` и `NUM_WORKERS=8` на GPU.

```bash
sbatch metric_depth/train_dinov3.sbatch --pretrained-from "$WEIGHTS" \
    --height-activation softplus --lr 5e-7
```

Секцию, тип GPU и лимит времени можно переопределить при вызове `sbatch`. `torchrun` запускает один процесс на каждую видимую GPU. `sbatch` возвращает номер задачи, а лог появляется в корне клона.

```bash
JOB_ID=12345
squeue -j "$JOB_ID"
tail -f "slurm-dinov3-${JOB_ID}.out"
```

По умолчанию чекпоинты `latest.pth` и `best.pth` сохраняются в `metric_depth/exp/us3d_dinov3_sat_528_<job_id>`. Для продолжения задайте `RUN_DIR` этой папкой, передайте `--resume "$RUN_DIR/latest.pth"` вместо `--pretrained-from` и задайте новое общее число эпох, например `EPOCHS=60`. При продолжении внутри эпохи сохраните число GPU и размер батча.

Для запуска с L1-AGL используйте JSON статистики, рассчитанный для вашего тренировочного сплита, и добавьте следующие параметры к команде `sbatch` после пути к скрипту.

```bash
--height-loss l1-agl --agl-city-stats /absolute/path/to/agl_city_stats.json \
--height-activation softplus
```

## Инференс из checkpoint

Выполните на GPU-узле в выделении Slurm. Энкодер и активация считываются из checkpoint.

```bash
export PYTHONPATH="$DINOV3_REPO${PYTHONPATH:+:$PYTHONPATH}"
cd metric_depth
"$PYTHON_BIN" run.py --load-from "$RUN_DIR/best.pth" \
    --img-path /absolute/path/to/RGB.tif --outdir "$RUN_DIR/predictions" --save-numpy
```
