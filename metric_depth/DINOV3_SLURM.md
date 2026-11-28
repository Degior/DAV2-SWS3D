# DINOv3 на Slurm

Ветка `dinov3-ddp-berhu` добавляет DINOv3 в обучение и инференс US3D. Slurm-скрипт по умолчанию обучает DPT и ViT-L/16 SAT-493M с BerHu. Из RGB и AGL вырезаются кропы 528×528 в исходном разрешении. Валидация использует тайлы того же размера с перекрытием 126 px. Размер 528 соответствует сетке 33×33 патча ViT/16, поэтому такой кроп поступает в энкодер без дополнения. Продолжение обучения по умолчанию наследует сохранённые размеры, включая 518 у старых чекпоинтов.

## Код и веса

Если ветка опубликована в GitHub, выполните на login-узле:

```bash
git clone --branch dinov3-ddp-berhu --single-branch \
    https://github.com/Degior/Depth-Anything-V2.git Depth-Anything-V2-dinov3
```

Из Git bundle, скопированного на сервер, та же ветка клонируется так:

```bash
git clone --branch dinov3-ddp-berhu \
    "$HOME/dinov3-ddp-berhu.bundle" Depth-Anything-V2-dinov3
```

Клонируйте код Meta в каталог, доступный вычислительным узлам. Используйте Python 3.10+ и CUDA-сборку PyTorch 2.7.1+ с совместимым torchvision.

```bash
git clone https://github.com/facebookresearch/dinov3.git "$HOME/dinov3-meta"
export DINOV3_REPO="$HOME/dinov3-meta"
cd Depth-Anything-V2-dinov3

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

Из корня репозитория задайте абсолютные пути к весам и существующим сплитам. Первые два поля строки сплита содержат пути к RGB TIFF и AGL TIFF. Для сравнения с прошлыми экспериментами используйте те же `train_fold5.txt` и `val_fold5.txt`.

```bash
export WEIGHTS="$HOME/checkpoints/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"
export TRAIN_SPLIT=/absolute/path/to/train_fold5.txt
export VAL_SPLIT=/absolute/path/to/val_fold5.txt
export RUN_DIR="$PWD/metric_depth/exp/us3d_dinov3_sat493m_$(date +%Y%m%d_%H%M%S)"
test -s "$WEIGHTS" && test -s "$TRAIN_SPLIT" && test -s "$VAL_SPLIT"
```

Для проверки сделайте два шага обучения и валидацию на четырёх сценах. Скрипт запросит одну A100 в секции `hiperf`.

```bash
smoke_dir=$(mktemp -d "$PWD/metric_depth/dinov3_smoke_XXXXXX")
awk 'NF && $1 !~ /^#/ { print; if (++n == 4) exit }' "$VAL_SPLIT" > "$smoke_dir/val.txt"
RUN_DIR="$smoke_dir" VAL_SPLIT="$smoke_dir/val.txt" BATCH_SIZE=1 \
    sbatch --time=00:30:00 metric_depth/train_dinov3.sbatch \
    --pretrained-from "$WEIGHTS" --train-steps 2
```

Полное обучение на четырёх A100 на одном узле. `BATCH_SIZE` задаёт батч на GPU и по умолчанию равен 2.

```bash
sbatch --gres=gpu:a100:4 --cpus-per-task=12 --mem=80G --time=12:00:00 \
    metric_depth/train_dinov3.sbatch --pretrained-from "$WEIGHTS"
```

Секцию, тип GPU и лимит времени можно переопределить при вызове `sbatch`. `torchrun` запускает один процесс на каждую видимую GPU. `sbatch` возвращает номер задачи, а лог появляется в корне клона.

```bash
JOB_ID=12345
squeue -j "$JOB_ID"
tail -f "slurm-dinov3-${JOB_ID}.out"
```

Результаты пишутся в `$RUN_DIR/latest.pth` и `$RUN_DIR/best.pth`. Для продолжения обычного запуска передайте `--resume "$RUN_DIR/latest.pth"` вместо `--pretrained-from`, сохраните датасет и параметры обучения и задайте новое общее число эпох, например `EPOCHS=60`. При продолжении внутри эпохи сохраните число GPU и размер батча.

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
