# A Dual-Branch Temporal Deep-Supervised Framework for Remote Sensing Change Detection

This repository contains a PyTorch implementation of a dual-branch temporal deep-supervised framework for remote-sensing change detection. The code is organized around a DSAMNet-style change detection model with two temporal image inputs, deep supervision outputs, contrastive loss, and Dice loss.

## Repository Structure

```text
.
├── train.py              # Training entry point
├── predict.py            # Inference entry point
├── train_options.py      # Training arguments and default paths
├── dataset_rs_cd.py      # Dataset helpers
├── data_utils.py         # Data loading and metric utilities
├── model/
│   ├── backbone.py       # Feature extraction backbone
│   ├── decoder.py        # Decoder blocks
│   ├── dsamnet.py        # Main change detection network
│   └── utils.py
└── loss/
    ├── BCL.py            # Contrastive loss
    └── DiceLoss.py       # Dice loss
```

## Task

The model performs binary change detection from two remote-sensing images captured at different times:

```text
time1 image + time2 image -> change mask
```

The default scripts expect paired temporal images and labels arranged as:

```text
Data/
└── MS_CD/
    └── CDD/
        ├── train/
        │   ├── time1/
        │   ├── time2/
        │   └── label/
        └── val/
            ├── time1/
            ├── time2/
            └── label/
```

You can change these paths through command-line arguments in `train_options.py`.

## Environment

Install the main Python dependencies:

```bash
pip install torch torchvision numpy pandas opencv-python tqdm pillow
```

Use a PyTorch version that matches your CUDA environment.

## Training

Run training from the repository root:

```bash
python train.py \
  --train1_dir ../Data/MS_CD/CDD/train/time1 \
  --train2_dir ../Data/MS_CD/CDD/train/time2 \
  --label_train ../Data/MS_CD/CDD/train/label \
  --val1_dir ../Data/MS_CD/CDD/val/time1 \
  --val2_dir ../Data/MS_CD/CDD/val/time2 \
  --label_val ../Data/MS_CD/CDD/val/label \
  --model_dir epochs/CDD/ \
  --sta_dir statistics/CDD.csv \
  --gpu_id 0
```

Important options:

```text
--num_epochs      Number of training epochs
--batchsize       Training batch size
--val_batchsize   Validation batch size
--lr              Initial learning rate
--wDice           Weight for the Dice loss term
--gpu_id          CUDA device id
```

Create output directories before training if they do not exist:

```bash
mkdir -p epochs/CDD statistics
```

## Prediction

Run inference with a trained checkpoint:

```bash
python predict.py \
  --model_dir epochs/CDD/netCD_epoch_1.pth \
  --time1_dir ../Data_path/time1/ \
  --time2_dir ../Data_path/time2/ \
  --label_dir ../Data_path/label/ \
  --save_dir result/mydata/ \
  --gpu_id 0
```

Create the result directory first:

```bash
mkdir -p result/mydata
```

## Version-Control Policy

This repository tracks source code only. Dataset folders and training artifacts are intentionally excluded from GitHub:

```text
gt_cd/
tm1/
tm2/
epochs/
statistics/
result/
*.pth
*.pt
*.log
__pycache__/
```

The original desktop folder contained sample `.tif` data directories. They were not uploaded so the repository stays lightweight and focused on reproducible code.

## Notes

- `train_options.py` contains the default dataset paths and hyperparameters.
- `train.py` saves checkpoints when validation IoU is above the configured threshold or at the first epoch.
- `predict.py` writes binary change masks to the configured result directory.
