# Skin Lesion Classification with ViT and EfficientNet Fusion

Code for skin lesion classification on the HAM10000 dataset using a Vision Transformer stream, an EfficientNet stream and attention based lesion segmentation.

Javeria Nawal, Ghazia Arshad and Muzammil Ahmed
Namal University, Mianwali, Pakistan

## Overview

The pipeline classifies dermoscopic images into seven diagnostic classes.

- Segmentation: a residual U-Net and a Mask R-CNN predict the lesion. An attention fusion unit combines both predictions with the image into one final mask.
- ROI extraction: the final mask is used to crop the lesion region.
- ViT stream: ViT-B/16 pretrained on ImageNet.
- CNN stream: EfficientNet-B3 with a light convolutional head.
- Output fusion: weighted average of the two probability outputs, with the weight selected on the validation set.
- Feature fusion: gated fusion of ViT and EfficientNet features with auxiliary heads.
- Evaluation: accuracy, balanced accuracy, macro precision, recall and F1, specificity, AUROC, AUPRC, Cohen's kappa, MCC, Dice and IoU. Models are compared with the McNemar test and Holm correction.

## Dataset

HAM10000 is available from the ISIC archive and Harvard Dataverse (doi:10.7910/DVN/DBW86T). The dataset is not included in this repository.

Set the data paths in `configs/default.yaml`. To use official lesion masks, set `mask_dir` in the same file. If it is empty, the code creates automatic pseudo masks.

## Installation

```bash
git clone https://github.com/JaveriaNawal/skin-lesion-fusion-ham10000.git
cd skin-lesion-fusion-ham10000
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Use the PyTorch command that matches your CUDA version. A GPU is recommended.

## Usage

Run the scripts in order from the project folder.

```bash
python scripts/01_prepare_data.py
python scripts/02_preprocess.py
python scripts/03_train_segmentation.py
python scripts/04_extract_roi.py
python scripts/05_train_classifier.py --model vit
python scripts/05_train_classifier.py --model cnn
python scripts/05_train_classifier.py --model hybrid
python scripts/06_fusion.py
python scripts/07_make_figures.py
```

The steps are:

| Script | Purpose |
| --- | --- |
| 01_prepare_data.py | Metadata, lesion grouped 70/15/15 split and EDA figures |
| 02_preprocess.py | Resizing, denoising, hair removal, contrast enhancement and reference masks |
| 03_train_segmentation.py | U-Net, Mask R-CNN and attention fusion unit |
| 04_extract_roi.py | Final lesion masks and ROI crops |
| 05_train_classifier.py | ViT, CNN and feature fusion classifiers |
| 06_fusion.py | Output level fusion |
| 07_make_figures.py | Tables, curves, statistical tests and Grad-CAM figures |

The full pipeline can also be started with `run_all.sh` on Linux and Mac or `run_all.bat` on Windows. All settings are in `configs/default.yaml`.

## Repository structure

```
configs/    configuration files
scripts/    numbered pipeline scripts
src/        models, data loading and training code
tools/      helper utilities
```

## Citation

If you use this code, please cite the accompanying paper.

## Contact

Javeria Nawal, Namal University, Mianwali, Pakistan
