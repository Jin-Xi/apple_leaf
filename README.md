# Leaf Disease Classification
Baseline for Plant Pathology 2021-FGVC8 and PlantVillage
# Implementations
+ Base Pytorch Dataset
+ Base Training procedure

## Quick Start

### 1) Install dependencies
```bash
pip install torch torchvision pretrainedmodels tensorboardX tqdm pandas scikit-learn opencv-python pillow
```

### 2) Prepare dataset
Put images in class-subfolder format:
```text
apple_leaf_disease/
  class_0/
    xxx.jpg
  class_1/
    yyy.jpg
  ...
```

### 3) Train
```bash
python train.py --model googlenet --epochs 100 --data-root ./apple_leaf_disease --batch-size 128 --image-size 224
```

`NB_CLASS` is inferred from dataset folders automatically.
