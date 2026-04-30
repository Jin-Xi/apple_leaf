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

## 论文路线（创新点 A+B）与一周执行计划

### 创新点 A：病斑区域引导的双视角学习
- 全局视角（整张叶片）+ 局部视角（病斑候选区域）双分支输入。
- 特征融合后进行分类，目标是提升复杂背景与小病斑场景下的识别能力。

### 创新点 B：类别不均衡下的分阶段训练与难样本回放
- Stage1：仅训练分类头。
- Stage2：全量微调并使用不均衡损失（如 Focal/CB Loss）。
- Stage3：基于错分样本构建 hard pool 进行 replay 训练。

### 一周排期（按天）

#### Day 1：基线与协议冻结
- 跑通 baseline，固定指标：Accuracy / Macro-F1 / 每类召回。
- 命令：
```bash
python -m py_compile train.py utils.py CropDataset.py CropModels.py augmentation.py
python train.py --model resnet50 --epochs 100 --data-root ./apple_leaf_disease --batch-size 128 --image-size 224
```

#### Day 2：双视角数据管线（A-Data）
- 扩展 `Apple_leaf_dataset` 为双输出：`global_img + lesion_img + label`。
- 先跑 5 epoch smoke test 验证数据流。

#### Day 3：双分支模型（A-Model）
- 增加 `DualViewFinetune`（全局分支 + 局部分支 + 融合头）。
- 运行 `global-only` 与 `global+lesion` 消融。

#### Day 4：分阶段不均衡训练（B-Stage1/2）
- 增加参数：`--loss-type`、`--stage1-epochs`。
- 对比 CE 与 Focal（或 CB Loss）。

#### Day 5：难样本回放（B-Stage3）
- 增加参数：`--replay-ratio`，实现 hard sample replay。
- 对比 `replay-ratio=0.0` 与 `0.2`。

#### Day 6：核心消融实验
- 最少四组：
  1) baseline  
  2) baseline + A  
  3) baseline + B  
  4) baseline + A + B

#### Day 7：论文写作与图表
- 输出主结果表、消融表、混淆矩阵对比图。
- 形成初稿结构：Introduction / Method / Experiments / Discussion。

### 可直接执行的命令模板

先设置环境变量：
```bash
export DATA_ROOT=./apple_leaf_disease
export MODEL=resnet50
export EPOCHS=100
export BS=128
export IMG=224
```

1) Baseline：
```bash
python train.py --model $MODEL --epochs $EPOCHS --data-root $DATA_ROOT --batch-size $BS --image-size $IMG
```

2) A（双视角，待实现）：
```bash
python train.py --model dualview_resnet50 --epochs $EPOCHS --data-root $DATA_ROOT --batch-size $BS --image-size $IMG --dual-view --fusion concat
```

3) B（不均衡 + replay，待实现）：
```bash
python train.py --model resnet50 --epochs $EPOCHS --data-root $DATA_ROOT --batch-size $BS --image-size $IMG --loss-type focal --replay-ratio 0.2
```

4) A+B（待实现）：
```bash
python train.py --model dualview_resnet50 --epochs $EPOCHS --data-root $DATA_ROOT --batch-size $BS --image-size $IMG --dual-view --loss-type focal --replay-ratio 0.2
```
