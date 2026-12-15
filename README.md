# MP-FSCE: Multi-Prototype Contrastive Learning for Few-Shot Object Detection

## 项目简介

本仓库整理《基于多原型对比学习的三江源保护动物小样本目标检测方法》的 MPCL 核心实现，基于 MMFewShot 和 MMDetection 接入 FSCE。

目录采用增量覆盖形式，与 [CR-ECA-HCBSM-FSOD](https://github.com/sc20012/CR-ECA-HCBSM-FSOD) 的组织方式一致。仓库包含相对于基础框架新增的三个模型模块和一份独立配置。训练、测试、数据加载及 FSCE 检测器使用 MMFewShot 原有实现。


## 目录结构

```text
MP-FSCE-FSOD/
├── README.md
├── requirements.txt
├── LICENSE
├── NOTICE
├── .gitignore
├── configs/
│   └── MPCL.py
└── mmfewshot/
    └── detection/
        └── models/
            ├── losses/
            │   └── mpcl_loss.py
            └── roi_heads/
                ├── mpcl_roi_head.py
                └── bbox_heads/
                    └── mpcl_bbox_head.py
```

| 文件 | 用途 |
| --- | --- |
| `mpcl_loss.py` | 新类原型匹配、软分配、对比损失和原型正则项 |
| `mpcl_bbox_head.py` | 检测头、对比嵌入和原型参数管理 |
| `mpcl_roi_head.py` | RoI 特征提取、proposal IoU 计算及损失调用 |
| `MPCL.py` | 模型、数据处理、数据路径、训练和评测配置 |

## 环境

先安装 [MMFewShot](https://github.com/open-mmlab/mmfewshot) 源码环境和相应的 [MMDetection](https://github.com/open-mmlab/mmdetection) 依赖，在 MMFewShot 根目录执行本项目的训练与测试命令。

本地历史训练日志记录的主要版本如下，用于环境对照：

| 组件 | 版本 |
| --- | --- |
| Python | 3.9.24 |
| PyTorch | 2.1.0+cu121 |
| TorchVision | 0.16.0+cu121 |
| PyTorch CUDA Runtime | 12.1 |
| MMCV | 1.6.0 |
| MMDetection | 2.25.0+ |
| MMFewShot | 本地源码版，版本文件为 0.1.0 |
| OpenCV | 4.8.1 |

`MMDetection 2.25.0+` 中的 `+` 沿用日志记录，不表示确定的 Git 提交。本仓库依赖旧版 OpenMMLab 2.x/1.x 接口；安装时应按对应框架的说明选择兼容的 PyTorch、CUDA 和 MMCV 构建。

完成框架环境配置后，可安装其余运行依赖：

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` 是补充依赖清单，完整框架依赖由 MMFewShot/MMDetection 安装过程提供。

## 接入 MMFewShot

将三个 `mmfewshot/` 下的 Python 文件复制到现有 MMFewShot 项目中的同名相对目录。将 `configs/MPCL.py` 复制到：

```text
<MMFewShot_ROOT>/configs/detection/fsce/MPCL.py
```

配置中的 `custom_imports` 会导入三个模块并触发注册，无需用本仓库文件替换框架的 `__init__.py`。在未经其他扩展修改的基础 MMFewShot 源码环境中使用本包，可避免引入无关模块。

## 数据与权重

在 MMFewShot 根目录准备：

```text
data/mp_fsce_20shot/
├── train/
├── val/
├── test/
└── annotations/
    ├── train.json
    ├── val.json
    └── test.json

checkpoints/
└── base_training.pth
```

标注使用 COCO JSON，包含 `images`、`annotations` 和 `categories`。配置默认读取独立的训练、验证和测试标注文件。训练前将 `load_from` 指向实际的基类训练检查点，并确认检查点检测头与当前类别顺序、类别数相容。

配置中的类别顺序和零起始标签如下：

```text
0 xuebao        1 tusun         2 sheli          3 Bear
4 Camel         5 Cat           6 Cattle         7 Deer
8 Dog           9 Elephant     10 Fox          11 Giraffe
12 Horse       13 Kangaroo     14 Koala        15 Monkey
16 Mouse       17 Pig          18 Rabbit       19 Sheep
20 Tiger       21 Zebra        22 huangmomao
```

本实现的原型学习仅选择零起始标签 `[0, 1, 2, 22]`，分别对应雪豹、兔狲、猞猁和荒漠猫。以上标签是数据加载后的连续索引，不能直接当作 COCO JSON 的原始 `category_id`。更换数据集时，需要同步修改配置中的 `classes`、`num_classes`，以及两个核心文件中的 `novel_ids` 和损失文件中的 `mapping`。

## 训练和测试

以下命令均在 MMFewShot 根目录执行，使用该框架自带的入口脚本：

```bash
python tools/detection/train.py configs/detection/fsce/MPCL.py --work-dir work_dirs/mp_fsce
```

```bash
python tools/detection/test.py configs/detection/fsce/MPCL.py work_dirs/mp_fsce/epoch_24.pth --eval bbox
```

根据实际保存的检查点文件名调整测试命令。设置其他 shot 或不同数据划分时，修改 `data_root` 并选择对应的 JSON 清单；训练种子通过配置中的 `seed` 或训练入口的 `--seed` 设置。数据划分种子与训练种子分别管理。

## 提取时的配置值

| 项目 | 当前值 | 设置位置 |
| --- | --- | --- |
| 每类原型数 | 1 | `MPCL.py` 的 `model.roi_head.bbox_head.num_prototypes` |
| 对比嵌入维度 | 128 | `MPCL.py` 的 `mlp_head_channels` |
| 温度 | 0.5 | `MPCL.py` 的 `loss_contrast.temperature` |
| 对比损失权重 | 1.0 | `MPCL.py` 的 `loss_contrast.loss_weight` |
| 原型正则系数 | 0.01 | `mpcl_loss.py` 的 `proto_reg_weight` |
| IoU 权重系数 | 1.0 | `mpcl_loss.py` 的 `iou_weight_alpha` |
| SGD 学习率 | 0.002 | `MPCL.py` 的 `optimizer.lr` |
| 每 GPU batch size | 4 | `MPCL.py` 的 `data.samples_per_gpu` |
| 训练轮数 | 24 | `MPCL.py` 的 `runner.max_epochs` |
| 学习率衰减轮次 | 16、22 | `MPCL.py` 的 `lr_config.step` |
| 训练随机种子 | 42 | `MPCL.py` 的 `seed` |


