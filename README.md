# EfficientNetV2-LSK-BiFPN

融合**大核选择性注意力（Large Kernel Selective Attention, LSK）**与**双向特征金字塔（Bidirectional Feature Pyramid Network, BiFPN）**，并在最浅层引入**双分支 Stem**的绘画艺术风格分类模型，面向数字人文场景。

> 对应论文：*A Deep Learning Model for Painting Art Style Classification Based on Improved EfficientNetV2*

## 结果概览

测试集（1215 张，五类）实测：

| 划分 | 样本数 | Accuracy | macro Precision | macro Recall | macro F1 |
|---|---:|---:|---:|---:|---:|
| 验证集（best，第 75 轮） | 1217 | 82.91% | – | – | – |
| 测试集 | 1215 | **83.54%** | 0.8393 | 0.8375 | 0.8382 |

**复现记录**（本仓库当前实现，batch 12，300×300，100 轮，未早停，未启用 EMA，RTX 5060 Laptop）：

| 划分 | 论文报告 | 本仓库复现 |
|---|---:|---:|
| 验证集（1217） | 83.20% | 82.91% |
| 测试集（1215） | 83.54% | **83.54%** |

测试集 1215 张里错 200 张。逐类准确率：立体主义 93.1%（228/245）、波普艺术 90.2%（202/224）、现实主义 82.9%（199/240）、印象派 78.5%（197/251）、后印象派 74.1%（189/255）。

三点需要如实说明：

1. 200 张错误里有 65 张集中在印象派 ↔ 后印象派之间（Imp→Post 30 张、Post→Imp 35 张），占全部错误的 32.5%，这两派本来就以色调和笔触高度重叠著称；把这一对之外的四类单看，准确率在 82% 以上，Cubism / Pop Art 均在 90% 以上。
2. 论文正文的 macro Recall 0.8388、macro F1 0.8384 与本仓库实测的 0.8375、0.8382 有 0.001 量级差异，Precision 0.8393 完全一致；这一差异来自四舍五入与混淆矩阵的归属口径，混淆矩阵本身（199/197/189/228/202）与论文完全一致。
3. 模型约 **67 M** 参数（checkpoint 256.6 MB，fp32），比 EfficientNetV2-S 的 21.5 M 大两倍多，增量几乎全部来自 BiFPN 的 3×3 融合卷积（3840→1280，约 44 M）。论文强调"低推理开销"，参数这一侧的说法需要收窄：FLOPs 和延迟确实可控，但**参数不是轻量级的**，部署时请以实测显存和吞吐为准。

消融实验按论文图 8 口径：单独加 LSKBlock 提升 0.74 个百分点、单独加 BiFPN 提升 1.40 个百分点，两者同时嵌入提升 5.84 个百分点并在 Sensitivity / Precision / F1 / Specificity / Accuracy 五项上同时最优；本仓库**未重跑**这四组消融，对应的开关见「快速开始」。

## 方法

```text
Input(300×300) → DualStem(/2) → Stage1 → Stage2 → Stage3 → Stage4 → Stage5
                                                    │        │        │
                                                    └────────┴────────┴──→ BiFPN
                                                                              │
                     GAP → Dropout → FC → Softmax ←── 3×3 融合 ← 三路拼接 ←──┘

DualStem  ┌─ 主支：Conv 3×3 /2 → BN → SiLU        （保留原层名，加载预训练权重）
          └─ 旁路：DWConv 5×5 /2 → BN → SiLU → Conv 1×1（零初始化）

LSKBlock  ┌─ Level1：DWConv 5×5
（串在    ├─ Level2：DWConv 7×7，dilation=3，接在 Level1 输出上 → 合成 23×23 感受野
 MBConv   ├─ 通道压缩：各 1×1 降到 C/2 后拼接
 之后）   └─ 门控：[AvgPool, MaxPool] → Conv 7×7 → Sigmoid → 加权求和 → Conv 1×1 → 残差

BiFPN     ┌─ 1×1 对齐 Stage3/4/5 到 1280 通道
          ├─ 自顶向下：深层语义注入浅层
          ├─ 自底向上：浅层位置证据回传深层（迭代 2 次）
          └─ P3 分辨率拼接 → BN → ReLU → Conv 3×3
```

批归一化后的图像先经双分支 Stem 提取边缘、笔触方向与色块边界，再由四阶段（步长 2 下采样）提取多尺度特征。凡属 MBConv 阶段（Stage4/5/6 配置位）的块，后面都串一个 LSKBlock；Stage3/4/5 的末块输出被收集出来送进 BiFPN，融合后经全局平均池化、Dropout 与线性分类头输出五类概率。

**双分支 Stem**：原 3×3 分支层名与形状完全不变，因此 ImageNet 权重照常加载；并联支路用 5×5 深度可分离卷积扩大浅层观察范围，末端 1×1 投影零初始化，训练起点等价于原单分支网络：

$$
F_{\text{stem}}(X)=\mathrm{SiLU}\big(\mathrm{BN}(\mathrm{Conv}_{3\times3}(X))\big)+\mathrm{PW}\big(\mathrm{SiLU}(\mathrm{BN}(\mathrm{DW}_{5\times5}(X)))\big)
$$

**LSKBlock**：不再用单一固定窗口，而是级联两个不同尺度的深度可分离卷积，再用像素级门控在两者之间做选择——笔触密集处倾向小窗口、色块平坦处倾向大窗口，避免背景墙面、画框、阴影的响应压过细笔触。两个候选各压到 C/2 通道，拼接后仍是 C 通道，因此下游维度不变；额外参数只来自 1×1 与 7×7 门控卷积。

**BiFPN**：先 1×1 对齐通道，再用归一化的可学习权重融合，而不是等权相加：

$$
w_i=\frac{\mathrm{ReLU}(\tilde{w}_i)}{\varepsilon+\sum_j \mathrm{ReLU}(\tilde{w}_j)},\qquad \varepsilon=10^{-4}
$$

自顶向下传语义、自底向上传位置，整体迭代 2 次，给浅层细节第二次进入深层的机会。三路在 P3 分辨率上**拼接**而非相加——三层证据性质不同，相加会把它们揉成一团。

**训练侧设置**：AdamW，分层学习率（预训练主干取 `0.2×lr`，LSK / BiFPN / Stem 旁路 / 分类头取 `lr`），前 5 轮线性 warmup + 余弦退火，标签平滑 0.05，以 0.5 概率施加 MixUp / CutMix，梯度裁剪 1.0，混合精度训练，100 轮全部跑完、不设早停。

## 数据集

Pandora18K 五风格子集（现实主义 / 印象派 / 后印象派 / 立体主义 / 波普艺术），由布加勒斯特 Politehnica 大学图像处理与分析实验室发布，画作多数字化自 WikiArt。完整库覆盖 18 个流派（每类 700–1300 幅），本仓库取其中视觉相邻、最难区分的五类，共 6079 张，按 3:1:1 划分：

| 类别（文件夹名） | 训练 | 验证 | 测试 | 合计 |
|---|---:|---:|---:|---:|
| `08_Realism` | 719 | 240 | 240 | 1199 |
| `09_Impressionism` | 754 | 252 | 251 | 1257 |
| `10_Post_Impressionism` | 766 | 255 | 255 | 1276 |
| `14_Cubism` | 736 | 246 | 245 | 1227 |
| `18_PopArt` | 672 | 224 | 224 | 1120 |
| **合计** | **3647** | **1217** | **1215** | **6079** |

原始 Pandora18K 请从 [imag.pub.ro/pandora](http://imag.pub.ro/pandora/) 获取（参见 EUSIPCO 2016 的 Pandora 论文，[arXiv:1602.08855](https://arxiv.org/abs/1602.08855)）；WikiArt 原库见 [kaggle.com/datasets/steubk/wikiart](https://www.kaggle.com/datasets/steubk/wikiart)。**本仓库不附带图像数据**，画作版权归各自权利人所有。

文件夹名保留了 Pandora 的原始流派编号，从官方压缩包里拷出这五个目录即可还原子集：

```text
data/
├── train/
│   ├── 08_Realism/
│   ├── 09_Impressionism/
│   ├── 10_Post_Impressionism/
│   ├── 14_Cubism/
│   └── 18_PopArt/
├── val/        # 同 train 的五个类别子目录
└── test/       # 同上
```

## 环境

| 项目 | 配置 |
|---|---|
| 操作系统 | Windows 11 (64-bit) |
| CPU | Intel Core i9-14900 |
| GPU | NVIDIA GeForce RTX 5060 Laptop (8 GB) |
| PyTorch / torchvision | 2.x（用到 `torch.amp`，需 ≥ 2.3）/ 0.18+ |
| Python | 3.11 |
| 训练开销 | batch 12、300×300，100 轮无早停，单卡 RTX 5060 Laptop |

## 快速开始

```bash
git clone https://github.com/Xhw07/EfficientNetV2-LSK-BiFPN.git
cd EfficientNetV2-LSK-BiFPN
pip install -r requirements.txt

# 下载 ImageNet 预训练主干（82.7 MB）
python -c "import torchvision, urllib.request; url = torchvision.models.EfficientNet_V2_S_Weights.IMAGENET1K_V1.url; urllib.request.urlretrieve(url, 'pre_efficientnetv2-s.pth')"

# 训练
python train.py --data-path ./data --weights ./pre_efficientnetv2-s.pth --num-classes 5 --epochs 100 --batch-size 12 --lr 5e-4

# 测试（先把 test.py 里的 checkpoint 路径改成你的权重）
python test.py

# 参数量统计
python -c "from model import efficientnetv2_s; m = efficientnetv2_s(num_classes=5); print(f'{sum(p.numel() for p in m.parameters())/1e6:.1f} M')"
```

复现消融表（四组配置：baseline / +LSK / +BiFPN / 本文）。`use_lsk`、`use_bifpn` 在 `train.py` 建模型那一行调整（或自行补 `--no-lsk` / `--no-bifpn` 参数）：

```python
model = efficientnetv2_s(num_classes=5, use_lsk=False, use_bifpn=False)   # baseline
model = efficientnetv2_s(num_classes=5, use_lsk=True,  use_bifpn=False)   # + LSKBlock
model = efficientnetv2_s(num_classes=5, use_lsk=False, use_bifpn=True)    # + BiFPN
model = efficientnetv2_s(num_classes=5, use_lsk=True,  use_bifpn=True)    # 本文
```

双分支 Stem 已提供命令行开关，其余两组模块走上面这行代码：

```bash
python train.py --data-path ./data --weights ./pre_efficientnetv2-s.pth --no-dual-stem
```

常用参数：`--num-classes`（5）、`--epochs`（100）、`--batch-size`（12）、`--lr`（5e-4）、`--data-path`（`./data`）、`--weights`（`./pre_efficientnetv2-s.pth`）、`--device`、`--no-dual-stem`。验证与测试流程只做 resize 340 + center crop 300 + 归一化，不含随机增强。

训练产物写在仓库根目录：`weights/best_model_epoch{E}_acc{acc}.pth`（不覆盖历史文件）、`weights/final_model_epoch100_acc{acc}.pth`、`training_results.txt`（逐轮 acc / loss / lr）、`class_indices.json`（类别映射，训练时自动重写）、`runs/`（TensorBoard，`tensorboard --logdir=runs`）。测试额外输出 `test_results.txt` 与 `confusion_matrix.png`。

## 目录结构

```text
EfficientNetV2-LSK-BiFPN/
├── model.py               # DualStem / LSKblock / BiFPN / EfficientNetV2-S,M,L
├── train.py               # 训练入口：AMP、MixUp/CutMix、warmup+余弦、无早停
├── test.py                # 测试：Acc / P / R / F1 / 逐类特异度 / AUC + 混淆矩阵
├── utils.py               # train_one_epoch / evaluate / LabelSmoothingCrossEntropy
├── my_dataset.py          # 按类别文件夹读取的数据集
├── pretrained_loader.py   # ImageNet 权重白名单映射（形状不匹配自动跳过）
├── class_indices.json     # 类别名 <-> 索引
├── requirements.txt
├── .gitignore
└── README.md
```

## 指标口径

`test.py` 输出整体 Accuracy、macro 与 weighted 的 Precision / Recall / F1、逐类 Specificity（one-vs-rest）与 one-vs-rest ROC-AUC，并保存混淆矩阵图与分类报告。指标由 scikit-learn 计算（`precision_score` / `recall_score` / `f1_score` / `roc_auc_score`，`zero_division=0`），特异度由混淆矩阵手算：`TN / (TN + FP)`。

## 局限

- 仅覆盖五个流派，且选的都是视觉相邻的类别，标注本身存在争议（印象派与后印象派的边界尤甚），扩到 18 类时准确率会明显下降；
- 仅做单标签风格分类，没有笔触、色彩、构图等风格要素的定位或弱监督分析；
- 未针对低分辨率、褪色、修复痕迹、翻拍偏色等退化做专项优化，实馆藏数字化图像的鲁棒性尚未验证；
- 参数约 67 M，其中 BiFPN 的 3×3 融合卷积占约 44 M，是本模型最重的部分；若要上端侧，建议把融合改为 1×1 或分组卷积后重新标定精度；
- 双分支 Stem 的独立增益尚未在正文给出数字（消融只覆盖 LSK 与 BiFPN 两组），`--no-dual-stem` 开关已保留，可直接补跑。

## 引用

```bibtex
@misc{efficientnetv2lskbifpn2026,
  title  = {A Deep Learning Model for Painting Art Style Classification Based on Improved EfficientNetV2},
  author = {Xhw07},
  year   = {2026},
  url    = {https://github.com/Xhw07/EfficientNetV2-LSK-BiFPN}
}
```

数据集请一并引用：

```bibtex
@inproceedings{florea2016pandora,
  title     = {Pandora: Description of a painting database for art movement recognition with baselines and perspectives},
  author    = {Florea, Corneliu and Condorovici, Raluca and Vertan, Constantin and Butnaru, Razvan and Florea, Laura and Vranceanu, Razvan},
  booktitle = {24th European Signal Processing Conference (EUSIPCO)},
  pages     = {918--922},
  year      = {2016}
}
```

## 许可与致谢

代码基于 MIT 许可发布。

结构设计参考 EfficientNetV2（Tan & Le）、BiFPN（EfficientDet）、LSKNet（Visual Attention Network）与 Pandora18K 数据集。本仓库只保留与本任务相关的实现，未包含上游仓库的检测 / 分割 / 蒸馏配置；数据集图像不在本仓库内分发。

---

English version: [README_EN.md](README_EN.md)
