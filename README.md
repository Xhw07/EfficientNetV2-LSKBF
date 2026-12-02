# Painting Art Style Classification with Improved EfficientNetV2

Official PyTorch implementation of **"A Deep Learning Model for Painting Art Style Classification Based on Improved EfficientNetV2"**.

The model augments EfficientNetV2-S with a **dual-branch stem**, a **Large Kernel Selective Attention Block (LSKBlock)** and a **Bidirectional Feature Pyramid Network (BiFPN)** for fine-grained painting style recognition. It reaches **83.54%** test accuracy on a five-style subset of Pandora18K and improves the EfficientNetV2-S baseline by **5.76 percentage points**.

---

## Overview

Painting style cues live on two very different scales: brushstrokes and color dots are only a few pixels wide, whereas composition and color-block layout span the whole canvas. A single fixed receptive field and a final-layer-only classifier cannot serve both. This repository addresses the problem with three modifications on top of EfficientNetV2-S while keeping its parameter budget and inference speed:

| Module | Where | What it does |
| --- | --- | --- |
| **Dual-branch stem** (`DualStem`) | Shallowest layer | Keeps the original 3×3 stride-2 branch and adds a parallel 5×5 depthwise + 1×1 projection branch, enlarging the shallow observation range for strokes and color patches. The 1×1 projection is zero-initialized, so training starts exactly at the pretrained single-branch state. |
| **LSKBlock** (`LSKblock`) | After every MBConv stage block | Cascaded large-kernel depthwise convolutions (5×5 → dilated 7×7, combined 23×23 receptive field) with spatial gating masks, letting each position select the context level it needs. |
| **BiFPN** (`BiFPN`) | Between backbone and head | Aligns stages 3/4/5 to a common channel width, fuses them with normalized learnable weights in both top-down and bottom-up directions, then concatenates at the P3 resolution. |

Because all new parameters are added through separate layers, ImageNet weights are reused via a **whitelist layer-name mapping** (`pretrained_loader.py`); LSKBlock, BiFPN, the auxiliary stem branch and the classifier are trained from scratch.

### Architecture

![Framework of the proposed model](assets/framework.png)

*Dual-branch stem → Fused-MBConv / MBConv stages interleaved with LSKBlocks → BiFPN fusion of stages 3–5 → global pooling + linear classifier.*

---

## Results

Five-style Pandora18K subset, identical splits and training schedule, 100 epochs without early stopping:

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
| --- | --- | --- | --- | --- |
| EfficientNetV2-S (baseline) | 77.78% | 0.7859 | 0.7818 | – |
| **Ours (DualStem + LSKBlock + BiFPN)** | **83.54%** | **0.8393** | **0.8388** | **0.8384** |

Ablation: LSKBlock alone and BiFPN alone each bring only a marginal gain, while inserting both modules improves every metric simultaneously — the two modules are complementary (adaptive receptive field inside a layer, weighted cross-scale fusion across layers). Most residual errors sit on the Impressionism / Post-Impressionism pair, which is visually the most confusable pair in the subset.

---

## Repository structure

```
.
├── model.py               # DualStem, LSKblock, BiFPN, EfficientNetV2-S/M/L factories
├── train.py               # training entry (AMP, MixUp/CutMix, warmup + cosine, no early stop)
├── utils.py               # train_one_epoch, evaluate, LabelSmoothingCrossEntropy, mixup/cutmix
├── my_dataset.py          # dataset that reads label folders directly
├── pretrained_loader.py   # ImageNet weight remapping (whitelist, shape-checked)
├── test.py                # test-set evaluation: Acc / P / R / F1 / Specificity / AUC + confusion matrix
├── class_indices.json     # class name <-> index mapping produced by training
├── requirements.txt
└── assets/                # figures used in this README
```

---

## Installation

```bash
git clone https://github.com/<your-account>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
```

Tested with Python 3.11, PyTorch 2.x, CUDA 12.x on a single NVIDIA GPU (RTX 5060 Laptop, 8 GB). Mixed precision is enabled by default; a CPU-only run works but is much slower.

---

## Dataset

Experiments use the **Pandora18K** database, released by the Image Processing and Analysis Laboratory, University Politehnica of Bucharest:

- **Official page / download:** <http://imag.pub.ro/pandora/>
- **Reference paper:** C. Florea, R. Condorovici, C. Vertan, R. Butnaru, L. Florea, R. Vranceanu, *"Pandora: Description of a painting database for art movement recognition with baselines and perspectives"*, EUSIPCO 2016 — <https://arxiv.org/abs/1602.08855>
- Most of the paintings are digitized from **WikiArt** (<https://www.kaggle.com/datasets/steubk/wikiart>), the public mirror of the original collection.

The full database covers 18 art movements (~700–1,300 paintings each). This work uses **5 movements that are visually adjacent and therefore hard to separate**: Realism, Impressionism, Post-Impressionism, Cubism and Pop Art — 6,079 paintings in total, split 3:1:1.

| Class (folder name) | Train | Val | Test | Total |
| --- | --- | --- | --- | --- |
| `08_Realism` | 719 | 240 | 240 | 1,199 |
| `09_Impressionism` | 754 | 252 | 251 | 1,257 |
| `10_Post_Impressionism` | 766 | 255 | 255 | 1,276 |
| `14_Cubism` | 736 | 246 | 245 | 1,227 |
| `18_PopArt` | 672 | 224 | 224 | 1,120 |
| **Total** | **3,647** | **1,217** | **1,215** | **6,079** |

Folder names keep the original Pandora movement numbering, so the subset can be rebuilt by copying these five folders out of the released archive. Expected layout:

```
data/
├── train/
│   ├── 08_Realism/*.jpg
│   ├── 09_Impressionism/
│   ├── 10_Post_Impressionism/
│   ├── 14_Cubism/
│   └── 18_PopArt/
├── val/        # same five sub-folders
└── test/       # same five sub-folders
```

The dataset is **not** redistributed in this repository. Please obtain it from the official page above and follow its terms of use; the paintings remain under the copyright of their respective owners.

---

## Pretrained backbone weights

Download the torchvision EfficientNetV2-S ImageNet weights to the repository root as `pre_efficientnetv2-s.pth`:

```bash
python -c "import torchvision, urllib.request; \
url = torchvision.models.EfficientNet_V2_S_Weights.IMAGENET1K_V1.url; \
urllib.request.urlretrieve(url, 'pre_efficientnetv2-s.pth')"
```

`pretrained_loader.py` remaps `features.*` tensors onto the custom backbone one by one and skips anything with a shape mismatch, so the new modules keep their own initialization (the auxiliary stem branch stays zero-initialized). Passing no `--weights` trains from scratch.

---

## Training

```bash
python train.py \
  --data-path ./data \
  --weights ./pre_efficientnetv2-s.pth \
  --num-classes 5 \
  --epochs 100 \
  --batch-size 12 \
  --lr 5e-4
```

Key settings, all matching the paper:

- input 300×300 (`RandomResizedCrop(300)`, scale 0.8–1.0; validation `Resize(340)` + `CenterCrop(300)`); augmentations: horizontal flip, color jitter, ±10° rotation, random erasing
- AdamW, weight decay 5e-4, **layered learning rates**: pretrained backbone at `0.2 × lr`, LSKBlock / BiFPN / auxiliary stem / head at `lr`
- 5-epoch linear warmup followed by cosine annealing; gradient clipping at norm 1.0
- label smoothing 0.05; MixUp / CutMix applied with probability 0.5
- **all 100 epochs are run — no early stopping**
- checkpoints and `training_results.txt` are written to `./weights` and the repository root; existing weight files are never overwritten
- TensorBoard: `tensorboard --logdir=runs`

Ablation switches live in the model factory, e.g.

```bash
python train.py --data-path ./data --weights ./pre_efficientnetv2-s.pth --no-dual-stem   # drop the dual-branch stem
```

and in `model.py`:

```python
efficientnetv2_s(num_classes=5, use_lsk=False, use_bifpn=False)   # plain baseline
efficientnetv2_s(num_classes=5, use_lsk=True,  use_bifpn=False)   # + LSKBlock only
efficientnetv2_s(num_classes=5, use_lsk=False, use_bifpn=True)    # + BiFPN only
efficientnetv2_s(num_classes=5, use_lsk=True,  use_bifpn=True)    # full model
```

---

## Evaluation

Put the trained checkpoint under `weights/` and set the path inside `test.py`:

```python
state_dict = torch.load('weights/best_model.pth', map_location=device)
```

then run

```bash
python test.py
```

It prints accuracy, macro/weighted precision-recall-F1, per-class specificity and AUC, the confusion matrix and the classification report, and saves `test_results.txt` plus `confusion_matrix.png`.

---

## Inference on a single image

```python
import torch, json
from PIL import Image
from torchvision import transforms
from model import efficientnetv2_s

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = efficientnetv2_s(num_classes=5, use_lsk=True, use_bifpn=True).to(device)
model.load_state_dict(torch.load('weights/best_model.pth', map_location=device))
model.eval()

tf = transforms.Compose([
    transforms.Resize(340), transforms.CenterCrop(300),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
classes = json.load(open('class_indices.json'))

img = tf(Image.open('your_painting.jpg').convert('RGB')).unsqueeze(0).to(device)
with torch.no_grad():
    prob = torch.softmax(model(img), dim=1)[0]
conf, idx = prob.max(0)
print(f'{classes[str(idx.item())]}  {conf.item():.4f}')
```

The preprocessing must stay identical to validation (300 crop, ImageNet statistics) — resizing to 224 will noticeably hurt accuracy.

---

## Trained weights

Checkpoints are ~257 MB each and exceed GitHub's 100 MB per-file limit, so they are **not** committed to this repository. The best model is attached to the [Releases](../../releases) page of this repository; download it, put it under `weights/`, and point `test.py` at it.

---

## Citation

If you find this code useful, please cite:

```bibtex
@article{<your-key>,
  title   = {A Deep Learning Model for Painting Art Style Classification Based on Improved EfficientNetV2},
  author  = {<authors>},
  journal = {<journal>},
  year    = {<year>}
}
```

Please also cite the Pandora18K database:

```bibtex
@inproceedings{florea2016pandora,
  title     = {Pandora: Description of a painting database for art movement recognition with baselines and perspectives},
  author    = {Florea, Corneliu and Condorovici, Raluca and Vertan, Constantin and Butnaru, R{\u{a}}zvan and Florea, Laura and Vranceanu, R{\u{a}}zvan},
  booktitle = {24th European Signal Processing Conference (EUSIPCO)},
  pages     = {918--922},
  year      = {2016}
}
```

---

## License

The code is released under the MIT License. The Pandora18K / WikiArt images are **not** included here; please obtain them from the official sources and respect their terms of use.
