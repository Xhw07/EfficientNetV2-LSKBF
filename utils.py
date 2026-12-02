# utils.py
import json
import os
import pickle
import random
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from torch.amp import autocast


# ---------- MixUp / CutMix ----------
def mixup_data(x, y, alpha=0.2):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = float(np.random.beta(alpha, alpha))
    index = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, y, y[index], lam


def cutmix_data(x, y, alpha=1.0):
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    index = torch.randperm(x.size(0), device=x.device)
    H, W = x.size(2), x.size(3)
    cut_rat = float(np.sqrt(1.0 - lam))
    cut_h, cut_w = int(H * cut_rat), int(W * cut_rat)
    cy, cx = np.random.randint(H), np.random.randint(W)
    y1, y2 = np.clip(cy - cut_h // 2, 0, H), np.clip(cy + cut_h // 2, 0, H)
    x1, x2 = np.clip(cx - cut_w // 2, 0, W), np.clip(cx + cut_w // 2, 0, W)
    x = x.clone()
    x[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]
    lam = 1.0 - float((y2 - y1) * (x2 - x1)) / float(H * W)
    return x, y, y[index], lam


class LabelSmoothingCrossEntropy(nn.Module):
    """Label Smoothing损失函数，防止过拟合"""

    def __init__(self, smoothing=0.1):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing

    def forward(self, x, target):
        confidence = 1.0 - self.smoothing
        log_probs = torch.nn.functional.log_softmax(x, dim=-1)
        nll_loss = -log_probs.gather(dim=-1, index=target.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1)
        smooth_loss = -log_probs.mean(dim=-1)
        loss = confidence * nll_loss + self.smoothing * smooth_loss
        return loss.mean()


def train_one_epoch(model, optimizer, data_loader, device, epoch, scaler=None, loss_function=None,
                    mix_prob=0.5):
    """训练一轮，支持 MixUp/CutMix 混合增强"""
    if loss_function is None:
        loss_function = nn.CrossEntropyLoss()

    model.train()
    accu_loss = torch.zeros(1).to(device)
    accu_num = torch.zeros(1).to(device)
    optimizer.zero_grad()

    sample_num = 0
    data_loader = tqdm(data_loader, file=sys.stdout, desc=f"Epoch {epoch}")

    for step, data in enumerate(data_loader):
        images, labels = data
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        sample_num += images.shape[0]

        # 按概率做 MixUp / CutMix
        use_mix = random.random() < mix_prob
        if use_mix:
            if random.random() < 0.5:
                images, y_a, y_b, lam = mixup_data(images, labels, alpha=0.2)
            else:
                images, y_a, y_b, lam = cutmix_data(images, labels, alpha=1.0)

        if scaler is not None:
            with autocast('cuda'):
                pred = model(images)
                if use_mix:
                    loss = lam * loss_function(pred, y_a) + (1 - lam) * loss_function(pred, y_b)
                else:
                    loss = loss_function(pred, labels)

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        else:
            pred = model(images)
            if use_mix:
                loss = lam * loss_function(pred, y_a) + (1 - lam) * loss_function(pred, y_b)
            else:
                loss = loss_function(pred, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        pred_classes = torch.max(pred, dim=1)[1]
        ref = labels if not use_mix else y_a
        accu_num += torch.eq(pred_classes, ref).sum()
        accu_loss += loss.detach()

        if step % 20 == 0:
            current_acc = accu_num.item() / sample_num
            current_loss = accu_loss.item() / (step + 1)
            data_loader.set_description(
                f"Epoch {epoch} Loss: {current_loss:.3f} Acc: {current_acc:.3f} LR: {optimizer.param_groups[0]['lr']:.2e}"
            )

    return accu_loss.item() / (step + 1), accu_num.item() / sample_num


@torch.no_grad()
def evaluate(model, data_loader, device, epoch, loss_function=None, tta=False):
    """评估，tta=True 时对每张图做水平翻转平均"""
    if loss_function is None:
        loss_function = nn.CrossEntropyLoss()

    model.eval()

    accu_num = torch.zeros(1).to(device)
    accu_loss = torch.zeros(1).to(device)

    sample_num = 0
    data_loader = tqdm(data_loader, file=sys.stdout)
    for step, data in enumerate(data_loader):
        images, labels = data
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        sample_num += images.shape[0]

        with autocast('cuda'):
            pred = model(images)
            if tta:
                pred = 0.5 * pred + 0.5 * model(torch.flip(images, dims=[3]))
        pred_classes = torch.max(pred, dim=1)[1]
        accu_num += torch.eq(pred_classes, labels).sum()

        loss = loss_function(pred, labels)
        accu_loss += loss

        data_loader.desc = "[valid epoch {}] loss: {:.3f}, acc: {:.3f}".format(
            epoch,
            accu_loss.item() / (step + 1),
            accu_num.item() / sample_num
        )

    return accu_loss.item() / (step + 1), accu_num.item() / sample_num


# 保持原有的其他函数不变
def read_split_data(root: str, val_rate: float = 0.2):
    # ... 你原来的代码保持不变 ...
    random.seed(0)
    assert os.path.exists(root), "dataset root: {} does not exist.".format(root)

    flower_class = [cla for cla in os.listdir(root) if os.path.isdir(os.path.join(root, cla))]
    flower_class.sort()
    class_indices = dict((k, v) for v, k in enumerate(flower_class))
    json_str = json.dumps(dict((val, key) for key, val in class_indices.items()), indent=4)
    with open('class_indices.json', 'w') as json_file:
        json_file.write(json_str)

    train_images_path = []
    train_images_label = []
    val_images_path = []
    val_images_label = []
    every_class_num = []
    supported = [".jpg", ".JPG", ".png", ".PNG"]

    for cla in flower_class:
        cla_path = os.path.join(root, cla)
        images = [os.path.join(root, cla, i) for i in os.listdir(cla_path)
                  if os.path.splitext(i)[-1] in supported]
        images.sort()
        image_class = class_indices[cla]
        every_class_num.append(len(images))
        val_path = random.sample(images, k=int(len(images) * val_rate))

        for img_path in images:
            if img_path in val_path:
                val_images_path.append(img_path)
                val_images_label.append(image_class)
            else:
                train_images_path.append(img_path)
                train_images_label.append(image_class)

    print("{} images were found in the dataset.".format(sum(every_class_num)))
    print("{} images for training.".format(len(train_images_path)))
    print("{} images for validation.".format(len(val_images_path)))

    assert len(train_images_path) > 0, "number of training images must greater than 0."
    assert len(val_images_path) > 0, "number of validation images must greater than 0."

    plot_image = False
    if plot_image:
        plt.bar(range(len(flower_class)), every_class_num, align='center')
        plt.xticks(range(len(flower_class)), flower_class)
        for i, v in enumerate(every_class_num):
            plt.text(x=i, y=v + 5, s=str(v), ha='center')
        plt.xlabel('image class')
        plt.ylabel('number of images')
        plt.title('flower class distribution')
        plt.show()

    return train_images_path, train_images_label, val_images_path, val_images_label


def read_dir_dataset(train_root: str, val_root: str):
    """直接读取已划分好的 train / val 目录: root/类别名/图片"""
    supported = [".jpg", ".JPG", ".png", ".PNG", ".jpeg", ".JPEG"]
    assert os.path.exists(train_root), "train root: {} does not exist.".format(train_root)
    assert os.path.exists(val_root), "val root: {} does not exist.".format(val_root)

    flower_class = sorted([d for d in os.listdir(train_root)
                           if os.path.isdir(os.path.join(train_root, d))])
    class_indices = {k: v for v, k in enumerate(flower_class)}
    json_str = json.dumps({str(v): k for k, v in class_indices.items()},
                          indent=4, ensure_ascii=False)
    with open('class_indices.json', 'w', encoding='utf-8') as json_file:
        json_file.write(json_str)

    def _load(root):
        paths, labels = [], []
        for cla in flower_class:
            cla_path = os.path.join(root, cla)
            if not os.path.isdir(cla_path):
                continue
            for i in sorted(os.listdir(cla_path)):
                if os.path.splitext(i)[-1] in supported:
                    paths.append(os.path.join(cla_path, i))
                    labels.append(class_indices[cla])
        return paths, labels

    train_p, train_l = _load(train_root)
    val_p, val_l = _load(val_root)
    print("{} classes, {} train images, {} val images.".format(
        len(flower_class), len(train_p), len(val_p)))
    assert len(train_p) > 0, "number of training images must greater than 0."
    assert len(val_p) > 0, "number of validation images must greater than 0."
    return train_p, train_l, val_p, val_l


def plot_data_loader_image(data_loader):
    batch_size = data_loader.batch_size
    plot_num = min(batch_size, 4)

    json_path = './class_indices.json'
    assert os.path.exists(json_path), json_path + " does not exist."
    json_file = open(json_path, 'r')
    class_indices = json.load(json_file)

    for data in data_loader:
        images, labels = data
        for i in range(plot_num):
            img = images[i].numpy().transpose(1, 2, 0)
            img = (img * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]) * 255
            label = labels[i].item()
            plt.subplot(1, plot_num, i + 1)
            plt.xlabel(class_indices[str(label)])
            plt.xticks([])
            plt.yticks([])
            plt.imshow(img.astype('uint8'))
        plt.show()


def write_pickle(list_info: list, file_name: str):
    with open(file_name, 'wb') as f:
        pickle.dump(list_info, f)


def read_pickle(file_name: str) -> list:
    with open(file_name, 'rb') as f:
        info_list = pickle.load(f)
        return info_list