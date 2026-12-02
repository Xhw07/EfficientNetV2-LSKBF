import argparse
import copy
import math
import os
import shutil

import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from model import efficientnetv2_s
from pretrained_loader import load_pretrained_imagenet
from my_dataset import MyDataSet
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from utils import evaluate, read_dir_dataset, train_one_epoch, LabelSmoothingCrossEntropy

# 混合精度训练
from torch.amp import GradScaler


class ModelEMA:
    """权重指数滑动平均，验证与保存均使用 EMA 平滑权重，通常更稳更高"""
    def __init__(self, model, decay=0.9998):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1 - self.decay)
            else:
                v.copy_(msd[k])


def main(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    scaler = GradScaler('cuda')

    print(args)
    # 相对权重路径若当前目录找不到，按脚本所在目录解析（避免 PyCharm 工作目录不同报错）
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if args.weights and not os.path.isabs(args.weights) and not os.path.exists(args.weights):
        args.weights = os.path.join(base_dir, os.path.basename(args.weights))
    print('Start Tensorboard with "tensorboard --logdir=runs", view at http://localhost:6006/')
    tb_writer = SummaryWriter()

    # 创建weights目录（不删除已有文件，避免覆盖之前训练的权重）
    os.makedirs("./weights", exist_ok=True)

    # 直接读取已划分好的 data/train 与 data/val
    train_root = os.path.join(args.data_path, "train")
    val_root = os.path.join(args.data_path, "val")
    train_images_path, train_images_label, val_images_path, val_images_label = read_dir_dataset(
        train_root, val_root)

    # 数据增强（适度，避免小数据集上增强过强导致欠拟合/震荡）
    data_transform = {
        "train": transforms.Compose([
            transforms.RandomResizedCrop(300, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.5)
        ]),
        "val": transforms.Compose([
            transforms.Resize(340),
            transforms.CenterCrop(300),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    }

    train_dataset = MyDataSet(images_path=train_images_path,
                              images_class=train_images_label,
                              transform=data_transform["train"])
    val_dataset = MyDataSet(images_path=val_images_path,
                            images_class=val_images_label,
                            transform=data_transform["val"])

    # 数据泄露检查
    train_set = set(train_images_path)
    val_set = set(val_images_path)
    overlap = train_set & val_set
    if overlap:
        print(f"❌ 发现 {len(overlap)} 张训练/验证重叠图片！")
    else:
        print("✅ 训练集和验证集无重叠")

    batch_size = args.batch_size
    nw = min([os.cpu_count() // 4, 4])
    print(f'Using {nw} dataloader workers')

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        pin_memory=True, num_workers=nw,
        collate_fn=train_dataset.collate_fn, drop_last=True)

    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        pin_memory=True, num_workers=nw,
        collate_fn=val_dataset.collate_fn)

    # 创建模型
    model = efficientnetv2_s(num_classes=args.num_classes,
                             use_lsk=True, use_bifpn=True,
                             use_dual_stem=not args.no_dual_stem).to(device)

    # A方案：加载 ImageNet 预训练主干权重（按层名映射，LSK/BiFPN/head 随机初始化）
    if args.weights and os.path.exists(args.weights):
        n = load_pretrained_imagenet(model, args.weights, use_bifpn=True)
        print(f"✅ 已加载ImageNet预训练主干权重，匹配张量数: {n}")
    elif args.weights:
        raise FileNotFoundError("not found weights file: {}".format(args.weights))
    else:
        print("🔧 从头开始训练（无预训练权重）")

    for param in model.parameters():
        param.requires_grad = True

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"📊 总参数数: {total_params:,} | 可训练参数: {trainable_params:,}")

    # 优化器：分层学习率 —— 预训练主干小步微调，新增 LSK/BiFPN/head 大步学习
    lsk_ids = set()
    for m in model.modules():
        if type(m).__name__ == 'LSKblock':
            lsk_ids.update(id(p) for p in m.parameters())

    backbone_pg, new_pg = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # 新增的双分支 Stem 旁路属于新参数，需与 LSK/BiFPN/head 一起用全学习率；
        # 若落入主干组（0.2*lr）会导致旁路学习过慢。
        if (id(p) in lsk_ids or 'bifpn' in name.lower()
                or name.startswith('head') or name.startswith('stem.aux')):
            new_pg.append(p)
        else:
            backbone_pg.append(p)

    optimizer = optim.AdamW([
        {'params': backbone_pg, 'lr': args.lr * 0.2},
        {'params': new_pg, 'lr': args.lr},
    ], weight_decay=5e-4, betas=(0.9, 0.999))
    print(f"🔧 分层学习率：预训练主干 {args.lr * 0.2:.1e} | LSK/BiFPN/双Stem旁路/head {args.lr:.1e}")

    # 前5轮线性warmup + 余弦退火，缓解从头训练初期震荡
    warmup_epochs = 5

    def warmup_cosine(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, args.epochs - warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup_cosine)

    # 损失函数（Label Smoothing，真正传入训练过程）
    loss_function = LabelSmoothingCrossEntropy(smoothing=0.05)

    # 结果记录文件
    data_file = open("training_results.txt", "w", encoding="utf-8")
    data_file.write("Epoch\tTrain_Acc\tTrain_Loss\tVal_Acc\tVal_Loss\tLearning_Rate\n")

    best_acc = 0.0
    best_epoch = 0

    # EMA 已关闭（验证与保存都用原模型）
    print("✅ EMA 已关闭，验证与保存使用原模型权重")

    print("\n" + "=" * 86)
    print(f"开始训练，共 {args.epochs} 轮（无早停，全部跑完）")
    print("=" * 86)
    print(f"{'Epoch':<7}{'Train Acc':<11}{'Train Loss':<11}{'Val Acc':<11}{'Val Loss':<11}{'LR':<11}{'备注'}")
    print("-" * 86)

    for epoch in range(args.epochs):
        train_loss, train_acc = train_one_epoch(
            model=model, optimizer=optimizer, data_loader=train_loader,
            device=device, epoch=epoch, scaler=scaler, loss_function=loss_function,
            mix_prob=0.5)

        val_loss, val_acc = evaluate(model=model, data_loader=val_loader,
                                     device=device, epoch=epoch, tta=False)

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        # tensorboard
        tb_writer.add_scalar("train_loss", train_loss, epoch)
        tb_writer.add_scalar("train_acc", train_acc, epoch)
        tb_writer.add_scalar("val_loss", val_loss, epoch)
        tb_writer.add_scalar("val_acc", val_acc, epoch)
        tb_writer.add_scalar("learning_rate", current_lr, epoch)

        data_file.write(f"{epoch + 1}\t{train_acc:.4f}\t{train_loss:.4f}\t"
                        f"{val_acc:.4f}\t{val_loss:.4f}\t{current_lr:.6f}\n")
        data_file.flush()

        mark = "★ best" if val_acc > best_acc else ""
        print(f"{epoch + 1:<7}{train_acc:<11.4f}{train_loss:<11.4f}"
              f"{val_acc:<11.4f}{val_loss:<11.4f}{current_lr:<11.6f}{mark}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), f"./weights/best_model_epoch{best_epoch}_acc{val_acc:.4f}.pth")
            print(f"  💾 保存最佳模型: best_model_epoch{best_epoch}_acc{val_acc:.4f}.pth")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    torch.save(model.state_dict(), f"./weights/final_model_epoch{args.epochs}_acc{best_acc:.4f}.pth")

    print("=" * 86)
    print(f"训练完成！共 {args.epochs} 轮")
    print(f"🏆 最佳验证准确率: {best_acc:.4f} ({best_acc:.2%}) 第 {best_epoch} 轮")
    data_file.write(f"\nBest Accuracy: {best_acc:.4f} at Epoch {best_epoch}\n")
    data_file.close()
    print("=" * 86)


def parse_opt():
    parser = argparse.ArgumentParser(description='EfficientNetV2-S + LSK + BiFPN Training')
    parser.add_argument('--num-classes', type=int, default=5, help='number of classes')
    parser.add_argument('--epochs', type=int, default=100, help='training epochs')
    parser.add_argument('--batch-size', type=int, default=12, help='batch size')
    parser.add_argument('--lr', type=float, default=5e-4, help='learning rate')
    parser.add_argument('--data-path', type=str, default='./data', help='dataset root (contains train/ and val/)')
    parser.add_argument('--weights', type=str, default='./pre_efficientnetv2-s.pth', help='initial weights path')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', help='device')
    parser.add_argument('--no-dual-stem', action='store_true',
                        help='ablation: disable the dual-branch stem (use original single 3x3 stem)')
    return parser.parse_args()


if __name__ == '__main__':
    opt = parse_opt()
    main(opt)
