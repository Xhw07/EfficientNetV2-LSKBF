import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix, classification_report,
                             accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score)
from torch.utils.data import DataLoader
from torchvision import transforms
from model import efficientnetv2_s
from my_dataset import MyDataSet


def read_test_data(test_root):
    """读取测试集目录: test_root/类别名/图片"""
    supported = [".jpg", ".JPG", ".png", ".PNG", ".jpeg", ".JPEG"]
    assert os.path.exists(test_root), "test root: {} does not exist.".format(test_root)

    classes = sorted([d for d in os.listdir(test_root)
                      if os.path.isdir(os.path.join(test_root, d))])
    class_to_idx = {k: v for v, k in enumerate(classes)}

    paths, labels = [], []
    for cla in classes:
        cla_path = os.path.join(test_root, cla)
        for i in sorted(os.listdir(cla_path)):
            if os.path.splitext(i)[-1] in supported:
                paths.append(os.path.join(cla_path, i))
                labels.append(class_to_idx[cla])
    return paths, labels, classes, class_to_idx


def get_test_transform():
    return transforms.Compose([
        transforms.Resize(340),
        transforms.CenterCrop(300),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def test():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    test_images_path, test_images_label, class_names, class_to_idx = read_test_data('data/test')
    num_classes = len(class_names)
    print(f"Test samples: {len(test_images_path)}")
    print(f"Classes: {class_names}")

    test_transform = get_test_transform()
    test_dataset = MyDataSet(test_images_path, test_images_label, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=4)

    model = efficientnetv2_s(num_classes=num_classes, use_lsk=True, use_bifpn=True).to(device)
    state_dict = torch.load('weights/best_model_epoch75_acc0.8291.pth', map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    acc = accuracy_score(all_labels, all_preds)
    precision_macro = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall_macro = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    precision_weighted = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall_weighted = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1_weighted = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

    cm = confusion_matrix(all_labels, all_preds)

    specificity_per_class = []
    for i in range(num_classes):
        tn = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        specificity_per_class.append(spec)

    auc_per_class = []
    for i in range(num_classes):
        try:
            auc = roc_auc_score((all_labels == i).astype(int), all_probs[:, i])
            auc_per_class.append(auc)
        except:
            auc_per_class.append(0.0)

    correct_count = int((all_preds == all_labels).sum())
    total_count = len(all_labels)

    print("\n" + "="*50)
    print("Test Results (BF+LSK)")
    print("="*50)
    print(f"测试集总数:         {total_count}")
    print(f"正确判断数量:       {correct_count}")
    print(f"准确率 Accuracy:    {correct_count}/{total_count} = {acc:.4f} ({acc*100:.2f}%)")
    print(f"Precision (macro):  {precision_macro:.4f}")
    print(f"Recall (macro):     {recall_macro:.4f}")
    print(f"F1-score (macro):   {f1_macro:.4f}")
    print(f"Precision (weighted): {precision_weighted:.4f}")
    print(f"Recall (weighted):    {recall_weighted:.4f}")
    print(f"F1-score (weighted):  {f1_weighted:.4f}")
    print()
    print("Per-class Specificity:")
    for i, name in enumerate(class_names):
        print(f"  {name}: {specificity_per_class[i]:.4f}")
    print()
    print("Per-class AUC:")
    for i, name in enumerate(class_names):
        print(f"  {name}: {auc_per_class[i]:.4f}")
    print()
    print("Confusion Matrix:")
    print(cm)
    print()
    print("Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

    with open('test_results.txt', 'w', encoding='utf-8') as f:
        f.write("="*50 + "\n")
        f.write("Test Results (BF+LSK)\n")
        f.write("="*50 + "\n")
        f.write(f"测试集总数:         {total_count}\n")
        f.write(f"正确判断数量:       {correct_count}\n")
        f.write(f"准确率 Accuracy:    {correct_count}/{total_count} = {acc:.4f} ({acc*100:.2f}%)\n")
        f.write(f"Precision (macro):  {precision_macro:.4f}\n")
        f.write(f"Recall (macro):     {recall_macro:.4f}\n")
        f.write(f"F1-score (macro):   {f1_macro:.4f}\n")
        f.write(f"Precision (weighted): {precision_weighted:.4f}\n")
        f.write(f"Recall (weighted):    {recall_weighted:.4f}\n")
        f.write(f"F1-score (weighted):  {f1_weighted:.4f}\n\n")
        f.write("Per-class Specificity:\n")
        for i, name in enumerate(class_names):
            f.write(f"  {name}: {specificity_per_class[i]:.4f}\n")
        f.write("\nPer-class AUC:\n")
        for i, name in enumerate(class_names):
            f.write(f"  {name}: {auc_per_class[i]:.4f}\n")
        f.write("\nConfusion Matrix:\n")
        f.write(str(cm) + "\n\n")
        f.write("Classification Report:\n")
        f.write(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix (BF+LSK)')
    plt.colorbar()
    tick_marks = np.arange(num_classes)
    plt.xticks(tick_marks, class_names, rotation=45, ha='right')
    plt.yticks(tick_marks, class_names)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
    print(f"\nResults saved to test_results.txt")
    print(f"Confusion matrix saved to confusion_matrix.png")


if __name__ == '__main__':
    test()
