"""
猫咪个体识别 - 训练脚本
用法：把照片按猫名分文件夹放进 dataset/，然后运行  python backend/train.py
产出：
  backend/model.pth      模型权重
  backend/classes.txt    类别名顺序
  backend/history.json   训练历史（loss / val_acc / train_acc），用于画训练曲线
"""
import csv
import json
import os
import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

DATA_DIR = "dataset"
MODEL_PATH = "backend/model.pth"
CLASSES_PATH = "backend/classes.txt"
HISTORY_PATH = "backend/history.json"
HISTORY_CSV = "backend/history.csv"

EPOCHS = 40
BATCH_SIZE = 16
LR = 5e-4                # 比 v1 的 1e-3 低：样本少时小步长更稳，过拟合更慢
IMG_SIZE = 224
VAL_RATIO = 0.2
UNFREEZE_LAYER4 = True    # 解冻最后一层卷积：细粒度识别（认出具体哪只猫）必须训到这一层
SEED = 42
PATIENCE = 10             # 早停：验证集连续 10 轮无提升就停
MIN_EPOCHS = 12           # 至少训够这么多轮，避免过早停

# 负样本类别：这些文件夹里的图不属于任何一只在校猫，
# 训练时作为独立类别参与，让模型学会「这不是我们的猫」而不是硬猜。
NEGATIVE_CLASSES = ["其他猫", "狗", "风景照"]


def make_trans(train: bool):
    """训练和验证用不同的预处理：训练时做数据增强

    v2 加强了增强强度。v1 用 138 张图训 30 轮，训练集置信度高达 0.995，
    是典型的过拟合——模型把训练图「背下来」了，导致纯色图也被识别成猫。
    这里加入 RandomResizedCrop / RandomAffine / RandomErasing，
    强迫模型学习「猫的花纹特征」而不是「记住这几张图的像素」。
    """
    base = [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ]
    if train:
        aug = [
            # 随机裁剪缩放：让模型适应不同构图和远近
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.65, 1.0), ratio=(0.75, 1.33)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(degrees=20, translate=(0.08, 0.08), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.06),
            transforms.RandomGrayscale(p=0.08),
        ]
        return transforms.Compose(aug + base[1:])
    return transforms.Compose(base)


def build_model(n_classes, device):
    """ResNet18 + ImageNet 预训练权重，替换分类头，按配置解冻层"""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for p in model.parameters():
        p.requires_grad = False              # 冻结底层，保留通用视觉特征
    if UNFREEZE_LAYER4:
        for p in model.layer4.parameters():
            p.requires_grad = True
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    model.fc.to(device)
    return model.to(device)


def evaluate(model, loader, device):
    """返回 (准确率, 平均损失, 预测列表, 真实标签列表, 置信度列表)"""
    criterion = nn.CrossEntropyLoss()
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    preds_all, labels_all, confs_all = [], [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            loss = criterion(logits, labels)
            probs = torch.softmax(logits, dim=1)
            conf, idx = probs.max(dim=1)
            correct += (idx == labels).sum().item()
            total += labels.size(0)
            loss_sum += loss.item() * imgs.size(0)
            preds_all += idx.tolist()
            labels_all += labels.tolist()
            confs_all += conf.tolist()
    acc = correct / total if total else 0.0
    avg_loss = loss_sum / total if total else 0.0
    return acc, avg_loss, preds_all, labels_all, confs_all


def main():
    if not os.path.isdir(DATA_DIR):
        raise SystemExit(f"找不到数据目录 {DATA_DIR}，请先按猫名建文件夹放照片")

    # 两个独立实例，各自用不同 transform；用同一组索引保证划分一致
    full_train = datasets.ImageFolder(DATA_DIR, transform=make_trans(True))
    full_val = datasets.ImageFolder(DATA_DIR, transform=make_trans(False))
    classes = full_train.classes          # 类别顺序 = 文件夹名的字母/中文排序
    print(f"识别类别({len(classes)}): {classes}")

    # 标出哪些是负样本类（不参与「已知猫」判定）
    neg_idx = [i for i, c in enumerate(classes) if c in NEGATIVE_CLASSES]
    known_idx = [i for i, c in enumerate(classes) if c not in NEGATIVE_CLASSES]
    print(f"  已知猫 {len(known_idx)} 类: {[classes[i] for i in known_idx]}")
    print(f"  负样本 {len(neg_idx)} 类: {[classes[i] for i in neg_idx]}")

    n = len(full_train)
    if n < 2:
        raise SystemExit("数据太少，至少需要 2 张图")

    # 按类别分层划分：保证每个类别在训练/验证集里比例一致。
    # v1 是全局随机 shuffle，小类别可能整批落进验证集，评估结果失真。
    random.seed(SEED)
    train_idx, val_idx = [], []
    targets = full_train.targets
    for cls in range(len(classes)):
        cls_idx = [i for i, t in enumerate(targets) if t == cls]
        random.shuffle(cls_idx)
        n_val_cls = max(1, int(len(cls_idx) * VAL_RATIO)) if len(cls_idx) >= 5 else 0
        val_idx += cls_idx[:n_val_cls]
        train_idx += cls_idx[n_val_cls:]

    train_set = Subset(full_train, train_idx)
    val_set = Subset(full_val, val_idx)
    print(f"训练集 {len(train_set)} 张 / 验证集 {len(val_set)} 张")

    # 类别权重：负样本总数比已知猫少，加权避免模型偏向多数类
    counts = [0] * len(classes)
    for i in train_idx:
        counts[targets[i]] += 1
    total = sum(counts)
    weights = [total / (len(classes) * max(c, 1)) for c in counts]
    # 负样本类权重再放大 1.5 倍：拒识错一个的代价远大于认错一只猫
    for i in neg_idx:
        weights[i] *= 1.5
    class_weights = torch.tensor(weights, dtype=torch.float32)
    print("  类别权重: " + ", ".join(f"{classes[i]}={weights[i]:.2f}" for i in range(len(classes))))

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    model = build_model(len(classes), device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4)

    history = []          # 每轮的完整记录，用于画曲线
    best_acc = 0.0
    best_epoch = 0
    no_improve = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
        train_loss = running_loss / len(train_set)

        val_acc, val_loss, _, _, _ = evaluate(model, val_loader, device)
        # 训练集准确率（用增强后的数据估算，会有噪声，只用于看趋势）
        train_acc, _, _, _, _ = evaluate(model, train_loader, device)
        scheduler.step(val_acc)
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:02d}/{EPOCHS}  train_loss={train_loss:.4f}  "
              f"train_acc={train_acc:.3f}  val_loss={val_loss:.4f}  val_acc={val_acc:.3f}  lr={lr_now:.2e}")

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
        })

        if val_acc > best_acc:                    # 只保存验证集表现最好的一版
            best_acc = val_acc
            best_epoch = epoch
            no_improve = 0
            torch.save({"model_state_dict": model.state_dict(), "classes": classes}, MODEL_PATH)
        else:
            no_improve += 1
            if epoch >= MIN_EPOCHS and no_improve >= PATIENCE:
                print(f"\n早停：验证准确率连续 {PATIENCE} 轮未提升（最佳在第 {best_epoch} 轮）")
                break

    with open(CLASSES_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(classes))

    # 保存训练历史，供画训练曲线
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "classes": classes,
            "negative_classes": NEGATIVE_CLASSES,
            "best_acc": round(best_acc, 4),
            "best_epoch": best_epoch,
            "config": {
                "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LR,
                "val_ratio": VAL_RATIO, "unfreeze_layer4": UNFREEZE_LAYER4,
                "seed": SEED, "n_train": len(train_set), "n_val": len(val_set),
                "patience": PATIENCE, "min_epochs": MIN_EPOCHS,
                "class_weights": [round(w, 3) for w in weights],
                "early_stopped": len(history) < EPOCHS,
            },
            "history": history,
        }, f, ensure_ascii=False, indent=2)

    with open(HISTORY_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        for h in history:
            w.writerow([h["epoch"], h["train_loss"], h["train_acc"], h["val_loss"], h["val_acc"]])

    print(f"\n训练完成，最佳验证准确率 {best_acc:.3f}（第 {best_epoch} 轮）")
    print(f"权重已保存: {MODEL_PATH}")
    print(f"训练历史已保存: {HISTORY_PATH} / {HISTORY_CSV}")
    print("画曲线: python backend/plot_curve.py")


if __name__ == "__main__":
    main()
