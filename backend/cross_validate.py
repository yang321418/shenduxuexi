"""
K 折交叉验证 —— 证明模型效果不是靠运气
用法：python backend/cross_validate.py
输出：backend/cv_result.json（每折准确率 + 均值±标准差 + 逐类指标汇总）

为什么要做：
  单次划分只用一个验证集（27 张），1 张样本 = 3.7% 准确率，数字非常脆弱。
  K 折交叉验证让每张图都当过一次验证集，结果是"均值 ± 标准差"，更可信。
"""
import gc
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

from train import (DATA_DIR, EPOCHS, BATCH_SIZE, LR, IMG_SIZE, UNFREEZE_LAYER4,
                   PATIENCE, MIN_EPOCHS, NEGATIVE_CLASSES,
                   build_model, evaluate, make_trans)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(HERE, "cv_result.json")
K = 5                      # 折数
CONFIDENCE_THRESHOLD = 0.75


def stratified_folds(targets, k, seed=42):
    """分层 K 折：每折的类别比例尽量一致，避免某折全是某类"""
    rng = random.Random(seed)
    by_class = {}
    for idx, t in enumerate(targets):
        by_class.setdefault(t, []).append(idx)

    folds = [[] for _ in range(k)]
    for cls, idxs in by_class.items():
        idxs = idxs[:]
        rng.shuffle(idxs)
        for i, idx in enumerate(idxs):
            folds[i % k].append(idx)
    return folds


def main():
    if not os.path.isdir(DATA_DIR):
        raise SystemExit(f"找不到数据目录 {DATA_DIR}")

    full_train = datasets.ImageFolder(DATA_DIR, transform=make_trans(True))
    full_val = datasets.ImageFolder(DATA_DIR, transform=make_trans(False))
    classes = full_train.classes
    targets = [full_train.samples[i][1] for i in range(len(full_train))]
    n = len(full_train)

    print(f"类别: {classes}")
    print(f"样本总数: {n} | K = {K} 折交叉验证")
    print(f"配置: epochs={EPOCHS} lr={LR} batch={BATCH_SIZE} "
          f"unfreeze_layer4={UNFREEZE_LAYER4}\n")

    folds = stratified_folds(targets, K)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}\n")

    fold_accs = []
    all_confusions = np.zeros((len(classes), len(classes)), dtype=int)
    fold_details = []

    for k in range(K):
        val_idx = folds[k]
        train_idx = [i for j, f in enumerate(folds) if j != k for i in f]

        random.seed(42 + k)
        torch.manual_seed(42 + k)
        gc.collect()                      # 释放上一折的模型，避免内存累积

        train_set = Subset(full_train, train_idx)
        val_set = Subset(full_val, val_idx)
        train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        model = build_model(len(classes), device)

        # 类别权重：与 train.py 保持一致，负样本类加权 1.5 倍
        counts = [0] * len(classes)
        for i in train_idx:
            counts[targets[i]] += 1
        total = sum(counts)
        cw = [total / (len(classes) * max(c, 1)) for c in counts]
        for i, c in enumerate(classes):
            if c in NEGATIVE_CLASSES:
                cw[i] *= 1.5
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(cw, dtype=torch.float32).to(device))

        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(params, lr=LR, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=4)

        best_acc = 0.0
        best_state = None
        best_epoch = 0
        no_improve = 0
        for epoch in range(1, EPOCHS + 1):
            model.train()
            for imgs, labels in train_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                optimizer.zero_grad()
                loss = criterion(model(imgs), labels)
                loss.backward()
                optimizer.step()
            acc, _, _, _, _ = evaluate(model, val_loader, device)
            scheduler.step(acc)
            if acc > best_acc:
                best_acc = acc
                best_epoch = epoch
                no_improve = 0
                best_state = {k2: v.clone() for k2, v in model.state_dict().items()}
            else:
                no_improve += 1
                if epoch >= MIN_EPOCHS and no_improve >= PATIENCE:
                    break          # 早停，与 train.py 一致

        # 用最佳权重重新评估，拿到混淆矩阵和置信度
        model.load_state_dict(best_state)
        acc, _, preds, labels_true, confs = evaluate(model, val_loader, device)
        for t, p in zip(labels_true, preds):
            all_confusions[t][p] += 1

        # 拒识机制在这一折的表现（与 app.py 的判定逻辑一致）
        #   判定 1：预测落在负样本类 → 拒识
        #   判定 2：置信度 < 阈值 → 拒识
        neg_ids = {i for i, c in enumerate(classes) if c in NEGATIVE_CLASSES}
        kept = [(t, p) for t, p, c in zip(labels_true, preds, confs)
                if c >= CONFIDENCE_THRESHOLD and p not in neg_ids]
        kept_acc = sum(1 for t, p in kept if t == p) / len(kept) if kept else 0.0

        # 负样本拒识率：真值是负样本、且被正确判成任意负样本类的比例
        neg_true = [(t, p) for t, p in zip(labels_true, preds) if t in neg_ids]
        neg_rejected = sum(1 for t, p in neg_true if p in neg_ids)
        neg_reject_rate = neg_rejected / len(neg_true) if neg_true else 0.0

        fold_accs.append(acc)
        fold_details.append({
            "fold": k + 1,
            "n_val": len(val_idx),
            "acc": round(acc, 4),
            "best_epoch": best_epoch,
            "kept": len(kept),
            "kept_acc": round(kept_acc, 4),
            "neg_reject_rate": round(neg_reject_rate, 4),
        })
        print(f"折 {k+1}/{K}: 验证集 {len(val_idx):>2} 张 | 准确率 {acc:.3f} | "
              f"拒识保留 {len(kept):>2} 张 (正确率 {kept_acc:.3f}) | "
              f"负样本拒识率 {neg_reject_rate:.3f} | 最佳轮次 {best_epoch}")

    accs = np.array(fold_accs)
    mean_acc = float(accs.mean())
    std_acc = float(accs.std())

    # 汇总混淆矩阵的逐类指标
    per_class = {}
    for i, c in enumerate(classes):
        tp = int(all_confusions[i][i])
        support = int(all_confusions[i].sum())
        pred_cnt = int(all_confusions[:, i].sum())
        prec = tp / pred_cnt if pred_cnt else 0.0
        rec = tp / support if support else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class[c] = {
            "support": support, "tp": tp,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
        }

    total_correct = int(np.trace(all_confusions))
    total = int(all_confusions.sum())

    print("\n" + "=" * 56)
    print(f"K={K} 折交叉验证结果")
    print("=" * 56)
    print(f"各折准确率: {', '.join(f'{a:.3f}' for a in fold_accs)}")
    print(f"均值 ± 标准差: {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"最差折: {accs.min():.3f} | 最好折: {accs.max():.3f}")
    print(f"随机猜测基线: {1/len(classes):.3f}")
    print(f"\n汇总混淆矩阵（行=真实，列=预测，共 {total} 张）")
    print(" " * 12 + "".join(f"{c:>8}" for c in classes))
    for i, c in enumerate(classes):
        print(f"{c:>10} " + "".join(f"{v:>8}" for v in all_confusions[i]))
    print(f"\n整体准确率: {total_correct}/{total} = {total_correct/total:.4f}")
    print("\n逐类指标（基于全部折汇总）:")
    for c, m in per_class.items():
        print(f"  {c:<8} 精确率={m['precision']:.3f} 召回率={m['recall']:.3f} "
              f"F1={m['f1']:.3f} (样本{m['support']})")

    result = {
        "k": K,
        "classes": classes,
        "fold_accuracies": [round(a, 4) for a in fold_accs],
        "mean_acc": round(mean_acc, 4),
        "std_acc": round(std_acc, 4),
        "min_acc": round(float(accs.min()), 4),
        "max_acc": round(float(accs.max()), 4),
        "baseline": round(1 / len(classes), 4),
        "overall_acc": round(total_correct / total, 4),
        "total_samples": total,
        "confusion_matrix": all_confusions.tolist(),
        "per_class": per_class,
        "folds": fold_details,
        "config": {
            "epochs": EPOCHS, "lr": LR, "batch_size": BATCH_SIZE,
            "unfreeze_layer4": UNFREEZE_LAYER4, "n_samples": n,
        },
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {OUT_JSON}")


if __name__ == "__main__":
    main()
