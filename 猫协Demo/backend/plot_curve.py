"""
画训练曲线（loss + accuracy），输出 backend/training_curves.png
用法：先跑 train.py，再运行  python backend/plot_curve.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")          # 无图形界面环境
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
HISTORY = os.path.join(HERE, "history.json")
OUT_PNG = os.path.join(HERE, "training_curves.png")


def pick_cn_font():
    """挑一个支持中文的字体，避免图上出现方框"""
    candidates = ["Microsoft YaHei", "SimHei", "Noto Sans SC", "PingFang SC"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    return None


def main():
    if not os.path.exists(HISTORY):
        raise SystemExit("找不到 history.json，请先运行 python backend/train.py")

    with open(HISTORY, encoding="utf-8") as f:
        data = json.load(f)

    hist = data["history"]
    epochs = [h["epoch"] for h in hist]
    cfg = data.get("config", {})
    classes = data.get("classes", [])

    cn = pick_cn_font()
    if cn:
        plt.rcParams["font.sans-serif"] = [cn]
    plt.rcParams["axes.unicode_minus"] = False

    CREAM = "#FFF8EE"
    ORANGE = "#F4A261"
    ORANGE_D = "#E8935A"
    BROWN = "#5C4033"
    MINT = "#5DCAA5"
    GRID = "#E8DCC8"

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), facecolor=CREAM)
    fig.suptitle(
        f"猫咪个体识别 · 训练曲线    "
        f"({len(classes)} 类: {'、'.join(classes)})    "
        f"{cfg.get('n_train', '?')} 训练 / {cfg.get('n_val', '?')} 验证"
        f"    最佳 val_acc = {data.get('best_acc', 0):.3f}",
        fontsize=14, color=BROWN, fontweight="bold", y=1.03)

    for ax in axes:
        ax.set_facecolor("#FFFDF9")
        ax.grid(True, color=GRID, linewidth=0.8, alpha=0.9)
        ax.set_axisbelow(True)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        for s in ["left", "bottom"]:
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors="#8A7363", labelsize=10)

    # 1. 损失曲线
    ax = axes[0]
    ax.plot(epochs, [h["train_loss"] for h in hist], marker="o", markersize=4,
            color=ORANGE, linewidth=2, label="训练损失")
    ax.plot(epochs, [h["val_loss"] for h in hist], marker="s", markersize=4,
            color=ORANGE_D, linewidth=2, label="验证损失")
    ax.set_title("损失曲线 Loss", fontsize=13, color=BROWN, pad=10)
    ax.set_xlabel("训练轮次 Epoch", fontsize=11, color="#8A7363")
    ax.set_ylabel("损失", fontsize=11, color="#8A7363")
    ax.legend(frameon=False, fontsize=10, labelcolor=BROWN)

    # 2. 准确率曲线
    ax = axes[1]
    ax.plot(epochs, [h["train_acc"] for h in hist], marker="o", markersize=4,
            color=ORANGE, linewidth=2, label="训练准确率")
    ax.plot(epochs, [h["val_acc"] for h in hist], marker="s", markersize=4,
            color=MINT, linewidth=2, label="验证准确率")
    ax.axhline(1 / max(len(classes), 1), color="#C4B5A5",
               linestyle="--", linewidth=1.2, label="随机猜测基线")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("准确率曲线 Accuracy", fontsize=13, color=BROWN, pad=10)
    ax.set_xlabel("训练轮次 Epoch", fontsize=11, color="#8A7363")
    ax.set_ylabel("准确率", fontsize=11, color="#8A7363")
    ax.legend(frameon=False, fontsize=10, labelcolor=BROWN)

    # 3. 训练/验证准确率差值（过拟合观察）
    ax = axes[2]
    gap = [h["train_acc"] - h["val_acc"] for h in hist]
    colors = [ORANGE_D if g > 0.15 else MINT for g in gap]
    ax.bar(epochs, gap, color=colors, width=0.7)
    ax.axhline(0.15, color="#C4B5A5", linestyle="--", linewidth=1.2,
               label="过拟合警戒线 0.15")
    ax.set_title("泛化差距 train_acc − val_acc", fontsize=13, color=BROWN, pad=10)
    ax.set_xlabel("训练轮次 Epoch", fontsize=11, color="#8A7363")
    ax.set_ylabel("差距", fontsize=11, color="#8A7363")
    ax.legend(frameon=False, fontsize=10, labelcolor=BROWN)

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=160, facecolor=CREAM, bbox_inches="tight")
    print(f"训练曲线已保存: {OUT_PNG}")


if __name__ == "__main__":
    main()
