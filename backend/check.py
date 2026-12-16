"""
训练前自检：确认依赖、数据、模型状态，告诉你下一步该做什么
用法：python backend/check.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = os.path.join(ROOT, "dataset")
MODEL = os.path.join(ROOT, "backend", "model.pth")

print("=" * 50)
print("内大猫协 · 在线撸猫  环境自检")
print("=" * 50)

# 1. 依赖检查
missing = []
for pkg in ["torch", "torchvision", "flask", "flask_cors", "PIL"]:
    try:
        __import__(pkg)
        print(f"  [OK] {pkg}")
    except ImportError:
        print(f"  [缺失] {pkg}")
        missing.append(pkg)

if missing:
    print("\n>> 缺少依赖，先运行： pip install -r requirements.txt")
else:
    print("\n>> 依赖齐全")

# 2. 数据检查
print("-" * 50)
if os.path.isdir(DATASET):
    cats = [d for d in os.listdir(DATASET)
            if os.path.isdir(os.path.join(DATASET, d))]
    if cats:
        print(f"  发现 {len(cats)} 个类别：{cats}")
        for cat in cats:
            folder = os.path.join(DATASET, cat)
            n = len([f for f in os.listdir(folder)
                     if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp'))])
            flag = "OK" if n >= 20 else "偏少"
            print(f"    {cat}: {n} 张  [{flag}]")
        if any(len([f for f in os.listdir(os.path.join(DATASET, c))
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp'))]) < 20 for c in cats):
            print("  >> 有类别照片不足 20 张，建议补拍")
    else:
        print("  dataset/ 是空的，请按猫名建文件夹放照片")
else:
    print("  找不到 dataset/ 目录")

# 3. 模型检查
print("-" * 50)
if os.path.exists(MODEL):
    size = os.path.getsize(MODEL) / 1024 / 1024
    print(f"  [OK] 模型已训练：model.pth ({size:.1f} MB)")
    print("  >> 可以启动服务： python backend/app.py")
else:
    print("  [未训练] 找不到 backend/model.pth")
    print("  >> 数据准备好后运行： python backend/train.py")

print("=" * 50)
