"""
猫咪个体识别 - Flask 推理服务
用法：先训练出 model.pth，再运行  python backend/app.py
接口：POST /predict  上传字段名为 image 的图片文件
返回：{"cat": "伞伞", "confidence": 0.93, "ok": true}
     置信度低于阈值时返回 {"cat": null, "known": false, "message": "..."}
"""
import io
import json
import os
import torch
import torch.nn as nn
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from PIL import Image
from torchvision import transforms, models

def safe_print(msg):
    """兼容 pythonw.exe（无 stdout）的打印

    若被 pythonw.exe 启动，print 会抛 OSError 导致进程退出。
    """
    try:
        print(msg)
    except Exception:
        pass


# 路径解析：开发模式用 __file__，打包模式用环境变量（由 launcher.py 注入）
# 打包后 __file__ 指向 exe 内部临时目录，资源要靠 sys._MEIPASS 定位，
# 所以优先读环境变量，缺失时回退到开发模式的相对路径。
HERE = os.environ.get("CAT_SITE_ROOT") or os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.environ.get("CAT_SITE_DATASET") or os.path.join(os.path.dirname(HERE), "dataset")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
MODEL_PATH = os.path.join(HERE, "model.pth")
CLASSES_PATH = os.path.join(HERE, "classes.txt")
CATS_JSON = os.path.join(HERE, "cats.json")

# 置信度阈值：低于这个值就认为"不是内大的猫"
CONFIDENCE_THRESHOLD = 0.75

# 负样本类别：模型 v2 训练时把这些当作独立类别，
# 预测落到这些类别上就说明「这不是我们的猫」，直接拒识。
# v1 没有这一层，靠 softmax 置信度拒识完全失效——
# 纯灰图会被识别成「伞伞」且置信度 0.998。
NEGATIVE_CLASSES = {"其他猫", "狗", "风景照"}

# 负样本类别对应的用户提示
NEGATIVE_MESSAGES = {
    "其他猫": "这只猫不在我们的名册里，可能是新朋友，或者不是内大的猫咪哦",
    "狗": "这看起来不是猫哦～我们的名册里只有猫咪",
    "风景照": "没看到猫咪，这张图里没有我们的猫",
}

app = Flask(__name__)
CORS(app)   # 允许前端本地页面跨域调用

# ---------- 加载模型 ----------
if not os.path.exists(MODEL_PATH):
    raise SystemExit(f"找不到 {MODEL_PATH}，请先运行 python backend/train.py")

checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
classes = checkpoint["classes"]
if os.path.exists(CLASSES_PATH):
    with open(CLASSES_PATH, encoding="utf-8") as f:
        classes = [line.strip() for line in f if line.strip()]

# ---------- 加载猫咪档案（名字、亲人程度、出没地点等） ----------
CAT_PROFILES = {}
if os.path.exists(CATS_JSON):
    with open(CATS_JSON, encoding="utf-8") as f:
        CAT_PROFILES = json.load(f)
else:
    safe_print("提示：未找到 cats.json，将只返回猫名，不含档案信息")

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# 预处理必须和训练时一致，否则识别结果会乱
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


@app.route("/")
def index():
    """根路径：直接引导到网页，并展示服务状态"""
    cats_html = "".join(f'<span class="tag">{c}</span>' for c in classes)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>内大猫协 · 识别服务</title>
<style>
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  body {{ font-family:"Noto Sans SC","Microsoft YaHei",sans-serif;
         background:#FFF8EE; color:#5C4033; min-height:100vh;
         display:flex; align-items:center; justify-content:center; padding:24px; }}
  .card {{ background:#fff; border-radius:28px; padding:48px; max-width:560px; width:100%;
          box-shadow:0 20px 60px rgba(92,64,51,.12); }}
  .badge {{ display:inline-block; background:#FBE9D7; color:#B0703E;
           padding:6px 16px; border-radius:16px; font-size:13px; font-weight:600; margin-bottom:18px; }}
  h1 {{ font-size:28px; margin-bottom:12px; }}
  p {{ color:#8A7363; font-size:15px; line-height:1.8; margin-bottom:20px; }}
  .tags {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:28px; }}
  .tag {{ background:#FBE9D7; color:#B0703E; padding:6px 14px; border-radius:14px; font-size:14px; }}
  .btn {{ display:inline-block; background:#F4A261; color:#fff; padding:14px 28px;
         border-radius:28px; font-weight:700; text-decoration:none; font-size:16px; }}
  .btn:hover {{ background:#E8935A; }}
  .hint {{ font-size:13px; color:#A08D7C; margin-top:24px;
          padding-top:20px; border-top:1px solid rgba(92,64,51,.08); }}
  code {{ background:#FFF3E4; padding:2px 8px; border-radius:6px; color:#B0703E;
         font-family:Consolas,monospace; font-size:13px; }}
</style>
</head>
<body>
  <div class="card">
    <span class="badge">● 服务运行中</span>
    <h1>内大猫协 · 猫咪识别服务</h1>
    <p>模型已加载，当前可识别 <strong>{len(classes)}</strong> 只校园猫：</p>
    <div class="tags">{cats_html}</div>
    <a class="btn" href="http://localhost:8765/index.html">打开撸猫网页 →</a>
    <div class="hint">
      网页地址 <code>http://localhost:8765</code><br>
      健康检查 <code>GET /health</code> · 识别接口 <code>POST /predict</code>
    </div>
  </div>
</body>
</html>"""


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"ok": True, "classes": classes, "count": len(classes)})


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"ok": False, "error": "缺少 image 字段"}), 400

    file = request.files["image"]
    if not file.filename:
        return jsonify({"ok": False, "error": "空文件"}), 400

    try:
        img = Image.open(io.BytesIO(file.read())).convert("RGB")
    except Exception as e:
        return jsonify({"ok": False, "error": f"图片无法解析: {e}"}), 400

    x = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        out = model(x)
        probs = torch.softmax(out, dim=1)
        conf, idx = probs.max(dim=1)

    confidence = round(conf.item(), 3)
    top_idx = idx.item()
    top_cat = classes[top_idx]

    # 判定 1：预测落在负样本类别上 → 明确"不是我们的猫"
    if top_cat in NEGATIVE_CLASSES:
        # 同时给出最像的已知猫，方便前端显示"猜是 XX 但不确定"
        known_probs = [(probs[0][i].item(), classes[i])
                       for i in range(len(classes)) if classes[i] not in NEGATIVE_CLASSES]
        best_known = max(known_probs) if known_probs else (0.0, None)
        return jsonify({
            "ok": True,
            "known": False,
            "cat": None,
            "confidence": confidence,
            "guess": best_known[1],
            "guess_confidence": round(best_known[0], 3),
            "reject_reason": top_cat,
            "message": NEGATIVE_MESSAGES.get(top_cat, "这只猫不在我们的名册里"),
        })

    # 判定 2：置信度太低 → 大概率不是这几只猫之一
    if confidence < CONFIDENCE_THRESHOLD:
        return jsonify({
            "ok": True,
            "known": False,
            "cat": None,
            "confidence": confidence,
            "guess": top_cat,
            "guess_confidence": confidence,
            "reject_reason": "low_confidence",
            "message": "这只猫不在我们的名册里，可能是新朋友，或者不是内大的猫咪哦",
        })

    # 命中的猫 + 它的档案信息
    profile = CAT_PROFILES.get(top_cat, {})
    return jsonify({
        "ok": True,
        "known": True,
        "cat": top_cat,
        "confidence": confidence,
        "profile": {
            "friendly": profile.get("friendly", ""),
            "spots": profile.get("spots", []),
            "likes": profile.get("likes", ""),
            "intro": profile.get("intro", ""),
        },
    })


def find_photo(cat_name):
    """在 dataset/<猫名>/ 里挑一张照片当头像
    优先用 cats.json 里指定的 photo 文件名，否则按文件名排序取第一张"""
    profile = CAT_PROFILES.get(cat_name, {})
    folder = os.path.join(DATASET_DIR, cat_name)
    if not os.path.isdir(folder):
        return None

    # 1. 优先用档案里指定的照片
    specified = profile.get("photo")
    if specified:
        path = os.path.join(folder, specified)
        if os.path.isfile(path):
            return path

    # 2. 否则取文件夹里第一张能识别的图片
    for fname in sorted(os.listdir(folder)):
        if os.path.splitext(fname)[1].lower() in IMAGE_EXTS:
            path = os.path.join(folder, fname)
            if os.path.isfile(path):
                return path
    return None


@app.route("/photo/<cat_name>")
def photo(cat_name):
    """提供猫咪照片给网页展示，直接复用 dataset/ 里的训练数据"""
    path = find_photo(cat_name)
    if not path:
        return jsonify({"ok": False, "error": f"没有找到 {cat_name} 的照片"}), 404
    return send_file(path)


@app.route("/cats", methods=["GET"])
def list_cats():
    """返回全部猫咪档案，供前端渲染猫咪图鉴

    只返回「已知猫」，负样本类别（其他猫/狗/风景照）不展示。
    负样本只是训练时用来教会模型拒识的素材，不是校内猫，不该出现在图鉴里。
    """
    items = []
    for name in classes:
        if name in NEGATIVE_CLASSES:
            continue                      # 负样本不进档案区
        p = CAT_PROFILES.get(name, {})
        has_photo = find_photo(name) is not None
        items.append({
            "cat": name,
            "friendly": p.get("friendly", ""),
            "spots": p.get("spots", []),
            "likes": p.get("likes", ""),
            "intro": p.get("intro", ""),
            "hasPhoto": has_photo,
            "photoUrl": f"http://localhost:5000/photo/{name}" if has_photo else "",
        })
    return jsonify({"ok": True, "cats": items})


if __name__ == "__main__":
    # 只有直接运行本文件时才启动服务。
    # 打包模式下 launcher.py 会 import 本模块并在子线程里调 app.run()，
    # 所以这里不会执行。
    safe_print(f"模型已加载，可识别 {len(classes)} 只猫: {classes}")
    safe_print(f"置信度阈值: {CONFIDENCE_THRESHOLD}")
    safe_print("服务地址: http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)
