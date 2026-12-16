"""
猫咪网站本地服务器（替代 python -m http.server）

解决两个问题：
1. `http.server` 不认识 .mjs 扩展名，返回 text/plain，
   浏览器拒绝把 text/plain 当作 ES 模块加载（报 "Failed to resolve module specifier"）。
   本服务器补齐 .mjs / .wasm / .task 等 MIME 映射。
2. 启动时自动检查 mediapipe 资源是否完整，缺文件直接给出修复命令，
   避免在浏览器里看到难以理解的报错。

用法：python backend/serve.py [端口]
"""
import os
import sys
import mimetypes
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

# 路径解析：开发模式用 __file__，打包模式用环境变量（由 launcher.py 注入）
# 打包后 __file__ 指向 exe 内部临时目录，必须用 sys._MEIPASS 定位网页资源。
ROOT = os.environ.get("CAT_SITE_WEB_ROOT") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "cat-site")

# 补齐标准库缺失或不准确的 MIME 映射
EXTRA_TYPES = {
    ".mjs": "application/javascript",
    ".js": "application/javascript",
    ".wasm": "application/wasm",
    ".task": "application/octet-stream",
    ".json": "application/json",
    ".webp": "image/webp",
}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    def guess_type(self, path):
        ext = os.path.splitext(path)[1].lower()
        if ext in EXTRA_TYPES:
            return EXTRA_TYPES[ext]
        return super().guess_type(path)

    def end_headers(self):
        # 开发期禁用缓存，改完代码刷新即可生效
        self.send_header("Cache-Control", "no-store, must-revalidate")
        super().end_headers()

    def log_message(self, fmt, *args):
        # 只打印非 200 的请求，保持输出干净
        if not str(args[1]).startswith("2"):
            sys.stderr.write("[%s] %s\n" % (self.log_date_time_string(), fmt % args))


def safe_print(msg):
    """兼容 pythonw.exe（无 stdout）的打印

    若本脚本被 pythonw.exe 启动（无控制台），print 会抛
    OSError: [Errno 22] Invalid argument，导致进程直接退出。
    这里统一容错，保证服务一定能起来。
    """
    try:
        print(msg)
    except Exception:
        pass


def check_assets():
    """启动前检查手势模型资源是否完整"""
    mp = os.path.join(ROOT, "assets", "mediapipe")
    required = [
        ("vision_bundle.js", 136870),
        ("vision_wasm_internal.js", 209826),
        ("vision_wasm_internal.wasm", 9423986),
        ("vision_wasm_nosimd_internal.js", 209735),
        ("vision_wasm_nosimd_internal.wasm", 9294247),
        ("hand_landmarker.task", 7819105),
    ]
    bad = []
    for name, expect in required:
        p = os.path.join(mp, name)
        if not os.path.exists(p):
            bad.append("%s 缺失" % name)
        elif abs(os.path.getsize(p) - expect) > 1024:
            bad.append("%s 不完整 (%d / %d 字节)" % (name, os.path.getsize(p), expect))
    if bad:
        safe_print("=" * 60)
        safe_print("手势模型资源有问题：")
        for b in bad:
            safe_print("  - " + b)
        safe_print("\n修复命令： python backend/fetch_mediapipe.py")
        safe_print("=" * 60)
        return False
    safe_print("手势模型资源完整 ✓")
    return True


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    check_assets()
    safe_print("\n网站地址: http://localhost:%d" % port)
    safe_print("摄像头诊断: http://localhost:%d/camera-test.html" % port)
    safe_print("按 Ctrl+C 停止\n")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
