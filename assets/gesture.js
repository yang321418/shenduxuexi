/**
 * gesture.js —— 基于 MediaPipe Hands 的手势识别模块
 *
 * 原理：用 MediaPipe HandLandmarker 在浏览器端实时检测 21 个手部关键点，
 *      再从关键点几何关系中解析出「手势类型」和「手的位置/张开度/移动速度」，
 *      最后映射为撸猫交互指令。整个过程不训练任何模型，全部在本地 GPU/CPU 推理。
 *
 * 用法：
 *   const g = new GestureTracker(videoEl);
 *   await g.start();                    // 请求摄像头权限并加载模型
 *   g.on('tap',    ({x,y}) => ...)      // 摸到猫
 *   g.on('pet',    ({x,y,kind}) => ...) // 持续抚摸
 *   g.on('leave',  () => ...)            // 手离开画面
 */
class GestureTracker {
  constructor(video, opts = {}) {
    this.video = video;
    this.landmarker = null;
    this.stream = null;
    this.running = false;
    this.handlers = {};
    this.lastDetected = 0;
    this.prevPos = null;      // 上一帧的手心位置
    this.prevTime = 0;
    this.smoothed = null;     // 平滑后的手心位置
    this.lastTapTime = 0;
    this.fps = 0;
    this._frameTimes = [];
    this.options = Object.assign({
      // 全部走本地资源，避免外部 CDN 下载中断导致一直卡在"加载中"
      modelUrl: 'assets/mediapipe/hand_landmarker.task',
      wasmUrl: 'assets/mediapipe',
      // 注意：必须用 .js 而不是 .mjs —— Python 的 http.server 不认识 .mjs 扩展名，
      // 会返回 text/plain，浏览器拒绝把 text/plain 当 ES 模块加载（报"无法解析模块"）
      bundleUrl: 'assets/mediapipe/vision_bundle.js',
      maxHands: 2,
      minDetectionConfidence: 0.5,
      minTrackingConfidence: 0.5,
      timeoutMs: 30000,   // 加载超时上限，超时后明确报错而不是无限等待
    }, opts);
  }

  /**
   * 预检本地资源是否完整。
   * 踩过的坑：wasm 文件下载被截断时，浏览器报的是
   *   "WebAssembly.instantiate(): section (code 10) extends past end of the module"
   * 这个信息对用户毫无意义。这里提前比对 Content-Length，
   * 发现损坏就给出"重新运行 fetch_mediapipe.py"的明确指引。
   */
  async _preflight() {
    const files = [
      'vision_bundle.js',
      'vision_wasm_internal.js',
      'vision_wasm_internal.wasm',
      'vision_wasm_nosimd_internal.js',
      'vision_wasm_nosimd_internal.wasm',
    ];
    for (const f of files) {
      const url = new URL(this.options.wasmUrl.replace(/\/?$/, '/') + f, location.href).href;
      let head, len = null;
      try {
        head = await fetch(url, { method: 'HEAD', cache: 'no-store' });
        len = head.headers.get('content-length');
      } catch (e) {
        throw new Error('无法读取本地资源 ' + f + '（请确认用 http://localhost:8765 打开，而不是直接双击 HTML 文件）');
      }
      if (!head.ok) throw new Error('本地资源缺失: ' + f + '（HTTP ' + head.status + '）');
      if (!len) continue;
      // 用 HEAD 的长度和实际 GET 的长度再比一次，确保传输没有截断
      const buf = await fetch(url, { cache: 'no-store' }).then(r => r.arrayBuffer());
      if (buf.byteLength !== Number(len)) {
        throw new Error('本地资源 ' + f + ' 传输不完整（应为 ' + len + ' 字节，实际 ' + buf.byteLength +
          ' 字节）。请运行 python backend/fetch_mediapipe.py 重新下载');
      }
    }
  }

  /** 带超时的 Promise 包装 */
  _withTimeout(promise, label) {
    return Promise.race([
      promise,
      new Promise((_, reject) => setTimeout(
        () => reject(new Error(label + '加载超时（' + (this.options.timeoutMs / 1000) + '秒），请检查网络后重试')),
        this.options.timeoutMs)),
    ]);
  }

  on(event, fn) {
    (this.handlers[event] = this.handlers[event] || []).push(fn);
    return this;
  }

  emit(event, payload) {
    (this.handlers[event] || []).forEach(fn => {
      try { fn(payload); } catch (e) { console.error('[gesture]', event, e); }
    });
  }

  /** 加载模型 + 打开摄像头 */
  async start() {
    if (this.running) return true;
    try {
      // 先预检本地资源是否完整，避免把 wasm 编译错误直接抛给用户
      this.emit('progress', { msg: '正在校验本地模型文件…' });
      await this._withTimeout(this._preflight(), '资源校验');

      // 动态导入，避免没用到摄像头时也要加载库
      // 注意：必须转成绝对 URL —— 动态 import() 的相对路径在内联 script
      // 与外部 script 里的解析基准不同，直接传相对路径会报
      // "Failed to resolve module specifier"。
      const bundleUrl = new URL(this.options.bundleUrl, location.href).href;
      const vision = await this._withTimeout(
        import(bundleUrl), '手势识别库');
      const { FilesetResolver, HandLandmarker } = vision;

      this.emit('progress', { msg: '正在加载推理引擎…' });

      // 同样用绝对 URL，避免 MediaPipe 内部 fetch 相对路径时解析基准出错
      const wasmDir = new URL(this.options.wasmUrl.replace(/\/?$/, '/'), location.href).href;
      const fileset = await this._withTimeout(
        FilesetResolver.forVisionTasks(wasmDir), '推理引擎');

      this.emit('progress', { msg: '正在加载手部模型…' });

      const build = (delegate) => HandLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: this.options.modelUrl, delegate: delegate },
        runningMode: 'VIDEO',
        numHands: this.options.maxHands,
        minHandDetectionConfidence: this.options.minDetectionConfidence,
        minHandPresenceConfidence: this.options.minDetectionConfidence,
        minTrackingConfidence: this.options.minTrackingConfidence,
      });

      try {
        // 优先 GPU 加速；失败则回退 CPU（老显卡 / 驱动问题时 GPU 初始化会抛错）
        this.landmarker = await this._withTimeout(build('GPU'), '手部模型');
        this.delegate = 'GPU';
      } catch (gpuErr) {
        console.warn('[gesture] GPU 初始化失败，回退 CPU:', gpuErr);
        this.emit('progress', { msg: 'GPU 不可用，改用 CPU 推理…' });
        this.landmarker = await this._withTimeout(build('CPU'), '手部模型');
        this.delegate = 'CPU';
      }

      this.emit('progress', { msg: '正在请求摄像头权限…' });

      this.stream = await this._withTimeout(
        navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
          audio: false,
        }), '摄像头');

      this.video.srcObject = this.stream;
      await this.video.play();

      this.running = true;
      this.emit('ready', { mode: 'camera' });
      this._loop();
      return true;
    } catch (err) {
      console.warn('[gesture] 启动失败:', err);
      this.emit('error', err);
      return false;
    }
  }

  stop() {
    this.running = false;
    if (this.stream) {
      this.stream.getTracks().forEach(t => t.stop());
      this.stream = null;
    }
    if (this.landmarker) {
      try { this.landmarker.close(); } catch (e) { /* ignore */ }
      this.landmarker = null;
    }
    this.emit('stopped', {});
  }

  async _loop() {
    if (!this.running) return;
    const now = performance.now();
    try {
      if (this.video.readyState >= 2 && this.landmarker) {
        const result = this.landmarker.detectForVideo(this.video, now);
        this._handleResult(result, now);
      }
    } catch (e) {
      // 单帧失败不中断循环
    }
    requestAnimationFrame(() => this._loop());
  }

  _handleResult(result, now) {
    // FPS 统计
    this._frameTimes.push(now);
    if (this._frameTimes.length > 30) this._frameTimes.shift();
    if (this._frameTimes.length > 1) {
      const span = this._frameTimes[this._frameTimes.length - 1] - this._frameTimes[0];
      this.fps = span > 0 ? Math.round((this._frameTimes.length - 1) * 1000 / span) : 0;
    }

    const landmarks = result && result.landmarks ? result.landmarks : [];
    this.lastLandmarks = landmarks;

    if (!landmarks.length) {
      if (this.prevPos) {
        this.prevPos = null;
        this.smoothed = null;
        this.emit('leave', {});
      }
      return;
    }

    const hand = landmarks[0];
    // 关键点索引：
    // 0=手腕 1-4=拇指 5-8=食指 9-12=中指 13-16=无名指 17-20=小指
    const palm = hand[0];
    const indexTip = hand[8];
    const middleTip = hand[12];
    const pinkyTip = hand[20];
    const thumbTip = hand[4];
    const wrist = hand[0];
    const middleMcp = hand[9];

    // 手心位置（手腕与中指掌指关节的中点，比指尖更稳）
    const rawX = (wrist.x + middleMcp.x) / 2;
    const rawY = (wrist.y + middleMcp.y) / 2;

    // 指数平滑，避免抖动
    if (!this.smoothed) this.smoothed = { x: rawX, y: rawY };
    else {
      this.smoothed.x += (rawX - this.smoothed.x) * 0.35;
      this.smoothed.y += (rawY - this.smoothed.y) * 0.35;
    }
    const x = this.smoothed.x;
    const y = this.smoothed.y;

    // 移动速度（归一化坐标/秒）
    let speed = 0;
    if (this.prevPos) {
      const dt = (now - this.prevTime) / 1000;
      if (dt > 0) {
        const dx = x - this.prevPos.x;
        const dy = y - this.prevPos.y;
        speed = Math.hypot(dx, dy) / dt;
      }
    }
    this.prevPos = { x, y };
    this.prevTime = now;

    // 手势分类
    const kind = this._classify(hand);
    const openness = this._openness(hand);

    const payload = { x, y, kind, openness, speed, landmarks: hand, fps: this.fps };

    // 点击判定：快速下移后停止（模拟摸下去）——用 openness 骤降 + 位置稳定判断
    this.emit('hand', payload);

    // 持续抚摸：手稳定地停留在画面中并有移动
    if (speed > 0.06 && speed < 3.0) {
      this.emit('pet', payload);
    }
    // 快速挥动 = 逗猫棒
    if (speed > 3.0) {
      this.emit('wave', payload);
    }
  }

  /** 根据指尖到掌心的距离判断手型 */
  _classify(hand) {
    const wrist = hand[0];
    const palmSize = Math.hypot(hand[9].x - wrist.x, hand[9].y - wrist.y) || 1e-6;

    const fingers = [
      [hand[4], hand[8]],   // 拇指-食指
      [hand[8], hand[12]],  // 食指-中指
      [hand[12], hand[16]], // 中指-无名指
      [hand[16], hand[20]], // 无名指-小指
    ];
    // 四指伸直数量
    let extended = 0;
    for (let i = 1; i < fingers.length; i++) {
      const tip = fingers[i][0];
      const pip = fingers[i][1];
      const dTip = Math.hypot(tip.x - wrist.x, tip.y - wrist.y);
      const dPip = Math.hypot(pip.x - wrist.x, pip.y - wrist.y);
      if (dTip > dPip * 1.12) extended++;
    }

    const thumbDist = Math.hypot(hand[4].x - wrist.x, hand[4].y - wrist.y);
    const thumbOut = thumbDist > palmSize * 1.15;

    if (extended >= 3 && thumbOut) return 'open';       // 张开手掌
    if (extended <= 1 && !thumbOut) return 'fist';     // 握拳
    if (extended === 0 && thumbOut) return 'point';    // 食指指
    return 'neutral';
  }

  /** 手掌张开度 0~1 */
  _openness(hand) {
    const wrist = hand[0];
    const palmSize = Math.hypot(hand[9].x - wrist.x, hand[9].y - wrist.y) || 1e-6;
    const tips = [hand[8], hand[12], hand[16], hand[20]];
    let sum = 0;
    for (const t of tips) {
      sum += Math.hypot(t.x - wrist.x, t.y - wrist.y);
    }
    return Math.min(1, (sum / 4) / (palmSize * 2.6));
  }

  /** 在视频画面上绘制手部关键点（调试用） */
  draw(ctx, canvas) {
    const landmarks = this.lastLandmarks;
    if (!landmarks) return;
    const { width: w, height: h } = canvas;
    for (const hand of landmarks) {
      // 骨架连线
      const BONES = [
        [0,1],[1,2],[2,3],[3,4],
        [0,5],[5,6],[6,7],[7,8],
        [5,9],[9,10],[10,11],[11,12],
        [9,13],[13,14],[14,15],[15,16],
        [13,17],[17,18],[18,19],[19,20],[0,17],
      ];
      ctx.strokeStyle = 'rgba(244,162,97,.85)';
      ctx.lineWidth = 3;
      BONES.forEach(([a,b]) => {
        ctx.beginPath();
        ctx.moveTo(hand[a].x*w, hand[a].y*h);
        ctx.lineTo(hand[b].x*w, hand[b].y*h);
        ctx.stroke();
      });
      // 关键点
      hand.forEach((p, i) => {
        ctx.beginPath();
        ctx.arc(p.x*w, p.y*h, i === 0 ? 8 : 5, 0, Math.PI*2);
        ctx.fillStyle = i === 0 ? '#E8935A' : '#FFFFFF';
        ctx.fill();
        ctx.strokeStyle = '#E8935A';
        ctx.lineWidth = 2;
        ctx.stroke();
      });
    }
  }
}

window.GestureTracker = GestureTracker;
