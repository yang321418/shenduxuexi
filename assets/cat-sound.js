/**
 * cat-sound.js —— 撸猫音效（Web Audio API 实时合成，零素材依赖）
 *
 * 所有声音都是用振荡器和噪声实时合成的，不需要下载 mp3：
 *   purr  呼噜声 —— 低频锯齿波 + LFO 颤音，像猫的咕噜咕噜
 *   meow  喵一声 —— 频率先升后降的正弦波，带颤音
 *   happy 开心音 —— 快速上滑的三角波
 *   sparkle 闪光音 —— 高频泛音琶音
 *   wave  逗猫棒 —— 短促的跳跃音
 */
class CatSound {
  constructor() {
    this.ctx = null;
    this.master = null;
    this.enabled = true;
  }

  /** 必须在用户手势里初始化（浏览器自动播放策略要求） */
  ensure() {
    if (!this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return false;
      this.ctx = new AC();
      this.master = this.ctx.createGain();
      this.master.gain.value = 0.28;
      this.master.connect(this.ctx.destination);
    }
    if (this.ctx.state === 'suspended') this.ctx.resume();
    return true;
  }

  setEnabled(on) {
    this.enabled = on;
    if (this.master) this.master.gain.value = on ? 0.28 : 0;
  }

  /** 呼噜声：持续低频 + 颤音 */
  purr(duration = 1.2) {
    if (!this.enabled || !this.ensure()) return;
    const t = this.ctx.currentTime;

    const osc = this.ctx.createOscillator();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(48, t);

    // LFO 制造咕噜咕噜的颤动
    const lfo = this.ctx.createOscillator();
    lfo.type = 'sine';
    lfo.frequency.value = 26;
    const lfoGain = this.ctx.createGain();
    lfoGain.gain.value = 22;
    lfo.connect(lfoGain).connect(osc.frequency);

    const filter = this.ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.value = 320;

    const gain = this.ctx.createGain();
    gain.gain.setValueAtTime(0, t);
    gain.gain.linearRampToValueAtTime(0.55, t + 0.12);
    gain.gain.setValueAtTime(0.55, t + Math.max(0.13, duration - 0.25));
    gain.gain.linearRampToValueAtTime(0, t + duration);

    osc.connect(filter).connect(gain).connect(this.master);
    osc.start(t); lfo.start(t);
    osc.stop(t + duration); lfo.stop(t + duration);
  }

  /** 喵：频率先升后降，带一点颤音 */
  meow(pitch = 1) {
    if (!this.enabled || !this.ensure()) return;
    const t = this.ctx.currentTime;
    const base = 520 * pitch;

    const osc = this.ctx.createOscillator();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(base * 0.8, t);
    osc.frequency.exponentialRampToValueAtTime(base * 1.35, t + 0.09);
    osc.frequency.exponentialRampToValueAtTime(base * 0.72, t + 0.34);

    // 声带颤动
    const vib = this.ctx.createOscillator();
    vib.type = 'sine';
    vib.frequency.value = 18;
    const vibGain = this.ctx.createGain();
    vibGain.gain.value = 14;
    vib.connect(vibGain).connect(osc.frequency);

    const gain = this.ctx.createGain();
    gain.gain.setValueAtTime(0, t);
    gain.gain.linearRampToValueAtTime(0.5, t + 0.03);
    gain.gain.exponentialRampToValueAtTime(0.001, t + 0.42);

    osc.connect(gain).connect(this.master);
    osc.start(t); vib.start(t);
    osc.stop(t + 0.45); vib.stop(t + 0.45);
  }

  /** 开心音：快速上滑 */
  happy() {
    if (!this.enabled || !this.ensure()) return;
    const t = this.ctx.currentTime;
    [523, 659, 784].forEach((f, i) => {
      const osc = this.ctx.createOscillator();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(f, t + i * 0.07);
      const gain = this.ctx.createGain();
      gain.gain.setValueAtTime(0, t + i * 0.07);
      gain.gain.linearRampToValueAtTime(0.35, t + i * 0.07 + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, t + i * 0.07 + 0.28);
      osc.connect(gain).connect(this.master);
      osc.start(t + i * 0.07);
      osc.stop(t + i * 0.07 + 0.3);
    });
  }

  /** 闪光音：高泛音琶音 */
  sparkle() {
    if (!this.enabled || !this.ensure()) return;
    const t = this.ctx.currentTime;
    [1047, 1319, 1568, 2093].forEach((f, i) => {
      const osc = this.ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.value = f;
      const gain = this.ctx.createGain();
      gain.gain.setValueAtTime(0, t + i * 0.05);
      gain.gain.linearRampToValueAtTime(0.16, t + i * 0.05 + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.001, t + i * 0.05 + 0.22);
      osc.connect(gain).connect(this.master);
      osc.start(t + i * 0.05);
      osc.stop(t + i * 0.05 + 0.25);
    });
  }

  /** 逗猫棒：跳跃音 */
  wave() {
    if (!this.enabled || !this.ensure()) return;
    const t = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    osc.type = 'square';
    osc.frequency.setValueAtTime(660, t);
    osc.frequency.exponentialRampToValueAtTime(990, t + 0.08);
    osc.frequency.exponentialRampToValueAtTime(720, t + 0.2);
    const gain = this.ctx.createGain();
    gain.gain.setValueAtTime(0, t);
    gain.gain.linearRampToValueAtTime(0.2, t + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.001, t + 0.24);
    osc.connect(gain).connect(this.master);
    osc.start(t); osc.stop(t + 0.26);
  }

  /** 激光笔：细高的电子"嘀"声 */
  laser() {
    if (!this.enabled || !this.ensure()) return;
    const t = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(1400, t);
    osc.frequency.exponentialRampToValueAtTime(2100, t + 0.05);
    const gain = this.ctx.createGain();
    gain.gain.setValueAtTime(0, t);
    gain.gain.linearRampToValueAtTime(0.12, t + 0.01);
    gain.gain.exponentialRampToValueAtTime(0.001, t + 0.12);
    osc.connect(gain).connect(this.master);
    osc.start(t); osc.stop(t + 0.14);
  }

  /** 扑击：短促的"噗"声（低频下滑 + 噪声感） */
  pounce() {
    if (!this.enabled || !this.ensure()) return;
    const t = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(420, t);
    osc.frequency.exponentialRampToValueAtTime(160, t + 0.16);
    const gain = this.ctx.createGain();
    gain.gain.setValueAtTime(0, t);
    gain.gain.linearRampToValueAtTime(0.28, t + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.001, t + 0.2);
    osc.connect(gain).connect(this.master);
    osc.start(t); osc.stop(t + 0.22);
  }

  /** 按互动类型播放对应音效 */
  play(kind) {
    if (!this.enabled || !this.ensure()) return;
    switch (kind) {
      case 'head':  this.purr(1.3); this.meow(1.15); break;
      case 'back':  this.purr(1.0); break;
      case 'belly': this.purr(1.5); this.meow(0.92); break;
      case 'wave':  this.wave(); break;
      case 'feed':  this.happy(); this.purr(0.8); break;
      case 'max':   this.happy(); this.sparkle(); break;
      case 'found': this.sparkle(); break;
      case 'laser': this.laser(); break;
      case 'pounce': this.pounce(); break;
      default:      this.purr(0.7);
    }
  }
}

window.CatSound = CatSound;
