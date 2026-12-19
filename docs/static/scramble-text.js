/* ============================================================================
   Cipher-Scramble Text Decoder & Muted-By-Default Web Audio Studio Drone
   - Stage 4 HUD reveal rapidly decodes random glyphs into crisp typography
   - Ambient drone + gentle hover/click ticks controlled by bottom-left Sound toggle
   ============================================================================ */

const GLYPHS = "01█▓▒░/\\#<>_+=-*";

export function scrambleText(el, targetText, { duration = 850, delay = 0 } = {}) {
  if (!el) return;
  const finalStr = targetText ?? el.dataset.text ?? el.textContent ?? "";
  el.dataset.text = finalStr;

  const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (prefersReduced) {
    el.textContent = finalStr;
    return;
  }

  setTimeout(() => {
    const start = performance.now();
    const len = finalStr.length;
    const tick = (now) => {
      const p = Math.min(1, (now - start) / Math.max(duration, 120));
      const resolved = Math.floor(p * len);
      let out = "";
      for (let i = 0; i < len; i++) {
        const ch = finalStr[i];
        if (ch === " " || ch === "\n") {
          out += ch;
        } else if (i < resolved) {
          out += ch;
        } else {
          out += GLYPHS[(Math.random() * GLYPHS.length) | 0];
        }
      }
      el.textContent = out;
      if (p < 1) requestAnimationFrame(tick);
      else el.textContent = finalStr;
    };
    requestAnimationFrame(tick);
  }, delay);
}

export class StudioAudio {
  constructor() {
    this.enabled = false;
    this.ctx = null;
    this.master = null;
    this.droneOscs = [];
  }

  _ensureCtx() {
    if (this.ctx) return this.ctx;
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return null;
    this.ctx = new AC();
    const filter = this.ctx.createBiquadFilter();
    filter.type = "lowpass";
    filter.frequency.value = 340;
    this.master = this.ctx.createGain();
    this.master.gain.value = 0.0001;
    filter.connect(this.master);
    this.master.connect(this.ctx.destination);

    // Soft studio ambient drone (fundamental + fifth + octave)
    [65.41, 98.0, 130.81].forEach((freq, i) => {
      const osc = this.ctx.createOscillator();
      osc.type = i === 1 ? "triangle" : "sine";
      osc.frequency.value = freq;
      const g = this.ctx.createGain();
      g.gain.value = i === 0 ? 0.55 : i === 1 ? 0.25 : 0.20;
      osc.connect(g);
      g.connect(filter);
      osc.start();
      this.droneOscs.push(osc);
    });
    return this.ctx;
  }

  toggle() {
    const ctx = this._ensureCtx();
    if (!ctx) return false;
    if (ctx.state === "suspended") ctx.resume().catch(() => {});
    this.enabled = !this.enabled;
    const now = ctx.currentTime;
    this.master.gain.cancelScheduledValues(now);
    this.master.gain.setTargetAtTime(this.enabled ? 0.055 : 0.0001, now, 0.28);
    if (this.enabled) this.playTick(680);
    return this.enabled;
  }

  playTick(freq = 920) {
    if (!this.enabled || !this.ctx || this.ctx.state !== "running") return;
    try {
      const now = this.ctx.currentTime;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, now);
      osc.frequency.exponentialRampToValueAtTime(freq * 0.6, now + 0.04);
      gain.gain.setValueAtTime(0.035, now);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.045);
      osc.connect(gain);
      gain.connect(this.ctx.destination);
      osc.start(now);
      osc.stop(now + 0.05);
    } catch {}
  }
}
