/* ============================================================================
   Always-Active Living Mesh Background (60fps HTML5 Canvas)
   Slow-morphing liquid orbs · Flowing light ribbons · Cursor gravity & glow
   Smoothly interpolates RGB palettes when themes switch
   ============================================================================ */

const THEME_PALETTES = {
  "lando-neon": {
    base: [12, 14, 16],
    orbs: [
      [210, 255, 0],   // acid lime
      [62, 198, 125],  // electric mint
      [48, 86, 110],   // deep steel teal
      [182, 232, 0],   // neon volt
      [34, 42, 46],    // smoked obsidian
    ],
    alpha: 0.24,
    ribbonAlpha: 0.10,
    particleColor: [210, 255, 0],
    spotAlpha: 0.16,
  },
  "ios-frost": {
    base: [236, 242, 250],
    orbs: [
      [125, 190, 255], // sky glass
      [190, 160, 255], // iris prism
      [120, 230, 220], // aqua crystal
      [255, 204, 232], // pearl rose
      [165, 210, 255], // glacier blue
    ],
    alpha: 0.42,
    ribbonAlpha: 0.18,
    particleColor: [0, 102, 255],
    spotAlpha: 0.14,
  },
  "midnight-aurora": {
    base: [5, 10, 24],
    orbs: [
      [0, 240, 255],   // liquid cyan
      [168, 85, 247],  // aurora violet
      [37, 99, 235],   // cobalt depth
      [16, 185, 129],  // polar emerald
      [236, 72, 153],  // cosmic magenta
    ],
    alpha: 0.26,
    ribbonAlpha: 0.13,
    particleColor: [0, 240, 255],
    spotAlpha: 0.18,
  },
  "solar-papaya": {
    base: [17, 12, 9],
    orbs: [
      [255, 107, 0],   // papaya orange
      [255, 176, 32],  // warm amber
      [220, 38, 38],   // carbon ember
      [255, 138, 76],  // solar peach
      [96, 52, 24],    // bronze glow
    ],
    alpha: 0.26,
    ribbonAlpha: 0.11,
    particleColor: [255, 176, 32],
    spotAlpha: 0.18,
  },
  "black-silver": {
    base: [5, 5, 7],
    orbs: [
      [226, 232, 240], // brushed silver
      [148, 163, 184], // cool platinum
      [71, 85, 105],   // liquid slate
      [192, 198, 208], // chrome sheen
      [30, 34, 42],    // deep obsidian
    ],
    alpha: 0.18,
    ribbonAlpha: 0.11,
    particleColor: [226, 232, 240],
    spotAlpha: 0.14,
  },
  "black-gold": {
    base: [6, 6, 5],
    orbs: [
      [212, 175, 55],  // forged gold
      [245, 208, 97],  // champagne shimmer
      [120, 88, 22],   // smoked bronze
      [184, 134, 11],  // dark amber gold
      [42, 32, 14],    // forged obsidian
    ],
    alpha: 0.20,
    ribbonAlpha: 0.11,
    particleColor: [245, 208, 97],
    spotAlpha: 0.16,
  },
};

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function lerpRGB(cur, target, t) {
  cur[0] = lerp(cur[0], target[0], t);
  cur[1] = lerp(cur[1], target[1], t);
  cur[2] = lerp(cur[2], target[2], t);
}

export class LivingBackground {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d", { alpha: false });
    this.width = window.innerWidth;
    this.height = window.innerHeight;
    this.dpr = Math.min(window.devicePixelRatio || 1, 1.75);

    this.targetTheme = "lando-neon";
    const init = THEME_PALETTES[this.targetTheme];
    this.current = {
      base: [...init.base],
      orbs: init.orbs.map((c) => [...c]),
      alpha: init.alpha,
      ribbonAlpha: init.ribbonAlpha,
      particleColor: [...init.particleColor],
      spotAlpha: init.spotAlpha,
    };

    this.pointer = { x: this.width * 0.5, y: this.height * 0.35, tx: this.width * 0.5, ty: this.height * 0.35 };
    this.time = 0;
    this.calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.rafId = null;

    this.orbs = [
      { bx: 0.18, by: 0.22, r: 0.38, sx: 0.16, sy: 0.13, px: 0.0, py: 1.2 },
      { bx: 0.80, by: 0.26, r: 0.42, sx: 0.12, sy: 0.17, px: 2.1, py: 0.5 },
      { bx: 0.52, by: 0.72, r: 0.44, sx: 0.14, sy: 0.11, px: 4.0, py: 2.7 },
      { bx: 0.22, by: 0.82, r: 0.34, sx: 0.19, sy: 0.15, px: 1.4, py: 3.6 },
      { bx: 0.86, by: 0.76, r: 0.36, sx: 0.11, sy: 0.18, px: 3.2, py: 1.9 },
    ];

    this.particles = Array.from({ length: 34 }, (_, i) => ({
      x: Math.random(),
      y: Math.random(),
      vx: (Math.random() - 0.5) * 0.00028,
      vy: (Math.random() - 0.5) * 0.00028,
      size: 1.2 + (i % 4) * 0.75,
      phase: Math.random() * Math.PI * 2,
    }));

    this._onResize = this._onResize.bind(this);
    this._onPointerMove = this._onPointerMove.bind(this);
    this._tick = this._tick.bind(this);

    this._onResize();
    window.addEventListener("resize", this._onResize, { passive: true });
    window.addEventListener("pointermove", this._onPointerMove, { passive: true });
    this._tick();
  }

  setTheme(name) {
    if (THEME_PALETTES[name]) this.targetTheme = name;
  }

  setCalm(flag) {
    this.calm = Boolean(flag);
  }

  _onResize() {
    this.width = window.innerWidth;
    this.height = window.innerHeight;
    this.dpr = Math.min(window.devicePixelRatio || 1, 1.75);
    this.canvas.width = Math.max(1, Math.floor(this.width * this.dpr));
    this.canvas.height = Math.max(1, Math.floor(this.height * this.dpr));
    this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
  }

  _onPointerMove(e) {
    this.pointer.tx = e.clientX;
    this.pointer.ty = e.clientY;
  }

  _tick() {
    this.rafId = requestAnimationFrame(this._tick);
    const step = this.calm ? 0.0022 : 0.012;
    this.time += step;

    // Smooth pointer tracking
    this.pointer.x = lerp(this.pointer.x, this.pointer.tx, 0.065);
    this.pointer.y = lerp(this.pointer.y, this.pointer.ty, 0.065);

    // Smooth theme color interpolation
    const target = THEME_PALETTES[this.targetTheme];
    const ct = 0.05;
    lerpRGB(this.current.base, target.base, ct);
    lerpRGB(this.current.particleColor, target.particleColor, ct);
    this.current.alpha = lerp(this.current.alpha, target.alpha, ct);
    this.current.ribbonAlpha = lerp(this.current.ribbonAlpha, target.ribbonAlpha, ct);
    this.current.spotAlpha = lerp(this.current.spotAlpha, target.spotAlpha, ct);
    for (let i = 0; i < this.current.orbs.length; i++) {
      lerpRGB(this.current.orbs[i], target.orbs[i], ct);
    }

    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;
    const base = this.current.base;
    ctx.fillStyle = `rgb(${base[0] | 0}, ${base[1] | 0}, ${base[2] | 0})`;
    ctx.fillRect(0, 0, w, h);

    // Draw liquid mesh orbs with subtle cursor gravity attraction
    const minDim = Math.max(w, h);
    const pnx = this.pointer.x / Math.max(w, 1) - 0.5;
    const pny = this.pointer.y / Math.max(h, 1) - 0.5;

    for (let i = 0; i < this.orbs.length; i++) {
      const o = this.orbs[i];
      const col = this.current.orbs[i];
      const ox = (o.bx + Math.sin(this.time * o.sx * 6 + o.px) * 0.14 + pnx * 0.06 * (i % 2 === 0 ? 1 : -1)) * w;
      const oy = (o.by + Math.cos(this.time * o.sy * 6 + o.py) * 0.13 + pny * 0.05 * (i % 2 === 0 ? 1 : -1)) * h;
      const radius = o.r * minDim * (0.94 + Math.sin(this.time * 1.4 + i) * 0.08);

      const g = ctx.createRadialGradient(ox, oy, 0, ox, oy, radius);
      g.addColorStop(0, `rgba(${col[0] | 0}, ${col[1] | 0}, ${col[2] | 0}, ${this.current.alpha})`);
      g.addColorStop(0.55, `rgba(${col[0] | 0}, ${col[1] | 0}, ${col[2] | 0}, ${this.current.alpha * 0.35})`);
      g.addColorStop(1, `rgba(${col[0] | 0}, ${col[1] | 0}, ${col[2] | 0}, 0)`);
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(ox, oy, radius, 0, Math.PI * 2);
      ctx.fill();
    }

    // Draw flowing translucent liquid light ribbons
    ctx.save();
    for (let r = 0; r < 2; r++) {
      const col = this.current.orbs[r];
      ctx.beginPath();
      const baseY = h * (r === 0 ? 0.34 : 0.68);
      for (let x = 0; x <= w; x += 28) {
        const nx = x / Math.max(w, 1);
        const wave =
          Math.sin(nx * 4.4 + this.time * (r === 0 ? 1.15 : -0.9) + r * 2) * (h * 0.075) +
          Math.cos(nx * 2.1 - this.time * 0.7) * (h * 0.045);
        const cursorPull =
          Math.exp(-Math.pow((x - this.pointer.x) / 260, 2)) *
          ((this.pointer.y - baseY) * 0.14);
        const y = baseY + wave + cursorPull;
        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = `rgba(${col[0] | 0}, ${col[1] | 0}, ${col[2] | 0}, ${this.current.ribbonAlpha})`;
      ctx.lineWidth = r === 0 ? 34 : 26;
      ctx.lineCap = "round";
      ctx.stroke();
    }
    ctx.restore();

    // Cursor ambient spotlight beneath glass UI
    const sc = this.current.particleColor;
    const spotGrad = ctx.createRadialGradient(
      this.pointer.x,
      this.pointer.y,
      0,
      this.pointer.x,
      this.pointer.y,
      Math.min(w, h) * 0.34
    );
    spotGrad.addColorStop(0, `rgba(${sc[0] | 0}, ${sc[1] | 0}, ${sc[2] | 0}, ${this.current.spotAlpha})`);
    spotGrad.addColorStop(1, `rgba(${sc[0] | 0}, ${sc[1] | 0}, ${sc[2] | 0}, 0)`);
    ctx.fillStyle = spotGrad;
    ctx.fillRect(0, 0, w, h);

    // Subtle drifting light particles attracted softly to cursor
    const pr = this.current.particleColor;
    const speedScale = this.calm ? 0.18 : 1;
    for (let i = 0; i < this.particles.length; i++) {
      const p = this.particles[i];
      p.x += p.vx * speedScale;
      p.y += p.vy * speedScale;
      if (p.x < -0.02) p.x = 1.02;
      if (p.x > 1.02) p.x = -0.02;
      if (p.y < -0.02) p.y = 1.02;
      if (p.y > 1.02) p.y = -0.02;

      let px = p.x * w;
      let py = p.y * h;
      const dx = this.pointer.x - px;
      const dy = this.pointer.y - py;
      const dist = Math.hypot(dx, dy);
      if (dist < 180 && dist > 1) {
        const pull = (1 - dist / 180) * 18;
        px += (dx / dist) * pull;
        py += (dy / dist) * pull;
      }

      const twinkle = 0.25 + 0.5 * (0.5 + 0.5 * Math.sin(this.time * 2.4 + p.phase));
      ctx.fillStyle = `rgba(${pr[0] | 0}, ${pr[1] | 0}, ${pr[2] | 0}, ${twinkle * 0.65})`;
      ctx.beginPath();
      ctx.arc(px, py, p.size, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}
