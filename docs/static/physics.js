/* ============================================================================
   Spring Physics Engine:
   - 7 Draggable Liquid Glass Widgets with toss inertia, tilt-on-drag, idle bob
   - Double-click snap home · Free-Roam vs Magnetic Snap · Reset Layout spring
   - 3D Mouse-Tilt Parallax cards
   - Real-time Cursor-Reactive Glass Sheen (--mx, --my)
   - macOS/iOS Bottom Dock Gaussian Magnification
   ============================================================================ */

const DEFAULT_WIDGET_LAYOUT = [
  { id: "w-home",    rx: 0.012, ry: 0.13, amp: 4, speed: 1.05, phase: 0.0 },
  { id: "w-clock",   rx: 0.892, ry: 0.11, amp: 3, speed: 0.92, phase: 1.3 },
  { id: "w-cluster", rx: 0.010, ry: 0.45, amp: 3, speed: 0.98, phase: 1.9 },
  { id: "w-theme",   rx: 0.942, ry: 0.45, amp: 4, speed: 1.25, phase: 3.1 },
  { id: "w-vibe",    rx: 0.012, ry: 0.78, amp: 4, speed: 0.85, phase: 2.4 },
  { id: "w-badge",   rx: 0.896, ry: 0.76, amp: 4, speed: 1.12, phase: 0.8 },
  { id: "w-draw",    rx: 0.938, ry: 0.28, amp: 4, speed: 1.18, phase: 4.2 },
];

export class PhysicsEngine {
  constructor() {
    this.widgets = [];
    this.snapMode = false; // false = Free-Roam, true = Magnetic Snap
    this.calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.time = 0;
    this.rafId = null;

    this._initWidgets();
    this._initGlassSheen();
    this._initTiltCards();
    this._initDockMagnification();

    window.addEventListener("resize", () => this._recomputeHomes(), { passive: true });
    this._loop = this._loop.bind(this);
    this._loop();
  }

  setCalm(flag) {
    this.calm = Boolean(flag);
  }

  setSnapMode(flag) {
    this.snapMode = Boolean(flag);
    if (this.snapMode) {
      // Snap existing positions gently onto a clean 64px grid
      for (const w of this.widgets) {
        w.tx = Math.round(w.x / 64) * 64;
        w.ty = Math.round(w.y / 64) * 64;
        w.returning = true;
      }
    }
  }

  resetLayout() {
    this._recomputeHomes();
    for (const w of this.widgets) {
      w.tx = w.hx;
      w.ty = w.hy;
      w.returning = true;
    }
  }

  _homeFor(spec, el) {
    const pad = 16;
    const rect = el.getBoundingClientRect();
    const ew = rect.width || 80;
    const eh = rect.height || 64;
    const x = Math.min(Math.max(pad, spec.rx * window.innerWidth), window.innerWidth - ew - pad);
    const y = Math.min(Math.max(82, spec.ry * window.innerHeight), window.innerHeight - eh - 96);
    return { x, y };
  }

  _recomputeHomes() {
    for (const w of this.widgets) {
      const h = this._homeFor(w.spec, w.el);
      const wasAtHome = Math.hypot(w.x - w.hx, w.y - w.hy) < 12;
      w.hx = h.x;
      w.hy = h.y;
      if (wasAtHome || w.returning) {
        w.tx = h.x;
        w.ty = h.y;
        w.returning = true;
      } else {
        w.x = Math.min(Math.max(12, w.x), window.innerWidth - (w.el.offsetWidth || 80) - 12);
        w.y = Math.min(Math.max(72, w.y), window.innerHeight - (w.el.offsetHeight || 64) - 86);
      }
    }
  }

  _initWidgets() {
    for (const spec of DEFAULT_WIDGET_LAYOUT) {
      const el = document.getElementById(spec.id);
      if (!el) continue;
      const home = this._homeFor(spec, el);
      const state = {
        spec,
        el,
        x: home.x,
        y: home.y,
        hx: home.x,
        hy: home.y,
        tx: home.x,
        ty: home.y,
        vx: 0,
        vy: 0,
        rot: 0,
        dragging: false,
        moved: false,
        returning: false,
        pointerId: null,
        grabOffX: 0,
        grabOffY: 0,
        lastPX: 0,
        lastPY: 0,
        lastT: 0,
      };
      this.widgets.push(state);
      this._bindDrag(state);
    }
  }

  _bindDrag(w) {
    const el = w.el;

    el.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 && e.pointerType === "mouse") return;
      w.dragging = true;
      w.moved = false;
      w.returning = false;
      w.pointerId = e.pointerId;
      w.grabOffX = e.clientX - w.x;
      w.grabOffY = e.clientY - w.y;
      w.lastPX = e.clientX;
      w.lastPY = e.clientY;
      w.lastT = performance.now();
      w.vx = 0;
      w.vy = 0;
      el.classList.add("is-dragging");
      try { el.setPointerCapture(e.pointerId); } catch {}
    });

    el.addEventListener("pointermove", (e) => {
      if (!w.dragging || e.pointerId !== w.pointerId) return;
      const now = performance.now();
      const dt = Math.max(now - w.lastT, 8) / 16.67;
      const nx = e.clientX - w.grabOffX;
      const ny = e.clientY - w.grabOffY;

      if (Math.hypot(e.clientX - w.lastPX, e.clientY - w.lastPY) > 2) {
        w.moved = true;
      }

      w.vx = (nx - w.x) / dt;
      w.vy = (ny - w.y) / dt;
      w.x = nx;
      w.y = ny;
      w.lastPX = e.clientX;
      w.lastPY = e.clientY;
      w.lastT = now;
    });

    const endDrag = (e) => {
      if (!w.dragging || e.pointerId !== w.pointerId) return;
      w.dragging = false;
      el.classList.remove("is-dragging");
      try { el.releasePointerCapture(e.pointerId); } catch {}

      if (w.moved) {
        // Suppress accidental click right after tossing
        el.dataset.justDragged = "1";
        setTimeout(() => { delete el.dataset.justDragged; }, 120);
      }

      if (this.snapMode) {
        const ew = el.offsetWidth || 80;
        const eh = el.offsetHeight || 64;
        const projX = w.x + w.vx * 5;
        const projY = w.y + w.vy * 5;
        w.tx = Math.min(Math.max(16, Math.round(projX / 64) * 64), window.innerWidth - ew - 16);
        w.ty = Math.min(Math.max(82, Math.round(projY / 64) * 64), window.innerHeight - eh - 92);
        w.returning = true;
      }
    };

    el.addEventListener("pointerup", endDrag);
    el.addEventListener("pointercancel", endDrag);

    // Double-click snaps widget elastically back home
    el.addEventListener("dblclick", () => {
      w.tx = w.hx;
      w.ty = w.hy;
      w.returning = true;
    });
  }

  _loop() {
    this.rafId = requestAnimationFrame(this._loop);
    this.time += this.calm ? 0.004 : 0.018;

    const padX = 12;
    const minY = 74;
    const bottomPad = 86;

    for (const w of this.widgets) {
      const ew = w.el.offsetWidth || 80;
      const eh = w.el.offsetHeight || 64;
      const maxX = Math.max(padX, window.innerWidth - ew - padX);
      const maxY = Math.max(minY, window.innerHeight - eh - bottomPad);

      if (!w.dragging) {
        if (w.returning) {
          // Spring physics toward target home/snap coordinates (stiffness, damping, mass)
          const stiffness = 0.095;
          const damping = 0.78;
          const fx = (w.tx - w.x) * stiffness;
          const fy = (w.y - w.ty) * -stiffness;
          w.vx = (w.vx + fx) * damping;
          w.vy = (w.vy + fy) * damping;
          w.x += w.vx;
          w.y += w.vy;
          if (Math.hypot(w.tx - w.x, w.ty - w.y) < 0.8 && Math.hypot(w.vx, w.vy) < 0.4) {
            w.x = w.tx;
            w.y = w.ty;
            w.vx = 0;
            w.vy = 0;
            w.returning = false;
          }
        } else {
          // Free-roam toss inertia with gentle edge bounce
          w.x += w.vx;
          w.y += w.vy;
          w.vx *= 0.92;
          w.vy *= 0.92;
          if (w.x < padX) { w.x = padX; w.vx = Math.abs(w.vx) * 0.55; }
          if (w.x > maxX) { w.x = maxX; w.vx = -Math.abs(w.vx) * 0.55; }
          if (w.y < minY) { w.y = minY; w.vy = Math.abs(w.vy) * 0.55; }
          if (w.y > maxY) { w.y = maxY; w.vy = -Math.abs(w.vy) * 0.55; }
          if (Math.abs(w.vx) < 0.03) w.vx = 0;
          if (Math.abs(w.vy) < 0.03) w.vy = 0;
        }
      }

      // Smooth velocity-driven tilt + desynchronized idle sinusoidal bobbing
      const targetRot = Math.max(-18, Math.min(18, w.vx * 0.85));
      w.rot += (targetRot - w.rot) * 0.16;

      const bobY = this.calm || w.dragging ? 0 : Math.sin(this.time * w.spec.speed + w.spec.phase) * w.spec.amp;
      const idleRot = this.calm || w.dragging ? 0 : Math.cos(this.time * w.spec.speed * 0.7 + w.spec.phase) * 2.2;
      const scale = w.dragging ? 1.08 : 1;

      w.el.style.transform =
        `translate3d(${w.x.toFixed(1)}px, ${(w.y + bobY).toFixed(1)}px, 0) ` +
        `rotate(${(w.rot + idleRot).toFixed(2)}deg) scale(${scale})`;
    }
  }

  _initGlassSheen() {
    document.addEventListener(
      "pointermove",
      (e) => {
        const el = e.target.closest?.(".glass-card, .glass-btn");
        if (!el) return;
        const r = el.getBoundingClientRect();
        el.style.setProperty("--mx", `${((e.clientX - r.left) / Math.max(r.width, 1)) * 100}%`);
        el.style.setProperty("--my", `${((e.clientY - r.top) / Math.max(r.height, 1)) * 100}%`);
      },
      { passive: true }
    );
  }

  _initTiltCards() {
    const cards = document.querySelectorAll("[data-tilt]");
    cards.forEach((card) => {
      card.addEventListener("pointermove", (e) => {
        if (this.calm) return;
        const r = card.getBoundingClientRect();
        const px = (e.clientX - r.left) / Math.max(r.width, 1) - 0.5;
        const py = (e.clientY - r.top) / Math.max(r.height, 1) - 0.5;
        card.style.transform = `rotateY(${(px * 13).toFixed(2)}deg) rotateX(${(-py * 11).toFixed(2)}deg)`;
      });
      card.addEventListener("pointerleave", () => {
        card.style.transform = "rotateY(0deg) rotateX(0deg)";
      });
    });
  }

  _initDockMagnification() {
    const dock = document.getElementById("glass-dock");
    if (!dock) return;
    const items = Array.from(dock.querySelectorAll(".dock-item"));
    dock.addEventListener("pointermove", (e) => {
      if (this.calm) return;
      for (const item of items) {
        const r = item.getBoundingClientRect();
        const cx = r.left + r.width * 0.5;
        const dist = Math.abs(e.clientX - cx);
        const factor = Math.exp(-(dist * dist) / (2 * 64 * 64));
        const scale = 1 + factor * 0.42;
        const lift = -factor * 11;
        item.style.transform = `translateY(${lift.toFixed(1)}px) scale(${scale.toFixed(3)})`;
      }
    });
    dock.addEventListener("pointerleave", () => {
      for (const item of items) {
        item.style.transform = "translateY(0) scale(1)";
      }
    });
  }
}
