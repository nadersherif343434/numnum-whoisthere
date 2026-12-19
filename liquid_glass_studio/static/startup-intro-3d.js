/* ============================================================================
   StartupIntro3D — Zero-Cut Instant 3D Startup Intro Transition (~3.5s)
   NO loading screen, NO progress bar, NO percentage counter.
   Plays immediately on page mount:
     Phase 1 (0.0s -> 1.2s): Wireframe & node-plexus emergence + camera dolly-in
     Phase 2 (1.2s -> 2.6s): Radial GLSL shockwave materializing solid 3D geometry
     Phase 3 (2.6s -> 3.5s): Seamless camera settle + cipher-scramble UI reveal
   Click or scroll smoothly accelerates playback (3.2x) instead of snapping.
   ============================================================================ */

export class StartupIntro3D {
  constructor({ onRevealUI, onComplete, calm = false } = {}) {
    this.onRevealUI = onRevealUI;
    this.onComplete = onComplete;
    this.elapsed = calm ? 3.5 : 0;
    this.speed = 1.0;
    this.uiRevealed = calm;
    this.completed = calm;
    this.lastNow = performance.now();

    if (calm) {
      this.onRevealUI?.();
      this.onComplete?.();
    }
  }

  accelerate() {
    if (this.completed) return;
    this.speed = 3.2;
  }

  forceComplete() {
    this.elapsed = 3.5;
    if (!this.uiRevealed) {
      this.uiRevealed = true;
      this.onRevealUI?.();
    }
    if (!this.completed) {
      this.completed = true;
      this.onComplete?.();
    }
  }

  tick(now = performance.now()) {
    const dt = Math.min(0.064, Math.max(0, (now - this.lastNow) / 1000));
    this.lastNow = now;

    if (!this.completed) {
      this.elapsed = Math.min(3.5, this.elapsed + dt * this.speed);
    }

    const t = this.elapsed;

    // Phase 1 (0.0 -> 1.2s): Luminous wireframe & plexus grid emergence
    const wireP = Math.max(0, Math.min(1, t / 1.2));
    // Smooth eased dolly-in across 0.0 -> 3.5s
    const dollyRaw = Math.max(0, Math.min(1, t / 3.5));
    const dollyP = 1 - Math.pow(1 - dollyRaw, 3);

    // Phase 2 (1.2 -> 2.6s): Radial shockwave materializes solid 3D blocks + terrain
    const shockP = Math.max(0, Math.min(1, (t - 1.2) / 1.4));

    // Phase 3 (2.6 -> 3.5s): Seamless handoff into interactive Hero UI
    if (!this.uiRevealed && t >= 2.55) {
      this.uiRevealed = true;
      this.onRevealUI?.();
    }
    if (!this.completed && t >= 3.5) {
      this.completed = true;
      this.onComplete?.();
    }

    return {
      elapsed: t,
      wireP,
      shockP,
      dollyP,
      solidAmt: Math.min(1, shockP * 1.15),
      done: this.completed,
      uiRevealed: this.uiRevealed,
    };
  }
}
