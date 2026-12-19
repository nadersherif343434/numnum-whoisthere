/* ============================================================================
   Real-Time 3D / WebGL Layer (Forged-Inspired Metallic Centerpiece)
   - Sculpted TorusKnot with MeshPhysicalMaterial (metalness, clearcoat, iridescence)
   - Dual orbiting metallic/wireframe rings + drifting crystal dust particles
   - Smooth spring-damped pointer & scroll choreography
   - Real-time theme-synced materials & rim lighting (all 6 themes)
   - Auto-pauses when tab is hidden, in Calm Mode, or while actively drawing
   ============================================================================ */

const THREE_CDN = "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js";

const THEME_3D = {
  "lando-neon": {
    color: 0x1a2016,
    emissive: 0x263300,
    metalness: 0.90,
    roughness: 0.16,
    keyLight: 0xd2ff00,
    rimLight: 0x7effa0,
    fillLight: 0x5c7c99,
    ringColor: 0xd2ff00,
    particleColor: 0xd2ff00,
    opacity: 0.88,
  },
  "ios-frost": {
    color: 0xdde8f8,
    emissive: 0x0b2548,
    metalness: 0.65,
    roughness: 0.12,
    keyLight: 0x0066ff,
    rimLight: 0xa855f7,
    fillLight: 0xffffff,
    ringColor: 0x0066ff,
    particleColor: 0x0066ff,
    opacity: 0.72,
  },
  "midnight-aurora": {
    color: 0x0d1b38,
    emissive: 0x092440,
    metalness: 0.92,
    roughness: 0.13,
    keyLight: 0x00f0ff,
    rimLight: 0xa855f7,
    fillLight: 0x3b82f6,
    ringColor: 0x00f0ff,
    particleColor: 0xa855f7,
    opacity: 0.90,
  },
  "solar-papaya": {
    color: 0x26150a,
    emissive: 0x3d1600,
    metalness: 0.90,
    roughness: 0.15,
    keyLight: 0xff6b00,
    rimLight: 0xffb020,
    fillLight: 0xffd0a0,
    ringColor: 0xff6b00,
    particleColor: 0xffb020,
    opacity: 0.88,
  },
  "black-silver": {
    color: 0x20242c,
    emissive: 0x0e1116,
    metalness: 0.98,
    roughness: 0.10,
    keyLight: 0xe2e8f0,
    rimLight: 0xffffff,
    fillLight: 0x94a3b8,
    ringColor: 0xc0c6d0,
    particleColor: 0xe2e8f0,
    opacity: 0.94,
  },
  "black-gold": {
    color: 0x241d0f,
    emissive: 0x2e2105,
    metalness: 0.96,
    roughness: 0.12,
    keyLight: 0xf5d061,
    rimLight: 0xd4af37,
    fillLight: 0xffe49e,
    ringColor: 0xd4af37,
    particleColor: 0xf5d061,
    opacity: 0.94,
  },
};

export class ForgedScene3D {
  constructor(canvas) {
    this.canvas = canvas;
    this.ready = false;
    this.failed = false;
    this.calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.drawingPaused = false;
    this.hidden = document.hidden;
    this.currentTheme = "lando-neon";
    this.pointer = { tx: 0, ty: 0, x: 0, y: 0 };
    this.scrollTarget = 0;
    this.scroll = 0;
    this.rafId = null;
    this.time = 0;

    if (!canvas) return;
    this._init();
  }

  async _init() {
    try {
      const THREE = await import(THREE_CDN);
      this.THREE = THREE;

      const renderer = new THREE.WebGLRenderer({
        canvas: this.canvas,
        alpha: true,
        antialias: true,
        powerPreference: "high-performance",
      });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
      renderer.setSize(window.innerWidth, window.innerHeight, false);
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.18;
      this.renderer = renderer;

      const scene = new THREE.Scene();
      this.scene = scene;

      const camera = new THREE.PerspectiveCamera(44, window.innerWidth / Math.max(window.innerHeight, 1), 0.1, 60);
      camera.position.set(0, 0.1, 6.2);
      this.camera = camera;

      // Group for sculpted centerpiece + rings
      const group = new THREE.Group();
      group.position.set(1.35, 0.05, 0);
      scene.add(group);
      this.group = group;

      const tCfg = THEME_3D[this.currentTheme] || THEME_3D["lando-neon"];

      // Sculpted liquid-forged torus knot
      const knotGeo = new THREE.TorusKnotGeometry(1.06, 0.30, 180, 26, 2, 3);
      const knotMat = new THREE.MeshPhysicalMaterial({
        color: tCfg.color,
        emissive: tCfg.emissive,
        emissiveIntensity: 0.55,
        metalness: tCfg.metalness,
        roughness: tCfg.roughness,
        clearcoat: 1.0,
        clearcoatRoughness: 0.07,
        iridescence: 0.85,
        iridescenceIOR: 1.38,
        reflectivity: 1.0,
        transparent: true,
        opacity: tCfg.opacity,
      });
      const knot = new THREE.Mesh(knotGeo, knotMat);
      group.add(knot);
      this.knot = knot;
      this.knotMat = knotMat;

      // Orbiting ring 1 (crisp metallic wireframe ring)
      const ring1Geo = new THREE.TorusGeometry(2.05, 0.016, 12, 120);
      const ring1Mat = new THREE.MeshBasicMaterial({
        color: tCfg.ringColor,
        transparent: true,
        opacity: 0.42,
      });
      const ring1 = new THREE.Mesh(ring1Geo, ring1Mat);
      ring1.rotation.x = Math.PI * 0.36;
      group.add(ring1);
      this.ring1 = ring1;
      this.ring1Mat = ring1Mat;

      // Orbiting ring 2 (outer dashed/wireframe gyroscope)
      const ring2Geo = new THREE.TorusGeometry(2.42, 0.010, 10, 100);
      const ring2Mat = new THREE.MeshBasicMaterial({
        color: tCfg.rimLight,
        transparent: true,
        opacity: 0.25,
        wireframe: true,
      });
      const ring2 = new THREE.Mesh(ring2Geo, ring2Mat);
      ring2.rotation.y = Math.PI * 0.28;
      ring2.rotation.x = -Math.PI * 0.18;
      group.add(ring2);
      this.ring2 = ring2;
      this.ring2Mat = ring2Mat;

      // Floating crystal dust particles
      const count = 90;
      const positions = new Float32Array(count * 3);
      for (let i = 0; i < count; i++) {
        const r = 2.1 + Math.random() * 4.4;
        const theta = Math.random() * Math.PI * 2;
        const phi = (Math.random() - 0.5) * Math.PI * 0.85;
        positions[i * 3] = r * Math.cos(theta) * Math.cos(phi);
        positions[i * 3 + 1] = r * Math.sin(phi);
        positions[i * 3 + 2] = r * Math.sin(theta) * Math.cos(phi);
      }
      const pGeo = new THREE.BufferGeometry();
      pGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      const pMat = new THREE.PointsMaterial({
        color: tCfg.particleColor,
        size: 0.042,
        transparent: true,
        opacity: 0.62,
        depthWrite: false,
      });
      const dust = new THREE.Points(pGeo, pMat);
      scene.add(dust);
      this.dust = dust;
      this.pMat = pMat;

      // Studio lighting (ambient + key + rim + fill)
      const ambient = new THREE.AmbientLight(0xffffff, 0.48);
      scene.add(ambient);

      const keyLight = new THREE.DirectionalLight(tCfg.keyLight, 2.8);
      keyLight.position.set(4.5, 4.2, 5.2);
      scene.add(keyLight);
      this.keyLight = keyLight;

      const rimLight = new THREE.PointLight(tCfg.rimLight, 14, 18);
      rimLight.position.set(-4.2, -1.8, 2.8);
      scene.add(rimLight);
      this.rimLight = rimLight;

      const fillLight = new THREE.DirectionalLight(tCfg.fillLight, 1.3);
      fillLight.position.set(-3.5, 3.0, -3.0);
      scene.add(fillLight);
      this.fillLight = fillLight;

      // Color targets for smooth theme cross-fade
      this._targets = {
        color: new THREE.Color(tCfg.color),
        emissive: new THREE.Color(tCfg.emissive),
        keyLight: new THREE.Color(tCfg.keyLight),
        rimLight: new THREE.Color(tCfg.rimLight),
        fillLight: new THREE.Color(tCfg.fillLight),
        ringColor: new THREE.Color(tCfg.ringColor),
        particleColor: new THREE.Color(tCfg.particleColor),
        metalness: tCfg.metalness,
        roughness: tCfg.roughness,
        opacity: tCfg.opacity,
      };

      this._bindEvents();
      this.ready = true;
      this._startLoop();
    } catch (err) {
      this.failed = true;
      this.canvas.style.display = "none";
      console.warn("3D layer unavailable, continuing with 2D living mesh:", err?.message || err);
    }
  }

  _bindEvents() {
    window.addEventListener(
      "resize",
      () => {
        if (!this.ready) return;
        const w = window.innerWidth;
        const h = Math.max(window.innerHeight, 1);
        this.camera.aspect = w / h;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(w, h, false);
      },
      { passive: true }
    );

    window.addEventListener(
      "pointermove",
      (e) => {
        this.pointer.tx = (e.clientX / Math.max(window.innerWidth, 1) - 0.5) * 2;
        this.pointer.ty = (e.clientY / Math.max(window.innerHeight, 1) - 0.5) * 2;
      },
      { passive: true }
    );

    window.addEventListener(
      "scroll",
      () => {
        const max = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
        this.scrollTarget = Math.max(0, Math.min(1, window.scrollY / max));
      },
      { passive: true }
    );

    document.addEventListener("visibilitychange", () => {
      this.hidden = document.hidden;
      if (this.hidden) this._stopLoop();
      else this._startLoop();
    });
  }

  setTheme(name) {
    this.currentTheme = THEME_3D[name] ? name : "lando-neon";
    if (!this.ready || !this.THREE) return;
    const t = THEME_3D[this.currentTheme];
    this._targets.color.setHex(t.color);
    this._targets.emissive.setHex(t.emissive);
    this._targets.keyLight.setHex(t.keyLight);
    this._targets.rimLight.setHex(t.rimLight);
    this._targets.fillLight.setHex(t.fillLight);
    this._targets.ringColor.setHex(t.ringColor);
    this._targets.particleColor.setHex(t.particleColor);
    this._targets.metalness = t.metalness;
    this._targets.roughness = t.roughness;
    this._targets.opacity = t.opacity;
  }

  setCalm(flag) {
    this.calm = Boolean(flag);
  }

  setDrawingPaused(flag) {
    this.drawingPaused = Boolean(flag);
    if (this.drawingPaused) this._stopLoop();
    else this._startLoop();
  }

  _startLoop() {
    if (!this.ready || this.rafId !== null || this.hidden || this.drawingPaused) return;
    const tick = () => {
      if (this.hidden || this.drawingPaused) {
        this.rafId = null;
        return;
      }
      this.rafId = requestAnimationFrame(tick);
      this._renderFrame();
    };
    this.rafId = requestAnimationFrame(tick);
  }

  _stopLoop() {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  _renderFrame() {
    const dt = this.calm ? 0.002 : 0.011;
    this.time += dt;

    // Smoothly damp pointer and scroll
    this.pointer.x += (this.pointer.tx - this.pointer.x) * 0.055;
    this.pointer.y += (this.pointer.ty - this.pointer.y) * 0.055;
    this.scroll += (this.scrollTarget - this.scroll) * 0.06;

    // Cross-fade materials & lights smoothly toward active theme
    const lf = 0.06;
    this.knotMat.color.lerp(this._targets.color, lf);
    this.knotMat.emissive.lerp(this._targets.emissive, lf);
    this.knotMat.metalness += (this._targets.metalness - this.knotMat.metalness) * lf;
    this.knotMat.roughness += (this._targets.roughness - this.knotMat.roughness) * lf;
    this.knotMat.opacity += (this._targets.opacity - this.knotMat.opacity) * lf;
    this.keyLight.color.lerp(this._targets.keyLight, lf);
    this.rimLight.color.lerp(this._targets.rimLight, lf);
    this.fillLight.color.lerp(this._targets.fillLight, lf);
    this.ring1Mat.color.lerp(this._targets.ringColor, lf);
    this.ring2Mat.color.lerp(this._targets.rimLight, lf);
    this.pMat.color.lerp(this._targets.particleColor, lf);

    // Responsive horizontal shift: hero right -> gently center & pull deeper on scroll
    const isNarrow = window.innerWidth < 900;
    const baseHeroX = isNarrow ? 0.0 : 1.45;
    const targetX = baseHeroX * (1 - this.scroll * 1.15) + Math.sin(this.scroll * Math.PI * 2) * (isNarrow ? 0 : 0.55);
    const targetY = 0.05 + Math.sin(this.time * 0.85) * 0.14 - this.scroll * 0.35;
    const targetScale = isNarrow ? 0.72 : 1.0 - this.scroll * 0.24;

    this.group.position.x += (targetX - this.group.position.x) * 0.08;
    this.group.position.y += (targetY - this.group.position.y) * 0.08;
    this.group.scale.setScalar(targetScale);

    // Sculpted rotation reacting to pointer + scroll + idle motion
    this.knot.rotation.y = this.time * 0.38 + this.pointer.x * 0.55 + this.scroll * Math.PI * 1.6;
    this.knot.rotation.x = this.time * 0.21 + this.pointer.y * 0.38 + this.scroll * 0.9;
    this.knot.rotation.z = Math.sin(this.time * 0.4) * 0.18;

    this.ring1.rotation.z = -this.time * 0.28 + this.scroll * 1.1;
    this.ring2.rotation.y = this.time * 0.19 - this.pointer.x * 0.3;
    this.dust.rotation.y = this.time * 0.06 + this.pointer.x * 0.12;
    this.dust.rotation.x = this.pointer.y * 0.06;

    // Subtle specular rim light orbit tracking cursor
    this.rimLight.position.x = -3.6 + this.pointer.x * 2.8;
    this.rimLight.position.y = -1.2 - this.pointer.y * 2.4;

    // Subtle camera depth breath on scroll
    this.camera.position.z = 6.2 + this.scroll * 1.5;

    this.renderer.render(this.scene, this.camera);
  }
}
