/* ============================================================================
   Igloo-Style 3D Wireframe-to-Solid Engine & Cinematic Scroll Journey
   - Reads active CSS variables (--accent, --accent-2, --bg) dynamically
   - 0.0s -> 5.5s continuous zero-cut intro sequence:
       Stage 1 (0.0–1.0s): Atmospheric fog + micro-dot loader
       Stage 2 (1.0–2.5s): Wireframe construction + node-plexus floor grid
       Stage 3 (2.5–4.2s): Radial GLSL shockwave materialization to solid
       Stage 4 (4.2–5.5s): Cipher-scramble HUD reveal callback
   - 8 modular interactive hero segments with raycast edge highlight & telemetry
   - 3-Phase Scroll Journey: Monolith Space -> Portal Rings -> Vortex & Ripple
   - Pauses automatically when tab is hidden or while actively drawing
   ============================================================================ */

import {
  createShockwaveMaterial,
  createPlexusTerrainMaterial,
  createVortexRippleMaterial,
} from "./materialization-shader.js?v=13";
import {
  MONOLITH_SPECS,
  applyScrollChoreography,
} from "./scroll-choreography.js?v=13";
import { StartupIntro3D } from "./startup-intro-3d.js?v=13";
import { createDigitGeometry } from "./digits3d.js?v=13";

const THREE_CDN = "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js";

const SEGMENT_IDS = [
  "#01 · KNN.976",
  "#02 · RF.969",
  "#03 · PCA.50",
  "#04 · VOTE.10",
  "#05 · KM.K08",
  "#06 · SIL.105",
  "#07 · WARD.15",
  "#08 · SYS.LIVE",
];

function readThemeCSS() {
  const cs = getComputedStyle(document.documentElement);
  return {
    accent: cs.getPropertyValue("--accent").trim() || "#d2ff00",
    accent2: cs.getPropertyValue("--accent-2").trim() || "#7effa0",
    bg: cs.getPropertyValue("--bg").trim() || "#0e0f11",
    isLight: document.documentElement.getAttribute("data-theme") === "ios-frost",
  };
}

export class ForgedScene3D {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.callbacks = callbacks; // { onRevealUI(), onIntroDone(), onSegmentHover(info), onMonolithsUpdate(list) }
    this.ready = false;
    this.failed = false;
    this.calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.drawingPaused = false;
    this.hidden = document.hidden;
    this.pointer = { tx: 0, ty: 0, x: 0, y: 0, nx: 99, ny: 99 };
    this.scrollTarget = 0;
    this.scroll = 0;
    this.rafId = null;
    this.time = 0;
    this.introDone = false;
    this.intro = new StartupIntro3D({
      calm: this.calm,
      onRevealUI: () => this.callbacks.onRevealUI?.(),
      onComplete: () => {
        this.introDone = true;
        this.callbacks.onIntroDone?.();
      },
    });
    this.hoveredSeg = null;
    this.segments = [];
    this.monoliths = [];
    this.portalRings = [];

    if (!canvas) return;
    this._init();
  }

  async _init() {
    try {
      const THREE = await import(THREE_CDN);
      this.THREE = THREE;
      this.raycaster = new THREE.Raycaster();
      this.ndc = new THREE.Vector2(99, 99);

      const isMobile = window.innerWidth < 768;
      const renderer = new THREE.WebGLRenderer({
        canvas: this.canvas,
        alpha: true,
        antialias: !isMobile,
        powerPreference: "high-performance",
      });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, isMobile ? 1.5 : 2));
      renderer.setSize(window.innerWidth, window.innerHeight, false);
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.22;
      this.renderer = renderer;

      const scene = new THREE.Scene();
      const css = readThemeCSS();
      scene.fog = new THREE.FogExp2(css.bg, 0.032);
      this.scene = scene;

      const camera = new THREE.PerspectiveCamera(46, window.innerWidth / Math.max(window.innerHeight, 1), 0.1, 80);
      // Start slightly pulled back & elevated for the sweeping dolly-in
      camera.position.set(0, this.calm ? 1.15 : 2.55, this.calm ? 6.4 : 11.2);
      this.camera = camera;

      // Studio Lighting
      const ambient = new THREE.AmbientLight(0xffffff, css.isLight ? 0.85 : 0.42);
      scene.add(ambient);
      this.ambient = ambient;

      const keyLight = new THREE.DirectionalLight(css.accent, 2.8);
      keyLight.position.set(5, 5, 6);
      scene.add(keyLight);
      this.keyLight = keyLight;

      const rimLight = new THREE.PointLight(css.accent2, 16, 22);
      rimLight.position.set(-4.2, 1.8, 3.0);
      scene.add(rimLight);
      this.rimLight = rimLight;

      const coreLight = new THREE.PointLight(css.accent, 14, 12);
      coreLight.position.set(0, 0.4, 0);
      scene.add(coreLight);
      this.coreLight = coreLight;

      // ---- BACKGROUND: Sculpted Beveled 3D Digits 0–9 Floating Constellation ----
      const heroGroup = new THREE.Group();
      heroGroup.position.set(0, 0.1, 0);
      scene.add(heroGroup);
      this.heroGroup = heroGroup;
      this.activeDigitBoost = 7;

      // Wide, balanced 3D field of all 10 digits (0–9) with gentle depth layering
      const digitPlacements = [
        { d: 0, pos: [-4.6,  1.9, -2.6], rot: [ 0.12,  0.42, -0.08], scale: 0.92 },
        { d: 1, pos: [ 4.5,  2.1, -3.2], rot: [-0.08, -0.35,  0.06], scale: 0.88 },
        { d: 2, pos: [-2.8, -1.3, -2.0], rot: [ 0.16,  0.28,  0.10], scale: 0.82 },
        { d: 3, pos: [ 1.6,  2.2, -2.8], rot: [ 0.06, -0.22, -0.05], scale: 0.95 },
        { d: 4, pos: [-5.1, -0.3, -3.9], rot: [-0.10,  0.50,  0.04], scale: 0.86 },
        { d: 5, pos: [ 5.1, -0.6, -2.9], rot: [ 0.14, -0.44, -0.07], scale: 0.84 },
        { d: 6, pos: [-1.1,  2.5, -4.4], rot: [-0.06,  0.18,  0.08], scale: 0.80 },
        { d: 7, pos: [ 1.8, -0.1, -0.4], rot: [ 0.04, -0.28,  0.04], scale: 1.42 }, // signature featured 7
        { d: 8, pos: [ 3.6, -1.8, -3.8], rot: [-0.14, -0.32,  0.09], scale: 0.88 },
        { d: 9, pos: [-3.4,  0.8, -4.8], rot: [ 0.10,  0.34, -0.06], scale: 0.78 },
      ];

      digitPlacements.forEach((cfg, idx) => {
        const dGeo = createDigitGeometry(THREE, cfg.d);
        const solidMat = new THREE.MeshPhysicalMaterial({
          color: css.isLight ? 0xeef3fb : 0x161920,
          emissive: new THREE.Color(css.accent),
          emissiveIntensity: cfg.d === 7 ? 0.22 : 0.08,
          metalness: css.isLight ? 0.55 : 0.92,
          roughness: 0.16,
          clearcoat: 1.0,
          clearcoatRoughness: 0.08,
          iridescence: 0.78,
          transparent: true,
          opacity: 0.0, // materializes cleanly during Stage 2 shockwave
        });
        const mesh = new THREE.Mesh(dGeo, solidMat);
        const basePos = new THREE.Vector3(cfg.pos[0], cfg.pos[1], cfg.pos[2]);
        mesh.position.copy(basePos);
        mesh.rotation.set(cfg.rot[0], cfg.rot[1], cfg.rot[2]);
        mesh.scale.setScalar(cfg.scale);
        mesh.userData = {
          idx,
          digit: cfg.d,
          label: `#0${cfg.d} · DIGIT.${cfg.d}`,
          basePos,
          baseRot: cfg.rot,
          baseScale: cfg.scale,
          hoverBoost: 0,
        };

        // Glowing crisp geometric edges overlay
        const edgeGeo = new THREE.EdgesGeometry(dGeo, 20);
        const edgeMat = new THREE.LineBasicMaterial({
          color: css.accent,
          transparent: true,
          opacity: 0.0,
        });
        const edges = new THREE.LineSegments(edgeGeo, edgeMat);
        mesh.add(edges);
        mesh.userData.edgeMat = edgeMat;
        mesh.userData.solidMat = solidMat;

        heroGroup.add(mesh);
        this.segments.push(mesh);
      });

      // Subtle glowing ambient halo behind the floating 3D numerals (replaces old white core block)
      const haloGeo = new THREE.TorusGeometry(2.6, 0.012, 10, 120);
      const haloMat = new THREE.MeshBasicMaterial({
        color: css.accent,
        transparent: true,
        opacity: 0.24,
      });
      const haloMesh = new THREE.Mesh(haloGeo, haloMat);
      haloMesh.position.set(1.6, 0.0, -2.5);
      heroGroup.add(haloMesh);
      this.coreMesh = haloMesh;
      this.coreMat = haloMat;

      // ---- STAGE 2 & 3: Plexus Constellation Terrain & Radial Shockwave ----
      const terrainGeo = new THREE.PlaneGeometry(34, 34, isMobile ? 42 : 68, isMobile ? 42 : 68);
      terrainGeo.rotateX(-Math.PI / 2);
      const terrainMat = createPlexusTerrainMaterial(THREE, css.accent, css.accent2, css.bg);
      const terrain = new THREE.Mesh(terrainGeo, terrainMat);
      terrain.position.y = -1.65;
      scene.add(terrain);
      this.terrain = terrain;
      this.terrainMat = terrainMat;

      const shockGeo = new THREE.PlaneGeometry(32, 32, 1, 1);
      shockGeo.rotateX(-Math.PI / 2);
      const shockMat = createShockwaveMaterial(THREE, css.accent, css.accent2);
      const shockMesh = new THREE.Mesh(shockGeo, shockMat);
      shockMesh.position.y = -1.58;
      scene.add(shockMesh);
      this.shockMesh = shockMesh;
      this.shockMat = shockMat;

      // ---- TRANSITION 1: 3 Floating Crystalline / Glass Monoliths ----
      const monolithGroup = new THREE.Group();
      monolithGroup.visible = false;
      scene.add(monolithGroup);
      this.monolithGroup = monolithGroup;

      const shardGeo = new THREE.OctahedronGeometry(1.15, 0);
      shardGeo.scale(0.68, 1.55, 0.58);
      MONOLITH_SPECS.forEach((spec, idx) => {
        const mMat = new THREE.MeshPhysicalMaterial({
          color: css.isLight ? 0xe8f0ff : 0x161a24,
          emissive: new THREE.Color(idx === 1 ? css.accent2 : css.accent),
          emissiveIntensity: 0.14,
          metalness: 0.65,
          roughness: 0.12,
          clearcoat: 1.0,
          iridescence: 0.92,
          transparent: true,
          opacity: 0.86,
        });
        const m = new THREE.Mesh(shardGeo, mMat);
        const mEdge = new THREE.LineSegments(
          new THREE.EdgesGeometry(shardGeo, 12),
          new THREE.LineBasicMaterial({ color: css.accent, transparent: true, opacity: 0.72 })
        );
        m.add(mEdge);
        // Orbiting wireframe ring around each monolith
        const orbit = new THREE.Mesh(
          new THREE.TorusGeometry(1.55, 0.012, 8, 64),
          new THREE.MeshBasicMaterial({ color: css.accent2, transparent: true, opacity: 0.42 })
        );
        orbit.rotation.x = Math.PI * 0.42;
        m.add(orbit);
        m.userData = { spec, mat: mMat, edgeMat: mEdge.material, orbitMat: orbit.material };
        monolithGroup.add(m);
        this.monoliths.push(m);
      });

      // ---- TRANSITION 2: 6 Concentric Segmented Architectural Rings ----
      const portalGroup = new THREE.Group();
      portalGroup.position.set(0, 0, -21);
      portalGroup.visible = false;
      scene.add(portalGroup);
      this.portalGroup = portalGroup;

      for (let i = 0; i < 6; i++) {
        const ringHolder = new THREE.Group();
        ringHolder.position.z = -i * 1.9;
        const radius = 2.6 + i * 0.25;
        const segCount = 3 + (i % 2);
        for (let s = 0; s < segCount; s++) {
          const arcLen = (Math.PI * 2 / segCount) * 0.74;
          const arcGeo = new THREE.TorusGeometry(radius, 0.055, 10, 48, arcLen);
          const arcMat = new THREE.MeshBasicMaterial({
            color: i % 2 === 0 ? css.accent : css.accent2,
            transparent: true,
            opacity: 0.62 - i * 0.05,
          });
          const arc = new THREE.Mesh(arcGeo, arcMat);
          arc.rotation.z = (s * Math.PI * 2) / segCount;
          ringHolder.add(arc);
        }
        portalGroup.add(ringHolder);
        this.portalRings.push(ringHolder);
      }

      // ---- TRANSITION 3: High-Speed Vortex Streaks & Top-Down Ripple Core ----
      const streakCount = isMobile ? 60 : 130;
      const sPos = new Float32Array(streakCount * 3);
      for (let i = 0; i < streakCount; i++) {
        const angle = Math.random() * Math.PI * 2;
        const r = 1.4 + Math.random() * 4.8;
        sPos[i * 3] = Math.cos(angle) * r;
        sPos[i * 3 + 1] = Math.sin(angle) * r;
        sPos[i * 3 + 2] = (Math.random() - 0.5) * 18;
      }
      const sGeo = new THREE.BufferGeometry();
      sGeo.setAttribute("position", new THREE.BufferAttribute(sPos, 3));
      const sMat = new THREE.PointsMaterial({
        color: css.accent,
        size: 0.09,
        transparent: true,
        opacity: 0,
        depthWrite: false,
      });
      const vortexStreaks = new THREE.Points(sGeo, sMat);
      vortexStreaks.visible = false;
      scene.add(vortexStreaks);
      this.vortexStreaks = vortexStreaks;

      const vortexGeo = new THREE.PlaneGeometry(18, 18, 1, 1);
      vortexGeo.rotateX(-Math.PI / 2);
      const vortexMat = createVortexRippleMaterial(THREE, css.accent, css.accent2);
      const vortexMesh = new THREE.Mesh(vortexGeo, vortexMat);
      vortexMesh.position.set(0, 0, -28.5);
      vortexMesh.visible = false;
      scene.add(vortexMesh);
      this.vortexMesh = vortexMesh;
      this.vortexMat = vortexMat;

      // Ambient drifting dust
      const dCount = isMobile ? 45 : 95;
      const dPos = new Float32Array(dCount * 3);
      for (let i = 0; i < dCount; i++) {
        dPos[i * 3] = (Math.random() - 0.5) * 18;
        dPos[i * 3 + 1] = (Math.random() - 0.2) * 10;
        dPos[i * 3 + 2] = (Math.random() - 0.5) * 32;
      }
      const dGeo = new THREE.BufferGeometry();
      dGeo.setAttribute("position", new THREE.BufferAttribute(dPos, 3));
      const dMat = new THREE.PointsMaterial({
        color: css.accent,
        size: 0.036,
        transparent: true,
        opacity: 0.5,
        depthWrite: false,
      });
      const dust = new THREE.Points(dGeo, dMat);
      scene.add(dust);
      this.dust = dust;
      this.dMat = dMat;

      this._targets = {
        accent: new THREE.Color(css.accent),
        accent2: new THREE.Color(css.accent2),
        bg: new THREE.Color(css.bg),
        isLight: css.isLight,
      };

      this._bindEvents();
      this.ready = true;
      this.intro.lastNow = performance.now();
      this._startLoop();
    } catch (err) {
      this.failed = true;
      this.canvas.style.display = "none";
      console.warn("3D scene fallback:", err?.message || err);
      this.intro.forceComplete();
    }
  }

  _bindEvents() {
    window.addEventListener("resize", () => {
      if (!this.ready) return;
      const w = window.innerWidth;
      const h = Math.max(window.innerHeight, 1);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h, false);
    }, { passive: true });

    window.addEventListener("pointermove", (e) => {
      const w = Math.max(window.innerWidth, 1);
      const h = Math.max(window.innerHeight, 1);
      this.pointer.tx = (e.clientX / w - 0.5) * 2;
      this.pointer.ty = (e.clientY / h - 0.5) * 2;
      this.ndc.set((e.clientX / w) * 2 - 1, -(e.clientY / h) * 2 + 1);
    }, { passive: true });

    window.addEventListener("scroll", () => {
      const max = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      this.scrollTarget = Math.max(0, Math.min(1, window.scrollY / max));
    }, { passive: true });

    document.addEventListener("visibilitychange", () => {
      this.hidden = document.hidden;
      if (this.hidden) this._stopLoop();
      else this._startLoop();
    });
  }

  accelerateIntro() {
    this.intro?.accelerate();
  }

  skipIntro() {
    this.intro?.forceComplete();
  }

  highlightDigit(digit) {
    const d = Number(digit);
    if (Number.isNaN(d) || d < 0 || d > 9) return;
    this.activeDigitBoost = d;
    for (const seg of this.segments) {
      if (seg.userData.digit === d) {
        seg.userData.hoverBoost = 1.0;
      }
    }
  }

  setTheme(_name) {
    if (!this.ready || !this.THREE) return;
    // Slight defer so CSS variables on <html> reflect new data-theme immediately
    requestAnimationFrame(() => {
      const css = readThemeCSS();
      this._targets.accent.set(css.accent);
      this._targets.accent2.set(css.accent2);
      this._targets.bg.set(css.bg);
      this._targets.isLight = css.isLight;
      this.ambient.intensity = css.isLight ? 0.85 : 0.42;
      this.scene.fog.color.set(css.bg);
    });
  }

  setCalm(flag) {
    this.calm = Boolean(flag);
    if (this.calm) this.skipIntro();
  }

  setDrawingPaused(flag) {
    this.drawingPaused = Boolean(flag);
    if (this.drawingPaused) this._stopLoop();
    else this._startLoop();
  }

  _startLoop() {
    if (!this.ready || this.rafId !== null || this.hidden || this.drawingPaused) return;
    const tick = () => {
      if (this.hidden || this.drawingPaused) { this.rafId = null; return; }
      this.rafId = requestAnimationFrame(tick);
      this._renderFrame();
    };
    this.rafId = requestAnimationFrame(tick);
  }

  _stopLoop() {
    if (this.rafId !== null) { cancelAnimationFrame(this.rafId); this.rafId = null; }
  }

  _renderFrame() {
    const now = performance.now();
    const dt = this.calm ? 0.002 : 0.012;
    this.time += dt;

    // Smoothly damp pointer and scroll
    this.pointer.x += (this.pointer.tx - this.pointer.x) * 0.06;
    this.pointer.y += (this.pointer.ty - this.pointer.y) * 0.06;
    this.scroll += (this.scrollTarget - this.scroll) * 0.065;

    // Smoothly cross-fade all shader/material uniforms to active CSS theme
    const lf = 0.07;
    this.keyLight.color.lerp(this._targets.accent, lf);
    this.rimLight.color.lerp(this._targets.accent2, lf);
    this.coreLight.color.lerp(this._targets.accent, lf);
    this.coreMat.color.lerp(this._targets.accent, lf);
    this.dMat.color.lerp(this._targets.accent, lf);
    this.vortexStreaks.material.color.lerp(this._targets.accent, lf);

    this.terrainMat.uniforms.uAccent.value.lerp(this._targets.accent, lf);
    this.terrainMat.uniforms.uAccent2.value.lerp(this._targets.accent2, lf);
    this.terrainMat.uniforms.uBg.value.lerp(this._targets.bg, lf);
    this.terrainMat.uniforms.uTime.value = this.time;

    this.shockMat.uniforms.uAccent.value.lerp(this._targets.accent, lf);
    this.shockMat.uniforms.uAccent2.value.lerp(this._targets.accent2, lf);
    this.shockMat.uniforms.uTime.value = this.time;

    this.vortexMat.uniforms.uAccent.value.lerp(this._targets.accent, lf);
    this.vortexMat.uniforms.uAccent2.value.lerp(this._targets.accent2, lf);

    // ---- 0.0s -> 3.5s Instant 3D Startup Intro (Zero Loading Screen) ----
    const { wireP, shockP, dollyP, solidAmt, done } = this.intro.tick(now);

    this.terrainMat.uniforms.uWireProgress.value = wireP;
    this.terrainMat.uniforms.uShockRadius.value = shockP * 16.0;
    this.shockMat.uniforms.uProgress.value = shockP;
    this.shockMesh.visible = shockP > 0.005 && shockP < 0.99;

    // Sculpted 3D Digits 0–9 continuous ambient background animation + materialization
    this.coreMesh.rotation.z = this.time * 0.16;
    this.coreMesh.rotation.x = Math.sin(this.time * 0.25) * 0.28;
    this.coreMat.opacity = 0.08 + solidAmt * 0.22;

    this.heroGroup.rotation.y = this.pointer.x * 0.16 + Math.sin(this.time * 0.14) * 0.08;
    this.heroGroup.rotation.x = this.pointer.y * 0.10;

    const segTargetSolidColor = this._targets.isLight ? 0xeef3fb : 0x161920;
    for (const seg of this.segments) {
      const { basePos, baseRot, baseScale, edgeMat, solidMat, idx, digit } = seg.userData;
      const floatY = Math.sin(this.time * (0.72 + (idx % 3) * 0.16) + idx * 0.9) * 0.28;
      const floatX = Math.cos(this.time * 0.42 + idx * 1.3) * 0.14;
      const isActive = digit === this.activeDigitBoost;
      const hb = seg.userData.hoverBoost;

      seg.position.set(basePos.x + floatX, basePos.y + floatY, basePos.z);
      seg.rotation.set(
        baseRot[0] + Math.sin(this.time * 0.45 + idx) * 0.22,
        baseRot[1] + Math.sin(this.time * 0.34 + idx * 0.7) * 0.48 + (isActive ? Math.sin(this.time * 0.9) * 0.18 : 0),
        baseRot[2] + Math.cos(this.time * 0.38 + idx) * 0.10
      );
      const pulseScale = isActive ? 1.06 + Math.sin(this.time * 2.2) * 0.04 : 1.0;
      seg.scale.setScalar(baseScale * pulseScale * (1 + hb * 0.12));

      solidMat.color.lerp(new this.THREE.Color(segTargetSolidColor), lf);
      solidMat.emissive.lerp(this._targets.accent, lf);
      solidMat.opacity = solidAmt * (isActive ? 0.94 : 0.72);
      solidMat.emissiveIntensity = (isActive ? 0.26 : 0.07) + hb * 0.55;

      edgeMat.color.lerp(this._targets.accent, lf);
      edgeMat.opacity = Math.max(
        (isActive ? 0.62 : 0.28) + hb * 0.65,
        wireP * (1.0 - solidAmt * 0.52)
      );
      seg.userData.hoverBoost *= 0.93;
    }

    // Monoliths theme sync
    for (const m of this.monoliths) {
      m.userData.edgeMat.color.lerp(this._targets.accent, lf);
      m.userData.orbitMat.color.lerp(this._targets.accent2, lf);
    }

    // During instant startup intro: smooth sweeping camera dolly-in; afterward: scroll choreography
    if (!done && this.scroll < 0.04 && !this.calm) {
      const isNarrow = window.innerWidth < 900;
      const targetX = (isNarrow ? 0 : 1.15) * dollyP + this.pointer.x * 0.4;
      const startX = -1.6 * (1 - dollyP);
      this.camera.position.x = startX + targetX;
      this.camera.position.y = 2.55 * (1 - dollyP) + 1.15 * dollyP - this.pointer.y * 0.2;
      this.camera.position.z = 11.2 * (1 - dollyP) + 6.4 * dollyP;
      this.camera.lookAt(0, 0.25, 0);
    } else {
      // Scroll choreography (Hero -> Monolith Space -> Aligned Portal Rings -> Vortex & Ripple Core)
      applyScrollChoreography({
        scroll: this.scroll,
        time: this.time,
        pointer: this.pointer,
        calm: this.calm,
        camera: this.camera,
        heroGroup: this.heroGroup,
        monolithGroup: this.monolithGroup,
        monoliths: this.monoliths,
        portalGroup: this.portalGroup,
        portalRings: this.portalRings,
        vortexMesh: this.vortexMesh,
        vortexMat: this.vortexMat,
        terrainMat: this.terrainMat,
        vortexStreaks: this.vortexStreaks,
      });
    }

    this.dust.rotation.y = this.time * 0.04;

    // Raycast hover telemetry on Hero modular segments (only when in Hero zone)
    if (this.introDone && this.scroll < 0.20 && this.heroGroup.visible) {
      this.raycaster.setFromCamera(this.ndc, this.camera);
      const hits = this.raycaster.intersectObjects(this.segments, false);
      if (hits.length > 0) {
        const hit = hits[0].object;
        hit.userData.hoverBoost = 1.0;
        const proj = hit.getWorldPosition(new this.THREE.Vector3()).project(this.camera);
        const sx = (proj.x * 0.5 + 0.5) * window.innerWidth;
        const sy = (-proj.y * 0.5 + 0.5) * window.innerHeight;
        const changed = this.hoveredSeg !== hit;
        this.hoveredSeg = hit;
        this.callbacks.onSegmentHover?.({ active: true, label: hit.userData.label, x: sx, y: sy, changed });
      } else if (this.hoveredSeg) {
        this.hoveredSeg = null;
        this.callbacks.onSegmentHover?.({ active: false });
      }
    } else if (this.hoveredSeg) {
      this.hoveredSeg = null;
      this.callbacks.onSegmentHover?.({ active: false });
    }

    // Project floating monoliths to 2D screen space for "CLICK TO EXPLORE" callouts
    if (this.monolithGroup.visible && this.callbacks.onMonolithsUpdate) {
      const list = this.monoliths.map((m) => {
        const v = m.getWorldPosition(new this.THREE.Vector3()).project(this.camera);
        return {
          id: m.userData.spec.id,
          label: m.userData.spec.label,
          target: m.userData.spec.target,
          x: (v.x * 0.5 + 0.5) * window.innerWidth,
          y: (-v.y * 0.5 + 0.5) * window.innerHeight,
          visible: v.z < 1 && v.x > -0.95 && v.x < 0.95 && v.y > -0.9 && v.y < 0.9,
        };
      });
      this.callbacks.onMonolithsUpdate(list);
    } else if (this.callbacks.onMonolithsUpdate) {
      this.callbacks.onMonolithsUpdate([]);
    }

    this.renderer.render(this.scene, this.camera);
  }
}
