/* ============================================================================
   Cinematic 3-Phase Scroll Choreography (Lenis + ScrollTrigger synchronized)
   - Phase A (0.00–0.22): Hero modular centerpiece over materialized terrain
   - Transition 1 (0.22–0.55): Ascent into fog void with 3 floating glass monoliths
   - Transition 2 (0.55–0.78): 6 segmented architectural rings rotate & align
   - Transition 3 (0.78–1.00): Luminous vortex dive -> concentric ripple core
   Respects Calm Mode / prefers-reduced-motion gracefully.
   ============================================================================ */

export const MONOLITH_SPECS = [
  { id: "m-story", label: "PHASE 01 · STORY", target: "#story", pos: [-3.1, 4.4, -7.2] },
  { id: "m-play",  label: "LIVE · PLAYGROUND", target: "#playground", pos: [0.2, 5.1, -8.8] },
  { id: "m-graph", label: "ALL 18 · GRAPHS", target: "#graphs", pos: [3.2, 4.2, -7.5] },
];

function smoothstep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / Math.max(edge1 - edge0, 0.0001)));
  return t * t * (3 - 2 * t);
}

export function applyScrollChoreography({
  scroll,
  time,
  pointer,
  calm,
  camera,
  heroGroup,
  monolithGroup,
  monoliths,
  portalGroup,
  portalRings,
  vortexMesh,
  vortexMat,
  terrainMat,
  vortexStreaks,
}) {
  // Smooth camera transitions disabled in calm mode — keep gentle hero frame
  if (calm) {
    camera.position.set(0, 0.9, 6.8);
    camera.lookAt(0, 0.15, 0);
    if (monolithGroup) monolithGroup.visible = false;
    if (portalGroup) portalGroup.visible = false;
    if (vortexMesh) vortexMesh.visible = false;
    if (vortexStreaks) vortexStreaks.visible = false;
    return;
  }

  const t1 = smoothstep(0.16, 0.34, scroll);       // Ascent into monolith space
  const t1Out = smoothstep(0.50, 0.62, scroll);    // Fade monoliths out
  const t2 = smoothstep(0.50, 0.72, scroll);       // Portal rings rotate & align
  const t3 = smoothstep(0.72, 0.92, scroll);       // High-speed vortex dive
  const tEnd = smoothstep(0.88, 1.00, scroll);     // Top-down concentric ripple core

  // Terrain fades softly away once camera ascends into monolith void
  if (terrainMat) {
    terrainMat.uniforms.uOpacity.value = Math.max(0, 1.0 - smoothstep(0.20, 0.38, scroll));
  }

  // Hero modular centerpiece gently drifts back & tilts away as camera ascends
  if (heroGroup) {
    const heroFade = 1.0 - smoothstep(0.18, 0.38, scroll);
    heroGroup.visible = heroFade > 0.02;
    heroGroup.position.y = 0.25 + Math.sin(time * 0.75) * 0.1 - t1 * 2.2;
    heroGroup.scale.setScalar(0.95 - t1 * 0.25);
  }

  // Transition 1: Floating Glass Monoliths
  if (monolithGroup) {
    const monoVis = t1 * (1.0 - t1Out);
    monolithGroup.visible = monoVis > 0.02;
    monoliths.forEach((m, idx) => {
      const spec = MONOLITH_SPECS[idx];
      m.position.set(
        spec.pos[0],
        spec.pos[1] + Math.sin(time * 0.9 + idx * 1.9) * 0.22 - (1 - t1) * 1.6,
        spec.pos[2]
      );
      m.rotation.y = time * (0.28 + idx * 0.07) + pointer.x * 0.35;
      m.rotation.x = Math.sin(time * 0.5 + idx) * 0.14 + pointer.y * 0.2;
      m.scale.setScalar(0.45 + monoVis * 0.65);
    });
  }

  // Transition 2: Segmented Architectural Rings align into a portal tunnel
  if (portalGroup) {
    const portalVis = smoothstep(0.44, 0.58, scroll) * (1.0 - smoothstep(0.93, 1.0, scroll));
    portalGroup.visible = portalVis > 0.02;
    const alignLock = smoothstep(0.56, 0.74, scroll);
    portalRings.forEach((ring, i) => {
      const chaosAngle = (i % 2 === 0 ? 1 : -1) * (0.85 + i * 0.22) * (1 - alignLock);
      ring.rotation.x = chaosAngle * 0.65;
      ring.rotation.y = chaosAngle * 0.9 + (1 - alignLock) * Math.sin(time * 0.6 + i) * 0.25;
      ring.rotation.z = time * (0.18 + i * 0.04) * (i % 2 === 0 ? 1 : -1) * (1 - alignLock * 0.65);
      // Scale up softly as camera plunges through in Transition 3
      const zoomScale = 1.0 + t3 * (0.55 + i * 0.18);
      ring.scale.setScalar(zoomScale);
    });
  }

  // Transition 3: Vortex warp streaks + top-down concentric ripple core
  if (vortexStreaks) {
    const warp = smoothstep(0.68, 0.84, scroll) * (1.0 - smoothstep(0.92, 1.0, scroll));
    vortexStreaks.visible = warp > 0.02;
    vortexStreaks.position.z = -18 + t3 * 16 + (time * 6.0) % 4;
    vortexStreaks.rotation.z = time * 0.35;
    if (vortexStreaks.material) vortexStreaks.material.opacity = warp * 0.65;
  }

  if (vortexMesh && vortexMat) {
    const ripAlpha = smoothstep(0.80, 0.96, scroll);
    vortexMesh.visible = ripAlpha > 0.02;
    vortexMat.uniforms.uTime.value = time;
    vortexMat.uniforms.uIntensity.value = ripAlpha * 0.92;
  }

  // Continuous camera flight path across all 4 zones
  const isNarrow = window.innerWidth < 900;
  const heroX = (isNarrow ? 0.0 : 1.15) * (1 - t1);

  const camX =
    heroX +
    pointer.x * 0.85 * (1 - t3 * 0.7) +
    Math.sin(scroll * Math.PI * 2) * (1 - t2) * (isNarrow ? 0.15 : 0.35);

  const camY =
    1.15 * (1 - t1) +
    4.65 * t1 * (1 - t2) +
    0.25 * t2 * (1 - tEnd) +
    4.6 * tEnd -
    pointer.y * 0.45 * (1 - t3);

  const camZ =
    6.4 * (1 - t1) +
    (-1.4) * t1 * (1 - t2) +
    (-10.5) * t2 * (1 - t3) +
    (-22.5) * t3 * (1 - tEnd) +
    (-26.8) * tEnd;

  camera.position.x += (camX - camera.position.x) * 0.08;
  camera.position.y += (camY - camera.position.y) * 0.08;
  camera.position.z += (camZ - camera.position.z) * 0.08;

  const lookX = pointer.x * 0.4 * (1 - t3);
  const lookY = 0.25 * (1 - t1) + 4.4 * t1 * (1 - t2) + 0.0 * t2 * (1 - tEnd) + 0.0 * tEnd;
  const lookZ = 0.0 * (1 - t1) + (-8.0) * t1 * (1 - t2) + (-22.0) * t2 * (1 - tEnd) + (-28.5) * tEnd;
  camera.lookAt(lookX, lookY, lookZ);
}
