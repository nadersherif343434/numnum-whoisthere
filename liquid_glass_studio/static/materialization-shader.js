/* ============================================================================
   Custom GLSL Shaders for Igloo-Style 3D Materialization & Vortex Transitions
   - Shockwave expanding ring shader (Stage 3 radial wave)
   - Plexus-to-Solid terrain shader (Stage 2 luminous grid -> solid contours)
   - Luminous Vortex / Concentric Ripple Core shader (Transition 3 finale)
   All uniforms dynamically sync with active CSS theme variables.
   ============================================================================ */

export function createShockwaveMaterial(THREE, accentHex, accent2Hex) {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uTime: { value: 0 },
      uProgress: { value: 0 }, // 0 -> 1 across Stage 3
      uAccent: { value: new THREE.Color(accentHex) },
      uAccent2: { value: new THREE.Color(accent2Hex) },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vPos;
      void main() {
        vUv = uv;
        vPos = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uProgress;
      uniform vec3 uAccent;
      uniform vec3 uAccent2;
      varying vec2 vUv;
      varying vec3 vPos;

      void main() {
        float dist = length(vPos.xz) / 14.0;
        float wave = smoothstep(uProgress - 0.085, uProgress, dist) *
                     (1.0 - smoothstep(uProgress, uProgress + 0.04, dist));
        float innerGlow = smoothstep(uProgress - 0.22, uProgress, dist) *
                          (1.0 - smoothstep(uProgress, uProgress + 0.02, dist)) * 0.35;
        float pulse = 0.85 + 0.15 * sin(uTime * 10.0 - dist * 22.0);
        float alpha = (wave * 0.95 + innerGlow) * pulse * (1.0 - smoothstep(0.82, 1.0, uProgress));
        if (alpha < 0.01) discard;
        vec3 col = mix(uAccent2, uAccent, smoothstep(0.0, 1.0, wave));
        gl_FragColor = vec4(col * 1.45, alpha);
      }
    `,
  });
}

export function createPlexusTerrainMaterial(THREE, accentHex, accent2Hex, bgHex) {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: {
      uTime: { value: 0 },
      uWireProgress: { value: 0 }, // 0 -> 1 Stage 2 grid draw
      uShockRadius: { value: 0 },  // 0 -> 16 Stage 3 solid wave radius
      uOpacity: { value: 1.0 },
      uAccent: { value: new THREE.Color(accentHex) },
      uAccent2: { value: new THREE.Color(accent2Hex) },
      uBg: { value: new THREE.Color(bgHex) },
    },
    vertexShader: /* glsl */ `
      uniform float uTime;
      uniform float uShockRadius;
      varying vec3 vWorldPos;
      varying float vElev;

      void main() {
        vec3 pos = position;
        float r = length(pos.xz);
        float wave = sin(pos.x * 0.45 + uTime * 0.35) * cos(pos.z * 0.45 - uTime * 0.28) * 0.32;
        float ridge = smoothstep(2.0, 12.0, r) * wave * 1.25;
        pos.y += ridge;
        vElev = ridge;
        vec4 worldPos = modelMatrix * vec4(pos, 1.0);
        vWorldPos = worldPos.xyz;
        gl_Position = projectionMatrix * viewMatrix * worldPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uWireProgress;
      uniform float uShockRadius;
      uniform float uOpacity;
      uniform vec3 uAccent;
      uniform vec3 uAccent2;
      uniform vec3 uBg;
      varying vec3 vWorldPos;
      varying float vElev;

      void main() {
        float dist = length(vWorldPos.xz);
        // Radial Stage 2 reveal mask
        float wireMask = 1.0 - smoothstep(uWireProgress * 15.0 - 1.2, uWireProgress * 15.0 + 0.5, dist);
        // Crisp vector grid + glowing intersection nodes
        vec2 g = abs(fract(vWorldPos.xz * 0.9 - 0.5) - 0.5) / max(fwidth(vWorldPos.xz * 0.9), 0.001);
        float gridLine = 1.0 - min(min(g.x, g.y), 1.0);
        vec2 cell = fract(vWorldPos.xz * 0.9) - 0.5;
        float node = smoothstep(0.11, 0.03, length(cell));

        // Shockwave seam
        float edge = smoothstep(uShockRadius - 0.85, uShockRadius, dist) *
                     (1.0 - smoothstep(uShockRadius, uShockRadius + 0.45, dist));

        // Behind shockwave: solid subtle contour terrain with dissolved wireframe
        float materialized = 1.0 - smoothstep(uShockRadius - 0.6, uShockRadius + 0.35, dist);
        float contour = smoothstep(0.88, 0.98, abs(sin(vElev * 16.0)));

        // Atmospheric distance fog fade
        float fog = 1.0 - smoothstep(4.5, 15.0, dist);

        vec3 wireCol = mix(uAccent2, uAccent, 0.65) * (gridLine * 0.55 + node * 0.95);
        vec3 solidCol = mix(uBg * 1.15, uAccent * 0.22, contour * 0.45 + 0.08);
        vec3 col = mix(wireCol, solidCol + wireCol * 0.20, materialized);
        col += uAccent * edge * 1.6;

        float alphaWire = (gridLine * 0.38 + node * 0.55) * wireMask * (1.0 - materialized * 0.72);
        float alphaSolid = (0.16 + contour * 0.14) * materialized;
        float alpha = (alphaWire + alphaSolid + edge * 0.85) * fog * uOpacity;
        if (alpha < 0.01) discard;
        gl_FragColor = vec4(col, alpha);
      }
    `,
  });
}

export function createVortexRippleMaterial(THREE, accentHex, accent2Hex) {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    uniforms: {
      uTime: { value: 0 },
      uIntensity: { value: 0 }, // 0 -> 1 in Transition 3
      uAccent: { value: new THREE.Color(accentHex) },
      uAccent2: { value: new THREE.Color(accent2Hex) },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform float uIntensity;
      uniform vec3 uAccent;
      uniform vec3 uAccent2;
      varying vec2 vUv;

      void main() {
        vec2 p = vUv * 2.0 - 1.0;
        float r = length(p);
        float angle = atan(p.y, p.x);

        // Concentric top-down ripple rings + radiant core
        float ripples = sin(r * 28.0 - uTime * 3.4) * 0.5 + 0.5;
        ripples = pow(ripples, 4.0);
        float core = exp(-r * r * 14.0);
        float rays = pow(0.5 + 0.5 * sin(angle * 8.0 + uTime * 0.8 - r * 5.0), 3.0) * smoothstep(0.95, 0.2, r);
        float fade = 1.0 - smoothstep(0.55, 0.98, r);

        vec3 col = mix(uAccent2, uAccent, ripples * 0.65 + core);
        float alpha = (ripples * 0.42 + core * 0.72 + rays * 0.14) * fade * uIntensity;
        if (alpha < 0.01) discard;
        gl_FragColor = vec4(col * 1.35, alpha);
      }
    `,
  });
}
