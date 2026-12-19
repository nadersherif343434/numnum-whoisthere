/* ============================================================================
   Procedural Beveled 3D Numerals (0–9) Geometry Builder
   - Zero external font files -> instant 0ms load, works offline & on GitHub Pages
   - Clean bold geometric sans contours with proper inner holes (0, 4, 6, 8, 9)
   - Extruded with smooth metallic bevels & centered at (0, 0, 0)
   ============================================================================ */

function rectPath(THREE, x, y, w, h) {
  const p = new THREE.Path();
  p.moveTo(x, y);
  p.lineTo(x + w, y);
  p.lineTo(x + w, y + h);
  p.lineTo(x, y + h);
  p.closePath();
  return p;
}

function shapeFromPoly(THREE, pts, holes = []) {
  const s = new THREE.Shape();
  s.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length; i++) s.lineTo(pts[i][0], pts[i][1]);
  s.closePath();
  for (const h of holes) {
    if (Array.isArray(h)) {
      const p = new THREE.Path();
      p.moveTo(h[0][0], h[0][1]);
      for (let i = 1; i < h.length; i++) p.lineTo(h[i][0], h[i][1]);
      p.closePath();
      s.holes.push(p);
    } else {
      s.holes.push(h);
    }
  }
  return s;
}

function makeRoundedRectShape(THREE, x, y, w, h, r) {
  const s = new THREE.Shape();
  s.moveTo(x + r, y);
  s.lineTo(x + w - r, y);
  s.quadraticCurveTo(x + w, y, x + w, y + r);
  s.lineTo(x + w, y + h - r);
  s.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  s.lineTo(x + r, y + h);
  s.quadraticCurveTo(x, y + h, x, y + h - r);
  s.lineTo(x, y + r);
  s.quadraticCurveTo(x, y, x + r, y);
  return s;
}

function makeRoundedRectPath(THREE, x, y, w, h, r) {
  const p = new THREE.Path();
  p.moveTo(x + r, y);
  p.lineTo(x + w - r, y);
  p.quadraticCurveTo(x + w, y, x + w, y + r);
  p.lineTo(x + w, y + h - r);
  p.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  p.lineTo(x + r, y + h);
  p.quadraticCurveTo(x, y + h, x, y + h - r);
  p.lineTo(x, y + r);
  p.quadraticCurveTo(x, y, x + r, y);
  return p;
}

// Each digit lives inside roughly x: [0..0.95], y: [0..1.40], stroke thickness t = 0.24
function digitShape(THREE, d) {
  const t = 0.24;
  switch (d) {
    case 0: {
      const outer = makeRoundedRectShape(THREE, 0, 0, 0.96, 1.40, 0.34);
      outer.holes.push(makeRoundedRectPath(THREE, t, t, 0.96 - 2 * t, 1.40 - 2 * t, 0.16));
      return outer;
    }
    case 1:
      return shapeFromPoly(THREE, [
        [0.06, 0.00], [0.84, 0.00], [0.84, t], [0.58, t],
        [0.58, 1.40], [0.34, 1.40], [0.06, 1.10], [0.22, 0.96],
        [0.34, 1.07], [0.34, t], [0.06, t],
      ]);
    case 2:
      return shapeFromPoly(THREE, [
        [0.02, 0.00], [0.94, 0.00], [0.94, t], [0.38, t],
        [0.94, 0.84], [0.94, 1.24], [0.76, 1.40], [0.18, 1.40],
        [0.02, 1.24], [0.02, 0.96], [0.26, 0.96], [0.26, 1.16],
        [0.70, 1.16], [0.70, 0.88], [0.02, 0.26],
      ]);
    case 3:
      return shapeFromPoly(THREE, [
        [0.04, 0.00], [0.78, 0.00], [0.94, 0.16], [0.94, 0.56],
        [0.78, 0.70], [0.94, 0.84], [0.94, 1.24], [0.78, 1.40],
        [0.04, 1.40], [0.04, 1.16], [0.70, 1.16], [0.70, 0.82],
        [0.24, 0.82], [0.24, 0.58], [0.70, 0.58], [0.70, t], [0.04, t],
      ]);
    case 4:
      return shapeFromPoly(
        THREE,
        [
          [0.58, 0.00], [0.82, 0.00], [0.82, 0.36], [0.98, 0.36],
          [0.98, 0.60], [0.82, 0.60], [0.82, 1.40], [0.54, 1.40],
          [0.00, 0.56], [0.00, 0.36], [0.58, 0.36],
        ],
        [[[0.24, 0.60], [0.58, 0.60], [0.58, 1.12]]]
      );
    case 5:
      return shapeFromPoly(THREE, [
        [0.04, 0.00], [0.78, 0.00], [0.94, 0.16], [0.94, 0.74],
        [0.78, 0.88], [0.28, 0.88], [0.28, 1.16], [0.92, 1.16],
        [0.92, 1.40], [0.04, 1.40], [0.04, 0.64], [0.70, 0.64],
        [0.70, t], [0.04, t],
      ]);
    case 6: {
      const s = makeRoundedRectShape(THREE, 0, 0, 0.94, 1.40, 0.24);
      // Cut upper-right notch cleanly
      const outer = shapeFromPoly(
        THREE,
        [
          [0.14, 0.00], [0.80, 0.00], [0.94, 0.16], [0.94, 0.70],
          [0.80, 0.84], [0.24, 0.84], [0.24, 1.16], [0.86, 1.16],
          [0.86, 1.40], [0.16, 1.40], [0.00, 1.22], [0.00, 0.16],
        ],
        [rectPath(THREE, 0.24, t, 0.46, 0.36)]
      );
      void s;
      return outer;
    }
    case 7:
      return shapeFromPoly(THREE, [
        [0.26, 0.00], [0.52, 0.00], [0.94, 1.18], [0.94, 1.40],
        [0.02, 1.40], [0.02, 1.16], [0.68, 1.16],
      ]);
    case 8: {
      const outer = makeRoundedRectShape(THREE, 0, 0, 0.94, 1.40, 0.26);
      outer.holes.push(rectPath(THREE, 0.24, 0.22, 0.46, 0.36));
      outer.holes.push(rectPath(THREE, 0.24, 0.82, 0.46, 0.36));
      return outer;
    }
    case 9:
    default:
      return shapeFromPoly(
        THREE,
        [
          [0.08, 0.00], [0.78, 0.00], [0.94, 0.16], [0.94, 1.24],
          [0.78, 1.40], [0.14, 1.40], [0.00, 1.24], [0.00, 0.70],
          [0.14, 0.56], [0.70, 0.56], [0.70, t], [0.08, t],
        ],
        [rectPath(THREE, 0.24, 0.80, 0.46, 0.36)]
      );
  }
}

export function createDigitGeometry(THREE, digit, opts = {}) {
  const shape = digitShape(THREE, digit);
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: opts.depth ?? 0.24,
    bevelEnabled: true,
    bevelThickness: opts.bevelThickness ?? 0.045,
    bevelSize: opts.bevelSize ?? 0.032,
    bevelSegments: opts.bevelSegments ?? 2,
    curveSegments: opts.curveSegments ?? 10,
  });
  geo.center();
  geo.computeVertexNormals();
  return geo;
}
