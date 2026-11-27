import * as THREE from 'three';
import type { BlockMaterialType, BlockRole, DamageMode, Vec3 } from './types';

export interface PolyFace {
  normal: Vec3;
  vertices: Vec3[];
  isInner: boolean;
}

export interface FracturePieceData {
  positions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array;
  innerMask: Float32Array;
  localOffset: Vec3;
  halfExtents: Vec3;
  volumeRatio: number;
  distanceFromImpact: number;
  pieceClass: 'major' | 'minor';
  contactPoints: Vec3[];
  polyFaces?: PolyFace[];
}

export interface FracturePieceSpec extends FracturePieceData {
  geometry: THREE.BufferGeometry;
}

export interface PartialCleavageSurvivorData {
  polyFaces: PolyFace[];
  halfExtents: Vec3;
  centroidOffset: Vec3;
  volumeRatio: number;
  pieceData: FracturePieceData;
}

export interface PartialCleavageData {
  kind: 'chip' | 'split';
  survivorA: PartialCleavageSurvivorData;
  survivorB?: PartialCleavageSurvivorData;
  detachedPieces: FracturePieceData[];
}

function seededRand(seed: number): () => number {
  let s = (Math.floor(seed * 2147483647) ^ 0x9e3779b9) >>> 0;
  if (s === 0) s = 0x6d2b79f5;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function spatialHash3(x: number, y: number, z: number, seed: number): number {
  const qx = Math.round(x * 1000) * 0.001;
  const qy = Math.round(y * 1000) * 0.001;
  const qz = Math.round(z * 1000) * 0.001;
  const n = Math.sin(qx * 127.1 + qy * 311.7 + qz * 74.7 + seed * 19.3) * 43758.5453123;
  return (n - Math.floor(n)) * 2 - 1;
}

function dot(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

function sub(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

function normalize(v: Vec3): Vec3 {
  const len = Math.hypot(v.x, v.y, v.z);
  if (len < 1e-8) return { x: 0, y: 1, z: 0 };
  return { x: v.x / len, y: v.y / len, z: v.z / len };
}

export function createBoxPolyhedron(hx: number, hy: number, hz: number): PolyFace[] {
  return [
    {
      normal: { x: 1, y: 0, z: 0 },
      isInner: false,
      vertices: [
        { x: hx, y: -hy, z: hz },
        { x: hx, y: -hy, z: -hz },
        { x: hx, y: hy, z: -hz },
        { x: hx, y: hy, z: hz },
      ],
    },
    {
      normal: { x: -1, y: 0, z: 0 },
      isInner: false,
      vertices: [
        { x: -hx, y: -hy, z: -hz },
        { x: -hx, y: -hy, z: hz },
        { x: -hx, y: hy, z: hz },
        { x: -hx, y: hy, z: -hz },
      ],
    },
    {
      normal: { x: 0, y: 1, z: 0 },
      isInner: false,
      vertices: [
        { x: -hx, y: hy, z: hz },
        { x: hx, y: hy, z: hz },
        { x: hx, y: hy, z: -hz },
        { x: -hx, y: hy, z: -hz },
      ],
    },
    {
      normal: { x: 0, y: -1, z: 0 },
      isInner: false,
      vertices: [
        { x: -hx, y: -hy, z: -hz },
        { x: hx, y: -hy, z: -hz },
        { x: hx, y: -hy, z: hz },
        { x: -hx, y: -hy, z: hz },
      ],
    },
    {
      normal: { x: 0, y: 0, z: 1 },
      isInner: false,
      vertices: [
        { x: -hx, y: -hy, z: hz },
        { x: hx, y: -hy, z: hz },
        { x: hx, y: hy, z: hz },
        { x: -hx, y: hy, z: hz },
      ],
    },
    {
      normal: { x: 0, y: 0, z: -1 },
      isInner: false,
      vertices: [
        { x: hx, y: -hy, z: -hz },
        { x: -hx, y: -hy, z: -hz },
        { x: -hx, y: hy, z: -hz },
        { x: hx, y: hy, z: -hz },
      ],
    },
  ];
}

function dedupePoints3D(pts: Vec3[], eps = 1e-4): Vec3[] {
  const out: Vec3[] = [];
  const eps2 = eps * eps;
  for (const p of pts) {
    let dup = false;
    for (const q of out) {
      const dx = p.x - q.x;
      const dy = p.y - q.y;
      const dz = p.z - q.z;
      if (dx * dx + dy * dy + dz * dz < eps2) {
        dup = true;
        break;
      }
    }
    if (!dup) out.push(p);
  }
  return out;
}

/**
 * Clips a convex polyhedron against the half-space dot(p, planeNormal) <= planeDist.
 * Returns null if the polyhedron is completely clipped away.
 */
export function clipConvexPolyhedron(
  faces: PolyFace[],
  planeNormal: Vec3,
  planeDist: number,
  markCapInner = true,
): PolyFace[] | null {
  const n = normalize(planeNormal);
  const eps = 1e-5;
  const outFaces: PolyFace[] = [];
  const capPoints: Vec3[] = [];
  let anyInside = false;
  let anyClipped = false;

  for (const face of faces) {
    const verts = face.vertices;
    if (verts.length < 3) continue;

    const dists = verts.map((v) => dot(v, n) - planeDist);
    const newVerts: Vec3[] = [];

    for (let i = 0; i < verts.length; i++) {
      const cur = verts[i];
      const next = verts[(i + 1) % verts.length];
      const dCur = dists[i];
      const dNext = dists[(i + 1) % verts.length];

      const curIn = dCur <= eps;
      const nextIn = dNext <= eps;

      if (curIn) {
        anyInside = true;
        newVerts.push(cur);
      } else {
        anyClipped = true;
      }

      if (curIn !== nextIn) {
        const denom = dCur - dNext;
        const t = Math.abs(denom) > 1e-8 ? dCur / denom : 0.5;
        const inter: Vec3 = {
          x: cur.x + (next.x - cur.x) * t,
          y: cur.y + (next.y - cur.y) * t,
          z: cur.z + (next.z - cur.z) * t,
        };
        newVerts.push(inter);
        capPoints.push(inter);
      } else if (Math.abs(dCur) <= eps) {
        capPoints.push(cur);
      }
    }

    const cleaned = dedupePoints3D(newVerts, 1e-4);
    if (cleaned.length >= 3) {
      outFaces.push({
        normal: face.normal,
        vertices: cleaned,
        isInner: face.isInner,
      });
    }
  }

  if (!anyInside || outFaces.length === 0) return null;

  if (anyClipped) {
    const uniqueCap = dedupePoints3D(capPoints, 1e-4);
    if (uniqueCap.length >= 3) {
      // Build orthonormal 2D frame on cap plane to sort CCW around n
      const ref: Vec3 = Math.abs(n.y) < 0.9 ? { x: 0, y: 1, z: 0 } : { x: 1, y: 0, z: 0 };
      const uAxis = normalize(cross(ref, n));
      const vAxis = cross(n, uAxis);

      const cx = uniqueCap.reduce((s, p) => s + p.x, 0) / uniqueCap.length;
      const cy = uniqueCap.reduce((s, p) => s + p.y, 0) / uniqueCap.length;
      const cz = uniqueCap.reduce((s, p) => s + p.z, 0) / uniqueCap.length;

      uniqueCap.sort((a, b) => {
        const da = { x: a.x - cx, y: a.y - cy, z: a.z - cz };
        const db = { x: b.x - cx, y: b.y - cy, z: b.z - cz };
        const angA = Math.atan2(dot(da, vAxis), dot(da, uAxis));
        const angB = Math.atan2(dot(db, vAxis), dot(db, uAxis));
        return angA - angB;
      });

      outFaces.push({
        normal: n,
        vertices: uniqueCap,
        isInner: markCapInner,
      });
    }
  }

  return outFaces.length >= 4 ? outFaces : null;
}

export interface Point2D {
  u: number;
  v: number;
}

/**
 * Clips a 2D convex polygon against half-plane dot(p, n) <= dist.
 */
export function clipPolygon2D(poly: Point2D[], nu: number, nv: number, dist: number): Point2D[] {
  if (poly.length < 3) return [];
  const eps = 1e-5;
  const out: Point2D[] = [];

  for (let i = 0; i < poly.length; i++) {
    const cur = poly[i];
    const next = poly[(i + 1) % poly.length];
    const dCur = cur.u * nu + cur.v * nv - dist;
    const dNext = next.u * nu + next.v * nv - dist;
    const curIn = dCur <= eps;
    const nextIn = dNext <= eps;

    if (curIn) out.push(cur);
    if (curIn !== nextIn) {
      const denom = dCur - dNext;
      const t = Math.abs(denom) > 1e-8 ? dCur / denom : 0.5;
      out.push({
        u: cur.u + (next.u - cur.u) * t,
        v: cur.v + (next.v - cur.v) * t,
      });
    }
  }

  // Dedupe nearby points
  const cleaned: Point2D[] = [];
  for (const p of out) {
    const last = cleaned[cleaned.length - 1];
    if (!last || Math.hypot(p.u - last.u, p.v - last.v) > 1e-4) {
      cleaned.push(p);
    }
  }
  if (
    cleaned.length > 2 &&
    Math.hypot(cleaned[0].u - cleaned[cleaned.length - 1].u, cleaned[0].v - cleaned[cleaned.length - 1].v) < 1e-4
  ) {
    cleaned.pop();
  }
  return cleaned.length >= 3 ? cleaned : [];
}

function extrude2DPolygonToPolyFaces(
  poly: Point2D[],
  thinAxis: 0 | 1 | 2,
  uAxis: 0 | 1 | 2,
  vAxis: 0 | 1 | 2,
  halfThick: number,
): PolyFace[] {
  const toVec3 = (u: number, v: number, t: number): Vec3 => {
    const arr = [0, 0, 0];
    arr[uAxis] = u;
    arr[vAxis] = v;
    arr[thinAxis] = t;
    return { x: arr[0], y: arr[1], z: arr[2] };
  };

  // Ensure CCW winding in (u, v)
  let area = 0;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i];
    const b = poly[(i + 1) % poly.length];
    area += a.u * b.v - b.u * a.v;
  }
  const ordered = area >= 0 ? poly : [...poly].reverse();

  const frontVerts = ordered.map((p) => toVec3(p.u, p.v, halfThick));
  const backVerts = [...ordered].reverse().map((p) => toVec3(p.u, p.v, -halfThick));

  const fNormal = normalize(
    cross(sub(frontVerts[1], frontVerts[0]), sub(frontVerts[2], frontVerts[0])),
  );
  const bNormal = { x: -fNormal.x, y: -fNormal.y, z: -fNormal.z };

  const faces: PolyFace[] = [
    { normal: fNormal, vertices: frontVerts, isInner: false },
    { normal: bNormal, vertices: backVerts, isInner: false },
  ];

  // Side fractured edge faces -> marked isInner = true for bright crystal edge glint!
  for (let i = 0; i < ordered.length; i++) {
    const a = ordered[i];
    const b = ordered[(i + 1) % ordered.length];
    const p0 = toVec3(a.u, a.v, -halfThick);
    const p1 = toVec3(b.u, b.v, -halfThick);
    const p2 = toVec3(b.u, b.v, halfThick);
    const p3 = toVec3(a.u, a.v, halfThick);
    const sideNormal = normalize(cross(sub(p1, p0), sub(p2, p0)));
    faces.push({
      normal: sideNormal,
      vertices: [p0, p1, p2, p3],
      isInner: true,
    });
  }

  return faces;
}

function finalizeFacesToPieceData(
  faces: PolyFace[],
  parentHalfExtents: Vec3,
  localImpact: Vec3,
  material: BlockMaterialType,
  grainAxis: 0 | 1 | 2,
  seed: number,
): FracturePieceData | null {
  // Compute centroid and bounding box
  let minX = Infinity,
    minY = Infinity,
    minZ = Infinity;
  let maxX = -Infinity,
    maxY = -Infinity,
    maxZ = -Infinity;
  let sumX = 0,
    sumY = 0,
    sumZ = 0;
  let vertCount = 0;

  for (const f of faces) {
    for (const v of f.vertices) {
      sumX += v.x;
      sumY += v.y;
      sumZ += v.z;
      vertCount++;
      if (v.x < minX) minX = v.x;
      if (v.y < minY) minY = v.y;
      if (v.z < minZ) minZ = v.z;
      if (v.x > maxX) maxX = v.x;
      if (v.y > maxY) maxY = v.y;
      if (v.z > maxZ) maxZ = v.z;
    }
  }
  if (vertCount < 4) return null;

  const sx = (maxX - minX) * 0.5;
  const sy = (maxY - minY) * 0.5;
  const sz = (maxZ - minZ) * 0.5;
  const minDim = material === 'glass' ? 0.008 : 0.032;
  if (sx < minDim || sy < minDim || sz < minDim) return null;

  const cx = sumX / vertCount;
  const cy = sumY / vertCount;
  const cz = sumZ / vertCount;

  if (faces.length === 0) return null;

  const perturbVertex = (v: Vec3, isInnerFace: boolean): Vec3 => {
    if (material === 'glass') {
      return { x: v.x - cx, y: v.y - cy, z: v.z - cz };
    }
    // Check if vertex lies strictly on original exterior boundary
    const nearExtX = Math.abs(Math.abs(v.x) - parentHalfExtents.x) < 0.008;
    const nearExtY = Math.abs(Math.abs(v.y) - parentHalfExtents.y) < 0.008;
    const nearExtZ = Math.abs(Math.abs(v.z) - parentHalfExtents.z) < 0.008;
    const isCorner = (nearExtX ? 1 : 0) + (nearExtY ? 1 : 0) + (nearExtZ ? 1 : 0) >= 2;
    if (isCorner && !isInnerFace) {
      return { x: v.x - cx, y: v.y - cy, z: v.z - cz };
    }

    const h1 = spatialHash3(v.x, v.y, v.z, seed);
    const h2 = spatialHash3(v.y, v.z, v.x, seed + 13);
    const h3 = spatialHash3(v.z, v.x, v.y, seed + 29);

    if (material === 'wood') {
      // Keep exterior plank boundaries crisp; splinter only along cut faces along the wood grain axis
      const grainJitter = isInnerFace ? Math.min(0.11, Math.max(sx, sy, sz) * 0.17) : 0;
      const perpJitter = isInnerFace ? Math.min(0.019, Math.min(sx, sy, sz) * 0.09) : 0;
      return {
        x: v.x - cx + (grainAxis === 0 ? (nearExtX ? 0 : h1 * grainJitter) : nearExtX ? 0 : h1 * perpJitter),
        y: v.y - cy + (grainAxis === 1 ? (nearExtY ? 0 : h2 * grainJitter) : nearExtY ? 0 : h2 * perpJitter),
        z: v.z - cz + (grainAxis === 2 ? (nearExtZ ? 0 : h3 * grainJitter) : nearExtZ ? 0 : h3 * perpJitter),
      };
    }

    // Stone / metal: conchoidal cleavage relief on inner cuts while preserving outer masonry corners
    const rockAmp = isInnerFace ? Math.min(0.036, Math.min(sx, sy, sz) * 0.16) : 0;
    return {
      x: v.x - cx + (nearExtX ? 0 : h1 * rockAmp),
      y: v.y - cy + (nearExtY ? 0 : h2 * rockAmp),
      z: v.z - cz + (nearExtZ ? 0 : h3 * rockAmp),
    };
  };

  const computeUV = (vx: number, vy: number, vz: number, nx: number, ny: number, nz: number): [number, number] => {
    const wx = vx + cx;
    const wy = vy + cy;
    const wz = vz + cz;
    const absNx = Math.abs(nx);
    const absNy = Math.abs(ny);
    const absNz = Math.abs(nz);
    if (absNy >= absNx && absNy >= absNz) {
      return [wx * 0.55 + 0.5, wz * 0.55 + 0.5];
    } else if (absNx >= absNz) {
      return [wz * 0.55 + 0.5, wy * 0.55 + 0.5];
    }
    return [wx * 0.55 + 0.5, wy * 0.55 + 0.5];
  };

  const posOut: number[] = [];
  const nrmOut: number[] = [];
  const uvOut: number[] = [];
  const maskOut: number[] = [];

  const pushTri = (a: Vec3, b: Vec3, c: Vec3, fallbackN: Vec3, ma: number, mb: number, mc: number) => {
    const e1 = sub(b, a);
    const e2 = sub(c, a);
    let fn = cross(e1, e2);
    const fnLen = Math.hypot(fn.x, fn.y, fn.z);
    if (fnLen < 1e-7) {
      fn = fallbackN;
    } else {
      fn = { x: fn.x / fnLen, y: fn.y / fnLen, z: fn.z / fnLen };
      if (dot(fn, fallbackN) < 0) {
        fn = { x: -fn.x, y: -fn.y, z: -fn.z };
      }
    }
    const verts = [a, b, c];
    const masks = [ma, mb, mc];
    for (let k = 0; k < 3; k++) {
      const tv = verts[k];
      posOut.push(tv.x, tv.y, tv.z);
      nrmOut.push(fn.x, fn.y, fn.z);
      const [u, v] = computeUV(tv.x, tv.y, tv.z, fn.x, fn.y, fn.z);
      uvOut.push(u, v);
      maskOut.push(masks[k]);
    }
  };

  for (const f of faces) {
    if (f.vertices.length < 3) continue;
    const rawVerts = f.vertices;
    const perturbed = rawVerts.map((v) => perturbVertex(v, f.isInner));

    // Subdivide inner fracture faces into stepped rock terraces or grain-ribbed timber fibers (NO single-cone tents!)
    if (f.isInner && material !== 'glass' && rawVerts.length >= 3) {
      let rcx = 0,
        rcy = 0,
        rcz = 0;
      for (const rv of rawVerts) {
        rcx += rv.x;
        rcy += rv.y;
        rcz += rv.z;
      }
      rcx /= rawVerts.length;
      rcy /= rawVerts.length;
      rcz /= rawVerts.length;

      let fcx = 0,
        fcy = 0,
        fcz = 0;
      for (const pv of perturbed) {
        fcx += pv.x;
        fcy += pv.y;
        fcz += pv.z;
      }
      fcx /= perturbed.length;
      fcy /= perturbed.length;
      fcz /= perturbed.length;

      const ch = spatialHash3(fcx + cx, fcy + cy, fcz + cz, seed + 41);
      const ch2 = spatialHash3(fcy + cy, fcz + cz, fcx + cx, seed + 79);
      const minPieceDim = Math.min(sx, sy, sz);
      const maxPieceDim = Math.max(sx, sy, sz);

      // Keep center flush/slightly recessed rather than extruding an artificial pyramid spike
      let apexOffsetN = (ch * 0.5 - 0.18) * Math.min(0.020, minPieceDim * 0.12);
      let apexGrain = 0;
      const nArr = [Math.abs(f.normal.x), Math.abs(f.normal.y), Math.abs(f.normal.z)];
      const isEndBreak = nArr[grainAxis] > 0.42;
      if (material === 'wood') {
        apexOffsetN = ch * Math.min(0.010, minPieceDim * 0.065);
        // Protruding fibrous heartwood spear on cross-grain timber fractures
        apexGrain = isEndBreak ? (ch2 * 0.65 + (ch >= 0 ? 0.35 : -0.35)) * Math.min(0.075, maxPieceDim * 0.115) : 0;
      } else if (material === 'metal') {
        apexOffsetN = ch * Math.min(0.014, minPieceDim * 0.095);
      }

      const apex: Vec3 = {
        x: fcx + f.normal.x * apexOffsetN + (grainAxis === 0 ? apexGrain : 0),
        y: fcy + f.normal.y * apexOffsetN + (grainAxis === 1 ? apexGrain : 0),
        z: fcz + f.normal.z * apexOffsetN + (grainAxis === 2 ? apexGrain : 0),
      };

      // Build inner bevel ring at ~56% toward centroid with fibrous alternating sawteeth or conchoidal stepped rock planes
      const innerRing: Vec3[] = [];
      const innerMasks: number[] = [];
      for (let i = 0; i < rawVerts.length; i++) {
        const rv = rawVerts[i];
        const rx = rcx + (rv.x - rcx) * 0.56;
        const ry = rcy + (rv.y - rcy) * 0.56;
        const rz = rcz + (rv.z - rcz) * 0.56;
        const irH = spatialHash3(rx, ry, rz, seed + 113 + i * 7);
        const saw = i % 2 === 0 ? 1.0 : -0.92;
        const irStep =
          material === 'wood'
            ? irH * Math.min(0.011, minPieceDim * 0.068)
            : (irH * 0.62 - 0.14) * Math.min(0.024, minPieceDim * 0.13);
        const irGrain =
          material === 'wood' && isEndBreak
            ? (0.55 * saw + 0.45 * irH) * Math.min(0.088, maxPieceDim * 0.125)
            : 0;
        const baseI = perturbVertex({ x: rx, y: ry, z: rz }, true);
        innerRing.push({
          x: baseI.x + f.normal.x * irStep + (grainAxis === 0 ? irGrain : 0),
          y: baseI.y + f.normal.y * irStep + (grainAxis === 1 ? irGrain : 0),
          z: baseI.z + f.normal.z * irStep + (grainAxis === 2 ? irGrain : 0),
        });
        // Encode inner relief contrast in [0.58..1.0]: protruding teeth/ridges bright (~0.95), recessed pockets darker (~0.62)
        const reliefContrast = material === 'wood'
          ? (isEndBreak ? (saw > 0 ? 0.96 : 0.64) : 0.78 + irH * 0.16)
          : (0.76 + irH * 0.20);
        innerMasks.push(Math.max(0.58, Math.min(1.0, reliefContrast)));
      }

      const ridgeMask = Math.max(0.62, Math.min(1.0, 0.80 + ch * 0.18));
      for (let i = 0; i < rawVerts.length; i++) {
        const nextIdx = (i + 1) % rawVerts.length;
        const rA = rawVerts[i];
        const rB = rawVerts[nextIdx];
        const rawMid: Vec3 = {
          x: (rA.x + rB.x) * 0.5,
          y: (rA.y + rB.y) * 0.5,
          z: (rA.z + rB.z) * 0.5,
        };
        const pMid = perturbVertex(rawMid, true);
        const irA = innerRing[i];
        const irB = innerRing[nextIdx];
        const imA = innerMasks[i];
        const imB = innerMasks[nextIdx];

        pushTri(irA, perturbed[i], pMid, f.normal, imA, 0.72, 0.90);
        pushTri(irA, pMid, irB, f.normal, imA, 0.90, imB);
        pushTri(irB, pMid, perturbed[nextIdx], f.normal, imB, 0.90, 0.72);
        pushTri(apex, irA, irB, f.normal, ridgeMask, imA, imB);
      }
      continue;
    }

    const v0 = perturbed[0];
    const baseMask = f.isInner ? 1.0 : 0.0;
    for (let i = 1; i < perturbed.length - 1; i++) {
      pushTri(v0, perturbed[i], perturbed[i + 1], f.normal, baseMask, baseMask, baseMask);
    }
  }

  const mIdx = maskOut.length;
  if (mIdx === 0) return null;

  const positions = new Float32Array(posOut);
  const normals = new Float32Array(nrmOut);
  const uvs = new Float32Array(uvOut);
  const innerMask = new Float32Array(maskOut);

  const parentVol = Math.max(0.01, parentHalfExtents.x * parentHalfExtents.y * parentHalfExtents.z * 8);
  const pieceVol = Math.min(parentVol, sx * sy * sz * 5.2);
  const volumeRatio = Math.max(0.03, Math.min(0.88, pieceVol / parentVol));
  const distImpact = Math.hypot(cx - localImpact.x, cy - localImpact.y, cz - localImpact.z);

  // Extract 6..12 compact convex hull extreme contact vertices in piece-local centroid space
  const contactPoints: Vec3[] = [];
  for (let i = 0; i < posOut.length; i += 3) {
    const px = posOut[i];
    const py = posOut[i + 1];
    const pz = posOut[i + 2];
    let dup = false;
    for (let k = 0; k < contactPoints.length; k++) {
      const c = contactPoints[k];
      const dx = c.x - px;
      const dy = c.y - py;
      const dz = c.z - pz;
      if (dx * dx + dy * dy + dz * dz < 1e-4) {
        dup = true;
        break;
      }
    }
    if (!dup) {
      contactPoints.push({ x: px, y: py, z: pz });
    }
  }
  if (contactPoints.length > 10) {
    // Select extreme vertices along 14 well-distributed hull directions for compact O(1) XPBD contacts
    const dirs: Vec3[] = [
      { x: 1, y: 0, z: 0 },
      { x: -1, y: 0, z: 0 },
      { x: 0, y: 1, z: 0 },
      { x: 0, y: -1, z: 0 },
      { x: 0, y: 0, z: 1 },
      { x: 0, y: 0, z: -1 },
      { x: 1, y: 1, z: 1 },
      { x: -1, y: 1, z: 1 },
      { x: 1, y: -1, z: 1 },
      { x: -1, y: -1, z: 1 },
      { x: 1, y: 1, z: -1 },
      { x: -1, y: 1, z: -1 },
      { x: 1, y: -1, z: -1 },
      { x: -1, y: -1, z: -1 },
    ];
    const picked: Vec3[] = [];
    for (const d of dirs) {
      let best = contactPoints[0];
      let bestDot = -Infinity;
      for (const c of contactPoints) {
        const val = c.x * d.x + c.y * d.y + c.z * d.z;
        if (val > bestDot) {
          bestDot = val;
          best = c;
        }
      }
      if (!picked.includes(best)) {
        picked.push(best);
        if (picked.length >= 10) break;
      }
    }
    contactPoints.length = 0;
    for (const p of picked) contactPoints.push(p);
  }

  return {
    positions,
    normals,
    uvs,
    innerMask,
    localOffset: { x: cx, y: cy, z: cz },
    halfExtents: { x: sx, y: sy, z: sz },
    volumeRatio,
    distanceFromImpact: distImpact,
    pieceClass: volumeRatio >= 0.085 ? 'major' : 'minor',
    contactPoints,
    polyFaces: recenterPolyFaces(faces, { x: cx, y: cy, z: cz }),
  };
}

function generateGlassFractureData(
  halfExtents: Vec3,
  localImpact: Vec3,
  seed: number,
): FracturePieceData[] {
  const rand = seededRand(seed);
  // Pick thinnest dimension as the pane thickness axis
  const dims = [halfExtents.x, halfExtents.y, halfExtents.z];
  let thinAxis: 0 | 1 | 2 = 0;
  if (dims[1] < dims[thinAxis]) thinAxis = 1;
  if (dims[2] < dims[thinAxis]) thinAxis = 2;

  const uAxis = ((thinAxis + 1) % 3) as 0 | 1 | 2;
  const vAxis = ((thinAxis + 2) % 3) as 0 | 1 | 2;
  const hu = dims[uAxis];
  const hv = dims[vAxis];
  const hThick = dims[thinAxis];

  const impArr = [localImpact.x, localImpact.y, localImpact.z];
  const impU = Math.max(-hu * 0.9, Math.min(hu * 0.9, impArr[uAxis]));
  const impV = Math.max(-hv * 0.9, Math.min(hv * 0.9, impArr[vAxis]));

  // 4 concentric spiderweb shatter rings (ultra-fine impact rosette + core + mid + outer) radiating from impact point
  const seeds: Point2D[] = [];
  const rosetteRays = 3;
  const coreRays = 5;
  const midRays = 7;
  const outerRays = 8;
  const maxSpan = Math.hypot(hu, hv);

  for (let i = 0; i < rosetteRays; i++) {
    const ang = (i / rosetteRays) * Math.PI * 2 + (rand() - 0.5) * 0.28;
    const r = maxSpan * (0.04 + rand() * 0.055);
    seeds.push({
      u: Math.max(-hu * 0.94, Math.min(hu * 0.94, impU + Math.cos(ang) * r)),
      v: Math.max(-hv * 0.94, Math.min(hv * 0.94, impV + Math.sin(ang) * r)),
    });
  }
  for (let i = 0; i < coreRays; i++) {
    const ang = (i / coreRays) * Math.PI * 2 + 0.31 + (rand() - 0.5) * 0.34;
    const r = maxSpan * (0.11 + rand() * 0.09);
    seeds.push({
      u: Math.max(-hu * 0.95, Math.min(hu * 0.95, impU + Math.cos(ang) * r)),
      v: Math.max(-hv * 0.95, Math.min(hv * 0.95, impV + Math.sin(ang) * r)),
    });
  }
  for (let i = 0; i < midRays; i++) {
    const ang = (i / midRays) * Math.PI * 2 + 0.24 + (rand() - 0.5) * 0.42;
    const r = maxSpan * (0.26 + rand() * 0.20);
    seeds.push({
      u: Math.max(-hu * 0.95, Math.min(hu * 0.95, impU + Math.cos(ang) * r)),
      v: Math.max(-hv * 0.95, Math.min(hv * 0.95, impV + Math.sin(ang) * r)),
    });
  }
  for (let i = 0; i < outerRays; i++) {
    const ang = (i / outerRays) * Math.PI * 2 + 0.52 + (rand() - 0.5) * 0.48;
    const r = maxSpan * (0.52 + rand() * 0.42);
    seeds.push({
      u: Math.max(-hu * 0.96, Math.min(hu * 0.96, impU + Math.cos(ang) * r)),
      v: Math.max(-hv * 0.96, Math.min(hv * 0.96, impV + Math.sin(ang) * r)),
    });
  }

  const baseRect: Point2D[] = [
    { u: -hu, v: -hv },
    { u: hu, v: -hv },
    { u: hu, v: hv },
    { u: -hu, v: hv },
  ];

  const pieces: FracturePieceData[] = [];
  for (let i = 0; i < seeds.length; i++) {
    const s = seeds[i];
    let poly = baseRect;
    for (let j = 0; j < seeds.length; j++) {
      if (i === j) continue;
      const o = seeds[j];
      const du = o.u - s.u;
      const dv = o.v - s.v;
      const len = Math.hypot(du, dv);
      if (len < 1e-4) continue;
      const nu = du / len;
      const nv = dv / len;
      const midU = (s.u + o.u) * 0.5;
      const midV = (s.v + o.v) * 0.5;
      const dist = midU * nu + midV * nv;
      poly = clipPolygon2D(poly, nu, nv, dist);
      if (poly.length < 3) break;
    }
    if (poly.length < 3) continue;

    const faces = extrude2DPolygonToPolyFaces(poly, thinAxis, uAxis, vAxis, hThick * 0.96);
    const data = finalizeFacesToPieceData(
      faces,
      halfExtents,
      localImpact,
      'glass',
      thinAxis,
      seed + i * 31,
    );
    if (data) pieces.push(data);
  }

  return pieces;
}

function generate3DVoronoiFractureData(
  halfExtents: Vec3,
  material: 'wood' | 'stone' | 'metal',
  localImpact: Vec3,
  seed: number,
): FracturePieceData[] {
  const rand = seededRand(seed);
  const dims = [halfExtents.x, halfExtents.y, halfExtents.z];
  let grainAxis: 0 | 1 | 2 = 0;
  if (dims[1] > dims[grainAxis]) grainAxis = 1;
  if (dims[2] > dims[grainAxis]) grainAxis = 2;

  const vol = dims[0] * dims[1] * dims[2] * 8;
  const siteCount =
    material === 'wood'
      ? Math.min(12, Math.max(8, Math.round(7 + vol * 0.42)))
      : Math.min(13, Math.max(8, Math.round(8 + vol * 0.38)));

  const imp: Vec3 = {
    x: Math.max(-halfExtents.x * 0.9, Math.min(halfExtents.x * 0.9, localImpact.x)),
    y: Math.max(-halfExtents.y * 0.9, Math.min(halfExtents.y * 0.9, localImpact.y)),
    z: Math.max(-halfExtents.z * 0.9, Math.min(halfExtents.z * 0.9, localImpact.z)),
  };

  const sites: Vec3[] = [];
  for (let i = 0; i < siteCount; i++) {
    const nearImpact = i < Math.ceil(siteCount * 0.55);
    if (material === 'wood') {
      // Anisotropic Voronoi metric: tight splits perpendicular to grain, elongated along grain!
      const spreadAlong = nearImpact ? 0.45 : 0.92;
      const spreadCross = nearImpact ? 0.42 : 0.88;
      const sx =
        grainAxis === 0
          ? imp.x * (nearImpact ? 0.7 : 0.15) + (rand() * 2 - 1) * halfExtents.x * spreadAlong
          : imp.x * (nearImpact ? 0.6 : 0.1) + (rand() * 2 - 1) * halfExtents.x * spreadCross;
      const sy =
        grainAxis === 1
          ? imp.y * (nearImpact ? 0.7 : 0.15) + (rand() * 2 - 1) * halfExtents.y * spreadAlong
          : imp.y * (nearImpact ? 0.6 : 0.1) + (rand() * 2 - 1) * halfExtents.y * spreadCross;
      const sz =
        grainAxis === 2
          ? imp.z * (nearImpact ? 0.7 : 0.15) + (rand() * 2 - 1) * halfExtents.z * spreadAlong
          : imp.z * (nearImpact ? 0.6 : 0.1) + (rand() * 2 - 1) * halfExtents.z * spreadCross;
      sites.push({
        x: Math.max(-halfExtents.x * 0.92, Math.min(halfExtents.x * 0.92, sx)),
        y: Math.max(-halfExtents.y * 0.92, Math.min(halfExtents.y * 0.92, sy)),
        z: Math.max(-halfExtents.z * 0.92, Math.min(halfExtents.z * 0.92, sz)),
      });
    } else {
      // Stone: dense angular rubble clustered near impact, larger boulders farther out
      const rScale = nearImpact ? 0.48 : 0.92;
      const centerMix = nearImpact ? 0.72 : 0.12;
      sites.push({
        x: Math.max(
          -halfExtents.x * 0.92,
          Math.min(halfExtents.x * 0.92, imp.x * centerMix + (rand() * 2 - 1) * halfExtents.x * rScale),
        ),
        y: Math.max(
          -halfExtents.y * 0.92,
          Math.min(halfExtents.y * 0.92, imp.y * centerMix + (rand() * 2 - 1) * halfExtents.y * rScale),
        ),
        z: Math.max(
          -halfExtents.z * 0.92,
          Math.min(halfExtents.z * 0.92, imp.z * centerMix + (rand() * 2 - 1) * halfExtents.z * rScale),
        ),
      });
    }
  }

  // Metric scaling for anisotropic wood fracture planes
  const metricScale: Vec3 =
    material === 'wood'
      ? {
          x: grainAxis === 0 ? 0.28 : 1.0,
          y: grainAxis === 1 ? 0.28 : 1.0,
          z: grainAxis === 2 ? 0.28 : 1.0,
        }
      : { x: 1, y: 1, z: 1 };

  const baseBox = createBoxPolyhedron(halfExtents.x, halfExtents.y, halfExtents.z);
  const pieces: FracturePieceData[] = [];

  for (let i = 0; i < sites.length; i++) {
    const s = sites[i];
    let cell: PolyFace[] | null = baseBox;

    for (let j = 0; j < sites.length; j++) {
      if (i === j || !cell) continue;
      const o = sites[j];
      const rawDiff = {
        x: (o.x - s.x) * metricScale.x,
        y: (o.y - s.y) * metricScale.y,
        z: (o.z - s.z) * metricScale.z,
      };
      const len = Math.hypot(rawDiff.x, rawDiff.y, rawDiff.z);
      if (len < 1e-4) continue;
      const planeNormal = { x: rawDiff.x / len, y: rawDiff.y / len, z: rawDiff.z / len };
      const mid = {
        x: (s.x + o.x) * 0.5,
        y: (s.y + o.y) * 0.5,
        z: (s.z + o.z) * 0.5,
      };
      const planeDist = dot(mid, planeNormal);
      cell = clipConvexPolyhedron(cell, planeNormal, planeDist, true);
    }

    if (!cell) continue;
    const data = finalizeFacesToPieceData(
      cell,
      halfExtents,
      imp,
      material,
      grainAxis,
      seed + i * 53,
    );
    if (data) pieces.push(data);
  }

  return pieces;
}

export function generateMetalTearFractureData(
  halfExtents: Vec3,
  localImpact: Vec3,
  seed = 1,
): FracturePieceData[] {
  const rand = seededRand(seed * 41 + 19);
  const hx = Math.max(0.08, halfExtents.x);
  const hy = Math.max(0.08, halfExtents.y);
  const hz = Math.max(0.08, halfExtents.z);
  const totalVol = 8 * hx * hy * hz;
  const imp: Vec3 = {
    x: Math.max(-hx, Math.min(hx, localImpact.x)),
    y: Math.max(-hy, Math.min(hy, localImpact.y)),
    z: Math.max(-hz, Math.min(hz, localImpact.z)),
  };

  // Determine primary & secondary span axes so strips tear cleanly along beam/plate length
  const spans = [
    { axis: 0 as const, len: hx },
    { axis: 1 as const, len: hy },
    { axis: 2 as const, len: hz },
  ].sort((a, b) => b.len - a.len);
  const longAxis = spans[0].axis;
  const midAxis = spans[1].axis;
  const thinAxis = spans[2].axis;

  const makeFromAxes = (lVal: number, mVal: number, tVal: number): Vec3 => {
    const out = { x: 0, y: 0, z: 0 };
    if (longAxis === 0) out.x = lVal;
    else if (longAxis === 1) out.y = lVal;
    else out.z = lVal;
    if (midAxis === 0) out.x = mVal;
    else if (midAxis === 1) out.y = mVal;
    else out.z = mVal;
    if (thinAxis === 0) out.x = tVal;
    else if (thinAxis === 1) out.y = tVal;
    else out.z = tVal;
    return out;
  };

  const L = spans[0].len;
  const M = spans[1].len;
  const T = Math.max(0.035, spans[2].len);

  const longSplits = L / Math.max(0.1, M) > 1.8 ? 3 : 2;
  const midSplits = 2;
  const pieces: FracturePieceData[] = [];

  for (let li = 0; li < longSplits; li++) {
    for (let mi = 0; mi < midSplits; mi++) {
      const l0 = -L + (li / longSplits) * (2 * L);
      const l1 = -L + ((li + 1) / longSplits) * (2 * L);
      const m0 = -M + (mi / midSplits) * (2 * M);
      const m1 = -M + ((mi + 1) / midSplits) * (2 * M);
      const stripL = (l1 - l0) * 0.48;
      const stripM = (m1 - m0) * 0.48;
      const cxL = (l0 + l1) * 0.5;
      const cxM = (m0 + m1) * 0.5;

      // Ragged notched steel tear perimeter in (L, M) plane
      const notch = (s: number) => (rand() - 0.5) * s * 0.44;
      const shape = new THREE.Shape();
      shape.moveTo(-stripL * 0.92, -stripM * 0.85 + notch(stripM));
      shape.lineTo(-stripL * 0.25, -stripM * (0.98 + rand() * 0.22));
      shape.lineTo(stripL * 0.32, -stripM * 0.72 + notch(stripM));
      shape.lineTo(stripL * (0.98 + rand() * 0.16), -stripM * 0.45);
      shape.lineTo(stripL * (0.78 + rand() * 0.24), stripM * 0.12);
      shape.lineTo(stripL * (1.02 + rand() * 0.14), stripM * 0.74);
      shape.lineTo(stripL * 0.18, stripM * (0.96 + rand() * 0.18));
      shape.lineTo(-stripL * 0.54, stripM * 0.78 + notch(stripM));
      shape.lineTo(-stripL * 0.98, stripM * 0.25);
      shape.closePath();

      const depth = Math.max(0.036, Math.min(T * 1.85, 0.22));
      const raw = new THREE.ExtrudeGeometry(shape, {
        depth,
        bevelEnabled: true,
        bevelThickness: Math.min(0.014, depth * 0.2),
        bevelSize: Math.min(0.016, stripM * 0.12),
        bevelSegments: 2,
        curveSegments: 1,
      });
      const nonIdx = raw.index ? raw.toNonIndexed() : raw;
      if (raw.index) raw.dispose();

      const posAttr = nonIdx.attributes.position as THREE.BufferAttribute;
      const bendDir = rand() < 0.5 ? 1 : -1;
      const curlAmp = (0.14 + rand() * 0.26) * Math.min(1.3, stripL * 0.9);
      const twistAmp = (rand() - 0.5) * 0.85;
      const centroid = makeFromAxes(cxL, cxM, 0);
      const impDist = Math.hypot(centroid.x - imp.x, centroid.y - imp.y, centroid.z - imp.z);
      const proxCurl = 1 + 0.65 / (1 + impDist * 0.85);

      const positions = new Float32Array(posAttr.count * 3);
      const uvs = new Float32Array(posAttr.count * 2);
      const innerMask = new Float32Array(posAttr.count);

      let minX = Infinity, minY = Infinity, minZ = Infinity;
      let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
      let sumX = 0, sumY = 0, sumZ = 0;

      for (let i = 0; i < posAttr.count; i++) {
        const u = posAttr.getX(i); // along stripL
        const v = posAttr.getY(i); // along stripM
        const w0 = posAttr.getZ(i) - depth * 0.5; // along T
        const uNorm = u / Math.max(0.05, stripL);
        const vNorm = v / Math.max(0.05, stripM);
        const bend = uNorm * uNorm * curlAmp * bendDir * proxCurl + uNorm * vNorm * twistAmp * 0.14;
        const ripple = spatialHash3(u * 14, v * 14, w0 * 14, seed + li * 7 + mi * 13) * 0.012;
        const pt = makeFromAxes(u, v, w0 + bend + ripple);
        positions[i * 3] = pt.x;
        positions[i * 3 + 1] = pt.y;
        positions[i * 3 + 2] = pt.z;
        uvs[i * 2] = u * 1.1 + 0.5;
        uvs[i * 2 + 1] = v * 1.1 + 0.5;
        // Mark sheared perimeter bevel/edge walls as inner torn steel (1.0) vs rolled plate surface (0.0)
        const edgeDist = Math.max(Math.abs(uNorm), Math.abs(vNorm));
        const isEdgeWall = Math.abs(w0) < depth * 0.42 || edgeDist > 0.88;
        innerMask[i] = isEdgeWall ? 1.0 : 0.08;
        sumX += pt.x; sumY += pt.y; sumZ += pt.z;
        if (pt.x < minX) minX = pt.x; if (pt.x > maxX) maxX = pt.x;
        if (pt.y < minY) minY = pt.y; if (pt.y > maxY) maxY = pt.y;
        if (pt.z < minZ) minZ = pt.z; if (pt.z > maxZ) maxZ = pt.z;
      }
      nonIdx.dispose();

      if (posAttr.count < 12) continue;
      const avgX = sumX / posAttr.count;
      const avgY = sumY / posAttr.count;
      const avgZ = sumZ / posAttr.count;
      for (let i = 0; i < posAttr.count; i++) {
        positions[i * 3] -= avgX;
        positions[i * 3 + 1] -= avgY;
        positions[i * 3 + 2] -= avgZ;
      }

      const normals = new Float32Array(posAttr.count * 3);
      for (let i = 0; i < posAttr.count; i += 3) {
        const ax = positions[i * 3], ay = positions[i * 3 + 1], az = positions[i * 3 + 2];
        const bx = positions[(i + 1) * 3], by = positions[(i + 1) * 3 + 1], bz = positions[(i + 1) * 3 + 2];
        const cx = positions[(i + 2) * 3], cy = positions[(i + 2) * 3 + 1], cz = positions[(i + 2) * 3 + 2];
        const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
        const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
        let nx = e1y * e2z - e1z * e2y;
        let ny = e1z * e2x - e1x * e2z;
        let nz = e1x * e2y - e1y * e2x;
        const nl = Math.hypot(nx, ny, nz) || 1;
        nx /= nl; ny /= nl; nz /= nl;
        for (let k = 0; k < 3; k++) {
          normals[(i + k) * 3] = nx;
          normals[(i + k) * 3 + 1] = ny;
          normals[(i + k) * 3 + 2] = nz;
        }
      }

      const pHx = Math.max(0.03, (maxX - minX) * 0.5);
      const pHy = Math.max(0.03, (maxY - minY) * 0.5);
      const pHz = Math.max(0.03, (maxZ - minZ) * 0.5);
      const contactPoints: Vec3[] = [];
      const stride = Math.max(1, Math.floor(posAttr.count / 12));
      for (let i = 0; i < posAttr.count && contactPoints.length < 14; i += stride) {
        contactPoints.push({
          x: positions[i * 3],
          y: positions[i * 3 + 1],
          z: positions[i * 3 + 2],
        });
      }

      const volumeRatio = Math.min(0.4, Math.max(0.06, (8 * pHx * pHy * pHz) / Math.max(1e-4, totalVol)));
      pieces.push({
        positions,
        normals,
        uvs,
        innerMask,
        localOffset: { x: centroid.x + avgX, y: centroid.y + avgY, z: centroid.z + avgZ },
        halfExtents: { x: pHx, y: pHy, z: pHz },
        contactPoints,
        volumeRatio,
        pieceClass: volumeRatio >= 0.14 ? 'major' : 'minor',
        distanceFromImpact: Math.hypot(
          centroid.x - imp.x,
          centroid.y - imp.y,
          centroid.z - imp.z,
        ),
      });
    }
  }
  return pieces;
}

function axisNormalVec(axis: 0 | 1 | 2, sign: number): Vec3 {
  return axis === 0 ? { x: sign, y: 0, z: 0 } : axis === 1 ? { x: 0, y: sign, z: 0 } : { x: 0, y: 0, z: sign };
}

function getAxisVal(v: Vec3, axis: 0 | 1 | 2): number {
  return axis === 0 ? v.x : axis === 1 ? v.y : v.z;
}

/**
 * Slices flat wooden decks & pitched roofs along plank seams + staggered cross-breaks
 * so demolished roofs/floors collapse into realistic plank boards & roof rafters instead of giant tents.
 */
function generatePlankDeckOrRoofFractureData(
  halfExtents: Vec3,
  material: 'wood' | 'stone',
  localImpact: Vec3,
  seed: number,
  isRoof: boolean,
): FracturePieceData[] {
  const rand = seededRand(seed * 23 + 7);
  const dims = [halfExtents.x, halfExtents.y, halfExtents.z];
  const sorted = [
    { axis: 0 as const, len: dims[0] },
    { axis: 1 as const, len: dims[1] },
    { axis: 2 as const, len: dims[2] },
  ].sort((a, b) => b.len - a.len);

  const plankAxis = sorted[0].axis; // longest horizontal axis (plank length)
  const seamAxis = sorted[1].axis; // secondary wide axis (across plank widths)
  const L = sorted[0].len;
  const W = sorted[1].len;

  const plankCount = Math.max(4, Math.min(7, Math.round((W * 2) / 0.56)));
  const impPlank = Math.max(-L * 0.85, Math.min(L * 0.85, getAxisVal(localImpact, plankAxis)));
  const impSeam = Math.max(-W * 0.85, Math.min(W * 0.85, getAxisVal(localImpact, seamAxis)));

  const baseBox = createBoxPolyhedron(halfExtents.x, halfExtents.y, halfExtents.z);
  const pieces: FracturePieceData[] = [];

  let prevW = -W;
  for (let s = 0; s < plankCount; s++) {
    const tEnd = (s + 1) / plankCount;
    const nextW = s === plankCount - 1 ? W : -W + tEnd * (2 * W) + (rand() - 0.5) * (W / plankCount) * 0.35;
    const midSeam = (prevW + nextW) * 0.5;
    const nearImp = Math.abs(midSeam - impSeam) < W * 0.48;

    let strip: PolyFace[] | null = baseBox;
    if (s > 0) {
      const tilt = (rand() - 0.5) * 0.08;
      const n = normalize({
        x: axisNormalVec(seamAxis, -1).x + (plankAxis === 0 ? tilt : 0),
        y: axisNormalVec(seamAxis, -1).y + (isRoof ? 0.14 : 0),
        z: axisNormalVec(seamAxis, -1).z + (plankAxis === 2 ? tilt : 0),
      });
      strip = clipConvexPolyhedron(strip, n, -prevW, true);
    }
    if (strip && s < plankCount - 1) {
      const tilt = (rand() - 0.5) * 0.08;
      const n = normalize({
        x: axisNormalVec(seamAxis, 1).x + (plankAxis === 0 ? tilt : 0),
        y: axisNormalVec(seamAxis, 1).y - (isRoof ? 0.14 : 0),
        z: axisNormalVec(seamAxis, 1).z + (plankAxis === 2 ? tilt : 0),
      });
      strip = clipConvexPolyhedron(strip, n, nextW, true);
    }
    prevW = nextW;
    if (!strip) continue;

    // Cross-snap each plank into 2-5 segments with radial impact stress clustering near localImpact
    const distNormSeam = Math.abs(midSeam - impSeam) / Math.max(0.25, W);
    const segCount = nearImp ? (L > 1.0 ? 5 : 4) : distNormSeam < 0.72 ? (L > 1.2 ? 3 : 2) : 2;
    let prevL = -L;
    for (let k = 0; k < segCount; k++) {
      const u = (k + 1) / segCount;
      const rawNextL = -L + u * (2 * L);
      // Pull breaks toward impact coordinate along plank so shattered area forms tight stress splinters
      const pullBias = nearImp ? 0.34 : 0.10;
      const biasedL =
        rawNextL + (impPlank - rawNextL) * pullBias + (rand() - 0.5) * (L / segCount) * 0.42;
      const nextL = k === segCount - 1 ? L : Math.max(prevL + 0.12, Math.min(L - 0.10, biasedL));

      let seg: PolyFace[] | null = strip;
      if (k > 0) {
        const bevel = (rand() - 0.5) * (nearImp ? 0.48 : 0.28);
        const n = normalize({
          x: axisNormalVec(plankAxis, -1).x + (seamAxis === 0 ? bevel : 0),
          y: axisNormalVec(plankAxis, -1).y + (rand() - 0.5) * 0.26,
          z: axisNormalVec(plankAxis, -1).z + (seamAxis === 2 ? bevel : 0),
        });
        seg = clipConvexPolyhedron(seg, n, -prevL, true);
      }
      if (seg && k < segCount - 1) {
        const bevel = (rand() - 0.5) * (nearImp ? 0.48 : 0.28);
        const n = normalize({
          x: axisNormalVec(plankAxis, 1).x + (seamAxis === 0 ? bevel : 0),
          y: axisNormalVec(plankAxis, 1).y + (rand() - 0.5) * 0.26,
          z: axisNormalVec(plankAxis, 1).z + (seamAxis === 2 ? bevel : 0),
        });
        seg = clipConvexPolyhedron(seg, n, nextL, true);
      }
      const segMidL = (prevL + nextL) * 0.5;
      prevL = nextL;
      if (!seg) continue;

      // Extra diagonal shatter wedge inside direct impact zone
      if (nearImp && Math.abs(segMidL - impPlank) < L * 0.36 && seg.length >= 5) {
        const diagN = normalize({
          x: axisNormalVec(seamAxis, 1).x * 0.72 + axisNormalVec(plankAxis, 1).x * 0.68,
          y: (rand() - 0.5) * 0.25,
          z: axisNormalVec(seamAxis, 1).z * 0.72 + axisNormalVec(plankAxis, 1).z * 0.68,
        });
        const splitPt = {
          x: seamAxis === 0 ? midSeam : plankAxis === 0 ? segMidL : 0,
          y: seamAxis === 1 ? midSeam : plankAxis === 1 ? segMidL : 0,
          z: seamAxis === 2 ? midSeam : plankAxis === 2 ? segMidL : 0,
        };
        const dDiag = dot(diagN, splitPt);
        const wedgeA = clipConvexPolyhedron(seg, diagN, dDiag, true);
        const wedgeB = clipConvexPolyhedron(seg, { x: -diagN.x, y: -diagN.y, z: -diagN.z }, -dDiag, true);
        if (wedgeA && wedgeB) {
          const dA = finalizeFacesToPieceData(wedgeA, halfExtents, localImpact, material, plankAxis, seed + s * 31 + k * 13 + 1);
          const dB = finalizeFacesToPieceData(wedgeB, halfExtents, localImpact, material, plankAxis, seed + s * 31 + k * 13 + 7);
          if (dA) pieces.push(dA);
          if (dB) pieces.push(dB);
          continue;
        }
      }

      const data = finalizeFacesToPieceData(seg, halfExtents, localImpact, material, plankAxis, seed + s * 31 + k * 13);
      if (data) pieces.push(data);
    }
  }
  return pieces;
}

/**
 * Breaks structural wood beams, pillars, and palisades cleanly across transverse snap points
 * and longitudinal grain-split shears into realistic timber lengths rather than tetrahedral blobs.
 */
function generateTimberBeamFractureData(
  halfExtents: Vec3,
  localImpact: Vec3,
  seed: number,
): FracturePieceData[] {
  const rand = seededRand(seed * 37 + 11);
  const dims = [halfExtents.x, halfExtents.y, halfExtents.z];
  let grainAxis: 0 | 1 | 2 = 0;
  if (dims[1] > dims[grainAxis]) grainAxis = 1;
  if (dims[2] > dims[grainAxis]) grainAxis = 2;
  const crossA = ((grainAxis + 1) % 3) as 0 | 1 | 2;
  const crossB = ((grainAxis + 2) % 3) as 0 | 1 | 2;

  const L = dims[grainAxis];
  const impL = Math.max(-L * 0.85, Math.min(L * 0.85, getAxisVal(localImpact, grainAxis)));
  const snapCount = L >= 1.1 ? 4 : 3;
  const baseBox = createBoxPolyhedron(halfExtents.x, halfExtents.y, halfExtents.z);
  const pieces: FracturePieceData[] = [];

  let prevL = -L;
  for (let i = 0; i < snapCount; i++) {
    const u = (i + 1) / snapCount;
    const rawL = -L + u * (2 * L);
    const nextL =
      i === snapCount - 1
        ? L
        : Math.max(prevL + 0.16, Math.min(L - 0.14, rawL + (impL - rawL) * 0.28 + (rand() - 0.5) * (L / snapCount) * 0.42));

    let seg: PolyFace[] | null = baseBox;
    if (i > 0) {
      const n = normalize({
        x: axisNormalVec(grainAxis, -1).x + (crossA === 0 ? (rand() - 0.5) * 0.46 : (rand() - 0.5) * 0.30),
        y: axisNormalVec(grainAxis, -1).y + (crossA === 1 ? (rand() - 0.5) * 0.46 : (rand() - 0.5) * 0.30),
        z: axisNormalVec(grainAxis, -1).z + (crossA === 2 ? (rand() - 0.5) * 0.46 : (rand() - 0.5) * 0.30),
      });
      seg = clipConvexPolyhedron(seg, n, -prevL, true);
    }
    if (seg && i < snapCount - 1) {
      const n = normalize({
        x: axisNormalVec(grainAxis, 1).x + (crossB === 0 ? (rand() - 0.5) * 0.46 : (rand() - 0.5) * 0.30),
        y: axisNormalVec(grainAxis, 1).y + (crossB === 1 ? (rand() - 0.5) * 0.46 : (rand() - 0.5) * 0.30),
        z: axisNormalVec(grainAxis, 1).z + (crossB === 2 ? (rand() - 0.5) * 0.46 : (rand() - 0.5) * 0.30),
      });
      seg = clipConvexPolyhedron(seg, n, nextL, true);
    }
    const segMid = (prevL + nextL) * 0.5;
    prevL = nextL;
    if (!seg) continue;

    const nearImpactCore = Math.abs(segMid - impL) < L * 0.42;
    // Impact-zone core splits into 3 longitudinal fibrous splinters; mid-zone splits into 2 halves; outer stays intact stub
    if (nearImpactCore && Math.min(dims[crossA], dims[crossB]) >= 0.14) {
      const splitAxis = rand() < 0.5 ? crossA : crossB;
      const secAxis = splitAxis === crossA ? crossB : crossA;
      const tilt = (rand() - 0.5) * 0.16;
      const off = (rand() - 0.5) * dims[splitAxis] * 0.22;
      const nPos = normalize({
        x: axisNormalVec(splitAxis, 1).x + (grainAxis === 0 ? tilt : 0),
        y: axisNormalVec(splitAxis, 1).y + (grainAxis === 1 ? tilt : 0),
        z: axisNormalVec(splitAxis, 1).z + (grainAxis === 2 ? tilt : 0),
      });
      const nNeg = { x: -nPos.x, y: -nPos.y, z: -nPos.z };
      const halfA = clipConvexPolyhedron(seg, nPos, off, true);
      const halfB = clipConvexPolyhedron(seg, nNeg, -off, true);
      if (halfA) {
        // Sub-splinter the impacted half further across secondary cross-grain axis
        const nSec = normalize({
          x: axisNormalVec(secAxis, 1).x + (grainAxis === 0 ? -tilt : 0),
          y: axisNormalVec(secAxis, 1).y + (grainAxis === 1 ? -tilt : 0),
          z: axisNormalVec(secAxis, 1).z + (grainAxis === 2 ? -tilt : 0),
        });
        const q1 = clipConvexPolyhedron(halfA, nSec, 0, true);
        const q2 = clipConvexPolyhedron(halfA, { x: -nSec.x, y: -nSec.y, z: -nSec.z }, 0, true);
        if (q1 && q2) {
          const dq1 = finalizeFacesToPieceData(q1, halfExtents, localImpact, 'wood', grainAxis, seed + i * 41 + 1);
          const dq2 = finalizeFacesToPieceData(q2, halfExtents, localImpact, 'wood', grainAxis, seed + i * 41 + 5);
          if (dq1) pieces.push(dq1);
          if (dq2) pieces.push(dq2);
        } else {
          const dA = finalizeFacesToPieceData(halfA, halfExtents, localImpact, 'wood', grainAxis, seed + i * 41 + 3);
          if (dA) pieces.push(dA);
        }
      }
      if (halfB) {
        const dB = finalizeFacesToPieceData(halfB, halfExtents, localImpact, 'wood', grainAxis, seed + i * 41 + 9);
        if (dB) pieces.push(dB);
      }
    } else if (Math.abs(segMid - impL) < L * 0.72 || rand() < 0.55) {
      const splitAxis = rand() < 0.5 ? crossA : crossB;
      const tilt = (rand() - 0.5) * 0.14;
      const off = (rand() - 0.5) * dims[splitAxis] * 0.28;
      const nPos = normalize({
        x: axisNormalVec(splitAxis, 1).x + (grainAxis === 0 ? tilt : 0),
        y: axisNormalVec(splitAxis, 1).y + (grainAxis === 1 ? tilt : 0),
        z: axisNormalVec(splitAxis, 1).z + (grainAxis === 2 ? tilt : 0),
      });
      const nNeg = { x: -nPos.x, y: -nPos.y, z: -nPos.z };
      const halfA = clipConvexPolyhedron(seg, nPos, off, true);
      const halfB = clipConvexPolyhedron(seg, nNeg, -off, true);
      if (halfA) {
        const dA = finalizeFacesToPieceData(halfA, halfExtents, localImpact, 'wood', grainAxis, seed + i * 41 + 3);
        if (dA) pieces.push(dA);
      }
      if (halfB) {
        const dB = finalizeFacesToPieceData(halfB, halfExtents, localImpact, 'wood', grainAxis, seed + i * 41 + 9);
        if (dB) pieces.push(dB);
      }
    } else {
      const d = finalizeFacesToPieceData(seg, halfExtents, localImpact, 'wood', grainAxis, seed + i * 41);
      if (d) pieces.push(d);
    }
  }
  return pieces;
}

/**
 * Splits wooden crates into outer perimeter plank slats & frame rails rather than solid diagonal wedges.
 */
function generateCrateFractureData(
  halfExtents: Vec3,
  localImpact: Vec3,
  seed: number,
): FracturePieceData[] {
  const rand = seededRand(seed * 43 + 17);
  const hx = halfExtents.x;
  const hy = halfExtents.y;
  const hz = halfExtents.z;
  const slatT = Math.max(0.06, Math.min(hx, hy, hz) * 0.28);
  const pieces: FracturePieceData[] = [];
  const impactThresh = Math.hypot(hx, hy, hz) * 0.78;

  const addSlatBox = (
    cx: number,
    cy: number,
    cz: number,
    sx: number,
    sy: number,
    sz: number,
    grainAxis: 0 | 1 | 2,
    pSeed: number,
  ) => {
    const raw = createBoxPolyhedron(sx, sy, sz);
    const shifted = raw.map((f) => ({
      normal: { ...f.normal },
      isInner: f.isInner,
      vertices: f.vertices.map((v) => ({ x: v.x + cx, y: v.y + cy, z: v.z + cz })),
    }));
    const distToImp = Math.hypot(cx - localImpact.x, cy - localImpact.y, cz - localImpact.z);
    if (distToImp < impactThresh) {
      // Impact-side slat snaps cleanly into 2 jagged splintered halves
      const nSplit = normalize({
        x: grainAxis === 0 ? 1 : (rand() - 0.5) * 0.45,
        y: grainAxis === 1 ? 1 : (rand() - 0.5) * 0.45,
        z: grainAxis === 2 ? 1 : (rand() - 0.5) * 0.45,
      });
      const dMid = cx * nSplit.x + cy * nSplit.y + cz * nSplit.z + (rand() - 0.5) * 0.06;
      const hA = clipConvexPolyhedron(shifted, nSplit, dMid, true);
      const hB = clipConvexPolyhedron(shifted, { x: -nSplit.x, y: -nSplit.y, z: -nSplit.z }, -dMid, true);
      if (hA && hB) {
        const dA = finalizeFacesToPieceData(hA, halfExtents, localImpact, 'wood', grainAxis, pSeed);
        const dB = finalizeFacesToPieceData(hB, halfExtents, localImpact, 'wood', grainAxis, pSeed + 23);
        if (dA) pieces.push(dA);
        if (dB) pieces.push(dB);
        return;
      }
    }
    const n = normalize({ x: rand() - 0.5, y: (rand() - 0.5) * 0.5, z: rand() - 0.5 });
    const cut = clipConvexPolyhedron(shifted, n, (cx * n.x + cy * n.y + cz * n.z) + (rand() - 0.5) * 0.08, true);
    const data = finalizeFacesToPieceData(cut ?? shifted, halfExtents, localImpact, 'wood', grainAxis, pSeed);
    if (data) pieces.push(data);
  };

  // Top & bottom lid planks + 4 side wall slats + corner stiles
  addSlatBox(0, hy - slatT * 0.5, -hz * 0.45, hx * 0.94, slatT * 0.48, hz * 0.45, 0, seed + 1);
  addSlatBox(0, hy - slatT * 0.5, hz * 0.45, hx * 0.94, slatT * 0.48, hz * 0.45, 0, seed + 2);
  addSlatBox(0, -hy + slatT * 0.5, 0, hx * 0.92, slatT * 0.48, hz * 0.88, 0, seed + 3);
  addSlatBox(hx - slatT * 0.5, 0, 0, slatT * 0.48, hy * 0.88, hz * 0.92, 2, seed + 4);
  addSlatBox(-hx + slatT * 0.5, 0, 0, slatT * 0.48, hy * 0.88, hz * 0.92, 2, seed + 5);
  addSlatBox(-hx * 0.45, 0, hz - slatT * 0.5, hx * 0.44, hy * 0.86, slatT * 0.48, 0, seed + 6);
  addSlatBox(hx * 0.45, 0, hz - slatT * 0.5, hx * 0.44, hy * 0.86, slatT * 0.48, 0, seed + 7);
  addSlatBox(0, 0, -hz + slatT * 0.5, hx * 0.88, hy * 0.86, slatT * 0.48, 0, seed + 8);
  return pieces;
}

/**
 * Cleaves masonry walls, pillars, arches, and plinths along mortar bed-joints and staggered head-joints
 * into chiseled ashlar stone blocks & crushed impact-zone spalls instead of arbitrary triangular wedges.
 */
function generateMasonryFractureData(
  halfExtents: Vec3,
  localImpact: Vec3,
  seed: number,
): FracturePieceData[] {
  const rand = seededRand(seed * 59 + 3);
  const hx = halfExtents.x;
  const hy = halfExtents.y;
  const hz = halfExtents.z;

  const coursesY = hy >= 0.85 ? 3 : hy >= 0.36 ? 2 : 1;
  const coursesX = hx >= 0.85 ? 3 : hx >= 0.38 ? 2 : 1;
  const coursesZ = hz >= 0.85 ? 3 : hz >= 0.38 ? 2 : 1;
  const baseBox = createBoxPolyhedron(hx, hy, hz);
  const pieces: FracturePieceData[] = [];
  const impactZoneR = Math.max(0.45, Math.min(hx, hy, hz) * 1.15);

  for (let iy = 0; iy < coursesY; iy++) {
    const y0 = -hy + (iy / coursesY) * (2 * hy);
    const y1 = -hy + ((iy + 1) / coursesY) * (2 * hy);
    let band: PolyFace[] | null = baseBox;
    if (iy > 0) band = clipConvexPolyhedron(band, { x: 0, y: -1, z: 0 }, -y0, true);
    if (band && iy < coursesY - 1) band = clipConvexPolyhedron(band, { x: 0, y: 1, z: 0 }, y1, true);
    if (!band) continue;

    // Running-bond stagger across alternating courses
    const staggerX = (iy % 2 === 1 ? 0.14 : -0.10) * hx;
    for (let ix = 0; ix < coursesX; ix++) {
      const x0 = ix === 0 ? -hx : Math.max(-hx + 0.1, -hx + (ix / coursesX) * (2 * hx) + staggerX);
      const x1 = ix === coursesX - 1 ? hx : Math.min(hx - 0.1, -hx + ((ix + 1) / coursesX) * (2 * hx) + staggerX);
      let col: PolyFace[] | null = band;
      if (ix > 0) col = clipConvexPolyhedron(col, normalize({ x: -1, y: (rand() - 0.5) * 0.18, z: (rand() - 0.5) * 0.18 }), -x0, true);
      if (col && ix < coursesX - 1) col = clipConvexPolyhedron(col, normalize({ x: 1, y: (rand() - 0.5) * 0.18, z: (rand() - 0.5) * 0.18 }), x1, true);
      if (!col) continue;

      for (let iz = 0; iz < coursesZ; iz++) {
        const z0 = -hz + (iz / coursesZ) * (2 * hz);
        const z1 = -hz + ((iz + 1) / coursesZ) * (2 * hz);
        let stone: PolyFace[] | null = col;
        if (iz > 0) stone = clipConvexPolyhedron(stone, normalize({ x: (rand() - 0.5) * 0.18, y: (rand() - 0.5) * 0.16, z: -1 }), -z0, true);
        if (stone && iz < coursesZ - 1) stone = clipConvexPolyhedron(stone, normalize({ x: (rand() - 0.5) * 0.18, y: (rand() - 0.5) * 0.16, z: 1 }), z1, true);
        if (!stone) continue;

        const cx = (x0 + x1) * 0.5;
        const cy = (y0 + y1) * 0.5;
        const cz = (z0 + z1) * 0.5;
        const distToImp = Math.hypot(cx - localImpact.x, cy - localImpact.y, cz - localImpact.z);

        // Impact-zone ashlar stone splits into two angular spall wedges; far stones retain dressed block profile with corner spall
        if (distToImp < impactZoneR && (x1 - x0) > 0.24 && (y1 - y0) > 0.22) {
          const splitN = normalize({
            x: (cx - localImpact.x) * 0.4 + (rand() - 0.5),
            y: 0.52 + (rand() - 0.5) * 0.5,
            z: (cz - localImpact.z) * 0.4 + (rand() - 0.5),
          });
          const dCenter = cx * splitN.x + cy * splitN.y + cz * splitN.z;
          const spA = clipConvexPolyhedron(stone, splitN, dCenter, true);
          const spB = clipConvexPolyhedron(stone, { x: -splitN.x, y: -splitN.y, z: -splitN.z }, -dCenter, true);
          if (spA && spB) {
            const dA = finalizeFacesToPieceData(spA, halfExtents, localImpact, 'stone', 0, seed + iy * 31 + ix * 17 + iz * 7 + 1);
            const dB = finalizeFacesToPieceData(spB, halfExtents, localImpact, 'stone', 0, seed + iy * 31 + ix * 17 + iz * 7 + 13);
            if (dA) pieces.push(dA);
            if (dB) pieces.push(dB);
            continue;
          }
        }

        // Add subtle corner spall cut near impact so stones aren't spotless boxes
        const spallN = normalize({ x: rand() - 0.5, y: 0.55 + rand() * 0.4, z: rand() - 0.5 });
        const spallDist = cx * spallN.x + cy * spallN.y + cz * spallN.z + Math.min(hx / coursesX, hy / coursesY, hz / coursesZ) * (0.72 + rand() * 0.25);
        stone = clipConvexPolyhedron(stone, spallN, spallDist, true) ?? stone;

        const data = finalizeFacesToPieceData(stone, halfExtents, localImpact, 'stone', 0, seed + iy * 31 + ix * 17 + iz * 7);
        if (data) pieces.push(data);
      }
    }
  }
  return pieces;
}

export function generateFractureData(
  halfExtents: Vec3,
  material: BlockMaterialType,
  localImpact: Vec3,
  seed = 1,
  blockRole?: BlockRole,
): FracturePieceData[] {
  if (material === 'glass') {
    const pieces = generateGlassFractureData(halfExtents, localImpact, seed);
    if (pieces.length >= 3) return pieces;
  }
  if (material === 'metal') {
    const metalPieces = generateMetalTearFractureData(halfExtents, localImpact, seed);
    if (metalPieces.length >= 4) return metalPieces;
  }

  if (material === 'wood') {
    if (blockRole === 'crate') {
      const cratePieces = generateCrateFractureData(halfExtents, localImpact, seed);
      if (cratePieces.length >= 4) return cratePieces;
    }
    if (
      blockRole === 'deck_wood' ||
      blockRole === 'roof_wood' ||
      (Math.min(halfExtents.x, halfExtents.y, halfExtents.z) <= 0.42 &&
        Math.max(halfExtents.x, halfExtents.y, halfExtents.z) >= 0.85 &&
        [halfExtents.x, halfExtents.y, halfExtents.z].sort((a, b) => b - a)[1] >= 0.65)
    ) {
      const plankPieces = generatePlankDeckOrRoofFractureData(
        halfExtents,
        'wood',
        localImpact,
        seed,
        blockRole === 'roof_wood',
      );
      if (plankPieces.length >= 4) return plankPieces;
    }
    if (
      blockRole === 'beam_wood' ||
      blockRole === 'pillar_wood' ||
      blockRole === 'palisade' ||
      Math.max(halfExtents.x, halfExtents.y, halfExtents.z) >= 0.85
    ) {
      const timberPieces = generateTimberBeamFractureData(halfExtents, localImpact, seed);
      if (timberPieces.length >= 3) return timberPieces;
    }
  }

  if (material === 'stone') {
    if (blockRole === 'deck_stone' || blockRole === 'roof_stone') {
      const slabPieces = generatePlankDeckOrRoofFractureData(
        halfExtents,
        'stone',
        localImpact,
        seed,
        blockRole === 'roof_stone',
      );
      if (slabPieces.length >= 4) return slabPieces;
    }
    if (
      blockRole === 'wall_stone' ||
      blockRole === 'pillar_stone' ||
      blockRole === 'buttress' ||
      blockRole === 'arch_stone' ||
      blockRole === 'plinth'
    ) {
      const masonryPieces = generateMasonryFractureData(halfExtents, localImpact, seed);
      if (masonryPieces.length >= 3) return masonryPieces;
    }
  }

  const pieces = generate3DVoronoiFractureData(
    halfExtents,
    material === 'glass' ? 'stone' : material,
    localImpact,
    seed,
  );
  if (pieces.length > 0) return pieces;

  // Deterministic fallback split into 2 asymmetric angular wedges (never a raw cube/sphere)
  const base = createBoxPolyhedron(halfExtents.x, halfExtents.y, halfExtents.z);
  const splitA = clipConvexPolyhedron(base, { x: 0.92, y: 0.35, z: 0.17 }, 0, true);
  const splitB = clipConvexPolyhedron(base, { x: -0.92, y: -0.35, z: -0.17 }, 0, true);
  const fallback: FracturePieceData[] = [];
  for (const [idx, cell] of [splitA, splitB].entries()) {
    if (!cell) continue;
    const data = finalizeFacesToPieceData(
      cell,
      halfExtents,
      localImpact,
      material,
      0,
      seed + idx * 17,
    );
    if (data) fallback.push(data);
  }
  return fallback;
}

function damageModeToCode(mode: DamageMode | undefined): number {
  return mode === 'blast' ? 1 : mode === 'lightning' ? 2 : mode === 'void' ? 3 : 0;
}

export function buildFractureBufferGeometry(
  data: FracturePieceData,
  scorch = 0,
  damageMode: DamageMode = 'kinetic',
  localImpact?: Vec3,
): THREE.BufferGeometry {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(data.positions, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(data.normals, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(data.uvs, 2));
  geo.setAttribute('aInnerFace', new THREE.BufferAttribute(data.innerMask, 1));

  const vertCount = data.positions.length / 3;
  const chunkFX = new Float32Array(vertCount * 2);
  const modeCode = damageModeToCode(damageMode);
  if (scorch > 0.005) {
    const impX = localImpact ? localImpact.x - data.localOffset.x : -data.halfExtents.x;
    const impY = localImpact ? localImpact.y - data.localOffset.y : 0;
    const impZ = localImpact ? localImpact.z - data.localOffset.z : 0;
    const impLen = Math.hypot(impX, impY, impZ) || 1;
    const ixN = impX / impLen;
    const iyN = impY / impLen;
    const izN = impZ / impLen;
    const invSpan = 1 / Math.max(0.35, Math.hypot(data.halfExtents.x, data.halfExtents.y, data.halfExtents.z));
    for (let i = 0; i < vertCount; i++) {
      const vx = data.positions[i * 3];
      const vy = data.positions[i * 3 + 1];
      const vz = data.positions[i * 3 + 2];
      const nx = data.normals[i * 3];
      const ny = data.normals[i * 3 + 1];
      const nz = data.normals[i * 3 + 2];
      const facing = Math.max(0, nx * ixN + ny * iyN + nz * izN);
      const dist = Math.hypot(vx - impX, vy - impY, vz - impZ) * invSpan;
      const vertScorch = Math.max(
        0,
        Math.min(1, scorch * (0.28 + facing * 0.62 + Math.max(0, 1 - dist * 0.65) * 0.45)),
      );
      chunkFX[i * 2] = vertScorch;
      chunkFX[i * 2 + 1] = modeCode;
    }
  } else if (modeCode > 0) {
    for (let i = 0; i < vertCount; i++) {
      chunkFX[i * 2 + 1] = modeCode;
    }
  }
  geo.setAttribute('aChunkFX', new THREE.BufferAttribute(chunkFX, 2));
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

export function generateFracturePieces(
  halfExtents: Vec3,
  material: BlockMaterialType,
  localImpact: Vec3,
  seed = 1,
  blockRole?: BlockRole,
  scorch = 0,
  damageMode: DamageMode = 'kinetic',
): FracturePieceSpec[] {
  const raw = generateFractureData(halfExtents, material, localImpact, seed, blockRole);
  return raw.map((d) => ({
    ...d,
    geometry: buildFractureBufferGeometry(d, scorch, damageMode, localImpact),
  }));
}

/**
 * Helper to ensure a BufferGeometry is non-indexed and contains valid aInnerFace + aChunkFX + UVs.
 */
function finalizeSculptedGeometry(
  rawGeo: THREE.BufferGeometry,
  innerFn: (x: number, y: number, z: number, nx: number, ny: number, nz: number) => number,
): THREE.BufferGeometry {
  const geo = rawGeo.index ? rawGeo.toNonIndexed() : rawGeo;
  if (rawGeo.index) rawGeo.dispose();
  geo.center();
  geo.computeVertexNormals();

  const pos = geo.attributes.position as THREE.BufferAttribute;
  const nrm = geo.attributes.normal as THREE.BufferAttribute;
  const count = pos.count;
  const inner = new Float32Array(count);
  const chunkFX = new Float32Array(count * 2);
  const uvs = geo.attributes.uv ? null : new Float32Array(count * 2);

  for (let i = 0; i < count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const nx = nrm.getX(i);
    const ny = nrm.getY(i);
    const nz = nrm.getZ(i);
    inner[i] = innerFn(x, y, z, nx, ny, nz);
    if (uvs) {
      const anx = Math.abs(nx);
      const any = Math.abs(ny);
      const anz = Math.abs(nz);
      if (any >= anx && any >= anz) {
        uvs[i * 2] = x * 1.4 + 0.5;
        uvs[i * 2 + 1] = z * 1.4 + 0.5;
      } else if (anx >= anz) {
        uvs[i * 2] = z * 1.4 + 0.5;
        uvs[i * 2 + 1] = y * 1.4 + 0.5;
      } else {
        uvs[i * 2] = x * 1.4 + 0.5;
        uvs[i * 2 + 1] = y * 1.4 + 0.5;
      }
    }
  }
  geo.setAttribute('aInnerFace', new THREE.BufferAttribute(inner, 1));
  geo.setAttribute('aChunkFX', new THREE.BufferAttribute(chunkFX, 2));
  if (uvs) geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

/**
 * Generates multi-variant sculpted 3D secondary debris geometries
 * (ZERO flat cardboard prisms, ZERO smooth cubes/spheres!) for InstancedMesh pools.
 */
export function createSecondaryDebrisVariants(
  material: BlockMaterialType,
  variantCount = 3,
): THREE.BufferGeometry[] {
  const variants: THREE.BufferGeometry[] = [];

  for (let v = 0; v < variantCount; v++) {
    const rand = seededRand(
      v * 97 + (material === 'wood' ? 11 : material === 'glass' ? 23 : material === 'metal' ? 47 : 37),
    );
    if (material === 'wood') {
      // 3 distinct timber debris archetypes across variants: forked plank slab, twisted 3D splinter spike, bowed bark peel
      if (v % 3 === 0) {
        const len = 0.22 + rand() * 0.16;
        const w = 0.05 + rand() * 0.036;
        const thick = 0.025 + rand() * 0.02;
        const shape = new THREE.Shape();
        shape.moveTo(-len, -w * (0.7 + rand() * 0.22));
        shape.lineTo(-len * 0.22, -w * (0.86 + rand() * 0.2));
        shape.lineTo(len * (0.52 + rand() * 0.28), -w * 0.72);
        shape.lineTo(len * (1.08 + rand() * 0.28), -w * 0.36);
        shape.lineTo(len * 0.34, -w * 0.05);
        shape.lineTo(len * (1.24 + rand() * 0.3), w * (0.16 + rand() * 0.12));
        shape.lineTo(len * 0.44, w * 0.5);
        shape.lineTo(len * (0.9 + rand() * 0.26), w * 0.76);
        shape.lineTo(-len * 0.25, w * (0.84 + rand() * 0.18));
        shape.lineTo(-len * (0.8 + rand() * 0.18), w * 0.6);
        shape.closePath();

        const raw = new THREE.ExtrudeGeometry(shape, {
          depth: thick,
          bevelEnabled: true,
          bevelThickness: 0.006,
          bevelSize: 0.005,
          bevelSegments: 2,
          curveSegments: 1,
        });
        const pos = raw.attributes.position as THREE.BufferAttribute;
        const twist = (rand() - 0.5) * 0.48;
        for (let i = 0; i < pos.count; i++) {
          const x = pos.getX(i);
          const y = pos.getY(i);
          const z = pos.getZ(i);
          const grainWarp = Math.sin(x * 16 + v * 3.1) * 0.005 + (x > 0 ? y * twist : 0);
          const tipPinch = x > len * 0.35 ? Math.max(0.3, 1.0 - (x - len * 0.35) / len) : 1.0;
          pos.setXYZ(i, x, y, (z - thick * 0.5) * tipPinch + grainWarp);
        }
        raw.rotateX(-Math.PI * 0.5);
        variants.push(
          finalizeSculptedGeometry(raw, (x, _y, _z, _nx, ny) =>
            x > len * 0.22 || Math.abs(ny) < 0.72 ? 0.94 : 0.05,
          ),
        );
      } else if (v % 3 === 1) {
        // Sculpted 3D twisted splinter with irregular heptagonal rib profile & offset jagged fracture prongs
        const halfLen = 0.23 + rand() * 0.17;
        const baseW = 0.03 + rand() * 0.025;
        const baseH = 0.022 + rand() * 0.018;
        const twist = (rand() - 0.5) * 0.72;
        const bow = (rand() - 0.5) * 0.058;
        const rings = 7;
        const sides = 7;

        const stationAngles: number[] = [];
        const stationRadii: number[] = [];
        for (let s = 0; s < sides; s++) {
          stationAngles.push((s / sides) * Math.PI * 2 + (rand() - 0.5) * 0.28);
          stationRadii.push(0.56 + rand() * 0.72);
        }

        const ringPts: Vec3[][] = [];
        for (let r = 0; r < rings; r++) {
          const t = r / (rings - 1);
          const u = t * 2 - 1;
          const env = Math.sin(Math.pow(t, 0.82) * Math.PI * 0.92 + 0.14);
          const taper = 0.18 + 0.96 * env;
          const xBase = u * halfLen;
          const yBow = (1 - u * u) * bow;
          const rot = u * twist;
          const cosR = Math.cos(rot);
          const sinR = Math.sin(rot);

          const pts: Vec3[] = [];
          for (let s = 0; s < sides; s++) {
            const ang = stationAngles[s];
            const rib = 0.78 + 0.34 * Math.sin(t * 8.2 + s * 2.3 + v);
            const ly = Math.sin(ang) * baseH * stationRadii[s] * taper * rib;
            const lz = Math.cos(ang) * baseW * stationRadii[s] * taper * rib;
            const tipStagger =
              r === 0 || r === rings - 1
                ? (s % 2 === 0 ? 1.15 : -0.75) * halfLen * (0.16 + rand() * 0.18)
                : 0;
            pts.push({
              x: xBase + tipStagger,
              y: yBow + ly * cosR - lz * sinR,
              z: ly * sinR + lz * cosR,
            });
          }
          ringPts.push(pts);
        }

        const tailApex: Vec3 = {
          x: -halfLen * (1.28 + rand() * 0.28),
          y: (rand() - 0.5) * baseH * 0.45,
          z: (rand() - 0.5) * baseW * 0.35,
        };
        const headApex: Vec3 = {
          x: halfLen * (1.32 + rand() * 0.32),
          y: (rand() - 0.5) * baseH * 0.45,
          z: (rand() - 0.5) * baseW * 0.35,
        };

        const posArr: number[] = [];
        const nrmArr: number[] = [];
        const uvArr: number[] = [];
        const maskArr: number[] = [];

        const emitTri = (a: Vec3, b: Vec3, c: Vec3, innerVal: number) => {
          const e1 = sub(b, a);
          const e2 = sub(c, a);
          const fn = normalize(cross(e1, e2));
          for (const pt of [a, b, c]) {
            posArr.push(pt.x, pt.y, pt.z);
            nrmArr.push(fn.x, fn.y, fn.z);
            uvArr.push(pt.x * 1.6 + 0.5, (pt.y + pt.z) * 2.4 + 0.5);
            maskArr.push(innerVal);
          }
        };

        for (let r = 0; r < rings - 1; r++) {
          for (let s = 0; s < sides; s++) {
            const sn = (s + 1) % sides;
            const a = ringPts[r][s];
            const b = ringPts[r][sn];
            const c = ringPts[r + 1][sn];
            const d = ringPts[r + 1][s];
            const innerVal = s <= 1 ? 0.0 : s === 2 || s === 6 ? 0.78 : 0.96;
            emitTri(a, c, b, innerVal);
            emitTri(a, d, c, innerVal);
          }
        }
        for (let s = 0; s < sides; s++) {
          const sn = (s + 1) % sides;
          emitTri(tailApex, ringPts[0][s], ringPts[0][sn], 1.0);
          emitTri(headApex, ringPts[rings - 1][sn], ringPts[rings - 1][s], 1.0);
        }

        const geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(posArr), 3));
        geo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(nrmArr), 3));
        geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(uvArr), 2));
        geo.setAttribute('aInnerFace', new THREE.BufferAttribute(new Float32Array(maskArr), 1));
        geo.setAttribute('aChunkFX', new THREE.BufferAttribute(new Float32Array(maskArr.length * 2), 2));
        geo.center();
        geo.computeBoundingBox();
        geo.computeBoundingSphere();
        variants.push(geo);
      } else {
        // Tapered curved wood wedge/peel with split diagonal grain fracture
        const len = 0.2 + rand() * 0.14;
        const w = 0.065 + rand() * 0.04;
        const shape = new THREE.Shape();
        shape.moveTo(-len, -w * 0.22);
        shape.lineTo(-len * 0.15, -w * (0.78 + rand() * 0.25));
        shape.lineTo(len * 0.85, -w * 0.42);
        shape.lineTo(len * (1.1 + rand() * 0.2), w * 0.08);
        shape.lineTo(len * 0.35, w * (0.85 + rand() * 0.2));
        shape.lineTo(-len * 0.65, w * 0.55);
        shape.closePath();
        const raw = new THREE.ExtrudeGeometry(shape, {
          depth: 0.02 + rand() * 0.014,
          bevelEnabled: true,
          bevelThickness: 0.007,
          bevelSize: 0.006,
          bevelSegments: 2,
          curveSegments: 1,
        });
        const pos = raw.attributes.position as THREE.BufferAttribute;
        const arch = (rand() - 0.5) * 0.18;
        for (let i = 0; i < pos.count; i++) {
          const x = pos.getX(i);
          const y = pos.getY(i);
          const z = pos.getZ(i);
          pos.setXYZ(i, x, y, z + (x * x) * arch);
        }
        raw.rotateX(-Math.PI * 0.5);
        variants.push(
          finalizeSculptedGeometry(raw, (_x, _y, _z, _nx, ny) => (Math.abs(ny) < 0.78 ? 0.92 : 0.08)),
        );
      }
    } else if (material === 'glass') {
      // 3 distinct razor conchoidal glass shard silhouettes
      const pts: THREE.Vector2[] = [];
      const sub = v % 3;
      const sides = sub === 0 ? 4 + (v % 2) : sub === 1 ? 6 : 5 + (v % 3);
      for (let i = 0; i < sides; i++) {
        const ang = (i / sides) * Math.PI * 2 + (rand() - 0.5) * 0.44;
        const r =
          sub === 0
            ? (i === 0 ? 0.34 : i === 2 ? 0.24 : 0.08) + rand() * 0.1
            : sub === 1
              ? (i % 2 === 0 ? 0.25 : 0.13) + rand() * 0.11
              : (i === 0 ? 0.28 : 0.14) + rand() * 0.14;
        pts.push(new THREE.Vector2(Math.cos(ang) * r, Math.sin(ang) * r));
      }
      const shape = new THREE.Shape(pts);
      const raw = new THREE.ExtrudeGeometry(shape, {
        depth: (sub === 2 ? 0.032 : 0.018) + rand() * 0.014,
        bevelEnabled: true,
        bevelThickness: 0.009,
        bevelSize: 0.013,
        bevelSegments: 3,
        curveSegments: 1,
      });
      raw.rotateX(-Math.PI * 0.5);
      variants.push(
        finalizeSculptedGeometry(raw, (_x, _y, _z, _nx, ny) => (Math.abs(ny) < 0.84 ? 1.0 : 0.0)),
      );
    } else if (material === 'metal') {
      // 3 distinct twisted/bent/notched steel shrapnel shapes
      const sub = v % 3;
      const w = (sub === 0 ? 0.19 : sub === 1 ? 0.16 : 0.14) + rand() * 0.09;
      const h = (sub === 1 ? 0.12 : 0.085) + rand() * 0.06;
      const shape = new THREE.Shape();
      if (sub === 1) {
        // Bent L-flange / bracket tear
        shape.moveTo(-w, -h);
        shape.lineTo(w * 0.9, -h * 0.72);
        shape.lineTo(w * 0.72, -h * 0.15);
        shape.lineTo(-w * 0.18, -h * 0.1);
        shape.lineTo(-w * 0.12, h * (0.9 + rand() * 0.25));
        shape.lineTo(-w * 0.88, h * 0.76);
        shape.closePath();
      } else {
        shape.moveTo(-w, -h * 0.65);
        shape.lineTo(-w * 0.35, -h * (0.9 + rand() * 0.28));
        shape.lineTo(w * 0.18, -h * 0.52);
        shape.lineTo(w * 0.85, -h * 0.68);
        shape.lineTo(w * (1.02 + rand() * 0.2), h * 0.15);
        shape.lineTo(w * 0.35, h * (0.78 + rand() * 0.35));
        shape.lineTo(-w * 0.15, h * 0.58);
        shape.lineTo(-w * 0.72, h * 0.92);
        shape.closePath();
      }

      const raw = new THREE.ExtrudeGeometry(shape, {
        depth: 0.022 + rand() * 0.016,
        bevelEnabled: true,
        bevelThickness: 0.008,
        bevelSize: 0.008,
        bevelSegments: 3,
        curveSegments: 1,
      });
      const pos = raw.attributes.position as THREE.BufferAttribute;
      const bend = (sub === 2 ? 3.2 : 1.9) + rand() * 1.6;
      const twistAmt = (rand() - 0.5) * 1.5;
      for (let i = 0; i < pos.count; i++) {
        const x = pos.getX(i);
        const y = pos.getY(i);
        const z = pos.getZ(i);
        const dimple = spatialHash3(x * 20, y * 20, z * 20, v * 17 + 3) * 0.005;
        const zBent = z + x * x * bend + y * x * twistAmt + dimple;
        pos.setXYZ(i, x, y, zBent);
      }
      raw.rotateX(-Math.PI * 0.5);
      variants.push(
        finalizeSculptedGeometry(raw, (_x, _y, _z, _nx, ny) => (Math.abs(ny) < 0.72 ? 1.0 : 0.0)),
      );
    } else {
      // 12-cut craggy alpine granite / split masonry rubble slab (flat-bedded spall, blocky chunk, or angular wedge)
      const sub = v % 3;
      let poly: PolyFace[] | null = createBoxPolyhedron(
        sub === 0 ? 0.29 : sub === 1 ? 0.25 : 0.26,
        sub === 0 ? 0.12 : sub === 1 ? 0.14 : 0.14,
        sub === 0 ? 0.24 : sub === 1 ? 0.21 : 0.18,
      );
      const cuts: Vec3[] = [
        { x: 0.78, y: 0.52, z: 0.34 },
        { x: -0.68, y: 0.54, z: -0.49 },
        { x: 0.36, y: -0.82, z: 0.44 },
        { x: -0.56, y: -0.34, z: 0.75 },
        { x: 0.18, y: 0.86, z: -0.47 },
        { x: -0.86, y: 0.14, z: 0.49 },
        { x: 0.58, y: -0.45, z: -0.68 },
        { x: 0.24, y: 0.28, z: 0.92 },
        { x: -0.42, y: 0.74, z: 0.52 },
        { x: 0.84, y: -0.18, z: -0.51 },
        { x: -0.22, y: -0.88, z: -0.41 },
        { x: 0.48, y: 0.64, z: -0.59 },
      ];
      for (let c = 0; c < cuts.length; c++) {
        const raw = cuts[c];
        const n = normalize({
          x: raw.x + (rand() - 0.5) * 0.48,
          y: raw.y + (rand() - 0.5) * 0.48,
          z: raw.z + (rand() - 0.5) * 0.48,
        });
        if (poly) {
          const clipped = clipConvexPolyhedron(
            poly,
            n,
            (sub === 0 ? 0.092 : 0.104) + rand() * 0.088,
            c % 4 !== 0,
          );
          if (clipped && clipped.length >= 5) {
            poly = clipped;
          }
        }
      }
      let stoneGeo: THREE.BufferGeometry | null = null;
      if (poly) {
        const data = finalizeFacesToPieceData(
          poly,
          { x: 0.30, y: 0.22, z: 0.26 },
          { x: 0, y: 0, z: 0 },
          'stone',
          0,
          v * 73 + 9,
        );
        if (data) {
          stoneGeo = buildFractureBufferGeometry(data);
        }
      }
      if (!stoneGeo) {
        const fbPoly = createBoxPolyhedron(0.22, 0.16, 0.19);
        const fbClip = clipConvexPolyhedron(fbPoly, { x: 0.7, y: 0.5, z: 0.4 }, 0.08, true) ?? fbPoly;
        const fbData = finalizeFacesToPieceData(
          fbClip,
          { x: 0.24, y: 0.18, z: 0.21 },
          { x: 0, y: 0, z: 0 },
          'stone',
          0,
          v * 31 + 3,
        )!;
        stoneGeo = buildFractureBufferGeometry(fbData);
      }
      variants.push(stoneGeo);
    }
  }

  return variants;
}

/**
 * Generates angular sculpted torn sod-crust slabs & fractured stratified hardpan/shale earth wedges
 * (ZERO round meatballs!) for hyper-realistic crater ejecta and upturned berm debris.
 */
export function createSoilClodVariants(variantCount = 4): THREE.BufferGeometry[] {
  const variants: THREE.BufferGeometry[] = [];
  for (let v = 0; v < variantCount; v++) {
    const rand = seededRand(v * 131 + 59);
    if (v % 2 === 1) {
      // Stratified fractured shale/hardpan earth wedge (10 cleavage cuts -> sharp angular rock-earth slab)
      let poly: PolyFace[] | null = createBoxPolyhedron(0.24, 0.12, 0.21);
      const cuts: Vec3[] = [
        { x: 0.82, y: 0.44, z: 0.36 },
        { x: -0.74, y: 0.48, z: -0.46 },
        { x: 0.32, y: -0.84, z: 0.43 },
        { x: -0.58, y: -0.28, z: 0.76 },
        { x: 0.16, y: 0.88, z: -0.44 },
        { x: -0.88, y: 0.18, z: 0.44 },
        { x: 0.62, y: -0.42, z: -0.66 },
        { x: 0.22, y: 0.34, z: 0.91 },
        { x: -0.44, y: 0.72, z: 0.54 },
        { x: 0.76, y: -0.32, z: -0.56 },
      ];
      for (let c = 0; c < cuts.length; c++) {
        const raw = cuts[c];
        const n = normalize({
          x: raw.x + (rand() - 0.5) * 0.42,
          y: raw.y + (rand() - 0.5) * 0.34,
          z: raw.z + (rand() - 0.5) * 0.42,
        });
        if (poly) {
          const clipped = clipConvexPolyhedron(poly, n, 0.088 + rand() * 0.082, true);
          if (clipped && clipped.length >= 5) {
            poly = clipped;
          }
        }
      }
      if (poly) {
        const data = finalizeFacesToPieceData(
          poly,
          { x: 0.26, y: 0.15, z: 0.23 },
          { x: 0, y: 0, z: 0 },
          'stone',
          0,
          v * 97 + 19,
        );
        if (data) {
          // Remap innerMask so upward top crust preserves turf-loam hint while sheared sides stay dark subsoil
          for (let i = 0; i < data.innerMask.length; i++) {
            const ny = data.normals[i * 3 + 1];
            data.innerMask[i] = ny > 0.48 ? 0.12 : 0.88;
          }
          variants.push(buildFractureBufferGeometry(data));
          continue;
        }
      }
    }

    // Angular torn sod-turf crust slab with sheared planar cleavage sides & lumpy root underside
    const raw = new THREE.IcosahedronGeometry(0.185, 2);
    const nonIdx = raw.index ? raw.toNonIndexed() : raw;
    if (raw.index) raw.dispose();

    const pos = nonIdx.attributes.position as THREE.BufferAttribute;
    const sx = 1.15 + rand() * 0.45;
    const sy = 0.36 + rand() * 0.16;
    const sz = 0.88 + rand() * 0.42;
    const seed = v * 29.7 + 7.1;

    // 5 vertical/angled shear planes to break spherical silhouette into torn turf slabs
    const planes: Array<{ nx: number; ny: number; nz: number; d: number }> = [];
    for (let p = 0; p < 5; p++) {
      const ang = (p / 5) * Math.PI * 2 + (rand() - 0.5) * 0.45;
      const tilt = (rand() - 0.5) * 0.42;
      const n = normalize({ x: Math.cos(ang), y: tilt, z: Math.sin(ang) });
      planes.push({ nx: n.x, ny: n.y, nz: n.z, d: 0.095 + rand() * 0.055 });
    }

    for (let i = 0; i < pos.count; i++) {
      const ox = pos.getX(i);
      const oy = pos.getY(i);
      const oz = pos.getZ(i);
      // Sample noise using quantized original coords so shared triangle corners deform identically
      const qx = Math.round(ox * 40);
      const qy = Math.round(oy * 40);
      const qz = Math.round(oz * 40);
      const n1 = spatialHash3(qx, qy, qz, seed);
      const n2 = Math.sin(ox * 20.0 + seed) * Math.cos(oz * 18.0 - seed * 0.7) * Math.sin(oy * 14.0 + 1.2);
      const disp = 1.0 + n1 * 0.22 + n2 * 0.16;
      const flatY = oy < 0 ? oy * 0.74 : oy;

      let x = ox * sx * disp;
      let y = flatY * sy * disp;
      let z = oz * sz * disp;

      for (const pl of planes) {
        const proj = x * pl.nx + y * pl.ny + z * pl.nz;
        if (proj > pl.d) {
          const push = (proj - pl.d) * 0.92;
          x -= pl.nx * push;
          y -= pl.ny * push;
          z -= pl.nz * push;
        }
      }
      pos.setXYZ(i, x, y, z);
    }

    variants.push(
      finalizeSculptedGeometry(nonIdx, (_x, y, _z, _nx, ny) => (ny > 0.42 && y > -0.01 ? 0.08 : 0.92)),
    );
  }
  return variants;
}

/**
 * Generates sculpted forged-iron architectural hardware variants (beveled L-brackets,
 * twisted riveted tie-straps, and sheared hinge plates) replacing plain BoxGeometry.
 */
export function createIronHardwareVariants(variantCount = 3): THREE.BufferGeometry[] {
  const variants: THREE.BufferGeometry[] = [];
  for (let v = 0; v < variantCount; v++) {
    const rand = seededRand(v * 149 + 83);
    const shape = new THREE.Shape();
    if (v % 3 === 0) {
      // Forged corner L-bracket with chamfered heel
      shape.moveTo(-0.11, -0.04);
      shape.lineTo(0.11, -0.04);
      shape.lineTo(0.11, -0.008);
      shape.lineTo(-0.068, -0.008);
      shape.lineTo(-0.068, 0.085);
      shape.lineTo(-0.11, 0.085);
      shape.closePath();
    } else if (v % 3 === 1) {
      // Flared riveted medieval iron tie-strap
      shape.moveTo(-0.14, -0.022);
      shape.lineTo(-0.08, -0.032);
      shape.lineTo(0.08, -0.028);
      shape.lineTo(0.13, -0.042);
      shape.lineTo(0.14, 0.022);
      shape.lineTo(0.06, 0.03);
      shape.lineTo(-0.07, 0.026);
      shape.lineTo(-0.135, 0.036);
      shape.closePath();
    } else {
      // Notched sheared hinge-plate / spike
      shape.moveTo(-0.12, -0.038);
      shape.lineTo(0.09, -0.026);
      shape.lineTo(0.135, 0.0);
      shape.lineTo(0.085, 0.03);
      shape.lineTo(-0.12, 0.042);
      shape.lineTo(-0.10, 0.0);
      shape.closePath();
    }

    const raw = new THREE.ExtrudeGeometry(shape, {
      depth: 0.038 + rand() * 0.016,
      bevelEnabled: true,
      bevelThickness: 0.006,
      bevelSize: 0.006,
      bevelSegments: 2,
      curveSegments: 2,
    });
    const pos = raw.attributes.position as THREE.BufferAttribute;
    const twist = (rand() - 0.5) * 2.2;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const z = pos.getZ(i);
      pos.setXYZ(i, x, y + x * x * 1.1, z + x * y * twist);
    }
    raw.rotateX(-Math.PI * 0.5);
    variants.push(
      finalizeSculptedGeometry(raw, (_x, _y, _z, nx, ny, nz) => (Math.abs(nx) > 0.78 || Math.abs(nz) > 0.78 || Math.abs(ny) < 0.4 ? 0.9 : 0.0)),
    );
  }
  return variants;
}

function recenterPolyFaces(faces: PolyFace[], offset: Vec3): PolyFace[] {
  return faces.map((f) => ({
    normal: { ...f.normal },
    isInner: f.isInner,
    vertices: f.vertices.map((v) => ({
      x: v.x - offset.x,
      y: v.y - offset.y,
      z: v.z - offset.z,
    })),
  }));
}

/**
 * Pure-math progressive cleavage for partially damaged blocks & snapping beams (Node-testable).
 * Supports:
 * - 'split': snaps elongated beams/pillars across an oblique fractured cleavage plane into two surviving sub-bodies + break shards.
 * - 'chip': cleaves a struck corner/face off a block into 2-4 Voronoi shards while sculpting the surviving masonry/wood/glass block.
 */
export function computePartialCleavage(
  halfExtents: Vec3,
  material: BlockMaterialType,
  localImpact: Vec3,
  localDir: Vec3,
  severity: number,
  seed: number,
  existingFaces?: PolyFace[],
): PartialCleavageData | null {
  const rand = seededRand(seed);
  const baseFaces = existingFaces && existingFaces.length >= 4
    ? existingFaces
    : createBoxPolyhedron(halfExtents.x, halfExtents.y, halfExtents.z);

  const dims = [halfExtents.x, halfExtents.y, halfExtents.z];
  let majorAxis: 0 | 1 | 2 = 0;
  if (dims[1] > dims[majorAxis]) majorAxis = 1;
  if (dims[2] > dims[majorAxis]) majorAxis = 2;
  const minDim = Math.min(dims[0], dims[1], dims[2]);
  const maxDim = dims[majorAxis];
  const aspect = maxDim / Math.max(0.05, minDim);
  const grainAxis = majorAxis;

  const impArr = [localImpact.x, localImpact.y, localImpact.z];
  const projMajor = impArr[majorAxis];
  const canBeamSplit =
    aspect >= 2.2 &&
    maxDim >= 0.75 &&
    Math.abs(projMajor) < maxDim * 0.62 &&
    (material === 'wood' || material === 'stone') &&
    severity >= 0.45;

  if (canBeamSplit) {
    // Snap elongated beam/column along an oblique splintered/scarf cleavage plane
    const splitCoord = Math.max(-maxDim * 0.48, Math.min(maxDim * 0.48, projMajor));
    const nVec: Vec3 = {
      x: majorAxis === 0 ? 1 : (rand() - 0.5) * 0.65,
      y: majorAxis === 1 ? 1 : (rand() - 0.5) * 0.55,
      z: majorAxis === 2 ? 1 : (rand() - 0.5) * 0.65,
    };
    const planeN = normalize(nVec);
    const planeCenter: Vec3 = {
      x: majorAxis === 0 ? splitCoord : 0,
      y: majorAxis === 1 ? splitCoord : 0,
      z: majorAxis === 2 ? splitCoord : 0,
    };
    const planeD = dot(planeN, planeCenter);
    const gap = Math.min(0.06, maxDim * 0.045);

    const facesA = clipConvexPolyhedron(baseFaces, planeN, planeD - gap, true);
    const negN: Vec3 = { x: -planeN.x, y: -planeN.y, z: -planeN.z };
    const facesB = clipConvexPolyhedron(baseFaces, negN, -(planeD + gap), true);
    if (facesA && facesB && facesA.length >= 4 && facesB.length >= 4) {
      const dataA = finalizeFacesToPieceData(
        facesA,
        halfExtents,
        localImpact,
        material,
        grainAxis,
        seed + 11,
      );
      const dataB = finalizeFacesToPieceData(
        facesB,
        halfExtents,
        localImpact,
        material,
        grainAxis,
        seed + 29,
      );
      if (dataA && dataB && dataA.volumeRatio >= 0.16 && dataB.volumeRatio >= 0.16) {
        const recenteredA = recenterPolyFaces(facesA, dataA.localOffset);
        const recenteredB = recenterPolyFaces(facesB, dataB.localOffset);

        // Generate 2-3 small break-zone shards from the cleavage seam
        const detachedPieces: FracturePieceData[] = [];
        const seamHalf: Vec3 = {
          x: Math.max(0.06, Math.min(halfExtents.x, majorAxis === 0 ? gap * 2.4 : halfExtents.x * 0.72)),
          y: Math.max(0.06, Math.min(halfExtents.y, majorAxis === 1 ? gap * 2.4 : halfExtents.y * 0.72)),
          z: Math.max(0.06, Math.min(halfExtents.z, majorAxis === 2 ? gap * 2.4 : halfExtents.z * 0.72)),
        };
        const seamSeeds = generate3DVoronoiFractureData(
          seamHalf,
          material,
          { x: 0, y: 0, z: 0 },
          seed + 71,
        );
        for (let k = 0; k < Math.min(3, seamSeeds.length); k++) {
          const sp = seamSeeds[k];
          sp.localOffset.x += planeCenter.x;
          sp.localOffset.y += planeCenter.y;
          sp.localOffset.z += planeCenter.z;
          detachedPieces.push(sp);
        }

        return {
          kind: 'split',
          survivorA: {
            polyFaces: recenteredA,
            halfExtents: dataA.halfExtents,
            centroidOffset: dataA.localOffset,
            volumeRatio: dataA.volumeRatio,
            pieceData: dataA,
          },
          survivorB: {
            polyFaces: recenteredB,
            halfExtents: dataB.halfExtents,
            centroidOffset: dataB.localOffset,
            volumeRatio: dataB.volumeRatio,
            pieceData: dataB,
          },
          detachedPieces,
        };
      }
    }
  }

  // Localized corner/face cleavage: slice off 18%-36% near localImpact while keeping sturdy core survivor
  const clampedImp: Vec3 = {
    x: Math.max(-halfExtents.x, Math.min(halfExtents.x, localImpact.x)),
    y: Math.max(-halfExtents.y, Math.min(halfExtents.y, localImpact.y)),
    z: Math.max(-halfExtents.z, Math.min(halfExtents.z, localImpact.z)),
  };
  let cutNormalRaw: Vec3 = {
    x: clampedImp.x / Math.max(0.08, halfExtents.x) - localDir.x * 0.35 + (rand() - 0.5) * 0.38,
    y: clampedImp.y / Math.max(0.08, halfExtents.y) - localDir.y * 0.35 + (rand() - 0.5) * 0.38,
    z: clampedImp.z / Math.max(0.08, halfExtents.z) - localDir.z * 0.35 + (rand() - 0.5) * 0.38,
  };
  if (Math.hypot(cutNormalRaw.x, cutNormalRaw.y, cutNormalRaw.z) < 0.15) {
    cutNormalRaw = { x: 0.72, y: 0.55, z: 0.42 };
  }
  const cutN = normalize(cutNormalRaw);

  // Compute support extent along cutN so cleavage removes ~22-34% depth from that side
  let minProj = Infinity;
  let maxProj = -Infinity;
  for (const f of baseFaces) {
    for (const v of f.vertices) {
      const p = dot(v, cutN);
      if (p < minProj) minProj = p;
      if (p > maxProj) maxProj = p;
    }
  }
  const span = maxProj - minProj;
  if (span < 0.08) return null;
  const chipFraction = 0.22 + Math.min(0.14, severity * 0.12);
  const cutD = maxProj - span * chipFraction;

  const survivorFaces = clipConvexPolyhedron(baseFaces, cutN, cutD, true);
  const chipCapFaces = clipConvexPolyhedron(
    baseFaces,
    { x: -cutN.x, y: -cutN.y, z: -cutN.z },
    -cutD,
    true,
  );
  if (!survivorFaces || survivorFaces.length < 4 || !chipCapFaces || chipCapFaces.length < 4) {
    return null;
  }

  const survivorData = finalizeFacesToPieceData(
    survivorFaces,
    halfExtents,
    localImpact,
    material,
    grainAxis,
    seed + 37,
  );
  if (!survivorData || survivorData.volumeRatio < 0.42) return null;

  // Sub-fracture the detached cap polyhedron into 2..4 sharp Voronoi shards
  const capSummary = finalizeFacesToPieceData(
    chipCapFaces,
    halfExtents,
    localImpact,
    material,
    grainAxis,
    seed + 51,
  );
  const detachedPieces: FracturePieceData[] = [];
  if (capSummary) {
    const splitDirA = normalize({
      x: cutN.z + (rand() - 0.5) * 0.4,
      y: cutN.x + (rand() - 0.5) * 0.4,
      z: -cutN.y + (rand() - 0.5) * 0.4,
    });
    const dSplit = dot(capSummary.localOffset, splitDirA);
    const subA = clipConvexPolyhedron(chipCapFaces, splitDirA, dSplit, true);
    const subB = clipConvexPolyhedron(
      chipCapFaces,
      { x: -splitDirA.x, y: -splitDirA.y, z: -splitDirA.z },
      -dSplit,
      true,
    );
    const subPolys = [subA, subB].filter((p): p is PolyFace[] => Boolean(p && p.length >= 4));
    if (subPolys.length > 0) {
      for (let s = 0; s < subPolys.length; s++) {
        const piece = finalizeFacesToPieceData(
          subPolys[s],
          halfExtents,
          localImpact,
          material,
          grainAxis,
          seed + 91 + s * 19,
        );
        if (piece) detachedPieces.push(piece);
      }
    } else {
      detachedPieces.push(capSummary);
    }
  }

  return {
    kind: 'chip',
    survivorA: {
      polyFaces: recenterPolyFaces(survivorFaces, survivorData.localOffset),
      halfExtents: survivorData.halfExtents,
      centroidOffset: survivorData.localOffset,
      volumeRatio: survivorData.volumeRatio,
      pieceData: survivorData,
    },
    detachedPieces,
  };
}

/**
 * Creates a tessellated metal armor block geometry supporting true plastic vertex denting
 * with per-vertex plastic strain stored in aInnerFace (`0` = smooth forged steel, `>0` = bruised/tempered crease).
 */
export function createTessellatedMetalGeometry(hx: number, hy: number, hz: number): THREE.BufferGeometry {
  const segX = Math.max(4, Math.min(10, Math.round(hx * 6)));
  const segY = Math.max(4, Math.min(10, Math.round(hy * 6)));
  const segZ = Math.max(4, Math.min(10, Math.round(hz * 6)));
  const raw = new THREE.BoxGeometry(hx * 2, hy * 2, hz * 2, segX, segY, segZ);
  const geo = raw.index ? raw.toNonIndexed() : raw;
  if (raw.index) raw.dispose();
  const count = geo.attributes.position.count;
  geo.setAttribute('aInnerFace', new THREE.BufferAttribute(new Float32Array(count), 1));
  geo.setAttribute('aChunkFX', new THREE.BufferAttribute(new Float32Array(count * 2), 2));
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

/**
 * Plastically indents a tessellated metal BufferGeometry around `localImpact` with a
 * volume-conserving extruded rim bulge and heat-temper strain attribute (`aInnerFace`).
 */
export function deformMetalGeometry(
  geo: THREE.BufferGeometry,
  halfExtents: Vec3,
  localImpact: Vec3,
  localDir: Vec3,
  radius: number,
  depth: number,
  seed = 1,
): void {
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const inner = geo.attributes.aInnerFace as THREE.BufferAttribute | undefined;
  const r = Math.max(0.22, radius);
  const maxR = r * 1.48;
  const dirLen = Math.hypot(localDir.x, localDir.y, localDir.z);
  const dx = dirLen > 1e-4 ? localDir.x / dirLen : -Math.sign(localImpact.x || 1);
  const dy = dirLen > 1e-4 ? localDir.y / dirLen : 0;
  const dz = dirLen > 1e-4 ? localDir.z / dirLen : 0;
  const minFloorX = halfExtents.x * 0.28;
  const minFloorY = halfExtents.y * 0.28;
  const minFloorZ = halfExtents.z * 0.28;

  for (let i = 0; i < pos.count; i++) {
    const vx = pos.getX(i);
    const vy = pos.getY(i);
    const vz = pos.getZ(i);
    const dist = Math.hypot(vx - localImpact.x, vy - localImpact.y, vz - localImpact.z);
    if (dist > maxR) continue;

    const u = dist / r;
    const craterPush = u < 0.85 ? Math.pow(1 - (u / 0.85) * (u / 0.85), 1.5) * depth : 0;
    const rimBulge = Math.exp(-Math.pow((u - 0.96) / 0.24, 2)) * depth * 0.34;
    const ripple = (spatialHash3(vx * 8, vy * 8, vz * 8, seed) * 0.14 + 0.86);

    // Direction away from center for rim bulge, inward along impact dir for dent crater
    const cLen = Math.hypot(vx, vy, vz) || 1;
    const outX = vx / cLen;
    const outY = vy / cLen;
    const outZ = vz / cLen;

    let nx = vx + dx * craterPush * ripple + outX * rimBulge;
    let ny = vy + dy * craterPush * ripple + outY * rimBulge;
    let nz = vz + dz * craterPush * ripple + outZ * rimBulge;

    // Prevent concave faces from collapsing completely across thin plate center
    if (Math.sign(vx) === Math.sign(nx) && Math.abs(nx) < minFloorX && Math.abs(vx) > minFloorX) {
      nx = Math.sign(vx) * minFloorX;
    }
    if (Math.sign(vy) === Math.sign(ny) && Math.abs(ny) < minFloorY && Math.abs(vy) > minFloorY) {
      ny = Math.sign(vy) * minFloorY;
    }
    if (Math.sign(vz) === Math.sign(nz) && Math.abs(nz) < minFloorZ && Math.abs(vz) > minFloorZ) {
      nz = Math.sign(vz) * minFloorZ;
    }

    pos.setXYZ(i, nx, ny, nz);
    if (inner) {
      const strain = Math.min(1, inner.getX(i) + (craterPush > 0.01 ? 0.82 : rimBulge * 2.2));
      inner.setX(i, strain);
    }
  }

  pos.needsUpdate = true;
  if (inner) inner.needsUpdate = true;
  geo.computeVertexNormals();
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
}

/**
 * Splits a convex Voronoi chunk polyhedron into 2 complementary angular sub-chunks upon
 * high-velocity secondary slam against terrain or masonry (pure Node-testable).
 */
export function subdivideChunkByPlane(
  polyFaces: PolyFace[],
  halfExtents: Vec3,
  material: BlockMaterialType,
  seed: number,
): [FracturePieceData, FracturePieceData] | null {
  if (!polyFaces || polyFaces.length < 4) return null;
  const rand = seededRand(seed * 71 + 19);
  // Bias cut plane across longest axis of the chunk so long pieces break cleanly
  let majorAxis: 0 | 1 | 2 = 0;
  if (halfExtents.y > halfExtents.x && halfExtents.y >= halfExtents.z) majorAxis = 1;
  else if (halfExtents.z > halfExtents.x && halfExtents.z >= halfExtents.y) majorAxis = 2;

  const n = normalize({
    x: (majorAxis === 0 ? 0.92 : 0.25) * (rand() < 0.5 ? 1 : -1) + (rand() - 0.5) * 0.45,
    y: (majorAxis === 1 ? 0.92 : 0.25) * (rand() < 0.5 ? 1 : -1) + (rand() - 0.5) * 0.45,
    z: (majorAxis === 2 ? 0.92 : 0.25) * (rand() < 0.5 ? 1 : -1) + (rand() - 0.5) * 0.45,
  });
  const offset = (rand() - 0.5) * Math.min(halfExtents.x, halfExtents.y, halfExtents.z) * 0.35;
  const facesA = clipConvexPolyhedron(polyFaces, n, offset, true);
  const facesB = clipConvexPolyhedron(polyFaces, { x: -n.x, y: -n.y, z: -n.z }, -offset, true);
  if (!facesA || !facesB) return null;

  const pieceA = finalizeFacesToPieceData(
    facesA,
    halfExtents,
    { x: 0, y: -halfExtents.y * 0.5, z: 0 },
    material,
    majorAxis,
    seed + 7,
  );
  const pieceB = finalizeFacesToPieceData(
    facesB,
    halfExtents,
    { x: 0, y: -halfExtents.y * 0.5, z: 0 },
    material,
    majorAxis,
    seed + 23,
  );
  if (!pieceA || !pieceB) return null;
  return [pieceA, pieceB];
}

export interface ArchitecturalTrimVariantSet {
  slateShingle: THREE.BufferGeometry;
  woodTrim: THREE.BufferGeometry;
  mortarWedge: THREE.BufferGeometry;
  windowMuntin: THREE.BufferGeometry;
}

/**
 * Creates 4 sculpted role-matched architectural trim debris archetypes (beveled slate shingle,
 * notched oak molding/cornice bar, craggy lime-mortar corbel wedge, and snapped window muntin)
 * laid flat in XZ with non-indexed UVs, aInnerFace, and aChunkFX attributes.
 */
export function createArchitecturalTrimVariants(): ArchitecturalTrimVariantSet {
  // 1. Beveled tapered medieval slate roof shingle with chipped corner notch
  const shingleShape = new THREE.Shape();
  shingleShape.moveTo(-0.16, -0.11);
  shingleShape.lineTo(0.14, -0.105);
  shingleShape.lineTo(0.16, -0.02);
  shingleShape.lineTo(0.11, 0.04);
  shingleShape.lineTo(0.14, 0.10);
  shingleShape.lineTo(-0.15, 0.115);
  shingleShape.lineTo(-0.17, 0.01);
  shingleShape.closePath();
  const rawShingle = new THREE.ExtrudeGeometry(shingleShape, {
    depth: 0.024,
    bevelEnabled: true,
    bevelThickness: 0.007,
    bevelSize: 0.008,
    bevelSegments: 2,
    curveSegments: 1,
  });
  rawShingle.rotateX(-Math.PI * 0.5);
  const slateShingle = finalizeSculptedGeometry(rawShingle, (_x, _y, _z, _nx, ny) =>
    Math.abs(ny) < 0.78 ? 0.85 : 0.15,
  );

  // 2. Notched dark-oak cornice / rafter molding bar with jagged snap end
  const trimShape = new THREE.Shape();
  trimShape.moveTo(-0.26, -0.042);
  trimShape.lineTo(0.19, -0.042);
  trimShape.lineTo(0.28, -0.014);
  trimShape.lineTo(0.21, 0.015);
  trimShape.lineTo(0.26, 0.038);
  trimShape.lineTo(-0.24, 0.044);
  trimShape.lineTo(-0.28, 0.0);
  trimShape.closePath();
  const rawTrim = new THREE.ExtrudeGeometry(trimShape, {
    depth: 0.036,
    bevelEnabled: true,
    bevelThickness: 0.007,
    bevelSize: 0.006,
    bevelSegments: 2,
    curveSegments: 1,
  });
  rawTrim.rotateX(-Math.PI * 0.5);
  const woodTrim = finalizeSculptedGeometry(rawTrim, (x, _y, _z, _nx, ny) =>
    x > 0.16 || Math.abs(ny) < 0.72 ? 0.92 : 0.08,
  );

  // 3. Craggy angular lime-mortar / carved corbel wedge
  let mortarPoly: PolyFace[] | null = createBoxPolyhedron(0.19, 0.08, 0.14);
  const mCuts: Array<[Vec3, number]> = [
    [{ x: 0.75, y: 0.58, z: 0.32 }, 0.095],
    [{ x: -0.72, y: 0.45, z: -0.52 }, 0.095],
    [{ x: 0.25, y: -0.82, z: 0.51 }, 0.075],
    [{ x: -0.55, y: -0.35, z: 0.75 }, 0.09],
    [{ x: 0.42, y: 0.74, z: -0.52 }, 0.085],
  ];
  for (const [n, d] of mCuts) {
    if (mortarPoly) {
      const cl = clipConvexPolyhedron(mortarPoly, normalize(n), d, true);
      if (cl && cl.length >= 4) mortarPoly = cl;
    }
  }
  const mortarData = finalizeFacesToPieceData(
    mortarPoly ?? createBoxPolyhedron(0.16, 0.07, 0.12),
    { x: 0.2, y: 0.1, z: 0.15 },
    { x: 0, y: 0, z: 0 },
    'stone',
    0,
    409,
  )!;
  const mortarWedge = buildFractureBufferGeometry(mortarData);

  // 4. Snapped leaded-iron/timber window muntin cross-bar
  const muntinShape = new THREE.Shape();
  muntinShape.moveTo(-0.22, -0.025);
  muntinShape.lineTo(-0.04, -0.025);
  muntinShape.lineTo(-0.04, -0.12);
  muntinShape.lineTo(0.035, -0.11);
  muntinShape.lineTo(0.04, -0.025);
  muntinShape.lineTo(0.21, -0.022);
  muntinShape.lineTo(0.24, 0.018);
  muntinShape.lineTo(0.04, 0.025);
  muntinShape.lineTo(0.03, 0.115);
  muntinShape.lineTo(-0.035, 0.105);
  muntinShape.lineTo(-0.04, 0.025);
  muntinShape.lineTo(-0.23, 0.022);
  muntinShape.closePath();
  const rawMuntin = new THREE.ExtrudeGeometry(muntinShape, {
    depth: 0.022,
    bevelEnabled: true,
    bevelThickness: 0.005,
    bevelSize: 0.005,
    bevelSegments: 2,
    curveSegments: 1,
  });
  rawMuntin.rotateX(-Math.PI * 0.5);
  const windowMuntin = finalizeSculptedGeometry(rawMuntin, (_x, _y, _z, _nx, ny) =>
    Math.abs(ny) < 0.72 ? 0.88 : 0.05,
  );

  return { slateShingle, woodTrim, mortarWedge, windowMuntin };
}
