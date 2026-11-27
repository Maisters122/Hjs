import * as THREE from 'three';
import type { BirdType, BlockMaterialType, BlockRole, DamageMode, Quat, Vec3 } from './types';
import type { TextureLibrary } from './textures';
import { createFractureSurfaceMaterial, createSoilClodMaterial, groundHeightAt } from './models';
import {
  buildFractureBufferGeometry,
  createArchitecturalTrimVariants,
  createIronHardwareVariants,
  createSecondaryDebrisVariants,
  createSoilClodVariants,
  generateFracturePieces,
  subdivideChunkByPlane,
  type FracturePieceData,
  type PolyFace,
} from './fracture';
import type { TerrainFloorSample } from './terrainReaction';

export interface ActiveBlockObstacle {
  position: Vec3;
  halfExtents: Vec3;
  quaternion?: Quat;
}

export interface HullBodyState {
  px: number;
  py: number;
  pz: number;
  vx: number;
  vy: number;
  vz: number;
  qx: number;
  qy: number;
  qz: number;
  qw: number;
  avx: number;
  avy: number;
  avz: number;
  invMass: number;
  invInertia: number;
  bounce: number;
  friction: number;
  contactPoints: Vec3[];
}

export interface HullFloorSolveResult {
  onGround: boolean;
  maxImpactVy: number;
  slipSpeed: number;
  contactX: number;
  contactY: number;
  contactZ: number;
}

const _hullResult: HullFloorSolveResult = {
  onGround: false,
  maxImpactVy: 0,
  slipSpeed: 0,
  contactX: 0,
  contactY: 0,
  contactZ: 0,
};

/**
 * Zero-allocation Multi-Point Convex Hull XPBD + impulse solver against terrain heightfield & slope normals.
 * Tests each extreme hull vertex so slabs & angular boulders tilt flush onto crater slopes and rubble piles.
 */
export function solveHullPointsAgainstFloor(
  c: HullBodyState,
  sampleFloor: (x: number, z: number, out: TerrainFloorSample) => TerrainFloorSample,
  floorOut: TerrainFloorSample,
  subDt: number,
): HullFloorSolveResult {
  _hullResult.onGround = false;
  _hullResult.maxImpactVy = 0;
  _hullResult.slipSpeed = 0;
  _hullResult.contactX = c.px;
  _hullResult.contactY = c.py;
  _hullResult.contactZ = c.pz;

  const pts = c.contactPoints;
  const ptCount = pts.length;
  if (ptCount === 0) return _hullResult;

  const qx = c.qx;
  const qy = c.qy;
  const qz = c.qz;
  const qw = c.qw;

  // First pass: find contacts and maximum penetration
  let hitCount = 0;
  let maxPen = 0;
  for (let i = 0; i < ptCount; i++) {
    const p = pts[i];
    // q * p * q^-1
    const ix = qw * p.x + qy * p.z - qz * p.y;
    const iy = qw * p.y + qz * p.x - qx * p.z;
    const iz = qw * p.z + qx * p.y - qy * p.x;
    const iw = -qx * p.x - qy * p.y - qz * p.z;

    const rx = ix * qw + iw * -qx + iy * -qz - iz * -qy;
    const ry = iy * qw + iw * -qy + iz * -qx - ix * -qz;
    const rz = iz * qw + iw * -qz + ix * -qy - iy * -qx;

    const wx = c.px + rx;
    const wy = c.py + ry;
    const wz = c.pz + rz;

    const fl = sampleFloor(wx, wz, floorOut);
    const pen = (fl.height - wy) * fl.ny;
    if (pen <= -0.025) continue;

    if (pen > 0) {
      hitCount++;
      if (pen > maxPen) {
        maxPen = pen;
        _hullResult.contactX = wx;
        _hullResult.contactY = fl.height;
        _hullResult.contactZ = wz;
      }
    }
  }

  if (hitCount === 0 && maxPen <= 0) {
    // Check resting tolerance within 2.5cm of floor
    for (let i = 0; i < ptCount; i++) {
      const p = pts[i];
      const ix = qw * p.x + qy * p.z - qz * p.y;
      const iy = qw * p.y + qz * p.x - qx * p.z;
      const iz = qw * p.z + qx * p.y - qy * p.x;
      const iw = -qx * p.x - qy * p.y - qz * p.z;
      const rx = ix * qw + iw * -qx + iy * -qz - iz * -qy;
      const ry = iy * qw + iw * -qy + iz * -qx - ix * -qz;
      const rz = iz * qw + iw * -qz + ix * -qy - iy * -qx;
      const fl = sampleFloor(c.px + rx, c.pz + rz, floorOut);
      if (c.py + ry <= fl.height + 0.024 && c.vy <= 0.45 && c.vy >= -0.95) {
        _hullResult.onGround = true;
        break;
      }
    }
    return _hullResult;
  }

  _hullResult.onGround = true;
  const invContactScale = 1 / Math.max(1, hitCount);

  for (let i = 0; i < ptCount; i++) {
    const p = pts[i];
    const ix = qw * p.x + qy * p.z - qz * p.y;
    const iy = qw * p.y + qz * p.x - qx * p.z;
    const iz = qw * p.z + qx * p.y - qy * p.x;
    const iw = -qx * p.x - qy * p.y - qz * p.z;

    const rx = ix * qw + iw * -qx + iy * -qz - iz * -qy;
    const ry = iy * qw + iw * -qy + iz * -qx - ix * -qz;
    const rz = iz * qw + iw * -qz + ix * -qy - iy * -qx;

    const wx = c.px + rx;
    const wy = c.py + ry;
    const wz = c.pz + rz;

    const fl = sampleFloor(wx, wz, floorOut);
    const pen = (fl.height - wy) * fl.ny;
    if (pen <= 0) continue;

    const nx = fl.nx;
    const ny = fl.ny;
    const nz = fl.nz;

    // XPBD positional + angular tilt compliance so polygonal slabs lie flush across slopes
    const rCrossNx = ry * nz - rz * ny;
    const rCrossNy = rz * nx - rx * nz;
    const rCrossNz = rx * ny - ry * nx;
    const wEff =
      c.invMass +
      c.invInertia * (rCrossNx * rCrossNx + rCrossNy * rCrossNy + rCrossNz * rCrossNz);

    if (wEff > 1e-6) {
      const posLambda = (pen * 0.72 * invContactScale) / wEff;
      c.px += nx * posLambda * c.invMass;
      c.py += ny * posLambda * c.invMass;
      c.pz += nz * posLambda * c.invMass;

      // Apply gentle positional tilt correction scaled by subDt
      const tiltScale = Math.min(0.45, subDt * 18) * posLambda * c.invInertia;
      c.avx += rCrossNx * tiltScale * 24;
      c.avy += rCrossNy * tiltScale * 24;
      c.avz += rCrossNz * tiltScale * 24;
    }

    // Velocity-level normal & Coulomb friction impulse at contact point
    const vpx = c.vx + (c.avy * rz - c.avz * ry);
    const vpy = c.vy + (c.avz * rx - c.avx * rz);
    const vpz = c.vz + (c.avx * ry - c.avy * rx);

    const vn = vpx * nx + vpy * ny + vpz * nz;
    if (vn < 0) {
      const impactVn = -vn;
      if (impactVn > _hullResult.maxImpactVy) {
        _hullResult.maxImpactVy = impactVn;
      }
      const e = impactVn > 1.35 ? c.bounce : 0.0;
      const jn = (-(1 + e) * vn * invContactScale) / Math.max(1e-5, wEff);

      const jnx = nx * jn;
      const jny = ny * jn;
      const jnz = nz * jn;
      c.vx += jnx * c.invMass;
      c.vy += jny * c.invMass;
      c.vz += jnz * c.invMass;
      c.avx += (ry * jnz - rz * jny) * c.invInertia;
      c.avy += (rz * jnx - rx * jnz) * c.invInertia;
      c.avz += (rx * jny - ry * jnx) * c.invInertia;

      // Tangent Coulomb friction
      const txRaw = vpx - nx * vn;
      const tyRaw = vpy - ny * vn;
      const tzRaw = vpz - nz * vn;
      const tLen = Math.hypot(txRaw, tyRaw, tzRaw);
      if (tLen > _hullResult.slipSpeed) {
        _hullResult.slipSpeed = tLen;
      }
      if (tLen > 1e-4) {
        const tx = txRaw / tLen;
        const ty = tyRaw / tLen;
        const tz = tzRaw / tLen;
        const rCtX = ry * tz - rz * ty;
        const rCtY = rz * tx - rx * tz;
        const rCtZ = rx * ty - ry * tx;
        const wTang =
          c.invMass + c.invInertia * (rCtX * rCtX + rCtY * rCtY + rCtZ * rCtZ);
        const jtRaw = (-tLen * invContactScale) / Math.max(1e-5, wTang);
        const maxFric = jn * c.friction;
        const jt = Math.max(-maxFric, Math.min(maxFric, jtRaw));

        const jfx = tx * jt;
        const jfy = ty * jt;
        const jfz = tz * jt;
        c.vx += jfx * c.invMass;
        c.vy += jfy * c.invMass;
        c.vz += jfz * c.invMass;
        c.avx += (ry * jfz - rz * jfy) * c.invInertia;
        c.avy += (rz * jfx - rx * jfz) * c.invInertia;
        c.avz += (rx * jfy - ry * jfx) * c.invInertia;
      }
    }
  }

  return _hullResult;
}

const _obbQuat = new THREE.Quaternion();
const _obbInvQuat = new THREE.Quaternion();
const _obbRes = { hit: false, onTop: false, impactSpeed: 0 };

/**
 * Multi-point convex hull XPBD + impulse solver against rotated fortress OBBs so Voronoi chunks
 * tilt, catch edges, and come to rest naturally atop diagonal beams and masonry ledges.
 */
export function solveHullPointsAgainstOBB(
  c: HullBodyState,
  ob: ActiveBlockObstacle,
  subDt: number,
  bounce: number,
  slideF: number,
  angF: number,
): { hit: boolean; onTop: boolean; impactSpeed: number } {
  _obbRes.hit = false;
  _obbRes.onTop = false;
  _obbRes.impactSpeed = 0;

  const dxC = c.px - ob.position.x;
  const dyC = c.py - ob.position.y;
  const dzC = c.pz - ob.position.z;
  const obDiag = Math.hypot(ob.halfExtents.x, ob.halfExtents.y, ob.halfExtents.z) + 1.85;
  if (dxC * dxC + dyC * dyC + dzC * dzC > obDiag * obDiag) {
    return _obbRes;
  }

  if (ob.quaternion) {
    _obbQuat.set(ob.quaternion.x, ob.quaternion.y, ob.quaternion.z, ob.quaternion.w);
    _obbInvQuat.copy(_obbQuat).invert();
  } else {
    _obbQuat.set(0, 0, 0, 1);
    _obbInvQuat.set(0, 0, 0, 1);
  }

  const pts = c.contactPoints;
  const ptCount = pts.length;
  if (ptCount === 0) return _obbRes;

  const qx = c.qx;
  const qy = c.qy;
  const qz = c.qz;
  const qw = c.qw;
  const oqx = _obbQuat.x;
  const oqy = _obbQuat.y;
  const oqz = _obbQuat.z;
  const oqw = _obbQuat.w;
  const iqx = _obbInvQuat.x;
  const iqy = _obbInvQuat.y;
  const iqz = _obbInvQuat.z;
  const iqw = _obbInvQuat.w;

  const hx = ob.halfExtents.x;
  const hy = ob.halfExtents.y;
  const hz = ob.halfExtents.z;

  let hitCount = 0;
  for (let i = 0; i < ptCount; i++) {
    const p = pts[i];
    const ix = qw * p.x + qy * p.z - qz * p.y;
    const iy = qw * p.y + qz * p.x - qx * p.z;
    const iz = qw * p.z + qx * p.y - qy * p.x;
    const iw = -qx * p.x - qy * p.y - qz * p.z;
    const rx = ix * qw + iw * -qx + iy * -qz - iz * -qy;
    const ry = iy * qw + iw * -qy + iz * -qx - ix * -qz;
    const rz = iz * qw + iw * -qz + ix * -qy - iy * -qx;

    const relX = c.px + rx - ob.position.x;
    const relY = c.py + ry - ob.position.y;
    const relZ = c.pz + rz - ob.position.z;

    const tx = iqw * relX + iqy * relZ - iqz * relY;
    const ty = iqw * relY + iqz * relX - iqx * relZ;
    const tz = iqw * relZ + iqx * relY - iqy * relX;
    const tw = -iqx * relX - iqy * relY - iqz * relZ;
    const lx = tx * iqw + tw * -iqx + ty * -iqz - tz * -iqy;
    const ly = ty * iqw + tw * -iqy + tz * -iqx - tx * -iqz;
    const lz = tz * iqw + tw * -iqz + tx * -iqy - ty * -iqx;

    if (Math.abs(lx) < hx && Math.abs(ly) < hy && Math.abs(lz) < hz) {
      hitCount++;
    }
  }

  if (hitCount === 0) return _obbRes;
  _obbRes.hit = true;
  const invContactScale = 1 / hitCount;

  for (let i = 0; i < ptCount; i++) {
    const p = pts[i];
    const ix = qw * p.x + qy * p.z - qz * p.y;
    const iy = qw * p.y + qz * p.x - qx * p.z;
    const iz = qw * p.z + qx * p.y - qy * p.x;
    const iw = -qx * p.x - qy * p.y - qz * p.z;
    const rx = ix * qw + iw * -qx + iy * -qz - iz * -qy;
    const ry = iy * qw + iw * -qy + iz * -qx - ix * -qz;
    const rz = iz * qw + iw * -qz + ix * -qy - iy * -qx;

    const relX = c.px + rx - ob.position.x;
    const relY = c.py + ry - ob.position.y;
    const relZ = c.pz + rz - ob.position.z;

    const tx = iqw * relX + iqy * relZ - iqz * relY;
    const ty = iqw * relY + iqz * relX - iqx * relZ;
    const tz = iqw * relZ + iqx * relY - iqy * relX;
    const tw = -iqx * relX - iqy * relY - iqz * relZ;
    const lx = tx * iqw + tw * -iqx + ty * -iqz - tz * -iqy;
    const ly = ty * iqw + tw * -iqy + tz * -iqx - tx * -iqz;
    const lz = tz * iqw + tw * -iqz + tx * -iqy - ty * -iqx;

    if (Math.abs(lx) >= hx || Math.abs(ly) >= hy || Math.abs(lz) >= hz) continue;

    const ox = hx - Math.abs(lx);
    const oy = hy - Math.abs(ly);
    const oz = hz - Math.abs(lz);

    let lnx = 0;
    let lny = 0;
    let lnz = 0;
    let pen = 0;
    let vertexOnTop = false;
    if (oy <= ox && oy <= oz) {
      const s = ly >= 0 ? 1 : -1;
      lny = s;
      pen = oy;
      if (s > 0) {
        _obbRes.onTop = true;
        vertexOnTop = true;
      }
    } else if (ox <= oz) {
      lnx = lx >= 0 ? 1 : -1;
      pen = ox;
    } else {
      lnz = lz >= 0 ? 1 : -1;
      pen = oz;
    }

    // Rotate local normal back to world space
    const ntx = oqw * lnx + oqy * lnz - oqz * lny;
    const nty = oqw * lny + oqz * lnx - oqx * lnz;
    const ntz = oqw * lnz + oqx * lny - oqy * lnx;
    const ntw = -oqx * lnx - oqy * lny - oqz * lnz;
    const nx = ntx * oqw + ntw * -oqx + nty * -oqz - ntz * -oqy;
    const ny = nty * oqw + ntw * -oqy + ntz * -oqx - ntx * -oqz;
    const nz = ntz * oqw + ntw * -oqz + ntx * -oqy - nty * -oqx;

    const rCrossNx = ry * nz - rz * ny;
    const rCrossNy = rz * nx - rx * nz;
    const rCrossNz = rx * ny - ry * nx;
    const wEff =
      c.invMass +
      c.invInertia * (rCrossNx * rCrossNx + rCrossNy * rCrossNy + rCrossNz * rCrossNz);

    if (wEff > 1e-6) {
      const posLambda = (Math.min(pen, 0.36) * 0.68 * invContactScale) / wEff;
      c.px += nx * posLambda * c.invMass;
      c.py += ny * posLambda * c.invMass;
      c.pz += nz * posLambda * c.invMass;

      const tiltScale = Math.min(0.42, subDt * 18) * posLambda * c.invInertia;
      c.avx += rCrossNx * tiltScale * 22;
      c.avy += rCrossNy * tiltScale * 22;
      c.avz += rCrossNz * tiltScale * 22;
    }

    const vpx = c.vx + (c.avy * rz - c.avz * ry);
    const vpy = c.vy + (c.avz * rx - c.avx * rz);
    const vpz = c.vz + (c.avx * ry - c.avy * rx);
    const vn = vpx * nx + vpy * ny + vpz * nz;
    if (vn < 0) {
      const impSpd = -vn;
      if (impSpd > _obbRes.impactSpeed) _obbRes.impactSpeed = impSpd;
      const e = impSpd > 1.15 ? bounce : 0;
      const jn = (-(1 + e) * vn * invContactScale) / Math.max(1e-5, wEff);
      const jnx = nx * jn;
      const jny = ny * jn;
      const jnz = nz * jn;
      c.vx += jnx * c.invMass;
      c.vy += jny * c.invMass;
      c.vz += jnz * c.invMass;
      c.avx += (ry * jnz - rz * jny) * c.invInertia;
      c.avy += (rz * jnx - rx * jnz) * c.invInertia;
      c.avz += (rx * jny - ry * jnx) * c.invInertia;

      const txRaw = vpx - nx * vn;
      const tyRaw = vpy - ny * vn;
      const tzRaw = vpz - nz * vn;
      const tLen = Math.hypot(txRaw, tyRaw, tzRaw);
      if (tLen > 1e-4) {
        const ftx = txRaw / tLen;
        const fty = tyRaw / tLen;
        const ftz = tzRaw / tLen;
        const rCtX = ry * ftz - rz * fty;
        const rCtY = rz * ftx - rx * ftz;
        const rCtZ = rx * fty - ry * ftx;
        const wTang = c.invMass + c.invInertia * (rCtX * rCtX + rCtY * rCtY + rCtZ * rCtZ);
        const jtRaw = (-tLen * invContactScale) / Math.max(1e-5, wTang);
        const maxFric = jn * c.friction;
        const jt = Math.max(-maxFric, Math.min(maxFric, jtRaw));
        const jfx = ftx * jt;
        const jfy = fty * jt;
        const jfz = ftz * jt;
        c.vx += jfx * c.invMass;
        c.vy += jfy * c.invMass;
        c.vz += jfz * c.invMass;
        c.avx += (ry * jfz - rz * jfy) * c.invInertia;
        c.avy += (rz * jfx - rx * jfz) * c.invInertia;
        c.avz += (rx * jfy - ry * jfx) * c.invInertia;
      }
    }

    if (vertexOnTop) {
      c.vx *= slideF;
      c.vz *= slideF;
      c.avx *= angF;
      c.avy *= angF;
      c.avz *= angF;
    }
  }

  return _obbRes;
}

/**
 * Multi-point XPBD + lever-arm Coulomb impulse solver between two convex Voronoi chunks
 * so stacked chunks lock into stable rubble piles instead of rolling off invisible spheres.
 */
export function solveHullPairXPBD(
  a: HullBodyState,
  b: HullBodyState,
  aBoundRadius: number,
  bBoundRadius: number,
  subDt: number,
): boolean {
  const dx = b.px - a.px;
  const dy = b.py - a.py;
  const dz = b.pz - a.pz;
  const rSum = aBoundRadius + bBoundRadius;
  const distSq = dx * dx + dy * dy + dz * dz;
  if (distSq >= rSum * rSum || distSq <= 1e-6) return false;

  const dist = Math.sqrt(distSq);
  const nx = dx / dist;
  const ny = dy / dist;
  const nz = dz / dist;

  // Support vertex of hull A furthest along +n
  let rAx = nx * aBoundRadius * 0.65;
  let rAy = ny * aBoundRadius * 0.65;
  let rAz = nz * aBoundRadius * 0.65;
  let maxProjA = a.px * nx + a.py * ny + a.pz * nz + aBoundRadius * 0.65;
  if (a.contactPoints.length > 0) {
    maxProjA = -Infinity;
    const qx = a.qx;
    const qy = a.qy;
    const qz = a.qz;
    const qw = a.qw;
    for (let i = 0; i < a.contactPoints.length; i++) {
      const p = a.contactPoints[i];
      const ix = qw * p.x + qy * p.z - qz * p.y;
      const iy = qw * p.y + qz * p.x - qx * p.z;
      const iz = qw * p.z + qx * p.y - qy * p.x;
      const iw = -qx * p.x - qy * p.y - qz * p.z;
      const rx = ix * qw + iw * -qx + iy * -qz - iz * -qy;
      const ry = iy * qw + iw * -qy + iz * -qx - ix * -qz;
      const rz = iz * qw + iw * -qz + ix * -qy - iy * -qx;
      const proj = (a.px + rx) * nx + (a.py + ry) * ny + (a.pz + rz) * nz;
      if (proj > maxProjA) {
        maxProjA = proj;
        rAx = rx;
        rAy = ry;
        rAz = rz;
      }
    }
  }

  // Support vertex of hull B furthest along -n (smallest projection onto +n)
  let rBx = -nx * bBoundRadius * 0.65;
  let rBy = -ny * bBoundRadius * 0.65;
  let rBz = -nz * bBoundRadius * 0.65;
  let minProjB = b.px * nx + b.py * ny + b.pz * nz - bBoundRadius * 0.65;
  if (b.contactPoints.length > 0) {
    minProjB = Infinity;
    const qx = b.qx;
    const qy = b.qy;
    const qz = b.qz;
    const qw = b.qw;
    for (let i = 0; i < b.contactPoints.length; i++) {
      const p = b.contactPoints[i];
      const ix = qw * p.x + qy * p.z - qz * p.y;
      const iy = qw * p.y + qz * p.x - qx * p.z;
      const iz = qw * p.z + qx * p.y - qy * p.x;
      const iw = -qx * p.x - qy * p.y - qz * p.z;
      const rx = ix * qw + iw * -qx + iy * -qz - iz * -qy;
      const ry = iy * qw + iw * -qy + iz * -qx - ix * -qz;
      const rz = iz * qw + iw * -qz + ix * -qy - iy * -qx;
      const proj = (b.px + rx) * nx + (b.py + ry) * ny + (b.pz + rz) * nz;
      if (proj < minProjB) {
        minProjB = proj;
        rBx = rx;
        rBy = ry;
        rBz = rz;
      }
    }
  }

  const pen = Math.min(maxProjA - minProjB, 0.34);
  if (pen <= 0) return false;

  const rACrossNx = rAy * nz - rAz * ny;
  const rACrossNy = rAz * nx - rAx * nz;
  const rACrossNz = rAx * ny - rAy * nx;
  const rBCrossNx = rBy * nz - rBz * ny;
  const rBCrossNy = rBz * nx - rBx * nz;
  const rBCrossNz = rBx * ny - rBy * nx;

  const wEff =
    a.invMass +
    b.invMass +
    a.invInertia * (rACrossNx * rACrossNx + rACrossNy * rACrossNy + rACrossNz * rACrossNz) +
    b.invInertia * (rBCrossNx * rBCrossNx + rBCrossNy * rBCrossNy + rBCrossNz * rBCrossNz);
  if (wEff <= 1e-6) return false;

  const posLambda = (pen * 0.52) / wEff;
  a.px -= nx * posLambda * a.invMass;
  a.py -= ny * posLambda * a.invMass;
  a.pz -= nz * posLambda * a.invMass;
  b.px += nx * posLambda * b.invMass;
  b.py += ny * posLambda * b.invMass;
  b.pz += nz * posLambda * b.invMass;

  const tiltScale = Math.min(0.32, subDt * 14) * posLambda * 18;
  a.avx -= rACrossNx * tiltScale * a.invInertia;
  a.avy -= rACrossNy * tiltScale * a.invInertia;
  a.avz -= rACrossNz * tiltScale * a.invInertia;
  b.avx += rBCrossNx * tiltScale * b.invInertia;
  b.avy += rBCrossNy * tiltScale * b.invInertia;
  b.avz += rBCrossNz * tiltScale * b.invInertia;

  const vAx = a.vx + (a.avy * rAz - a.avz * rAy);
  const vAy = a.vy + (a.avz * rAx - a.avx * rAz);
  const vAz = a.vz + (a.avx * rAy - a.avy * rAx);
  const vBx = b.vx + (b.avy * rBz - b.avz * rBy);
  const vBy = b.vy + (b.avz * rBx - b.avx * rBz);
  const vBz = b.vz + (b.avx * rBy - b.avy * rBx);

  const rvx = vBx - vAx;
  const rvy = vBy - vAy;
  const rvz = vBz - vAz;
  const vn = rvx * nx + rvy * ny + rvz * nz;

  if (vn < 0) {
    const e = -vn > 1.2 ? Math.min(a.bounce, b.bounce) : 0;
    const jn = (-(1 + e) * vn) / wEff;
    const jnx = nx * jn;
    const jny = ny * jn;
    const jnz = nz * jn;

    a.vx -= jnx * a.invMass;
    a.vy -= jny * a.invMass;
    a.vz -= jnz * a.invMass;
    a.avx -= (rAy * jnz - rAz * jny) * a.invInertia;
    a.avy -= (rAz * jnx - rAx * jnz) * a.invInertia;
    a.avz -= (rAx * jny - rAy * jnx) * a.invInertia;

    b.vx += jnx * b.invMass;
    b.vy += jny * b.invMass;
    b.vz += jnz * b.invMass;
    b.avx += (rBy * jnz - rBz * jny) * b.invInertia;
    b.avy += (rBz * jnx - rBx * jnz) * b.invInertia;
    b.avz += (rBx * jny - rBy * jnx) * b.invInertia;

    // Tangential Coulomb friction
    const txRaw = rvx - nx * vn;
    const tyRaw = rvy - ny * vn;
    const tzRaw = rvz - nz * vn;
    const tLen = Math.hypot(txRaw, tyRaw, tzRaw);
    if (tLen > 1e-4) {
      const tx = txRaw / tLen;
      const ty = tyRaw / tLen;
      const tz = tzRaw / tLen;
      const rACtX = rAy * tz - rAz * ty;
      const rACtY = rAz * tx - rAx * tz;
      const rACtZ = rAx * ty - rAy * tx;
      const rBCtX = rBy * tz - rBz * ty;
      const rBCtY = rBz * tx - rBx * tz;
      const rBCtZ = rBx * ty - rBy * tx;
      const wTang =
        a.invMass +
        b.invMass +
        a.invInertia * (rACtX * rACtX + rACtY * rACtY + rACtZ * rACtZ) +
        b.invInertia * (rBCtX * rBCtX + rBCtY * rBCtY + rBCtZ * rBCtZ);
      const mu = 0.5 * (a.friction + b.friction);
      const jtRaw = -tLen / Math.max(1e-5, wTang);
      const maxFric = jn * mu;
      const jt = Math.max(-maxFric, Math.min(maxFric, jtRaw));

      const jfx = tx * jt;
      const jfy = ty * jt;
      const jfz = tz * jt;
      a.vx -= jfx * a.invMass;
      a.vy -= jfy * a.invMass;
      a.vz -= jfz * a.invMass;
      a.avx -= (rAy * jfz - rAz * jfy) * a.invInertia;
      a.avy -= (rAz * jfx - rAx * jfz) * a.invInertia;
      a.avz -= (rAx * jfy - rAy * jfx) * a.invInertia;

      b.vx += jfx * b.invMass;
      b.vy += jfy * b.invMass;
      b.vz += jfz * b.invMass;
      b.avx += (rBy * jfz - rBz * jfy) * b.invInertia;
      b.avy += (rBz * jfx - rBx * jfz) * b.invInertia;
      b.avz += (rBx * jfy - rBy * jfx) * b.invInertia;
    }
  }

  return true;
}

export interface MaterialPhysicsTuning {
  gravity: number;
  bounce: number;
  slideFriction: number;
  airDrag: number;
  angDamp: number;
  spinScale: number;
}

const MATERIAL_DEBRIS_TUNING: Record<BlockMaterialType, MaterialPhysicsTuning> = {
  stone: {
    gravity: -22.0,
    bounce: 0.12,
    slideFriction: 0.66,
    airDrag: 0.992,
    angDamp: 0.72,
    spinScale: 7.5,
  },
  wood: {
    gravity: -19.5,
    bounce: 0.24,
    slideFriction: 0.76,
    airDrag: 0.986,
    angDamp: 0.82,
    spinScale: 14.5,
  },
  glass: {
    gravity: -19.0,
    bounce: 0.27,
    slideFriction: 0.93,
    airDrag: 0.988,
    angDamp: 0.9,
    spinScale: 18.0,
  },
  metal: {
    gravity: -24.5,
    bounce: 0.16,
    slideFriction: 0.68,
    airDrag: 0.994,
    angDamp: 0.76,
    spinScale: 6.2,
  },
};

/**
 * 2D spatial heightfield storing accumulated settled rubble height above groundHeightAt(x, z)
 * so falling fragments pile naturally atop earlier wreckage.
 */
class RubbleHeightfield {
  private readonly minX = -30;
  private readonly maxX = 42;
  private readonly minZ = -20;
  private readonly maxZ = 20;
  private readonly cellSize = 0.35;
  private readonly cols: number;
  private readonly rows: number;
  private heights: Float32Array;

  constructor() {
    this.cols = Math.ceil((this.maxX - this.minX) / this.cellSize);
    this.rows = Math.ceil((this.maxZ - this.minZ) / this.cellSize);
    this.heights = new Float32Array(this.cols * this.rows);
  }

  public reset(): void {
    this.heights.fill(0);
  }

  public sample(x: number, z: number): number {
    const cx = Math.floor((x - this.minX) / this.cellSize);
    const cz = Math.floor((z - this.minZ) / this.cellSize);
    if (cx < 0 || cx >= this.cols || cz < 0 || cz >= this.rows) return 0;
    return this.heights[cz * this.cols + cx];
  }

  public stamp(x: number, z: number, radiusX: number, radiusZ: number, addedHeight: number): void {
    const rx = Math.max(this.cellSize, radiusX);
    const rz = Math.max(this.cellSize, radiusZ);
    const c0 = Math.max(0, Math.floor((x - rx - this.minX) / this.cellSize));
    const c1 = Math.min(this.cols - 1, Math.ceil((x + rx - this.minX) / this.cellSize));
    const r0 = Math.max(0, Math.floor((z - rz - this.minZ) / this.cellSize));
    const r1 = Math.min(this.rows - 1, Math.ceil((z + rz - this.minZ) / this.cellSize));

    for (let r = r0; r <= r1; r++) {
      const cellZ = this.minZ + (r + 0.5) * this.cellSize;
      const nz = (cellZ - z) / rz;
      for (let c = c0; c <= c1; c++) {
        const cellX = this.minX + (c + 0.5) * this.cellSize;
        const nx = (cellX - x) / rx;
        const d2 = nx * nx + nz * nz;
        if (d2 >= 1) continue;
        const weight = 1 - d2;
        const idx = r * this.cols + c;
        this.heights[idx] = Math.min(2.6, this.heights[idx] + addedHeight * weight * 0.52);
      }
    }
  }
}

/**
 * Static merged demolition geometry chunk per material.
 * Sleeps settled Voronoi chunks into single draw-call static buffers with zero CPU cost.
 */
class StaticMergedDemolitionLayer {
  private readonly maxVertices = 36000; // 12,000 triangles per batch
  private scene: THREE.Scene;
  private material: THREE.Material;
  private castShadow: boolean;
  private batches: Array<{
    mesh: THREE.Mesh;
    pos: Float32Array;
    norm: Float32Array;
    uv: Float32Array;
    inner: Float32Array;
    chunkFX: Float32Array;
    vertCount: number;
  }> = [];

  private _v = new THREE.Vector3();
  private _n = new THREE.Vector3();
  private _normalMat = new THREE.Matrix3();

  constructor(scene: THREE.Scene, material: THREE.Material, castShadow: boolean) {
    this.scene = scene;
    this.material = material;
    this.castShadow = castShadow;
  }

  private createBatch() {
    const pos = new Float32Array(this.maxVertices * 3);
    const norm = new Float32Array(this.maxVertices * 3);
    const uv = new Float32Array(this.maxVertices * 2);
    const inner = new Float32Array(this.maxVertices);
    const chunkFX = new Float32Array(this.maxVertices * 2);

    const geo = new THREE.BufferGeometry();
    const posAttr = new THREE.BufferAttribute(pos, 3);
    const normAttr = new THREE.BufferAttribute(norm, 3);
    const uvAttr = new THREE.BufferAttribute(uv, 2);
    const innerAttr = new THREE.BufferAttribute(inner, 1);
    const chunkFXAttr = new THREE.BufferAttribute(chunkFX, 2);

    geo.setAttribute('position', posAttr);
    geo.setAttribute('normal', normAttr);
    geo.setAttribute('uv', uvAttr);
    geo.setAttribute('aInnerFace', innerAttr);
    geo.setAttribute('aChunkFX', chunkFXAttr);
    geo.setDrawRange(0, 0);

    const mesh = new THREE.Mesh(geo, this.material);
    mesh.castShadow = this.castShadow;
    mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    this.scene.add(mesh);

    const batch = { mesh, pos, norm, uv, inner, chunkFX, vertCount: 0 };
    this.batches.push(batch);
    return batch;
  }

  public appendGeometry(srcGeo: THREE.BufferGeometry, worldMatrix: THREE.Matrix4): void {
    const srcPos = srcGeo.attributes.position as THREE.BufferAttribute;
    const srcNorm = srcGeo.attributes.normal as THREE.BufferAttribute;
    const srcUv = srcGeo.attributes.uv as THREE.BufferAttribute;
    const srcInner = srcGeo.attributes.aInnerFace as THREE.BufferAttribute | undefined;
    const srcChunkFX = srcGeo.attributes.aChunkFX as THREE.BufferAttribute | undefined;
    if (!srcPos || !srcNorm) return;

    const count = srcPos.count;
    if (count === 0 || count > this.maxVertices) return;

    let batch = this.batches[this.batches.length - 1];
    if (!batch || batch.vertCount + count > this.maxVertices) {
      batch = this.createBatch();
    }

    this._normalMat.getNormalMatrix(worldMatrix);
    const base = batch.vertCount;

    for (let i = 0; i < count; i++) {
      this._v.fromBufferAttribute(srcPos, i).applyMatrix4(worldMatrix);
      this._n.fromBufferAttribute(srcNorm, i).applyMatrix3(this._normalMat).normalize();

      const pIdx = (base + i) * 3;
      batch.pos[pIdx] = this._v.x;
      batch.pos[pIdx + 1] = this._v.y;
      batch.pos[pIdx + 2] = this._v.z;

      batch.norm[pIdx] = this._n.x;
      batch.norm[pIdx + 1] = this._n.y;
      batch.norm[pIdx + 2] = this._n.z;

      const uIdx = (base + i) * 2;
      if (srcUv) {
        batch.uv[uIdx] = srcUv.getX(i);
        batch.uv[uIdx + 1] = srcUv.getY(i);
      }
      batch.inner[base + i] = srcInner ? srcInner.getX(i) : 0;
      batch.chunkFX[uIdx] = srcChunkFX ? srcChunkFX.getX(i) : 0;
      batch.chunkFX[uIdx + 1] = srcChunkFX ? srcChunkFX.getY(i) : 0;
    }

    batch.vertCount += count;
    const geo = batch.mesh.geometry;
    geo.setDrawRange(0, batch.vertCount);
    (geo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    (geo.attributes.normal as THREE.BufferAttribute).needsUpdate = true;
    (geo.attributes.uv as THREE.BufferAttribute).needsUpdate = true;
    (geo.attributes.aInnerFace as THREE.BufferAttribute).needsUpdate = true;
    (geo.attributes.aChunkFX as THREE.BufferAttribute).needsUpdate = true;
  }

  public reset(): void {
    for (const b of this.batches) {
      this.scene.remove(b.mesh);
      b.mesh.geometry.dispose();
    }
    this.batches = [];
  }

  public dispose(): void {
    this.reset();
  }
}

export interface ActiveVoronoiChunk extends HullBodyState {
  mesh: THREE.Mesh;
  material: BlockMaterialType;
  halfExtents: Vec3;
  supportRadius: number;
  boundRadius: number;
  age: number;
  sleepTimer: number;
  settledGroundHit: boolean;
  strikeCooldown: number;
  grindCooldown: number;
  polyFaces?: PolyFace[];
  subSplitDone?: boolean;
  scorch?: number;
  damageMode?: DamageMode;
  sleeping?: boolean;
  onGround?: boolean;
}

interface SecondaryDebrisItem {
  active: boolean;
  sleeping: boolean;
  px: number;
  py: number;
  pz: number;
  vx: number;
  vy: number;
  vz: number;
  rx: number;
  ry: number;
  rz: number;
  avx: number;
  avy: number;
  avz: number;
  sx: number;
  sy: number;
  sz: number;
  supportHeight: number;
  sleepTimer: number;
  age: number;
  transientLife: number; // < 0 means permanent persistent rubble
  transientMaxLife: number;
}

class PersistentInstancedPool {
  public mesh: THREE.InstancedMesh;
  private items: SecondaryDebrisItem[];
  private cursor = 0;
  private highWater = 0;
  private activeCount = 0;
  private hasAwake = false;
  private tuning: MaterialPhysicsTuning;
  private rubble: RubbleHeightfield;
  private terrainOffsetFn?: (x: number, z: number) => number;
  private terrainFloorFn?: (x: number, z: number, out?: TerrainFloorSample) => TerrainFloorSample;
  private floorScratch: TerrainFloorSample = {
    height: 0,
    craterOffset: 0,
    rubbleHeight: 0,
    scorch: 0,
    nx: 0,
    ny: 1,
    nz: 0,
  };
  private dummy = new THREE.Object3D();
  private color = new THREE.Color();
  private isTransient: boolean;
  private weatherData: Float32Array;
  private weatherAttr: THREE.InstancedBufferAttribute;
  private variantHalfY = 0.04;

  constructor(
    scene: THREE.Scene,
    geometry: THREE.BufferGeometry,
    material: THREE.Material,
    capacity: number,
    tuning: MaterialPhysicsTuning,
    rubble: RubbleHeightfield,
    castShadow = false,
    isTransient = false,
    terrainOffsetFn?: (x: number, z: number) => number,
    terrainFloorFn?: (x: number, z: number, out?: TerrainFloorSample) => TerrainFloorSample,
  ) {
    this.tuning = tuning;
    this.rubble = rubble;
    this.isTransient = isTransient;
    this.terrainOffsetFn = terrainOffsetFn;
    this.terrainFloorFn = terrainFloorFn;

    if (!geometry.boundingBox) {
      geometry.computeBoundingBox();
    }
    if (geometry.boundingBox) {
      this.variantHalfY = Math.max(0.012, -geometry.boundingBox.min.y * 0.9);
    }

    this.weatherData = new Float32Array(capacity * 4);
    this.weatherAttr = new THREE.InstancedBufferAttribute(this.weatherData, 4);
    this.weatherAttr.setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute('aDebrisWeather', this.weatherAttr);

    this.mesh = new THREE.InstancedMesh(geometry, material, capacity);
    this.mesh.frustumCulled = false;
    this.mesh.castShadow = castShadow;
    this.mesh.receiveShadow = true;
    this.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    scene.add(this.mesh);

    this.items = Array.from({ length: capacity }, () => ({
      active: false,
      sleeping: false,
      px: 0,
      py: -999,
      pz: 0,
      vx: 0,
      vy: 0,
      vz: 0,
      rx: 0,
      ry: 0,
      rz: 0,
      avx: 0,
      avy: 0,
      avz: 0,
      sx: 0,
      sy: 0,
      sz: 0,
      supportHeight: 0.06,
      sleepTimer: 0,
      age: 0,
      transientLife: -1,
      transientMaxLife: 1,
    }));

    this.reset();
  }

  public reset(): void {
    this.cursor = 0;
    this.highWater = 0;
    this.activeCount = 0;
    this.hasAwake = false;
    this.mesh.count = 0;
    this.mesh.visible = false;
    this.dummy.position.set(0, -999, 0);
    this.dummy.scale.set(0, 0, 0);
    this.dummy.updateMatrix();
    for (let i = 0; i < this.items.length; i++) {
      const p = this.items[i];
      p.active = false;
      p.sleeping = false;
      p.sleepTimer = 0;
      p.age = 0;
      const off = i * 4;
      this.weatherData[off] = 0.12;
      this.weatherData[off + 1] = 0.0;
      this.weatherData[off + 2] = 0.06;
      this.weatherData[off + 3] = (i * 0.6180339) % 1;
      this.mesh.setMatrixAt(i, this.dummy.matrix);
      this.mesh.setColorAt(i, this.color.setHex(0xffffff));
    }
    this.mesh.instanceMatrix.needsUpdate = true;
    this.weatherAttr.needsUpdate = true;
    if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true;
  }

  public spawn(opts: {
    x: number;
    y: number;
    z: number;
    vx: number;
    vy: number;
    vz: number;
    sx: number;
    sy: number;
    sz: number;
    supportHeight?: number;
    spin?: number;
    hexColor: number;
    transientLife?: number;
    weather?: { dust?: number; soot?: number; damp?: number };
  }): void {
    const idx = this.cursor;
    this.cursor = (this.cursor + 1) % this.items.length;
    const p = this.items[idx];
    const spin = opts.spin ?? this.tuning.spinScale;

    if (!p.active) {
      this.activeCount++;
    }
    if (idx + 1 > this.highWater) {
      this.highWater = idx + 1;
    }

    p.active = true;
    p.sleeping = false;
    this.hasAwake = true;
    p.px = opts.x;
    p.py = opts.y;
    p.pz = opts.z;
    p.vx = opts.vx;
    p.vy = opts.vy;
    p.vz = opts.vz;
    p.rx = Math.random() * Math.PI * 2;
    p.ry = Math.random() * Math.PI * 2;
    p.rz = Math.random() * Math.PI * 2;
    p.avx = (Math.random() - 0.5) * spin;
    p.avy = (Math.random() - 0.5) * spin;
    p.avz = (Math.random() - 0.5) * spin;
    p.sx = opts.sx;
    p.sy = opts.sy;
    p.sz = opts.sz;
    const geomSupport = Math.max(0.012, this.variantHalfY * opts.sy * 0.9);
    p.supportHeight =
      opts.supportHeight !== undefined
        ? Math.max(0.012, Math.min(opts.supportHeight, geomSupport))
        : geomSupport;
    p.sleepTimer = 0;
    p.age = 0;
    p.transientLife = this.isTransient ? opts.transientLife ?? 1.8 : -1;
    p.transientMaxLife = p.transientLife;

    const wOff = idx * 4;
    this.weatherData[wOff] = opts.weather?.dust ?? 0.14 + Math.random() * 0.22;
    this.weatherData[wOff + 1] = opts.weather?.soot ?? 0.04;
    this.weatherData[wOff + 2] = opts.weather?.damp ?? 0.08;
    this.weatherData[wOff + 3] = Math.random();
    this.weatherAttr.needsUpdate = true;

    this.color.setHex(opts.hexColor);
    this.mesh.setColorAt(idx, this.color);
    if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true;

    this.dummy.position.set(p.px, p.py, p.pz);
    this.dummy.rotation.set(p.rx, p.ry, p.rz);
    this.dummy.scale.set(p.sx, p.sy, p.sz);
    this.dummy.updateMatrix();
    this.mesh.setMatrixAt(idx, this.dummy.matrix);
    this.mesh.instanceMatrix.needsUpdate = true;
    this.mesh.count = this.highWater;
    this.mesh.visible = true;
  }

  public applyBlastImpulse(ox: number, oy: number, oz: number, radius: number, strength: number): void {
    if (this.activeCount === 0) return;
    const rSq = radius * radius;
    const limit = this.highWater;
    for (let i = 0; i < limit; i++) {
      const p = this.items[i];
      if (!p.active) continue;
      const dx = p.px - ox;
      const dy = p.py - oy;
      const dz = p.pz - oz;
      const dSq = dx * dx + dy * dy + dz * dz;
      if (dSq >= rSq) continue;
      const dist = Math.max(0.25, Math.sqrt(dSq));
      const normD = dist / radius;
      const falloff = (1 - normD * normD) / (1 + 0.35 * normD * normD);
      const spd = strength * falloff;
      p.sleeping = false;
      p.sleepTimer = 0;
      this.hasAwake = true;
      p.vx += (dx / dist) * spd;
      p.vy += ((dy / dist) + 0.55) * spd;
      p.vz += (dz / dist) * spd;
      p.avx += (Math.random() - 0.5) * 20 * falloff;
      p.avy += (Math.random() - 0.5) * 14 * falloff;
      p.avz += (Math.random() - 0.5) * 20 * falloff;
    }
  }

  public applyVortexImpulse(ox: number, oy: number, oz: number, radius: number, strength: number): void {
    if (this.activeCount === 0 || this.isTransient) return;
    const rSq = radius * radius;
    const limit = this.highWater;
    for (let i = 0; i < limit; i++) {
      const p = this.items[i];
      if (!p.active) continue;
      const dx = p.px - ox;
      const dy = p.py - oy;
      const dz = p.pz - oz;
      const dSq = dx * dx + dy * dy + dz * dz;
      if (dSq >= rSq) continue;
      const dist = Math.max(0.35, Math.sqrt(dSq));
      const normD = dist / radius;
      const falloff = Math.pow(1 - normD, 1.15);
      const swirlX = -dz / dist;
      const swirlZ = dx / dist;
      const radX = dx / dist;
      const radZ = dz / dist;

      p.sleeping = false;
      p.sleepTimer = 0;
      this.hasAwake = true;
      p.vx += swirlX * strength * 1.15 * falloff - radX * strength * 0.25 * falloff;
      p.vy += strength * (0.72 + 0.65 * falloff) + Math.max(0, -dy * 0.35);
      p.vz += swirlZ * strength * 1.15 * falloff - radZ * strength * 0.25 * falloff;
      p.avx += (Math.random() - 0.5) * 18 * falloff;
      p.avy += (10 + Math.random() * 8) * falloff;
      p.avz += (Math.random() - 0.5) * 18 * falloff;
    }
  }

  public wakeInRadius(x: number, z: number, radius: number): void {
    if (this.activeCount === 0 || this.isTransient) return;
    const r = radius + 1.2;
    const rSq = r * r;
    const limit = this.highWater;
    for (let i = 0; i < limit; i++) {
      const p = this.items[i];
      if (!p.active || !p.sleeping) continue;
      const dx = p.px - x;
      const dz = p.pz - z;
      if (dx * dx + dz * dz <= rSq) {
        p.sleeping = false;
        p.sleepTimer = 0;
        p.vy = Math.min(p.vy, -0.05);
        this.hasAwake = true;
      }
    }
  }

  public update(dt: number, elapsed: number, flutter = 0): void {
    if (!this.hasAwake || this.activeCount === 0) return;

    let dirty = false;
    let anyAwake = false;
    const frameScale = dt * 60;
    const damp = Math.pow(this.tuning.airDrag, frameScale);
    const angAirDamp = Math.pow(0.985, frameScale);
    const slideF = Math.pow(this.tuning.slideFriction, frameScale);
    const angF = Math.pow(this.tuning.angDamp, frameScale);
    const limit = this.highWater;

    for (let i = 0; i < limit; i++) {
      const p = this.items[i];
      if (!p.active || p.sleeping) continue;
      dirty = true;
      p.age += dt;

      if (this.isTransient && p.transientLife > 0) {
        p.transientLife -= dt;
        if (p.transientLife <= 0) {
          p.active = false;
          this.activeCount = Math.max(0, this.activeCount - 1);
          this.dummy.position.set(0, -999, 0);
          this.dummy.scale.set(0, 0, 0);
          this.dummy.updateMatrix();
          this.mesh.setMatrixAt(i, this.dummy.matrix);
          continue;
        }
      }

      p.vy += this.tuning.gravity * dt;
      p.vx *= damp;
      p.vy *= damp;
      p.vz *= damp;
      p.avx *= angAirDamp;
      p.avy *= angAirDamp;
      p.avz *= angAirDamp;

      if (flutter > 0) {
        p.vx += Math.sin(elapsed * 8.2 + i * 1.7) * flutter * dt;
        p.vz += Math.cos(elapsed * 7.1 + i * 2.1) * flutter * 0.7 * dt;
      }

      p.px += p.vx * dt;
      p.py += p.vy * dt;
      p.pz += p.vz * dt;

      let floorY: number;
      let slopeNx = 0;
      let slopeNy = 1;
      let slopeNz = 0;
      if (!this.isTransient && this.terrainFloorFn) {
        const fl = this.terrainFloorFn(p.px, p.pz, this.floorScratch);
        floorY = fl.height + p.supportHeight;
        slopeNx = fl.nx;
        slopeNy = fl.ny;
        slopeNz = fl.nz;
      } else {
        const craterOff = this.isTransient ? 0 : (this.terrainOffsetFn?.(p.px, p.pz) ?? 0);
        floorY =
          groundHeightAt(p.px, p.pz) +
          craterOff +
          (this.isTransient ? 0 : this.rubble.sample(p.px, p.pz)) +
          p.supportHeight;
      }

      let onGround = false;
      if (p.py <= floorY || (p.py <= floorY + 0.028 && p.vy <= 0.65 && p.vy >= -0.85)) {
        if (p.py < floorY) {
          p.py = floorY;
        }
        onGround = true;
        if (slopeNy < 0.985) {
          p.vx += slopeNx * 4.2 * dt;
          p.vz += slopeNz * 4.2 * dt;
        }
        if (p.vy < -1.05) {
          p.vy = Math.abs(p.vy) * this.tuning.bounce;
          p.avx *= 0.65;
          p.avz *= 0.65;
        } else if (p.vy < 0) {
          p.vy = 0;
        }
        p.vx *= slideF;
        p.vz *= slideF;
        p.avx *= angF;
        p.avy *= angF;
        p.avz *= angF;
        if (p.avx * p.avx + p.avy * p.avy + p.avz * p.avz < 0.09) {
          p.avx = 0;
          p.avy = 0;
          p.avz = 0;
        }
      }

      p.rx += p.avx * dt;
      p.ry += p.avy * dt;
      p.rz += p.avz * dt;

      if (!this.isTransient) {
        const speedSq = p.vx * p.vx + p.vy * p.vy + p.vz * p.vz;
        const angSq = p.avx * p.avx + p.avy * p.avy + p.avz * p.avz;
        const groundedWithinBand = onGround && p.py <= floorY + 0.025;
        if (groundedWithinBand && speedSq < 0.12 && angSq < 0.18) {
          p.sleepTimer += dt;
        } else {
          p.sleepTimer = 0;
        }
        const fallbackGroundedSleep = p.age > 6.0 && p.py <= floorY + 0.06 && speedSq < 0.35;
        if (p.sleepTimer >= 0.28 || fallbackGroundedSleep) {
          p.sleeping = true;
          p.py = floorY - Math.min(0.014, p.supportHeight * 0.25);
          p.vx = 0;
          p.vy = 0;
          p.vz = 0;
          p.avx = 0;
          p.avy = 0;
          p.avz = 0;
          // Align flat resting silhouette cleanly to terrain slope normal with slight organic jitter
          const tiltJitterX = (((i * 37) % 11) - 5) * 0.016;
          const tiltJitterZ = (((i * 53) % 11) - 5) * 0.016;
          p.rx = slopeNz + tiltJitterX;
          p.rz = -slopeNx + tiltJitterZ;
        }
      }

      if (!p.sleeping) {
        anyAwake = true;
      }

      const scaleMul =
        this.isTransient && p.transientLife < 0.35
          ? Math.max(0.01, p.transientLife / 0.35)
          : 1.0;

      this.dummy.position.set(p.px, p.py, p.pz);
      this.dummy.rotation.set(p.rx, p.ry, p.rz);
      this.dummy.scale.set(p.sx * scaleMul, p.sy * scaleMul, p.sz * scaleMul);
      this.dummy.updateMatrix();
      this.mesh.setMatrixAt(i, this.dummy.matrix);
    }

    if (this.activeCount <= 0) {
      this.highWater = 0;
      this.mesh.count = 0;
      this.mesh.visible = false;
      this.hasAwake = false;
    } else {
      this.hasAwake = anyAwake;
      if (dirty) {
        this.mesh.instanceMatrix.needsUpdate = true;
      }
    }
  }

  public isAwakeShadowCaster(): boolean {
    return this.mesh.castShadow && this.hasAwake;
  }

  public dispose(): void {
    this.mesh.geometry.dispose();
    if (Array.isArray(this.mesh.material)) {
      this.mesh.material.forEach((m) => m.dispose());
    } else {
      this.mesh.material.dispose();
    }
  }
}

function createFeatherGeometry(): THREE.BufferGeometry {
  const shape = new THREE.Shape();
  shape.moveTo(-0.14, 0);
  shape.quadraticCurveTo(-0.02, 0.065, 0.14, 0.012);
  shape.quadraticCurveTo(0.02, -0.055, -0.14, 0);
  return new THREE.ShapeGeometry(shape, 4);
}

/**
 * Coordinates Tier-1 Voronoi fractured polyhedral chunks (with sleep -> static merged demolition batches)
 * and Tier-2 persistent irregular procedural secondary debris (wood splinters, jagged stone rubble, glass shards)
 * plus transient bird plumage. Broken material debris NEVER fades out or vanishes.
 */
export class PersistentDebrisManager {
  private scene: THREE.Scene;
  private isSoftwareGl: boolean;
  private rubble = new RubbleHeightfield();

  private fractureMaterials: Record<BlockMaterialType, THREE.MeshStandardMaterial>;
  private soilClodMaterial: THREE.MeshStandardMaterial;
  private ironMat: THREE.MeshStandardMaterial;
  private staticLayers: Record<BlockMaterialType, StaticMergedDemolitionLayer>;
  private activeChunks: ActiveVoronoiChunk[] = [];
  private readonly maxActiveVoronoi: number;
  private shadowDirty = false;

  private secondaryPools: Record<BlockMaterialType, PersistentInstancedPool[]>;
  private trimPools: {
    slateShingle: PersistentInstancedPool;
    woodTrim: PersistentInstancedPool;
    mortarWedge: PersistentInstancedPool;
    windowMuntin: PersistentInstancedPool;
  };
  private soilPools: PersistentInstancedPool[];
  private ironHardwarePools: PersistentInstancedPool[];
  private feathers: PersistentInstancedPool;

  private onGroundSlam?: (
    material: BlockMaterialType,
    x: number,
    y: number,
    z: number,
    speed: number,
  ) => void;
  private onChunkStrike?: (
    pos: Vec3,
    vel: Vec3,
    radius: number,
    material: BlockMaterialType,
  ) => void;
  private terrainOffsetFn?: (x: number, z: number) => number;
  private terrainFloorFn?: (x: number, z: number, out?: TerrainFloorSample) => TerrainFloorSample;
  private onRubbleBake?: (x: number, z: number, radius: number, thickness: number) => void;
  private onChunkGrind?: (
    material: BlockMaterialType,
    x: number,
    y: number,
    z: number,
    speed: number,
  ) => void;

  private _quat = new THREE.Quaternion();
  private _invQuat = new THREE.Quaternion();
  private _vec = new THREE.Vector3();
  private _localImpact = new THREE.Vector3();
  private _worldMatrix = new THREE.Matrix4();
  private _scaleOne = new THREE.Vector3(1, 1, 1);
  private _strikePos: Vec3 = { x: 0, y: 0, z: 0 };
  private _strikeVel: Vec3 = { x: 0, y: 0, z: 0 };
  private _floorScratch: TerrainFloorSample = {
    height: 0,
    craterOffset: 0,
    rubbleHeight: 0,
    scorch: 0,
    nx: 0,
    ny: 1,
    nz: 0,
  };
  private readonly hashTableSize = 256;
  private hashHeads = new Int16Array(256);
  private hashNext = new Int16Array(256);
  private _chunkContactFlags = new Uint8Array(256);
  private _chunkMaxImpactVy = new Float32Array(256);
  private _chunkMaxObsImpact = new Float32Array(256);
  private _chunkImpactX = new Float32Array(256);
  private _chunkImpactY = new Float32Array(256);
  private _chunkImpactZ = new Float32Array(256);

  constructor(
    scene: THREE.Scene,
    textures: TextureLibrary,
    isSoftwareGl: boolean,
    onGroundSlam?: (
      material: BlockMaterialType,
      x: number,
      y: number,
      z: number,
      speed: number,
    ) => void,
    onChunkStrike?: (
      pos: Vec3,
      vel: Vec3,
      radius: number,
      material: BlockMaterialType,
    ) => void,
    terrainOffsetFn?: (x: number, z: number) => number,
    terrainFloorFn?: (x: number, z: number, out?: TerrainFloorSample) => TerrainFloorSample,
    onRubbleBake?: (x: number, z: number, radius: number, thickness: number) => void,
    onChunkGrind?: (
      material: BlockMaterialType,
      x: number,
      y: number,
      z: number,
      speed: number,
    ) => void,
  ) {
    this.scene = scene;
    this.isSoftwareGl = isSoftwareGl;
    this.maxActiveVoronoi = isSoftwareGl ? 38 : 88;
    this.onGroundSlam = onGroundSlam;
    this.onChunkStrike = onChunkStrike;
    this.terrainOffsetFn = terrainOffsetFn;
    this.terrainFloorFn = terrainFloorFn;
    this.onRubbleBake = onRubbleBake;
    this.onChunkGrind = onChunkGrind;

    this.fractureMaterials = {
      wood: createFractureSurfaceMaterial(textures, 'wood', isSoftwareGl),
      stone: createFractureSurfaceMaterial(textures, 'stone', isSoftwareGl),
      glass: createFractureSurfaceMaterial(textures, 'glass', isSoftwareGl),
      metal: createFractureSurfaceMaterial(textures, 'metal', isSoftwareGl),
    };

    this.soilClodMaterial = createSoilClodMaterial(textures);

    this.staticLayers = {
      wood: new StaticMergedDemolitionLayer(scene, this.fractureMaterials.wood, !isSoftwareGl),
      stone: new StaticMergedDemolitionLayer(scene, this.fractureMaterials.stone, !isSoftwareGl),
      glass: new StaticMergedDemolitionLayer(scene, this.fractureMaterials.glass, false),
      metal: new StaticMergedDemolitionLayer(scene, this.fractureMaterials.metal, !isSoftwareGl),
    };

    const makeSecondaryPoolSet = (matType: BlockMaterialType, capPerVariant: number) => {
      const variants = createSecondaryDebrisVariants(matType, 14);
      return variants.map(
        (geo, idx) =>
          new PersistentInstancedPool(
            scene,
            geo,
            this.fractureMaterials[matType],
            capPerVariant,
            MATERIAL_DEBRIS_TUNING[matType],
            this.rubble,
            !this.isSoftwareGl && (matType === 'wood' || matType === 'stone') && idx % 2 === 0,
            false,
            this.terrainOffsetFn,
            this.terrainFloorFn,
          ),
      );
    };

    this.secondaryPools = {
      wood: makeSecondaryPoolSet('wood', 52),
      stone: makeSecondaryPoolSet('stone', 52),
      glass: makeSecondaryPoolSet('glass', 40),
      metal: makeSecondaryPoolSet('metal', 32),
    };

    const soilVariants = createSoilClodVariants(4);
    this.soilPools = soilVariants.map(
      (geo, idx) =>
        new PersistentInstancedPool(
          scene,
          geo,
          this.soilClodMaterial,
          120,
          {
            gravity: -23.5,
            bounce: 0.08,
            slideFriction: 0.62,
            airDrag: 0.989,
            angDamp: 0.72,
            spinScale: 10.5,
          },
          this.rubble,
          !this.isSoftwareGl && idx % 2 === 0,
          false,
          this.terrainOffsetFn,
          this.terrainFloorFn,
        ),
    );

    // Sculpted forged-iron architectural hardware shrapnel (beveled L-brackets, riveted straps, hinge spikes)
    const ironVariants = createIronHardwareVariants(3);
    this.ironMat = new THREE.MeshStandardMaterial({
      color: 0x9ea7b2,
      map: textures.iron.map,
      roughnessMap: textures.iron.roughnessMap,
      normalMap: textures.iron.normalMap,
      normalScale: new THREE.Vector2(1.15, 1.15),
      roughness: 0.44,
      metalness: 0.88,
      envMapIntensity: 1.05,
    });
    this.ironHardwarePools = ironVariants.map(
      (geo) =>
        new PersistentInstancedPool(
          scene,
          geo,
          this.ironMat,
          48,
          {
            gravity: -23.5,
            bounce: 0.30,
            slideFriction: 0.76,
            airDrag: 0.994,
            angDamp: 0.84,
            spinScale: 18.0,
          },
          this.rubble,
          false,
          false,
          this.terrainOffsetFn,
          this.terrainFloorFn,
        ),
    );

    const trimVariants = createArchitecturalTrimVariants();
    this.trimPools = {
      slateShingle: new PersistentInstancedPool(
        scene,
        trimVariants.slateShingle,
        this.fractureMaterials.stone,
        40,
        MATERIAL_DEBRIS_TUNING.stone,
        this.rubble,
        !this.isSoftwareGl,
        false,
        this.terrainOffsetFn,
        this.terrainFloorFn,
      ),
      woodTrim: new PersistentInstancedPool(
        scene,
        trimVariants.woodTrim,
        this.fractureMaterials.wood,
        48,
        MATERIAL_DEBRIS_TUNING.wood,
        this.rubble,
        !this.isSoftwareGl,
        false,
        this.terrainOffsetFn,
        this.terrainFloorFn,
      ),
      mortarWedge: new PersistentInstancedPool(
        scene,
        trimVariants.mortarWedge,
        this.fractureMaterials.stone,
        44,
        MATERIAL_DEBRIS_TUNING.stone,
        this.rubble,
        !this.isSoftwareGl,
        false,
        this.terrainOffsetFn,
        this.terrainFloorFn,
      ),
      windowMuntin: new PersistentInstancedPool(
        scene,
        trimVariants.windowMuntin,
        this.ironMat,
        32,
        MATERIAL_DEBRIS_TUNING.metal,
        this.rubble,
        false,
        false,
        this.terrainOffsetFn,
        this.terrainFloorFn,
      ),
    };

    this.feathers = new PersistentInstancedPool(
      scene,
      createFeatherGeometry(),
      new THREE.MeshStandardMaterial({
        color: 0xffffff,
        roughness: 0.78,
        side: THREE.DoubleSide,
      }),
      100,
      {
        gravity: -2.9,
        bounce: 0.05,
        slideFriction: 0.7,
        airDrag: 0.92,
        angDamp: 0.85,
        spinScale: 8,
      },
      this.rubble,
      false,
      true,
    );
  }

  public spawnBlockFracture(
    material: BlockMaterialType,
    pos: Vec3,
    halfExtents: Vec3,
    quat: Quat,
    bodyVel: Vec3,
    impactPoint?: Vec3,
    impactDir?: Vec3,
    impactSpeed = 10,
    blockRole?: BlockRole,
    scorch = 0,
    damageMode: DamageMode = 'kinetic',
  ): void {
    this._quat.set(quat.x, quat.y, quat.z, quat.w);
    this._invQuat.copy(this._quat).invert();

    if (impactPoint) {
      this._localImpact
        .set(impactPoint.x - pos.x, impactPoint.y - pos.y, impactPoint.z - pos.z)
        .applyQuaternion(this._invQuat);
    } else {
      this._localImpact.set(-halfExtents.x * 0.4, 0, 0);
    }

    const seed =
      Math.abs(pos.x * 13.7 + pos.y * 31.3 + pos.z * 7.9 + this._localImpact.x * 19.1) + 1;
    const pieces = generateFracturePieces(
      halfExtents,
      material,
      this._localImpact,
      seed,
      blockRole,
      scorch,
      damageMode,
    );
    const tuning = MATERIAL_DEBRIS_TUNING[material];

    const dirX = impactDir?.x ?? (bodyVel.x !== 0 ? Math.sign(bodyVel.x) : 0.7);
    const dirY = impactDir?.y ?? 0.25;
    const dirZ = impactDir?.z ?? 0;
    const dirLen = Math.hypot(dirX, dirY, dirZ) || 1;
    const ndx = dirX / dirLen;
    const ndy = dirY / dirLen;
    const ndz = dirZ / dirLen;

    const baseImp = Math.min(18, Math.max(4.5, impactSpeed * 0.58));

    // Only bake grounded chunks when enforcing the active chunk cap so airborne pieces never freeze mid-air
    this.trimActiveChunksForSpawn(pieces.length);

    for (let i = 0; i < pieces.length; i++) {
      const piece = pieces[i];
      // Transform local piece centroid to world space
      this._vec.set(piece.localOffset.x, piece.localOffset.y, piece.localOffset.z).applyQuaternion(this._quat);
      const wx = pos.x + this._vec.x;
      const wy = Math.max(0.08, pos.y + this._vec.y);
      const wz = pos.z + this._vec.z;

      const mesh = new THREE.Mesh(piece.geometry, this.fractureMaterials[material]);
      mesh.position.set(wx, wy, wz);
      mesh.quaternion.copy(this._quat);
      mesh.castShadow = !this.isSoftwareGl && material !== 'glass';
      mesh.receiveShadow = !this.isSoftwareGl && material !== 'glass';
      this.scene.add(mesh);
      if (mesh.castShadow) {
        this.shadowDirty = true;
      }

      // Proximity to exact impact point amplifies kinetic ejection
      const prox = 1 / (1 + piece.distanceFromImpact * 0.85);
      const scatterDirX = piece.localOffset.x - this._localImpact.x;
      const scatterDirY = piece.localOffset.y - this._localImpact.y;
      const scatterDirZ = piece.localOffset.z - this._localImpact.z;
      this._vec.set(scatterDirX, scatterDirY, scatterDirZ).applyQuaternion(this._quat);
      const sLen = Math.hypot(this._vec.x, this._vec.y, this._vec.z) || 1;
      const sx = this._vec.x / sLen;
      const sy = this._vec.y / sLen;
      const sz = this._vec.z / sLen;

      const massFactor = Math.max(0.45, 1.15 - piece.volumeRatio * 1.1);
      const kick = baseImp * (0.45 + prox * 0.95) * massFactor;
      const radialBurst = (2.2 + Math.random() * 4.2) * (0.6 + prox * 0.7);

      const vx = bodyVel.x * 0.65 + ndx * kick * 0.72 + sx * radialBurst;
      const vy =
        bodyVel.y * 0.55 +
        Math.max(1.2, ndy * kick * 0.48 + sy * radialBurst * 0.65) +
        Math.random() * 2.4;
      const vz = bodyVel.z * 0.65 + ndz * kick * 0.72 + sz * radialBurst;

      const spinAmp = tuning.spinScale * (0.4 + prox * 0.8) * massFactor;
      const supportRadius = Math.max(
        0.04,
        Math.min(piece.halfExtents.x, piece.halfExtents.y, piece.halfExtents.z) * 0.82,
      );
      const boundRadius = Math.max(
        0.08,
        Math.hypot(piece.halfExtents.x, piece.halfExtents.y, piece.halfExtents.z) * 0.85,
      );
      const densityScale = material === 'metal' ? 2.4 : material === 'stone' ? 1.8 : material === 'wood' ? 0.9 : 1.0;
      const estMass = Math.max(0.25, piece.halfExtents.x * piece.halfExtents.y * piece.halfExtents.z * 8 * densityScale);
      const invMass = 1 / estMass;
      const invInertia = 1 / Math.max(0.02, 0.4 * estMass * boundRadius * boundRadius);

      this.activeChunks.push({
        mesh,
        material,
        px: wx,
        py: wy,
        pz: wz,
        vx,
        vy,
        vz,
        qx: this._quat.x,
        qy: this._quat.y,
        qz: this._quat.z,
        qw: this._quat.w,
        avx: (Math.random() - 0.5) * spinAmp,
        avy: (Math.random() - 0.5) * spinAmp * 0.75,
        avz: (Math.random() - 0.5) * spinAmp,
        halfExtents: piece.halfExtents,
        supportRadius,
        boundRadius,
        invMass,
        invInertia,
        bounce: tuning.bounce,
        friction: Math.max(0.45, 1.35 - tuning.slideFriction),
        contactPoints: piece.contactPoints,
        age: 0,
        sleepTimer: 0,
        settledGroundHit: false,
        strikeCooldown: 0.08,
        grindCooldown: 0.08,
        polyFaces: piece.polyFaces,
        subSplitDone: false,
        scorch,
        damageMode,
        sleeping: false,
        onGround: false,
      });
    }

    // Spawn irregular procedural secondary micro-debris (persistent splinters, gravel, fine glass shards)
    this.spawnSecondaryDebrisBurst(
      material,
      pos,
      halfExtents,
      bodyVel,
      impactPoint,
      impactDir,
      impactSpeed,
      scorch,
      damageMode,
    );

    // Spawn role-matched architectural trim shrapnel (slate roof shingles, wood molding, lime mortar wedges, window muntins)
    this.spawnArchitecturalTrimBurst(
      material,
      blockRole,
      pos,
      halfExtents,
      bodyVel,
      ndx,
      ndy,
      ndz,
      impactSpeed,
      scorch,
    );

    // Spawn sculpted forged-iron architectural brackets/straps/hinge-spikes clattering out of shattered blocks
    const ironCount = material === 'glass' ? 4 : material === 'wood' ? 4 : 3;
    for (let m = 0; m < ironCount; m++) {
      const ironPool = this.ironHardwarePools[m % this.ironHardwarePools.length];
      const theta = Math.random() * Math.PI * 2;
      const sp = 3.5 + Math.random() * 6.5;
      const sc = 0.75 + Math.random() * 0.75;
      ironPool.spawn({
        x: pos.x + (Math.random() - 0.5) * halfExtents.x * 1.4,
        y: Math.max(0.15, pos.y + (Math.random() - 0.5) * halfExtents.y * 1.4),
        z: pos.z + (Math.random() - 0.5) * halfExtents.z * 1.4,
        vx: bodyVel.x * 0.55 + ndx * 3.8 + Math.cos(theta) * sp,
        vy: bodyVel.y * 0.4 + 2.4 + Math.random() * 5.2,
        vz: bodyVel.z * 0.55 + ndz * 3.8 + Math.sin(theta) * sp,
        sx: sc * (0.95 + Math.random() * 0.55),
        sy: sc * (0.85 + Math.random() * 0.35),
        sz: sc * (0.9 + Math.random() * 0.4),
        supportHeight: 0.035,
        hexColor: m % 3 === 0 ? 0x7b838d : m % 3 === 1 ? 0x5d6268 : 0x6b564a,
        weather: {
          dust: 0.14,
          soot: Math.max(impactSpeed > 15 ? 0.28 : 0.10, scorch * 0.72),
          damp: 0.06,
        },
      });
    }
  }

  private spawnArchitecturalTrimBurst(
    material: BlockMaterialType,
    blockRole: BlockRole | undefined,
    pos: Vec3,
    halfExtents: Vec3,
    bodyVel: Vec3,
    ndx: number,
    ndy: number,
    ndz: number,
    impactSpeed: number,
    scorch: number,
  ): void {
    const sootVal = Math.max(impactSpeed > 15 ? 0.25 : 0.08, scorch * 0.74);
    const emitTrim = (
      pool: PersistentInstancedPool,
      count: number,
      colors: number[],
      scaleRange: [number, number],
      supportH: number,
    ) => {
      for (let i = 0; i < count; i++) {
        const theta = Math.random() * Math.PI * 2;
        const spd = 3.2 + Math.random() * 6.8;
        const sc = scaleRange[0] + Math.random() * (scaleRange[1] - scaleRange[0]);
        pool.spawn({
          x: pos.x + (Math.random() - 0.5) * halfExtents.x * 1.4,
          y: Math.max(0.16, pos.y + (Math.random() - 0.5) * halfExtents.y * 1.2),
          z: pos.z + (Math.random() - 0.5) * halfExtents.z * 1.4,
          vx: bodyVel.x * 0.52 + ndx * 3.4 + Math.cos(theta) * spd,
          vy: bodyVel.y * 0.4 + Math.max(1.0, ndy * 2.5) + 2.2 + Math.random() * 4.6,
          vz: bodyVel.z * 0.52 + ndz * 3.4 + Math.sin(theta) * spd,
          sx: sc * (0.9 + Math.random() * 0.35),
          sy: sc * (0.85 + Math.random() * 0.25),
          sz: sc * (0.9 + Math.random() * 0.35),
          supportHeight: supportH * sc,
          hexColor: colors[i % colors.length],
          weather: {
            dust: 0.16 + Math.random() * 0.2,
            soot: sootVal,
            damp: 0.08,
          },
        });
      }
    };

    if (blockRole === 'roof_wood' || blockRole === 'roof_stone') {
      emitTrim(this.trimPools.slateShingle, 5, [0x58626e, 0x6a7480, 0x4b535e], [0.85, 1.35], 0.022);
      emitTrim(this.trimPools.woodTrim, 3, [0x826040, 0x6b4f35], [0.85, 1.25], 0.028);
    } else if (blockRole === 'window_glass' || blockRole === 'lantern_glass' || material === 'glass') {
      emitTrim(this.trimPools.windowMuntin, 3, [0x585f69, 0x6f7680], [0.82, 1.22], 0.024);
    } else if (
      blockRole === 'crate' ||
      blockRole === 'deck_wood' ||
      blockRole === 'beam_wood' ||
      blockRole === 'pillar_wood' ||
      blockRole === 'palisade' ||
      material === 'wood'
    ) {
      emitTrim(this.trimPools.woodTrim, 3, [0x916e4b, 0x77573a, 0x5f452d], [0.85, 1.3], 0.028);
    } else if (
      blockRole === 'wall_stone' ||
      blockRole === 'arch_stone' ||
      blockRole === 'buttress' ||
      blockRole === 'plinth' ||
      blockRole === 'pillar_stone' ||
      material === 'stone'
    ) {
      emitTrim(this.trimPools.mortarWedge, 4, [0xd4cec2, 0xbab3a6, 0x9b958a], [0.82, 1.28], 0.045);
    }
  }

  /**
   * Releases physical exterior architectural trim & fasteners when a batched block promotes
   * to a dynamic/fractured survivor mesh (preventing roof slates/moldings/brackets from vanishing silently).
   */
  public spawnArchitecturalDelamination(
    material: BlockMaterialType,
    blockRole: BlockRole | undefined,
    pos: Vec3,
    halfExtents: Vec3,
    bodyVel: Vec3,
    impactDir?: Vec3,
    impactSpeed = 8,
    scorch = 0,
    withHardware = true,
  ): void {
    const dirLen = impactDir ? Math.hypot(impactDir.x, impactDir.y, impactDir.z) : 0;
    const ndx = dirLen > 1e-4 ? impactDir!.x / dirLen : 0.4;
    const ndy = dirLen > 1e-4 ? impactDir!.y / dirLen : 0.25;
    const ndz = dirLen > 1e-4 ? impactDir!.z / dirLen : 0;
    this.spawnArchitecturalTrimBurst(
      material,
      blockRole,
      pos,
      halfExtents,
      bodyVel,
      ndx,
      ndy,
      ndz,
      impactSpeed,
      scorch,
    );
    if (withHardware) {
      const ironCount = material === 'glass' || material === 'wood' ? 2 : 1;
      for (let m = 0; m < ironCount; m++) {
        const ironPool = this.ironHardwarePools[m % this.ironHardwarePools.length];
        const theta = Math.random() * Math.PI * 2;
        const sp = 2.6 + Math.random() * 4.5;
        const sc = 0.72 + Math.random() * 0.58;
        ironPool.spawn({
          x: pos.x + (Math.random() - 0.5) * halfExtents.x * 1.2,
          y: Math.max(0.15, pos.y + (Math.random() - 0.5) * halfExtents.y * 1.1),
          z: pos.z + (Math.random() - 0.5) * halfExtents.z * 1.2,
          vx: bodyVel.x * 0.5 + ndx * 2.5 + Math.cos(theta) * sp,
          vy: bodyVel.y * 0.35 + 1.8 + Math.random() * 3.6,
          vz: bodyVel.z * 0.5 + ndz * 2.5 + Math.sin(theta) * sp,
          sx: sc,
          sy: sc * 0.9,
          sz: sc,
          supportHeight: 0.032,
          hexColor: m % 2 === 0 ? 0x7b838d : 0x5d6268,
          weather: { dust: 0.14, soot: Math.max(0.08, scorch * 0.72), damp: 0.06 },
        });
      }
    }
  }

  /**
   * Emits 1..3 physical surface spall fragments + mortar/glass flake on strong non-lethal impacts.
   */
  public spawnSurfaceSpall(
    material: BlockMaterialType,
    x: number,
    y: number,
    z: number,
    dirX = 0,
    dirY = 0.35,
    dirZ = 0,
    intensity = 0.7,
    scorch = 0,
  ): void {
    const count = Math.max(1, Math.min(3, Math.round(1 + intensity * 2)));
    this.spawnImpactChips(material, x, y, z, dirX, dirY, dirZ, count);
    if (material === 'stone') {
      const sc = 0.72 + Math.random() * 0.42;
      const theta = Math.random() * Math.PI * 2;
      const sp = 2.2 + Math.random() * 3.8;
      this.trimPools.mortarWedge.spawn({
        x: x + (Math.random() - 0.5) * 0.28,
        y: Math.max(0.12, y + (Math.random() - 0.5) * 0.22),
        z: z + (Math.random() - 0.5) * 0.28,
        vx: -dirX * 1.8 + Math.cos(theta) * sp,
        vy: 1.4 + Math.random() * 2.8,
        vz: -dirZ * 1.8 + Math.sin(theta) * sp,
        sx: sc,
        sy: sc * 0.9,
        sz: sc,
        supportHeight: 0.04 * sc,
        hexColor: 0xd0c9bc,
        weather: { dust: 0.24, soot: scorch * 0.7, damp: 0.08 },
      });
    } else if (material === 'wood') {
      const sc = 0.75 + Math.random() * 0.38;
      const theta = Math.random() * Math.PI * 2;
      const sp = 2.4 + Math.random() * 3.8;
      this.trimPools.woodTrim.spawn({
        x: x + (Math.random() - 0.5) * 0.28,
        y: Math.max(0.12, y + (Math.random() - 0.5) * 0.22),
        z: z + (Math.random() - 0.5) * 0.28,
        vx: -dirX * 1.8 + Math.cos(theta) * sp,
        vy: 1.5 + Math.random() * 2.8,
        vz: -dirZ * 1.8 + Math.sin(theta) * sp,
        sx: sc,
        sy: sc * 0.9,
        sz: sc,
        supportHeight: 0.026 * sc,
        hexColor: 0x8e6b48,
        weather: { dust: 0.16, soot: scorch * 0.7, damp: 0.08 },
      });
    }
  }

  /**
   * Spawns exact Voronoi cleavage shards detached from partial_fracture / beam_split events.
   */
  public spawnPrecomputedFracturePieces(
    material: BlockMaterialType,
    pos: Vec3,
    quat: Quat,
    bodyVel: Vec3,
    pieces: FracturePieceData[],
    impactDir?: Vec3,
    impactSpeed = 10,
    scorch = 0,
    damageMode: DamageMode = 'kinetic',
  ): void {
    if (pieces.length === 0) return;
    this._quat.set(quat.x, quat.y, quat.z, quat.w);
    const tuning = MATERIAL_DEBRIS_TUNING[material];

    const dirX = impactDir?.x ?? 0.6;
    const dirY = impactDir?.y ?? 0.25;
    const dirZ = impactDir?.z ?? 0;
    const dirLen = Math.hypot(dirX, dirY, dirZ) || 1;
    const ndx = dirX / dirLen;
    const ndy = dirY / dirLen;
    const ndz = dirZ / dirLen;
    const baseImp = Math.min(16, Math.max(4.0, impactSpeed * 0.52));

    this.trimActiveChunksForSpawn(pieces.length);

    for (let i = 0; i < pieces.length; i++) {
      const piece = pieces[i];
      this._vec.set(piece.localOffset.x, piece.localOffset.y, piece.localOffset.z).applyQuaternion(this._quat);
      const wx = pos.x + this._vec.x;
      const wy = Math.max(0.08, pos.y + this._vec.y);
      const wz = pos.z + this._vec.z;

      const geo = buildFractureBufferGeometry(piece, scorch, damageMode);
      const mesh = new THREE.Mesh(geo, this.fractureMaterials[material]);
      mesh.position.set(wx, wy, wz);
      mesh.quaternion.copy(this._quat);
      mesh.castShadow = !this.isSoftwareGl && material !== 'glass';
      mesh.receiveShadow = !this.isSoftwareGl && material !== 'glass';
      this.scene.add(mesh);
      if (mesh.castShadow) this.shadowDirty = true;

      const radial = 2.4 + Math.random() * 4.0;
      const kick = baseImp * 0.72;
      const vx = bodyVel.x * 0.55 + ndx * kick * 0.65 + (Math.random() - 0.5) * radial;
      const vy = bodyVel.y * 0.45 + Math.max(1.4, ndy * kick * 0.45) + 1.2 + Math.random() * 2.2;
      const vz = bodyVel.z * 0.55 + ndz * kick * 0.65 + (Math.random() - 0.5) * radial;

      const spinAmp = tuning.spinScale * 0.85;
      const supportRadius = Math.max(
        0.04,
        Math.min(piece.halfExtents.x, piece.halfExtents.y, piece.halfExtents.z) * 0.82,
      );
      const boundRadius = Math.max(
        0.08,
        Math.hypot(piece.halfExtents.x, piece.halfExtents.y, piece.halfExtents.z) * 0.85,
      );
      const densityScale = material === 'metal' ? 2.4 : material === 'stone' ? 1.8 : material === 'wood' ? 0.9 : 1.0;
      const estMass = Math.max(0.25, piece.halfExtents.x * piece.halfExtents.y * piece.halfExtents.z * 8 * densityScale);
      const invMass = 1 / estMass;
      const invInertia = 1 / Math.max(0.02, 0.4 * estMass * boundRadius * boundRadius);

      this.activeChunks.push({
        mesh,
        material,
        px: wx,
        py: wy,
        pz: wz,
        vx,
        vy,
        vz,
        qx: this._quat.x,
        qy: this._quat.y,
        qz: this._quat.z,
        qw: this._quat.w,
        avx: (Math.random() - 0.5) * spinAmp,
        avy: (Math.random() - 0.5) * spinAmp * 0.75,
        avz: (Math.random() - 0.5) * spinAmp,
        halfExtents: piece.halfExtents,
        supportRadius,
        boundRadius,
        invMass,
        invInertia,
        bounce: tuning.bounce,
        friction: Math.max(0.45, 1.35 - tuning.slideFriction),
        contactPoints: piece.contactPoints,
        age: 0,
        sleepTimer: 0,
        settledGroundHit: false,
        strikeCooldown: 0.08,
        grindCooldown: 0.08,
        polyFaces: piece.polyFaces,
        subSplitDone: false,
        scorch,
        damageMode,
        sleeping: false,
        onGround: false,
      });
    }

    // Small accompanying secondary splinter/chip burst at cleavage seam
    this.spawnImpactChips(
      material,
      pos.x,
      pos.y,
      pos.z,
      ndx,
      ndy,
      ndz,
      material === 'glass' ? 8 : 6,
    );
  }

  private spawnSecondaryDebrisBurst(
    material: BlockMaterialType,
    pos: Vec3,
    halfExtents: Vec3,
    bodyVel: Vec3,
    impactPoint?: Vec3,
    impactDir?: Vec3,
    impactSpeed = 10,
    scorch = 0,
    damageMode: DamageMode = 'kinetic',
  ): void {
    const pools = this.secondaryPools[material];
    const vol = halfExtents.x * halfExtents.y * halfExtents.z * 8;
    const density = Math.min(1.85, Math.max(0.8, Math.pow(vol, 0.26)));
    const count = Math.round((material === 'glass' ? 22 : material === 'wood' ? 20 : 22) * density);

    const originX = impactPoint?.x ?? pos.x;
    const originY = impactPoint?.y ?? pos.y;
    const originZ = impactPoint?.z ?? pos.z;
    const dirX = impactDir?.x ?? 0.5;
    const dirY = impactDir?.y ?? 0.35;
    const dirZ = impactDir?.z ?? 0;

    for (let i = 0; i < count; i++) {
      const pool = pools[i % pools.length];
      const theta = Math.random() * Math.PI * 2;
      const spd = (3.2 + Math.random() * 8.2) * Math.min(1.55, Math.max(0.7, impactSpeed * 0.082));

      // Power-law multi-scale fragmentation: big slabs + medium splinters + abundant fine sharp chips/gravel
      const tierRoll = Math.random();
      const tierMult = tierRoll < 0.22 ? 1.18 + Math.random() * 0.42 : tierRoll < 0.66 ? 0.65 + Math.random() * 0.42 : 0.26 + Math.random() * 0.30;
      const sc =
        (material === 'stone'
          ? 0.56 + Math.random() * 0.62
          : material === 'wood'
            ? 0.72 + Math.random() * 0.64
            : 0.65 + Math.random() * 0.68) * tierMult;

      // Subtle neutral mineral/weathering multipliers (avoids toy-like flat tinting over PBR grain)
      let palette =
        material === 'wood'
          ? i % 4 === 0
            ? 0xe8d7c3
            : i % 4 === 1
              ? 0xd0bca5
              : i % 4 === 2
                ? 0xb59e88
                : 0x927c68
          : material === 'glass'
            ? i % 3 === 0
              ? 0xf0fcff
              : i % 3 === 1
                ? 0xd4f4ff
                : 0xffffff
            : i % 4 === 0
              ? 0xece8e1
              : i % 4 === 1
                ? 0xd4cfc7
                : i % 4 === 2
                  ? 0xb8b2a9
                  : 0x948e85;
      if (scorch > 0.25) {
        if (damageMode === 'lightning' && i % 3 === 0) palette = 0x76b8d8;
        else if (damageMode === 'void' && i % 3 === 0) palette = 0x8d72b8;
        else if (damageMode === 'blast' && i % 2 === 0) palette = 0x5b524c;
      }

      pool.spawn({
        x: originX + (Math.random() - 0.5) * Math.min(1.3, halfExtents.x * 1.45),
        y: Math.max(0.14, originY + (Math.random() - 0.5) * Math.min(1.3, halfExtents.y * 1.45)),
        z: originZ + (Math.random() - 0.5) * Math.min(1.3, halfExtents.z * 1.45),
        vx: bodyVel.x * 0.5 + dirX * 3.5 + Math.cos(theta) * spd,
        vy: bodyVel.y * 0.35 + dirY * 2.5 + 2.2 + Math.random() * 5.8,
        vz: bodyVel.z * 0.5 + dirZ * 3.5 + Math.sin(theta) * spd,
        sx: material === 'wood' ? sc * (0.95 + Math.random() * 0.65) : sc * (0.78 + Math.random() * 0.48),
        sy: material === 'wood' ? sc * (0.68 + Math.random() * 0.25) : sc * (0.72 + Math.random() * 0.48),
        sz: material === 'glass' ? (0.85 + Math.random() * 0.45) * Math.max(0.55, tierMult) : sc * (0.78 + Math.random() * 0.48),
        supportHeight: material === 'glass' ? 0.022 : Math.max(0.02, sc * 0.055),
        hexColor: palette,
        weather: {
          dust: 0.14 + Math.random() * 0.28,
          soot: Math.max(impactSpeed > 15 ? 0.24 : 0.05, scorch * 0.78),
          damp: 0.08,
        },
      });
    }
  }

  public spawnImpactChips(
    material: BlockMaterialType,
    x: number,
    y: number,
    z: number,
    dirX = 0,
    dirY = 0.4,
    dirZ = 0,
    count = 5,
  ): void {
    const pools = this.secondaryPools[material];
    for (let i = 0; i < count; i++) {
      const pool = pools[i % pools.length];
      const theta = Math.random() * Math.PI * 2;
      const spd = 2.6 + Math.random() * 6.0;
      const sc = 0.30 + Math.random() * 0.52;
      pool.spawn({
        x: x + (Math.random() - 0.5) * 0.32,
        y: Math.max(0.1, y + (Math.random() - 0.5) * 0.25),
        z: z + (Math.random() - 0.5) * 0.32,
        vx: -dirX * 2.2 + Math.cos(theta) * spd,
        vy: 1.8 + Math.max(0, dirY * 2) + Math.random() * 3.6,
        vz: -dirZ * 2.2 + Math.sin(theta) * spd,
        sx: sc * (0.85 + Math.random() * 0.4),
        sy: sc * (0.75 + Math.random() * 0.35),
        sz: sc * (0.85 + Math.random() * 0.4),
        supportHeight: material === 'glass' ? 0.018 : Math.max(0.018, sc * 0.048),
        hexColor:
          material === 'wood'
            ? i % 2 === 0
              ? 0xdac7b2
              : 0xb79f88
            : material === 'glass'
              ? 0xe8faff
              : i % 2 === 0
                ? 0xd6d1c9
                : 0xa6a097,
      });
    }
  }

  public spawnBlastRubble(x: number, y: number, z: number, count: number): void {
    const pools = this.secondaryPools.stone;
    for (let i = 0; i < count; i++) {
      const pool = pools[i % pools.length];
      const theta = Math.random() * Math.PI * 2;
      const sp = 5.0 + Math.random() * 13.5;
      const roll = Math.random();
      const sc = roll < 0.25 ? 0.85 + Math.random() * 0.65 : roll < 0.65 ? 0.45 + Math.random() * 0.42 : 0.22 + Math.random() * 0.24;
      pool.spawn({
        x: x + (Math.random() - 0.5) * 0.9,
        y: Math.max(0.18, y),
        z: z + (Math.random() - 0.5) * 0.9,
        vx: Math.cos(theta) * sp,
        vy: 3.4 + Math.random() * 10.2,
        vz: Math.sin(theta) * sp,
        sx: sc * (0.85 + Math.random() * 0.4),
        sy: sc * (0.65 + Math.random() * 0.35),
        sz: sc * (0.85 + Math.random() * 0.4),
        supportHeight: Math.max(0.025, sc * 0.07),
        hexColor:
          i % 4 === 0
            ? 0xd2cbc1
            : i % 4 === 1
              ? 0xb0a99f
              : i % 4 === 2
                ? 0x847e76
                : 0x5d5751,
        weather: {
          dust: 0.32 + Math.random() * 0.34,
          soot: 0.45 + Math.random() * 0.36,
          damp: 0.12,
        },
      });
    }
  }

  public spawnSoilClods(
    x: number,
    y: number,
    z: number,
    count: number,
    speedScale = 1,
    mode: 'dirt' | 'scorch' | 'fulgurite' | 'void' = 'dirt',
  ): void {
    const pools = this.soilPools;
    for (let i = 0; i < count; i++) {
      const pool = pools[i % pools.length];
      const theta = Math.random() * Math.PI * 2;
      const radialSpd = (2.6 + Math.random() * 7.2) * speedScale;
      const upSpd = (3.4 + Math.random() * 7.6) * speedScale;
      const roll = Math.random();
      const sc =
        (roll < 0.28 ? 0.95 + Math.random() * 0.55 : roll < 0.72 ? 0.52 + Math.random() * 0.42 : 0.28 + Math.random() * 0.25) *
        Math.min(1.45, 0.8 + speedScale * 0.32);
      const rOff = Math.random() * 0.95;
      const hexColor =
        mode === 'dirt'
          ? i % 3 === 0
            ? 0x9c8869
            : i % 3 === 1
              ? 0x846c4e
              : 0x6c573f
          : mode === 'scorch'
            ? i % 3 === 0
              ? 0x4b4038
              : i % 3 === 1
                ? 0x67503d
                : 0x836449
            : mode === 'fulgurite'
              ? i % 3 === 0
                ? 0x3b4856
                : i % 3 === 1
                  ? 0x526273
                  : 0x697888
              : i % 3 === 0
                ? 0x342d44
                : i % 3 === 1
                  ? 0x4c4362
                  : 0x605677;

      pool.spawn({
        x: x + Math.cos(theta) * rOff,
        y: Math.max(groundHeightAt(x, z) + (this.terrainOffsetFn?.(x, z) ?? 0) + 0.14, y + 0.1),
        z: z + Math.sin(theta) * rOff,
        vx: Math.cos(theta) * radialSpd,
        vy: upSpd,
        vz: Math.sin(theta) * radialSpd,
        sx: sc * (0.9 + Math.random() * 0.5),
        sy: sc * (0.58 + Math.random() * 0.35),
        sz: sc * (0.9 + Math.random() * 0.5),
        supportHeight: Math.max(0.02, sc * 0.042),
        hexColor,
        weather: {
          dust: 0.24 + Math.random() * 0.35,
          soot: mode === 'scorch' ? 0.68 : mode === 'fulgurite' ? 0.48 : mode === 'void' ? 0.42 : 0.08,
          damp: mode === 'dirt' ? 0.42 : 0.16,
        },
      });
    }
  }

  /**
   * Scatters excavated 3D upturned torn sod slabs, fractured subsoil wedges & bedrock stones
   * around the blast crater lip AND inside the blasted pit so craters read as deeply excavated.
   */
  public spawnCraterRimDebris(
    x: number,
    z: number,
    radius: number,
    mode: 'dirt' | 'scorch' | 'fulgurite' | 'void' = 'scorch',
  ): void {
    const rimCount = 30;
    const sootBase = mode === 'scorch' ? 0.62 : mode === 'fulgurite' ? 0.44 : mode === 'void' ? 0.36 : 0.06;
    const dampBase = mode === 'dirt' ? 0.34 : 0.16;
    for (let i = 0; i < rimCount; i++) {
      const ang = (i / rimCount) * Math.PI * 2 + (Math.random() - 0.5) * 0.24;
      const rPos = radius * (0.72 + Math.random() * 0.44);
      const rx = x + Math.cos(ang) * rPos;
      const rz = z + Math.sin(ang) * rPos;
      const ry = groundHeightAt(rx, rz) + (this.terrainOffsetFn?.(rx, rz) ?? 0) + 0.14;
      const useStone = i % 3 === 0;
      const pool = useStone
        ? this.secondaryPools.stone[i % this.secondaryPools.stone.length]
        : this.soilPools[i % this.soilPools.length];
      const sc = useStone ? 0.52 + Math.random() * 0.85 : 0.72 + Math.random() * 1.05;
      const spd = 1.2 + Math.random() * 3.1;
      const hexColor = useStone
        ? mode === 'scorch'
          ? i % 2 === 0
            ? 0x726a62
            : 0x524c47
          : mode === 'fulgurite'
            ? 0x566575
            : mode === 'void'
              ? 0x514964
              : 0x9e978e
        : mode === 'scorch'
          ? i % 3 === 0
            ? 0x4f4136
            : i % 3 === 1
              ? 0x6f553e
              : 0x876b4d
          : mode === 'fulgurite'
            ? i % 2 === 0
              ? 0x43505e
              : 0x5f6e7c
            : mode === 'void'
              ? i % 2 === 0
                ? 0x3b334f
                : 0x554b6e
              : 0x856d4e;

      pool.spawn({
        x: rx,
        y: ry,
        z: rz,
        vx: Math.cos(ang) * spd,
        vy: 1.4 + Math.random() * 2.8,
        vz: Math.sin(ang) * spd,
        sx: sc * (0.92 + Math.random() * 0.44),
        sy: sc * (0.58 + Math.random() * 0.34),
        sz: sc * (0.92 + Math.random() * 0.44),
        supportHeight: Math.max(0.025, sc * 0.045),
        spin: 6.8,
        hexColor,
        weather: {
          dust: 0.25 + Math.random() * 0.35,
          soot: sootBase,
          damp: dampBase,
        },
      });
    }

    // Inner-pit shattered bedrock & crumbled clods resting directly on the blasted crater floor
    const pitCount = 10;
    for (let i = 0; i < pitCount; i++) {
      const ang = (i / pitCount) * Math.PI * 2 + Math.random() * 0.55;
      const rPos = radius * (0.16 + Math.random() * 0.48);
      const px = x + Math.cos(ang) * rPos;
      const pz = z + Math.sin(ang) * rPos;
      const py = groundHeightAt(px, pz) + (this.terrainOffsetFn?.(px, pz) ?? 0) + 0.16;
      const useStone = i % 2 === 0;
      const pool = useStone
        ? this.secondaryPools.stone[i % this.secondaryPools.stone.length]
        : this.soilPools[i % this.soilPools.length];
      const sc = 0.42 + Math.random() * 0.65;
      pool.spawn({
        x: px,
        y: py,
        z: pz,
        vx: Math.cos(ang) * (0.5 + Math.random() * 1.4),
        vy: 1.2 + Math.random() * 1.8,
        vz: Math.sin(ang) * (0.5 + Math.random() * 1.4),
        sx: sc * (0.9 + Math.random() * 0.4),
        sy: sc * (0.56 + Math.random() * 0.32),
        sz: sc * (0.9 + Math.random() * 0.4),
        supportHeight: Math.max(0.022, sc * 0.045),
        spin: 5.5,
        hexColor: useStone
          ? mode === 'scorch'
            ? 0x5c554f
            : mode === 'fulgurite'
              ? 0x4b5c6e
              : mode === 'void'
                ? 0x463f5b
                : 0x857f76
          : mode === 'scorch'
            ? 0x4a3b30
            : mode === 'fulgurite'
              ? 0x3b4957
              : mode === 'void'
                ? 0x38304b
                : 0x6e5940,
        weather: {
          dust: 0.28 + Math.random() * 0.30,
          soot: Math.min(0.9, sootBase + 0.18),
          damp: dampBase + 0.08,
        },
      });
    }
  }

  public spawnFeathers(birdType: BirdType, x: number, y: number, z: number, count = 10): void {
    const color =
      birdType === 'red'
        ? 0x467b42
        : birdType === 'yellow'
          ? 0xd6e2ec
          : birdType === 'black'
            ? 0x625a72
            : birdType === 'zeus'
              ? 0x7ae2ff
              : 0x58f2dc;
    for (let i = 0; i < count; i++) {
      this.feathers.spawn({
        x: x + (Math.random() - 0.5) * 0.45,
        y: y + (Math.random() - 0.5) * 0.45,
        z: z + (Math.random() - 0.5) * 0.45,
        vx: (Math.random() - 0.5) * 8.5,
        vy: 1.8 + Math.random() * 5.2,
        vz: (Math.random() - 0.5) * 8.5,
        sx: 0.9 + Math.random() * 0.6,
        sy: 0.9 + Math.random() * 0.6,
        sz: 1,
        spin: 8,
        hexColor: color,
        transientLife: 1.65 + Math.random() * 0.55,
      });
    }
  }

  public applyBlastImpulse(ox: number, oy: number, oz: number, radius: number, strength: number): void {
    const rSq = radius * radius;
    for (const c of this.activeChunks) {
      const dx = c.px - ox;
      const dy = c.py - oy;
      const dz = c.pz - oz;
      const dSq = dx * dx + dy * dy + dz * dz;
      if (dSq >= rSq) continue;
      const dist = Math.max(0.3, Math.sqrt(dSq));
      const normD = dist / radius;
      const falloff = (1 - normD * normD) / (1 + 0.35 * normD * normD);
      const spd = strength * falloff;
      c.sleepTimer = 0;
      c.sleeping = false;
      c.settledGroundHit = false;
      c.vx += (dx / dist) * spd;
      c.vy += ((dy / dist) + 0.5) * spd;
      c.vz += (dz / dist) * spd;
      c.avx += (Math.random() - 0.5) * 14 * falloff;
      c.avy += (Math.random() - 0.5) * 10 * falloff;
      c.avz += (Math.random() - 0.5) * 14 * falloff;
    }

    for (const mat of ['wood', 'stone', 'glass', 'metal'] as BlockMaterialType[]) {
      for (const pool of this.secondaryPools[mat]) {
        pool.applyBlastImpulse(ox, oy, oz, radius, strength * 1.15);
      }
    }
    for (const pool of this.soilPools) {
      pool.applyBlastImpulse(ox, oy, oz, radius, strength * 1.15);
    }
    for (const pool of this.ironHardwarePools) {
      pool.applyBlastImpulse(ox, oy, oz, radius, strength * 1.1);
    }
    this.trimPools.slateShingle.applyBlastImpulse(ox, oy, oz, radius, strength * 1.15);
    this.trimPools.woodTrim.applyBlastImpulse(ox, oy, oz, radius, strength * 1.15);
    this.trimPools.mortarWedge.applyBlastImpulse(ox, oy, oz, radius, strength * 1.12);
    this.trimPools.windowMuntin.applyBlastImpulse(ox, oy, oz, radius, strength * 1.1);
  }

  public applyVortexImpulse(ox: number, oy: number, oz: number, radius: number, strength: number): void {
    const rSq = radius * radius;
    for (const c of this.activeChunks) {
      const dx = c.px - ox;
      const dy = c.py - oy;
      const dz = c.pz - oz;
      const dSq = dx * dx + dy * dy + dz * dz;
      if (dSq >= rSq) continue;
      const dist = Math.max(0.35, Math.sqrt(dSq));
      const normD = dist / radius;
      const falloff = Math.pow(1 - normD, 1.15);
      const swirlX = -dz / dist;
      const swirlZ = dx / dist;
      const radX = dx / dist;
      const radZ = dz / dist;

      c.sleeping = false;
      c.settledGroundHit = false;
      c.sleepTimer = 0;
      c.vx += swirlX * strength * falloff - radX * strength * 0.24 * falloff;
      c.vy += strength * (0.68 + 0.62 * falloff) + Math.max(0, -dy * 0.3);
      c.vz += swirlZ * strength * falloff - radZ * strength * 0.24 * falloff;
      c.avx += (Math.random() - 0.5) * 14 * falloff;
      c.avy += (8.5 + Math.random() * 6.5) * falloff;
      c.avz += (Math.random() - 0.5) * 14 * falloff;
    }

    for (const mat of ['wood', 'stone', 'glass', 'metal'] as BlockMaterialType[]) {
      for (const pool of this.secondaryPools[mat]) {
        pool.applyVortexImpulse(ox, oy, oz, radius, strength * 1.15);
      }
    }
    for (const pool of this.soilPools) {
      pool.applyVortexImpulse(ox, oy, oz, radius, strength * 1.1);
    }
    for (const pool of this.ironHardwarePools) {
      pool.applyVortexImpulse(ox, oy, oz, radius, strength * 1.05);
    }
    this.trimPools.slateShingle.applyVortexImpulse(ox, oy, oz, radius, strength * 1.15);
    this.trimPools.woodTrim.applyVortexImpulse(ox, oy, oz, radius, strength * 1.15);
    this.trimPools.mortarWedge.applyVortexImpulse(ox, oy, oz, radius, strength * 1.12);
    this.trimPools.windowMuntin.applyVortexImpulse(ox, oy, oz, radius, strength * 1.1);
  }

  private sampleActiveFloor = (x: number, z: number, out: TerrainFloorSample): TerrainFloorSample => {
    if (this.terrainFloorFn) {
      return this.terrainFloorFn(x, z, out);
    }
    const base = groundHeightAt(x, z) + (this.terrainOffsetFn?.(x, z) ?? 0) + this.rubble.sample(x, z);
    out.height = base;
    out.craterOffset = 0;
    out.rubbleHeight = 0;
    out.scorch = 0;
    out.nx = 0;
    out.ny = 1;
    out.nz = 0;
    return out;
  };

  public wakeInRadius(x: number, z: number, radius: number): void {
    const r = radius + 1.4;
    const rSq = r * r;
    for (let i = 0; i < this.activeChunks.length; i++) {
      const c = this.activeChunks[i];
      const dx = c.px - x;
      const dz = c.pz - z;
      if (dx * dx + dz * dz <= rSq) {
        c.sleeping = false;
        c.settledGroundHit = false;
        c.sleepTimer = 0;
        c.vy = Math.min(c.vy, -0.05);
      }
    }
    for (const mat of ['wood', 'stone', 'glass', 'metal'] as BlockMaterialType[]) {
      for (const pool of this.secondaryPools[mat]) {
        pool.wakeInRadius(x, z, radius);
      }
    }
    for (const pool of this.soilPools) {
      pool.wakeInRadius(x, z, radius);
    }
    for (const pool of this.ironHardwarePools) {
      pool.wakeInRadius(x, z, radius);
    }
    this.trimPools.slateShingle.wakeInRadius(x, z, radius);
    this.trimPools.woodTrim.wakeInRadius(x, z, radius);
    this.trimPools.mortarWedge.wakeInRadius(x, z, radius);
    this.trimPools.windowMuntin.wakeInRadius(x, z, radius);
  }

  private trimActiveChunksForSpawn(incomingCount: number): void {
    const hardCap = Math.max(this.maxActiveVoronoi + 30, 120);
    while (this.activeChunks.length + incomingCount > this.maxActiveVoronoi && this.activeChunks.length > 0) {
      let groundedIdx = -1;
      for (let i = 0; i < this.activeChunks.length; i++) {
        const c = this.activeChunks[i];
        if (c.sleeping && c.onGround) {
          groundedIdx = i;
          break;
        }
      }
      if (groundedIdx < 0) {
        for (let i = 0; i < this.activeChunks.length; i++) {
          const c = this.activeChunks[i];
          const fl = this.sampleActiveFloor(c.px, c.pz, this._floorScratch);
          if (c.settledGroundHit || c.py <= fl.height + c.supportRadius + 0.14) {
            groundedIdx = i;
            break;
          }
        }
      }
      if (groundedIdx >= 0) {
        const [grounded] = this.activeChunks.splice(groundedIdx, 1);
        this.bakeChunkToStaticLayer(grounded);
      } else if (this.activeChunks.length + incomingCount > hardCap) {
        // Hard cap safety: discard oldest flying chunk instead of baking it suspended mid-air
        const oldest = this.activeChunks.shift()!;
        oldest.polyFaces = undefined;
        this.scene.remove(oldest.mesh);
        oldest.mesh.geometry.dispose();
        this.shadowDirty = true;
      } else {
        break;
      }
    }
  }

  private bakeChunkToStaticLayer(c: ActiveVoronoiChunk): void {
    c.polyFaces = undefined;
    c.py -= 0.016;
    this._vec.set(c.px, c.py, c.pz);
    this._quat.set(c.qx, c.qy, c.qz, c.qw);
    this._worldMatrix.compose(this._vec, this._quat, this._scaleOne);

    this.staticLayers[c.material].appendGeometry(c.mesh.geometry, this._worldMatrix);
    if (c.material !== 'glass' && c.halfExtents.y > 0.06) {
      const rx = Math.max(0.18, Math.min(0.65, c.halfExtents.x));
      const rz = Math.max(0.18, Math.min(0.65, c.halfExtents.z));
      const compactRadius = Math.min(0.65, Math.min(rx, rz) * 0.85);
      const compactThick = Math.min(0.09, c.supportRadius * 0.28);
      if (!this.onRubbleBake || !this.terrainFloorFn) {
        this.rubble.stamp(c.px, c.pz, compactRadius, compactRadius, compactThick);
      }
      this.onRubbleBake?.(c.px, c.pz, compactRadius, compactThick);
    }

    this.scene.remove(c.mesh);
    c.mesh.geometry.dispose();
    this.shadowDirty = true;
  }

  public getActiveChunks(): readonly ActiveVoronoiChunk[] {
    return this.activeChunks;
  }

  public hasActiveShadowCasters(): boolean {
    if (this.shadowDirty) {
      this.shadowDirty = false;
      return true;
    }
    for (let i = 0; i < this.activeChunks.length; i++) {
      const c = this.activeChunks[i];
      if (!c.mesh.castShadow || c.sleeping) continue;
      const speedSq = c.vx * c.vx + c.vy * c.vy + c.vz * c.vz;
      const angSq = c.avx * c.avx + c.avy * c.avy + c.avz * c.avz;
      if (speedSq > 0.002 || angSq > 0.004) {
        return true;
      }
    }
    for (const mat of ['wood', 'stone'] as BlockMaterialType[]) {
      const pools = this.secondaryPools[mat];
      for (let i = 0; i < pools.length; i++) {
        if (pools[i].isAwakeShadowCaster()) return true;
      }
    }
    for (let i = 0; i < this.soilPools.length; i++) {
      if (this.soilPools[i].isAwakeShadowCaster()) return true;
    }
    return false;
  }

  public update(
    dt: number,
    elapsed: number,
    obstacles: ActiveBlockObstacle[] = [],
  ): void {
    const substeps = 2;
    const subDt = dt / substeps;
    const frameScale = subDt * 60;
    const angAirDamp = Math.pow(0.982, frameScale);
    const chunkCount = Math.min(this.activeChunks.length, 256);
    if (chunkCount > 0) {
      this._chunkContactFlags.fill(0, 0, chunkCount);
      this._chunkMaxImpactVy.fill(0, 0, chunkCount);
      this._chunkMaxObsImpact.fill(0, 0, chunkCount);
    }

    // Per-frame chunk timers & flying boulder strike checks
    for (let i = 0; i < chunkCount; i++) {
      const c = this.activeChunks[i];
      c.age += dt;
      if (c.sleeping) continue;
      if (c.grindCooldown > 0) c.grindCooldown = Math.max(0, c.grindCooldown - dt);

      if (this.onChunkStrike && c.age < 2.2) {
        if (c.strikeCooldown > 0) {
          c.strikeCooldown -= dt;
        } else {
          const spSq = c.vx * c.vx + c.vy * c.vy + c.vz * c.vz;
          if (spSq > 28) {
            c.strikeCooldown = 0.09;
            this._strikePos.x = c.px;
            this._strikePos.y = c.py;
            this._strikePos.z = c.pz;
            this._strikeVel.x = c.vx;
            this._strikeVel.y = c.vy;
            this._strikeVel.z = c.vz;
            this.onChunkStrike(this._strikePos, this._strikeVel, c.supportRadius * 1.25, c.material);
          }
        }
      }
    }

    // Dual-substep XPBD simulation: chunk <-> chunk convex hull pairs, rotated OBBs, and terrain floor
    for (let sub = 0; sub < substeps; sub++) {
      for (let i = 0; i < chunkCount; i++) {
        const c = this.activeChunks[i];
        if (c.sleeping) continue;
        const tuning = MATERIAL_DEBRIS_TUNING[c.material];
        const damp = Math.pow(tuning.airDrag, frameScale);
        c.vy += tuning.gravity * subDt;
        c.vx *= damp;
        c.vy *= damp;
        c.vz *= damp;
        c.avx *= angAirDamp;
        c.avy *= angAirDamp;
        c.avz *= angAirDamp;

        c.px += c.vx * subDt;
        c.py += c.vy * subDt;
        c.pz += c.vz * subDt;
      }

      if (chunkCount > 1) {
        this.hashHeads.fill(-1);
        const cellInv = 1 / 1.15;
        for (let i = 0; i < chunkCount; i++) {
          const c = this.activeChunks[i];
          const cx = Math.floor(c.px * cellInv);
          const cz = Math.floor(c.pz * cellInv);
          const h = ((cx * 73856093) ^ (cz * 19349663)) & (this.hashTableSize - 1);
          this.hashNext[i] = this.hashHeads[h];
          this.hashHeads[h] = i;
        }
        for (let i = 0; i < chunkCount; i++) {
          const a = this.activeChunks[i];
          const cx = Math.floor(a.px * cellInv);
          const cz = Math.floor(a.pz * cellInv);
          for (let ox = -1; ox <= 1; ox++) {
            for (let oz = -1; oz <= 1; oz++) {
              const h = (((cx + ox) * 73856093) ^ ((cz + oz) * 19349663)) & (this.hashTableSize - 1);
              let j = this.hashHeads[h];
              while (j >= 0) {
                if (j > i) {
                  const b = this.activeChunks[j];
                  if (!(a.sleeping && b.sleeping)) {
                    if (solveHullPairXPBD(a, b, a.boundRadius, b.boundRadius, subDt)) {
                      a.sleeping = false;
                      b.sleeping = false;
                      a.sleepTimer = 0;
                      b.sleepTimer = 0;
                    }
                  }
                }
                j = this.hashNext[j];
              }
            }
          }
        }
      }

      for (let i = 0; i < chunkCount; i++) {
        const c = this.activeChunks[i];
        if (c.sleeping) continue;
        const tuning = MATERIAL_DEBRIS_TUNING[c.material];
        const slideF = Math.pow(tuning.slideFriction, frameScale);
        const angF = Math.pow(tuning.angDamp, frameScale);

        for (let k = 0; k < obstacles.length; k++) {
          const obRes = solveHullPointsAgainstOBB(
            c,
            obstacles[k],
            subDt,
            tuning.bounce,
            slideF,
            angF,
          );
          if (obRes.onTop) {
            this._chunkContactFlags[i] |= 2;
          }
          if (obRes.hit && !obRes.onTop) {
            this._chunkContactFlags[i] |= 4;
            if (obRes.impactSpeed > this._chunkMaxObsImpact[i]) {
              this._chunkMaxObsImpact[i] = obRes.impactSpeed;
            }
          }
        }

        const hullRes = solveHullPointsAgainstFloor(
          c,
          this.sampleActiveFloor,
          this._floorScratch,
          subDt,
        );
        if (hullRes.onGround) {
          this._chunkContactFlags[i] |= 1;
          if (hullRes.maxImpactVy > this._chunkMaxImpactVy[i]) {
            this._chunkMaxImpactVy[i] = hullRes.maxImpactVy;
            this._chunkImpactX[i] = hullRes.contactX;
            this._chunkImpactY[i] = hullRes.contactY;
            this._chunkImpactZ[i] = hullRes.contactZ;
          }
          if (hullRes.maxImpactVy > 2.8 && !c.settledGroundHit) {
            c.settledGroundHit = true;
            this.onGroundSlam?.(
              c.material,
              hullRes.contactX,
              hullRes.contactY,
              hullRes.contactZ,
              hullRes.maxImpactVy,
            );
          }
          if (this.onChunkGrind && hullRes.slipSpeed > 2.2 && c.grindCooldown <= 0) {
            c.grindCooldown = 0.14;
            this.onChunkGrind(
              c.material,
              hullRes.contactX,
              hullRes.contactY,
              hullRes.contactZ,
              hullRes.slipSpeed,
            );
          }
        }

        const halfDt = 0.5 * subDt;
        const dqx = c.avx * halfDt;
        const dqy = c.avy * halfDt;
        const dqz = c.avz * halfDt;
        const qx = c.qx;
        const qy = c.qy;
        const qz = c.qz;
        const qw = c.qw;
        c.qx += dqx * qw + dqy * qz - dqz * qy;
        c.qy += dqy * qw + dqz * qx - dqx * qz;
        c.qz += dqz * qw + dqx * qy - dqy * qx;
        c.qw += -dqx * qx - dqy * qy - dqz * qz;
        const qLen = Math.hypot(c.qx, c.qy, c.qz, c.qw) || 1;
        c.qx /= qLen;
        c.qy /= qLen;
        c.qz /= qLen;
        c.qw /= qLen;
      }
    }

    for (let i = chunkCount - 1; i >= 0; i--) {
      const c = this.activeChunks[i];
      if (c.sleeping) continue;
      const onGround = (this._chunkContactFlags[i] & 1) !== 0;
      const onObstacleTop = (this._chunkContactFlags[i] & 2) !== 0;
      const onObsHit = (this._chunkContactFlags[i] & 4) !== 0;
      c.onGround = onGround;

      const groundBreakup = onGround && this._chunkMaxImpactVy[i] > 7.4;
      const wallBreakup = onObsHit && this._chunkMaxObsImpact[i] > 7.8;

      // Secondary breakup: large flying chunk hitting ground or standing masonry hard splits into 2 live sub-chunks + chips
      if (
        (groundBreakup || wallBreakup) &&
        !c.subSplitDone &&
        c.polyFaces &&
        c.material !== 'metal' &&
        c.boundRadius > 0.24 &&
        this.activeChunks.length < this.maxActiveVoronoi - 6
      ) {
        const splitSeed =
          Math.abs(Math.round(c.px * 43 + c.pz * 79 + c.age * 100 + i * 17)) + 1;
        const subPieces = subdivideChunkByPlane(c.polyFaces, c.halfExtents, c.material, splitSeed);
        if (subPieces) {
          const impSpd = groundBreakup ? this._chunkMaxImpactVy[i] : this._chunkMaxObsImpact[i];
          const impX = groundBreakup ? this._chunkImpactX[i] : c.px;
          const impY = groundBreakup ? this._chunkImpactY[i] : c.py;
          const impZ = groundBreakup ? this._chunkImpactZ[i] : c.pz;
          const tuning = MATERIAL_DEBRIS_TUNING[c.material];
          const scorchVal = c.scorch ?? 0;
          const modeVal = c.damageMode ?? 'kinetic';

          this.activeChunks.splice(i, 1);
          this.scene.remove(c.mesh);
          c.mesh.geometry.dispose();
          c.polyFaces = undefined;
          this.shadowDirty = true;

          this._quat.set(c.qx, c.qy, c.qz, c.qw);
          for (let pIdx = 0; pIdx < 2; pIdx++) {
            const sub = subPieces[pIdx];
            this._vec.set(sub.localOffset.x, sub.localOffset.y, sub.localOffset.z).applyQuaternion(this._quat);
            const sx = c.px + this._vec.x;
            const sy = Math.max(0.08, c.py + this._vec.y);
            const sz = c.pz + this._vec.z;
            const geo = buildFractureBufferGeometry(sub, scorchVal, modeVal);
            const mesh = new THREE.Mesh(geo, this.fractureMaterials[c.material]);
            mesh.position.set(sx, sy, sz);
            mesh.quaternion.copy(this._quat);
            mesh.castShadow = !this.isSoftwareGl && c.material !== 'glass';
            mesh.receiveShadow = !this.isSoftwareGl && c.material !== 'glass';
            this.scene.add(mesh);

            const dirSign = pIdx === 0 ? 1 : -1;
            const sepSpeed = 1.6 + Math.random() * 2.2;
            const subSupportR = Math.max(
              0.04,
              Math.min(sub.halfExtents.x, sub.halfExtents.y, sub.halfExtents.z) * 0.82,
            );
            const subBoundR = Math.max(
              0.08,
              Math.hypot(sub.halfExtents.x, sub.halfExtents.y, sub.halfExtents.z) * 0.85,
            );
            const estMass = Math.max(0.2, sub.halfExtents.x * sub.halfExtents.y * sub.halfExtents.z * 8);
            this.activeChunks.push({
              mesh,
              material: c.material,
              px: sx,
              py: sy,
              pz: sz,
              vx: c.vx * 0.72 + (this._vec.x * 2.5 + dirSign * sepSpeed),
              vy: Math.max(1.1, Math.abs(c.vy) * 0.25 + 1.4 + Math.random() * 1.5),
              vz: c.vz * 0.72 + (this._vec.z * 2.5 + dirSign * sepSpeed * 0.65),
              qx: c.qx,
              qy: c.qy,
              qz: c.qz,
              qw: c.qw,
              avx: c.avx * 0.85 + (Math.random() - 0.5) * 9,
              avy: c.avy * 0.85 + (Math.random() - 0.5) * 7,
              avz: c.avz * 0.85 + (Math.random() - 0.5) * 9,
              halfExtents: sub.halfExtents,
              supportRadius: subSupportR,
              boundRadius: subBoundR,
              invMass: 1 / estMass,
              invInertia: 1 / Math.max(0.02, 0.4 * estMass * subBoundR * subBoundR),
              bounce: tuning.bounce,
              friction: Math.max(0.45, 1.35 - tuning.slideFriction),
              contactPoints: sub.contactPoints,
              age: c.age,
              sleepTimer: 0,
              settledGroundHit: groundBreakup,
              strikeCooldown: 0.08,
              grindCooldown: 0.08,
              subSplitDone: true,
              scorch: scorchVal,
              damageMode: modeVal,
              sleeping: false,
              onGround: false,
            });
          }

          this.spawnImpactChips(c.material, impX, impY + 0.08, impZ, 0, 0.65, 0, 5);
          this.onGroundSlam?.(c.material, impX, impY, impZ, impSpd);
          continue;
        }
      }

      if ((onGround || onObstacleTop) && (c.avx * c.avx + c.avy * c.avy + c.avz * c.avz < 0.14 || c.age > 3.8)) {
        if (c.age > 3.8) {
          c.avx *= 0.72;
          c.avy *= 0.72;
          c.avz *= 0.72;
        }
        if (c.avx * c.avx + c.avy * c.avy + c.avz * c.avz < 0.14) {
          c.avx = 0;
          c.avy = 0;
          c.avz = 0;
        }
      }

      c.mesh.position.set(c.px, c.py, c.pz);
      c.mesh.quaternion.set(c.qx, c.qy, c.qz, c.qw);

      const speedSq = c.vx * c.vx + c.vy * c.vy + c.vz * c.vz;
      const angSq = c.avx * c.avx + c.avy * c.avy + c.avz * c.avz;
      if ((onGround || onObstacleTop) && speedSq < 0.14 && angSq < 0.22) {
        c.sleepTimer += dt;
      } else {
        c.sleepTimer = 0;
      }

      // Freeze settled chunks perched on top of surviving blocks (still free to fall if block breaks later)
      if (onObstacleTop && !onGround && c.sleepTimer >= 0.28) {
        c.vx = 0;
        c.vy = 0;
        c.vz = 0;
        c.avx = 0;
        c.avy = 0;
        c.avz = 0;
      }

      if (c.py < -12 || (!onObstacleTop && c.age > 28)) {
        this.activeChunks.splice(i, 1);
        c.polyFaces = undefined;
        this.scene.remove(c.mesh);
        c.mesh.geometry.dispose();
        this.shadowDirty = true;
        continue;
      }

      // Put grounded settled chunks into wakeable sleep instead of permanently baking immediately,
      // so follow-up craters, blasts, and Specter vortices can scatter and drop them dynamically!
      if (onGround && (c.sleepTimer >= 0.35 || c.age > 4.5)) {
        c.sleeping = true;
        c.onGround = true;
        c.vx = 0;
        c.vy = 0;
        c.vz = 0;
        c.avx = 0;
        c.avy = 0;
        c.avz = 0;
      }
    }

    for (const mat of ['wood', 'stone', 'glass', 'metal'] as BlockMaterialType[]) {
      for (const pool of this.secondaryPools[mat]) {
        pool.update(dt, elapsed);
      }
    }
    for (const pool of this.soilPools) {
      pool.update(dt, elapsed);
    }
    for (const pool of this.ironHardwarePools) {
      pool.update(dt, elapsed);
    }
    this.trimPools.slateShingle.update(dt, elapsed);
    this.trimPools.woodTrim.update(dt, elapsed);
    this.trimPools.mortarWedge.update(dt, elapsed);
    this.trimPools.windowMuntin.update(dt, elapsed);
    this.feathers.update(dt, elapsed, 7.5);
  }

  public preparePrewarm(): () => void {
    const tinyGeo = new THREE.BufferGeometry();
    tinyGeo.setAttribute(
      'position',
      new THREE.BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 3),
    );
    tinyGeo.setAttribute(
      'normal',
      new THREE.BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]), 3),
    );
    tinyGeo.setAttribute(
      'uv',
      new THREE.BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1]), 2),
    );
    tinyGeo.setAttribute(
      'aInnerFace',
      new THREE.BufferAttribute(new Float32Array([0, 1, 0]), 1),
    );
    tinyGeo.setAttribute(
      'aChunkFX',
      new THREE.BufferAttribute(new Float32Array(6), 2),
    );

    const tempMeshes: THREE.Mesh[] = [];
    for (const mat of ['wood', 'stone', 'glass', 'metal'] as BlockMaterialType[]) {
      const m = new THREE.Mesh(tinyGeo, this.fractureMaterials[mat]);
      m.position.set(0, 0.5, 0);
      m.scale.setScalar(0.0001);
      m.frustumCulled = false;
      m.castShadow = !this.isSoftwareGl && mat !== 'glass';
      this.scene.add(m);
      tempMeshes.push(m);
    }
    for (const extraMat of [this.soilClodMaterial, this.ironMat]) {
      const m = new THREE.Mesh(tinyGeo, extraMat);
      m.position.set(0, 0.5, 0);
      m.scale.setScalar(0.0001);
      m.frustumCulled = false;
      m.castShadow = !this.isSoftwareGl && extraMat === this.soilClodMaterial;
      this.scene.add(m);
      tempMeshes.push(m);
    }

    let restored = false;
    return () => {
      if (restored) return;
      restored = true;
      for (const m of tempMeshes) {
        this.scene.remove(m);
      }
      tinyGeo.dispose();
    };
  }

  public reset(): void {
    for (const c of this.activeChunks) {
      c.polyFaces = undefined;
      this.scene.remove(c.mesh);
      c.mesh.geometry.dispose();
    }
    this.activeChunks = [];
    this.shadowDirty = false;
    this.rubble.reset();

    for (const mat of ['wood', 'stone', 'glass', 'metal'] as BlockMaterialType[]) {
      this.staticLayers[mat].reset();
      for (const pool of this.secondaryPools[mat]) {
        pool.reset();
      }
    }
    for (const pool of this.soilPools) {
      pool.reset();
    }
    for (const pool of this.ironHardwarePools) {
      pool.reset();
    }
    this.trimPools.slateShingle.reset();
    this.trimPools.woodTrim.reset();
    this.trimPools.mortarWedge.reset();
    this.trimPools.windowMuntin.reset();
    this.feathers.reset();
  }

  public dispose(): void {
    this.reset();
    for (const mat of ['wood', 'stone', 'glass', 'metal'] as BlockMaterialType[]) {
      this.staticLayers[mat].dispose();
      for (const pool of this.secondaryPools[mat]) {
        pool.dispose();
      }
      this.fractureMaterials[mat].dispose();
    }
    for (const pool of this.soilPools) {
      pool.dispose();
    }
    this.soilClodMaterial.dispose();
    for (const pool of this.ironHardwarePools) {
      pool.dispose();
    }
    this.trimPools.slateShingle.dispose();
    this.trimPools.woodTrim.dispose();
    this.trimPools.mortarWedge.dispose();
    this.trimPools.windowMuntin.dispose();
    this.ironMat.dispose();
    this.feathers.dispose();
  }
}
