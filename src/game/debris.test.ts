import test from 'node:test';
import assert from 'node:assert/strict';
import {
  solveHullPairXPBD,
  solveHullPointsAgainstFloor,
  solveHullPointsAgainstOBB,
  type HullBodyState,
} from './debris';
import type { TerrainFloorSample } from './terrainReaction';

test('solveHullPointsAgainstFloor tilts flat convex hull slab flush onto sloped crater floor without sinking', () => {
  const slab: HullBodyState = {
    px: 10.0,
    py: 0.42,
    pz: 0.0,
    vx: 0.0,
    vy: -3.2,
    vz: 0.0,
    qx: 0,
    qy: 0,
    qz: 0,
    qw: 1,
    avx: 0,
    avy: 0,
    avz: 0,
    invMass: 1 / 2.2,
    invInertia: 1 / 0.35,
    bounce: 0.16,
    friction: 0.65,
    contactPoints: [
      { x: -0.45, y: -0.14, z: -0.32 },
      { x: 0.45, y: -0.14, z: -0.32 },
      { x: -0.45, y: -0.14, z: 0.32 },
      { x: 0.45, y: -0.14, z: 0.32 },
      { x: -0.45, y: 0.14, z: -0.32 },
      { x: 0.45, y: 0.14, z: -0.32 },
      { x: -0.45, y: 0.14, z: 0.32 },
      { x: 0.45, y: 0.14, z: 0.32 },
    ],
  };

  // Crater wall sloping downward to the right (-0.36 grade)
  const sampleFloor = (x: number, _z: number, out: TerrainFloorSample): TerrainFloorSample => {
    const h = -0.36 * (x - 10.0);
    const invLen = 1 / Math.hypot(0.36, 1, 0);
    out.height = h;
    out.craterOffset = h;
    out.rubbleHeight = 0;
    out.scorch = 1;
    out.nx = 0.36 * invLen;
    out.ny = invLen;
    out.nz = 0;
    return out;
  };

  const scratch: TerrainFloorSample = {
    height: 0,
    craterOffset: 0,
    rubbleHeight: 0,
    scorch: 0,
    nx: 0,
    ny: 1,
    nz: 0,
  };

  const subDt = 1 / 120;
  for (let i = 0; i < 60; i++) {
    slab.vy -= 22 * subDt;
    slab.px += slab.vx * subDt;
    slab.py += slab.vy * subDt;
    slab.pz += slab.vz * subDt;

    // Integrate angular velocity quaternion
    const wx = slab.avx * subDt * 0.5;
    const wy = slab.avy * subDt * 0.5;
    const wz = slab.avz * subDt * 0.5;
    const qx = slab.qx;
    const qy = slab.qy;
    const qz = slab.qz;
    const qw = slab.qw;
    slab.qx = qx + (wx * qw + wy * qz - wz * qy);
    slab.qy = qy + (wy * qw - wx * qz + wz * qx);
    slab.qz = qz + (wz * qw + wx * qy - wy * qx);
    slab.qw = qw + (-wx * qx - wy * qy - wz * qz);
    const qLen = Math.hypot(slab.qx, slab.qy, slab.qz, slab.qw) || 1;
    slab.qx /= qLen;
    slab.qy /= qLen;
    slab.qz /= qLen;
    slab.qw /= qLen;

    solveHullPointsAgainstFloor(slab, sampleFloor, scratch, subDt);
    slab.vx *= 0.98;
    slab.vz *= 0.98;
    slab.avx *= 0.94;
    slab.avy *= 0.94;
    slab.avz *= 0.94;
  }

  const floorAtCenter = sampleFloor(slab.px, slab.pz, scratch).height;
  assert.ok(
    slab.py >= floorAtCenter + 0.04,
    `Slab center must stay above tilted floor (${floorAtCenter.toFixed(3)}), got y=${slab.py.toFixed(3)}`,
  );
  // Slope tilts downward toward +X -> slab rotates clockwise around Z -> negative qz
  assert.ok(slab.qz < -0.04, `Expected slab to tilt onto crater slope (negative qz), got ${slab.qz}`);
});

test('solveHullPointsAgainstOBB catches Voronoi slab on rotated fortress beam and solveHullPairXPBD stacks two chunks stably', () => {
  const makeBoxHull = (px: number, py: number): HullBodyState => ({
    px,
    py,
    pz: 0,
    vx: 0,
    vy: -2.0,
    vz: 0,
    qx: 0,
    qy: 0,
    qz: 0,
    qw: 1,
    avx: 0,
    avy: 0,
    avz: 0,
    invMass: 1 / 1.8,
    invInertia: 1 / 0.3,
    bounce: 0.14,
    friction: 0.72,
    contactPoints: [
      { x: -0.35, y: -0.18, z: -0.3 },
      { x: 0.35, y: -0.18, z: -0.3 },
      { x: -0.35, y: -0.18, z: 0.3 },
      { x: 0.35, y: -0.18, z: 0.3 },
      { x: -0.35, y: 0.18, z: -0.3 },
      { x: 0.35, y: 0.18, z: -0.3 },
      { x: -0.35, y: 0.18, z: 0.3 },
      { x: 0.35, y: 0.18, z: 0.3 },
    ],
  });

  const slab = makeBoxHull(10.0, 2.35);
  const beamOb = {
    position: { x: 10.0, y: 2.0, z: 0 },
    halfExtents: { x: 1.8, y: 0.25, z: 0.8 },
    quaternion: { x: 0, y: 0, z: Math.sin(0.08), w: Math.cos(0.08) },
  };

  let hitCount = 0;
  for (let i = 0; i < 30; i++) {
    slab.vy -= 22 * (1 / 120);
    slab.py += slab.vy * (1 / 120);
    const res = solveHullPointsAgainstOBB(slab, beamOb, 1 / 120, 0.14, 0.72, 0.85);
    if (res.hit && res.onTop) hitCount++;
  }
  assert.ok(hitCount >= 1, 'Hull should collide atop the rotated beam OBB');
  assert.ok(slab.py >= 2.25, `Hull should remain supported above beam surface, got y=${slab.py}`);

  // Pair stacking: bottom hull resting at y=0.2, top hull slightly overlapping from above
  const bottom = makeBoxHull(12.0, 0.22);
  bottom.vy = 0;
  const top = makeBoxHull(12.02, 0.50);
  top.vy = -1.8;
  const collided = solveHullPairXPBD(bottom, top, 0.52, 0.52, 1 / 120);
  assert.equal(collided, true, 'Overlapping hull pair should resolve via XPBD contact');
  assert.ok(top.py > bottom.py + 0.24, 'Top chunk must separate upward off bottom chunk');
});

test('solveHullPointsAgainstOBB reports high impactSpeed (> 7.8) on fast horizontal wall impact for secondary breakup', () => {
  const fastChunk: HullBodyState = {
    px: 9.25,
    py: 1.2,
    pz: 0,
    vx: 11.4,
    vy: 0,
    vz: 0,
    qx: 0,
    qy: 0,
    qz: 0,
    qw: 1,
    avx: 0,
    avy: 0,
    avz: 0,
    invMass: 1 / 2.0,
    invInertia: 1 / 0.35,
    bounce: 0.14,
    friction: 0.72,
    contactPoints: [
      { x: -0.3, y: -0.2, z: -0.25 },
      { x: 0.3, y: -0.2, z: -0.25 },
      { x: -0.3, y: -0.2, z: 0.25 },
      { x: 0.3, y: -0.2, z: 0.25 },
      { x: -0.3, y: 0.2, z: -0.25 },
      { x: 0.3, y: 0.2, z: -0.25 },
      { x: -0.3, y: 0.2, z: 0.25 },
      { x: 0.3, y: 0.2, z: 0.25 },
    ],
  };

  const wallOb = {
    position: { x: 10.0, y: 1.2, z: 0 },
    halfExtents: { x: 0.5, y: 1.5, z: 1.2 },
    quaternion: { x: 0, y: 0, z: 0, w: 1 },
  };

  const res = solveHullPointsAgainstOBB(fastChunk, wallOb, 1 / 120, 0.14, 0.72, 0.85);
  assert.equal(res.hit, true, 'Fast horizontal chunk overlapping wall OBB must trigger collision');
  assert.ok(res.impactSpeed > 7.8, `Expected wall impactSpeed > 7.8, got ${res.impactSpeed}`);
});


