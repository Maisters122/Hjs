import type {
  BirdType,
  BlockMaterialType,
  BodyKind,
  CollisionEvent,
  DamageMode,
  PigVariant,
  Quat,
  Vec3,
} from './types';
import { computePartialCleavage, type FracturePieceData, type PolyFace } from './fracture';
import type { TerrainFloorSample } from './terrainReaction';

export interface MaterialPhysicsProps {
  density: number;
  hp: number;
  restitution: number;
  friction: number;
  damageThreshold: number;
  score: number;
}

export const BLOCK_MATERIAL_PROPS: Record<BlockMaterialType, MaterialPhysicsProps> = {
  glass: {
    density: 1.15,
    hp: 26,
    restitution: 0.24,
    friction: 0.34,
    damageThreshold: 3.6,
    score: 500,
  },
  wood: {
    density: 1.55,
    hp: 68,
    restitution: 0.2,
    friction: 0.56,
    damageThreshold: 5.4,
    score: 750,
  },
  stone: {
    density: 2.7,
    hp: 175,
    restitution: 0.14,
    friction: 0.72,
    damageThreshold: 8.6,
    score: 1200,
  },
  metal: {
    density: 4.8,
    hp: 540,
    restitution: 0.26,
    friction: 0.58,
    damageThreshold: 18.5,
    score: 2200,
  },
};

export const BIRD_PHYSICS_PROPS: Record<
  BirdType,
  { radius: number; mass: number; restitution: number; friction: number; damageMultiplier: number }
> = {
  red: { radius: 0.44, mass: 3.4, restitution: 0.42, friction: 0.52, damageMultiplier: 1.15 },
  yellow: { radius: 0.42, mass: 2.9, restitution: 0.38, friction: 0.42, damageMultiplier: 1.35 },
  black: { radius: 0.52, mass: 5.2, restitution: 0.28, friction: 0.62, damageMultiplier: 1.65 },
  zeus: { radius: 0.46, mass: 3.8, restitution: 0.36, friction: 0.48, damageMultiplier: 1.45 },
  specter: { radius: 0.45, mass: 3.1, restitution: 0.34, friction: 0.4, damageMultiplier: 1.35 },
};

export const PIG_VARIANT_PROPS: Record<
  PigVariant,
  { hp: number; score: number; mass: number; damageThreshold: number }
> = {
  grunt: { hp: 24, score: 5000, mass: 2.2, damageThreshold: 3.1 },
  helmet: { hp: 52, score: 6500, mass: 2.8, damageThreshold: 4.5 },
  king: { hp: 82, score: 9000, mass: 3.5, damageThreshold: 5.2 },
};

export interface RigidBody {
  id: string;
  kind: BodyKind;
  shape: 'sphere' | 'box';
  position: Vec3;
  velocity: Vec3;
  quaternion: Quat;
  angularVelocity: Vec3;
  mass: number;
  invMass: number;
  halfExtents: Vec3; // box half sizes, or (r, r, r) for sphere
  radius: number;
  invInertiaLocal: Vec3;
  restitution: number;
  friction: number;
  hp: number;
  maxHp: number;
  damageThreshold: number;
  scoreValue: number;
  material?: BlockMaterialType;
  birdType?: BirdType;
  pigVariant?: PigVariant;
  isStatic: boolean;
  isSleeping: boolean;
  sleepTimer: number;
  alive: boolean;
  launched: boolean;
  hitFlashTimer: number;
  damageMultiplier: number;
  lastImpactPoint?: Vec3;
  lastImpactDir?: Vec3;
  lastImpactSpeed: number;
  groundSlideDustCooldown: number;
  cleaveCount?: number;
  dentCount?: number;
  scorch?: number;
  damageMode?: DamageMode;
  stressShedCooldown?: number;
  polyFaces?: PolyFace[];
  pendingSurvivorPiece?: FracturePieceData;
  pendingCleavePieces?: FracturePieceData[];
}

export interface StructuralJoint {
  aIndex: number;
  bIndex: number;
  aId: string;
  bId: string;
  anchorA: Vec3;
  anchorB: Vec3;
  breakDist: number;
  breakSpeed: number;
  stress: number;
  broken: boolean;
  material: BlockMaterialType;
  isVerticalSupport?: boolean;
}

export interface PhysicsWorld {
  bodies: RigidBody[];
  joints: StructuralJoint[];
  gravity: number;
  events: CollisionEvent[];
  simTime: number;
  terrainFloorFn?: (x: number, z: number, out?: TerrainFloorSample) => TerrainFloorSample;
}

const _floorScratch: TerrainFloorSample = {
  height: 0,
  craterOffset: 0,
  rubbleHeight: 0,
  scorch: 0,
  nx: 0,
  ny: 1,
  nz: 0,
};

const _groundContacts: ContactPoint[] = Array.from({ length: 8 }, () => ({
  point: { x: 0, y: 0, z: 0 },
  normal: { x: 0, y: -1, z: 0 },
  penetration: 0,
}));

let _wakeEpoch = 0;
const _pairA: number[] = [];
const _pairB: number[] = [];
const _matR = new Float64Array(9);
const _matAbsR = new Float64Array(9);
const _axesA: [Vec3, Vec3, Vec3] = [{ x: 0, y: 0, z: 0 }, { x: 0, y: 0, z: 0 }, { x: 0, y: 0, z: 0 }];
const _axesB: [Vec3, Vec3, Vec3] = [{ x: 0, y: 0, z: 0 }, { x: 0, y: 0, z: 0 }, { x: 0, y: 0, z: 0 }];
const _polyBufA: Vec3[] = Array.from({ length: 12 }, () => ({ x: 0, y: 0, z: 0 }));
const _polyBufB: Vec3[] = Array.from({ length: 12 }, () => ({ x: 0, y: 0, z: 0 }));
const _boxContacts: ContactPoint[] = Array.from({ length: 8 }, () => ({
  point: { x: 0, y: 0, z: 0 },
  normal: { x: 0, y: 1, z: 0 },
  penetration: 0,
}));
const _singleCp: ContactPoint = {
  point: { x: 0, y: 0, z: 0 },
  normal: { x: 0, y: 1, z: 0 },
  penetration: 0,
};
const _scLocalCenter: Vec3 = { x: 0, y: 0, z: 0 };
const _scLocalNormal: Vec3 = { x: 0, y: 0, z: 0 };
const _scLocalClosest: Vec3 = { x: 0, y: 0, z: 0 };
const _scWorldNormal: Vec3 = { x: 0, y: 0, z: 0 };
const _scWorldClosest: Vec3 = { x: 0, y: 0, z: 0 };
const _scRel: Vec3 = { x: 0, y: 0, z: 0 };
const _scBestAxis: Vec3 = { x: 0, y: 1, z: 0 };
const _scRefOutNormal: Vec3 = { x: 0, y: 0, z: 0 };
const _scPlaneN: Vec3 = { x: 0, y: 0, z: 0 };
const _scPlaneP: Vec3 = { x: 0, y: 0, z: 0 };
const _scRA: Vec3 = { x: 0, y: 0, z: 0 };
const _scRB: Vec3 = { x: 0, y: 0, z: 0 };
const _scVelA: Vec3 = { x: 0, y: 0, z: 0 };
const _scVelB: Vec3 = { x: 0, y: 0, z: 0 };
const _scWxr: Vec3 = { x: 0, y: 0, z: 0 };
const _scRv: Vec3 = { x: 0, y: 0, z: 0 };
const _scRAxN: Vec3 = { x: 0, y: 0, z: 0 };
const _scInvIA: Vec3 = { x: 0, y: 0, z: 0 };
const _scRBxN: Vec3 = { x: 0, y: 0, z: 0 };
const _scInvIB: Vec3 = { x: 0, y: 0, z: 0 };
const _scCrossTmp: Vec3 = { x: 0, y: 0, z: 0 };
const _scImpulse: Vec3 = { x: 0, y: 0, z: 0 };
const _scTorque: Vec3 = { x: 0, y: 0, z: 0 };
const _scDAng: Vec3 = { x: 0, y: 0, z: 0 };
const _scTangent: Vec3 = { x: 0, y: 0, z: 0 };
const _scFImp: Vec3 = { x: 0, y: 0, z: 0 };
const _scNegN: Vec3 = { x: 0, y: 0, z: 0 };
const _scInvInertiaTmp: Vec3 = { x: 0, y: 0, z: 0 };

function sampleWorldFloor(world: PhysicsWorld, x: number, z: number): TerrainFloorSample {
  if (world.terrainFloorFn) {
    return world.terrainFloorFn(x, z, _floorScratch);
  }
  _floorScratch.height = 0;
  _floorScratch.craterOffset = 0;
  _floorScratch.rubbleHeight = 0;
  _floorScratch.scorch = 0;
  _floorScratch.nx = 0;
  _floorScratch.ny = 1;
  _floorScratch.nz = 0;
  return _floorScratch;
}

export function wakeBodiesNearPoint(world: PhysicsWorld, x: number, z: number, radius: number): void {
  const r2 = (radius + 1.5) * (radius + 1.5);
  for (const b of world.bodies) {
    if (!b.alive || b.isStatic) continue;
    const dx = b.position.x - x;
    const dz = b.position.z - z;
    if (dx * dx + dz * dz <= r2) {
      if (b.isSleeping) _wakeEpoch++;
      b.isSleeping = false;
      b.sleepTimer = 0;
    }
  }
}

// --- Vector & Quaternion Helpers ---

export function v3(x = 0, y = 0, z = 0): Vec3 {
  return { x, y, z };
}

export function v3Dot(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

export function v3Cross(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

export function v3LenSq(a: Vec3): number {
  return a.x * a.x + a.y * a.y + a.z * a.z;
}

export function v3Len(a: Vec3): number {
  return Math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
}

export function quatFromAxisAngle(axis: Vec3, angle: number): Quat {
  const half = angle * 0.5;
  const s = Math.sin(half);
  return {
    x: axis.x * s,
    y: axis.y * s,
    z: axis.z * s,
    w: Math.cos(half),
  };
}

export function quatNormalize(q: Quat): void {
  const len = Math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  if (len > 1e-8) {
    const inv = 1 / len;
    q.x *= inv;
    q.y *= inv;
    q.z *= inv;
    q.w *= inv;
  } else {
    q.x = 0;
    q.y = 0;
    q.z = 0;
    q.w = 1;
  }
}

export function rotateVecByQuat(v: Vec3, q: Quat): Vec3 {
  const ix = q.w * v.x + q.y * v.z - q.z * v.y;
  const iy = q.w * v.y + q.z * v.x - q.x * v.z;
  const iz = q.w * v.z + q.x * v.y - q.y * v.x;
  const iw = -q.x * v.x - q.y * v.y - q.z * v.z;
  return {
    x: ix * q.w + iw * -q.x + iy * -q.z - iz * -q.y,
    y: iy * q.w + iw * -q.y + iz * -q.x - ix * -q.z,
    z: iz * q.w + iw * -q.z + ix * -q.y - iy * -q.x,
  };
}

export function rotateVecByQuatInv(v: Vec3, q: Quat): Vec3 {
  return rotateVecByQuat(v, { x: -q.x, y: -q.y, z: -q.z, w: q.w });
}

function fillBoxAxes(q: Quat, out: [Vec3, Vec3, Vec3]): void {
  const x = q.x,
    y = q.y,
    z = q.z,
    w = q.w;
  const x2 = x + x,
    y2 = y + y,
    z2 = z + z;
  const xx = x * x2,
    xy = x * y2,
    xz = x * z2;
  const yy = y * y2,
    yz = y * z2,
    zz = z * z2;
  const wx = w * x2,
    wy = w * y2,
    wz = w * z2;

  out[0].x = 1 - (yy + zz);
  out[0].y = xy + wz;
  out[0].z = xz - wy;
  out[1].x = xy - wz;
  out[1].y = 1 - (xx + zz);
  out[1].z = yz + wx;
  out[2].x = xz + wy;
  out[2].y = yz - wx;
  out[2].z = 1 - (xx + yy);
}

function getBoxAxes(q: Quat): [Vec3, Vec3, Vec3] {
  fillBoxAxes(q, _axesA);
  return _axesA;
}

function rotateVecByQuatInto(vx: number, vy: number, vz: number, q: Quat, out: Vec3): void {
  const ix = q.w * vx + q.y * vz - q.z * vy;
  const iy = q.w * vy + q.z * vx - q.x * vz;
  const iz = q.w * vz + q.x * vy - q.y * vx;
  const iw = -q.x * vx - q.y * vy - q.z * vz;
  out.x = ix * q.w + iw * -q.x + iy * -q.z - iz * -q.y;
  out.y = iy * q.w + iw * -q.y + iz * -q.x - ix * -q.z;
  out.z = iz * q.w + iw * -q.z + ix * -q.y - iy * -q.x;
}

function rotateVecByQuatInvInto(vx: number, vy: number, vz: number, q: Quat, out: Vec3): void {
  const qx = -q.x;
  const qy = -q.y;
  const qz = -q.z;
  const qw = q.w;
  const ix = qw * vx + qy * vz - qz * vy;
  const iy = qw * vy + qz * vx - qx * vz;
  const iz = qw * vz + qx * vy - qy * vx;
  const iw = -qx * vx - qy * vy - qz * vz;
  out.x = ix * qw + iw * -qx + iy * -qz - iz * -qy;
  out.y = iy * qw + iw * -qy + iz * -qx - ix * -qz;
  out.z = iz * qw + iw * -qz + ix * -qy - iy * -qx;
}

function applyWorldInvInertiaInto(body: RigidBody, v: Vec3, out: Vec3): void {
  if (body.invMass === 0) {
    out.x = 0;
    out.y = 0;
    out.z = 0;
    return;
  }
  if (body.shape === 'sphere') {
    const k = body.invInertiaLocal.x;
    out.x = v.x * k;
    out.y = v.y * k;
    out.z = v.z * k;
    return;
  }
  rotateVecByQuatInvInto(v.x, v.y, v.z, body.quaternion, _scInvInertiaTmp);
  _scInvInertiaTmp.x *= body.invInertiaLocal.x;
  _scInvInertiaTmp.y *= body.invInertiaLocal.y;
  _scInvInertiaTmp.z *= body.invInertiaLocal.z;
  rotateVecByQuatInto(_scInvInertiaTmp.x, _scInvInertiaTmp.y, _scInvInertiaTmp.z, body.quaternion, out);
}

function v3CrossInto(a: Vec3, b: Vec3, out: Vec3): void {
  const ax = a.x, ay = a.y, az = a.z;
  const bx = b.x, by = b.y, bz = b.z;
  out.x = ay * bz - az * by;
  out.y = az * bx - ax * bz;
  out.z = ax * by - ay * bx;
}

// --- World & Body Factory ---

export function createPhysicsWorld(gravity = -19.5): PhysicsWorld {
  return {
    bodies: [],
    joints: [],
    gravity,
    events: [],
    simTime: 0,
  };
}

/**
 * Detects contacting structural faces between fortress blocks and binds them with
 * mortar (stone), mortise-and-iron (wood), or leaded frame (glass) joints.
 */
export function buildStructuralJoints(world: PhysicsWorld): number {
  world.joints.length = 0;
  const bodies = world.bodies;
  const n = bodies.length;
  const gapTol = 0.09;
  const overlapMin = 0.18;

  for (let i = 0; i < n; i++) {
    const a = bodies[i];
    if (!a.alive || a.kind !== 'block') continue;
    for (let j = i + 1; j < n; j++) {
      const b = bodies[j];
      if (!b.alive || b.kind !== 'block') continue;

      const dx = Math.abs(b.position.x - a.position.x);
      const dy = Math.abs(b.position.y - a.position.y);
      const dz = Math.abs(b.position.z - a.position.z);

      const ox = a.halfExtents.x + b.halfExtents.x - dx;
      const oy = a.halfExtents.y + b.halfExtents.y - dy;
      const oz = a.halfExtents.z + b.halfExtents.z - dz;

      // Two axes must overlap solidly while the third axis is within contact seam tolerance
      const touchY = oy >= -gapTol && oy <= 0.12 && ox >= overlapMin && oz >= overlapMin;
      const touchX = ox >= -gapTol && ox <= 0.12 && oy >= overlapMin && oz >= overlapMin;
      const touchZ = oz >= -gapTol && oz <= 0.12 && ox >= overlapMin && oy >= overlapMin;

      if (!touchY && !touchX && !touchZ) continue;

      // Seam contact point in world space (clamped overlap midpoint)
      const minX = Math.max(a.position.x - a.halfExtents.x, b.position.x - b.halfExtents.x);
      const maxX = Math.min(a.position.x + a.halfExtents.x, b.position.x + b.halfExtents.x);
      const minY = Math.max(a.position.y - a.halfExtents.y, b.position.y - b.halfExtents.y);
      const maxY = Math.min(a.position.y + a.halfExtents.y, b.position.y + b.halfExtents.y);
      const minZ = Math.max(a.position.z - a.halfExtents.z, b.position.z - b.halfExtents.z);
      const maxZ = Math.min(a.position.z + a.halfExtents.z, b.position.z + b.halfExtents.z);

      const seamWorld: Vec3 = {
        x: (minX + maxX) * 0.5,
        y: (minY + maxY) * 0.5,
        z: (minZ + maxZ) * 0.5,
      };

      const anchorA = rotateVecByQuatInv(
        {
          x: seamWorld.x - a.position.x,
          y: seamWorld.y - a.position.y,
          z: seamWorld.z - a.position.z,
        },
        a.quaternion,
      );
      const anchorB = rotateVecByQuatInv(
        {
          x: seamWorld.x - b.position.x,
          y: seamWorld.y - b.position.y,
          z: seamWorld.z - b.position.z,
        },
        b.quaternion,
      );

      const matA = a.material ?? 'wood';
      const matB = b.material ?? 'wood';
      const weakestMat: BlockMaterialType =
        matA === 'glass' || matB === 'glass'
          ? 'glass'
          : matA === 'wood' || matB === 'wood'
            ? 'wood'
            : matA === 'stone' || matB === 'stone'
              ? 'stone'
              : 'metal';

      const breakDist =
        weakestMat === 'glass'
          ? 0.14
          : weakestMat === 'wood'
            ? 0.32
            : weakestMat === 'stone'
              ? 0.24
              : 0.34;
      const breakSpeed =
        weakestMat === 'glass'
          ? 2.8
          : weakestMat === 'wood'
            ? 5.0
            : weakestMat === 'stone'
              ? 5.6
              : 7.8;

      world.joints.push({
        aIndex: i,
        bIndex: j,
        aId: a.id,
        bId: b.id,
        anchorA,
        anchorB,
        breakDist,
        breakSpeed,
        stress: 0,
        broken: false,
        material: weakestMat,
        isVerticalSupport: touchY,
      });
    }
  }

  return world.joints.length;
}

function solveStructuralJoints(world: PhysicsWorld, subDt: number): void {
  const joints = world.joints;
  if (joints.length === 0) return;
  const bodies = world.bodies;

  for (let i = 0; i < joints.length; i++) {
    const jt = joints[i];
    if (jt.broken) continue;

    const a = bodies[jt.aIndex];
    const b = bodies[jt.bIndex];
    if (!a || !b) {
      jt.broken = true;
      continue;
    }

    // If either joined block shattered, snap the structural seam and transfer load shock to neighbor joints
    if (!a.alive || !b.alive) {
      jt.broken = true;
      const survivor = a.alive ? a : b.alive ? b : null;
      const survivorIdx = survivor === a ? jt.aIndex : survivor === b ? jt.bIndex : -1;
      if (survivor) {
        survivor.isSleeping = false;
        survivor.sleepTimer = 0;
        const rLocal = survivor === a ? jt.anchorA : jt.anchorB;
        const rWorld = rotateVecByQuat(rLocal, survivor.quaternion);
        world.events.push({
          type: 'joint_snap',
          position: {
            x: survivor.position.x + rWorld.x,
            y: survivor.position.y + rWorld.y,
            z: survivor.position.z + rWorld.z,
          },
          intensity: 0.72,
          material: jt.material,
          bodyId: survivor.id,
          scoreDelta: 0,
        });
        // Load redistribution shock into remaining joints connected to the survivor
        for (let k = 0; k < joints.length; k++) {
          const other = joints[k];
          if (other.broken) continue;
          if (other.aIndex === survivorIdx || other.bIndex === survivorIdx) {
            other.stress += jt.isVerticalSupport ? 0.38 : 0.22;
          }
        }
      }
      continue;
    }

    if (a.isSleeping && b.isSleeping) continue;

    const rA = rotateVecByQuat(jt.anchorA, a.quaternion);
    const rB = rotateVecByQuat(jt.anchorB, b.quaternion);

    const pAx = a.position.x + rA.x;
    const pAy = a.position.y + rA.y;
    const pAz = a.position.z + rA.z;
    const pBx = b.position.x + rB.x;
    const pBy = b.position.y + rB.y;
    const pBz = b.position.z + rB.z;

    const dx = pBx - pAx;
    const dy = pBy - pAy;
    const dz = pBz - pAz;
    const sepLen = Math.sqrt(dx * dx + dy * dy + dz * dz);

    const wA = a.isSleeping ? { x: 0, y: 0, z: 0 } : v3Cross(a.angularVelocity, rA);
    const wB = b.isSleeping ? { x: 0, y: 0, z: 0 } : v3Cross(b.angularVelocity, rB);
    const vAx = a.isSleeping ? 0 : a.velocity.x + wA.x;
    const vAy = a.isSleeping ? 0 : a.velocity.y + wA.y;
    const vAz = a.isSleeping ? 0 : a.velocity.z + wA.z;
    const vBx = b.isSleeping ? 0 : b.velocity.x + wB.x;
    const vBy = b.isSleeping ? 0 : b.velocity.y + wB.y;
    const vBz = b.isSleeping ? 0 : b.velocity.z + wB.z;

    const rvx = vBx - vAx;
    const rvy = vBy - vAy;
    const rvz = vBz - vAz;
    const relSpeed = Math.sqrt(rvx * rvx + rvy * rvy + rvz * rvz);

    const strain = Math.max(sepLen / jt.breakDist, relSpeed / jt.breakSpeed);
    const highEnergyShear = relSpeed >= jt.breakSpeed * 0.72 || sepLen >= jt.breakDist * 1.15;
    if (world.simTime >= 0.55 || highEnergyShear) {
      if (world.simTime >= 0.55 && strain > 0.38) {
        jt.stress += (strain - 0.38) * subDt * 2.4;
      }
      if (strain >= 1.0 || highEnergyShear || jt.stress >= 1.0) {
        jt.broken = true;
        if (a.isSleeping || b.isSleeping) _wakeEpoch++;
        a.isSleeping = false;
        a.sleepTimer = 0;
        b.isSleeping = false;
        b.sleepTimer = 0;
        // Propagate structural load shock to neighboring joints
        for (let k = 0; k < joints.length; k++) {
          const other = joints[k];
          if (other.broken || k === i) continue;
          if (
            other.aIndex === jt.aIndex ||
            other.bIndex === jt.aIndex ||
            other.aIndex === jt.bIndex ||
            other.bIndex === jt.bIndex
          ) {
            other.stress += 0.28;
          }
        }
        world.events.push({
          type: 'joint_snap',
          position: {
            x: (pAx + pBx) * 0.5,
            y: (pAy + pBy) * 0.5,
            z: (pAz + pBz) * 0.5,
          },
          intensity: Math.min(1.2, Math.max(0.45, strain * 0.72)),
          material: jt.material,
          scoreDelta: 0,
        });
        continue;
      }
    }

    // Cohesive mortar/mortise bonding while intact; wood exhibits higher elastic hinge yield before snapping
    const invA = a.isStatic || a.isSleeping ? 0 : a.invMass;
    const invB = b.isStatic || b.isSleeping ? 0 : b.invMass;
    const totalInv = invA + invB;
    if (totalInv <= 0) continue;

    if (sepLen > 0.004) {
      const pullGain = jt.material === 'wood' ? 0.11 : 0.16;
      const pull = (sepLen * pullGain) / totalInv;
      const nx = dx / sepLen;
      const ny = dy / sepLen;
      const nz = dz / sepLen;
      if (invA > 0) {
        a.position.x += nx * pull * invA;
        a.position.y += ny * pull * invA;
        a.position.z += nz * pull * invA;
      }
      if (invB > 0) {
        b.position.x -= nx * pull * invB;
        b.position.y -= ny * pull * invB;
        b.position.z -= nz * pull * invB;
      }
    }

    if (relSpeed > 0.05) {
      const dampGain = jt.material === 'wood' ? 0.10 : 0.14;
      const damp = dampGain / totalInv;
      if (invA > 0) {
        a.velocity.x += rvx * damp * invA;
        a.velocity.y += rvy * damp * invA;
        a.velocity.z += rvz * damp * invA;
      }
      if (invB > 0) {
        b.velocity.x -= rvx * damp * invB;
        b.velocity.y -= rvy * damp * invB;
        b.velocity.z -= rvz * damp * invB;
      }
    }

    // Elastic wooden hinge flex: wood joints yield softly and damp torsional whip under dynamic load
    if (jt.material === 'wood') {
      const relWx = (b.isSleeping ? 0 : b.angularVelocity.x) - (a.isSleeping ? 0 : a.angularVelocity.x);
      const relWy = (b.isSleeping ? 0 : b.angularVelocity.y) - (a.isSleeping ? 0 : a.angularVelocity.y);
      const relWz = (b.isSleeping ? 0 : b.angularVelocity.z) - (a.isSleeping ? 0 : a.angularVelocity.z);
      const kDamp = 0.12;
      const useTorque = sepLen > 0.065 && relSpeed > 0.35;
      const kFlex = useTorque ? 2.4 * subDt : 0;
      const torqueAx = useTorque ? rA.y * dz - rA.z * dy : 0;
      const torqueAy = useTorque ? rA.z * dx - rA.x * dz : 0;
      const torqueAz = useTorque ? rA.x * dy - rA.y * dx : 0;
      const torqueBx = useTorque ? rB.y * dz - rB.z * dy : 0;
      const torqueBy = useTorque ? rB.z * dx - rB.x * dz : 0;
      const torqueBz = useTorque ? rB.x * dy - rB.y * dx : 0;
      if (!a.isStatic && !a.isSleeping) {
        a.angularVelocity.x = Math.max(-14, Math.min(14, a.angularVelocity.x + torqueAx * kFlex + relWx * kDamp));
        a.angularVelocity.y = Math.max(-14, Math.min(14, a.angularVelocity.y + torqueAy * kFlex + relWy * kDamp));
        a.angularVelocity.z = Math.max(-14, Math.min(14, a.angularVelocity.z + torqueAz * kFlex + relWz * kDamp));
      }
      if (!b.isStatic && !b.isSleeping) {
        b.angularVelocity.x = Math.max(-14, Math.min(14, b.angularVelocity.x - torqueBx * kFlex - relWx * kDamp));
        b.angularVelocity.y = Math.max(-14, Math.min(14, b.angularVelocity.y - torqueBy * kFlex - relWy * kDamp));
        b.angularVelocity.z = Math.max(-14, Math.min(14, b.angularVelocity.z - torqueBz * kFlex - relWz * kDamp));
      }
    }
  }
}

export function createBlockBody(
  id: string,
  x: number,
  y: number,
  z: number,
  w: number,
  h: number,
  d: number,
  material: BlockMaterialType,
  ry = 0,
): RigidBody {
  const props = BLOCK_MATERIAL_PROPS[material];
  const volume = Math.max(0.05, w * h * d);
  const mass = volume * props.density;
  const ix = (mass / 12) * (h * h + d * d);
  const iy = (mass / 12) * (w * w + d * d);
  const iz = (mass / 12) * (w * w + h * h);

  return {
    id,
    kind: 'block',
    shape: 'box',
    position: { x, y, z },
    velocity: { x: 0, y: 0, z: 0 },
    quaternion: quatFromAxisAngle({ x: 0, y: 1, z: 0 }, ry),
    angularVelocity: { x: 0, y: 0, z: 0 },
    mass,
    invMass: 1 / mass,
    halfExtents: { x: w * 0.5, y: h * 0.5, z: d * 0.5 },
    radius: Math.sqrt(w * w + h * h + d * d) * 0.5,
    invInertiaLocal: { x: 1 / ix, y: 1 / iy, z: 1 / iz },
    restitution: props.restitution,
    friction: props.friction,
    hp: props.hp,
    maxHp: props.hp,
    damageThreshold: props.damageThreshold,
    scoreValue: props.score,
    material,
    isStatic: false,
    isSleeping: true,
    sleepTimer: 0,
    alive: true,
    launched: true,
    hitFlashTimer: 0,
    damageMultiplier: 1,
    lastImpactSpeed: 0,
    groundSlideDustCooldown: 0,
  };
}

export function createPigBody(
  id: string,
  x: number,
  y: number,
  z: number,
  radius: number,
  variant: PigVariant,
): RigidBody {
  const props = PIG_VARIANT_PROPS[variant];
  const inertia = (2 / 5) * props.mass * radius * radius;
  return {
    id,
    kind: 'pig',
    shape: 'sphere',
    position: { x, y, z },
    velocity: { x: 0, y: 0, z: 0 },
    quaternion: { x: 0, y: 0, z: 0, w: 1 },
    angularVelocity: { x: 0, y: 0, z: 0 },
    mass: props.mass,
    invMass: 1 / props.mass,
    halfExtents: { x: radius, y: radius, z: radius },
    radius,
    invInertiaLocal: { x: 1 / inertia, y: 1 / inertia, z: 1 / inertia },
    restitution: 0.3,
    friction: 0.55,
    hp: props.hp,
    maxHp: props.hp,
    damageThreshold: props.damageThreshold,
    scoreValue: props.score,
    pigVariant: variant,
    isStatic: false,
    isSleeping: true,
    sleepTimer: 0,
    alive: true,
    launched: true,
    hitFlashTimer: 0,
    damageMultiplier: 1,
    lastImpactSpeed: 0,
    groundSlideDustCooldown: 0,
  };
}

export function createBirdBody(
  id: string,
  birdType: BirdType,
  x: number,
  y: number,
  z: number,
): RigidBody {
  const props = BIRD_PHYSICS_PROPS[birdType];
  const inertia = (2 / 5) * props.mass * props.radius * props.radius;
  return {
    id,
    kind: 'bird',
    shape: 'sphere',
    position: { x, y, z },
    velocity: { x: 0, y: 0, z: 0 },
    quaternion: { x: 0, y: 0, z: 0, w: 1 },
    angularVelocity: { x: 0, y: 0, z: 0 },
    mass: props.mass,
    invMass: 1 / props.mass,
    halfExtents: { x: props.radius, y: props.radius, z: props.radius },
    radius: props.radius,
    invInertiaLocal: { x: 1 / inertia, y: 1 / inertia, z: 1 / inertia },
    restitution: props.restitution,
    friction: props.friction,
    hp: 9999,
    maxHp: 9999,
    damageThreshold: 999,
    scoreValue: 0,
    birdType,
    isStatic: false,
    isSleeping: false,
    sleepTimer: 0,
    alive: true,
    launched: false,
    hitFlashTimer: 0,
    damageMultiplier: props.damageMultiplier,
    lastImpactSpeed: 0,
    groundSlideDustCooldown: 0,
  };
}

export function wakeAllNearby(world: PhysicsWorld, origin: Vec3, radius: number): void {
  const r2 = radius * radius;
  for (const b of world.bodies) {
    if (!b.alive || b.isStatic) continue;
    const dx = b.position.x - origin.x;
    const dy = b.position.y - origin.y;
    const dz = b.position.z - origin.z;
    if (dx * dx + dy * dy + dz * dz <= r2) {
      if (b.isSleeping) _wakeEpoch++;
      b.isSleeping = false;
      b.sleepTimer = 0;
    }
  }
}

function wakeAllBodies(world: PhysicsWorld): void {
  for (const b of world.bodies) {
    if (b.alive && !b.isStatic) {
      b.isSleeping = false;
      b.sleepTimer = 0;
    }
  }
}

// --- Damage, Progressive Cleavage & Metal Denting ---

function tryProgressiveMetalDent(
  world: PhysicsWorld,
  body: RigidBody,
  damage: number,
  contactPoint: Vec3,
  impactDir: Vec3,
  effectiveSpeed: number,
  outEvents: CollisionEvent[],
  allowBeforeSettle = false,
): boolean {
  if (!body.alive || body.kind !== 'block' || body.material !== 'metal' || body.hp <= 0) {
    return false;
  }
  if (!allowBeforeSettle && world.simTime < 0.65) return false;
  const dentCount = body.dentCount ?? 0;
  if (dentCount >= 4 || damage < 4.5) return false;

  body.dentCount = dentCount + 1;
  // Plastic deformation absorbs energy and reduces rebound
  body.restitution = Math.max(0.06, body.restitution * 0.72);
  const maxSpan = Math.max(body.halfExtents.x, body.halfExtents.y, body.halfExtents.z);
  const dentRadius = Math.min(maxSpan * 0.85, 0.36 + effectiveSpeed * 0.032);
  const dentDepth = Math.min(0.28, 0.06 + damage * 0.0038);

  outEvents.push({
    type: 'metal_dent',
    position: { ...contactPoint },
    intensity: Math.min(1.15, damage / 42 + 0.25),
    material: 'metal',
    bodyId: body.id,
    scoreDelta: Math.round(damage * 3),
    impactPoint: { ...contactPoint },
    impactDir: { ...impactDir },
    impulse: effectiveSpeed,
    dentRadius,
    dentDepth,
  });
  return true;
}

function applyBeamSplitResult(
  world: PhysicsWorld,
  body: RigidBody,
  bodyIndex: number,
  res: NonNullable<ReturnType<typeof computePartialCleavage>>,
  contactPoint: Vec3,
  impactDir: Vec3,
  damage: number,
  effectiveSpeed: number,
  seed: number,
  outEvents: CollisionEvent[],
): boolean {
  if (res.kind !== 'split' || !res.survivorB) return false;
  const oldPos = { ...body.position };
  const cleaveCount = body.cleaveCount ?? 0;

  const volA = res.survivorA.volumeRatio;
  const volB = res.survivorB.volumeRatio;
  const fracA = Math.max(0.24, Math.min(0.76, volA / Math.max(1e-4, volA + volB)));
  const totalMass = body.mass;

  const shiftA = rotateVecByQuat(res.survivorA.centroidOffset, body.quaternion);
  const shiftB = rotateVecByQuat(res.survivorB.centroidOffset, body.quaternion);

  const wA = res.survivorA.halfExtents.x * 2;
  const hA = res.survivorA.halfExtents.y * 2;
  const dA = res.survivorA.halfExtents.z * 2;
  const massA = Math.max(0.2, totalMass * fracA);
  const ixA = (massA / 12) * (hA * hA + dA * dA);
  const iyA = (massA / 12) * (wA * wA + dA * dA);
  const izA = (massA / 12) * (wA * wA + hA * hA);

  body.position.x = oldPos.x + shiftA.x;
  body.position.y = oldPos.y + shiftA.y;
  body.position.z = oldPos.z + shiftA.z;
  body.halfExtents = { ...res.survivorA.halfExtents };
  body.radius = Math.hypot(body.halfExtents.x, body.halfExtents.y, body.halfExtents.z);
  body.mass = massA;
  body.invMass = 1 / massA;
  body.invInertiaLocal = { x: 1 / Math.max(0.01, ixA), y: 1 / Math.max(0.01, iyA), z: 1 / Math.max(0.01, izA) };
  body.polyFaces = res.survivorA.polyFaces;
  body.cleaveCount = cleaveCount + 1;
  body.pendingSurvivorPiece = res.survivorA.pieceData;
  body.pendingCleavePieces = res.detachedPieces;

  const wB = res.survivorB.halfExtents.x * 2;
  const hB = res.survivorB.halfExtents.y * 2;
  const dB = res.survivorB.halfExtents.z * 2;
  const massB = Math.max(0.2, totalMass * (1 - fracA));
  const ixB = (massB / 12) * (hB * hB + dB * dB);
  const iyB = (massB / 12) * (wB * wB + dB * dB);
  const izB = (massB / 12) * (wB * wB + hB * hB);

  const oldHp = body.hp;
  body.hp = Math.max(4, oldHp * fracA);
  const childId = `${body.id}__s${world.bodies.length}`;
  const childIndex = world.bodies.length;

  const sepDirLen = Math.hypot(shiftB.x - shiftA.x, shiftB.y - shiftA.y, shiftB.z - shiftA.z) || 1;
  const sepNx = (shiftB.x - shiftA.x) / sepDirLen;
  const sepNy = (shiftB.y - shiftA.y) / sepDirLen;
  const sepNz = (shiftB.z - shiftA.z) / sepDirLen;

  const childBody: RigidBody = {
    id: childId,
    kind: 'block',
    shape: 'box',
    position: {
      x: oldPos.x + shiftB.x,
      y: oldPos.y + shiftB.y,
      z: oldPos.z + shiftB.z,
    },
    velocity: {
      x: body.velocity.x + sepNx * 1.4,
      y: body.velocity.y + sepNy * 1.4 + 0.45,
      z: body.velocity.z + sepNz * 1.4,
    },
    quaternion: { ...body.quaternion },
    angularVelocity: {
      x: body.angularVelocity.x + (sepNz - 0.1) * 1.8,
      y: body.angularVelocity.y,
      z: body.angularVelocity.z - sepNx * 1.8,
    },
    mass: massB,
    invMass: 1 / massB,
    halfExtents: { ...res.survivorB.halfExtents },
    radius: Math.hypot(res.survivorB.halfExtents.x, res.survivorB.halfExtents.y, res.survivorB.halfExtents.z),
    invInertiaLocal: { x: 1 / Math.max(0.01, ixB), y: 1 / Math.max(0.01, iyB), z: 1 / Math.max(0.01, izB) },
    restitution: body.restitution,
    friction: body.friction,
    hp: Math.max(4, oldHp * (1 - fracA)),
    maxHp: body.maxHp,
    damageThreshold: body.damageThreshold,
    scoreValue: Math.round(body.scoreValue * 0.5),
    material: body.material,
    isStatic: false,
    isSleeping: false,
    sleepTimer: 0,
    alive: true,
    launched: true,
    hitFlashTimer: 0.06,
    damageMultiplier: body.damageMultiplier,
    lastImpactPoint: { ...contactPoint },
    lastImpactDir: { ...impactDir },
    lastImpactSpeed: effectiveSpeed,
    groundSlideDustCooldown: 0,
    cleaveCount: cleaveCount + 1,
    scorch: body.scorch ?? 0,
    damageMode: body.damageMode ?? 'kinetic',
    stressShedCooldown: 0.25,
    polyFaces: res.survivorB.polyFaces,
    pendingSurvivorPiece: res.survivorB.pieceData,
  };
  world.bodies.push(childBody);

  // Re-anchor intact structural joints to whichever split half owns that end
  for (let k = 0; k < world.joints.length; k++) {
    const jt = world.joints[k];
    if (jt.broken) continue;
    if (jt.aIndex === bodyIndex) {
      const dA =
        (jt.anchorA.x - res.survivorA.centroidOffset.x) ** 2 +
        (jt.anchorA.y - res.survivorA.centroidOffset.y) ** 2 +
        (jt.anchorA.z - res.survivorA.centroidOffset.z) ** 2;
      const dB =
        (jt.anchorA.x - res.survivorB.centroidOffset.x) ** 2 +
        (jt.anchorA.y - res.survivorB.centroidOffset.y) ** 2 +
        (jt.anchorA.z - res.survivorB.centroidOffset.z) ** 2;
      if (dB < dA) {
        jt.aIndex = childIndex;
        jt.aId = childId;
        jt.anchorA.x -= res.survivorB.centroidOffset.x;
        jt.anchorA.y -= res.survivorB.centroidOffset.y;
        jt.anchorA.z -= res.survivorB.centroidOffset.z;
      } else {
        jt.anchorA.x -= res.survivorA.centroidOffset.x;
        jt.anchorA.y -= res.survivorA.centroidOffset.y;
        jt.anchorA.z -= res.survivorA.centroidOffset.z;
      }
    } else if (jt.bIndex === bodyIndex) {
      const dA =
        (jt.anchorB.x - res.survivorA.centroidOffset.x) ** 2 +
        (jt.anchorB.y - res.survivorA.centroidOffset.y) ** 2 +
        (jt.anchorB.z - res.survivorA.centroidOffset.z) ** 2;
      const dB =
        (jt.anchorB.x - res.survivorB.centroidOffset.x) ** 2 +
        (jt.anchorB.y - res.survivorB.centroidOffset.y) ** 2 +
        (jt.anchorB.z - res.survivorB.centroidOffset.z) ** 2;
      if (dB < dA) {
        jt.bIndex = childIndex;
        jt.bId = childId;
        jt.anchorB.x -= res.survivorB.centroidOffset.x;
        jt.anchorB.y -= res.survivorB.centroidOffset.y;
        jt.anchorB.z -= res.survivorB.centroidOffset.z;
      } else {
        jt.anchorB.x -= res.survivorA.centroidOffset.x;
        jt.anchorB.y -= res.survivorA.centroidOffset.y;
        jt.anchorB.z -= res.survivorA.centroidOffset.z;
      }
    }
  }

  outEvents.push({
    type: 'beam_split',
    position: { ...contactPoint },
    intensity: Math.min(1.3, damage / 30 + 0.35),
    material: body.material,
    bodyId: body.id,
    splitChildId: childId,
    cleaveSeed: seed,
    scoreDelta: Math.round(damage * 5),
    impactPoint: { ...contactPoint },
    impactDir: { ...impactDir },
    impulse: effectiveSpeed,
    damageMode: body.damageMode,
    scorch: body.scorch,
  });
  return true;
}

function tryProgressiveCleavage(
  world: PhysicsWorld,
  body: RigidBody,
  damage: number,
  contactPoint: Vec3,
  impactDir: Vec3,
  effectiveSpeed: number,
  outEvents: CollisionEvent[],
  allowBeforeSettle = false,
): boolean {
  if (!body.alive || body.kind !== 'block' || !body.material || body.hp <= body.maxHp * 0.14) {
    return false;
  }
  if (!allowBeforeSettle && world.simTime < 0.65) return false;
  const mat = body.material;
  if (mat === 'metal') return false;

  const cleaveCount = body.cleaveCount ?? 0;
  if (cleaveCount >= 2) return false;

  const maxDim = Math.max(body.halfExtents.x, body.halfExtents.y, body.halfExtents.z);
  if (mat === 'glass') {
    if (damage < 2.5 || body.hp >= body.maxHp * 0.78 || cleaveCount > 0 || maxDim < 0.72) {
      return false;
    }
  } else {
    const minTrigger = Math.min(body.maxHp * 0.22, 11.5);
    if (damage < minTrigger && !(damage >= 7.5 && body.hp < body.maxHp * 0.75)) {
      return false;
    }
  }

  const relImp = {
    x: contactPoint.x - body.position.x,
    y: contactPoint.y - body.position.y,
    z: contactPoint.z - body.position.z,
  };
  const localImp = rotateVecByQuatInv(relImp, body.quaternion);
  const localDir = rotateVecByQuatInv(impactDir, body.quaternion);
  const severity = Math.min(1, damage / Math.max(12, body.maxHp * 0.44));
  const seed =
    Math.abs(
      Math.round(
        body.position.x * 131 +
          body.position.y * 257 +
          body.position.z * 97 +
          cleaveCount * 53 +
          world.simTime * 19,
      ),
    ) + 1;

  const res = computePartialCleavage(
    body.halfExtents,
    mat,
    localImp,
    localDir,
    severity,
    seed,
    body.polyFaces,
  );
  if (!res) return false;

  const oldPos = { ...body.position };
  const bodyIndex = world.bodies.indexOf(body);

  if (res.kind === 'split' && res.survivorB) {
    return applyBeamSplitResult(
      world,
      body,
      bodyIndex,
      res,
      contactPoint,
      impactDir,
      damage,
      effectiveSpeed,
      seed,
      outEvents,
    );
  }

  // 'chip': localized corner/face Voronoi spalling while retaining sturdy sculpted survivor
  const shiftA = rotateVecByQuat(res.survivorA.centroidOffset, body.quaternion);
  body.position.x = oldPos.x + shiftA.x;
  body.position.y = oldPos.y + shiftA.y;
  body.position.z = oldPos.z + shiftA.z;
  body.halfExtents = { ...res.survivorA.halfExtents };
  body.radius = Math.hypot(body.halfExtents.x, body.halfExtents.y, body.halfExtents.z);
  const scaleM = Math.max(0.42, Math.min(0.92, res.survivorA.volumeRatio));
  body.mass = Math.max(0.25, body.mass * scaleM);
  body.invMass = 1 / body.mass;
  const wA = body.halfExtents.x * 2;
  const hA = body.halfExtents.y * 2;
  const dA = body.halfExtents.z * 2;
  body.invInertiaLocal = {
    x: 1 / Math.max(0.01, (body.mass / 12) * (hA * hA + dA * dA)),
    y: 1 / Math.max(0.01, (body.mass / 12) * (wA * wA + dA * dA)),
    z: 1 / Math.max(0.01, (body.mass / 12) * (wA * wA + hA * hA)),
  };
  body.polyFaces = res.survivorA.polyFaces;
  body.cleaveCount = cleaveCount + 1;
  body.pendingSurvivorPiece = res.survivorA.pieceData;
  body.pendingCleavePieces = res.detachedPieces;

  for (let k = 0; k < world.joints.length; k++) {
    const jt = world.joints[k];
    if (jt.broken) continue;
    if (jt.aIndex === bodyIndex) {
      jt.anchorA.x -= res.survivorA.centroidOffset.x;
      jt.anchorA.y -= res.survivorA.centroidOffset.y;
      jt.anchorA.z -= res.survivorA.centroidOffset.z;
    } else if (jt.bIndex === bodyIndex) {
      jt.anchorB.x -= res.survivorA.centroidOffset.x;
      jt.anchorB.y -= res.survivorA.centroidOffset.y;
      jt.anchorB.z -= res.survivorA.centroidOffset.z;
    }
  }

  outEvents.push({
    type: 'partial_fracture',
    position: { ...contactPoint },
    intensity: Math.min(1.15, damage / 32 + 0.25),
    material: body.material,
    bodyId: body.id,
    cleaveSeed: seed,
    scoreDelta: Math.round(damage * 4),
    impactPoint: { ...contactPoint },
    impactDir: { ...impactDir },
    impulse: effectiveSpeed,
    damageMode: body.damageMode,
    scorch: body.scorch,
  });
  return true;
}

export function propagateJointShock(
  world: PhysicsWorld,
  sourceBody: RigidBody,
  damage: number,
  outEvents: CollisionEvent[] = world.events,
): void {
  if (world.simTime < 0.65 || damage <= 6.5 || sourceBody.kind !== 'block') return;
  const sourceIdx = world.bodies.indexOf(sourceBody);
  if (sourceIdx < 0) return;

  const stressAdd = Math.min(0.55, 0.16 + (damage / Math.max(20, sourceBody.maxHp)) * 0.45);
  for (let k = 0; k < world.joints.length; k++) {
    const jt = world.joints[k];
    if (jt.broken) continue;
    if (jt.aIndex !== sourceIdx && jt.bIndex !== sourceIdx) continue;

    jt.stress += stressAdd;
    const neighborIdx = jt.aIndex === sourceIdx ? jt.bIndex : jt.aIndex;
    const neighbor = world.bodies[neighborIdx];

    if (neighbor && neighbor.alive && neighbor.kind === 'block' && !neighbor.isStatic) {
      if (neighbor.isSleeping) {
        _wakeEpoch++;
        neighbor.isSleeping = false;
        neighbor.sleepTimer = 0;
      }
      const isBrittleGlass = neighbor.material === 'glass';
      const shockDmg = isBrittleGlass ? Math.min(9.5, damage * 0.28) : Math.min(7.5, damage * 0.14);
      neighbor.hp = Math.max(isBrittleGlass ? 0 : 1, neighbor.hp - shockDmg);
      if (neighbor.hp <= 0) {
        neighbor.alive = false;
        outEvents.push({
          type: 'destroy',
          position: { ...neighbor.position },
          intensity: 0.72,
          material: neighbor.material,
          bodyId: neighbor.id,
          scoreDelta: neighbor.scoreValue,
          impactPoint: { ...sourceBody.position },
          impactDir: {
            x: neighbor.position.x - sourceBody.position.x,
            y: neighbor.position.y - sourceBody.position.y,
            z: neighbor.position.z - sourceBody.position.z,
          },
          impulse: 8,
          damageMode: sourceBody.damageMode,
          scorch: sourceBody.scorch,
        });
      }
    }

    if (jt.stress >= 1.0) {
      jt.broken = true;
      if (sourceBody.isSleeping) {
        _wakeEpoch++;
        sourceBody.isSleeping = false;
        sourceBody.sleepTimer = 0;
      }
      const pos = neighbor
        ? {
            x: (sourceBody.position.x + neighbor.position.x) * 0.5,
            y: (sourceBody.position.y + neighbor.position.y) * 0.5,
            z: (sourceBody.position.z + neighbor.position.z) * 0.5,
          }
        : { ...sourceBody.position };
      outEvents.push({
        type: 'joint_snap',
        position: pos,
        intensity: Math.min(1.0, 0.52 + stressAdd),
        material: jt.material,
        bodyId: neighbor?.id ?? sourceBody.id,
        scoreDelta: 0,
      });
    }
  }
}

function applyImpactDamage(
  world: PhysicsWorld,
  body: RigidBody,
  impactSpeed: number,
  contactPoint: Vec3,
  other: RigidBody | null,
  contactNormal?: Vec3,
): void {
  if (!body.alive || body.kind === 'bird') return;
  if (world.simTime < 0.65 && (!other || other.kind !== 'bird')) {
    // Ignore initial settling impulses before any bird impact
    return;
  }

  const mult = other ? other.damageMultiplier : 0.85;
  const massFactor = other ? Math.min(2.8, Math.max(0.45, other.mass / Math.max(0.5, body.mass))) : 0.9;
  // Heavy falling masonry/timber/metal crushing bonus for realistic domino collapses
  let crushBonus = 1.0;
  if (other && other.kind === 'block' && other.mass > 2.2) {
    const downSpeed = Math.max(0, -(other.velocity.y - body.velocity.y));
    if (downSpeed > 1.6) {
      crushBonus = 1.0 + Math.min(1.45, (other.mass / Math.max(0.65, body.mass)) * 0.42);
    }
  }
  const effectiveSpeed = impactSpeed * mult * Math.sqrt(massFactor) * crushBonus;
  const effectiveThreshold = crushBonus > 1.35 ? body.damageThreshold * 0.82 : body.damageThreshold;

  if (effectiveSpeed <= effectiveThreshold) {
    if (body.material === 'metal' && impactSpeed > 5.0 && other?.kind === 'bird') {
      world.events.push({
        type: 'impact',
        position: { ...contactPoint },
        intensity: Math.min(0.85, impactSpeed / 20),
        material: 'metal',
        bodyId: body.id,
        scoreDelta: 0,
        impactPoint: { ...contactPoint },
        impactDir: contactNormal
          ? { x: -contactNormal.x, y: -contactNormal.y, z: -contactNormal.z }
          : { x: 1, y: 0, z: 0 },
      });
    }
    return;
  }

  // Compute incoming impact direction vector for directional fracture & crack placement
  let dirX = body.position.x - contactPoint.x;
  let dirY = body.position.y - contactPoint.y;
  let dirZ = body.position.z - contactPoint.z;
  if (other) {
    const dvx = other.velocity.x - body.velocity.x;
    const dvy = other.velocity.y - body.velocity.y;
    const dvz = other.velocity.z - body.velocity.z;
    const dvLen = Math.hypot(dvx, dvy, dvz);
    if (dvLen > 0.5) {
      dirX = dvx / dvLen;
      dirY = dvy / dvLen;
      dirZ = dvz / dvLen;
    }
  } else if (contactNormal) {
    dirX = -contactNormal.x;
    dirY = -contactNormal.y;
    dirZ = -contactNormal.z;
  }
  const dirLen = Math.hypot(dirX, dirY, dirZ) || 1;
  const impactDir = { x: dirX / dirLen, y: dirY / dirLen, z: dirZ / dirLen };

  body.lastImpactPoint = { ...contactPoint };
  body.lastImpactDir = impactDir;
  body.lastImpactSpeed = effectiveSpeed;

  const damage = (effectiveSpeed - effectiveThreshold) * 6.8;
  body.hp -= damage;
  body.hitFlashTimer = 0.06;

  propagateJointShock(world, body, damage, world.events);

  if (body.hp <= 0) {
    body.alive = false;
    world.events.push({
      type: body.kind === 'pig' ? 'pig_pop' : 'destroy',
      position: { ...body.position },
      intensity: Math.min(1.5, damage / 35 + 0.4),
      material: body.kind === 'pig' ? 'pig' : body.material,
      bodyId: body.id,
      scoreDelta: body.scoreValue,
      impactPoint: { ...contactPoint },
      impactDir,
      impulse: effectiveSpeed,
      damageMode: body.damageMode,
      scorch: body.scorch,
    });
  } else if (
    tryProgressiveMetalDent(world, body, damage, contactPoint, impactDir, effectiveSpeed, world.events) ||
    tryProgressiveCleavage(world, body, damage, contactPoint, impactDir, effectiveSpeed, world.events)
  ) {
    // Progressive partial fracture / beam split / metal dent emitted
  } else if (damage > 3.5) {
    world.events.push({
      type: 'impact',
      position: { ...contactPoint },
      intensity: Math.min(1.0, damage / 40),
      material: body.kind === 'pig' ? 'pig' : body.material,
      bodyId: body.id,
      scoreDelta: Math.round(damage * 4),
      impactPoint: { ...contactPoint },
      impactDir,
      impulse: effectiveSpeed,
      damageMode: body.damageMode,
      scorch: body.scorch,
    });
  }
}

// --- Contact Manifold Solver ---

interface ContactPoint {
  point: Vec3;
  normal: Vec3; // points from A -> B
  penetration: number;
}

function solveContactPoint(
  world: PhysicsWorld,
  a: RigidBody,
  b: RigidBody | null,
  cp: ContactPoint,
  reportDamage: boolean,
  contactCount = 1,
): void {
  const n = cp.normal;
  let aStatic = a.isStatic || a.isSleeping;
  let bStatic = !b || b.isStatic || b.isSleeping;
  let invMassA = aStatic ? 0 : a.invMass;
  let invMassB = bStatic ? 0 : b!.invMass;
  let totalInvMass = invMassA + invMassB;
  if (totalInvMass <= 0) return;

  // Positional correction divided across manifold contacts to avoid over-correction
  const slop = 0.003;
  const percent = 0.45 / Math.max(1, contactCount);
  const corrMag = (Math.max(cp.penetration - slop, 0) / totalInvMass) * percent;
  if (corrMag > 0) {
    if (!aStatic) {
      a.position.x -= n.x * corrMag * invMassA;
      a.position.y -= n.y * corrMag * invMassA;
      a.position.z -= n.z * corrMag * invMassA;
    }
    if (b && !bStatic) {
      b.position.x += n.x * corrMag * invMassB;
      b.position.y += n.y * corrMag * invMassB;
      b.position.z += n.z * corrMag * invMassB;
    }
  }

  _scRA.x = cp.point.x - a.position.x;
  _scRA.y = cp.point.y - a.position.y;
  _scRA.z = cp.point.z - a.position.z;
  if (b) {
    _scRB.x = cp.point.x - b.position.x;
    _scRB.y = cp.point.y - b.position.y;
    _scRB.z = cp.point.z - b.position.z;
  } else {
    _scRB.x = 0;
    _scRB.y = 0;
    _scRB.z = 0;
  }

  if (aStatic) {
    _scVelA.x = 0;
    _scVelA.y = 0;
    _scVelA.z = 0;
  } else {
    v3CrossInto(a.angularVelocity, _scRA, _scWxr);
    _scVelA.x = a.velocity.x + _scWxr.x;
    _scVelA.y = a.velocity.y + _scWxr.y;
    _scVelA.z = a.velocity.z + _scWxr.z;
  }

  if (b && !bStatic) {
    v3CrossInto(b.angularVelocity, _scRB, _scWxr);
    _scVelB.x = b.velocity.x + _scWxr.x;
    _scVelB.y = b.velocity.y + _scWxr.y;
    _scVelB.z = b.velocity.z + _scWxr.z;
  } else {
    _scVelB.x = 0;
    _scVelB.y = 0;
    _scVelB.z = 0;
  }

  _scRv.x = _scVelB.x - _scVelA.x;
  _scRv.y = _scVelB.y - _scVelA.y;
  _scRv.z = _scVelB.z - _scVelA.z;

  const velAlongNormal = _scRv.x * n.x + _scRv.y * n.y + _scRv.z * n.z;
  if (velAlongNormal > 0) return; // separating

  const impactSpeed = -velAlongNormal;
  if (impactSpeed > 1.15) {
    if (a.isSleeping || (b && b.isSleeping)) {
      _wakeEpoch++;
      wakeAllNearby(world, cp.point, 5.4);
    }
    a.isSleeping = false;
    a.sleepTimer = 0;
    if (b) {
      b.isSleeping = false;
      b.sleepTimer = 0;
    }
    aStatic = a.isStatic;
    bStatic = !b || b.isStatic;
    invMassA = aStatic ? 0 : a.invMass;
    invMassB = bStatic ? 0 : b!.invMass;
    totalInvMass = invMassA + invMassB;
    if (totalInvMass <= 0) return;
  }

  // True Kinetic Penetration / Momentum Carry-Through:
  // A fast bird delivering a lethal blow smashes cleanly THROUGH the target instead of bouncing backward!
  if (reportDamage && b && ((a.kind === 'bird' && b.kind === 'block') || (b.kind === 'bird' && a.kind === 'block'))) {
    const bird = a.kind === 'bird' ? a : b;
    const block = a.kind === 'block' ? a : b;
    const bSpeed = v3Len(bird.velocity);
    if (bSpeed > 6.5 && block.alive) {
      const massF = Math.min(2.8, Math.max(0.45, bird.mass / Math.max(0.5, block.mass)));
      const effSpd = Math.max(impactSpeed, bSpeed * 0.78) * bird.damageMultiplier * Math.sqrt(massF);
      if (effSpd > block.damageThreshold) {
        const predictedDmg = (effSpd - block.damageThreshold) * 6.8;
        if (block.hp - predictedDmg <= 0) {
          // Impart forward velocity to shattered Voronoi fragments along bird trajectory
          block.velocity.x = bird.velocity.x * 0.52;
          block.velocity.y = bird.velocity.y * 0.42 + 1.4;
          block.velocity.z = bird.velocity.z * 0.52;
          _scNegN.x = -n.x;
          _scNegN.y = -n.y;
          _scNegN.z = -n.z;
          applyImpactDamage(
            world,
            block,
            Math.max(impactSpeed, bSpeed * 0.78),
            cp.point,
            bird,
            a === bird ? _scNegN : n,
          );
          wakeAllNearby(world, cp.point, 6.8);
          // Realistic material momentum retention on smash-through
          const retain =
            block.material === 'glass'
              ? 0.88
              : block.material === 'wood'
                ? 0.7
                : block.material === 'metal'
                  ? 0.18
                  : 0.46;
          bird.velocity.x *= retain;
          bird.velocity.y *= retain;
          bird.velocity.z *= retain;
          return;
        }
      }
    }
  }

  const e =
    impactSpeed < 1.5
      ? 0
      : b
        ? Math.min(a.restitution, b.restitution)
        : a.restitution;

  let angTermA = 0;
  if (!aStatic) {
    v3CrossInto(_scRA, n, _scRAxN);
    applyWorldInvInertiaInto(a, _scRAxN, _scInvIA);
    v3CrossInto(_scInvIA, _scRA, _scCrossTmp);
    angTermA = v3Dot(_scCrossTmp, n);
  }

  let angTermB = 0;
  if (b && !bStatic) {
    v3CrossInto(_scRB, n, _scRBxN);
    applyWorldInvInertiaInto(b, _scRBxN, _scInvIB);
    v3CrossInto(_scInvIB, _scRB, _scCrossTmp);
    angTermB = v3Dot(_scCrossTmp, n);
  }

  const denom = totalInvMass + angTermA + angTermB;
  if (denom <= 1e-8) return;

  const j = (-(1 + e) * velAlongNormal) / denom;
  _scImpulse.x = n.x * j;
  _scImpulse.y = n.y * j;
  _scImpulse.z = n.z * j;

  if (!aStatic) {
    a.velocity.x -= _scImpulse.x * invMassA;
    a.velocity.y -= _scImpulse.y * invMassA;
    a.velocity.z -= _scImpulse.z * invMassA;
    v3CrossInto(_scRA, _scImpulse, _scTorque);
    applyWorldInvInertiaInto(a, _scTorque, _scDAng);
    a.angularVelocity.x -= _scDAng.x;
    a.angularVelocity.y -= _scDAng.y;
    a.angularVelocity.z -= _scDAng.z;
  }

  if (b && !bStatic) {
    b.velocity.x += _scImpulse.x * invMassB;
    b.velocity.y += _scImpulse.y * invMassB;
    b.velocity.z += _scImpulse.z * invMassB;
    v3CrossInto(_scRB, _scImpulse, _scTorque);
    applyWorldInvInertiaInto(b, _scTorque, _scDAng);
    b.angularVelocity.x += _scDAng.x;
    b.angularVelocity.y += _scDAng.y;
    b.angularVelocity.z += _scDAng.z;
  }

  // Friction impulse
  _scTangent.x = _scRv.x - n.x * velAlongNormal;
  _scTangent.y = _scRv.y - n.y * velAlongNormal;
  _scTangent.z = _scRv.z - n.z * velAlongNormal;
  const tLen = v3Len(_scTangent);
  if (tLen > 1e-5) {
    _scTangent.x /= tLen;
    _scTangent.y /= tLen;
    _scTangent.z /= tLen;

    let tAngA = 0;
    if (!aStatic) {
      v3CrossInto(_scRA, _scTangent, _scRAxN);
      applyWorldInvInertiaInto(a, _scRAxN, _scInvIA);
      v3CrossInto(_scInvIA, _scRA, _scCrossTmp);
      tAngA = v3Dot(_scCrossTmp, _scTangent);
    }
    let tAngB = 0;
    if (b && !bStatic) {
      v3CrossInto(_scRB, _scTangent, _scRBxN);
      applyWorldInvInertiaInto(b, _scRBxN, _scInvIB);
      v3CrossInto(_scInvIB, _scRB, _scCrossTmp);
      tAngB = v3Dot(_scCrossTmp, _scTangent);
    }
    const jtRaw = -v3Dot(_scRv, _scTangent) / (totalInvMass + tAngA + tAngB);
    const mu = b ? Math.sqrt(a.friction * b.friction) : a.friction;
    const jt = Math.max(-j * mu, Math.min(j * mu, jtRaw));

    _scFImp.x = _scTangent.x * jt;
    _scFImp.y = _scTangent.y * jt;
    _scFImp.z = _scTangent.z * jt;
    if (!aStatic) {
      a.velocity.x -= _scFImp.x * invMassA;
      a.velocity.y -= _scFImp.y * invMassA;
      a.velocity.z -= _scFImp.z * invMassA;
      v3CrossInto(_scRA, _scFImp, _scTorque);
      applyWorldInvInertiaInto(a, _scTorque, _scDAng);
      a.angularVelocity.x -= _scDAng.x;
      a.angularVelocity.y -= _scDAng.y;
      a.angularVelocity.z -= _scDAng.z;
    }

    if (b && !bStatic) {
      b.velocity.x += _scFImp.x * invMassB;
      b.velocity.y += _scFImp.y * invMassB;
      b.velocity.z += _scFImp.z * invMassB;
      v3CrossInto(_scRB, _scFImp, _scTorque);
      applyWorldInvInertiaInto(b, _scTorque, _scDAng);
      b.angularVelocity.x += _scDAng.x;
      b.angularVelocity.y += _scDAng.y;
      b.angularVelocity.z += _scDAng.z;
    }
  }

  if (reportDamage) {
    applyImpactDamage(world, a, impactSpeed, cp.point, b, n);
    if (b) {
      _scNegN.x = -n.x;
      _scNegN.y = -n.y;
      _scNegN.z = -n.z;
      applyImpactDamage(world, b, impactSpeed, cp.point, a, _scNegN);
    } else {
      // Ground slam or sliding dust puff at contact point
      const horizSlideSpeed = Math.hypot(_scRv.x - n.x * velAlongNormal, _scRv.z - n.z * velAlongNormal);
      if (impactSpeed > 4.5 && a.kind === 'bird') {
        world.events.push({
          type: 'impact',
          position: { ...cp.point },
          intensity: Math.min(1, impactSpeed / 22),
          material: 'ground',
          bodyId: a.id,
          scoreDelta: 0,
          isGroundContact: true,
        });
      } else if (
        world.simTime > 0.65 &&
        a.kind === 'block' &&
        (impactSpeed > 3.4 || (a.groundSlideDustCooldown <= 0 && (impactSpeed > 2.2 || horizSlideSpeed > 1.8)))
      ) {
        a.groundSlideDustCooldown = 0.16;
        world.events.push({
          type: 'impact',
          position: { ...cp.point },
          intensity: Math.min(1, Math.max(impactSpeed, horizSlideSpeed) / 12),
          material: a.material ?? 'ground',
          bodyId: a.id,
          scoreDelta: 0,
          isGroundContact: true,
        });
      }
    }
  }
}

// --- Collision Detection Primitives ---

function collideSphereGround(
  world: PhysicsWorld,
  body: RigidBody,
  reportDamage: boolean,
): void {
  const floor = sampleWorldFloor(world, body.position.x, body.position.z);
  const clearY = body.position.y - floor.height;
  const perpDist = clearY * floor.ny;
  if (perpDist < body.radius) {
    const cp = _groundContacts[0];
    cp.point.x = body.position.x - floor.nx * body.radius * 0.85;
    cp.point.y = floor.height;
    cp.point.z = body.position.z - floor.nz * body.radius * 0.85;
    cp.normal.x = -floor.nx;
    cp.normal.y = -floor.ny;
    cp.normal.z = -floor.nz;
    cp.penetration = body.radius - perpDist;
    solveContactPoint(world, body, null, cp, reportDamage);
  }
}

function collideBoxGround(
  world: PhysicsWorld,
  body: RigidBody,
  reportDamage: boolean,
): void {
  const centerFloor = sampleWorldFloor(world, body.position.x, body.position.z);
  const padY = world.terrainFloorFn ? 0.9 : 0.02;
  if (body.position.y - body.radius > centerFloor.height + padY) return;

  const axes = getBoxAxes(body.quaternion);
  const hx = body.halfExtents.x;
  const hy = body.halfExtents.y;
  const hz = body.halfExtents.z;

  let contactCount = 0;
  for (let sx = -1; sx <= 1; sx += 2) {
    for (let sy = -1; sy <= 1; sy += 2) {
      for (let sz = -1; sz <= 1; sz += 2) {
        const px =
          body.position.x +
          axes[0].x * sx * hx +
          axes[1].x * sy * hy +
          axes[2].x * sz * hz;
        const py =
          body.position.y +
          axes[0].y * sx * hx +
          axes[1].y * sy * hy +
          axes[2].y * sz * hz;
        const pz =
          body.position.z +
          axes[0].z * sx * hx +
          axes[1].z * sy * hy +
          axes[2].z * sz * hz;

        const floor = sampleWorldFloor(world, px, pz);
        if (py < floor.height) {
          const cp = _groundContacts[contactCount];
          cp.point.x = px;
          cp.point.y = floor.height;
          cp.point.z = pz;
          cp.normal.x = -floor.nx;
          cp.normal.y = -floor.ny;
          cp.normal.z = -floor.nz;
          cp.penetration = (floor.height - py) * floor.ny;
          contactCount++;
        }
      }
    }
  }

  const rev = (world.simTime * 1000 | 0) % 2 === 1;
  for (let k = 0; k < contactCount; k++) {
    const i = rev ? contactCount - 1 - k : k;
    solveContactPoint(world, body, null, _groundContacts[i], reportDamage && k === 0, contactCount);
  }
}

function collideSphereSphere(
  world: PhysicsWorld,
  a: RigidBody,
  b: RigidBody,
  reportDamage: boolean,
): void {
  const dx = b.position.x - a.position.x;
  const dy = b.position.y - a.position.y;
  const dz = b.position.z - a.position.z;
  const rSum = a.radius + b.radius;
  const distSq = dx * dx + dy * dy + dz * dz;
  if (distSq >= rSum * rSum) return;

  const dist = Math.sqrt(distSq);
  let nx = 0;
  let ny = 1;
  let nz = 0;
  if (dist > 1e-6) {
    const inv = 1 / dist;
    nx = dx * inv;
    ny = dy * inv;
    nz = dz * inv;
  }
  const penetration = rSum - dist;
  const off = a.radius - penetration * 0.5;
  _singleCp.normal.x = nx;
  _singleCp.normal.y = ny;
  _singleCp.normal.z = nz;
  _singleCp.point.x = a.position.x + nx * off;
  _singleCp.point.y = a.position.y + ny * off;
  _singleCp.point.z = a.position.z + nz * off;
  _singleCp.penetration = penetration;

  solveContactPoint(world, a, b, _singleCp, reportDamage);
}

function collideSphereBox(
  world: PhysicsWorld,
  sphere: RigidBody,
  box: RigidBody,
  reportDamage: boolean,
): void {
  _scRel.x = sphere.position.x - box.position.x;
  _scRel.y = sphere.position.y - box.position.y;
  _scRel.z = sphere.position.z - box.position.z;
  rotateVecByQuatInvInto(_scRel.x, _scRel.y, _scRel.z, box.quaternion, _scLocalCenter);
  const hx = box.halfExtents.x;
  const hy = box.halfExtents.y;
  const hz = box.halfExtents.z;

  const cx = Math.max(-hx, Math.min(hx, _scLocalCenter.x));
  const cy = Math.max(-hy, Math.min(hy, _scLocalCenter.y));
  const cz = Math.max(-hz, Math.min(hz, _scLocalCenter.z));

  const diffX = _scLocalCenter.x - cx;
  const diffY = _scLocalCenter.y - cy;
  const diffZ = _scLocalCenter.z - cz;
  const distSq = diffX * diffX + diffY * diffY + diffZ * diffZ;
  if (distSq >= sphere.radius * sphere.radius) return;

  let penetration: number;
  _scLocalClosest.x = cx;
  _scLocalClosest.y = cy;
  _scLocalClosest.z = cz;

  if (distSq > 1e-8) {
    const invDist = 1 / Math.sqrt(distSq);
    _scLocalNormal.x = -diffX * invDist;
    _scLocalNormal.y = -diffY * invDist;
    _scLocalNormal.z = -diffZ * invDist;
    penetration = sphere.radius - distSq * invDist;
  } else {
    const dx = hx - Math.abs(_scLocalCenter.x);
    const dy = hy - Math.abs(_scLocalCenter.y);
    const dz = hz - Math.abs(_scLocalCenter.z);
    if (dx < dy && dx < dz) {
      const sign = _scLocalCenter.x >= 0 ? 1 : -1;
      _scLocalNormal.x = -sign;
      _scLocalNormal.y = 0;
      _scLocalNormal.z = 0;
      _scLocalClosest.x = sign * hx;
      penetration = dx + sphere.radius;
    } else if (dy < dz) {
      const sign = _scLocalCenter.y >= 0 ? 1 : -1;
      _scLocalNormal.x = 0;
      _scLocalNormal.y = -sign;
      _scLocalNormal.z = 0;
      _scLocalClosest.y = sign * hy;
      penetration = dy + sphere.radius;
    } else {
      const sign = _scLocalCenter.z >= 0 ? 1 : -1;
      _scLocalNormal.x = 0;
      _scLocalNormal.y = 0;
      _scLocalNormal.z = -sign;
      _scLocalClosest.z = sign * hz;
      penetration = dz + sphere.radius;
    }
  }

  rotateVecByQuatInto(_scLocalNormal.x, _scLocalNormal.y, _scLocalNormal.z, box.quaternion, _scWorldNormal);
  rotateVecByQuatInto(_scLocalClosest.x, _scLocalClosest.y, _scLocalClosest.z, box.quaternion, _scWorldClosest);
  _singleCp.point.x = box.position.x + _scWorldClosest.x;
  _singleCp.point.y = box.position.y + _scWorldClosest.y;
  _singleCp.point.z = box.position.z + _scWorldClosest.z;
  _singleCp.normal.x = _scWorldNormal.x;
  _singleCp.normal.y = _scWorldNormal.y;
  _singleCp.normal.z = _scWorldNormal.z;
  _singleCp.penetration = penetration;

  solveContactPoint(world, sphere, box, _singleCp, reportDamage);
}

// --- SAT + Face-Clipped OBB-OBB Collision ---

function fillFaceVertices(
  center: Vec3,
  axes: [Vec3, Vec3, Vec3],
  hx: number,
  hy: number,
  hz: number,
  faceAxisIdx: number,
  faceSign: number,
  outPoly: Vec3[],
): number {
  const uIdx = (faceAxisIdx + 1) % 3;
  const vIdx = (faceAxisIdx + 2) % 3;
  const nAxis = axes[faceAxisIdx];
  const uAxis = axes[uIdx];
  const vAxis = axes[vIdx];
  const extFace = faceAxisIdx === 0 ? hx : faceAxisIdx === 1 ? hy : hz;
  const eu = uIdx === 0 ? hx : uIdx === 1 ? hy : hz;
  const ev = vIdx === 0 ? hx : vIdx === 1 ? hy : hz;

  const fcx = center.x + nAxis.x * extFace * faceSign;
  const fcy = center.y + nAxis.y * extFace * faceSign;
  const fcz = center.z + nAxis.z * extFace * faceSign;

  const ux = uAxis.x * eu, uy = uAxis.y * eu, uz = uAxis.z * eu;
  const vx = vAxis.x * ev, vy = vAxis.y * ev, vz = vAxis.z * ev;

  outPoly[0].x = fcx - ux - vx; outPoly[0].y = fcy - uy - vy; outPoly[0].z = fcz - uz - vz;
  outPoly[1].x = fcx + ux - vx; outPoly[1].y = fcy + uy - vy; outPoly[1].z = fcz + uz - vz;
  outPoly[2].x = fcx + ux + vx; outPoly[2].y = fcy + uy + vy; outPoly[2].z = fcz + uz + vz;
  outPoly[3].x = fcx - ux + vx; outPoly[3].y = fcy - uy + vy; outPoly[3].z = fcz - uz + vz;
  return 4;
}

function clipPolyAgainstPlaneBuf(
  polyIn: Vec3[],
  inLen: number,
  planePoint: Vec3,
  planeNormal: Vec3,
  polyOut: Vec3[],
): number {
  if (inLen === 0) return 0;
  let outLen = 0;
  for (let i = 0; i < inLen; i++) {
    const cur = polyIn[i];
    const prev = polyIn[i === 0 ? inLen - 1 : i - 1];
    const dCur =
      (cur.x - planePoint.x) * planeNormal.x +
      (cur.y - planePoint.y) * planeNormal.y +
      (cur.z - planePoint.z) * planeNormal.z;
    const dPrev =
      (prev.x - planePoint.x) * planeNormal.x +
      (prev.y - planePoint.y) * planeNormal.y +
      (prev.z - planePoint.z) * planeNormal.z;

    const curIn = dCur <= 1e-4;
    const prevIn = dPrev <= 1e-4;

    if (curIn !== prevIn && outLen < polyOut.length) {
      const denom = dPrev - dCur;
      const t = Math.abs(denom) > 1e-8 ? dPrev / denom : 0.5;
      const dst = polyOut[outLen++];
      dst.x = prev.x + (cur.x - prev.x) * t;
      dst.y = prev.y + (cur.y - prev.y) * t;
      dst.z = prev.z + (cur.z - prev.z) * t;
    }
    if (curIn && outLen < polyOut.length) {
      const dst = polyOut[outLen++];
      dst.x = cur.x;
      dst.y = cur.y;
      dst.z = cur.z;
    }
  }
  return outLen;
}

function collideBoxBox(
  world: PhysicsWorld,
  a: RigidBody,
  b: RigidBody,
  reportDamage: boolean,
): void {
  const dx = b.position.x - a.position.x;
  const dy = b.position.y - a.position.y;
  const dz = b.position.z - a.position.z;
  const maxR = a.radius + b.radius;
  if (dx * dx + dy * dy + dz * dz > maxR * maxR) return;

  fillBoxAxes(a.quaternion, _axesA);
  fillBoxAxes(b.quaternion, _axesB);
  const extAx = a.halfExtents.x, extAy = a.halfExtents.y, extAz = a.halfExtents.z;
  const extBx = b.halfExtents.x, extBy = b.halfExtents.y, extBz = b.halfExtents.z;

  for (let i = 0; i < 3; i++) {
    const ax = _axesA[i];
    const base = i * 3;
    for (let j = 0; j < 3; j++) {
      const bx = _axesB[j];
      const dot = ax.x * bx.x + ax.y * bx.y + ax.z * bx.z;
      _matR[base + j] = dot;
      _matAbsR[base + j] = Math.abs(dot) + 1e-6;
    }
  }

  let minPen = Infinity;
  let bestAxisIndex = -1;
  _scBestAxis.x = 0;
  _scBestAxis.y = 1;
  _scBestAxis.z = 0;

  // Test 3 axes of A
  for (let i = 0; i < 3; i++) {
    const ax = _axesA[i];
    const ra = i === 0 ? extAx : i === 1 ? extAy : extAz;
    const base = i * 3;
    const rb = extBx * _matAbsR[base] + extBy * _matAbsR[base + 1] + extBz * _matAbsR[base + 2];
    const dist = dx * ax.x + dy * ax.y + dz * ax.z;
    const pen = ra + rb - Math.abs(dist);
    if (pen <= 0) return;
    if (pen < minPen) {
      minPen = pen;
      bestAxisIndex = i;
      const sign = dist >= 0 ? 1 : -1;
      _scBestAxis.x = ax.x * sign;
      _scBestAxis.y = ax.y * sign;
      _scBestAxis.z = ax.z * sign;
    }
  }

  // Test 3 axes of B
  for (let j = 0; j < 3; j++) {
    const bx = _axesB[j];
    const ra = extAx * _matAbsR[j] + extAy * _matAbsR[3 + j] + extAz * _matAbsR[6 + j];
    const rb = j === 0 ? extBx : j === 1 ? extBy : extBz;
    const dist = dx * bx.x + dy * bx.y + dz * bx.z;
    const pen = ra + rb - Math.abs(dist);
    if (pen <= 0) return;
    if (pen < minPen - 1e-4) {
      minPen = pen;
      bestAxisIndex = 3 + j;
      const sign = dist >= 0 ? 1 : -1;
      _scBestAxis.x = bx.x * sign;
      _scBestAxis.y = bx.y * sign;
      _scBestAxis.z = bx.z * sign;
    }
  }

  // Test 9 cross-product edge axes
  for (let i = 0; i < 3; i++) {
    const ax = _axesA[i];
    for (let j = 0; j < 3; j++) {
      const bx = _axesB[j];
      const cx = ax.y * bx.z - ax.z * bx.y;
      const cy = ax.z * bx.x - ax.x * bx.z;
      const cz = ax.x * bx.y - ax.y * bx.x;
      const lenSq = cx * cx + cy * cy + cz * cz;
      if (lenSq < 1e-5) continue;
      const invLen = 1 / Math.sqrt(lenSq);
      const axisX = cx * invLen;
      const axisY = cy * invLen;
      const axisZ = cz * invLen;

      const ra =
        extAx * Math.abs(_axesA[0].x * axisX + _axesA[0].y * axisY + _axesA[0].z * axisZ) +
        extAy * Math.abs(_axesA[1].x * axisX + _axesA[1].y * axisY + _axesA[1].z * axisZ) +
        extAz * Math.abs(_axesA[2].x * axisX + _axesA[2].y * axisY + _axesA[2].z * axisZ);
      const rb =
        extBx * Math.abs(_axesB[0].x * axisX + _axesB[0].y * axisY + _axesB[0].z * axisZ) +
        extBy * Math.abs(_axesB[1].x * axisX + _axesB[1].y * axisY + _axesB[1].z * axisZ) +
        extBz * Math.abs(_axesB[2].x * axisX + _axesB[2].y * axisY + _axesB[2].z * axisZ);

      const dist = dx * axisX + dy * axisY + dz * axisZ;
      const pen = ra + rb - Math.abs(dist);
      if (pen <= 0) return;
      if (pen * 1.05 < minPen) {
        minPen = pen;
        bestAxisIndex = 6 + i * 3 + j;
        const sign = dist >= 0 ? 1 : -1;
        _scBestAxis.x = axisX * sign;
        _scBestAxis.y = axisY * sign;
        _scBestAxis.z = axisZ * sign;
      }
    }
  }

  if (bestAxisIndex < 0) return;

  let contactCount = 0;

  if (bestAxisIndex < 6) {
    const refIsA = bestAxisIndex < 3;
    const refBody = refIsA ? a : b;
    const incBody = refIsA ? b : a;
    const refAxes = refIsA ? _axesA : _axesB;
    const incAxes = refIsA ? _axesB : _axesA;
    const refHx = refIsA ? extAx : extBx;
    const refHy = refIsA ? extAy : extBy;
    const refHz = refIsA ? extAz : extBz;
    const incHx = refIsA ? extBx : extAx;
    const incHy = refIsA ? extBy : extAy;
    const incHz = refIsA ? extBz : extAz;
    const refAxisIdx = refIsA ? bestAxisIndex : bestAxisIndex - 3;
    const refExtFace = refAxisIdx === 0 ? refHx : refAxisIdx === 1 ? refHy : refHz;

    if (refIsA) {
      _scRefOutNormal.x = _scBestAxis.x;
      _scRefOutNormal.y = _scBestAxis.y;
      _scRefOutNormal.z = _scBestAxis.z;
    } else {
      _scRefOutNormal.x = -_scBestAxis.x;
      _scRefOutNormal.y = -_scBestAxis.y;
      _scRefOutNormal.z = -_scBestAxis.z;
    }
    const refSign = v3Dot(_scRefOutNormal, refAxes[refAxisIdx]) >= 0 ? 1 : -1;

    let incFaceIdx = 0;
    let incFaceSign = 1;
    let minDot = Infinity;
    for (let k = 0; k < 3; k++) {
      const d = v3Dot(incAxes[k], _scRefOutNormal);
      if (d < minDot) {
        minDot = d;
        incFaceIdx = k;
        incFaceSign = 1;
      }
      if (-d < minDot) {
        minDot = -d;
        incFaceIdx = k;
        incFaceSign = -1;
      }
    }

    let polyLen = fillFaceVertices(
      incBody.position,
      incAxes,
      incHx,
      incHy,
      incHz,
      incFaceIdx,
      incFaceSign,
      _polyBufA,
    );
    let srcPoly = _polyBufA;
    let dstPoly = _polyBufB;

    const uIdx = (refAxisIdx + 1) % 3;
    const vIdx = (refAxisIdx + 2) % 3;
    const refPlaneOx = refBody.position.x + refAxes[refAxisIdx].x * refExtFace * refSign;
    const refPlaneOy = refBody.position.y + refAxes[refAxisIdx].y * refExtFace * refSign;
    const refPlaneOz = refBody.position.z + refAxes[refAxisIdx].z * refExtFace * refSign;

    for (let sPair = 0; sPair < 2; sPair++) {
      const sideIdx = sPair === 0 ? uIdx : vIdx;
      const sideExt = sideIdx === 0 ? refHx : sideIdx === 1 ? refHy : refHz;
      for (let sideSign = -1; sideSign <= 1; sideSign += 2) {
        _scPlaneN.x = refAxes[sideIdx].x * sideSign;
        _scPlaneN.y = refAxes[sideIdx].y * sideSign;
        _scPlaneN.z = refAxes[sideIdx].z * sideSign;
        _scPlaneP.x = refBody.position.x + _scPlaneN.x * sideExt;
        _scPlaneP.y = refBody.position.y + _scPlaneN.y * sideExt;
        _scPlaneP.z = refBody.position.z + _scPlaneN.z * sideExt;
        polyLen = clipPolyAgainstPlaneBuf(srcPoly, polyLen, _scPlaneP, _scPlaneN, dstPoly);
        const tmp = srcPoly;
        srcPoly = dstPoly;
        dstPoly = tmp;
      }
    }

    for (let pi = 0; pi < polyLen && contactCount < _boxContacts.length; pi++) {
      const pt = srcPoly[pi];
      const sep =
        (pt.x - refPlaneOx) * _scRefOutNormal.x +
        (pt.y - refPlaneOy) * _scRefOutNormal.y +
        (pt.z - refPlaneOz) * _scRefOutNormal.z;
      if (sep <= 0.015) {
        const cp = _boxContacts[contactCount++];
        cp.point.x = pt.x;
        cp.point.y = pt.y;
        cp.point.z = pt.z;
        cp.normal.x = _scBestAxis.x;
        cp.normal.y = _scBestAxis.y;
        cp.normal.z = _scBestAxis.z;
        cp.penetration = Math.max(0.001, -sep);
      }
    }
  }

  if (contactCount === 0) {
    const pAx = a.position.x + _scBestAxis.x * Math.min(a.radius, minPen * 0.5 + extAx * 0.5);
    const pAy = a.position.y + _scBestAxis.y * Math.min(a.radius, minPen * 0.5 + extAy * 0.5);
    const pAz = a.position.z + _scBestAxis.z * Math.min(a.radius, minPen * 0.5 + extAz * 0.5);
    const pBx = b.position.x - _scBestAxis.x * Math.min(b.radius, minPen * 0.5 + extBx * 0.5);
    const pBy = b.position.y - _scBestAxis.y * Math.min(b.radius, minPen * 0.5 + extBy * 0.5);
    const pBz = b.position.z - _scBestAxis.z * Math.min(b.radius, minPen * 0.5 + extBz * 0.5);
    const cp = _boxContacts[0];
    cp.point.x = (pAx + pBx) * 0.5;
    cp.point.y = (pAy + pBy) * 0.5;
    cp.point.z = (pAz + pBz) * 0.5;
    cp.normal.x = _scBestAxis.x;
    cp.normal.y = _scBestAxis.y;
    cp.normal.z = _scBestAxis.z;
    cp.penetration = minPen;
    contactCount = 1;
  }

  const rev = ((world.simTime * 1000) | 0) % 2 === 1;
  for (let k = 0; k < contactCount; k++) {
    const i = rev ? contactCount - 1 - k : k;
    solveContactPoint(world, a, b, _boxContacts[i], reportDamage && k === 0, contactCount);
  }
}

// --- Physics Step ---

export function stepPhysicsWorld(world: PhysicsWorld, rawDt: number): CollisionEvent[] {
  const dt = Math.min(Math.max(rawDt, 0), 0.05);
  if (dt <= 0) return [];

  world.events.length = 0;
  const substeps = 4;
  const subDt = dt / substeps;

  for (let step = 0; step < substeps; step++) {
    world.simTime += subDt;

    // 1. Integrate forces & velocities
    for (const b of world.bodies) {
      if (!b.alive || b.isStatic || !b.launched) continue;
      if (b.hitFlashTimer > 0) {
        b.hitFlashTimer = Math.max(0, b.hitFlashTimer - subDt);
      }
      if (b.groundSlideDustCooldown > 0) {
        b.groundSlideDustCooldown = Math.max(0, b.groundSlideDustCooldown - subDt);
      }

      if (b.isSleeping) continue;

      b.velocity.y += world.gravity * subDt;

      // Mild air damping + realistic pivot/rolling damping when resting on ground
      const linDamp = Math.pow(0.992, subDt * 60);
      const angDamp = Math.pow(0.972, subDt * 60);
      b.velocity.x *= linDamp;
      b.velocity.y *= linDamp;
      b.velocity.z *= linDamp;
      b.angularVelocity.x *= angDamp;
      b.angularVelocity.y *= angDamp;
      b.angularVelocity.z *= angDamp;

      let groundY = 0;
      if (world.terrainFloorFn && b.position.y - b.radius < 2.6) {
        groundY = sampleWorldFloor(world, b.position.x, b.position.z).height;
      }
      const onGroundRest =
        b.shape === 'sphere'
          ? b.position.y <= groundY + b.radius + 0.035 && Math.abs(b.velocity.y) < 0.8
          : b.position.y - b.radius <= groundY + 0.035 && Math.abs(b.velocity.y) < 0.6;
      if (onGroundRest) {
        // Point-contact ground friction has zero lever arm around Y; apply torsional pivot friction
        const pivotDamp = Math.pow(0.84, subDt * 60);
        b.angularVelocity.y *= pivotDamp;
        if (b.kind === 'bird' && (b.birdType === 'specter' || b.birdType === 'zeus')) {
          if (v3LenSq(b.velocity) < 3.5) {
            const heroRollDamp = Math.pow(0.80, subDt * 60);
            b.angularVelocity.x *= heroRollDamp;
            b.angularVelocity.z *= heroRollDamp;
            const qx = b.quaternion.x;
            const qy = b.quaternion.y;
            const qz = b.quaternion.z;
            const qw = b.quaternion.w;
            const upX = 2 * (qx * qy - qw * qz);
            const upY = 1 - 2 * (qx * qx + qz * qz);
            const upZ = 2 * (qy * qz + qw * qx);
            if (upY < 0.996) {
              let ax = -upZ;
              let az = upX;
              let aLen = Math.hypot(ax, az);
              if (aLen < 1e-4) {
                ax = 1;
                az = 0;
                aLen = 1;
              }
              ax /= aLen;
              az /= aLen;
              const angle = Math.acos(Math.max(-1, Math.min(1, upY)));
              const stepAngle = Math.min(angle, 5.5 * subDt);
              const half = stepAngle * 0.5;
              const s = Math.sin(half);
              const dqx = ax * s;
              const dqz = az * s;
              const dqw = Math.cos(half);
              b.quaternion.x = dqw * qx - dqz * qy + dqx * qw;
              b.quaternion.y = dqw * qy + dqz * qx - dqx * qz;
              b.quaternion.z = dqw * qz + dqx * qy + dqz * qw;
              b.quaternion.w = dqw * qw - dqx * qx - dqz * qz;
              quatNormalize(b.quaternion);
              if (angle > 0.14) {
                b.sleepTimer = 0;
              }
            }
          }
        }
        if (v3LenSq(b.velocity) < 0.35) {
          const rollDamp = Math.pow(0.88, subDt * 60);
          b.angularVelocity.x *= rollDamp;
          b.angularVelocity.z *= rollDamp;
          b.velocity.x *= Math.pow(0.94, subDt * 60);
          b.velocity.z *= Math.pow(0.94, subDt * 60);
        }
      }
    }

    // 2. Iterative constraint & contact resolution (Symmetric Gauss-Seidel with cached active candidate pairs)
    const solverIters = 8;
    const bodies = world.bodies;
    let pairCount = 0;
    let pairEpoch = -1;
    let pairBodyCount = -1;

    for (let iter = 0; iter < solverIters; iter++) {
      const reportDamage = iter === 0;
      const reverse = iter % 2 === 1;
      const count = bodies.length;

      for (let idx = 0; idx < count; idx++) {
        const i = reverse ? count - 1 - idx : idx;
        const a = bodies[i];
        if (!a.alive || !a.launched || a.isSleeping) continue;

        if (a.shape === 'sphere') {
          collideSphereGround(world, a, reportDamage);
        } else {
          collideBoxGround(world, a, reportDamage);
        }
      }

      if (pairEpoch !== _wakeEpoch || pairBodyCount !== bodies.length) {
        pairCount = 0;
        const nBodies = bodies.length;
        for (let i = 0; i < nBodies; i++) {
          const a = bodies[i];
          if (!a.alive || !a.launched) continue;
          for (let j = i + 1; j < nBodies; j++) {
            const b = bodies[j];
            if (!b.alive || !b.launched) continue;
            if (a.isSleeping && b.isSleeping) continue;
            const rSum = a.radius + b.radius + 0.18;
            const dx = b.position.x - a.position.x;
            const dy = b.position.y - a.position.y;
            const dz = b.position.z - a.position.z;
            if (dx * dx + dy * dy + dz * dz > rSum * rSum) continue;
            _pairA[pairCount] = i;
            _pairB[pairCount] = j;
            pairCount++;
          }
        }
        pairEpoch = _wakeEpoch;
        pairBodyCount = nBodies;
      }

      for (let pIdx = 0; pIdx < pairCount; pIdx++) {
        const p = reverse ? pairCount - 1 - pIdx : pIdx;
        const a = bodies[_pairA[p]];
        const b = bodies[_pairB[p]];
        if (!a || !b || !a.alive || !b.alive || !a.launched || !b.launched) continue;
        if (a.isSleeping && b.isSleeping) continue;

        if (a.shape === 'sphere' && b.shape === 'sphere') {
          collideSphereSphere(world, a, b, reportDamage);
        } else if (a.shape === 'sphere' && b.shape === 'box') {
          collideSphereBox(world, a, b, reportDamage);
        } else if (a.shape === 'box' && b.shape === 'sphere') {
          collideSphereBox(world, b, a, reportDamage);
        } else {
          collideBoxBox(world, a, b, reportDamage);
        }
      }

      if (iter === 0 || iter === 4) {
        solveStructuralJoints(world, subDt);
      }
    }

    // 3. Integrate positions & orientations + sleeping check
    for (const b of world.bodies) {
      if (!b.alive || b.isStatic || !b.launched || b.isSleeping) continue;

      b.position.x += b.velocity.x * subDt;
      b.position.y += b.velocity.y * subDt;
      b.position.z += b.velocity.z * subDt;

      // Integrate quaternion: q += 0.5 * (w * q) * dt
      const wx = b.angularVelocity.x;
      const wy = b.angularVelocity.y;
      const wz = b.angularVelocity.z;
      const qx = b.quaternion.x;
      const qy = b.quaternion.y;
      const qz = b.quaternion.z;
      const qw = b.quaternion.w;

      b.quaternion.x += 0.5 * (wx * qw + wy * qz - wz * qy) * subDt;
      b.quaternion.y += 0.5 * (wy * qw + wz * qx - wx * qz) * subDt;
      b.quaternion.z += 0.5 * (wz * qw + wx * qy - wy * qx) * subDt;
      b.quaternion.w += 0.5 * (-wx * qx - wy * qy - wz * qz) * subDt;
      quatNormalize(b.quaternion);

      // Out-of-bounds cleanup
      if (b.position.y < -15 || Math.abs(b.position.x) > 120 || Math.abs(b.position.z) > 120) {
        if (b.kind === 'pig') {
          b.alive = false;
          world.events.push({
            type: 'pig_pop',
            position: { ...b.position },
            intensity: 0.7,
            material: 'pig',
            bodyId: b.id,
            scoreDelta: b.scoreValue,
          });
        } else if (b.kind === 'block') {
          b.alive = false;
        }
      }

      // Sleep settling
      const linSq = v3LenSq(b.velocity);
      const angSq = v3LenSq(b.angularVelocity);
      const sleepLinThresh = b.kind === 'bird' ? 0.03 : 0.045;
      const sleepAngThresh = b.kind === 'bird' ? 0.04 : 0.06;
      const needsHeroUpright =
        b.kind === 'bird' &&
        (b.birdType === 'specter' || b.birdType === 'zeus') &&
        1 - 2 * (b.quaternion.x * b.quaternion.x + b.quaternion.z * b.quaternion.z) < 0.96;
      if (!needsHeroUpright && linSq < sleepLinThresh && angSq < sleepAngThresh) {
        b.sleepTimer += subDt;
        if (b.sleepTimer > 0.45) {
          b.isSleeping = true;
          b.velocity.x = 0;
          b.velocity.y = 0;
          b.velocity.z = 0;
          b.angularVelocity.x = 0;
          b.angularVelocity.y = 0;
          b.angularVelocity.z = 0;
        }
      } else {
        b.sleepTimer = 0;
      }
    }
  }

  evaluateStructuralConnectivityAndSplit(world, dt);

  return world.events;
}

/**
 * Evaluates structural load connectivity via BFS from ground-anchored blocks across intact
 * joints and stacked contacts. Transfers overload stress to cantilevered joints and splits
 * overloaded wood/stone beams under asymmetric bending torque.
 */
export function evaluateStructuralConnectivityAndSplit(
  world: PhysicsWorld,
  dt: number,
): void {
  if (world.simTime < 0.75) return;
  const bodies = world.bodies;
  const n = bodies.length;
  if (n === 0) return;

  let hasDisturbance = false;
  for (let i = 0; i < world.joints.length; i++) {
    if (world.joints[i].broken) {
      hasDisturbance = true;
      break;
    }
  }
  if (!hasDisturbance) {
    for (let i = 0; i < n; i++) {
      const b = bodies[i];
      if (!b.alive) {
        if (b.kind === 'block') {
          hasDisturbance = true;
          break;
        }
        continue;
      }
      if (b.kind === 'bird' && b.launched) {
        hasDisturbance = true;
        break;
      }
      if (b.kind === 'block' && b.hp < b.maxHp * 0.96) {
        hasDisturbance = true;
        break;
      }
      if (!b.isSleeping && b.kind === 'block' && b.velocity.y < -1.55) {
        hasDisturbance = true;
        break;
      }
    }
  }
  if (!hasDisturbance) return;

  const anchored = new Uint8Array(n);
  const queue: number[] = [];

  for (let i = 0; i < n; i++) {
    const b = bodies[i];
    if (!b.alive || b.kind !== 'block') continue;
    const floorY = world.terrainFloorFn ? sampleWorldFloor(world, b.position.x, b.position.z).height : 0;
    if (b.isStatic || b.position.y - b.halfExtents.y <= floorY + 0.28) {
      anchored[i] = 1;
      queue.push(i);
    }
  }

  // BFS across intact joints and vertical contact supports
  let head = 0;
  while (head < queue.length) {
    const curIdx = queue[head++];
    const cur = bodies[curIdx];
    for (let k = 0; k < world.joints.length; k++) {
      const jt = world.joints[k];
      if (jt.broken) continue;
      const nxt = jt.aIndex === curIdx ? jt.bIndex : jt.bIndex === curIdx ? jt.aIndex : -1;
      if (nxt >= 0 && !anchored[nxt] && bodies[nxt]?.alive) {
        anchored[nxt] = 1;
        queue.push(nxt);
      }
    }
    for (let j = 0; j < n; j++) {
      if (anchored[j]) continue;
      const other = bodies[j];
      if (!other.alive || other.kind !== 'block') continue;
      if (other.position.y <= cur.position.y) continue;
      const dy = other.position.y - cur.position.y - (cur.halfExtents.y + other.halfExtents.y);
      if (Math.abs(dy) > 0.26) continue;
      const dx = Math.abs(other.position.x - cur.position.x);
      const dz = Math.abs(other.position.z - cur.position.z);
      if (dx <= cur.halfExtents.x + other.halfExtents.x + 0.08 && dz <= cur.halfExtents.z + other.halfExtents.z + 0.08) {
        anchored[j] = 1;
        queue.push(j);
      }
    }
  }

  // Wake unsupported islands, emit pre-collapse stress shedding, and check cantilevered beams for bending overload split
  const splitCandidates: Array<{ idx: number; majorAxis: 0 | 1 | 2; unsupportedSide: number }> = [];
  let stressShedEmitted = 0;
  for (let i = 0; i < n; i++) {
    const b = bodies[i];
    if (!b.alive || b.kind !== 'block' || b.isStatic) continue;
    if ((b.stressShedCooldown ?? 0) > 0) {
      b.stressShedCooldown = Math.max(0, (b.stressShedCooldown ?? 0) - dt);
    }

    let intactJoints = 0;
    let brokenJoints = 0;
    let lastJoint: (typeof world.joints)[number] | null = null;
    for (let k = 0; k < world.joints.length; k++) {
      const jt = world.joints[k];
      if (jt.aIndex === i || jt.bIndex === i) {
        if (jt.broken) brokenJoints++;
        else {
          intactJoints++;
          lastJoint = jt;
        }
      }
    }

    if (!anchored[i] && b.isSleeping) {
      b.isSleeping = false;
      b.sleepTimer = 0;
      _wakeEpoch++;
    }

    // Cantilevered beam with only 1 remaining joint accumulates bending stress
    if (intactJoints === 1 && lastJoint && !b.isSleeping) {
      const angMag = Math.hypot(b.angularVelocity.x, b.angularVelocity.z);
      if (angMag > 0.65 || Math.abs(b.velocity.y) > 0.7) {
        lastJoint.stress += dt * (1.25 + angMag * 0.55);
      }
    }

    const mat = b.material;
    const maxDimAny = Math.max(b.halfExtents.x, b.halfExtents.y, b.halfExtents.z);
    const angBendAll = Math.hypot(b.angularVelocity.x, b.angularVelocity.z) * maxDimAny;
    if (
      !b.isSleeping &&
      stressShedEmitted < 3 &&
      (b.stressShedCooldown ?? 0) <= 0 &&
      (b.hp < b.maxHp * 0.75 || brokenJoints > 0 || angBendAll > 1.45)
    ) {
      const spdSq = b.velocity.x * b.velocity.x + b.velocity.y * b.velocity.y + b.velocity.z * b.velocity.z;
      if (spdSq > 0.16 || angBendAll > 1.45 || (b.hp < b.maxHp * 0.65 && brokenJoints > 0)) {
        b.stressShedCooldown = 0.45;
        stressShedEmitted++;
        const dmgRatio = 1 - Math.max(0, b.hp) / Math.max(1, b.maxHp);
        const stressIntensity = Math.min(1.0, 0.32 + dmgRatio * 0.45 + Math.min(0.4, angBendAll * 0.12));
        world.events.push({
          type: 'stress_shed',
          position: { ...b.position },
          intensity: stressIntensity,
          material: mat,
          bodyId: b.id,
          scoreDelta: 0,
        });
      }
    }

    if ((mat !== 'wood' && mat !== 'stone') || (b.cleaveCount ?? 0) >= 2 || b.isSleeping) continue;
    const rawDims = [b.halfExtents.x, b.halfExtents.y, b.halfExtents.z];
    let majorAxis: 0 | 1 | 2 = 0;
    if (rawDims[1] > rawDims[majorAxis]) majorAxis = 1;
    if (rawDims[2] > rawDims[majorAxis]) majorAxis = 2;
    const dims = [...rawDims].sort((u, v) => v - u);
    const maxDim = dims[0];
    const midDim = Math.max(0.06, dims[1]);
    if (maxDim < 0.78 || maxDim / midDim < 2.15) continue;

    // Evaluate left/right support balance along major local axis for horizontal/lintel cantilever shear
    let hasNegSupport = false;
    let hasPosSupport = false;
    if (majorAxis !== 1) {
      for (let k = 0; k < world.joints.length; k++) {
        const jt = world.joints[k];
        if (jt.broken) continue;
        let anchorAxis = 0;
        let matched = false;
        if (jt.aIndex === i) {
          anchorAxis = majorAxis === 0 ? jt.anchorA.x : jt.anchorA.z;
          matched = true;
        } else if (jt.bIndex === i) {
          anchorAxis = majorAxis === 0 ? jt.anchorB.x : jt.anchorB.z;
          matched = true;
        }
        if (matched) {
          if (anchorAxis <= maxDim * 0.15) hasNegSupport = true;
          if (anchorAxis >= -maxDim * 0.15) hasPosSupport = true;
        }
      }
      for (let j = 0; j < n; j++) {
        if (j === i) continue;
        const sup = bodies[j];
        if (!sup.alive || sup.kind !== 'block') continue;
        if (sup.position.y >= b.position.y) continue;
        const gapY = (b.position.y - b.halfExtents.y) - (sup.position.y + sup.halfExtents.y);
        if (Math.abs(gapY) > 0.34) continue;
        const relLoc = rotateVecByQuatInv(
          { x: sup.position.x - b.position.x, y: 0, z: sup.position.z - b.position.z },
          b.quaternion,
        );
        const crossAxis = majorAxis === 0 ? 2 : 0;
        const relCross = crossAxis === 0 ? relLoc.x : relLoc.z;
        const supCross = crossAxis === 0 ? sup.halfExtents.x : sup.halfExtents.z;
        const bCross = crossAxis === 0 ? b.halfExtents.x : b.halfExtents.z;
        if (Math.abs(relCross) > bCross + supCross + 0.12) continue;
        const relMaj = majorAxis === 0 ? relLoc.x : relLoc.z;
        const supMaj = Math.max(sup.halfExtents.x, sup.halfExtents.z);
        if (relMaj - supMaj <= -maxDim * 0.14) hasNegSupport = true;
        if (relMaj + supMaj >= maxDim * 0.14) hasPosSupport = true;
      }
    }
    const unsupportedSide = hasNegSupport !== hasPosSupport ? (hasNegSupport ? 1 : -1) : 0;

    const angBend = Math.hypot(b.angularVelocity.x, b.angularVelocity.z) * maxDim;
    const dropStress = !anchored[i] && Math.abs(b.velocity.y) > 1.8 ? Math.abs(b.velocity.y) * 0.45 : 0;
    if (unsupportedSide !== 0 && intactJoints >= 1 && (brokenJoints > 0 || angBend > 0.35)) {
      for (let k = 0; k < world.joints.length; k++) {
        const jt = world.joints[k];
        if (!jt.broken && (jt.aIndex === i || jt.bIndex === i)) {
          jt.stress += dt * (0.9 + angBend * 0.65);
        }
      }
    }
    const hasCantileverSupport = brokenJoints > 0 || intactJoints <= 1 || !anchored[i];
    const asymThresh = mat === 'wood' ? 2.45 : 2.05;
    const cantileverOverload =
      hasCantileverSupport &&
      ((brokenJoints > 0 && unsupportedSide !== 0 && angBend + dropStress > asymThresh) ||
        (brokenJoints > 0 && intactJoints <= 1 && angBend > 2.2) ||
        angBend + dropStress > (mat === 'wood' ? 4.3 : 3.4));

    if (cantileverOverload && splitCandidates.length < 2) {
      splitCandidates.push({ idx: i, majorAxis, unsupportedSide });
    }
  }

  // Wake any sleeping pigs or launched birds left suspended above terrain after supporting blocks broke
  for (let i = 0; i < n; i++) {
    const b = bodies[i];
    if (!b.alive || b.isStatic || !b.launched || !b.isSleeping) continue;
    if (b.kind !== 'pig' && b.kind !== 'bird') continue;
    const floorY = world.terrainFloorFn ? sampleWorldFloor(world, b.position.x, b.position.z).height : 0;
    if (b.position.y - b.radius <= floorY + 0.12) continue;
    let hasSupport = false;
    for (let j = 0; j < n; j++) {
      const sup = bodies[j];
      if (!sup.alive || sup.kind !== 'block') continue;
      if (b.position.y <= sup.position.y - 0.15) continue;
      if (b.position.y - b.radius > sup.position.y + sup.radius + 0.24) continue;
      const dx = Math.abs(b.position.x - sup.position.x);
      const dz = Math.abs(b.position.z - sup.position.z);
      const reach = sup.radius + b.radius * 0.82;
      if (dx <= reach && dz <= reach) {
        hasSupport = true;
        break;
      }
    }
    if (!hasSupport) {
      b.isSleeping = false;
      b.sleepTimer = 0;
      _wakeEpoch++;
    }
  }

  for (const cand of splitCandidates) {
    const idx = cand.idx;
    const b = bodies[idx];
    if (!b || !b.alive || !b.material) continue;
    const maxSpan = cand.majorAxis === 0 ? b.halfExtents.x : cand.majorAxis === 1 ? b.halfExtents.y : b.halfExtents.z;
    const fulcrumCoord = cand.unsupportedSide * maxSpan * 0.22;
    const localSplitPoint: Vec3 = {
      x: cand.majorAxis === 0 ? fulcrumCoord : 0,
      y: cand.majorAxis === 1 ? fulcrumCoord : 0,
      z: cand.majorAxis === 2 ? fulcrumCoord : 0,
    };
    const worldOffset = rotateVecByQuat(localSplitPoint, b.quaternion);
    const seed =
      Math.abs(Math.round(b.position.x * 131 + b.position.y * 257 + b.position.z * 97 + world.simTime * 19)) + 1;
    const res = computePartialCleavage(
      b.halfExtents,
      b.material,
      localSplitPoint,
      { x: 0, y: -1, z: 0 },
      0.86,
      seed,
      b.polyFaces,
    );
    if (res && res.kind === 'split' && res.survivorB) {
      applyBeamSplitResult(
        world,
        b,
        idx,
        res,
        {
          x: b.position.x + worldOffset.x,
          y: b.position.y + worldOffset.y,
          z: b.position.z + worldOffset.z,
        },
        { x: 0, y: -1, z: 0 },
        b.maxHp * 0.35,
        Math.hypot(b.velocity.x, b.velocity.y, b.velocity.z) + 3.5,
        seed,
        world.events,
      );
    }
  }
}

// --- Bird Abilities ---

export function triggerBirdAbility(
  world: PhysicsWorld,
  bird: RigidBody,
): CollisionEvent[] {
  if (!bird.alive || !bird.launched || !bird.birdType) return [];
  const emitted: CollisionEvent[] = [];

  if (bird.birdType === 'red') {
    // Solid impact shockwave pulse with quadratic distance attenuation
    const radius = 5.4;
    wakeAllNearby(world, bird.position, radius + 2);
    for (const b of world.bodies) {
      if (!b.alive || b === bird) continue;
      const dx = b.position.x - bird.position.x;
      const dy = b.position.y - bird.position.y;
      const dz = b.position.z - bird.position.z;
      const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (dist < radius && dist > 1e-4) {
        const normD = dist / radius;
        const falloff = Math.max(0, 1 - normD * normD);
        const push = (28 * falloff) / Math.max(0.8, b.mass);
        const nx = dx / dist;
        const ny = dy / dist;
        const nz = dz / dist;
        b.velocity.x += nx * push;
        b.velocity.y += (ny + 0.35) * push;
        b.velocity.z += nz * push;
        b.isSleeping = false;
        if (b.kind !== 'bird') {
          b.lastImpactPoint = { ...bird.position };
          b.lastImpactDir = { x: nx, y: ny, z: nz };
          applyImpactDamage(world, b, 11 * falloff + b.damageThreshold, bird.position, bird);
        }
      }
    }
    const ev: CollisionEvent = {
      type: 'shockwave',
      position: { ...bird.position },
      intensity: 0.9,
      birdType: 'red',
      scoreDelta: 0,
    };
    emitted.push(ev);
  } else if (bird.birdType === 'yellow') {
    // Supersonic boost along current flight direction (or forward if slowed)
    const speed = v3Len(bird.velocity);
    let nx = 1;
    let ny = -0.05;
    let nz = 0;
    if (speed > 0.5) {
      nx = bird.velocity.x / speed;
      ny = bird.velocity.y / speed;
      nz = bird.velocity.z / speed;
    }
    const newSpeed = Math.max(42, speed * 2.35);
    bird.velocity.x = nx * newSpeed;
    bird.velocity.y = ny * newSpeed - 1.2;
    bird.velocity.z = nz * newSpeed;
    bird.damageMultiplier = 2.6;
    bird.isSleeping = false;
    const ev: CollisionEvent = {
      type: 'shockwave',
      position: { ...bird.position },
      intensity: 1.0,
      birdType: 'yellow',
      scoreDelta: 0,
    };
    emitted.push(ev);
  } else if (bird.birdType === 'black') {
    // Hipopótamo "Explosión Radial": High-yield concussive blast that shatters masonry & stone fortifications
    const radius = 6.4;
    wakeAllBodies(world);

    // Snap structural mortar/iron joints caught in the concussive shock core
    for (const jt of world.joints) {
      if (jt.broken) continue;
      const bA = world.bodies[jt.aIndex];
      const bB = world.bodies[jt.bIndex];
      if (!bA || !bB) continue;
      const mx = (bA.position.x + bB.position.x) * 0.5;
      const my = (bA.position.y + bB.position.y) * 0.5;
      const mz = (bA.position.z + bB.position.z) * 0.5;
      const jd = Math.hypot(mx - bird.position.x, my - bird.position.y, mz - bird.position.z);
      if (jd < radius * 0.85) {
        jt.broken = true;
        emitted.push({
          type: 'joint_snap',
          position: { x: mx, y: my, z: mz },
          intensity: 1.1,
          material: jt.material,
          scoreDelta: 0,
        });
      }
    }

    for (const b of world.bodies) {
      if (!b.alive || b === bird) continue;
      const dx = b.position.x - bird.position.x;
      const dy = b.position.y - bird.position.y;
      const dz = b.position.z - bird.position.z;
      const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (dist < radius) {
        const safeDist = Math.max(0.35, dist);
        const normD = dist / radius;
        const quadFalloff = Math.pow(1 - normD, 1.5) / (1 + 1.15 * normD * normD);
        const nx = dx / safeDist;
        const ny = dy / safeDist;
        const nz = dz / safeDist;
        const impulseMag = 50 * quadFalloff;
        b.velocity.x += nx * (impulseMag / b.mass);
        b.velocity.y += (ny + 0.42) * (impulseMag / b.mass);
        b.velocity.z += nz * (impulseMag / b.mass);
        b.angularVelocity.x += (Math.random() - 0.5) * 12 * quadFalloff;
        b.angularVelocity.y += (Math.random() - 0.5) * 8 * quadFalloff;
        b.angularVelocity.z += (Math.random() - 0.5) * 12 * quadFalloff;
        b.isSleeping = false;

        if (b.kind !== 'bird') {
          const impactDir = { x: nx, y: ny, z: nz };
          const blastContact = {
            x: b.position.x - nx * Math.min(b.radius * 0.65, safeDist * 0.45),
            y: b.position.y - ny * Math.min(b.radius * 0.65, safeDist * 0.45),
            z: b.position.z - nz * Math.min(b.radius * 0.65, safeDist * 0.45),
          };
          b.lastImpactPoint = blastContact;
          b.lastImpactDir = impactDir;
          b.lastImpactSpeed = 20 * quadFalloff;
          b.damageMode = 'blast';
          b.scorch = Math.min(1, Math.max(b.scorch ?? 0, 0.35 + quadFalloff * 0.65));

          // Seismic shock shatters stone masonry while metal retains higher resilience
          const armorBypass =
            b.kind === 'block' && b.material === 'stone'
              ? 1.55
              : b.kind === 'block' && b.material === 'metal'
                ? 1.45
                : 1.0;
          const blastDmg = 210 * quadFalloff * armorBypass;
          b.hp -= blastDmg;
          b.hitFlashTimer = 0.08;
          if (b.hp <= 0) {
            b.alive = false;
            emitted.push({
              type: b.kind === 'pig' ? 'pig_pop' : 'destroy',
              position: { ...b.position },
              intensity: 1.45 * quadFalloff + 0.3,
              material: b.kind === 'pig' ? 'pig' : b.material,
              bodyId: b.id,
              scoreDelta: b.scoreValue,
              impactPoint: blastContact,
              impactDir,
              impulse: 20 * quadFalloff,
              damageMode: 'blast',
              scorch: b.scorch,
            });
          } else if (blastDmg > 12) {
            const dentOk =
              tryProgressiveMetalDent(
                world,
                b,
                blastDmg,
                blastContact,
                impactDir,
                20 * quadFalloff,
                emitted,
                true,
              );
            const cleaveOk =
              !dentOk &&
              tryProgressiveCleavage(
                world,
                b,
                blastDmg,
                blastContact,
                impactDir,
                20 * quadFalloff,
                emitted,
                true,
              );
            if (!dentOk && !cleaveOk) {
              emitted.push({
                type: 'impact',
                position: blastContact,
                intensity: Math.min(1.0, blastDmg / 90),
                material: b.kind === 'pig' ? 'pig' : b.material,
                bodyId: b.id,
                scoreDelta: 0,
                impactPoint: blastContact,
                impactDir,
                damageMode: 'blast',
                scorch: b.scorch,
              });
            }
          }
        }
      }
    }
    bird.alive = false;
    emitted.push({
      type: 'explosion',
      position: { ...bird.position },
      intensity: 1.85,
      birdType: 'black',
      scoreDelta: 0,
    });
  } else if (bird.birdType === 'zeus') {
    // Zeus "Relámpago Olímpico": #1 Premier ability — sky-to-earth megabolt + 6-target chain lightning + metallic/masonry overcharge (balanced ~22% down from extreme overkill)
    const searchRadius = 15.0;
    wakeAllBodies(world);

    const candidates: Array<{ body: RigidBody; score: number; dist: number }> = [];
    for (const b of world.bodies) {
      if (!b.alive || b.isStatic || b === bird || b.kind === 'bird') continue;
      const dx = b.position.x - bird.position.x;
      const dy = b.position.y - bird.position.y;
      const dz = b.position.z - bird.position.z;
      const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (dist <= searchRadius) {
        const typeBonus =
          b.kind === 'pig'
            ? 3.4
            : b.material === 'metal'
              ? 4.0
              : b.material === 'stone'
                ? 1.85
                : b.material === 'wood'
                  ? 1.6
                  : 1.25;
        const score = typeBonus * (1.26 - dist / (searchRadius + 1.5));
        candidates.push({ body: b, score, dist });
      }
    }
    candidates.sort((a, b) => b.score - a.score);

    const strikeTargets: Vec3[] = [];
    const primaryTargets = candidates.slice(0, 6).map((c) => c.body);
    if (primaryTargets.length === 0) {
      strikeTargets.push({
        x: bird.position.x + 2.6,
        y: 0.15,
        z: bird.position.z,
      });
    } else {
      for (const t of primaryTargets) {
        strikeTargets.push({ ...t.position });
      }
    }

    const hitDamageMap = new Map<string, number>();
    const blastRadius = 4.9;

    for (let sIdx = 0; sIdx < strikeTargets.length; sIdx++) {
      const origin = strikeTargets[sIdx];
      const powerScale = sIdx === 0 ? 1.0 : Math.max(0.46, 0.84 - sIdx * 0.085);
      const directTarget = primaryTargets[sIdx];

      for (const b of world.bodies) {
        if (!b.alive || b.isStatic || b === bird || b.kind === 'bird') continue;
        const dx = b.position.x - origin.x;
        const dy = b.position.y - origin.y;
        const dz = b.position.z - origin.z;
        const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (dist > blastRadius) continue;

        const safeDist = Math.max(0.3, dist);
        const normD = dist / blastRadius;
        const falloff = Math.pow(1 - normD, 1.2);
        const conductivity =
          b.material === 'metal'
            ? 2.95
            : b.kind === 'pig'
              ? 2.05
              : b.material === 'glass'
                ? 1.95
                : b.material === 'wood'
                  ? 1.75
                  : 1.42;

        const prevDmg = hitDamageMap.get(b.id) ?? 0;
        const directOvercharge = b === directTarget ? 74 * powerScale * conductivity : 0;
        const addedDmg = 86 * falloff * powerScale * conductivity + directOvercharge;
        hitDamageMap.set(b.id, prevDmg + addedDmg);

        const nx = dx / safeDist;
        const ny = dy / safeDist;
        const nz = dz / safeDist;
        const kick = (25 * falloff * powerScale) / Math.max(0.85, b.mass);
        b.velocity.x += nx * kick;
        b.velocity.y += (Math.max(0.25, ny) + 0.48) * kick;
        b.velocity.z += nz * kick;
        b.angularVelocity.x += (Math.random() - 0.5) * 13 * falloff;
        b.angularVelocity.z += (Math.random() - 0.5) * 13 * falloff;
        b.isSleeping = false;
        b.lastImpactPoint = { ...origin };
        b.lastImpactDir = { x: nx, y: ny, z: nz };
        b.lastImpactSpeed = 19 * falloff;
        b.damageMode = 'lightning';
        b.scorch = Math.min(
          1,
          Math.max(b.scorch ?? 0, 0.28 + falloff * powerScale * 0.65 + (b === directTarget ? 0.25 : 0)),
        );
      }

      // Electromagnetic snap on nearby mortar/iron joints
      for (const jt of world.joints) {
        if (jt.broken) continue;
        const bA = world.bodies[jt.aIndex];
        const bB = world.bodies[jt.bIndex];
        if (!bA || !bB) continue;
        const mx = (bA.position.x + bB.position.x) * 0.5;
        const my = (bA.position.y + bB.position.y) * 0.5;
        const mz = (bA.position.z + bB.position.z) * 0.5;
        const jd = Math.hypot(mx - origin.x, my - origin.y, mz - origin.z);
        if (jd < 5.2) {
          jt.broken = true;
          emitted.push({
            type: 'joint_snap',
            position: { x: mx, y: my, z: mz },
            intensity: 1.0,
            material: jt.material,
            scoreDelta: 0,
          });
        }
      }
    }

    for (const [bodyId, dmg] of hitDamageMap.entries()) {
      const target = world.bodies.find((x) => x.id === bodyId);
      if (!target || !target.alive) continue;
      target.hp -= dmg;
      target.hitFlashTimer = 0.14;
      if (target.hp <= 0) {
        target.alive = false;
        emitted.push({
          type: target.kind === 'pig' ? 'pig_pop' : 'destroy',
          position: { ...target.position },
          intensity: 1.5,
          material: target.kind === 'pig' ? 'pig' : target.material,
          bodyId: target.id,
          scoreDelta: target.scoreValue,
          impactPoint: target.lastImpactPoint,
          impactDir: target.lastImpactDir,
          impulse: 22,
          damageMode: 'lightning',
          scorch: target.scorch,
        });
      } else if (dmg > 10) {
        const impPt = target.lastImpactPoint ?? target.position;
        const impDir = target.lastImpactDir ?? { x: 0, y: -1, z: 0 };
        const dentOk = tryProgressiveMetalDent(
          world,
          target,
          dmg,
          impPt,
          impDir,
          19,
          emitted,
          true,
        );
        const cleaveOk =
          !dentOk &&
          tryProgressiveCleavage(
            world,
            target,
            dmg,
            impPt,
            impDir,
            19,
            emitted,
            true,
          );
        if (!dentOk && !cleaveOk) {
          emitted.push({
            type: 'impact',
            position: { ...target.position },
            intensity: Math.min(1.0, dmg / 70),
            material: target.kind === 'pig' ? 'pig' : target.material,
            bodyId: target.id,
            scoreDelta: 0,
            impactPoint: target.lastImpactPoint,
            impactDir: target.lastImpactDir,
            damageMode: 'lightning',
            scorch: target.scorch,
          });
        }
      }
    }

    // Zeus surges forward like a living thunderbolt after hurling the master bolt
    bird.velocity.x += 6.5;
    bird.velocity.y = Math.max(bird.velocity.y - 2.8, -10.0);
    bird.damageMultiplier = 3.05;
    bird.isSleeping = false;

    emitted.push({
      type: 'shockwave',
      position: { ...bird.position },
      intensity: 1.9,
      birdType: 'zeus',
      scoreDelta: 0,
      strikeTargets,
    });
  } else if (bird.birdType === 'specter') {
    // Espectro "Grieta Abisal": #2 Elite ability — dissolves joints, lifts in helical antigravity, phases armor & unleashes 5 homing phantoms (moderately tuned ~22% down)
    const vortexRadius = 7.6;
    wakeAllBodies(world);

    // 1. Dissolve structural mortar joints across the abyssal rift
    for (const jt of world.joints) {
      if (jt.broken) continue;
      const bA = world.bodies[jt.aIndex];
      const bB = world.bodies[jt.bIndex];
      if (!bA || !bB) continue;
      const mx = (bA.position.x + bB.position.x) * 0.5;
      const my = (bA.position.y + bB.position.y) * 0.5;
      const mz = (bA.position.z + bB.position.z) * 0.5;
      const jd = Math.hypot(mx - bird.position.x, my - bird.position.y, mz - bird.position.z);
      if (jd <= vortexRadius * 0.88) {
        jt.broken = true;
        emitted.push({
          type: 'joint_snap',
          position: { x: mx, y: my, z: mz },
          intensity: 0.95,
          material: jt.material,
          scoreDelta: 0,
        });
      }
    }

    // 2. Gravitational inversion & spiral tornado lift + internal phase resonance
    const wispCandidates: Array<{ body: RigidBody; weight: number }> = [];
    for (const b of world.bodies) {
      if (!b.alive || b.isStatic || b === bird || b.kind === 'bird') continue;
      const dx = b.position.x - bird.position.x;
      const dy = b.position.y - bird.position.y;
      const dz = b.position.z - bird.position.z;
      const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);

      if (dist <= 11.2) {
        const w = (b.kind === 'pig' ? 3.5 : b.material === 'glass' ? 2.6 : 1.35) / (1 + dist * 0.22);
        wispCandidates.push({ body: b, weight: w });
      }

      if (dist > vortexRadius) continue;

      const safeDist = Math.max(0.35, dist);
      const normD = dist / vortexRadius;
      const falloff = Math.pow(1 - normD, 1.25);
      const massScale = Math.max(0.75, b.mass * 0.44);

      // Inward pull toward singularity core + high-angular-momentum spiral + dramatic antigravity levitation
      const swirlX = -dz / safeDist;
      const swirlZ = dx / safeDist;
      const swirlSpeed = (13.2 * falloff) / massScale;
      const liftImpulse = (11.8 + 10.2 * falloff) / massScale;
      const inwardPull = (-2.4 * falloff) / massScale;

      b.velocity.x += swirlX * swirlSpeed + (dx / safeDist) * inwardPull;
      b.velocity.y += liftImpulse;
      b.velocity.z += swirlZ * swirlSpeed + (dz / safeDist) * inwardPull;
      b.angularVelocity.x += (Math.random() - 0.5) * 14 * falloff;
      b.angularVelocity.y += (8.0 + Math.random() * 6) * falloff;
      b.angularVelocity.z += (Math.random() - 0.5) * 14 * falloff;
      b.isSleeping = false;
      b.sleepTimer = 0;

      // Phase resonance bypasses surface armor and shatters glass harmonics
      const resonanceMult =
        b.material === 'glass'
          ? 3.45
          : b.kind === 'pig'
            ? 1.62
            : b.material === 'wood'
              ? 1.38
              : b.material === 'stone'
                ? 1.08
                : 0.82;
      const vortexDmg = 26.5 * falloff * resonanceMult;
      b.lastImpactPoint = { ...bird.position };
      b.lastImpactDir = { x: dx / safeDist, y: 0.8, z: dz / safeDist };
      b.lastImpactSpeed = 12.5 * falloff;
      b.damageMode = 'void';
      b.scorch = Math.min(1, Math.max(b.scorch ?? 0, 0.28 + falloff * 0.65));
      b.hp -= vortexDmg;
      b.hitFlashTimer = 0.09;

      if (b.hp <= 0) {
        b.alive = false;
        emitted.push({
          type: b.kind === 'pig' ? 'pig_pop' : 'destroy',
          position: { ...b.position },
          intensity: 1.25 * falloff + 0.3,
          material: b.kind === 'pig' ? 'pig' : b.material,
          bodyId: b.id,
          scoreDelta: b.scoreValue,
          impactPoint: b.lastImpactPoint,
          impactDir: b.lastImpactDir,
          impulse: 14 * falloff,
          damageMode: 'void',
          scorch: b.scorch,
        });
      } else if (vortexDmg > 6) {
        const impPt = b.lastImpactPoint ?? bird.position;
        const impDir = b.lastImpactDir ?? { x: dx / safeDist, y: 0.8, z: dz / safeDist };
        const dentOk =
          vortexDmg >= 10 &&
          tryProgressiveMetalDent(world, b, vortexDmg, impPt, impDir, 13 * falloff + 4, emitted, true);
        const cleaveOk =
          !dentOk &&
          vortexDmg >= 10 &&
          tryProgressiveCleavage(world, b, vortexDmg, impPt, impDir, 13 * falloff + 4, emitted, true);
        if (!dentOk && !cleaveOk) {
          emitted.push({
            type: 'impact',
            position: { ...b.position },
            intensity: Math.min(0.95, vortexDmg / 48),
            material: b.kind === 'pig' ? 'pig' : b.material,
            bodyId: b.id,
            scoreDelta: 0,
            impactPoint: b.lastImpactPoint,
            impactDir: b.lastImpactDir,
            damageMode: 'void',
            scorch: b.scorch,
          });
        }
      }
    }

    // 3. Up to 5 Homing Soul Phantoms strike priority targets in helical arcs
    wispCandidates.sort((a, b) => b.weight - a.weight);
    const strikeTargets: Vec3[] = [];
    for (let i = 0; i < Math.min(5, wispCandidates.length); i++) {
      const target = wispCandidates[i].body;
      strikeTargets.push({ ...target.position });
      if (target.alive) {
        const wispDmg = target.kind === 'pig' ? 24 : target.material === 'glass' ? 32 : 26;
        target.hp -= wispDmg;
        target.damageMode = 'void';
        target.scorch = Math.min(1, Math.max(target.scorch ?? 0, 0.72));
        target.velocity.y += 5.0 / Math.max(0.8, target.mass * 0.5);
        target.hitFlashTimer = 0.1;
        if (target.hp <= 0) {
          target.alive = false;
          emitted.push({
            type: target.kind === 'pig' ? 'pig_pop' : 'destroy',
            position: { ...target.position },
            intensity: 1.2,
            material: target.kind === 'pig' ? 'pig' : target.material,
            bodyId: target.id,
            scoreDelta: target.scoreValue,
            impactPoint: { ...target.position },
            impactDir: { x: 0, y: 1, z: 0 },
            impulse: 12,
            damageMode: 'void',
            scorch: target.scorch,
          });
        } else {
          const impPt = target.lastImpactPoint ?? { ...target.position };
          const impDir = { x: 0, y: 1, z: 0 };
          const dentOk = tryProgressiveMetalDent(world, target, wispDmg, impPt, impDir, 12, emitted, true);
          if (!dentOk) {
            tryProgressiveCleavage(world, target, wispDmg, impPt, impDir, 12, emitted, true);
          }
        }
      }
    }

    // Ghostly phase surge forward through defenses
    const spd = v3Len(bird.velocity);
    const nx = spd > 0.5 ? bird.velocity.x / spd : 1;
    const nz = spd > 0.5 ? bird.velocity.z / spd : 0;
    bird.velocity.x += nx * 11.2;
    bird.velocity.y = Math.max(bird.velocity.y + 2.8, 3.0);
    bird.velocity.z += nz * 11.2;
    bird.damageMultiplier = 1.85;
    bird.isSleeping = false;

    emitted.push({
      type: 'shockwave',
      position: { ...bird.position },
      intensity: 1.3,
      birdType: 'specter',
      scoreDelta: 0,
      strikeTargets,
    });
  }

  return emitted;
}

export function isWorldSettled(world: PhysicsWorld): boolean {
  for (const b of world.bodies) {
    if (!b.alive || !b.launched || b.isSleeping) continue;
    const speedSq = v3LenSq(b.velocity);
    const angSq = v3LenSq(b.angularVelocity);
    if (b.kind === 'bird') {
      const floorY = world.terrainFloorFn ? sampleWorldFloor(world, b.position.x, b.position.z).height : 0;
      if (speedSq > 0.25 || b.position.y > floorY + b.radius + 0.35) return false;
    } else if (speedSq > 0.14 || angSq > 0.18) {
      return false;
    }
  }
  return true;
}

/**
 * Transfers kinetic impact from fast-flying Tier-1 Voronoi rubble chunks to exposed pigs
 * and fragile glass panes, creating realistic secondary shrapnel chain reactions.
 */
export function applyDebrisChunkImpact(
  world: PhysicsWorld,
  pos: Vec3,
  vel: Vec3,
  radius: number,
  material: BlockMaterialType,
): CollisionEvent[] {
  const speed = Math.hypot(vel.x, vel.y, vel.z);
  if (speed < 5.2) return [];

  const chunkMass =
    material === 'metal' ? 3.4 : material === 'stone' ? 2.4 : material === 'wood' ? 1.35 : 0.65;
  const emitted: CollisionEvent[] = [];
  const prevLen = world.events.length;

  const heavyChunk = material === 'stone' || material === 'metal';
  for (const target of world.bodies) {
    if (!target.alive) continue;
    const isWoodCrush =
      heavyChunk && speed >= 7.8 && target.kind === 'block' && target.material === 'wood';
    if (
      target.kind !== 'pig' &&
      !(target.kind === 'block' && target.material === 'glass') &&
      !isWoodCrush
    ) {
      continue;
    }

    const hitR = target.kind === 'pig' ? target.radius + radius * 1.15 : Math.max(target.halfExtents.x, target.halfExtents.y, target.halfExtents.z) + radius;
    const dx = target.position.x - pos.x;
    const dy = target.position.y - pos.y;
    const dz = target.position.z - pos.z;
    const distSq = dx * dx + dy * dy + dz * dz;
    if (distSq > hitR * hitR) continue;

    // For glass & wood blocks, verify tighter AABB proximity
    if (target.kind === 'block') {
      if (
        Math.abs(dx) > target.halfExtents.x + radius ||
        Math.abs(dy) > target.halfExtents.y + radius ||
        Math.abs(dz) > target.halfExtents.z + radius
      ) {
        continue;
      }
    }

    target.isSleeping = false;
    target.sleepTimer = 0;
    const invSpeed = 1 / speed;
    const dir = { x: vel.x * invSpeed, y: vel.y * invSpeed, z: vel.z * invSpeed };
    const impScale = (chunkMass / Math.max(0.8, target.mass)) * 0.45;
    target.velocity.x += vel.x * impScale;
    target.velocity.y += vel.y * impScale + 0.8;
    target.velocity.z += vel.z * impScale;

    const effSpeed =
      speed *
      (material === 'metal' ? 1.2 : material === 'stone' ? 1.05 : 0.82) *
      Math.sqrt(Math.min(2.0, chunkMass / Math.max(0.6, target.mass)));
    if (effSpeed > target.damageThreshold) {
      const dmg = (effSpeed - target.damageThreshold) * 5.2;
      target.hp -= dmg;
      target.hitFlashTimer = 0.06;
      target.lastImpactPoint = { ...pos };
      target.lastImpactDir = dir;
      target.lastImpactSpeed = effSpeed;

      if (target.hp <= 0) {
        target.alive = false;
        const ev: CollisionEvent = {
          type: target.kind === 'pig' ? 'pig_pop' : 'destroy',
          position: { ...target.position },
          intensity: Math.min(1.2, dmg / 30 + 0.35),
          material: target.kind === 'pig' ? 'pig' : target.material,
          bodyId: target.id,
          scoreDelta: target.scoreValue,
          impactPoint: { ...pos },
          impactDir: dir,
          impulse: effSpeed,
          damageMode: target.damageMode,
          scorch: target.scorch,
        };
        emitted.push(ev);
      } else if (dmg > 4) {
        emitted.push({
          type: 'impact',
          position: { ...pos },
          intensity: Math.min(0.85, dmg / 36),
          material: target.kind === 'pig' ? 'pig' : target.material,
          bodyId: target.id,
          scoreDelta: Math.round(dmg * 3),
          impactPoint: { ...pos },
          impactDir: dir,
          impulse: effSpeed,
          damageMode: target.damageMode,
          scorch: target.scorch,
        });
      }
    }
    break;
  }

  world.events.length = prevLen;
  return emitted;
}

export function predictTrajectory(
  origin: Vec3,
  velocity: Vec3,
  gravity: number,
  steps = 26,
  dtStep = 0.08,
): Vec3[] {
  const pts: Vec3[] = [];
  for (let i = 1; i <= steps; i++) {
    const t = i * dtStep;
    const x = origin.x + velocity.x * t;
    const y = origin.y + velocity.y * t + 0.5 * gravity * t * t;
    const z = origin.z + velocity.z * t;
    if (y < 0.1) break;
    pts.push({ x, y, z });
  }
  return pts;
}
