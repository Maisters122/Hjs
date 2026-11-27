import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { mergeStaticGroupMeshes } from './meshMerge';
import { TerrainReactionController } from './terrainReaction';
import {
  buildStructuralJoints,
  createBirdBody,
  createBlockBody,
  createPhysicsWorld,
  stepPhysicsWorld,
} from './physics';

test('mergeStaticGroupMeshes consolidates static siblings per material while preserving protected meshes and disabling tiny shadow casters', () => {
  const root = new THREE.Group();
  const sharedMat = new THREE.MeshStandardMaterial({ color: 0x336699 });
  sharedMat.userData.sharedCached = true;
  const accentMat = new THREE.MeshStandardMaterial({ color: 0xffaa00 });

  const partA = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), sharedMat);
  partA.position.set(-1, 0, 0);
  partA.castShadow = true;

  const partB = new THREE.Mesh(new THREE.BoxGeometry(0.8, 0.8, 0.8), sharedMat);
  partB.position.set(1, 0.5, 0);
  partB.rotation.z = 0.35;
  partB.castShadow = true;

  const protectedMesh = new THREE.Mesh(new THREE.BoxGeometry(0.6, 0.6, 0.6), sharedMat);
  protectedMesh.name = 'protected-part';
  protectedMesh.castShadow = true;

  const tinyDetail = new THREE.Mesh(new THREE.SphereGeometry(0.04, 6, 6), accentMat);
  tinyDetail.castShadow = true;

  const largeAccent = new THREE.Mesh(new THREE.BoxGeometry(0.9, 0.9, 0.9), accentMat);
  largeAccent.castShadow = true;

  root.add(partA, partB, protectedMesh, tinyDetail, largeAccent);

  mergeStaticGroupMeshes(root, {
    protectedObjects: new Set([protectedMesh]),
    tinyShadowRadiusThreshold: 0.14,
  });

  const meshes: THREE.Mesh[] = [];
  root.traverse((obj) => {
    if ((obj as THREE.Mesh).isMesh) meshes.push(obj as THREE.Mesh);
  });

  // partA + partB merged into 1; protectedMesh preserved (1); tinyDetail & largeAccent differ on castShadow so stay 2 = 4 total
  assert.equal(meshes.length, 4);
  assert.ok(meshes.includes(protectedMesh), 'Protected mesh instance must remain untouched');
  assert.equal(tinyDetail.castShadow, false, 'Tiny detail mesh must drop castShadow');
  assert.equal(largeAccent.castShadow, true, 'Substantial mesh must keep castShadow');
  assert.equal(sharedMat.userData.sharedCached, true, 'Shared material flag must be preserved');

  const mergedShared = meshes.find((m) => m !== protectedMesh && m.material === sharedMat);
  assert.ok(mergedShared, 'Merged shared-material mesh should exist');
  assert.notEqual(mergedShared.geometry.userData.sharedCached, true, 'Merged geometry must remain disposable');
});

test('TerrainReactionController tracks tight active XZ bounds across craters, waves, rubble, and reset', () => {
  const controller = new TerrainReactionController();
  const bounds = controller.uniforms.uTerrainModActiveBounds.value;
  assert.ok(bounds.x > bounds.z, 'Initial bounds should start disabled (minX > maxX)');

  controller.trigger({
    kind: 'explosion',
    x: 12,
    z: 2,
    radius: 4.0,
    depth: 0.5,
    rimHeight: 0.25,
    waveAmplitude: 0.2,
    waveRadius: 15,
    waveDuration: 0.5,
  });

  assert.ok(bounds.x <= bounds.z, 'Triggering explosion must enable active bounds');
  assert.ok(bounds.x <= -3 && bounds.z >= 27, 'Active bounds must enclose traveling wave outer envelope');
  assert.ok(bounds.y <= -13 && bounds.w >= 17, 'Active Z bounds must enclose wave radius');

  controller.step(0.6);
  // Wave expired: bounds shrink to crater envelope (around x=12 +/- 4.0*1.45)
  assert.ok(bounds.x > 4 && bounds.z < 20, `Expected wave-free bounds around crater, got (${bounds.x}, ${bounds.z})`);

  controller.stampRubble(-10, -4, 1.5, 0.2);
  assert.ok(bounds.x <= -11.5 && bounds.y <= -5.5, 'Stamping rubble must expand bounds to cover rubble patch');

  controller.reset();
  assert.ok(bounds.x > bounds.z, 'Resetting controller must disable bounds early-out again');
});

test('stepPhysicsWorld wakeEpoch broadphase cache wakes sleeping stacks and handles beam splits seamlessly', () => {
  const world = createPhysicsWorld(-19.5);
  world.simTime = 1.2;

  const leftPost = createBlockBody('pL', 8.3, 1.0, 0, 0.7, 2.0, 0.9, 'stone');
  const rightPost = createBlockBody('pR', 11.7, 1.0, 0, 0.7, 2.0, 0.9, 'stone');
  const topBeam = createBlockBody('beam1', 10.0, 2.3, 0, 4.2, 0.6, 0.9, 'wood');
  const glassPane = createBlockBody('glass1', 6.5, 1.2, 0, 0.45, 2.4, 1.4, 'glass');
  world.bodies.push(leftPost, rightPost, topBeam, glassPane);
  buildStructuralJoints(world);

  // Step while sleeping — nothing collapses
  for (let i = 0; i < 10; i++) {
    stepPhysicsWorld(world, 1 / 60);
  }
  assert.equal(glassPane.alive, true);
  assert.equal(topBeam.isSleeping, true);

  // Fire fast bird through glass pane onto top beam
  const bird = createBirdBody('b1', 'yellow', 4.8, 1.8, 0);
  bird.launched = true;
  bird.velocity = { x: 24, y: 1.5, z: 0 };
  world.bodies.push(bird);

  let splitSpawned = false;
  for (let i = 0; i < 45; i++) {
    const evs = stepPhysicsWorld(world, 1 / 60);
    if (evs.some((e) => e.type === 'beam_split')) {
      splitSpawned = true;
    }
  }

  assert.equal(glassPane.alive, false, 'Bird should wake and shatter glass pane despite initial sleep state');
  assert.ok(leftPost.isSleeping === false || rightPost.isSleeping === false || splitSpawned, 'Impact must wake sleeping tower structure');
});
