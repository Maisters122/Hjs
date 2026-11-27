import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildFractureBufferGeometry,
  clipConvexPolyhedron,
  clipPolygon2D,
  computePartialCleavage,
  createArchitecturalTrimVariants,
  createBoxPolyhedron,
  createIronHardwareVariants,
  createSecondaryDebrisVariants,
  createSoilClodVariants,
  generateFractureData,
  subdivideChunkByPlane,
} from './fracture';

test('clipPolygon2D clips square cleanly against diagonal half-plane', () => {
  const rect = [
    { u: -1, v: -1 },
    { u: 1, v: -1 },
    { u: 1, v: 1 },
    { u: -1, v: 1 },
  ];
  const clipped = clipPolygon2D(rect, Math.SQRT1_2, Math.SQRT1_2, 0);
  assert.equal(clipped.length, 3, 'Diagonal clip through origin should produce a triangle');
  for (const pt of clipped) {
    assert.ok(Number.isFinite(pt.u) && Number.isFinite(pt.v));
    assert.ok(pt.u * Math.SQRT1_2 + pt.v * Math.SQRT1_2 <= 1e-4);
  }
});

test('clipConvexPolyhedron splits box and creates distinct inner cap face', () => {
  const box = createBoxPolyhedron(1, 0.5, 0.5);
  const half = clipConvexPolyhedron(box, { x: 1, y: 0.25, z: 0 }, 0, true);
  assert.ok(half && half.length >= 5, 'Clipped polyhedron should have >= 5 faces');
  const innerFaces = half!.filter((f) => f.isInner);
  assert.equal(innerFaces.length, 1, 'Exactly one newly cleaved inner cap face should be marked');
});

test('generateFractureData creates irregular Voronoi chunks with inner faces for wood, stone, and glass', () => {
  const cases: Array<{
    material: 'wood' | 'stone' | 'glass';
    halfExtents: { x: number; y: number; z: number };
    impact: { x: number; y: number; z: number };
    minPieces: number;
  }> = [
    {
      material: 'wood',
      halfExtents: { x: 1.5, y: 0.24, z: 0.35 },
      impact: { x: -0.9, y: 0.1, z: 0 },
      minPieces: 5,
    },
    {
      material: 'stone',
      halfExtents: { x: 0.55, y: 1.1, z: 0.55 },
      impact: { x: -0.45, y: 0.2, z: 0.1 },
      minPieces: 5,
    },
    {
      material: 'glass',
      halfExtents: { x: 0.22, y: 1.1, z: 1.0 },
      impact: { x: -0.1, y: 0.3, z: -0.2 },
      minPieces: 6,
    },
  ];

  for (const c of cases) {
    const pieces = generateFractureData(c.halfExtents, c.material, c.impact, 42);
    assert.ok(
      pieces.length >= c.minPieces,
      `Expected >= ${c.minPieces} pieces for ${c.material}, got ${pieces.length}`,
    );

    let hasInnerFaceVerts = false;
    let hasOuterFaceVerts = false;
    let hasNonNan = true;
    let minImpDist = Infinity;
    let maxImpDist = 0;

    for (const p of pieces) {
      assert.ok(p.positions.length >= 12);
      assert.equal(p.positions.length, p.normals.length);
      assert.equal(p.uvs.length * 3, p.positions.length * 2);
      assert.equal(p.innerMask.length * 3, p.positions.length);

      for (let i = 0; i < p.positions.length; i++) {
        if (!Number.isFinite(p.positions[i]) || !Number.isFinite(p.normals[i])) {
          hasNonNan = false;
        }
      }
      for (let i = 0; i < p.innerMask.length; i++) {
        if (p.innerMask[i] > 0.5) hasInnerFaceVerts = true;
        else hasOuterFaceVerts = true;
      }

      minImpDist = Math.min(minImpDist, p.distanceFromImpact);
      maxImpDist = Math.max(maxImpDist, p.distanceFromImpact);
    }

    assert.ok(hasNonNan, `${c.material} fracture vertices must all be finite`);
    assert.ok(hasInnerFaceVerts, `${c.material} pieces must tag newly broken internal faces`);
    assert.ok(hasOuterFaceVerts, `${c.material} pieces must retain exterior faces`);
    assert.ok(maxImpDist > minImpDist, `${c.material} pieces should span away from impact site`);
  }
});

test('createSecondaryDebrisVariants produces 4 non-indexed sculpted geometries per material', () => {
  for (const mat of ['wood', 'stone', 'glass', 'metal'] as const) {
    const variants = createSecondaryDebrisVariants(mat, 4);
    assert.equal(variants.length, 4, `Expected 4 variants for ${mat}`);
    for (const geo of variants) {
      assert.equal(geo.index, null, `${mat} variant must be non-indexed for StaticMergedDemolitionLayer`);
      const pos = geo.attributes.position;
      const nrm = geo.attributes.normal;
      const inner = geo.attributes.aInnerFace;
      assert.ok(pos && pos.count >= 12, `${mat} variant must have rich geometry vertices`);
      assert.ok(nrm && nrm.count === pos.count, `${mat} variant must have normals`);
      assert.ok(inner && inner.count === pos.count, `${mat} variant must include aInnerFace`);
      for (let i = 0; i < pos.count * 3; i++) {
        assert.ok(Number.isFinite(pos.array[i]) && Number.isFinite(nrm.array[i]));
      }
      geo.dispose();
    }
  }
});

test('createSoilClodVariants and createIronHardwareVariants produce valid non-indexed sculpted meshes', () => {
  const clods = createSoilClodVariants(4);
  assert.equal(clods.length, 4);
  for (const geo of clods) {
    assert.equal(geo.index, null, 'Soil clod geometry must be non-indexed');
    const pos = geo.attributes.position;
    const inner = geo.attributes.aInnerFace;
    assert.ok(pos && pos.count >= 60, 'Soil clod must have subdivided organic relief');
    assert.ok(inner && inner.count === pos.count, 'Soil clod must classify top turf crust vs torn soil');
    geo.computeBoundingBox();
    const bb = geo.boundingBox!;
    const w = bb.max.x - bb.min.x;
    const h = bb.max.y - bb.min.y;
    const d = bb.max.z - bb.min.z;
    assert.ok(h < Math.max(w, d) * 0.92, `Soil clod should read as torn slab/wedge rather than sphere (h=${h}, w=${w}, d=${d})`);
    geo.dispose();
  }

  const brackets = createIronHardwareVariants(3);
  assert.equal(brackets.length, 3);
  for (const geo of brackets) {
    assert.equal(geo.index, null, 'Iron bracket geometry must be non-indexed');
    const pos = geo.attributes.position;
    const inner = geo.attributes.aInnerFace;
    assert.ok(pos && pos.count >= 24, 'Iron hardware bracket must have beveled sculpted detail');
    assert.ok(inner && inner.count === pos.count);
    geo.dispose();
  }

  // Verify stone fracture pieces carry rich multi-ring cleavage facets (>= 70 verts total across pieces)
  const stonePieces = generateFractureData({ x: 0.7, y: 1.2, z: 0.7 }, 'stone', { x: -0.4, y: 0.1, z: 0 }, 99);
  const totalStoneVerts = stonePieces.reduce((acc, p) => acc + p.positions.length / 3, 0);
  assert.ok(totalStoneVerts >= 220, `Expected high-facet multi-ring stone fracture mesh, got ${totalStoneVerts} verts`);
});

test('fracture pieces include convex hull contactPoints and computePartialCleavage handles chip vs beam split', () => {
  const pieces = generateFractureData({ x: 0.8, y: 0.6, z: 0.6 }, 'stone', { x: -0.5, y: 0.1, z: 0 }, 17);
  for (const p of pieces) {
    assert.ok(Array.isArray(p.contactPoints) && p.contactPoints.length >= 4, 'Every Voronoi piece needs >= 4 hull contactPoints');
    for (const pt of p.contactPoints) {
      assert.ok(Number.isFinite(pt.x) && Number.isFinite(pt.y) && Number.isFinite(pt.z));
    }
  }

  // Stubby stone masonry block -> 'chip' spalling
  const chipRes = computePartialCleavage(
    { x: 0.65, y: 0.65, z: 0.65 },
    'stone',
    { x: -0.62, y: 0.25, z: 0.1 },
    { x: 1, y: -0.1, z: 0 },
    0.72,
    31,
  );
  assert.ok(chipRes, 'Stubby stone block impact should produce cleavage result');
  assert.equal(chipRes!.kind, 'chip');
  assert.ok(
    chipRes!.survivorA.volumeRatio >= 0.42 && chipRes!.survivorA.volumeRatio <= 0.88,
    `Expected sturdy core volumeRatio in [0.42..0.88], got ${chipRes!.survivorA.volumeRatio}`,
  );
  assert.ok(chipRes!.detachedPieces.length >= 1, 'Chip mode should spawn detached spall shard(s)');

  // Elongated wood beam -> 'split' into survivorA + survivorB + seam shards
  const splitRes = computePartialCleavage(
    { x: 2.1, y: 0.3, z: 0.4 },
    'wood',
    { x: 0.15, y: 0.28, z: 0 },
    { x: 0, y: -1, z: 0 },
    0.85,
    47,
  );
  assert.ok(splitRes, 'Elongated beam center hit should produce split result');
  assert.equal(splitRes!.kind, 'split');
  assert.ok(splitRes!.survivorB, 'Split mode must provide survivorB half-beam');
  assert.ok(splitRes!.survivorA.halfExtents.x < 1.8 && splitRes!.survivorB!.halfExtents.x < 1.8);
});

test('generateFractureData uses torn-metal shearing for metal and createSecondaryDebrisVariants scales to 14 distinct shapes', () => {
  const metalPieces = generateFractureData(
    { x: 1.4, y: 0.28, z: 0.85 },
    'metal',
    { x: -0.2, y: 0.12, z: 0.1 },
    73,
  );
  assert.ok(metalPieces.length >= 4, `Expected >= 4 torn metal plates/strips, got ${metalPieces.length}`);
  let hasInner = false;
  for (const p of metalPieces) {
    assert.ok(p.positions.length >= 18);
    assert.ok(p.contactPoints.length >= 4);
    for (let i = 0; i < p.positions.length; i++) {
      assert.ok(Number.isFinite(p.positions[i]) && Number.isFinite(p.normals[i]));
    }
    for (let i = 0; i < p.innerMask.length; i++) {
      if (p.innerMask[i] > 0.5) hasInner = true;
    }
  }
  assert.ok(hasInner, 'Torn metal pieces should tag sheared interior edge faces');

  for (const mat of ['wood', 'stone', 'glass', 'metal'] as const) {
    const variants14 = createSecondaryDebrisVariants(mat, 14);
    assert.equal(variants14.length, 14, `Expected 14 distinct variants for ${mat}`);
    const vertCounts = new Set<number>();
    for (const geo of variants14) {
      assert.equal(geo.index, null);
      assert.ok(geo.attributes.position.count >= 12);
      vertCounts.add(geo.attributes.position.count);
      geo.dispose();
    }
    assert.ok(vertCounts.size >= 2 || mat === 'glass', `Expected multi-archetype diversity for ${mat}`);
  }
});

test('role-aware fracture generates plank strips for decks/roofs, slats for crates, masonry courses for walls, and flat XZ secondary variants', () => {
  const deckPieces = generateFractureData(
    { x: 1.8, y: 0.22, z: 1.4 },
    'wood',
    { x: -0.2, y: 0.1, z: 0.1 },
    101,
    'deck_wood',
  );
  assert.ok(deckPieces.length >= 6, `Expected >= 6 plank pieces for deck_wood, got ${deckPieces.length}`);
  for (const p of deckPieces) {
    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 1; i < p.positions.length; i += 3) {
      minY = Math.min(minY, p.positions[i]);
      maxY = Math.max(maxY, p.positions[i]);
    }
    assert.ok(
      maxY - minY <= 0.62,
      `Deck plank piece must stay flat plank height (<=0.62m), got ${(maxY - minY).toFixed(3)}m`,
    );
  }

  const cratePieces = generateFractureData(
    { x: 0.75, y: 0.75, z: 0.75 },
    'wood',
    { x: -0.5, y: 0.1, z: 0 },
    202,
    'crate',
  );
  assert.ok(cratePieces.length >= 6, `Expected >= 6 slat pieces for crate, got ${cratePieces.length}`);

  const wallPieces = generateFractureData(
    { x: 0.65, y: 1.6, z: 1.2 },
    'stone',
    { x: -0.4, y: 0.2, z: 0.1 },
    303,
    'wall_stone',
  );
  assert.ok(wallPieces.length >= 6, `Expected >= 6 masonry courses for wall_stone, got ${wallPieces.length}`);

  for (const mat of ['wood', 'stone', 'glass', 'metal'] as const) {
    const variants = createSecondaryDebrisVariants(mat, 4);
    for (const geo of variants) {
      geo.computeBoundingBox();
      const bb = geo.boundingBox!;
      const dx = bb.max.x - bb.min.x;
      const dy = bb.max.y - bb.min.y;
      const dz = bb.max.z - bb.min.z;
      assert.ok(
        dy <= Math.max(dx, dz) * 0.85 + 0.01,
        `Secondary ${mat} variant should lie flat in XZ (dy=${dy.toFixed(3)}, dx=${dx.toFixed(3)}, dz=${dz.toFixed(3)})`,
      );
      geo.dispose();
    }
  }
});

test('subdivideChunkByPlane splits chunk polyhedra, createArchitecturalTrimVariants builds 4 non-indexed trims, and buildFractureBufferGeometry encodes aChunkFX', () => {
  const pieces = generateFractureData({ x: 0.9, y: 0.7, z: 0.7 }, 'stone', { x: -0.4, y: 0.1, z: 0 }, 55);
  const largest = pieces.reduce((best, cur) =>
    cur.positions.length > best.positions.length ? cur : best,
  );
  assert.ok(largest.polyFaces && largest.polyFaces.length >= 4, 'FracturePieceData should preserve polyFaces');

  const split = subdivideChunkByPlane(largest.polyFaces!, largest.halfExtents, 'stone', 19);
  assert.ok(split, 'subdivideChunkByPlane should split chunk into two pieces');
  for (const child of split!) {
    assert.ok(child.positions.length >= 12);
    assert.ok(child.contactPoints.length >= 4);
    assert.ok(child.polyFaces && child.polyFaces.length >= 4);
    for (let i = 0; i < child.positions.length; i++) {
      assert.ok(Number.isFinite(child.positions[i]) && Number.isFinite(child.normals[i]));
    }
  }

  const trims = createArchitecturalTrimVariants();
  for (const [name, geo] of Object.entries(trims)) {
    assert.equal(geo.index, null, `${name} trim geometry must be non-indexed`);
    const pos = geo.attributes.position;
    const uv = geo.attributes.uv;
    const inner = geo.attributes.aInnerFace;
    const fx = geo.attributes.aChunkFX;
    assert.ok(pos && pos.count >= 12, `${name} should have sculpted vertices`);
    assert.ok(uv && uv.count === pos.count, `${name} should have UVs`);
    assert.ok(inner && inner.count === pos.count, `${name} should have aInnerFace`);
    assert.ok(fx && fx.count === pos.count, `${name} should have aChunkFX`);
    geo.dispose();
  }

  const modes: Array<['blast' | 'lightning' | 'void', number]> = [
    ['blast', 1],
    ['lightning', 2],
    ['void', 3],
  ];
  for (const [mode, code] of modes) {
    const geo = buildFractureBufferGeometry(largest, 0.9, mode, { x: -0.3, y: 0.1, z: 0 });
    const fx = geo.attributes.aChunkFX;
    assert.ok(fx && fx.count === largest.positions.length / 3);
    let maxScorch = 0;
    for (let i = 0; i < fx.count; i++) {
      const s = fx.getX(i);
      const m = fx.getY(i);
      assert.ok(Number.isFinite(s) && s >= 0 && s <= 1);
      assert.equal(m, code);
      if (s > maxScorch) maxScorch = s;
    }
    assert.ok(maxScorch > 0.25, `Expected non-zero baked vertex scorch for ${mode}`);
    geo.dispose();
  }
});

test('glass fracture produces dense inner impact rosette shards and non-glass Voronoi rejects ultra-thin slivers', () => {
  const glassShards = generateFractureData(
    { x: 0.2, y: 1.1, z: 1.0 },
    'glass',
    { x: 0, y: 0.2, z: 0.1 },
    88,
  );
  assert.ok(glassShards.length >= 10, `Expected dense rosette + radial glass shards, got ${glassShards.length}`);
  assert.ok(
    glassShards.some((p) => p.distanceFromImpact < 0.35),
    'Glass fracture should generate fine inner rosette shards close to impact point',
  );

  const stoneChunks = generateFractureData(
    { x: 0.9, y: 1.3, z: 0.8 },
    'stone',
    { x: -0.35, y: 0.1, z: 0 },
    123,
  );
  assert.ok(stoneChunks.length >= 5);
  for (const p of stoneChunks) {
    const minHalf = Math.min(p.halfExtents.x, p.halfExtents.y, p.halfExtents.z);
    assert.ok(minHalf >= 0.0319, `Non-glass Voronoi piece min halfExtent should be >= 0.032, got ${minHalf}`);
  }
});

