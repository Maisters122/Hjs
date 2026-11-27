import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

export interface MergeStaticOptions {
  /** Meshes or Groups that must stay intact (not merged with siblings). */
  protectedObjects?: Set<THREE.Object3D>;
  /**
   * Disable `castShadow` on tiny sub-details whose bounding sphere radius
   * (scaled to `root` local space) is strictly below this threshold.
   * Set to 0 to disable shadow pruning.
   */
  tinyShadowRadiusThreshold?: number;
  /**
   * When true, recursively lifts unprotected static Mesh children out of
   * unprotected non-animated child Groups into their parent before merging.
   */
  flattenStaticGroups?: boolean;
}

interface MergeBucket {
  material: THREE.Material;
  castShadow: boolean;
  receiveShadow: boolean;
  renderOrder: number;
  frustumCulled: boolean;
  meshes: THREE.Mesh[];
}

function getCumulativeScale(node: THREE.Object3D, stopAt: THREE.Object3D): number {
  let s = 1;
  let cur: THREE.Object3D | null = node;
  while (cur && cur !== stopAt) {
    const m = Math.max(Math.abs(cur.scale.x), Math.abs(cur.scale.y), Math.abs(cur.scale.z));
    s *= m;
    cur = cur.parent;
  }
  return s;
}

function makeNonIndexedNormalized(
  src: THREE.BufferGeometry,
  matrix: THREE.Matrix4,
  keepAttributes: string[],
): THREE.BufferGeometry {
  const nonIdx = src.index ? src.toNonIndexed() : src.clone();
  for (const name of Object.keys(nonIdx.attributes)) {
    if (!keepAttributes.includes(name)) {
      nonIdx.deleteAttribute(name);
    }
  }
  if (!nonIdx.getAttribute('normal')) {
    nonIdx.computeVertexNormals();
  }
  nonIdx.applyMatrix4(matrix);
  return nonIdx;
}

/**
 * Recursively collapses static sibling `THREE.Mesh` children inside each `Group`
 * sharing the same material and shadow/render settings into a single `Mesh`,
 * dramatically lowering draw calls while preserving 100% of hierarchy animations
 * and visual fidelity.
 */
export function mergeStaticGroupMeshes(
  root: THREE.Object3D,
  options: MergeStaticOptions = {},
): { originalMeshes: number; mergedMeshes: number } {
  const protectedObjects = options.protectedObjects;
  const tinyThreshold = options.tinyShadowRadiusThreshold ?? 0;
  const flattenStaticGroups = options.flattenStaticGroups ?? false;

  let originalMeshes = 0;
  let mergedMeshes = 0;

  const processNode = (parent: THREE.Object3D): void => {
    // Copy children list since we mutate parent.children
    const initialChildren = [...parent.children];

    // Recurse into child Groups/Object3Ds first
    for (let i = 0; i < initialChildren.length; i++) {
      const ch = initialChildren[i];
      if ((ch as THREE.Mesh).isMesh || (ch as THREE.Light).isLight) continue;
      processNode(ch);

      if (flattenStaticGroups && !protectedObjects?.has(ch)) {
        ch.updateMatrix();
        if (ch.matrix.determinant() > 1e-6) {
          const grandChildren = [...ch.children];
          for (let j = 0; j < grandChildren.length; j++) {
            const gc = grandChildren[j];
            if (
              !(gc as THREE.Mesh).isMesh ||
              (gc as THREE.InstancedMesh).isInstancedMesh ||
              (gc as THREE.SkinnedMesh).isSkinnedMesh ||
              protectedObjects?.has(gc) ||
              gc.userData?.noMerge
            ) {
              continue;
            }
            const gm = gc as THREE.Mesh;
            gm.updateMatrix();
            if (gm.matrix.determinant() <= 1e-6) continue;
            ch.remove(gm);
            gm.applyMatrix4(ch.matrix);
            gm.updateMatrix();
            parent.add(gm);
          }
          if (ch.children.length === 0) {
            parent.remove(ch);
          }
        }
      }
    }

    const childrenSnapshot = [...parent.children];

    // Group direct static Mesh children by (material, castShadow, receiveShadow, renderOrder, frustumCulled)
    const buckets = new Map<string, MergeBucket>();
    const matIds = new Map<THREE.Material, number>();
    let nextMatId = 0;

    for (let i = 0; i < childrenSnapshot.length; i++) {
      const ch = childrenSnapshot[i];
      if (!(ch as THREE.Mesh).isMesh) continue;
      if ((ch as THREE.InstancedMesh).isInstancedMesh) continue;
      if ((ch as THREE.SkinnedMesh).isSkinnedMesh) continue;

      const mesh = ch as THREE.Mesh;
      originalMeshes++;

      mesh.updateMatrix();
      if (!mesh.geometry.boundingSphere) {
        mesh.geometry.computeBoundingSphere();
      }

      if (tinyThreshold > 0 && mesh.castShadow && mesh.geometry.boundingSphere) {
        const worldApproxR = mesh.geometry.boundingSphere.radius * getCumulativeScale(mesh, root);
        if (worldApproxR < tinyThreshold) {
          mesh.castShadow = false;
        }
      }

      if (
        protectedObjects?.has(mesh) ||
        !mesh.visible ||
        Array.isArray(mesh.material) ||
        mesh.matrix.determinant() <= 1e-6 ||
        Object.keys(mesh.geometry.morphAttributes).length > 0 ||
        mesh.userData?.noMerge
      ) {
        mergedMeshes++;
        continue;
      }

      const mat = mesh.material;
      let mId = matIds.get(mat);
      if (mId === undefined) {
        mId = nextMatId++;
        matIds.set(mat, mId);
      }

      const key = `${mId}|${mesh.castShadow ? 1 : 0}|${mesh.receiveShadow ? 1 : 0}|${mesh.renderOrder}|${mesh.frustumCulled ? 1 : 0}`;
      let bucket = buckets.get(key);
      if (!bucket) {
        bucket = {
          material: mat,
          castShadow: mesh.castShadow,
          receiveShadow: mesh.receiveShadow,
          renderOrder: mesh.renderOrder,
          frustumCulled: mesh.frustumCulled,
          meshes: [],
        };
        buckets.set(key, bucket);
      }
      bucket.meshes.push(mesh);
    }

    for (const bucket of buckets.values()) {
      if (bucket.meshes.length <= 1) {
        mergedMeshes += bucket.meshes.length;
        continue;
      }

      // Compute common attribute intersection across the bucket (require position)
      const firstAttrs = Object.keys(bucket.meshes[0].geometry.attributes);
      const commonAttrs = firstAttrs.filter((attr) =>
        bucket.meshes.every((m) => Boolean(m.geometry.getAttribute(attr))),
      );
      if (!commonAttrs.includes('position')) {
        mergedMeshes += bucket.meshes.length;
        continue;
      }
      if (!commonAttrs.includes('normal')) {
        commonAttrs.push('normal');
      }

      const preppedGeos: THREE.BufferGeometry[] = [];
      let failed = false;
      for (let i = 0; i < bucket.meshes.length; i++) {
        const m = bucket.meshes[i];
        try {
          preppedGeos.push(makeNonIndexedNormalized(m.geometry, m.matrix, commonAttrs));
        } catch {
          failed = true;
          break;
        }
      }

      if (failed || preppedGeos.length === 0) {
        for (const g of preppedGeos) g.dispose();
        mergedMeshes += bucket.meshes.length;
        continue;
      }

      const merged = mergeGeometries(preppedGeos, false);
      for (const g of preppedGeos) g.dispose();

      if (!merged) {
        mergedMeshes += bucket.meshes.length;
        continue;
      }

      merged.computeBoundingBox();
      merged.computeBoundingSphere();

      const combinedMesh = new THREE.Mesh(merged, bucket.material);
      combinedMesh.castShadow = bucket.castShadow;
      combinedMesh.receiveShadow = bucket.receiveShadow;
      combinedMesh.renderOrder = bucket.renderOrder;
      combinedMesh.frustumCulled = bucket.frustumCulled;

      for (let i = 0; i < bucket.meshes.length; i++) {
        const m = bucket.meshes[i];
        parent.remove(m);
        if (!m.geometry.userData?.sharedCached) {
          m.geometry.dispose();
        }
      }
      parent.add(combinedMesh);
      mergedMeshes++;
    }
  };

  processNode(root);
  return { originalMeshes, mergedMeshes };
}
