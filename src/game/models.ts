import * as THREE from 'three';
import type { BirdType, BlockMaterialType, PigVariant } from './types';
import type { TextureLibrary } from './textures';
import {
  buildCharacterRigForGame,
  type CharacterHeroRig,
  type EyeAnimState,
} from './characterModels';
import { mergeStaticGroupMeshes } from './meshMerge';
export { groundHeightAt } from './terrainMath';
export { buildEnvironment, type EnvironmentHandle } from './environment';

export interface SlingshotRig {
  group: THREE.Group;
  leftAnchor: THREE.Vector3;
  rightAnchor: THREE.Vector3;
  pouchGroup: THREE.Group;
  leftBand: THREE.Mesh;
  rightBand: THREE.Mesh;
  updateBands: (pouchWorldPos: THREE.Vector3, lookDir: THREE.Vector3) => void;
}

export interface BirdVisual {
  group: THREE.Group;
  fuseTip?: THREE.Mesh;
  fuseLight?: THREE.PointLight;
  heroRig: CharacterHeroRig;
  eyeAnim: EyeAnimState;
  baseRigScale: number;
  baseRigOffsetY: number;
}

export {
  ArchitecturalGeometryCache,
  FortressBatchManager,
  createArchitecturalMaterials as createBlockMaterials,
  createArchitecturalBlockVisual as createDetailedBlockVisual,
  createBeveledBlockGeometry,
  enhanceBlockMaterialWithDamage,
  inferBlockRole,
  type ArchitecturalMaterialSet as BlockMaterialSet,
  type DamageUniforms,
  type DetailedBlockVisual,
} from './architecture';

const sharedGeoCache = new Map<string, THREE.BufferGeometry>();
const sharedMatCache = new Map<string, THREE.Material>();

function getCachedGeometry(
  key: string,
  factory: () => THREE.BufferGeometry,
): THREE.BufferGeometry {
  let geo = sharedGeoCache.get(key);
  if (!geo) {
    geo = factory();
    geo.computeBoundingBox();
    geo.computeBoundingSphere();
    geo.userData.sharedCached = true;
    sharedGeoCache.set(key, geo);
  }
  return geo;
}

function getCachedMaterial<T extends THREE.Material>(key: string, factory: () => T): T {
  let mat = sharedMatCache.get(key) as T | undefined;
  if (!mat) {
    mat = factory();
    mat.userData.sharedCached = true;
    sharedMatCache.set(key, mat);
  }
  return mat;
}

const CRACK_GLSL_HELPERS = /* glsl */ `
float hash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}

float fracNoise3(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  vec3 u = f * f * (3.0 - 2.0 * f);
  float n000 = hash31(i);
  float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
  float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
  float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
  float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
  float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
  float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
  float n111 = hash31(i + vec3(1.0, 1.0, 1.0));
  return mix(
    mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
    mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y),
    u.z
  );
}
`;

export function createFractureSurfaceMaterial(
  textures: TextureLibrary,
  materialType: BlockMaterialType,
  isSoftwareGl: boolean,
): THREE.MeshStandardMaterial {
  let mat: THREE.MeshStandardMaterial;
  if (materialType === 'glass') {
    mat = new THREE.MeshPhysicalMaterial({
      color: 0xcdebf8,
      map: textures.glass.map,
      roughnessMap: textures.glass.roughnessMap,
      normalMap: textures.glass.normalMap,
      normalScale: new THREE.Vector2(0.44, 0.44),
      roughness: 0.04,
      metalness: 0.05,
      ior: 1.52,
      reflectivity: 0.98,
      clearcoat: 1.0,
      clearcoatRoughness: 0.025,
      specularIntensity: 1.0,
      transmission: 0,
      thickness: 0,
      transparent: true,
      depthWrite: false,
      opacity: isSoftwareGl ? 0.68 : 0.56,
      envMapIntensity: 2.05,
      side: THREE.DoubleSide,
    });
  } else if (materialType === 'wood') {
    mat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: textures.wood.map,
      roughnessMap: textures.wood.roughnessMap,
      normalMap: textures.wood.normalMap,
      normalScale: new THREE.Vector2(1.05, 1.05),
      roughness: 0.86,
      metalness: 0.0,
      envMapIntensity: 0.36,
    });
  } else if (materialType === 'metal') {
    mat = new THREE.MeshStandardMaterial({
      color: 0xb6bec8,
      map: textures.iron.map,
      roughnessMap: textures.iron.roughnessMap,
      normalMap: textures.iron.normalMap,
      normalScale: new THREE.Vector2(1.15, 1.15),
      roughness: 0.38,
      metalness: 0.88,
      envMapIntensity: 1.25,
    });
  } else {
    mat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: textures.stone.map,
      roughnessMap: textures.stone.roughnessMap,
      normalMap: textures.stone.normalMap,
      normalScale: new THREE.Vector2(1.25, 1.25),
      roughness: 0.92,
      metalness: 0.02,
      envMapIntensity: 0.34,
    });
  }

  const typeCode =
    materialType === 'wood' ? 0 : materialType === 'stone' ? 1 : materialType === 'metal' ? 3 : 2;
  const survivorDamageUniform = { value: new THREE.Vector2(0, 0) };
  mat.userData.survivorDamageUniform = survivorDamageUniform;
  mat.customProgramCacheKey = () => `fracture-inner-v9-${typeCode}-${isSoftwareGl ? 'sw' : 'gpu'}`;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uSurvivorDamage = survivorDamageUniform;
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute float aInnerFace;
        attribute vec2 aChunkFX;
        varying float vInnerFace;
        varying vec2 vChunkFX;
        varying vec3 vFracLocalPos;
        varying vec3 vFracWorldPos;
        varying vec3 vFracVX;
        varying vec3 vFracVY;
        varying vec3 vFracVZ;
        #ifdef USE_INSTANCING
          attribute vec4 aDebrisWeather;
          varying vec4 vDebrisWeather;
        #endif`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vInnerFace = aInnerFace;
        vChunkFX = aChunkFX;
        #ifdef USE_INSTANCING
          vDebrisWeather = aDebrisWeather;
          vec3 qPos = floor(position * 220.0 + 0.5) / 220.0;
          float instJitter = fract(sin(dot(qPos, vec3(12.9898, 78.233, 37.719)) + float(gl_InstanceID) * 1.37 + aDebrisWeather.w * 19.3) * 43758.5453);
          vec3 pertDir = normalize(qPos + vec3(0.0013, 0.0029, 0.0017));
          transformed += pertDir * ((instJitter - 0.5) * 0.016);
        #endif
        vFracLocalPos = transformed;
        #ifdef USE_INSTANCING
          vFracWorldPos = (modelMatrix * instanceMatrix * vec4(transformed, 1.0)).xyz;
          mat3 fracVM = mat3(modelViewMatrix) * mat3(instanceMatrix);
        #else
          vFracWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
          mat3 fracVM = mat3(modelViewMatrix);
        #endif
        vFracVX = normalize(fracVM[0]);
        vFracVY = normalize(fracVM[1]);
        vFracVZ = normalize(fracVM[2]);`,
      );

    const innerColorPatch =
      typeCode === 0
        ? /* glsl */ `
          float wMicro = fracNoise3(vFracLocalPos * 26.0);
          float wStreak = fracNoise3(vec3(vFracLocalPos.x * 7.5, vFracLocalPos.y * 52.0, vFracLocalPos.z * 52.0));
          float wDust = smoothstep(0.58, 0.92, fracNoise3(vFracWorldPos * 3.4 + 2.1));
          float wMoss = smoothstep(0.60, 0.88, fracNoise3(vFracWorldPos * 1.8 + 1.3)) * smoothstep(0.95, 0.08, vFracWorldPos.y);
          // Weathering knots, outer mossy patina & blast grime
          diffuseColor.rgb *= (0.70 + wMicro * 0.34);
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.30, 0.25, 0.20), wDust * 0.26);
          if (vInnerFace <= 0.35) {
            diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.15, 0.21, 0.09), wMoss * 0.34);
          }
          if (vInnerFace > 0.35) {
            float ridgeNorm = clamp((vInnerFace - 0.58) / 0.42, 0.0, 1.0);
            float ridgeAO = mix(0.46, 1.12, ridgeNorm);
            float fiber = 0.64 + 0.48 * wStreak;
            float tipChar = smoothstep(0.60, 0.94, fracNoise3(vFracLocalPos * 12.0 + 4.3));
            vec3 heartWood = mix(vec3(0.60, 0.40, 0.21), vec3(0.32, 0.18, 0.085), wStreak);
            vec3 rawWood = heartWood * fiber * ridgeAO * (1.0 - tipChar * 0.32);
            diffuseColor.rgb = mix(diffuseColor.rgb, rawWood, clamp(vInnerFace * 0.95, 0.0, 1.0));
          }`
        : typeCode === 1
          ? /* glsl */ `
            float sCoarse = fracNoise3(vFracLocalPos * 15.0);
            float sGrit = fracNoise3(vFracLocalPos * 46.0);
            float sDust = smoothstep(0.55, 0.90, fracNoise3(vFracWorldPos * 2.8 + 5.7));
            float sMoss = smoothstep(0.54, 0.84, fracNoise3(vFracWorldPos * 1.45 + 3.1)) * smoothstep(1.15, 0.08, vFracWorldPos.y);
            // Pulverized mortar/stone flour & mineral aggregate across masonry rubble
            diffuseColor.rgb *= (0.76 + sCoarse * 0.34);
            diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.62, 0.58, 0.53), sDust * 0.26);
            if (vInnerFace <= 0.35) {
              diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.16, 0.24, 0.11), sMoss * 0.44);
            }
            if (vInnerFace > 0.35) {
              float ridgeNorm = clamp((vInnerFace - 0.58) / 0.42, 0.0, 1.0);
              float ridgeAO = mix(0.44, 1.14, ridgeNorm);
              float biotite = smoothstep(0.70, 0.90, fracNoise3(vFracLocalPos * 34.0 + 8.1));
              float mica = step(0.84, sGrit) * 0.18;
              float creviceDust = (1.0 - ridgeNorm) * 0.16;
              vec3 graniteBase = mix(vec3(0.58, 0.55, 0.51), vec3(0.24, 0.23, 0.22), biotite * 0.72);
              vec3 rawGranite = graniteBase * (0.72 + sGrit * 0.42) * ridgeAO + vec3(mica + creviceDust);
              diffuseColor.rgb = mix(diffuseColor.rgb, rawGranite, clamp(vInnerFace * 0.94, 0.0, 1.0));
            }`
          : typeCode === 3
            ? /* glsl */ `
              float mWear = fracNoise3(vFracLocalPos * 26.0);
              float mRust = smoothstep(0.56, 0.88, fracNoise3(vFracWorldPos * 4.2 + 7.2));
              float mCrease = smoothstep(0.55, 0.92, fracNoise3(vFracLocalPos * 18.0 + 3.4));
              diffuseColor.rgb *= mix(0.68, 0.96, mWear);
              diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.32, 0.17, 0.09), mRust * 0.48);
              if (vInnerFace > 0.25) {
                float shearStr = clamp(vInnerFace, 0.0, 1.0);
                float tempGrad = clamp(mWear * 0.8 + mCrease * 0.45, 0.0, 1.0);
                vec3 strawOx = vec3(0.72, 0.53, 0.24);
                vec3 violetOx = vec3(0.39, 0.27, 0.50);
                vec3 blueOx = vec3(0.22, 0.35, 0.52);
                vec3 temperTint = mix(strawOx, mix(violetOx, blueOx, smoothstep(0.42, 0.88, tempGrad)), smoothstep(0.14, 0.52, tempGrad));
                vec3 gunmetal = vec3(0.32, 0.35, 0.40) * (0.76 + mWear * 0.36);
                vec3 tornSteel = mix(gunmetal, temperTint * 0.88 + vec3(0.10), 0.58 * mCrease);
                diffuseColor.rgb = mix(diffuseColor.rgb, tornSteel, shearStr * 0.92);
              }`
            : /* glsl */ `
              float gDust = fracNoise3(vFracLocalPos * 30.0);
              float gCraze = smoothstep(0.78, 0.92, fracNoise3(vFracLocalPos * 52.0));
              if (vInnerFace > 0.35) {
                diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.92, 0.98, 1.0), 0.78);
                diffuseColor.a = max(diffuseColor.a, 0.94);
              } else {
                diffuseColor.rgb = mix(diffuseColor.rgb * (0.90 + gDust * 0.14), vec3(0.94, 0.99, 1.0), gCraze * 0.32);
              }`;

    const survivorCrackPatch =
      typeCode === 3
        ? ''
        : /* glsl */ `
          float survDmg = clamp(uSurvivorDamage.x, 0.0, 1.0);
          float crackLine = 0.0;
          if (survDmg > 0.05 && vInnerFace <= 0.35) {
            float cFieldA = abs(fracNoise3(vFracLocalPos * 9.5 + 1.7) - 0.5);
            float cFieldB = abs(fracNoise3(vFracLocalPos * 19.0 + 4.3) - 0.5);
            float width = mix(0.015, 0.085, survDmg);
            float netA = 1.0 - smoothstep(0.0, width, cFieldA);
            float netB = (1.0 - smoothstep(0.0, width * 0.82, cFieldB)) * smoothstep(0.32, 0.85, survDmg);
            crackLine = clamp(max(netA, netB * 0.88), 0.0, 1.0);
            vec3 crackDark = ${typeCode === 2 ? 'vec3(0.86, 0.97, 1.0)' : typeCode === 0 ? 'vec3(0.14, 0.09, 0.05)' : 'vec3(0.16, 0.15, 0.14)'};
            diffuseColor.rgb = mix(diffuseColor.rgb, crackDark, crackLine * ${typeCode === 2 ? '0.68' : '0.78'});
            ${typeCode === 2 ? 'diffuseColor.a = max(diffuseColor.a, crackLine * 0.88);' : ''}
          }`;

    const chunkFXColorPatch = /* glsl */ `
      float fxScorch = clamp(vChunkFX.x, 0.0, 1.0);
      if (fxScorch > 0.01) {
        float fxGrain = fracNoise3(vFracLocalPos * 16.0 + 3.7);
        float innerEdge = clamp((vInnerFace - 0.55) * 2.2, 0.0, 1.0);
        if (vChunkFX.y > 0.5 && vChunkFX.y < 1.5) {
          // Black Blast: radial soot charring + hot ember highlight on fractured edges
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.055, 0.05, 0.045), clamp(fxScorch * (0.62 + fxGrain * 0.35), 0.0, 0.86));
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.24, 0.10, 0.04), innerEdge * fxScorch * 0.42);
        } else if (vChunkFX.y >= 1.5 && vChunkFX.y < 2.5) {
          // Zeus Lightning: vitrified cyan fulgurite glaze along cleavage faces
          float lArc = smoothstep(0.55, 0.90, fracNoise3(vFracLocalPos * 22.0));
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.09, 0.11, 0.14), fxScorch * 0.58);
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.28, 0.80, 1.0), clamp((innerEdge * 0.65 + lArc * 0.6) * fxScorch, 0.0, 0.82));
        } else if (vChunkFX.y >= 2.5) {
          // Specter Void: obsidian & violet frost edge veins
          float vArc = smoothstep(0.50, 0.86, fracNoise3(vFracLocalPos * 18.0));
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.11, 0.075, 0.15), fxScorch * 0.62);
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.58, 0.34, 0.92), clamp((innerEdge * 0.55 + vArc * 0.6) * fxScorch, 0.0, 0.78));
        }
      }`;

    const groundContactPatch =
      typeCode === 2
        ? ''
        : /* glsl */ `
          float groundProx = smoothstep(0.38, 0.0, max(0.0, vFracWorldPos.y));
          float dirtSpeckle = fracNoise3(vFracWorldPos * 6.5 + 1.9);
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.26, 0.21, 0.16), groundProx * (0.16 + dirtSpeckle * 0.18));
          diffuseColor.rgb *= mix(1.0, 0.78, groundProx * 0.55);`;

    const innerRoughnessPatch =
      typeCode === 0
        ? `roughnessFactor = clamp(roughnessFactor + (vInnerFace > 0.35 ? 0.16 : 0.06) + crackLine * 0.18, 0.12, 1.0);`
        : typeCode === 1
          ? /* glsl */ `
            float sMicaGlint = vInnerFace > 0.35 ? step(0.84, fracNoise3(vFracLocalPos * 46.0)) * 0.38 : 0.0;
            roughnessFactor = clamp(roughnessFactor + (vInnerFace > 0.35 ? 0.10 : 0.05) + crackLine * 0.20 - sMicaGlint, 0.14, 1.0);`
          : typeCode === 3
            ? `if (vInnerFace > 0.25) { roughnessFactor = clamp(roughnessFactor - 0.14 + fracNoise3(vFracLocalPos * 24.0) * 0.18, 0.18, 0.68); }`
            : `if (vInnerFace > 0.35) { roughnessFactor = clamp(roughnessFactor + 0.18, 0.04, 0.44); }`;

    const innerNormalPatch =
      typeCode === 0
        ? /* glsl */ `
          if (vInnerFace > 0.30 || crackLine > 0.08) {
            float e = 0.022;
            vec3 sp = vec3(vFracLocalPos.x * 8.5, vFracLocalPos.y * 52.0, vFracLocalPos.z * 52.0);
            float h0 = fracNoise3(sp);
            vec3 gLocal = vec3(
              fracNoise3(sp + vec3(e, 0.0, 0.0)) - h0,
              fracNoise3(sp + vec3(0.0, e, 0.0)) - h0,
              fracNoise3(sp + vec3(0.0, 0.0, e)) - h0
            ) / e;
            vec3 gView = vFracVX * gLocal.x + vFracVY * gLocal.y + vFracVZ * gLocal.z;
            normal = normalize(normal - gView * (0.10 + crackLine * 0.16));
          }`
        : typeCode === 1
          ? /* glsl */ `
            float e = 0.026;
            vec3 sp = vFracLocalPos * 28.0;
            float h0 = fracNoise3(sp);
            vec3 gLocal = vec3(
              fracNoise3(sp + vec3(e, 0.0, 0.0)) - h0,
              fracNoise3(sp + vec3(0.0, e, 0.0)) - h0,
              fracNoise3(sp + vec3(0.0, 0.0, e)) - h0
            ) / e;
            vec3 gView = vFracVX * gLocal.x + vFracVY * gLocal.y + vFracVZ * gLocal.z;
            float str = (vInnerFace > 0.35 ? 0.16 : 0.07) + crackLine * 0.18;
            normal = normalize(normal - gView * str);`
          : typeCode === 3
            ? /* glsl */ `
              if (vInnerFace > 0.35) {
                float e = 0.022;
                vec3 sp = vFracLocalPos * 38.0;
                float h0 = fracNoise3(sp);
                vec3 gLocal = vec3(
                  fracNoise3(sp + vec3(e, 0.0, 0.0)) - h0,
                  fracNoise3(sp + vec3(0.0, e, 0.0)) - h0,
                  fracNoise3(sp + vec3(0.0, 0.0, e)) - h0
                ) / e;
                vec3 gView = vFracVX * gLocal.x + vFracVY * gLocal.y + vFracVZ * gLocal.z;
                normal = normalize(normal - gView * 0.075);
              }`
            : '';

    const glassEdgeFresnelPatch =
      typeCode === 2
        ? /* glsl */ `
          if (vInnerFace > 0.35) {
            float gFres = pow(1.0 - abs(dot(normalize(vViewPosition), normal)), 2.2);
            totalEmissiveRadiance += vec3(0.62, 0.90, 1.0) * (0.12 + gFres * 0.45);
          }`
        : '';

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec2 uSurvivorDamage;
        varying float vInnerFace;
        varying vec2 vChunkFX;
        varying vec3 vFracLocalPos;
        varying vec3 vFracWorldPos;
        varying vec3 vFracVX;
        varying vec3 vFracVY;
        varying vec3 vFracVZ;
        #ifdef USE_INSTANCING
          varying vec4 vDebrisWeather;
        #endif
        ${CRACK_GLSL_HELPERS}`,
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        ${innerColorPatch}
        ${survivorCrackPatch}
        ${chunkFXColorPatch}
        ${groundContactPatch}
        #ifdef USE_INSTANCING
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.56, 0.52, 0.46), clamp(vDebrisWeather.x * 0.42, 0.0, 0.55));
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.08, 0.075, 0.07), clamp(vDebrisWeather.y * 0.62, 0.0, 0.72));
          diffuseColor.rgb *= mix(1.0, 0.68, clamp(vDebrisWeather.z, 0.0, 1.0));
        #endif`,
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        ${innerRoughnessPatch}
        if (vChunkFX.x > 0.05) {
          if (vChunkFX.y >= 1.5 && vChunkFX.y < 2.5) {
            float ridgeG = clamp((vInnerFace - 0.5) * 2.0, 0.0, 1.0);
            roughnessFactor = clamp(mix(roughnessFactor, 0.14, ridgeG * vChunkFX.x * 0.8), 0.1, 1.0);
          } else {
            roughnessFactor = clamp(roughnessFactor + vChunkFX.x * 0.14, 0.06, 1.0);
          }
        }
        #ifdef USE_INSTANCING
          roughnessFactor = clamp(roughnessFactor + vDebrisWeather.x * 0.16 + vDebrisWeather.y * 0.20 - vDebrisWeather.z * 0.28, 0.06, 1.0);
        #endif`,
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
        ${innerNormalPatch}`,
      )
      .replace(
        '#include <emissivemap_fragment>',
        `#include <emissivemap_fragment>
        ${glassEdgeFresnelPatch}
        if (vChunkFX.x > 0.08 && vInnerFace > 0.55) {
          float heatPulse = max(clamp(uSurvivorDamage.y, 0.0, 1.0), 0.28);
          float ridgeEm = clamp((vInnerFace - 0.62) * 2.4, 0.0, 1.0) * vChunkFX.x * (0.85 + heatPulse * 1.15);
          if (vChunkFX.y > 0.5 && vChunkFX.y < 1.5) {
            totalEmissiveRadiance += vec3(0.95, 0.30, 0.05) * (ridgeEm * 0.28);
          } else if (vChunkFX.y >= 1.5 && vChunkFX.y < 2.5) {
            totalEmissiveRadiance += vec3(0.28, 0.82, 1.0) * (ridgeEm * 0.38);
          } else if (vChunkFX.y >= 2.5) {
            totalEmissiveRadiance += vec3(0.55, 0.28, 0.95) * (ridgeEm * 0.32);
          }
        }`,
      );
  };

  return mat;
}

export function createSoilClodMaterial(textures: TextureLibrary): THREE.MeshStandardMaterial {
  const mat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: textures.dirt.map,
    roughnessMap: textures.dirt.roughnessMap,
    normalMap: textures.dirt.normalMap,
    normalScale: new THREE.Vector2(1.55, 1.55),
    roughness: 0.94,
    metalness: 0.0,
    envMapIntensity: 0.24,
  });

  mat.customProgramCacheKey = () => 'soil-clod-pbr-v4';
  mat.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute float aInnerFace;
        varying float vSoilInner;
        varying vec3 vSoilLocal;
        varying vec3 vSoilWorld;
        varying vec3 vSoilVX;
        varying vec3 vSoilVY;
        varying vec3 vSoilVZ;
        #ifdef USE_INSTANCING
          attribute vec4 aDebrisWeather;
          varying vec4 vDebrisWeather;
        #endif`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        vSoilInner = aInnerFace;
        #ifdef USE_INSTANCING
          vDebrisWeather = aDebrisWeather;
          vec3 qPos = floor(position * 200.0 + 0.5) / 200.0;
          float instJitter = fract(sin(dot(qPos, vec3(12.9898, 78.233, 37.719)) + float(gl_InstanceID) * 1.71 + aDebrisWeather.w * 23.1) * 43758.5453);
          vec3 pertDir = normalize(qPos + vec3(0.0017, 0.0023, 0.0011));
          transformed += pertDir * ((instJitter - 0.5) * 0.022);
        #endif
        vSoilLocal = transformed;
        #ifdef USE_INSTANCING
          vSoilWorld = (modelMatrix * instanceMatrix * vec4(transformed, 1.0)).xyz;
          mat3 soilVM = mat3(modelViewMatrix) * mat3(instanceMatrix);
        #else
          vSoilWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;
          mat3 soilVM = mat3(modelViewMatrix);
        #endif
        vSoilVX = normalize(soilVM[0]);
        vSoilVY = normalize(soilVM[1]);
        vSoilVZ = normalize(soilVM[2]);`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        varying float vSoilInner;
        varying vec3 vSoilLocal;
        varying vec3 vSoilWorld;
        varying vec3 vSoilVX;
        varying vec3 vSoilVY;
        varying vec3 vSoilVZ;
        #ifdef USE_INSTANCING
          varying vec4 vDebrisWeather;
        #endif
        ${CRACK_GLSL_HELPERS}`,
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        float soilCrumb = fracNoise3(vSoilLocal * 28.0);
        float soilCoarse = fracNoise3(vSoilLocal * 11.0 + vSoilWorld * 0.7);
        float soilPebble = step(0.81, fracNoise3(vSoilLocal * 44.0));
        float rootStrand = smoothstep(0.68, 0.88, fracNoise3(vec3(vSoilLocal.x * 38.0, vSoilLocal.y * 14.0, vSoilLocal.z * 38.0)));
        diffuseColor.rgb *= (0.70 + soilCrumb * 0.44);
        // Embedded angular stone grit & pebbles inside excavated subsoil
        diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.48, 0.45, 0.41), soilPebble * 0.44);
        // Pale torn grass-root fibers along sheared rim faces
        diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.56, 0.45, 0.27), rootStrand * smoothstep(0.2, 0.75, vSoilInner) * 0.36);
        // Residual Alpine turf / scorched moss crust on intact top surface (low vSoilInner)
        float turfMask = (1.0 - smoothstep(0.08, 0.42, vSoilInner)) * smoothstep(0.32, 0.76, soilCoarse);
        diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(0.62, 0.84, 0.34), turfMask * 0.52);
        // Stratified dark damp humus/underside vs ochre clay crust
        diffuseColor.rgb *= mix(1.06, 0.68, smoothstep(0.28, 0.92, vSoilInner));
        #ifdef USE_INSTANCING
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.52, 0.47, 0.39), clamp(vDebrisWeather.x * 0.35, 0.0, 0.45));
          diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.07, 0.06, 0.055), clamp(vDebrisWeather.y * 0.66, 0.0, 0.74));
          diffuseColor.rgb *= mix(1.0, 0.72, clamp(vDebrisWeather.z, 0.0, 1.0));
        #endif`,
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        #ifdef USE_INSTANCING
          roughnessFactor = clamp(roughnessFactor + vDebrisWeather.x * 0.14 + vDebrisWeather.y * 0.18 - vDebrisWeather.z * 0.26, 0.28, 1.0);
        #endif`,
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
        {
          float e = 0.025;
          vec3 sp = vSoilLocal * 24.0;
          float h0 = fracNoise3(sp);
          vec3 gLocal = vec3(
            fracNoise3(sp + vec3(e, 0.0, 0.0)) - h0,
            fracNoise3(sp + vec3(0.0, e, 0.0)) - h0,
            fracNoise3(sp + vec3(0.0, 0.0, e)) - h0
          ) / e;
          vec3 gView = vSoilVX * gLocal.x + vSoilVY * gLocal.y + vSoilVZ * gLocal.z;
          normal = normalize(normal - gView * 0.18);
        }`,
      );
  };
  return mat;
}


function createEyeMesh(size: number, irisHex = 0x3b2210): THREE.Group {
  const eyeGroup = new THREE.Group();
  const sKey = size.toFixed(4);

  const scleraMat = getCachedMaterial(
    'eye-sclera',
    () =>
      new THREE.MeshStandardMaterial({
        color: 0xfbf9f2,
        roughness: 0.08,
        envMapIntensity: 1.2,
      }),
  );
  const limbalMat = getCachedMaterial(
    'eye-limbal',
    () =>
      new THREE.MeshStandardMaterial({
        color: 0x160e08,
        roughness: 0.08,
        envMapIntensity: 1.2,
      }),
  );
  const irisMat = getCachedMaterial(
    `eye-iris-${irisHex}`,
    () =>
      new THREE.MeshStandardMaterial({
        color: irisHex,
        roughness: 0.06,
        envMapIntensity: 1.25,
      }),
  );
  const pupilMat = getCachedMaterial(
    'eye-pupil',
    () => new THREE.MeshBasicMaterial({ color: 0x050507 }),
  );
  const glintMat = getCachedMaterial(
    'eye-glint',
    () => new THREE.MeshBasicMaterial({ color: 0xffffff }),
  );

  const sclera = new THREE.Mesh(
    getCachedGeometry(`eye-sclera-${sKey}`, () => new THREE.SphereGeometry(size, 18, 14)),
    scleraMat,
  );
  sclera.scale.set(0.85, 1.08, 0.72);
  eyeGroup.add(sclera);

  const limbal = new THREE.Mesh(
    getCachedGeometry(`eye-limbal-${sKey}`, () => new THREE.SphereGeometry(size * 0.62, 14, 12)),
    limbalMat,
  );
  limbal.position.set(size * 0.39, 0, 0);
  limbal.scale.set(0.54, 0.92, 0.92);
  eyeGroup.add(limbal);

  const iris = new THREE.Mesh(
    getCachedGeometry(`eye-iris-${sKey}`, () => new THREE.SphereGeometry(size * 0.54, 14, 12)),
    irisMat,
  );
  iris.position.set(size * 0.44, 0, 0);
  iris.scale.set(0.55, 0.9, 0.9);
  eyeGroup.add(iris);

  const pupil = new THREE.Mesh(
    getCachedGeometry(`eye-pupil-${sKey}`, () => new THREE.SphereGeometry(size * 0.33, 12, 10)),
    pupilMat,
  );
  pupil.position.set(size * 0.55, 0, 0);
  pupil.scale.set(0.5, 0.85, 0.85);
  eyeGroup.add(pupil);

  const glint = new THREE.Mesh(
    getCachedGeometry(`eye-glint-${sKey}`, () => new THREE.SphereGeometry(size * 0.13, 8, 8)),
    glintMat,
  );
  glint.position.set(size * 0.65, size * 0.24, size * 0.22);
  eyeGroup.add(glint);

  return eyeGroup;
}

export function createBirdModel(
  birdType: BirdType,
  radius: number,
  isSoftwareGl: boolean,
  shareAllMaterials = false,
): BirdVisual {
  const built = buildCharacterRigForGame(birdType, radius, isSoftwareGl, shareAllMaterials);
  return {
    group: built.group,
    heroRig: built.heroRig,
    eyeAnim: built.eyeAnim,
    baseRigScale: built.baseRigScale,
    baseRigOffsetY: built.baseRigOffsetY,
  };
}

export function createPigModel(radius: number, variant: PigVariant): THREE.Group {
  const group = new THREE.Group();
  const rKey = radius.toFixed(4);

  const skinBase = getCachedMaterial(
    'pig-skin',
    () =>
      new THREE.MeshStandardMaterial({
        color: 0x67c43e,
        roughness: 0.28,
        metalness: 0.03,
        envMapIntensity: 1.05,
      }),
  );
  const skinMat = skinBase.clone();
  skinMat.userData = {};

  const snoutBase = getCachedMaterial(
    'pig-snout',
    () =>
      new THREE.MeshStandardMaterial({
        color: 0x8ae05e,
        roughness: 0.24,
        metalness: 0.03,
        envMapIntensity: 1.05,
      }),
  );
  const snoutMat = snoutBase.clone();
  snoutMat.userData = {};

  const nostrilMat = getCachedMaterial(
    'pig-nostril',
    () =>
      new THREE.MeshStandardMaterial({
        color: 0x1e4a12,
        roughness: 0.85,
      }),
  );

  const body = new THREE.Mesh(
    getCachedGeometry(`pig-body-${rKey}`, () => new THREE.SphereGeometry(radius, 24, 20)),
    skinMat,
  );
  body.scale.set(1.04, 0.94, 1.04);
  body.castShadow = true;
  body.receiveShadow = false;
  group.add(body);

  const snout = new THREE.Mesh(
    getCachedGeometry(
      `pig-snout-${rKey}`,
      () => new THREE.CylinderGeometry(radius * 0.36, radius * 0.42, radius * 0.28, 18),
    ),
    snoutMat,
  );
  snout.rotation.z = Math.PI * 0.5;
  snout.position.set(-radius * 0.92, -radius * 0.06, 0);
  snout.scale.set(1.0, 1.0, 1.24);
  snout.castShadow = true;
  group.add(snout);

  const nosGeo = getCachedGeometry(
    `pig-nos-${rKey}`,
    () => new THREE.SphereGeometry(radius * 0.085, 10, 8),
  );
  const nosL = new THREE.Mesh(nosGeo, nostrilMat);
  nosL.position.set(-radius * 1.05, -radius * 0.03, -radius * 0.16);
  nosL.scale.set(0.4, 1.15, 0.85);
  group.add(nosL);

  const nosR = new THREE.Mesh(nosGeo, nostrilMat);
  nosR.position.set(-radius * 1.05, -radius * 0.03, radius * 0.16);
  nosR.scale.set(0.4, 1.15, 0.85);
  group.add(nosR);

  const eyeL = createEyeMesh(radius * 0.21, 0x2b3612);
  eyeL.position.set(-radius * 0.72, radius * 0.16, -radius * 0.44);
  eyeL.rotation.y = Math.PI - 0.32;
  group.add(eyeL);

  const eyeR = createEyeMesh(radius * 0.21, 0x2b3612);
  eyeR.position.set(-radius * 0.72, radius * 0.16, radius * 0.44);
  eyeR.rotation.y = Math.PI + 0.32;
  group.add(eyeR);

  const earGeo = getCachedGeometry(
    `pig-ear-${rKey}`,
    () => new THREE.CylinderGeometry(radius * 0.18, radius * 0.14, radius * 0.14, 14),
  );
  const earL = new THREE.Mesh(earGeo, skinMat);
  earL.position.set(-radius * 0.15, radius * 0.78, -radius * 0.62);
  earL.rotation.set(-0.45, 0.2, 0.35);
  group.add(earL);

  const earR = new THREE.Mesh(earGeo, skinMat);
  earR.position.set(-radius * 0.15, radius * 0.78, radius * 0.62);
  earR.rotation.set(0.45, -0.2, 0.35);
  group.add(earR);

  const tailMesh = new THREE.Mesh(
    getCachedGeometry(`pig-tail-${rKey}`, () => {
      const tailCurve = new THREE.CatmullRomCurve3([
        new THREE.Vector3(radius * 0.94, -radius * 0.1, 0),
        new THREE.Vector3(radius * 1.12, radius * 0.05, radius * 0.1),
        new THREE.Vector3(radius * 1.05, radius * 0.18, -radius * 0.06),
      ]);
      return new THREE.TubeGeometry(tailCurve, 10, radius * 0.05, 8, false);
    }),
    snoutMat,
  );
  group.add(tailMesh);

  if (variant === 'helmet') {
    const steelMat = getCachedMaterial(
      'pig-helmet-steel',
      () =>
        new THREE.MeshStandardMaterial({
          color: 0x6f7b87,
          roughness: 0.32,
          metalness: 0.86,
        }),
    );
    const dome = new THREE.Mesh(
      getCachedGeometry(
        `pig-helmet-dome-${rKey}`,
        () => new THREE.SphereGeometry(radius * 1.04, 20, 12, 0, Math.PI * 2, 0, Math.PI * 0.52),
      ),
      steelMat,
    );
    dome.position.y = radius * 0.12;
    dome.castShadow = true;
    group.add(dome);

    const rim = new THREE.Mesh(
      getCachedGeometry(
        `pig-helmet-rim-${rKey}`,
        () => new THREE.TorusGeometry(radius * 1.02, radius * 0.06, 10, 24),
      ),
      steelMat,
    );
    rim.rotation.x = Math.PI * 0.5;
    rim.position.y = radius * 0.15;
    group.add(rim);
  } else if (variant === 'king') {
    const goldMat = getCachedMaterial(
      'pig-crown-gold',
      () =>
        new THREE.MeshStandardMaterial({
          color: 0xf5bd2e,
          roughness: 0.2,
          metalness: 0.94,
        }),
    );
    const crownBand = new THREE.Mesh(
      getCachedGeometry(
        `pig-crown-band-${rKey}`,
        () => new THREE.CylinderGeometry(radius * 0.58, radius * 0.5, radius * 0.34, 18),
      ),
      goldMat,
    );
    crownBand.position.y = radius * 0.94;
    crownBand.castShadow = true;
    group.add(crownBand);

    const prongGeo = getCachedGeometry(
      `pig-crown-prong-${rKey}`,
      () => new THREE.ConeGeometry(radius * 0.12, radius * 0.28, 8),
    );
    for (let i = 0; i < 5; i++) {
      const ang = (i / 5) * Math.PI * 2;
      const prong = new THREE.Mesh(prongGeo, goldMat);
      prong.position.set(
        Math.cos(ang) * radius * 0.45,
        radius * 1.2,
        Math.sin(ang) * radius * 0.45,
      );
      group.add(prong);
    }

    const gem = new THREE.Mesh(
      getCachedGeometry(`pig-crown-gem-${rKey}`, () => new THREE.OctahedronGeometry(radius * 0.12, 0)),
      getCachedMaterial(
        'pig-crown-gem-mat',
        () =>
          new THREE.MeshPhysicalMaterial({
            color: 0xe6294b,
            roughness: 0.06,
            clearcoat: 1.0,
          }),
      ),
    );
    gem.position.set(-radius * 0.52, radius * 0.95, 0);
    group.add(gem);
  }

  mergeStaticGroupMeshes(group, {
    tinyShadowRadiusThreshold: radius * 0.25,
    flattenStaticGroups: true,
  });

  return group;
}

export function createSlingshotModel(
  origin: { x: number; y: number; z: number },
  textures: TextureLibrary,
): SlingshotRig {
  const group = new THREE.Group();
  group.position.set(origin.x, 0, origin.z);

  const woodMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: textures.slingshotWood.map,
    roughnessMap: textures.slingshotWood.roughnessMap,
    normalMap: textures.slingshotWood.normalMap,
    normalScale: new THREE.Vector2(0.46, 0.46),
    roughness: 0.82,
    metalness: 0.02,
  });

  const stoneMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: textures.stone.map,
    roughnessMap: textures.stone.roughnessMap,
    normalMap: textures.stone.normalMap,
    normalScale: new THREE.Vector2(0.9, 0.9),
    roughness: 0.88,
  });

  const leatherMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: textures.leather.map,
    roughnessMap: textures.leather.roughnessMap,
    normalMap: textures.leather.normalMap,
    normalScale: new THREE.Vector2(0.85, 0.85),
    roughness: 0.66,
  });

  const forgedIronMat = new THREE.MeshStandardMaterial({
    color: 0x272b32,
    roughness: 0.36,
    metalness: 0.88,
    envMapIntensity: 0.95,
  });

  const brassMat = new THREE.MeshStandardMaterial({
    color: 0xd9a84e,
    roughness: 0.24,
    metalness: 0.92,
    envMapIntensity: 1.05,
  });

  // 1. Two-tier carved stone & wrought-iron anchor plinth (grounded at y = 0)
  const plinthBase = new THREE.Mesh(new THREE.CylinderGeometry(1.25, 1.48, 0.24, 18), stoneMat);
  plinthBase.position.y = 0.12;
  plinthBase.receiveShadow = true;
  plinthBase.castShadow = true;
  group.add(plinthBase);

  const plinthCap = new THREE.Mesh(new THREE.CylinderGeometry(0.88, 1.12, 0.22, 16), stoneMat);
  plinthCap.position.y = 0.33;
  plinthCap.receiveShadow = true;
  plinthCap.castShadow = true;
  group.add(plinthCap);

  // Forged iron socket flange + 4 anchor bolts
  const baseCollar = new THREE.Mesh(new THREE.CylinderGeometry(0.46, 0.54, 0.2, 16), forgedIronMat);
  baseCollar.position.y = 0.5;
  baseCollar.castShadow = true;
  group.add(baseCollar);

  const boltGeo = new THREE.CylinderGeometry(0.055, 0.055, 0.12, 6);
  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * Math.PI * 2 + Math.PI * 0.25;
    const bolt = new THREE.Mesh(boltGeo, brassMat);
    bolt.position.set(Math.cos(a) * 0.42, 0.54, Math.sin(a) * 0.42);
    group.add(bolt);
  }

  // 2. Main carved walnut trunk
  const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.34, 1.75, 18), woodMat);
  trunk.position.y = 1.32;
  trunk.castShadow = true;
  trunk.receiveShadow = true;
  group.add(trunk);

  // Stitched leather grip wrap + brass binding rings
  const grip = new THREE.Mesh(new THREE.CylinderGeometry(0.285, 0.305, 0.78, 18), leatherMat);
  grip.position.y = 1.15;
  grip.castShadow = true;
  group.add(grip);

  const ringGeo = new THREE.TorusGeometry(0.295, 0.028, 8, 22);
  for (const ry of [0.76, 1.54]) {
    const ring = new THREE.Mesh(ringGeo, brassMat);
    ring.rotation.x = Math.PI * 0.5;
    ring.position.y = ry;
    group.add(ring);
  }

  // Forged iron Y-junction reinforcement yoke & rivets
  const yokeBand = new THREE.Mesh(new THREE.CylinderGeometry(0.29, 0.27, 0.32, 16), forgedIronMat);
  yokeBand.position.y = 1.98;
  yokeBand.castShadow = true;
  group.add(yokeBand);

  const rivetGeo = new THREE.SphereGeometry(0.036, 8, 8);
  for (let i = 0; i < 4; i++) {
    const ang = (i / 4) * Math.PI * 2;
    const rivet = new THREE.Mesh(rivetGeo, brassMat);
    rivet.position.set(Math.cos(ang) * 0.29, 1.98, Math.sin(ang) * 0.29);
    group.add(rivet);
  }

  // 3 & 4. Left & Right curved carved Y-fork branches (TubeGeometry)
  const leftForkCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 1.95, 0),
    new THREE.Vector3(0.05, 2.45, -0.58),
    new THREE.Vector3(0.0, 3.15, -0.92),
  ]);
  const leftFork = new THREE.Mesh(new THREE.TubeGeometry(leftForkCurve, 16, 0.17, 14, false), woodMat);
  leftFork.castShadow = true;
  group.add(leftFork);

  const rightForkCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 1.95, 0),
    new THREE.Vector3(0.05, 2.45, 0.58),
    new THREE.Vector3(0.0, 3.15, 0.92),
  ]);
  const rightFork = new THREE.Mesh(
    new THREE.TubeGeometry(rightForkCurve, 16, 0.17, 14, false),
    woodMat,
  );
  rightFork.castShadow = true;
  group.add(rightFork);

  // 5 & 6. Forged iron & brass fork ferrules + leather anchor collars
  for (const zSide of [-0.92, 0.92]) {
    const cap = new THREE.Mesh(new THREE.SphereGeometry(0.185, 14, 12), woodMat);
    cap.position.set(0, 3.16, zSide);
    group.add(cap);

    const ferrule = new THREE.Mesh(new THREE.CylinderGeometry(0.195, 0.195, 0.24, 16), brassMat);
    ferrule.position.set(0, 3.04, zSide);
    ferrule.castShadow = true;
    group.add(ferrule);

    const collar = new THREE.Mesh(new THREE.TorusGeometry(0.195, 0.032, 8, 18), forgedIronMat);
    collar.rotation.x = Math.PI * 0.5;
    collar.position.set(0, 2.93, zSide);
    group.add(collar);
  }

  // 7. Worn Stitched Leather Pouch (beveled ExtrudeGeometry)
  const pouchGroup = new THREE.Group();
  const pouchShape = new THREE.Shape();
  pouchShape.moveTo(-0.28, -0.22);
  pouchShape.quadraticCurveTo(0, -0.34, 0.28, -0.22);
  pouchShape.lineTo(0.32, 0.22);
  pouchShape.quadraticCurveTo(0, 0.34, -0.32, 0.22);
  pouchShape.closePath();
  const pouchGeo = new THREE.ExtrudeGeometry(pouchShape, {
    depth: 0.12,
    bevelEnabled: true,
    bevelThickness: 0.04,
    bevelSize: 0.04,
    bevelSegments: 2,
  });
  pouchGeo.center();
  const pouchMesh = new THREE.Mesh(pouchGeo, leatherMat);
  pouchMesh.rotation.y = Math.PI * 0.5;
  pouchMesh.castShadow = false;
  pouchGroup.add(pouchMesh);
  group.add(pouchGroup);

  // 8 & 9. Tensioned tanned-leather elastic bands
  const bandMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    map: textures.leather.map,
    roughnessMap: textures.leather.roughnessMap,
    roughness: 0.48,
    metalness: 0.04,
  });
  const bandGeo = new THREE.CylinderGeometry(0.068, 0.068, 1, 10);
  const leftBand = new THREE.Mesh(bandGeo, bandMat);
  leftBand.castShadow = false;
  const rightBand = new THREE.Mesh(bandGeo, bandMat);
  rightBand.castShadow = false;
  group.add(leftBand, rightBand);

  const leftAnchor = new THREE.Vector3(origin.x, 3.05, origin.z - 0.92);
  const rightAnchor = new THREE.Vector3(origin.x, 3.05, origin.z + 0.92);

  const upAxis = new THREE.Vector3(0, 1, 0);
  const tmpLocalPouch = new THREE.Vector3();
  const tmpLocalAnchor = new THREE.Vector3();
  const tmpDiff = new THREE.Vector3();
  const tmpQuat = new THREE.Quaternion();
  const tmpLookTarget = new THREE.Vector3();

  const updateBands = (pouchWorldPos: THREE.Vector3, lookDir: THREE.Vector3) => {
    tmpLocalPouch.copy(pouchWorldPos).sub(group.position);
    pouchGroup.position.copy(tmpLocalPouch);
    tmpLookTarget.copy(pouchWorldPos).add(lookDir);
    pouchGroup.lookAt(tmpLookTarget);

    const updateOne = (band: THREE.Mesh, anchorWorld: THREE.Vector3) => {
      tmpLocalAnchor.copy(anchorWorld).sub(group.position);
      tmpDiff.copy(tmpLocalPouch).sub(tmpLocalAnchor);
      const len = Math.max(0.05, tmpDiff.length());
      band.position.copy(tmpLocalAnchor).addScaledVector(tmpDiff, 0.5);
      tmpDiff.normalize();
      tmpQuat.setFromUnitVectors(upAxis, tmpDiff);
      band.quaternion.copy(tmpQuat);
      const thickness = Math.max(0.45, 1.15 - len * 0.11);
      band.scale.set(thickness, len, thickness);
    };

    updateOne(leftBand, leftAnchor);
    updateOne(rightBand, rightAnchor);
  };

  updateBands(new THREE.Vector3(origin.x, origin.y, origin.z), new THREE.Vector3(1, 0, 0));

  mergeStaticGroupMeshes(group, {
    protectedObjects: new Set<THREE.Object3D>([pouchGroup, leftBand, rightBand]),
    tinyShadowRadiusThreshold: 0.14,
  });

  return {
    group,
    leftAnchor,
    rightAnchor,
    pouchGroup,
    leftBand,
    rightBand,
    updateBands,
  };
}


