// Prism Strike V1 — "Obsidian Mirror Chamber"
// Built for real-time Apple Metal hardware path tracing in ThreeRT (`threert-render play` / `live`).
// Pure streaming-vision 3D physics arena: click any glowing plasma core to fire a physical striker orb,
// shatter it into dynamic Rapier 3D glowing shards across the obsidian mirror floor, and press A / D to
// orbit around refractive crystal monoliths.
import {
  BoxGeometry,
  Color,
  CylinderGeometry,
  Mesh,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  PerspectiveCamera,
  RectAreaLight,
  Scene,
  SkyColor,
  SphereGeometry,
  TorusGeometry,
  TorusKnotGeometry,
  Vector3,
} from "@threert/scene";
import { defineGame, hud, type FrameContext } from "@threert/gameplay";

interface CoreDef {
  id: string;
  base: [number, number, number];
  bobAmp: number;
  bobSpeed: number;
  phase: number;
  color: number;
}

const CORES: CoreDef[] = [
  { id: "core_0", base: [-4.2, 1.9, -1.5], bobAmp: 0.14, bobSpeed: 1.4, phase: 0.0, color: 0xff6d1f },
  { id: "core_1", base: [0.0, 3.0, -1.7], bobAmp: 0.15, bobSpeed: 1.2, phase: 1.3, color: 0xff2b8a },
  { id: "core_2", base: [4.2, 1.85, -1.8], bobAmp: 0.14, bobSpeed: 1.5, phase: 2.5, color: 0xff8c1a },
  { id: "core_3", base: [1.95, 1.38, 1.55], bobAmp: 0.11, bobSpeed: 1.6, phase: 3.7, color: 0xff3b6b },
  { id: "core_4", base: [-2.65, 1.7, -4.1], bobAmp: 0.14, bobSpeed: 1.3, phase: 4.9, color: 0xff5a1f },
];

const SHARD_POOL = 72;
const BOLT_POOL = 6;
const CAM_TARGET = new Vector3(0, 1.65, -1.5);
const CAM_RADIUS = 10.6;
const CAM_HEIGHT = 3.05;

interface BoltState {
  mesh: Mesh;
  active: boolean;
  start: Vector3;
  end: Vector3;
  t: number;
  dur: number;
  targetCoreIdx: number;
}

let camRef: PerspectiveCamera | null = null;
let knotMesh: Mesh | null = null;

let coreMeshes: Mesh[] = [];
let haloMeshes: Mesh[] = [];
let pedestalRings: Mesh[] = [];
let coreCleared: boolean[] = [];

let shards: Mesh[] = [];
let shardGlow: boolean[] = [];
let shardCursor = 0;

let bolts: BoltState[] = [];
let boltCursor = 0;

let camYaw = 0;
let targetYaw = 0;
let score = 0;
let shots = 0;
let clearedCount = 0;
let seed = 1337;

function nextRand(): number {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

function cameraEye(yaw: number): Vector3 {
  return new Vector3(
    CAM_TARGET.x + Math.sin(yaw) * CAM_RADIUS,
    CAM_HEIGHT,
    CAM_TARGET.z + Math.cos(yaw) * CAM_RADIUS,
  );
}

function updateHud(): void {
  const status = clearedCount >= CORES.length ? "CHAMBER CLEARED" : "PRISM STRIKE · V1";
  hud.set({
    items: [
      { type: "text", anchor: "top-left", label: status, text: `CORES ${clearedCount}/${CORES.length}` },
      { type: "text", anchor: "top-right", label: "SCORE", text: `${score}` },
    ],
    message:
      clearedCount >= CORES.length
        ? { title: "CHAMBER CLEARED", subtitle: `Score ${score} · ${shots} shots`, tone: "good" }
        : undefined,
  });
}

function eruptShards(origin: Vector3, count: number): void {
  const v = new Vector3();
  const zero = new Vector3();
  for (let i = 0; i < count; i++) {
    const idx = shardCursor % SHARD_POOL;
    shardCursor++;
    const m = shards[idx];
    const angle = (i / count) * Math.PI * 2 + nextRand() * 0.45;
    const speed = 3.0 + nextRand() * 4.2;
    const up = 2.4 + nextRand() * 3.6;
    m.position.set(
      origin.x + Math.cos(angle) * 0.22,
      Math.max(0.32, origin.y + (nextRand() - 0.3) * 0.25),
      origin.z + Math.sin(angle) * 0.22,
    );
    m.quaternion.set(0, 0, 0, 1);
    m.setLinearVelocity(v.set(Math.cos(angle) * speed, up, Math.sin(angle) * speed));
    m.setAngularVelocity(zero);
    if (shardGlow[idx]) {
      m.power = 1.0;
    }
  }
}

function shatterCore(idx: number): void {
  if (idx < 0 || idx >= CORES.length || coreCleared[idx]) return;
  coreCleared[idx] = true;
  clearedCount++;
  score += 250;

  const core = coreMeshes[idx];
  const halo = haloMeshes[idx];
  const ring = pedestalRings[idx];
  const hitPos = core.position.clone();

  core.power = 0;
  core.position.set(0, -30, 0);
  halo.visible = false;
  halo.position.set(0, -30, 0);

  const mat = ring.material as MeshStandardMaterial;
  mat.color.setHex(0x0a4d3c);
  mat.emissive.setHex(0x14ffaa);
  mat.emissiveIntensity = 150;
  mat.needsUpdate = true;

  eruptShards(hitPos, 13);
  console.log(`prism_v1 ${JSON.stringify({ event: "hit", core: CORES[idx].id, cleared: clearedCount, total: CORES.length, score, shots })}`);
  updateHud();
}

function launchBolt(targetPos: Vector3, targetCoreIdx: number): void {
  const b = bolts[boltCursor % BOLT_POOL];
  boltCursor++;
  const eye = cameraEye(camYaw);
  const fwd = CAM_TARGET.clone().sub(eye).normalize();
  const start = eye.clone().addScaledVector(fwd, 1.35);
  start.y -= 0.72;
  b.start.copy(start);
  b.end.copy(targetPos);
  b.t = 0;
  const dist = Math.max(2.0, start.distanceTo(targetPos));
  b.dur = Math.max(0.14, Math.min(0.26, dist / 40.0));
  b.targetCoreIdx = targetCoreIdx;
  b.active = true;
  b.mesh.position.copy(start);
  b.mesh.power = 1.0;
}

function findClosestCoreOnRay(origin: Vector3, dir: Vector3, directTarget: string): number {
  for (let i = 0; i < CORES.length; i++) {
    if (coreCleared[i]) continue;
    if (directTarget === CORES[i].id || directTarget === `halo_${i}`) return i;
  }
  if (directTarget.startsWith("monolith_")) return -1;
  let best = -1;
  let bestDist = 0.95;
  const toCore = new Vector3();
  for (let i = 0; i < CORES.length; i++) {
    if (coreCleared[i]) continue;
    toCore.copy(coreMeshes[i].position).sub(origin);
    const proj = toCore.dot(dir);
    if (proj <= 0.5) continue;
    const closest = origin.clone().addScaledVector(dir, proj);
    const d = closest.distanceTo(coreMeshes[i].position);
    if (d < bestDist) {
      bestDist = d;
      best = i;
    }
  }
  return best;
}

export default defineGame({
  state: {},
  keys: {
    A: "orbit_left",
    D: "orbit_right",
    Left: "orbit_left",
    Right: "orbit_right",
    C: "orbit_center",
    R: "reset",
  },
  setup() {
    const scene = new Scene();
    scene.environment = new SkyColor(0x162440, 0.42);

    // Calibrated overhead architectural softbox + subtle cyan backwash so obsidian/chrome gleams richly.
    const topLight = new RectAreaLight(0xeef5ff, 620, 9.5, 4.5);
    topLight.position.set(0, 7.6, 0.5);
    topLight.lookAt(0, 0, -1.8);
    scene.add(topLight);

    const backRim = new RectAreaLight(0x28c4ff, 220, 10.4, 0.42);
    backRim.position.set(0, 5.4, -8.35);
    backRim.lookAt(0, 1.8, 0);
    scene.add(backRim);

    const obsidianFloor = new MeshStandardMaterial({ name: "obsidian_floor", color: 0x1b2130, metalness: 0.4, roughness: 0.055 });
    const mirrorWall = new MeshStandardMaterial({ name: "mirror_wall", color: 0xe2eaf5, metalness: 1.0, roughness: 0.025 });
    const slate = new MeshStandardMaterial({ name: "slate", color: 0x2b3242, metalness: 0.3, roughness: 0.34 });
    const darkCeiling = new MeshStandardMaterial({ name: "ceiling", color: 0x151a26, roughness: 0.6 });
    const brushedGold = new MeshStandardMaterial({ name: "gold", color: new Color().setRGB(1.0, 0.77, 0.34), metalness: 1.0, roughness: 0.13 });
    const chrome = new MeshStandardMaterial({ name: "chrome", color: 0xedf2fa, metalness: 1.0, roughness: 0.035 });
    const crystalGlass = new MeshPhysicalMaterial({ name: "crystal_glass", color: 0xf4fbff, roughness: 0.014, transmission: 1.0, ior: 1.52 });

    const fixedBox = (name: string, w: number, h: number, d: number, x: number, y: number, z: number, mat: MeshStandardMaterial, yaw = 0) => {
      const m = new Mesh(new BoxGeometry(w, h, d), mat);
      m.name = name;
      m.id = name;
      m.position.set(x, y, z);
      m.rotation.y = yaw;
      m.physics = { type: "fixed", friction: 0.45, restitution: 0.68 };
      scene.add(m);
      return m;
    };

    // Enclosing Obsidian Mirror Chamber with facing full-height mirrors.
    fixedBox("floor", 26, 0.6, 28, 0, -0.3, -1, obsidianFloor);
    fixedBox("ceiling", 26, 0.4, 28, 0, 8.1, -1, darkCeiling);
    fixedBox("mirror_left", 0.2, 8.0, 22, -7.2, 4.0, -1, mirrorWall);
    fixedBox("mirror_right", 0.2, 8.0, 22, 7.2, 4.0, -1, mirrorWall);
    fixedBox("back_wall", 16, 8.0, 0.4, 0, 4.0, -8.8, slate);
    fixedBox("front_wall", 16, 8.0, 0.4, 0, 4.0, 12.2, slate);

    // Sculptural architectural ribs on back wall + gold-trimmed mirror pilasters.
    for (const bx of [-5.2, -2.6, 2.6, 5.2]) {
      fixedBox(`back_rib_${bx}`, 0.24, 7.6, 0.35, bx, 3.8, -8.52, chrome);
    }
    for (const side of [-1, 1]) {
      for (const z of [-7.5, -3.5, 0.5, 4.5]) {
        fixedBox(`pilaster_${side}_${z}`, 0.32, 8.0, 0.36, side * 7.0, 4.0, z, slate);
        fixedBox(`trim_${side}_${z}`, 0.38, 0.14, 0.44, side * 6.98, 0.07, z, brushedGold);
      }
      const stripMat = new MeshStandardMaterial({ name: `strip_${side}`, color: 0x05283a, emissive: 0x16c8ff, emissiveIntensity: 110, roughness: 0.3 });
      fixedBox(`glow_strip_${side}`, 0.08, 0.07, 17.0, side * 6.95, 0.06, -1.0, stripMat);
    }

    // Rear brushed-gold & chrome TorusKnot centerpiece sculpture (cleanly below core_1!).
    fixedBox("altar_base", 2.4, 0.32, 2.4, 0, 0.16, -6.2, slate);
    fixedBox("altar_trim", 2.1, 0.08, 2.1, 0, 0.36, -6.2, brushedGold);
    knotMesh = new Mesh(new TorusKnotGeometry(0.68, 0.19, 180, 28), chrome);
    knotMesh.name = "center_knot";
    knotMesh.position.set(0, 1.72, -6.2);
    scene.add(knotMesh);

    // Two tall refractive crystal glass monoliths with slim brushed-gold plinths & caps.
    const monoliths: [number, number, number, number][] = [
      [-2.35, 1.65, -0.35, 0.22],
      [3.15, 1.55, 0.45, -0.18],
    ];
    monoliths.forEach(([x, h, z, yaw], k) => {
      fixedBox(`monolith_plinth_${k}`, 1.38, 0.16, 0.48, x, 0.08, z, brushedGold, yaw);
      fixedBox(`monolith_${k}`, 1.22, h * 2, 0.22, x, 0.16 + h, z, crystalGlass, yaw);
      fixedBox(`monolith_cap_${k}`, 1.32, 0.08, 0.34, x, 0.16 + h * 2 + 0.04, z, brushedGold, yaw);
    });

    // Ambient decorative chrome & refractive crystal spheres on the floor.
    const decorPos: [number, number, number, number, boolean][] = [
      [-4.9, 0.32, 1.4, 0.32, false],
      [-0.85, 0.30, 2.75, 0.30, true],
      [4.7, 0.34, 1.6, 0.34, false],
      [0.85, 0.26, -4.4, 0.26, false],
      [-4.5, 0.30, -5.2, 0.30, true],
      [4.6, 0.30, -5.0, 0.30, false],
    ];
    decorPos.forEach(([x, y, z, r, isGlass], k) => {
      const m = new Mesh(new SphereGeometry(r, 44, 22), isGlass ? crystalGlass : chrome);
      m.name = `decor_${k}`;
      m.position.set(x, y, z);
      m.physics = { type: "dynamic", density: 600, friction: 0.35, restitution: 0.72, linearDamping: 0.12, angularDamping: 0.18 };
      scene.add(m);
    });

    // 5 luminous Plasma Target Cores with sleek brushed-gold Torus orbital rings.
    coreMeshes = [];
    haloMeshes = [];
    pedestalRings = [];
    coreCleared = CORES.map(() => false);
    const coreGeom = new SphereGeometry(0.54, 40, 20);
    const haloGeom = new TorusGeometry(0.75, 0.036, 16, 56);
    const pedGeom = new CylinderGeometry(0.62, 0.74, 0.22, 32);
    const ringGeom = new CylinderGeometry(0.52, 0.52, 0.05, 32);

    CORES.forEach((def, i) => {
      const ped = new Mesh(pedGeom, slate);
      ped.name = `pedestal_${i}`;
      ped.position.set(def.base[0], 0.11, def.base[2]);
      ped.physics = "fixed";
      scene.add(ped);

      const ringMat = new MeshStandardMaterial({
        name: `ring_${i}`,
        color: new Color(def.color).multiplyScalar(0.3),
        emissive: def.color,
        emissiveIntensity: 200,
        roughness: 0.25,
      });
      const ring = new Mesh(ringGeom, ringMat);
      ring.name = `ring_${i}`;
      ring.position.set(def.base[0], 0.24, def.base[2]);
      scene.add(ring);
      pedestalRings.push(ring);

      const coreMat = new MeshStandardMaterial({
        name: def.id,
        color: new Color(def.color).multiplyScalar(0.25),
        emissive: def.color,
        emissiveIntensity: 580,
        roughness: 0.22,
      });
      const core = new Mesh(coreGeom, coreMat);
      core.name = def.id;
      core.id = def.id;
      core.position.set(...def.base);
      scene.add(core);
      coreMeshes.push(core);

      const halo = new Mesh(haloGeom, brushedGold);
      halo.name = `halo_${i}`;
      halo.id = `halo_${i}`;
      halo.position.set(...def.base);
      halo.rotation.x = Math.PI * 0.44;
      scene.add(halo);
      haloMeshes.push(halo);
    });

    // Pre-allocated Rapier 3D physics shard pool.
    const parkFloor = new Mesh(new BoxGeometry(30, 0.4, 30), darkCeiling);
    parkFloor.position.set(0, -25, 0);
    parkFloor.physics = "fixed";
    scene.add(parkFloor);

    const shardPalette = [0xff6d1f, 0x26e8ff, 0xff2b8a, 0xffc83d];
    const shardGlowMats = shardPalette.map(
      (c, k) =>
        new MeshStandardMaterial({
          name: `shard_glow_${k}`,
          color: new Color(c).multiplyScalar(0.25),
          emissive: c,
          emissiveIntensity: 520,
          roughness: 0.25,
        }),
    );
    const shardGeom = new SphereGeometry(1, 22, 12);
    shards = [];
    shardGlow = [];
    for (let i = 0; i < SHARD_POOL; i++) {
      const isGlow = i % 3 !== 0;
      const r = 0.13 + (i % 4) * 0.025;
      const m = new Mesh(shardGeom, isGlow ? shardGlowMats[i % shardGlowMats.length] : chrome);
      m.name = `shard_${i}`;
      m.scale.setScalar(r);
      m.position.set((i % 9) * 0.55 - 2.2, -24.5, Math.floor(i / 9) * 0.55 - 2.2);
      if (isGlow) m.power = 0;
      m.physics = { type: "dynamic", density: 420, friction: 0.32, restitution: 0.74, linearDamping: 0.06, angularDamping: 0.14, ccd: true };
      scene.add(m);
      shards.push(m);
      shardGlow.push(isGlow);
    }

    // Plasma striker bolt pool.
    const boltMat = new MeshStandardMaterial({ name: "bolt", color: 0x40f0ff, emissive: 0x38f2ff, emissiveIntensity: 1500, roughness: 0.15 });
    const boltGeom = new SphereGeometry(0.18, 20, 12);
    bolts = [];
    for (let i = 0; i < BOLT_POOL; i++) {
      const mesh = new Mesh(boltGeom, boltMat);
      mesh.name = `bolt_${i}`;
      mesh.power = 0;
      mesh.position.set(0, -35, 0);
      scene.add(mesh);
      bolts.push({ mesh, active: false, start: new Vector3(), end: new Vector3(), t: 0, dur: 0.2, targetCoreIdx: -1 });
    }

    camYaw = 0;
    targetYaw = 0;
    score = 0;
    shots = 0;
    clearedCount = 0;
    shardCursor = 0;
    boltCursor = 0;

    const camera = (camRef = new PerspectiveCamera(46, 16 / 9, 0.08, 120));
    camera.position.copy(cameraEye(0));
    camera.lookAt(CAM_TARGET);
    camera.setManualExposure(7.35);
    scene.add(camera);
    updateHud();

    return { scene, camera, options: { name: "prism-strike-v1", width: 1280, height: 720, preset: "preview" as const } };
  },
  on: {
    click(_world, ev: { target?: string; point?: [number, number, number]; ray?: { origin: [number, number, number]; direction: [number, number, number] } }) {
      shots++;
      const origin = ev.ray ? new Vector3(...ev.ray.origin) : cameraEye(camYaw);
      const dir = ev.ray ? new Vector3(...ev.ray.direction).normalize() : new Vector3(0, 0, -1);
      const hitPt = ev.point ? new Vector3(...ev.point) : origin.clone().addScaledVector(dir, 10);
      const directTarget = ev.target ?? "";
      const coreIdx = findClosestCoreOnRay(origin, dir, directTarget);
      if (coreIdx >= 0) {
        launchBolt(coreMeshes[coreIdx].position.clone(), coreIdx);
      } else {
        launchBolt(hitPt, -1);
        console.log(`prism_v1 ${JSON.stringify({ event: "miss", target: directTarget, shots })}`);
      }
      updateHud();
    },
    orbit_left() {
      targetYaw = Math.max(-0.52, targetYaw - 0.34);
    },
    orbit_right() {
      targetYaw = Math.min(0.52, targetYaw + 0.34);
    },
    orbit_center() {
      targetYaw = 0;
    },
    reset() {
      targetYaw = 0;
    },
  },
  frame(f: FrameContext<unknown>) {
    const t = f.time;
    const dt = Math.min(f.dt, 0.05);

    camYaw += (targetYaw - camYaw) * Math.min(1, dt * 6.5);
    if (camRef) {
      camRef.position.copy(cameraEye(camYaw));
      camRef.lookAt(CAM_TARGET);
    }

    if (knotMesh) {
      knotMesh.rotation.y = t * 0.55;
      knotMesh.rotation.x = Math.sin(t * 0.4) * 0.22;
    }

    for (let i = 0; i < CORES.length; i++) {
      if (coreCleared[i]) continue;
      const def = CORES[i];
      const y = def.base[1] + Math.sin(t * def.bobSpeed + def.phase) * def.bobAmp;
      coreMeshes[i].position.set(def.base[0], y, def.base[2]);
      haloMeshes[i].position.set(def.base[0], y, def.base[2]);
      haloMeshes[i].rotation.x = Math.PI * 0.42 + 0.24 * Math.sin(t * 1.1 + def.phase);
      haloMeshes[i].rotation.y = t * 0.9 + def.phase;
    }

    for (const b of bolts) {
      if (!b.active) continue;
      b.t += dt;
      const u = Math.min(1, b.t / b.dur);
      b.mesh.position.lerpVectors(b.start, b.end, u);
      if (u >= 1) {
        b.active = false;
        b.mesh.power = 0;
        b.mesh.position.set(0, -35, 0);
        if (b.targetCoreIdx >= 0) {
          shatterCore(b.targetCoreIdx);
        }
      }
    }
  },
});
