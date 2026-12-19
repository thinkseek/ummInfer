// Prism Strike V2 — "Solaris Chrome Cathedral"
// Live voice-iterated upgrade of Prism Strike in ThreeRT (`threert-render play` / `live`):
//   • Golden-hour physical SkyAtmosphere sunset beams streaming through open colonnade arches
//   • Seamless infinite liquid mirror-chrome floor (`metalness: 1.0, roughness: 0.03`)
//   • Patrolling refractive crystal glass shields (`transmission: 1.0, ior: 1.55`) bending reflections & blocking shots
//   • Blazing ruby-crimson plasma cores with brushed-gold orbital torus rings
//   • 15-orb ruby/gold/cyan/chrome Rapier 3D physics shard bursts + Victory Cascade!
import {
  BoxGeometry,
  Color,
  CylinderGeometry,
  DirectionalLight,
  Mesh,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  PerspectiveCamera,
  Scene,
  SkyAtmosphere,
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
  { id: "core_0", base: [-4.1, 1.95, -1.6], bobAmp: 0.14, bobSpeed: 1.4, phase: 0.0, color: 0xff1648 },
  { id: "core_1", base: [0.0, 3.05, -1.9], bobAmp: 0.15, bobSpeed: 1.25, phase: 1.2, color: 0xff2255 },
  { id: "core_2", base: [4.1, 1.9, -1.8], bobAmp: 0.14, bobSpeed: 1.5, phase: 2.4, color: 0xff3b1f },
  { id: "core_3", base: [1.9, 1.42, 1.55], bobAmp: 0.11, bobSpeed: 1.6, phase: 3.6, color: 0xff1e62 },
  { id: "core_4", base: [-2.45, 1.78, -4.1], bobAmp: 0.14, bobSpeed: 1.3, phase: 4.8, color: 0xff2244 },
];

interface ShieldDef {
  id: string;
  centerX: number;
  ampX: number;
  speed: number;
  phase: number;
  y: number;
  z: number;
  width: number;
  height: number;
}

// Cleanly separated left & right patrolling refractive crystal glass shields.
const SHIELDS: ShieldDef[] = [
  { id: "shield_0", centerX: -2.45, ampX: 1.45, speed: 0.9, phase: 0.3, y: 1.75, z: 0.25, width: 1.4, height: 2.95 },
  { id: "shield_1", centerX: 2.55, ampX: 1.45, speed: 0.82, phase: 2.5, y: 1.75, z: -0.35, width: 1.4, height: 2.95 },
];

const SHARD_POOL = 96;
const BOLT_POOL = 6;
const CAM_TARGET = new Vector3(0, 1.68, -1.5);
const CAM_RADIUS = 10.6;
const CAM_HEIGHT = 3.1;

interface BoltState {
  mesh: Mesh;
  active: boolean;
  start: Vector3;
  end: Vector3;
  t: number;
  dur: number;
  targetCoreIdx: number;
  blockedByShield: boolean;
}

let camRef: PerspectiveCamera | null = null;
let knotMesh: Mesh | null = null;

let coreMeshes: Mesh[] = [];
let haloMeshes: Mesh[] = [];
let pedestalRings: Mesh[] = [];
let coreCleared: boolean[] = [];

let shieldMeshes: Mesh[] = [];
let shieldTopTrims: Mesh[] = [];
let shieldBotTrims: Mesh[] = [];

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
let victoryDropped = false;
let seed = 4242;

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
  const status = clearedCount >= CORES.length ? "SOLARIS VERIFIED" : "PRISM STRIKE · V2 SOLARIS";
  hud.set({
    items: [
      { type: "text", anchor: "top-left", label: status, text: `CORES ${clearedCount}/${CORES.length}` },
      { type: "text", anchor: "top-right", label: "SCORE", text: `${score}` },
    ],
    message:
      clearedCount >= CORES.length
        ? { title: "VICTORY · V2 VERIFIED", subtitle: `Score ${score} · ${shots} shots`, tone: "good" }
        : undefined,
  });
}

function eruptShards(origin: Vector3, count: number, spread = 4.5, lift = 4.0): void {
  const v = new Vector3();
  const zero = new Vector3();
  for (let i = 0; i < count; i++) {
    const idx = shardCursor % SHARD_POOL;
    shardCursor++;
    const m = shards[idx];
    const angle = (i / count) * Math.PI * 2 + nextRand() * 0.45;
    const speed = 2.6 + nextRand() * spread;
    const up = 2.4 + nextRand() * lift;
    m.position.set(
      origin.x + Math.cos(angle) * 0.25,
      Math.max(0.32, origin.y + (nextRand() - 0.3) * 0.3),
      origin.z + Math.sin(angle) * 0.25,
    );
    m.quaternion.set(0, 0, 0, 1);
    m.setLinearVelocity(v.set(Math.cos(angle) * speed, up, Math.sin(angle) * speed));
    m.setAngularVelocity(zero);
    if (shardGlow[idx]) {
      m.power = 1.0;
    }
  }
}

function triggerVictoryCascade(): void {
  if (victoryDropped) return;
  victoryDropped = true;
  eruptShards(new Vector3(0, 4.7, -4.0), 28, 6.2, 2.2);
}

function shatterCore(idx: number): void {
  if (idx < 0 || idx >= CORES.length || coreCleared[idx]) return;
  coreCleared[idx] = true;
  clearedCount++;
  score += 300;

  const core = coreMeshes[idx];
  const halo = haloMeshes[idx];
  const ring = pedestalRings[idx];
  const hitPos = core.position.clone();

  core.power = 0;
  core.position.set(0, -30, 0);
  halo.visible = false;
  halo.position.set(0, -30, 0);

  const mat = ring.material as MeshStandardMaterial;
  mat.color.setHex(0x0b5240);
  mat.emissive.setHex(0x20ffbb);
  mat.emissiveIntensity = 210;
  mat.needsUpdate = true;

  eruptShards(hitPos, 15);
  console.log(`prism_v2 ${JSON.stringify({ event: "hit", core: CORES[idx].id, cleared: clearedCount, total: CORES.length, score, shots })}`);
  if (clearedCount >= CORES.length) {
    triggerVictoryCascade();
  }
  updateHud();
}

function launchBolt(targetPos: Vector3, targetCoreIdx: number, blockedByShield = false): void {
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
  b.blockedByShield = blockedByShield;
  b.active = true;
  b.mesh.position.copy(start);
  b.mesh.power = 1.0;
}

function findClosestCoreOnRay(origin: Vector3, dir: Vector3, directTarget: string): number {
  if (directTarget.startsWith("shield_")) return -2;
  for (let i = 0; i < CORES.length; i++) {
    if (coreCleared[i]) continue;
    if (directTarget === CORES[i].id || directTarget === `halo_${i}`) return i;
  }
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

    // Dramatic golden-hour sunset sun streaming diagonally through open colonnade arches!
    const sun = new DirectionalLight(0xffac5c, 5800);
    sun.setSunAngles(8.5, -26);
    sun.angularDiameter = 2.2;
    scene.add(sun);
    scene.environment = new SkyAtmosphere({ sun });

    const mirrorFloor = new MeshStandardMaterial({ name: "mirror_chrome_floor", color: 0xe6ecf5, metalness: 1.0, roughness: 0.03 });
    const mirrorAccent = new MeshStandardMaterial({ name: "mirror_accent", color: 0xeef3fa, metalness: 1.0, roughness: 0.025 });
    const travertine = new MeshStandardMaterial({ name: "travertine", color: 0x3b3532, metalness: 0.08, roughness: 0.42 });
    const darkBronze = new MeshStandardMaterial({ name: "bronze", color: 0x26201c, metalness: 0.85, roughness: 0.24 });
    const brushedGold = new MeshStandardMaterial({ name: "gold", color: new Color().setRGB(1.0, 0.77, 0.34), metalness: 1.0, roughness: 0.12 });
    const crystalGlass = new MeshPhysicalMaterial({ name: "crystal_shield", color: 0xf2fbff, roughness: 0.012, transmission: 1.0, ior: 1.55 });
    const cyanAccent = new MeshStandardMaterial({ name: "cyan_trim", color: 0x0a3848, emissive: 0x26f0ff, emissiveIntensity: 320, roughness: 0.2 });

    const fixedBox = (name: string, w: number, h: number, d: number, x: number, y: number, z: number, mat: MeshStandardMaterial, yaw = 0) => {
      const m = new Mesh(new BoxGeometry(w, h, d), mat);
      m.name = name;
      m.id = name;
      m.position.set(x, y, z);
      m.rotation.y = yaw;
      m.physics = { type: "fixed", friction: 0.42, restitution: 0.72 };
      scene.add(m);
      return m;
    };

    // Expansive seamless liquid mirror-chrome plane extending all the way to the golden horizon!
    fixedBox("floor", 1400, 0.6, 1400, 0, -0.3, -200, mirrorFloor);

    // Open-air architectural colonnade arches flanking the court.
    for (const side of [-1, 1]) {
      const x = side * 7.1;
      for (const z of [-7.8, -4.0, -0.2, 3.6]) {
        fixedBox(`col_${side}_${z}`, 0.62, 6.8, 0.62, x, 3.4, z, travertine);
        fixedBox(`col_cap_${side}_${z}`, 0.82, 0.22, 0.82, x, 6.82, z, brushedGold);
        fixedBox(`col_base_${side}_${z}`, 0.86, 0.28, 0.86, x, 0.14, z, brushedGold);
      }
      fixedBox(`beam_${side}`, 0.78, 0.52, 13.0, x, 7.18, -2.1, darkBronze);
      fixedBox(`mirror_band_${side}`, 0.12, 4.6, 2.2, side * 7.35, 2.5, -5.9, mirrorAccent);
    }

    // Rear open sunset portal frame with liquid-gold TorusKnot centerpiece (cleanly framed below core_1).
    fixedBox("portal_left", 0.75, 6.8, 0.75, -4.6, 3.4, -7.8, travertine);
    fixedBox("portal_right", 0.75, 6.8, 0.75, 4.6, 3.4, -7.8, travertine);
    fixedBox("portal_lintel", 10.2, 0.56, 0.85, 0, 7.05, -7.8, darkBronze);
    fixedBox("portal_gold_trim", 9.6, 0.12, 0.92, 0, 6.72, -7.8, brushedGold);

    fixedBox("altar_step1", 3.2, 0.24, 2.8, 0, 0.12, -6.1, darkBronze);
    fixedBox("altar_step2", 2.3, 0.24, 2.0, 0, 0.36, -6.1, brushedGold);
    knotMesh = new Mesh(new TorusKnotGeometry(0.72, 0.21, 180, 28), brushedGold);
    knotMesh.name = "center_knot";
    knotMesh.position.set(0, 1.78, -6.1);
    scene.add(knotMesh);

    // Invisible boundary rails keep shattered glowing spheres bouncing dynamically inside the mirror court.
    for (const [name, w, h, d, x, y, z] of [
      ["bound_l", 0.3, 6, 18, -7.5, 3, -1],
      ["bound_r", 0.3, 6, 18, 7.5, 3, -1],
      ["bound_b", 16, 6, 0.3, 0, 3, -8.3],
    ] as const) {
      const m = new Mesh(new BoxGeometry(w, h, d), darkBronze);
      m.name = name;
      m.position.set(x, y, z);
      m.visible = false;
      m.physics = { type: "fixed", friction: 0.4, restitution: 0.76 };
      scene.add(m);
    }

    // Patrolling refractive crystal glass shields framed in gold & glowing cyan trim.
    shieldMeshes = [];
    shieldTopTrims = [];
    shieldBotTrims = [];
    SHIELDS.forEach((s) => {
      const pane = new Mesh(new BoxGeometry(s.width, s.height, 0.14), crystalGlass);
      pane.name = s.id;
      pane.id = s.id;
      pane.position.set(s.centerX, s.y, s.z);
      scene.add(pane);
      shieldMeshes.push(pane);

      const topTrim = new Mesh(new BoxGeometry(s.width + 0.08, 0.085, 0.2), brushedGold);
      topTrim.name = `${s.id}_top`;
      topTrim.position.set(s.centerX, s.y + s.height / 2 + 0.045, s.z);
      scene.add(topTrim);
      shieldTopTrims.push(topTrim);

      const botTrim = new Mesh(new BoxGeometry(s.width + 0.08, 0.085, 0.2), cyanAccent);
      botTrim.name = `${s.id}_bot`;
      botTrim.position.set(s.centerX, s.y - s.height / 2 - 0.045, s.z);
      scene.add(botTrim);
      shieldBotTrims.push(botTrim);
    });

    // Ambient decorative chrome & refractive crystal spheres on the liquid chrome floor.
    const decorPos: [number, number, number, number, boolean][] = [
      [-5.1, 0.34, 1.4, 0.34, false],
      [-0.78, 0.31, 2.8, 0.31, true],
      [4.9, 0.34, 1.5, 0.34, false],
      [0.85, 0.28, -4.4, 0.28, false],
    ];
    decorPos.forEach(([x, y, z, r, isGlass], k) => {
      const m = new Mesh(new SphereGeometry(r, 44, 22), isGlass ? crystalGlass : mirrorAccent);
      m.name = `decor_${k}`;
      m.position.set(x, y, z);
      m.physics = { type: "dynamic", density: 560, friction: 0.28, restitution: 0.78, linearDamping: 0.1, angularDamping: 0.16 };
      scene.add(m);
    });

    // 5 blazing Ruby-Crimson Plasma Target Cores with sleek brushed-gold Torus orbital rings.
    coreMeshes = [];
    haloMeshes = [];
    pedestalRings = [];
    coreCleared = CORES.map(() => false);
    const coreGeom = new SphereGeometry(0.56, 40, 20);
    const haloGeom = new TorusGeometry(0.78, 0.038, 16, 56);
    const pedGeom = new CylinderGeometry(0.64, 0.78, 0.22, 32);
    const ringGeom = new CylinderGeometry(0.54, 0.54, 0.06, 32);

    CORES.forEach((def, i) => {
      const ped = new Mesh(pedGeom, darkBronze);
      ped.name = `pedestal_${i}`;
      ped.position.set(def.base[0], 0.11, def.base[2]);
      ped.physics = "fixed";
      scene.add(ped);

      const ringMat = new MeshStandardMaterial({
        name: `ring_${i}`,
        color: new Color(def.color).multiplyScalar(0.3),
        emissive: def.color,
        emissiveIntensity: 380,
        roughness: 0.2,
      });
      const ring = new Mesh(ringGeom, ringMat);
      ring.name = `ring_${i}`;
      ring.position.set(def.base[0], 0.25, def.base[2]);
      scene.add(ring);
      pedestalRings.push(ring);

      const coreMat = new MeshStandardMaterial({
        name: def.id,
        color: new Color(def.color).multiplyScalar(0.25),
        emissive: def.color,
        emissiveIntensity: 980,
        roughness: 0.2,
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

    // Pre-allocated 96-sphere glowing ruby/gold/cyan/chrome physics shard pool!
    const parkFloor = new Mesh(new BoxGeometry(36, 0.4, 36), darkBronze);
    parkFloor.position.set(0, -25, 0);
    parkFloor.physics = "fixed";
    scene.add(parkFloor);

    const shardPalette = [0xff184c, 0xffaa1d, 0x26f2ff, 0xff5a1f];
    const shardGlowMats = shardPalette.map(
      (c, k) =>
        new MeshStandardMaterial({
          name: `shard_glow_${k}`,
          color: new Color(c).multiplyScalar(0.25),
          emissive: c,
          emissiveIntensity: 860,
          roughness: 0.22,
        }),
    );
    const shardGeom = new SphereGeometry(1, 22, 12);
    shards = [];
    shardGlow = [];
    for (let i = 0; i < SHARD_POOL; i++) {
      const isGlow = i % 4 !== 0;
      const r = 0.14 + (i % 4) * 0.028;
      const m = new Mesh(shardGeom, isGlow ? shardGlowMats[i % shardGlowMats.length] : i % 8 === 0 ? brushedGold : mirrorAccent);
      m.name = `shard_${i}`;
      m.scale.setScalar(r);
      m.position.set((i % 10) * 0.55 - 2.5, -24.5, Math.floor(i / 10) * 0.55 - 2.5);
      if (isGlow) m.power = 0;
      m.physics = { type: "dynamic", density: 420, friction: 0.28, restitution: 0.76, linearDamping: 0.05, angularDamping: 0.12, ccd: true };
      scene.add(m);
      shards.push(m);
      shardGlow.push(isGlow);
    }

    // Plasma striker bolt pool.
    const boltMat = new MeshStandardMaterial({ name: "bolt", color: 0x38f4ff, emissive: 0x28f0ff, emissiveIntensity: 2400, roughness: 0.12 });
    const boltGeom = new SphereGeometry(0.19, 20, 12);
    bolts = [];
    for (let i = 0; i < BOLT_POOL; i++) {
      const mesh = new Mesh(boltGeom, boltMat);
      mesh.name = `bolt_${i}`;
      mesh.power = 0;
      mesh.position.set(0, -35, 0);
      scene.add(mesh);
      bolts.push({ mesh, active: false, start: new Vector3(), end: new Vector3(), t: 0, dur: 0.2, targetCoreIdx: -1, blockedByShield: false });
    }

    camYaw = 0;
    targetYaw = 0;
    score = 0;
    shots = 0;
    clearedCount = 0;
    victoryDropped = false;
    shardCursor = 0;
    boltCursor = 0;

    const camera = (camRef = new PerspectiveCamera(46, 16 / 9, 0.08, 1600));
    camera.position.copy(cameraEye(0));
    camera.lookAt(CAM_TARGET);
    camera.setManualExposure(8.25);
    scene.add(camera);
    updateHud();

    return { scene, camera, options: { name: "prism-strike-v2", width: 1280, height: 720, preset: "preview" as const } };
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
        launchBolt(coreMeshes[coreIdx].position.clone(), coreIdx, false);
      } else if (coreIdx === -2) {
        launchBolt(hitPt, -1, true);
        console.log(`prism_v2 ${JSON.stringify({ event: "shield_block", target: directTarget, shots })}`);
      } else {
        launchBolt(hitPt, -1, false);
        console.log(`prism_v2 ${JSON.stringify({ event: "miss", target: directTarget, shots })}`);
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
      knotMesh.rotation.y = t * 0.6;
      knotMesh.rotation.x = Math.sin(t * 0.45) * 0.24;
    }

    SHIELDS.forEach((s, i) => {
      const x = s.centerX + Math.sin(t * s.speed + s.phase) * s.ampX;
      shieldMeshes[i].position.set(x, s.y, s.z);
      shieldTopTrims[i].position.set(x, s.y + s.height / 2 + 0.045, s.z);
      shieldBotTrims[i].position.set(x, s.y - s.height / 2 - 0.045, s.z);
    });

    for (let i = 0; i < CORES.length; i++) {
      if (coreCleared[i]) continue;
      const def = CORES[i];
      const y = def.base[1] + Math.sin(t * def.bobSpeed + def.phase) * def.bobAmp;
      coreMeshes[i].position.set(def.base[0], y, def.base[2]);
      haloMeshes[i].position.set(def.base[0], y, def.base[2]);
      haloMeshes[i].rotation.x = Math.PI * 0.42 + 0.26 * Math.sin(t * 1.15 + def.phase);
      haloMeshes[i].rotation.y = t * 0.95 + def.phase;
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
